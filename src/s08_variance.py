"""Agreement between instruments, spread of estimates, and variance decomposition."""
import itertools, json, os
import numpy as np
import pandas as pd
import krippendorff
from scipy import stats
from sklearn.metrics import cohen_kappa_score
import statsmodels.api as sm
from statsmodels.formula.api import ols
import common as CM
import mismatch as M
from s07_rates import instruments, aligned, family

PRIMARY_DEF = 'rule'
EPS = 1e-3


def flag_matrix(ds, definition=PRIMARY_DEF, pol_only=True):
    ids, texts, rating, meta = CM.load(ds)
    names, flags, labs = [], [], []
    for instr in instruments(ds):
        if '#C' in instr or '#M' in instr:
            continue
        if pol_only and '#' in instr and '#P1' not in instr:
            continue
        if instr == 'olmo2-1b-q4#P1':
            continue                                   # precision ablation, reported separately
        sc = aligned(ds, instr, ids)
        if sc['s'].isna().all():
            continue
        A, B = M.flags(sc, rating, instr, definition)
        names.append(instr)
        flags.append((np.nan_to_num(A) | np.nan_to_num(B)).astype(int))
        labs.append(M.labels(sc, instr))
    return names, np.array(flags), np.array(labs), meta, np.asarray(rating)


def agreement(ds):
    names, F, L, meta, rating = flag_matrix(ds)
    out = {'dataset': ds, 'instruments': names, 'n': int(F.shape[1])}
    out['alpha_flag'] = float(krippendorff.alpha(reliability_data=F, level_of_measurement='nominal'))
    out['alpha_polarity'] = float(krippendorff.alpha(reliability_data=L + 1, level_of_measurement='nominal'))
    ks, kp = {}, {}
    for i, j in itertools.combinations(range(len(names)), 2):
        ks[f'{names[i]}|{names[j]}'] = float(cohen_kappa_score(F[i], F[j]))
        kp[f'{names[i]}|{names[j]}'] = float(cohen_kappa_score(L[i], L[j]))
    out['kappa_flag_pairs'] = ks
    out['kappa_polarity_pairs'] = kp
    out['kappa_flag_mean'] = float(np.mean(list(ks.values())))
    out['kappa_polarity_mean'] = float(np.mean(list(kp.values())))
    votes = F.sum(0)
    out['vote_hist'] = {int(k): int(v) for k, v in zip(*np.unique(votes, return_counts=True))}
    out['union_rate'] = float((votes > 0).mean())
    out['intersection_rate'] = float((votes == len(names)).mean())
    out['majority_rate'] = float((votes > len(names) / 2).mean())
    return out, names, F, L, meta, rating


def spread(rates):
    r = rates.dropna()
    return {'min': float(r.min()), 'max': float(r.max()), 'median': float(r.median()),
            'iqr': float(r.quantile(.75) - r.quantile(.25)), 'sd': float(r.std(ddof=1)),
            'ratio': float(r.max() / max(r.min(), 1e-9)), 'k': int(len(r))}


def decompose(app_rates, value='rate_any', scale='logit', formula=None):
    """Descriptive variance decomposition of app-level rates (logit or raw scale)."""
    d = app_rates.dropna(subset=[value]).copy()
    d['y'] = np.log((d[value] + EPS) / (1 - d[value] + EPS)) if scale == 'logit' else d[value]
    d = d[np.isfinite(d['y'])]
    res = {}
    mod = ols(formula or ('y ~ C(instrument) + C(definition) + C(app) + C(instrument):C(definition) + '
                          'C(instrument):C(app) + C(definition):C(app)'), data=d).fit()
    an = sm.stats.anova_lm(mod, typ=2)
    tot = an['sum_sq'].sum()
    for k, v in an['sum_sq'].items():
        res[k.replace('C(', '').replace(')', '').replace(':', ' x ')] = float(v / tot)
    res['_n_obs'] = int(len(d))
    res['_r2'] = float(mod.rsquared)
    return res


def main():
    rep = {}
    app_rates = pd.read_csv('results/rates_app.csv')
    corpus = pd.read_csv('results/rates_corpus.csv')
    app_rates = app_rates[app_rates.instrument != 'olmo2-1b-q4#P1']
    corpus = corpus[corpus.instrument != 'olmo2-1b-q4#P1']
    for ds in ['c1s', 'c2s']:
        if not os.path.exists(f'{CM.PROC}/{ds}.parquet'):
            continue
        ag, names, F, L, meta, rating = agreement(ds)
        rep[f'agreement_{ds}'] = ag
        np.save(f'results/flags_{ds}.npy', F)
        json.dump(names, open(f'results/flags_{ds}_names.json', 'w'))

        sub = corpus[(corpus.dataset == ds) & (corpus.dedup == 'reviewId') & (corpus.type == 'any')]
        sp = {}
        for d, g in sub.groupby('definition'):
            sp[f'across_instruments|{d}'] = spread(g.set_index('instrument')['rate'])
        for i, g in sub.groupby('instrument'):
            sp[f'across_definitions|{i}'] = spread(g.set_index('definition')['rate'])
        sp['overall_cells'] = spread(sub['rate'])
        rep[f'spread_{ds}'] = sp

        ar = app_rates[(app_rates.dataset == ds)]
        rep[f'variance_{ds}'] = decompose(ar)
        rep[f'variance_raw_{ds}'] = decompose(ar, scale='raw')          # robustness: proportion scale
        rep[f'variance_rule_{ds}'] = decompose(ar[ar.definition == PRIMARY_DEF],   # definition held fixed
                                               formula='y ~ C(instrument) + C(app)')

        # app ranking stability across instruments (Type B, primary definition)
        piv = ar[ar.definition == PRIMARY_DEF].pivot_table(index='app', columns='instrument', values='rate_B')
        piv = piv.dropna(axis=1, how='all')
        rho = piv.corr(method='spearman')
        vals = rho.values[np.triu_indices_from(rho.values, 1)]
        ranks = piv.rank(ascending=False)
        k = len(piv.columns)
        n = len(piv)
        Rj = ranks.sum(1)
        W = 12 * ((Rj - Rj.mean()) ** 2).sum() / (k ** 2 * (n ** 3 - n))
        top5 = {c: set(piv[c].nlargest(5).index) for c in piv.columns}
        jac = [len(top5[a] & top5[b]) / len(top5[a] | top5[b]) for a, b in itertools.combinations(top5, 2)]
        rep[f'ranking_{ds}'] = {'spearman_mean': float(np.mean(vals)), 'spearman_min': float(np.min(vals)),
                                'kendall_W': float(W), 'top5_jaccard_mean': float(np.mean(jac)),
                                'top1_apps': {c: piv[c].idxmax() for c in piv.columns},
                                'n_instruments': int(k), 'n_apps': int(n)}
    json.dump(rep, open('results/variance_agreement.json', 'w'), indent=1, default=str)
    for k, v in rep.items():
        if k.startswith('variance') or k.startswith('ranking'):
            print(k, json.dumps(v, indent=1, default=str)[:900])
        elif k.startswith('agreement'):
            print(k, {kk: v[kk] for kk in ('alpha_flag', 'alpha_polarity', 'kappa_flag_mean',
                                           'union_rate', 'intersection_rate', 'majority_rate')})


if __name__ == '__main__':
    main()
