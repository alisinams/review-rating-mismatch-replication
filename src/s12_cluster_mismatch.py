"""Where mismatch concentrates: per-cluster Type B rates under every instrument.

Cluster assignments come from the fold-A-selected k-means/MPNet partition of the full
corpus; rates are computed on the stratified samples with design weights. For each
instrument, every cluster is tested against the remaining reviews (two-proportion z-test)
and p-values are adjusted with the Benjamini-Hochberg procedure across clusters and
instruments.
"""
import json, os
import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests
import common as C
import mismatch as M
from s07_rates import instruments, aligned

METHOD = 'kmeans-mpnet'


def zstat(x1, n1, x0, n0):
    p = (x1 + x0) / (n1 + n0)
    se = np.sqrt(p * (1 - p) * (1 / n1 + 1 / n0))
    return (x1 / n1 - x0 / n0) / se if se > 0 else 0.0


def run(ds_full, ds_sample):
    lab = pd.read_parquet(f'{C.PROC}/{ds_full}_clusters.parquet')[['row_id', METHOD]]
    ids, texts, rating, meta = C.load(ds_sample)
    cl = lab.set_index('row_id').reindex(ids)[METHOD].values
    ok = ~pd.isna(cl)
    cl = np.where(ok, cl, -1).astype(int)
    r = np.asarray(rating, float)
    w = meta['w'].values
    rows, pvals = [], []
    names = [i for i in instruments(ds_sample) if ('#' not in i or '#P1' in i) and 'q4' not in i]
    for instr in names:
        sc = aligned(ds_sample, instr, ids)
        if sc['s'].isna().all():
            continue
        A, B = M.flags(sc, rating, instr, 'rule')
        B = np.nan_to_num(B).astype(bool)
        for c in sorted(set(cl[ok])):
            m = (cl == c) & ok
            rest = (~m) & ok
            x1, n1 = B[m].sum(), m.sum()
            x0, n0 = B[rest].sum(), rest.sum()
            z = zstat(x1, n1, x0, n0)
            p = 2 * stats.norm.sf(abs(z))
            rows.append({'dataset': ds_sample, 'instrument': instr, 'cluster': int(c),
                         'n': int(n1), 'rate_B': float(np.sum(w[m] * B[m]) / np.sum(w[m])),
                         'rate_B_unweighted': float(x1 / n1),
                         'rate_B_high': float(B[m & (r >= 4)].mean()) if (m & (r >= 4)).sum() else np.nan,
                         'z': float(z), 'p': float(p)})
    d = pd.DataFrame(rows)
    d['p_bh'] = multipletests(d['p'].values, method='fdr_bh')[1]
    d['elevated'] = (d['p_bh'] < 0.05) & (d['z'] > 0)
    piv = d.pivot_table(index='cluster', columns='instrument', values='rate_B')
    rho = piv.corr(method='spearman').values
    iu = np.triu_indices_from(rho, 1)
    ranks = piv.rank(ascending=False)
    k, n = ranks.shape[1], ranks.shape[0]
    Rj = ranks.sum(1)
    W = float(12 * ((Rj - Rj.mean()) ** 2).sum() / (k ** 2 * (n ** 3 - n)))
    robust = d.groupby('cluster')['elevated'].sum().to_dict()
    summ = {'dataset': ds_sample, 'n_instruments': int(k), 'n_clusters': int(n),
            'spearman_mean': float(np.nanmean(rho[iu])), 'spearman_min': float(np.nanmin(rho[iu])),
            'kendall_W': W, 'clusters_elevated_by_n_instruments': {int(a): int(b) for a, b in robust.items()},
            'rating_by_cluster': {int(c): float(np.sum(w[(cl == c)] * r[(cl == c)]) / np.sum(w[(cl == c)]))
                                  for c in sorted(set(cl[ok]))},
            'share_by_cluster': {int(c): float(np.sum(w[(cl == c)]) / np.sum(w[ok]))
                                 for c in sorted(set(cl[ok]))}}
    return d, summ


if __name__ == '__main__':
    out, rep = [], {}
    for full, samp in (('c1', 'c1s'), ('c2', 'c2s')):
        if os.path.exists(f'{C.PROC}/{full}_clusters.parquet'):
            d, s = run(full, samp)
            out.append(d)
            rep[samp] = s
            print(json.dumps(s, indent=1)[:1500])
    pd.concat(out, ignore_index=True).to_csv('results/cluster_mismatch.csv', index=False)
    json.dump(rep, open('results/cluster_mismatch.json', 'w'), indent=1)
