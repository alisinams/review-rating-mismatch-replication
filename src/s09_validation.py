"""Human-grounded validation, calibration and prevalence correction.

Validation sources (no new annotation):
  ct        crowd labels of short Google Play / App Store reviews (test split);
            technical-issue reviews count as negative text (primary transport source)
  ct_strict same, technical-issue reviews excluded
  aware_hi  human sentence polarity from 4-5 star AWARE reviews (sensitivity source for Type B)
  aware_lo  human sentence polarity from 1-2 star AWARE reviews (sensitivity source for Type A)

Prevalence estimators on the Google Play samples (decision-rule definition):
  CC   classify and count
  ACC  adjusted classify and count (Rogan-Gladen), stratum-specific: Type B uses the
       error rates of the negative decision, Type A those of the positive decision
  PCC  probabilistic classify and count
  PACC probabilistic adjusted classify and count
"""
import json, os
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, matthews_corrcoef, balanced_accuracy_score
import common as C
import mismatch as M
from s07_rates import instruments, aligned, family

ALPHA = 0.10
BOOTS = {}                     # bootstrap replicates per (dataset, instrument, scheme), paired across instruments
POL = lambda i: ('#C' not in i and '#M' not in i and ('#' not in i or '#P1' in i))

SOURCES = {
    'ct': ('covid', {'negative': -1, 'technical': -1, 'positive': 1}, lambda m: m['split'] == 'test'),
    'ct_strict': ('covid', {'negative': -1, 'positive': 1}, lambda m: m['split'] == 'test'),
    'aware': ('aware_sent', {'negative': -1, 'positive': 1}, None),
    'aware_hi': ('aware_sent', {'negative': -1, 'positive': 1}, lambda m: m['rating'] >= 4),
    'aware_lo': ('aware_sent', {'negative': -1, 'positive': 1}, lambda m: m['rating'] <= 2),
}
SCHEMES = {'ct': ('ct', 'ct'), 'ct_strict': ('ct_strict', 'ct_strict'), 'aware_strat': ('aware_hi', 'aware_lo')}


def ece(p, y, bins=15):
    p, y = np.asarray(p, float), np.asarray(y, float)
    edges = np.linspace(0, 1, bins + 1)
    e, n = 0.0, len(p)
    for i in range(bins):
        m = (p >= edges[i]) & (p <= edges[i + 1]) if i == 0 else (p > edges[i]) & (p <= edges[i + 1])
        if m.sum():
            e += m.sum() / n * abs(y[m].mean() - p[m].mean())
    return float(e)


def val_items(src, instr):
    """Human polarity (-1/+1), instrument decision, and probabilities on polar items."""
    ds, hmap, restrict = SOURCES[src]
    ids, texts, rating, meta = C.load(ds)
    y = meta['human'].map(hmap).values
    keep = ~pd.isna(y)
    if restrict is not None:
        keep &= np.asarray(restrict(meta), bool)
    if not C.have(ds, instr):
        return None
    sc = aligned(ds, instr, ids)
    keep &= ~sc['s'].isna().values
    if keep.sum() < 50:
        return None
    lab = M.labels(sc.fillna(0), instr)
    return (y[keep].astype(int), lab[keep], np.clip(sc['p_neg'].values[keep], 0, 1),
            np.clip(sc['p_pos'].values[keep], 0, 1))


def rates(y, lab, pn, pp):
    neg, pos = y == -1, y == 1
    m = lambda a, b: float(a[b].mean()) if b.sum() else np.nan
    return {'tpr_neg': m(lab == -1, neg), 'fpr_neg': m(lab == -1, pos),
            'tpr_pos': m(lab == 1, pos), 'fpr_pos': m(lab == 1, neg),
            'e_pn_neg': m(pn, neg), 'e_pn_pos': m(pn, pos), 'e_pp_pos': m(pp, pos), 'e_pp_neg': m(pp, neg),
            'n': int(len(y)), 'share_neg': float(neg.mean())}


def polarity_table(src):
    out = {}
    ds = SOURCES[src][0]
    for instr in instruments(ds):
        if not POL(instr):
            continue
        it = val_items(src, instr)
        if it is None:
            continue
        y, lab, pn, pp = it
        b = np.where(lab >= 0, 1, -1)
        r = rates(y, lab, pn, pp)
        r.update({'family': family(instr), 'acc_binary': float((lab == y).mean()),
                  'macro_f1_binary': float(f1_score(y, b, average='macro')),
                  'balanced_acc': float(balanced_accuracy_score(y, b)),
                  'mcc': float(matthews_corrcoef(y, b)), 'neutral_share': float((lab == 0).mean()),
                  'ece_neg': ece(pn, (y == -1).astype(float))})
        out[instr] = r
    return out


def contradiction_eval(definition='rule'):
    """Detection of human-labelled polarity/rating contradictions (AWARE sentences)."""
    ids, texts, rating, meta = C.load('aware_sent')
    hum = meta['human'].values
    r = np.asarray(rating, float)
    H = ((hum == 'negative') & (r >= 4)) | ((hum == 'positive') & (r <= 2))
    elig = np.isin(hum, ['negative', 'positive']) & ((r >= 4) | (r <= 2))
    rows = {}
    for instr in instruments('aware_sent'):
        if not POL(instr):
            continue
        sc = aligned('aware_sent', instr, ids)
        if sc['s'].isna().all():
            continue
        A, B = M.flags(sc, rating, instr, definition)
        F = (np.nan_to_num(A) | np.nan_to_num(B)).astype(bool)[elig]
        Ht = H[elig]
        tp, fp, fn = int((F & Ht).sum()), int((F & ~Ht).sum()), int((~F & Ht).sum())
        rows[instr] = {'family': family(instr), 'n': int(elig.sum()), 'human_prevalence': float(Ht.mean()),
                       'instrument_prevalence': float(F.mean()), 'precision': tp / max(tp + fp, 1),
                       'recall': tp / max(tp + fn, 1), 'f1': 2 * tp / max(2 * tp + fp + fn, 1),
                       'bias_pp': float(100 * (F.mean() - Ht.mean()))}
    return rows


def judge_eval():
    """Review-level contradiction on AWARE reviews: direct LLM judgement (task M) versus the
    decision-rule flags of every polarity instrument, both scored against the human sentence labels.

    A review contradicts its rating when negative sentences outnumber positive ones in a 4-5 star
    review, or the reverse in a 1-2 star review (dominant); the scoped variant needs one such sentence."""
    ids, texts, rating, meta = C.load('aware_rev')
    r = np.asarray(rating, float)
    npos, nneg = meta['n_pos'].values, meta['n_neg'].values
    elig = ((r >= 4) | (r <= 2)) & (npos + nneg > 0)
    truth = {'dominant': ((r >= 4) & (nneg > npos)) | ((r <= 2) & (npos > nneg)),
             'any': ((r >= 4) & (nneg > 0)) | ((r <= 2) & (npos > 0))}
    rows = {}
    for instr in instruments('aware_rev'):
        sc = aligned('aware_rev', instr, ids)
        if '#M1' in instr:
            F = sc['s'].values >= 0.5
            ok = elig & ~np.isnan(sc['s'].values)
        elif POL(instr):
            if sc['s'].isna().all():
                continue
            A, B = M.flags(sc, rating, instr, 'rule')
            F = (np.nan_to_num(A) | np.nan_to_num(B)).astype(bool)
            ok = elig & ~sc['s'].isna().values
        else:
            continue
        row = {'family': family(instr), 'n': int(ok.sum()), 'instrument_prevalence': float(F[ok].mean())}
        # flag rates on reviews whose human-labeled sentences agree with the rating (consistent) or oppose it
        lo_cons, hi_cons = ok & (r <= 2) & (nneg > npos), ok & (r >= 4) & (npos > nneg)
        lo_contr, hi_contr = ok & (r <= 2) & (npos > nneg), ok & (r >= 4) & (nneg > npos)
        row['flag_rate'] = {k: (float(F[m].mean()) if m.sum() else None) for k, m in
                            (('low_consistent', lo_cons), ('high_consistent', hi_cons),
                             ('low_contradictory', lo_contr), ('high_contradictory', hi_contr))}
        row['flag_rate_n'] = {k: int(m.sum()) for k, m in (('low_consistent', lo_cons), ('high_consistent', hi_cons),
                                                            ('low_contradictory', lo_contr),
                                                            ('high_contradictory', hi_contr))}
        full = ok & (meta['cov'].values >= 0.9)            # reviews whose sentences are almost all annotated
        for tname, H, m in (('dominant', truth['dominant'], ok), ('any', truth['any'], ok),
                            ('dominant_full', truth['dominant'], full)):
            f, h = F[m], H[m]
            tp, fp, fn = int((f & h).sum()), int((f & ~h).sum()), int((~f & h).sum())
            row[tname] = {'n': int(m.sum()), 'human_prevalence': float(h.mean()), 'instrument_prevalence': float(f.mean()),
                          'precision': tp / max(tp + fp, 1), 'recall': tp / max(tp + fn, 1),
                          'f1': 2 * tp / max(2 * tp + fp + fn, 1)}
        rows[instr] = row
    return rows


def corpus_parts(ds, instr):
    ids, texts, rating, meta = C.load(ds)
    w = meta['w'].values if 'w' in meta.columns else np.ones(len(meta))
    sc = aligned(ds, instr, ids)
    A, B = M.flags(sc, rating, instr, 'rule')
    r = np.asarray(rating, float)
    return dict(w=w, app=meta['app'].values, hi=r >= 4, lo=r <= 2, A=np.nan_to_num(A).astype(float),
                B=np.nan_to_num(B).astype(float), pn=np.nan_to_num(sc['p_neg'].values),
                pp=np.nan_to_num(sc['p_pos'].values))


def estimate(P, idx, vB, vA):
    """All four estimators for one corpus resample `idx` and validation rates vB, vA."""
    w, hi, lo = P['w'][idx], P['hi'][idx], P['lo'][idx]
    wm = lambda x, m: float(np.sum(w[m] * x[idx][m]) / max(np.sum(w[m]), 1e-12))
    whi, wlo = np.sum(w[hi]) / np.sum(w), np.sum(w[lo]) / np.sum(w)
    ccB, ccA = wm(P['B'], hi), wm(P['A'], lo)
    pccB, pccA = wm(P['pn'], hi), wm(P['pp'], lo)
    cl = lambda x: float(np.clip(x, 0, 1)) if np.isfinite(x) else np.nan
    accB = cl((ccB - vB['fpr_neg']) / max(vB['tpr_neg'] - vB['fpr_neg'], 1e-6))
    accA = cl((ccA - vA['fpr_pos']) / max(vA['tpr_pos'] - vA['fpr_pos'], 1e-6))
    paccB = cl((pccB - vB['e_pn_pos']) / max(vB['e_pn_neg'] - vB['e_pn_pos'], 1e-6))
    paccA = cl((pccA - vA['e_pp_neg']) / max(vA['e_pp_pos'] - vA['e_pp_neg'], 1e-6))
    return {'CC': whi * ccB + wlo * ccA, 'CC_B': ccB, 'CC_A': ccA, 'PCC': whi * pccB + wlo * pccA,
            'ACC': whi * accB + wlo * accA, 'ACC_B': accB, 'ACC_A': accA,
            'PACC': whi * paccB + wlo * paccA, 'PACC_B': paccB, 'PACC_A': paccA,
            'den_B': vB['tpr_neg'] - vB['fpr_neg'], 'den_A': vA['tpr_pos'] - vA['fpr_pos']}


def quantify(ds, instr, scheme, reps=400, seed=7):
    srcB, srcA = SCHEMES[scheme]
    itB, itA = val_items(srcB, instr), val_items(srcA, instr)
    if itB is None or itA is None:
        return None
    P = corpus_parts(ds, instr)
    full = np.arange(len(P['w']))
    point = estimate(P, full, rates(*itB), rates(*itA))
    rng = np.random.default_rng(seed)
    idx_app = [np.flatnonzero(P['app'] == a) for a in pd.unique(P['app'])]
    boots = {k: [] for k in ('ACC', 'PACC', 'CC')}
    for _ in range(reps):
        bs = np.concatenate([rng.choice(ix, len(ix), replace=True) for ix in idx_app])
        jb = rng.integers(0, len(itB[0]), len(itB[0]))
        vB = rates(*(a[jb] for a in itB))
        if srcA == srcB:
            vA = vB                                   # one validation set serves both types
        else:
            ja = rng.integers(0, len(itA[0]), len(itA[0]))
            vA = rates(*(a[ja] for a in itA))
        e = estimate(P, bs, vB, vA)
        for k in boots:
            boots[k].append(e[k])
    BOOTS[f'{ds}|{instr}|{scheme}'] = np.array([boots['CC'], boots['ACC']], float)
    for k, v in boots.items():
        v = np.array(v, float)
        point[f'{k}_lo'] = float(np.nanquantile(v, ALPHA / 2))
        point[f'{k}_hi'] = float(np.nanquantile(v, 1 - ALPHA / 2))
    point.update({'dataset': ds, 'instrument': instr, 'family': family(instr), 'scheme': scheme})
    return point


def conformal(ds_corpus, instr, src='ct', alpha=ALPHA, seed=11):
    """Split-conformal selective flags calibrated on a human-labelled source."""
    it = val_items(src, instr)
    if it is None:
        return None
    y, lab, pn, pp = it
    p = np.stack([pn, pp], 1)
    p = p / np.clip(p.sum(1, keepdims=True), 1e-9, None)
    yt = (y == 1).astype(int)
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(yt))
    cal, tst = idx[: len(idx) // 2], idx[len(idx) // 2:]
    s = 1 - p[cal, yt[cal]]
    n = len(cal)
    q = float(np.quantile(s, min(np.ceil((n + 1) * (1 - alpha)) / n, 1.0), method='higher'))
    ins = (1 - p[tst]) <= q
    cover = float(ins[np.arange(len(tst)), yt[tst]].mean())
    aw = val_items('aware', instr)
    cov_aw = np.nan
    if aw is not None:
        pa = np.stack([aw[2], aw[3]], 1)
        pa = pa / np.clip(pa.sum(1, keepdims=True), 1e-9, None)
        ia = (1 - pa) <= q
        cov_aw = float(ia[np.arange(len(aw[0])), (aw[0] == 1).astype(int)].mean())
    ids, texts, rating, meta = C.load(ds_corpus)
    sc = aligned(ds_corpus, instr, ids)
    cp = np.stack([sc['p_neg'].values, sc['p_pos'].values], 1)
    cp = cp / np.clip(cp.sum(1, keepdims=True), 1e-9, None)
    cin = (1 - cp) <= q
    r = np.asarray(rating, float)
    w = meta['w'].values
    sn, sp = cin[:, 0] & ~cin[:, 1], cin[:, 1] & ~cin[:, 0]
    unc = (cin.sum(1) != 1) & ((r >= 4) | (r <= 2))
    mm = (sn & (r >= 4)) | (sp & (r <= 2))
    return {'dataset': ds_corpus, 'instrument': instr, 'q': q, 'coverage_ct_holdout': cover,
            'coverage_aware': cov_aw, 'mean_set_size_ct': float(ins.sum(1).mean()),
            'certain_mismatch': float(np.sum(w * mm) / w.sum()), 'uncertain_share': float(np.sum(w * unc) / w.sum())}


def dawid_skene(labels, K=3, iters=300, tol=1e-8):
    A, N = labels.shape
    T = np.zeros((N, K))
    for a in range(A):
        T[np.arange(N), labels[a]] += 1
    T /= T.sum(1, keepdims=True)
    prev = T.mean(0)
    for _ in range(iters):
        conf = np.full((A, K, K), 0.01)
        for a in range(A):
            for j in range(K):
                conf[a, :, j] += T[labels[a] == j].sum(0)
        conf /= conf.sum(2, keepdims=True)
        logT = np.tile(np.log(prev + 1e-12), (N, 1))
        for a in range(A):
            logT += np.log(conf[a][:, labels[a]].T + 1e-12)
        logT -= logT.max(1, keepdims=True)
        T = np.exp(logT)
        T /= T.sum(1, keepdims=True)
        new = T.mean(0)
        if np.abs(new - prev).max() < tol:
            prev = new
            break
        prev = new
    return prev, conf, T


def main():
    rep = {}
    for src in SOURCES:
        rep[f'polarity_{src}'] = polarity_table(src)
    rep['contradiction_aware_sent'] = contradiction_eval()
    rep['judge_aware_rev'] = judge_eval()
    rows = []
    for ds in ['c1s', 'c2s']:
        for instr in instruments(ds):
            if not POL(instr):
                continue
            for scheme in SCHEMES:
                q = quantify(ds, instr, scheme)
                if q is not None:
                    rows.append(q)
        print('quantified', ds, flush=True)
    Q = pd.DataFrame(rows)
    Q.to_csv('results/quantification.csv', index=False)
    np.savez_compressed('results/quant_boot.npz', **{k.replace('#', '__').replace('|', '--'): v for k, v in BOOTS.items()})
    sp = {}
    main_instr = [i for i in Q.instrument.unique() if i != 'olmo2-1b-q4#P1']
    for (ds, sch), g in Q[Q.instrument.isin(main_instr)].groupby(['dataset', 'scheme']):
        for est in ['CC', 'PCC', 'ACC', 'PACC', 'CC_B', 'ACC_B']:
            v = g[est].dropna()
            sp[f'{ds}|{sch}|{est}'] = {'min': float(v.min()), 'max': float(v.max()), 'median': float(v.median()),
                                       'sd': float(v.std(ddof=1)), 'iqr': float(v.quantile(.75) - v.quantile(.25)),
                                       'n': int(len(v)), 'n_zero': int((v <= 1e-9).sum())}
    rep['quantification_spread'] = sp
    conf = []
    for ds in ['c1s', 'c2s']:
        for instr in instruments(ds):
            if POL(instr):
                c = conformal(ds, instr)
                if c:
                    conf.append(c)
    pd.DataFrame(conf).to_csv('results/conformal.csv', index=False)
    from s08_variance import flag_matrix
    ls = {}
    for ds in ['c1s', 'c2s', 'aware_sent']:
        names, F, L, meta, rating = flag_matrix(ds)
        keep = [i for i, n in enumerate(names) if n != 'olmo2-1b-q4#P1']
        prev, cm, T = dawid_skene((L[keep] + 1).astype(int))
        ent = {'instruments': [names[i] for i in keep], 'prevalence_neg_neu_pos': prev.tolist()}
        lat = T.argmax(1) - 1
        if ds == 'aware_sent':
            y = meta['human'].values
            sel = np.isin(y, ['negative', 'positive'])
            ent['accuracy_vs_human_polar'] = float((lat[sel] == np.where(y[sel] == 'negative', -1, 1)).mean())
            r = np.asarray(rating, float)
            H = ((y == 'negative') & (r >= 4)) | ((y == 'positive') & (r <= 2))
            el = sel & ((r >= 4) | (r <= 2))
            D = ((lat == -1) & (r >= 4)) | ((lat == 1) & (r <= 2))
            ent['contradiction_f1'] = float(2 * (D & H)[el].sum() / max(D[el].sum() + H[el].sum(), 1))
        else:
            r = np.asarray(rating, float)
            w = meta['w'].values
            D = ((lat == -1) & (r >= 4)) | ((lat == 1) & (r <= 2))
            ent['mismatch_rate'] = float(np.sum(w * D) / w.sum())
            ent['typeB_rate'] = float(np.sum(w * ((lat == -1) & (r >= 4))) / w.sum())
            ent['typeA_rate'] = float(np.sum(w * ((lat == 1) & (r <= 2))) / w.sum())
        ls[ds] = ent
    rep['latent_class'] = ls
    json.dump(rep, open('results/validation.json', 'w'), indent=1, default=str)
    print(json.dumps(rep['quantification_spread'], indent=1)[:3000])
    print(json.dumps(ls, indent=1, default=str)[:1500])


if __name__ == '__main__':
    main()
