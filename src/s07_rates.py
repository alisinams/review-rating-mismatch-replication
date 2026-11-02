"""Mismatch rates for every instrument x definition x corpus, with bootstrap intervals."""
import glob, os, re
import numpy as np
import pandas as pd
import common as C
import mismatch as M

POL = re.compile(r'^(?!.*#(C|M)\d).*$')          # polarity instruments (incl. LLM #P prompts)


def instruments(ds):
    out = []
    for p in sorted(glob.glob(f'{C.SCORES}/{ds}__*.parquet')):
        name = os.path.basename(p).split('__', 1)[1][:-len('.parquet')]
        out.append(name)
    return out


def aligned(ds, instr, ids):
    sc = C.load_scores(ds, instr).drop_duplicates('row_id').set_index('row_id')
    sc = sc.reindex(ids)
    return sc


def family(instr):
    base = instr.split('#')[0]
    return C.INSTRUMENTS.get(base, 'llm')


def main():
    rows_c, rows_a = [], []
    for ds in ['c1s', 'c2s', 'c1', 'c2']:
        if not os.path.exists(f'{C.PROC}/{ds}.parquet'):
            continue
        ids, texts, rating, meta = C.load(ds)
        w = meta['w'].values if 'w' in meta.columns else np.ones(len(meta))
        app = meta['app'].values
        stratum = meta['stratum'].values if 'stratum' in meta.columns else np.array(['top20'] * len(meta))
        dup_csa = meta['dup_csa'].values if 'dup_csa' in meta.columns else np.zeros(len(meta), bool)
        for instr in instruments(ds):
            if '#C' in instr or '#M' in instr:
                continue
            sc = aligned(ds, instr, ids)
            if sc['s'].isna().all():
                continue
            for d in M.DEFS:
                A, B = M.flags(sc, rating, instr, d)
                A, B = np.nan_to_num(A).astype(bool), np.nan_to_num(B).astype(bool)
                for dedup, mask in (('reviewId', np.ones(len(ids), bool)), ('content', ~dup_csa)):
                    if dedup == 'content' and 'dup_csa' not in meta.columns:
                        continue
                    for typ, fl in (('A', A), ('B', B), ('any', A | B)):
                        r = M.weighted_rate(fl[mask], w[mask])
                        ci = M.boot_ci(fl[mask], w[mask], app[mask]) if (dedup == 'reviewId' and ds in ('c1s', 'c2s')) else (np.nan,) * 3
                        rows_c.append({'dataset': ds, 'instrument': instr, 'family': family(instr),
                                       'definition': d, 'dedup': dedup, 'type': typ, 'rate': r,
                                       'lo': ci[0], 'hi': ci[1], 'se': ci[2], 'n': int(mask.sum())})
                if 's' in sc:
                    for a in pd.unique(app):
                        m = app == a
                        rows_a.append({'dataset': ds, 'instrument': instr, 'family': family(instr),
                                       'definition': d, 'app': a, 'stratum': stratum[m][0],
                                       'rate_any': float((A | B)[m].mean()), 'rate_A': float(A[m].mean()),
                                       'rate_B': float(B[m].mean()), 'n': int(m.sum())})
            print(f'{ds} {instr} done', flush=True)
    pd.DataFrame(rows_c).to_csv('results/rates_corpus.csv', index=False)
    pd.DataFrame(rows_a).to_csv('results/rates_app.csv', index=False)
    print('wrote', len(rows_c), 'corpus rows,', len(rows_a), 'app rows')

    # LLM judgement tasks: direct contradiction judgement and complaint presence
    rows_j = []
    for ds in ['c1s', 'c2s', 'aware_rev']:
        if not os.path.exists(f'{C.PROC}/{ds}.parquet'):
            continue
        ids, texts, rating, meta = C.load(ds)
        w = meta['w'].values if 'w' in meta.columns else np.ones(len(meta))
        app = meta['app'].values if 'app' in meta.columns else np.array(['NA'] * len(meta))
        for instr in instruments(ds):
            if '#C' not in instr and '#M' not in instr:
                continue
            sc = aligned(ds, instr, ids)
            p = sc['s'].values
            valid = ~np.isnan(p)
            flag = np.nan_to_num(p) >= 0.5
            kind = 'judge' if '#M' in instr else 'complaint'
            sel = {'all': valid, 'high': valid & (np.asarray(rating) >= 4),
                   'low': valid & (np.asarray(rating) <= 2)}
            for sname, m in sel.items():
                if m.sum() < 30:
                    continue
                r = M.weighted_rate(flag[m], w[m])
                ci = M.boot_ci(flag[m], w[m], app[m])
                rows_j.append({'dataset': ds, 'instrument': instr, 'task': kind, 'subset': sname,
                               'rate': r, 'lo': ci[0], 'hi': ci[1], 'n': int(m.sum())})
    pd.DataFrame(rows_j).to_csv('results/rates_judge.csv', index=False)
    print('wrote', len(rows_j), 'judge rows')


if __name__ == '__main__':
    main()
