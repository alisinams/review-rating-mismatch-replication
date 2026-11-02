"""Draw the stratified analysis samples that every instrument is scored on.

Allocation is equal per app so that app-level rates are estimated with comparable
precision; corpus-level rates are recovered with design weights w = N_app / n_app.
"""
import numpy as np
import pandas as pd
import common as C

TARGET = 30000


def build(corpus):
    df = pd.read_parquet(f'{C.PROC}/{corpus}.parquet')
    df = df[df['keep_rid']].reset_index(drop=True)
    apps = sorted(df['app'].unique())
    per = int(np.ceil(TARGET / len(apps)))
    rng = np.random.default_rng(C.SEED)
    parts = []
    for a in apps:
        sub = df[df['app'] == a]
        n = min(per, len(sub))
        take = sub.iloc[rng.choice(len(sub), size=n, replace=False)].copy()
        take['w'] = len(sub) / n
        take['N_app'] = len(sub)
        parts.append(take)
    out = pd.concat(parts, ignore_index=True)
    keep = ['reviewId', 'app', 'score', 'content', 'content_clean', 'n_words', 'corpus', 'w', 'N_app',
            'dup_csa', 'lang_prob']
    for c in ['at', 'reviewCreatedVersion', 'thumbsUpCount', 'has_reply', 'stratum', 'appId']:
        if c in out.columns:
            keep.append(c)
    out = out[keep]
    out.to_parquet(f'{C.PROC}/{corpus}s.parquet', index=False)
    print(corpus, 'sample', len(out), 'apps', len(apps), 'per app', per,
          'rating dist', out['score'].value_counts(normalize=True).sort_index().round(3).to_dict())
    return len(out)


if __name__ == '__main__':
    import sys
    for c in (sys.argv[1:] or ['c1', 'c2']):
        build(c)
