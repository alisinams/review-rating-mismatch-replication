"""Print top terms, size, mean rating and central example reviews per cluster (for naming)."""
import json, sys
import numpy as np
import pandas as pd
import common as C

ds = sys.argv[1] if len(sys.argv) > 1 else 'c1'
lab = pd.read_parquet(f'{C.PROC}/{ds}_clusters.parquet')
ids, texts, rating, meta = C.load(ds)
cl = lab['kmeans-mpnet'].values
emb = np.load(f'data/emb/{ds}__mpnet.npy')
topics = json.load(open(f'results/topics_{ds}_kmeans-mpnet.json'))
r = np.asarray(rating, float)
for c in sorted(set(cl)):
    m = cl == c
    cen = emb[m].mean(0)
    cen /= np.linalg.norm(cen)
    sims = emb[m] @ cen
    idx = np.flatnonzero(m)[np.argsort(-sims)]
    ex = [str(texts[i])[:90].replace('\n', ' ') for i in idx if 4 <= len(str(texts[i]).split()) <= 18][:4]
    print(f'== {c}  share {m.mean():.3f}  mean star {r[m].mean():.2f}  terms: {", ".join(topics.get(str(c), [])[:10])}')
    for e in ex:
        print('     -', e)
