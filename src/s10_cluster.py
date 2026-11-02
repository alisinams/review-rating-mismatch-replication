"""Thematic structure: encoder and clustering benchmark with a selection/test split.

Fold A (50%) is used for every choice that involves looking at the data (number of
clusters, hyper-parameters); fold B carries all reported associations, which removes
the circularity of selecting a representation on rating-related criteria and then
testing rating association on the same rows.
"""
import json, os, sys, time
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.cluster import MiniBatchKMeans, HDBSCAN
from sklearn.decomposition import LatentDirichletAllocation
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
from sklearn.metrics import adjusted_rand_score, silhouette_score
import common as C

EMB = {'mpnet': 'sentence-transformers/all-mpnet-base-v2',
       'minilm': 'sentence-transformers/all-MiniLM-L6-v2',
       'e5': 'intfloat/e5-large-v2',
       'bge': 'BAAI/bge-large-en-v1.5'}
SEED = 42


def choose_k(path='results/k_sweep_c1.csv'):
    """Pre-specified rule: mean of min-max scaled silhouette, bootstrap ARI and NPMI on fold A."""
    d = pd.read_csv(path)
    z = sum((d[c] - d[c].min()) / (d[c].max() - d[c].min()) for c in ('silhouette', 'ari_stability', 'npmi')) / 3
    d['composite'] = z
    d.to_csv(path, index=False)
    return int(d.loc[z.idxmax(), 'k'])


K = 16
EMB_DIR = 'data/emb'
os.makedirs(EMB_DIR, exist_ok=True)


def embed(ds, name):
    path = f'{EMB_DIR}/{ds}__{name}.npy'
    if os.path.exists(path):
        return np.load(path)
    from sentence_transformers import SentenceTransformer
    ids, texts, _, _ = C.load(ds)
    m = SentenceTransformer(C.resolve(EMB[name]), device='cuda')
    m.max_seq_length = 128
    pre = 'query: ' if name == 'e5' else ''
    t0 = time.time()
    v = m.encode([pre + str(t) for t in texts], batch_size=128, normalize_embeddings=True,
                 show_progress_bar=False, convert_to_numpy=True).astype('float32')
    print(f'  embedded {ds} {name} {v.shape} in {time.time() - t0:.0f}s', flush=True)
    np.save(path, v)
    del m
    import torch
    torch.cuda.empty_cache()
    return v


def folds(n, seed=SEED):
    rng = np.random.default_rng(seed)
    f = rng.integers(0, 2, n)
    return f == 0, f == 1


def ctfidf_terms(texts, labels, topn=10, max_features=40000):
    """Class-based TF-IDF top terms per cluster."""
    cv = CountVectorizer(min_df=5, max_features=max_features, stop_words='english')
    X = cv.fit_transform(texts)
    vocab = np.array(cv.get_feature_names_out())
    out = {}
    tot = np.asarray(X.sum(0)).ravel() + 1
    n_docs = X.shape[0]
    for c in np.unique(labels):
        if c < 0:
            continue
        m = labels == c
        tf = np.asarray(X[m].sum(0)).ravel()
        tf = tf / max(tf.sum(), 1)
        idf = np.log(1 + n_docs / tot)
        sc = tf * idf
        out[int(c)] = list(vocab[np.argsort(-sc)[:topn]])
    return out


def npmi(topics, texts):
    from gensim.corpora import Dictionary
    from gensim.models import CoherenceModel
    toks = [t.lower().split() for t in texts]
    d = Dictionary(toks)
    d.filter_extremes(no_below=5, no_above=0.5)
    tp = [[w for w in ws if w in d.token2id] for ws in topics.values()]
    tp = [t for t in tp if len(t) >= 3]
    if not tp:
        return float('nan')
    cm = CoherenceModel(topics=tp, texts=toks, dictionary=d, coherence='c_npmi', topn=10,
                        processes=1)
    return float(cm.get_coherence())


def diversity(topics):
    words = [w for ws in topics.values() for w in ws]
    return len(set(words)) / max(len(words), 1)


def eps2(labels, rating):
    groups = [rating[labels == c] for c in np.unique(labels) if c >= 0 and (labels == c).sum() > 1]
    H = stats.kruskal(*groups).statistic
    n = sum(len(g) for g in groups)
    k = len(groups)
    return float((H - k + 1) / (n - k)), float(H)


def cramers_v(labels, rating):
    tab = pd.crosstab(labels, rating)
    chi2 = stats.chi2_contingency(tab)[0]
    n = tab.values.sum()
    return float(np.sqrt(chi2 / (n * (min(tab.shape) - 1)))), float(chi2), int(
        (tab.shape[0] - 1) * (tab.shape[1] - 1))


def fit_partition(method, mats, texts, k=K, seed=SEED):
    """Return labels for all rows plus a predict function where available."""
    if method.startswith('kmeans-'):
        key = method.split('-', 1)[1]
        if key == 'tfidf':
            vec = TfidfVectorizer(max_features=20000, ngram_range=(1, 2), min_df=5, sublinear_tf=True)
            X = vec.fit_transform(texts)
        else:
            X = mats[key]
        km = MiniBatchKMeans(n_clusters=k, random_state=seed, n_init=10, batch_size=2048).fit(X)
        return km.labels_, (lambda Z: km.predict(Z)), X
    if method == 'lda':
        cv = CountVectorizer(max_features=20000, min_df=5, stop_words='english')
        X = cv.fit_transform(texts)
        lda = LatentDirichletAllocation(n_components=k, random_state=seed, learning_method='online',
                                        batch_size=4096, max_iter=10)
        W = lda.fit_transform(X)
        return W.argmax(1), None, X
    if method == 'umap-hdbscan':
        import umap
        red = umap.UMAP(n_components=5, n_neighbors=15, min_dist=0.0, metric='cosine',
                        random_state=seed).fit_transform(mats['mpnet'])
        hd = HDBSCAN(min_cluster_size=max(50, int(0.004 * len(red))), metric='euclidean').fit(red)
        return hd.labels_, None, red
    raise KeyError(method)


ENC_BY_DS = {'c1': ['mpnet', 'minilm', 'e5', 'bge'], 'c2': ['mpnet', 'minilm']}


def evaluate(ds, methods, k=K):
    ids, texts, rating, meta = C.load(ds)
    rating = np.asarray(rating, float)
    encs = ENC_BY_DS.get(ds, list(EMB))
    methods = [m for m in methods if not m.startswith('kmeans-') or m.split('-', 1)[1] in encs + ['tfidf']]
    mats = {n: embed(ds, n) for n in encs}
    A, B = folds(len(ids))
    rows, labels_store = [], {}
    for method in methods:
        t0 = time.time()
        lab, pred, X = fit_partition(method, mats, list(texts), k=k)
        labels_store[method] = lab
        lb = lab[B]
        sub = np.random.default_rng(SEED).choice(np.flatnonzero(B), size=min(10000, B.sum()),
                                                 replace=False)
        sil = float(silhouette_score(mats['mpnet'][sub], lab[sub], metric='cosine')) \
            if len(np.unique(lab[sub])) > 1 else float('nan')
        tb = [str(t) for t in np.asarray(texts)[B]]
        topics = ctfidf_terms(tb, lb)
        e2, H = eps2(lb, rating[B])
        v, chi2, dfree = cramers_v(lb, rating[B])
        # stability: refit on bootstrap resamples of fold A, compare assignments on a common subset
        aris = []
        if method.startswith('kmeans-'):
            common = np.flatnonzero(B)[:20000]
            base = lab[common]
            for s in range(5):
                rng = np.random.default_rng(1000 + s)
                idx = rng.choice(np.flatnonzero(A), size=int(0.8 * A.sum()), replace=True)
                if method.split('-', 1)[1] == 'tfidf':
                    vec = TfidfVectorizer(max_features=20000, ngram_range=(1, 2), min_df=5,
                                          sublinear_tf=True)
                    Xa = vec.fit_transform([str(texts[i]) for i in idx])
                    km = MiniBatchKMeans(n_clusters=k, random_state=s, n_init=3,
                                         batch_size=2048).fit(Xa)
                    Xc = vec.transform([str(texts[i]) for i in common])
                else:
                    Xa = mats[method.split('-', 1)[1]][idx]
                    km = MiniBatchKMeans(n_clusters=k, random_state=s, n_init=3,
                                         batch_size=2048).fit(Xa)
                    Xc = mats[method.split('-', 1)[1]][common]
                aris.append(adjusted_rand_score(base, km.predict(Xc)))
        rows.append({'dataset': ds, 'method': method, 'k_eff': int(len(np.unique(lb[lb >= 0]))),
                     'noise_share': float((lb < 0).mean()), 'silhouette_mpnet': sil,
                     'npmi': npmi(topics, tb), 'diversity': diversity(topics),
                     'eps2_rating': e2, 'kruskal_H': H, 'cramers_v': v, 'chi2': chi2, 'df': dfree,
                     'ari_stability_mean': float(np.mean(aris)) if aris else float('nan'),
                     'ari_stability_sd': float(np.std(aris)) if aris else float('nan'),
                     'seconds': round(time.time() - t0, 1),
                     'largest_cluster': float(pd.Series(lb[lb >= 0]).value_counts(normalize=True).max()),
                     'smallest_cluster': float(pd.Series(lb[lb >= 0]).value_counts(normalize=True).min())})
        json.dump(topics, open(f'results/topics_{ds}_{method}.json', 'w'), indent=1)
        print(rows[-1], flush=True)
    np.savez_compressed(f'results/labels_{ds}.npz', **{m: v for m, v in labels_store.items()})
    pd.DataFrame({'row_id': ids, **{m: v for m, v in labels_store.items()}}).to_parquet(
        f'{C.PROC}/{ds}_clusters.parquet', index=False)
    return pd.DataFrame(rows)


def k_sweep(ds, name='mpnet', ks=range(4, 21)):
    ids, texts, rating, meta = C.load(ds)
    X = embed(ds, name)
    A, B = folds(len(ids))
    out = []
    for k in ks:
        km = MiniBatchKMeans(n_clusters=k, random_state=SEED, n_init=10, batch_size=2048).fit(X[A])
        lab = km.predict(X)
        sub = np.random.default_rng(SEED).choice(np.flatnonzero(A), size=min(10000, A.sum()),
                                                 replace=False)
        sil = float(silhouette_score(X[sub], lab[sub], metric='cosine'))
        aris = []
        common = np.flatnonzero(A)[:20000]
        for s in range(5):
            rng = np.random.default_rng(2000 + s)
            idx = rng.choice(np.flatnonzero(A), size=int(0.8 * A.sum()), replace=True)
            k2 = MiniBatchKMeans(n_clusters=k, random_state=s, n_init=3, batch_size=2048).fit(X[idx])
            aris.append(adjusted_rand_score(lab[common], k2.predict(X[common])))
        tb = [str(t) for t in np.asarray(texts)[A]]
        topics = ctfidf_terms(tb, lab[A])
        out.append({'k': k, 'inertia': float(km.inertia_), 'silhouette': sil,
                    'ari_stability': float(np.mean(aris)), 'npmi': npmi(topics, tb),
                    'diversity': diversity(topics),
                    'smallest': float(pd.Series(lab[A]).value_counts(normalize=True).min())})
        print(out[-1], flush=True)
    d = pd.DataFrame(out)
    d.to_csv(f'results/k_sweep_{ds}.csv', index=False)
    return d


if __name__ == '__main__':
    methods = ['kmeans-mpnet', 'kmeans-minilm', 'kmeans-e5', 'kmeans-bge', 'kmeans-tfidf', 'lda',
               'umap-hdbscan']
    todo = sys.argv[1:] or ['c1', 'c2']
    tabs = []
    if not os.path.exists('results/k_sweep_c1.csv'):
        k_sweep('c1')
    K = choose_k()
    print('selected k =', K, flush=True)
    for ds in todo:
        if not os.path.exists(f'{C.PROC}/{ds}.parquet'):
            continue
        tabs.append(evaluate(ds, methods, k=K))
        out = pd.concat(tabs, ignore_index=True)
        if os.path.exists('results/cluster_benchmark.csv'):
            old = pd.read_csv('results/cluster_benchmark.csv')
            old = old[~old.dataset.isin(out.dataset.unique())]
            out = pd.concat([old, out], ignore_index=True)
        out.to_csv('results/cluster_benchmark.csv', index=False)
