"""Shared helpers: dataset access and score bookkeeping."""
import os
import numpy as np
import pandas as pd

PROC, RES, SCORES = 'data/processed', 'results', 'data/scores'
os.makedirs(SCORES, exist_ok=True)
SEED = 42

# datasets scored by every instrument
DATASETS = ['c1s', 'c2s', 'aware_sent', 'aware_rev', 'covid']
FULL_DATASETS = ['c1', 'c2']          # full corpora (cheap instruments only)


def resolve(model_id):
    """Prefer a locally downloaded copy of a Hugging Face repo."""
    local = os.path.join('models', 'hf', model_id.replace('/', '__'))
    return local if os.path.isdir(local) else model_id


def _corpus(name):
    df = pd.read_parquet(f'{PROC}/{name}.parquet')
    df = df[df['keep_rid']].reset_index(drop=True)
    return df


def load(ds):
    """Return (ids, texts, ratings, meta_df)."""
    if ds in ('c1', 'c2'):
        df = _corpus(ds)
        return df['reviewId'].values, df['content'].values, df['score'].values, df
    if ds in ('c1s', 'c2s'):
        df = pd.read_parquet(f'{PROC}/{ds}.parquet')
        return df['reviewId'].values, df['content'].values, df['score'].values, df
    if ds == 'ps':
        df = pd.read_parquet(f'{PROC}/ps.parquet')
        return df['reviewId'].values, df['content'].values, df['score'].values, df
    if ds == 'aware_sent':
        df = pd.read_parquet(f'{PROC}/aware_sent.parquet')
        return df['sentence_id'].values, df['sentence'].values, df['rating'].values, df
    if ds == 'aware_rev':
        df = pd.read_parquet(f'{PROC}/aware_rev.parquet')
        txt = (df['title'].fillna('').astype(str) + '. ' + df['review'].astype(str)).values
        return df['review_id'].values, txt, df['rating'].values, df
    if ds == 'covid':
        df = pd.read_parquet(f'{PROC}/covid.parquet')
        return (df['split'] + '_' + df['id'].astype(str)).values, df['text'].values, \
               np.full(len(df), np.nan), df
    raise KeyError(ds)


def score_path(ds, instr):
    return f'{SCORES}/{ds}__{instr}.parquet'


def have(ds, instr):
    p = score_path(ds, instr)
    return os.path.exists(p) and os.path.getsize(p) > 0


def save_scores(ds, instr, ids, s, p_neg=None, p_neu=None, p_pos=None, star=None, extra=None):
    d = {'row_id': ids, 's': np.asarray(s, dtype='float32')}
    for k, v in (('p_neg', p_neg), ('p_neu', p_neu), ('p_pos', p_pos), ('star_hat', star)):
        if v is not None:
            d[k] = np.asarray(v, dtype='float32')
    if extra:
        for k, v in extra.items():
            d[k] = np.asarray(v)
    pd.DataFrame(d).to_parquet(score_path(ds, instr), index=False)


def load_scores(ds, instr):
    return pd.read_parquet(score_path(ds, instr))


# instrument registry: name -> (family, needs_gpu)
INSTRUMENTS = {
    'vader': 'lexicon', 'textblob': 'lexicon',
    'twitter-roberta': 'encoder', 'siebert': 'encoder', 'distilbert-sst2': 'encoder',
    'nlptown-5star': 'encoder', 'hartmann-3c': 'encoder',
    'ft-aware': 'tuned', 'ft-rating': 'tuned',
    'qwen3-8b': 'llm', 'mistral-7b': 'llm', 'phi4-mini': 'llm', 'olmo2-1b': 'llm',
    'olmo2-1b-q4': 'llm',
}
LLMS = [k for k, v in INSTRUMENTS.items() if v == 'llm']
