"""Build analysis corpora and validation sets.

Outputs (parquet, data/processed/):
  c1.parquet   Kaggle "Top 20 Play Store App Reviews" snapshot (2026-04-15)
  c2.parquet   Fresh Google Play scrape (2026-09) incl. long-tail apps
  aware_sent.parquet / aware_rev.parquet  human-labelled Apple App Store data
  covid.parquet                           crowd-labelled contact-tracing app reviews
Also writes results/funnel.json with the preprocessing funnel for both corpora.
"""
import glob, hashlib, json, os, re, unicodedata
import numpy as np
import pandas as pd
from langdetect import DetectorFactory, detect_langs

DetectorFactory.seed = 42
RAW, PROC, RES = 'data/raw', 'data/processed', 'results'
os.makedirs(PROC, exist_ok=True)
os.makedirs(RES, exist_ok=True)

URL = re.compile(r'https?://\S+|www\.\S+')
MAIL = re.compile(r'\b[\w.+-]+@[\w-]+\.[\w.]+\b')
HTML = re.compile(r'<[^>]+>')
CTRL = re.compile(r'[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]')
REPEAT = re.compile(r'(.)\1{2,}')
WS = re.compile(r'\s+')


def clean(t):
    if not isinstance(t, str):
        return ''
    t = unicodedata.normalize('NFC', t)
    t = URL.sub(' ', t)
    t = MAIL.sub(' ', t)
    t = HTML.sub(' ', t)
    t = CTRL.sub(' ', t)
    t = REPEAT.sub(r'\1\1', t)
    return WS.sub(' ', t).strip()


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def lang_of(t):
    try:
        cand = detect_langs(t)
        return cand[0].lang, float(cand[0].prob)
    except Exception:
        return 'und', 0.0


def annotate(df):
    """Add cleaning, duplication, language and length flags. `df` needs content/score/app."""
    df['content'] = df['content'].astype(str)
    df['content_clean'] = [clean(t) for t in df['content']]
    df['n_words'] = df['content_clean'].str.split().str.len().fillna(0).astype(int)
    df['empty'] = df['content_clean'].str.len() == 0
    df['dup_csa'] = df.duplicated(['content', 'score', 'app'], keep='first')
    df['dup_rid'] = df.duplicated(['reviewId'], keep='first')
    langs, probs = [], []
    for t, n in zip(df['content_clean'], df['n_words']):
        if n >= 3:
            l, p = lang_of(t)
        else:
            l, p = 'und', 0.0
        langs.append(l)
        probs.append(p)
    df['lang'] = langs
    df['lang_prob'] = probs
    df['is_en'] = (df['lang'] == 'en') & (df['n_words'] >= 3)
    df['keep_rid'] = df['is_en'] & ~df['empty'] & ~df['dup_rid']
    df['keep_csa'] = df['keep_rid'] & ~df['dup_csa']
    return df


def funnel(df, name):
    n0 = len(df)
    steps = [('raw records', n0, None)]
    n1 = int((~df['empty']).sum())
    steps.append(('non-empty text after cleaning', n1, n0 - n1))
    n2 = int((~df['empty'] & ~df['dup_rid']).sum())
    steps.append(('unique reviewId', n2, n1 - n2))
    n3 = int(df['keep_rid'].sum())
    steps.append(('English, >=3 words (corpus R)', n3, n2 - n3))
    n4 = int(df['keep_csa'].sum())
    steps.append(('also unique content+score+app (corpus D)', n4, n3 - n4))
    return {'corpus': name, 'steps': [{'step': s, 'remaining': r, 'removed': d} for s, r, d in steps]}


def build_c1():
    p = f'{RAW}/kaggle_top20/all_combined.csv'
    df = pd.read_csv(p)
    df['corpus'] = 'C1'
    df = annotate(df)
    df.to_parquet(f'{PROC}/c1.parquet', index=False)
    return funnel(df, 'C1'), {'file': os.path.basename(p), 'sha256': sha256(p), 'rows': len(df)}


def build_c2():
    files = sorted(glob.glob(f'{RAW}/gplay_2026/*.jsonl'))
    rows = []
    for f in files:
        rows.append(pd.read_json(f, lines=True))
    df = pd.concat(rows, ignore_index=True)
    df['corpus'] = 'C2'
    df['at'] = pd.to_datetime(df['at'], errors='coerce')
    for c in ('reviewCreatedVersion', 'appVersion'):
        df[c] = df[c].astype('string').fillna('')
    df = annotate(df)
    df.to_parquet(f'{PROC}/c2.parquet', index=False)
    meta = json.load(open(f'{RAW}/gplay_2026/app_metadata.json', encoding='utf-8'))
    span = {'from': str(df['at'].min()), 'to': str(df['at'].max())}
    return funnel(df, 'C2'), {'apps': df['appId'].nunique(), 'rows': len(df), 'date_span': span,
                              'collected': meta.get('_collected')}


def build_aware():
    a = pd.read_csv(f'{RAW}/aware/AWARE_Comprehensive.csv', encoding='utf-8-sig')
    a['sentence'] = a['sentence'].astype(str)
    s = a.drop_duplicates(['sentence_id', 'sentiment']).copy()
    # one row per sentence; sentences carrying both polarities are marked mixed
    g = s.groupby('sentence_id').agg(pol=('sentiment', lambda x: sorted(set(x.dropna()))),
                                     n=('sentiment', 'size'))
    lab = {}
    for sid, row in g.iterrows():
        p = row['pol']
        lab[sid] = 'mixed' if len(p) > 1 else (p[0] if p else 'none')
    sent = a.drop_duplicates('sentence_id')[['domain', 'app', 'review_id', 'sentence_id', 'title',
                                             'review', 'sentence', 'rating', 'is_opinion']].copy()
    sent['human'] = sent['sentence_id'].map(lab)
    sent.loc[~sent['is_opinion'].astype(bool), 'human'] = 'none'
    sent['n_words'] = sent['sentence'].str.split().str.len()
    sent.to_parquet(f'{PROC}/aware_sent.parquet', index=False)

    def agg(x):
        pos = int((x == 'positive').sum())
        neg = int((x == 'negative').sum())
        return pd.Series({'n_pos': pos, 'n_neg': neg})

    rev = sent.groupby('review_id').apply(lambda d: pd.Series({
        'app': d['app'].iloc[0], 'domain': d['domain'].iloc[0], 'rating': d['rating'].iloc[0],
        'review': d['review'].iloc[0], 'title': d['title'].iloc[0],
        'n_sent': len(d), 'n_pos': int((d['human'] == 'positive').sum()),
        'n_neg': int((d['human'] == 'negative').sum()),
        'cov': sum(len(re.sub(r'\s+', '', t)) for t in d['sentence']) /
               max(len(re.sub(r'\s+', '', str(d['review'].iloc[0]))), 1)}), include_groups=False).reset_index()
    rev['human'] = np.where(rev['n_neg'] > rev['n_pos'], 'negative',
                            np.where(rev['n_pos'] > rev['n_neg'], 'positive', 'balanced'))
    rev.loc[(rev['n_pos'] == 0) & (rev['n_neg'] == 0), 'human'] = 'none'
    rev.to_parquet(f'{PROC}/aware_rev.parquet', index=False)
    return {'sentences': len(sent), 'reviews': len(rev), 'apps': int(sent['app'].nunique()),
            'opinion_sentences': int((sent['human'].isin(['positive', 'negative'])).sum()),
            'fully_covered_reviews': int((rev['cov'] >= 0.9).sum())}


def build_covid():
    lab = {0: 'positive', 1: 'negative', 2: 'technical', 3: 'neutral'}
    out = []
    for split, fid in [('train', 'file_4434093'), ('test', 'file_4434098')]:
        d = pd.read_csv(f'{RAW}/covid_ct/{fid}', sep='\t')
        d['split'] = split
        out.append(d)
    df = pd.concat(out, ignore_index=True)
    df['human'] = df['class_label'].map(lab)
    df['text'] = df['text'].astype(str)
    df['n_words'] = df['text'].str.split().str.len()
    df.to_parquet(f'{PROC}/covid.parquet', index=False)
    return {'rows': len(df), 'by_class': df['human'].value_counts().to_dict(),
            'by_split': df['split'].value_counts().to_dict()}


if __name__ == '__main__':
    import sys
    which = sys.argv[1:] or ['c1', 'c2', 'aware', 'covid']
    p = f'{RES}/funnel.json'
    rep = json.load(open(p)) if os.path.exists(p) else {'funnel': {}, 'sources': {}}
    if 'c1' in which:
        f1, m1 = build_c1()
        rep['funnel']['C1'], rep['sources']['C1'] = f1, m1
        print('C1 done', m1['rows'])
    if 'c2' in which:
        f2, m2 = build_c2()
        rep['funnel']['C2'], rep['sources']['C2'] = f2, m2
        print('C2 done', m2['rows'])
    if 'aware' in which:
        rep['aware'] = build_aware()
    if 'covid' in which:
        rep['covid'] = build_covid()
    json.dump(rep, open(p, 'w'), indent=1, default=str)
    print(json.dumps(rep, indent=1, default=str)[:3000])
