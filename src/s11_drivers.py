"""Why instruments disagree: linguistic drivers, lexicon coverage, hidden complaints."""
import json, os, re
import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.feature_extraction.text import CountVectorizer
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
import common as C
import mismatch as M
from s07_rates import instruments, aligned

EMOJI = re.compile('[\U0001F000-\U0001FAFF☀-➿⬀-⯿️❤]')
NEG = re.compile(r"\b(not|no|never|nothing|none|cannot|can't|won't|don't|doesn't|didn't|isn't|"
                 r"aren't|wasn't|weren't|nope|without)\b", re.I)
CONTRAST = re.compile(r'\b(but|however|although|though|yet|except|unfortunately|still)\b', re.I)
ELONG = re.compile(r'(.)\1{2,}')
TOKEN = re.compile(r"[a-zA-Z']+")
VADER_LEX = set(SentimentIntensityAnalyzer().lexicon)
VADER_SCORES = SentimentIntensityAnalyzer().lexicon


def bert_vocab():
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(
        C.resolve('distilbert/distilbert-base-uncased-finetuned-sst-2-english'))
    return set(w for w in tok.get_vocab() if w.isalpha())


def features(texts, ratings, oov_vocab, bad_terms):
    rows = []
    for t, r in zip(texts, ratings):
        t = str(t)
        toks = [w.lower() for w in TOKEN.findall(t)]
        words = t.split()
        caps = [w for w in words if len(w) > 1 and w.isupper()]
        cov = np.mean([w in VADER_LEX for w in toks]) if toks else 0.0
        oov = np.mean([w not in oov_vocab for w in toks]) if toks else 0.0
        rows.append({
            'log_words': np.log1p(len(words)),
            'has_emoji': int(bool(EMOJI.search(t))),
            'has_negation': int(bool(NEG.search(t))),
            'has_contrast': int(bool(CONTRAST.search(t))),
            'caps_share': len(caps) / max(len(words), 1),
            'has_exclaim': int('!' in t),
            'has_question': int('?' in t),
            'has_elongation': int(bool(ELONG.search(t))),
            'vader_coverage': cov,
            'oov_share': oov,
            'has_uncovered_complaint': int(any(w in bad_terms for w in toks)),
            'rating': float(r),
        })
    return pd.DataFrame(rows)


def logodds_dirichlet(counts_a, counts_b, prior):
    """Monroe et al. (2008) weighted log-odds ratio with an informative Dirichlet prior."""
    a0 = prior.sum()
    ya, yb = counts_a, counts_b
    na, nb = ya.sum(), yb.sum()
    oa = (ya + prior) / (na + a0 - ya - prior)
    ob = (yb + prior) / (nb + a0 - yb - prior)
    d = np.log(oa) - np.log(ob)
    var = 1.0 / (ya + prior) + 1.0 / (yb + prior)
    return d / np.sqrt(var)


def _excluded_terms():
    from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
    from vaderSentiment import vaderSentiment as vs
    neg = set(w.lower() for w in vs.NEGATE)
    neg |= {w.replace("'", '') for w in neg}
    return set(ENGLISH_STOP_WORDS) | neg | {"don't", "doesn't", "didn't", "can't", "won't", "isn't", "i'm",
                                            "it's", "i've", "i'd", "i'll", "you're", "that's", "there's"}


def lexicon_audit(ds='c1', topn=200):
    """Content words most indicative of low ratings, checked against the VADER lexicon.

    Stop words and VADER's negators are excluded because VADER treats negation by rule,
    not by lexicon entry."""
    ids, texts, rating, meta = C.load(ds)
    r = np.asarray(rating, float)
    low, high = r <= 2, r >= 4
    cv = CountVectorizer(min_df=20, token_pattern=r"(?u)\b[a-zA-Z][a-zA-Z']+\b", lowercase=True)
    X = cv.fit_transform([str(t) for t in texts])
    vocab = np.array(cv.get_feature_names_out())
    ca = np.asarray(X[low].sum(0)).ravel().astype(float)
    cb = np.asarray(X[high].sum(0)).ravel().astype(float)
    tot = ca + cb
    prior = tot / tot.sum() * 1000.0
    z = logodds_dirichlet(ca, cb, prior)
    excl = _excluded_terms()
    ok = np.array([(w not in excl) and w.isalpha() and len(w) >= 3 for w in vocab])
    order = [i for i in np.argsort(-z) if ok[i]][:topn]
    rows = []
    for i in order:
        w = vocab[i]
        sc = VADER_SCORES.get(w)
        rows.append({'term': w, 'z': float(z[i]), 'freq_low': int(ca[i]), 'freq_high': int(cb[i]),
                     'in_vader': sc is not None, 'vader_valence': float(sc) if sc is not None else np.nan,
                     'vader_negative': bool(sc is not None and sc < 0)})
    d = pd.DataFrame(rows)
    d.to_csv(f'results/lexicon_audit_{ds}.csv', index=False)
    tok_low = ca.sum()
    covered_low = ca[[i for i, w in enumerate(vocab) if w in VADER_LEX]].sum()
    summary = {'dataset': ds, 'topn': topn,
               'absent_from_vader': int((~d.in_vader).sum()),
               'present_not_negative': int((d.in_vader & ~d.vader_negative).sum()),
               'negative_in_vader': int(d.vader_negative.sum()),
               'token_coverage_low_rated': float(covered_low / tok_low),
               'vocab_size': int(len(vocab)),
               'top_absent_terms': d.loc[~d.in_vader, 'term'].head(30).tolist()}
    return summary, d


def drivers(ds, bad_terms, oov_vocab):
    ids, texts, rating, meta = C.load(ds)
    F = features(texts, rating, oov_vocab, bad_terms)
    labs, names = {}, []
    for instr in instruments(ds):
        if '#C' in instr or '#M' in instr or ('#' in instr and '#P1' not in instr) or 'q4' in instr:
            continue
        sc = aligned(ds, instr, ids)
        if sc['s'].isna().all():
            continue
        labs[instr] = M.labels(sc, instr)
        names.append(instr)
    Lm = np.array([labs[n] for n in names])
    maj = np.apply_along_axis(lambda c: np.bincount(c + 1, minlength=3).argmax() - 1, 0, Lm)
    dissent = (Lm != maj).mean(0)
    y1 = None
    if 'vader' in labs and 'twitter-roberta' in labs:
        y1 = (labs['vader'] != labs['twitter-roberta']).astype(int)
    out = {'dataset': ds, 'n': len(F), 'mean_dissent': float(dissent.mean()),
           'instruments': names}
    Z = F.assign(rating_extreme=(F.rating.isin([1, 5])).astype(float)).copy()
    for c in ('log_words', 'caps_share', 'vader_coverage', 'oov_share', 'rating'):
        Z[c] = (Z[c] - Z[c].mean()) / Z[c].std(ddof=0)          # odds ratios per standard deviation
    X = sm.add_constant(Z)
    for yname, y in (('vader_vs_roberta', y1), ('dissent_gt_25pct', (dissent > 0.25).astype(int))):
        if y is None:
            continue
        m = sm.Logit(y, X).fit(disp=0, maxiter=200)
        out[yname] = {'or': {k: float(np.exp(v)) for k, v in m.params.items()},
                      'ci_lo': {k: float(np.exp(v)) for k, v in m.conf_int()[0].items()},
                      'ci_hi': {k: float(np.exp(v)) for k, v in m.conf_int()[1].items()},
                      'p': {k: float(v) for k, v in m.pvalues.items()},
                      'pseudo_r2': float(m.prsquared), 'base_rate': float(np.mean(y))}
    mm = sm.OLS(dissent, X).fit(cov_type='HC1')
    out['dissent_ols'] = {'beta': {k: float(v) for k, v in mm.params.items()},
                          'p': {k: float(v) for k, v in mm.pvalues.items()},
                          'r2': float(mm.rsquared)}
    F['dissent'] = dissent
    F['row_id'] = ids
    F.to_parquet(f'{C.PROC}/{ds}_features.parquet', index=False)
    return out


def hidden_complaints(ds):
    """Complaint presence in 4-5 star reviews (LLM task C) versus document polarity.

    Task C was scored on a random subset of the 4-5 star reviews, so every rate below is
    computed on the reviews that carry a score from all complaint instruments."""
    ids, texts, rating, meta = C.load(ds)
    r = np.asarray(rating, float)
    w = meta['w'].values if 'w' in meta.columns else np.ones(len(meta))
    hi = r >= 4
    out = {'dataset': ds, 'n_high': int(hi.sum())}
    comp = {instr: aligned(ds, instr, ids)['s'].values for instr in instruments(ds) if '#C1' in instr}
    if not comp:
        return out
    scored = hi & np.all([~np.isnan(v) for v in comp.values()], axis=0)
    out['n_scored'] = int(scored.sum())

    def rate(f):
        return float(np.sum(w[scored] * f[scored]) / np.sum(w[scored]))

    flags = {k: np.nan_to_num(v) >= 0.5 for k, v in comp.items()}
    for k, f in flags.items():
        out[f'complaint_rate_high|{k}'] = rate(f)
    maj = np.mean(list(flags.values()), axis=0) > 0.5          # strict majority of the LLMs
    out['complaint_rate_high|majority'] = rate(maj)
    for instr in instruments(ds):
        if '#' in instr or instr not in C.INSTRUMENTS:
            continue
        sc = aligned(ds, instr, ids)
        A, B = M.flags(sc, rating, instr, 'rule')
        B = np.nan_to_num(B).astype(bool)
        out[f'negpolarity_rate_high|{instr}'] = rate(B)
        out[f'complaint_not_negpolarity|{instr}'] = rate(maj & ~B)
    return out


def aware_scoped():
    """Human-labelled scoped complaints: negative sentences inside 4-5 star reviews."""
    rev = pd.read_parquet(f'{C.PROC}/aware_rev.parquet')
    sub = rev[rev['cov'] >= 0.9]
    out = {}
    for name, d in (('all_reviews', rev), ('fully_annotated', sub)):
        hi = d[d.rating >= 4]
        out[name] = {'n_high': int(len(hi)),
                     'share_with_negative_sentence': float((hi.n_neg > 0).mean()),
                     'share_negative_dominant': float((hi.n_neg > hi.n_pos).mean())}
    ids, texts, rating, meta = C.load('aware_rev')
    r = np.asarray(rating, float)
    hi = r >= 4
    truth = (meta['n_neg'].values > 0)[hi]
    for instr in instruments('aware_rev'):          # negative document polarity as a complaint detector
        if '#' in instr and '#P1' not in instr or 'q4' in instr:
            continue
        sc = aligned('aware_rev', instr, ids)
        if sc['s'].isna().all():
            continue
        f = (M.labels(sc.fillna(0), instr) == -1)[hi]
        tp = int((f & truth).sum())
        out[f'negpol_vs_human|{instr}'] = {'precision': tp / max(int(f.sum()), 1),
                                           'recall': tp / max(int(truth.sum()), 1), 'rate': float(f.mean())}
    for instr in instruments('aware_rev'):
        if '#C1' not in instr:
            continue
        s = aligned('aware_rev', instr, ids)['s'].values[hi]
        ok = ~np.isnan(s)
        f, t_ = s[ok] >= 0.5, truth[ok]
        tp = int((f & t_).sum())
        out[f'llm_complaint_vs_human|{instr}'] = {
            'n': int(ok.sum()), 'precision': tp / max(int(f.sum()), 1), 'recall': tp / max(int(t_.sum()), 1),
            'acc': float((f == t_).mean()), 'llm_rate': float(f.mean()), 'human_rate': float(t_.mean())}
    return out


if __name__ == '__main__':
    rep = {}
    summ, audit = lexicon_audit('c1')
    rep['lexicon_audit'] = summ
    bad = set(audit.loc[~audit.in_vader, 'term'])
    voc = bert_vocab()
    for ds in ['c1s', 'c2s']:
        if os.path.exists(f'{C.PROC}/{ds}.parquet'):
            rep[f'drivers_{ds}'] = drivers(ds, bad, voc)
            rep[f'hidden_{ds}'] = hidden_complaints(ds)
    rep['aware_scoped'] = aware_scoped()
    json.dump(rep, open('results/drivers.json', 'w'), indent=1, default=str)
    print(json.dumps(rep['lexicon_audit'], indent=1)[:1200])
