"""Manuscript tables (Markdown pipe tables) built from the results files."""
import json, os
import numpy as np
import pandas as pd
import common as C
import figstyle as S

ORDER = ['vader', 'textblob', 'twitter-roberta', 'hartmann-3c', 'siebert', 'distilbert-sst2',
         'nlptown-5star', 'ft-aware', 'ft-rating', 'qwen3-8b#P1', 'mistral-7b#P1', 'phi4-mini#P1',
         'olmo2-1b#P1']
OUT = 'manuscript/tables'
os.makedirs(OUT, exist_ok=True)


def pct(x, d=1):
    return '' if x is None or (isinstance(x, float) and not np.isfinite(x)) else f'{100 * x:.{d}f}'


def f2(x, d=2):
    return '' if x is None or (isinstance(x, float) and not np.isfinite(x)) else f'{x:.{d}f}'


def md(df, caption, align=None):
    cols = list(df.columns)
    al = align or ['l'] + ['r'] * (len(cols) - 1)
    sep = ['|:--' if a == 'l' else '|--:' if a == 'r' else '|:-:' for a in al]
    lines = [f'Table: {caption}', '', '| ' + ' | '.join(cols) + ' |', ''.join(sep) + '|']
    minus = lambda v: chr(0x2212) + v[1:] if v[:1] == '-' and v[1:2].isdigit() else v
    for _, r in df.fillna('').iterrows():
        lines.append('| ' + ' | '.join(minus(str(v)) for v in r.values) + ' |')
    return '\n'.join(lines) + '\n'


def table1():
    fun = json.load(open('results/funnel.json'))
    rows = []
    for name, corpus, strat in (('C1 Kaggle snapshot', 'c1', None), ('C2 top-20 apps', 'c2', 'top20'),
                                ('C2 long-tail apps', 'c2', 'longtail')):
        df = pd.read_parquet(f'{C.PROC}/{corpus}.parquet')
        if strat:
            df = df[df['stratum'].str.startswith(strat)]
        an = df[df.keep_rid]
        s = pd.read_parquet(f'{C.PROC}/{corpus}s.parquet')
        if strat:
            s = s[s['stratum'].str.startswith(strat)]
        per = ''
        if 'at' in an.columns and an['at'].notna().any():
            per = f"{an['at'].min():%Y-%m}–{an['at'].max():%Y-%m}"
        else:
            per = 'to 2026-04'
        rows.append({'Corpus': name, 'Store': 'Google Play', 'Apps': an['app'].nunique(),
                     'Raw records': f'{len(df):,}', 'Analysis corpus': f'{len(an):,}',
                     'Stratified sample': f'{len(s):,}',
                     '1 star (%)': pct((an.score == 1).mean()), '5 stars (%)': pct((an.score == 5).mean()),
                     'Period': per})
    aw = pd.read_parquet(f'{C.PROC}/aware_sent.parquet')
    rv = pd.read_parquet(f'{C.PROC}/aware_rev.parquet')
    rows.append({'Corpus': 'AWARE (validation)', 'Store': 'App Store', 'Apps': aw['app'].nunique(),
                 'Raw records': f'{11321:,}', 'Analysis corpus': f'{len(aw):,} sentences',
                 'Stratified sample': '', '1 star (%)': pct((rv.rating == 1).mean()),
                 '5 stars (%)': pct((rv.rating == 5).mean()), 'Period': 'to 2021'})
    ct = pd.read_parquet(f'{C.PROC}/covid.parquet')
    rows.append({'Corpus': 'CT reviews (validation)', 'Store': 'Google Play, App Store', 'Apps': '46',
                 'Raw records': f'{len(ct):,}', 'Analysis corpus': f"{(ct.split == 'test').sum():,} (test)",
                 'Stratified sample': '', '1 star (%)': 'n/a', '5 stars (%)': 'n/a', 'Period': '2020'})
    d = pd.DataFrame(rows)
    t = md(d, 'TABLE 1. Corpora and human-labeled validation sets. Analysis corpora contain English reviews '
              'with at least three words and a unique review identifier.',
           ['l', 'l', 'r', 'r', 'r', 'r', 'r', 'r', 'l'])
    open(f'{OUT}/table1.md', 'w', encoding='utf-8').write(t)
    return t


INFO = {
    'vader': ('Lexicon', 'rule-based lexicon', 'social media lexicon', 'compound score', 'n/a'),
    'textblob': ('Lexicon', 'Pattern lexicon', 'adjective lexicon', 'polarity score', 'n/a'),
    'twitter-roberta': ('Encoder', 'RoBERTa-base, 125M', 'tweets (TweetEval)', '3 classes', 'fp16'),
    'hartmann-3c': ('Encoder', 'RoBERTa-large, 355M', 'labeled social media posts', '3 classes', 'fp16'),
    'siebert': ('Encoder', 'RoBERTa-large, 355M', '15 sentiment datasets', '2 classes', 'fp16'),
    'distilbert-sst2': ('Encoder', 'DistilBERT, 66M', 'SST-2 movie reviews', '2 classes', 'fp16'),
    'nlptown-5star': ('Encoder', 'mBERT-base, 167M', 'product reviews, 6 languages', '1–5 stars', 'fp16'),
    'ft-aware': ('In-house', 'DeBERTa-v3-base, 184M', 'AWARE human labels', '3 classes', 'bf16'),
    'ft-rating': ('In-house', 'DeBERTa-v3-base, 184M', 'C1 star ratings', '1–5 stars', 'bf16'),
    'qwen3-8b#P1': ('LLM', 'Qwen3-8B, 8.2B', 'zero-shot', '3 labels', '4-bit NF4'),
    'mistral-7b#P1': ('LLM', 'Mistral-7B-Instruct-v0.3, 7.2B', 'zero-shot', '3 labels', '4-bit NF4'),
    'phi4-mini#P1': ('LLM', 'Phi-4-mini-instruct, 3.8B', 'zero-shot', '3 labels', '4-bit NF4'),
    'olmo2-1b#P1': ('LLM', 'OLMo-2-1B-Instruct, 1.5B', 'zero-shot', '3 labels', 'bf16'),
}


def table2():
    te = json.load(open('results/timing_encoders.json')) if os.path.exists('results/timing_encoders.json') else {}
    tl = json.load(open('results/timing_llm.json')) if os.path.exists('results/timing_llm.json') else {}
    rows = []
    for i in ORDER:
        fam_, bb, data, out, prec = INFO[i]
        thr = ''
        key = f'{i}|c1s'
        if key in te:
            thr = f"{te[key]['n'] / te[key]['seconds']:.0f}"
        elif f'{i}|covid' in tl:                       # LLM throughput measured on the CT reviews
            thr = f"{tl[f'{i}|covid']['per_sec']:.0f}"
        rows.append({'Instrument': S.pretty(i), 'Family': fam_, 'Backbone, parameters': bb,
                     'Training signal': data, 'Output': out, 'Precision': prec, 'Reviews/s': thr or 'n/a'})
    d = pd.DataFrame(rows)
    t = md(d, 'TABLE 2. Sentiment instruments. Throughput was measured on one RTX 3090 shared with other '
              'workloads, on the C1 sample for lexicons (one CPU core) and encoders and on the CT reviews for LLMs. '
              'The in-house models were scored inside cross-fitting, so no separate throughput is reported.',
           ['l', 'l', 'l', 'l', 'l', 'l', 'r'])
    open(f'{OUT}/table2.md', 'w', encoding='utf-8').write(t)
    return t


def table3():
    d = pd.read_csv('results/rates_corpus.csv')
    d = d[d.dedup == 'reviewId']
    rows = []
    for i in ORDER:
        r = {'Instrument': S.pretty(i)}
        for ds, lab in (('c1s', 'C1'), ('c2s', 'C2')):
            g = d[(d.dataset == ds) & (d.instrument == i)]
            if g.empty:
                r.update({f'{lab} rule [95% CI]': '', f'{lab} Type A / B': '', f'{lab} star gap': ''})
                continue
            a = g[(g.definition == 'rule') & (g.type == 'any')].iloc[0]
            ta = g[(g.definition == 'rule') & (g.type == 'A')].iloc[0]['rate']
            tb = g[(g.definition == 'rule') & (g.type == 'B')].iloc[0]['rate']
            gap = g[(g.definition == 'gap2') & (g.type == 'any')].iloc[0]['rate']
            r[f'{lab} rule [95% CI]'] = f"{pct(a['rate'])} [{pct(a['lo'])}, {pct(a['hi'])}]"
            r[f'{lab} Type A / B'] = f'{pct(ta)} / {pct(tb)}'
            r[f'{lab} star gap'] = pct(gap)
        rows.append(r)
    t = md(pd.DataFrame(rows), 'TABLE 3. Estimated mismatch prevalence (%) under the decision-rule definition, '
                               'its Type A and Type B components, and under the star-gap definition. Rates are '
                               'design-weighted; intervals are stratified bootstrap percentiles.')
    open(f'{OUT}/table3.md', 'w', encoding='utf-8').write(t)
    return t


def table4():
    v = json.load(open('results/validation.json'))
    pa, co, ct = v['polarity_aware'], v['contradiction_aware_sent'], v['polarity_ct']
    rows = []
    for i in ORDER:
        if i not in pa:
            continue
        a, c, b = pa[i], co.get(i, {}), ct.get(i, {})
        rows.append({'Instrument': S.pretty(i),
                     'AWARE macro-F1': f2(a['macro_f1_binary']), 'AWARE neutral (%)': pct(a['neutral_share']),
                     'Contr. P': f2(c.get('precision')), 'Contr. R': f2(c.get('recall')),
                     'Contr. bias (pp)': f"{c.get('bias_pp', np.nan):+.1f}",
                     'CT macro-F1': f2(b.get('macro_f1_binary')), 'CT TPR': f2(b.get('tpr_neg')),
                     'CT FPR': f2(b.get('fpr_neg')), 'CT J': f2(b.get('tpr_neg', np.nan) - b.get('fpr_neg', np.nan)),
                     'CT ECE': f2(b.get('ece_neg'))})
    hp = next(iter(co.values()))['human_prevalence']
    n_aw = next(iter(pa.values()))['n']
    n_ct = next(iter(ct.values()))['n']
    t = md(pd.DataFrame(rows),
           f'TABLE 4. Agreement with human labels. AWARE: {n_aw:,} polar sentences; contradiction metrics use '
           f'sentences from 1–2 and 4–5 star reviews (human prevalence {100 * hp:.1f}%). CT: {n_ct:,} '
           f'polar test reviews, technical-issue reviews counted as negative; TPR, FPR, and Youden J = TPR − FPR '
           f'refer to the negative decision; ECE uses 15 bins.')
    open(f'{OUT}/table4.md', 'w', encoding='utf-8').write(t)
    return t


def table5():
    q = pd.read_csv('results/quantification.csv')
    rows = []
    for i in ORDER:
        r = {'Instrument': S.pretty(i)}
        for ds, lab in (('c1s', 'C1'), ('c2s', 'C2')):
            g = q[(q.dataset == ds) & (q.instrument == i) & (q.scheme == 'ct')]
            ga = q[(q.dataset == ds) & (q.instrument == i) & (q.scheme == 'aware_strat')]
            if g.empty:
                r.update({f'{lab} CC': '', f'{lab} PCC': '', f'{lab} ACC-CT [90% CI]': '', f'{lab} ACC-AW': ''})
                continue
            g = g.iloc[0]
            lexicon = C.INSTRUMENTS.get(i.split('#')[0]) == 'lexicon'
            r[f'{lab} CC'] = pct(g['CC'])
            r[f'{lab} PCC'] = 'n/a' if lexicon else pct(g['PCC'])
            r[f'{lab} ACC-CT [90% CI]'] = f"{pct(g['ACC'])} [{pct(g['ACC_lo'])}, {pct(g['ACC_hi'])}]"
            r[f'{lab} ACC-AW'] = pct(ga.iloc[0]['ACC']) if not ga.empty else ''
        rows.append(r)
    d = pd.DataFrame(rows)
    main = q[q.instrument.isin(ORDER)]
    for label, cond in (('SD, all instruments', lambda g: g), ('SD, CT Youden J ≥ 0.5',
                                                             lambda g: g[g.den_B >= 0.5])):
        foot = {'Instrument': label}
        for ds, lab in (('c1s', 'C1'), ('c2s', 'C2')):
            g = cond(main[(main.dataset == ds) & (main.scheme == 'ct')])
            ga = main[(main.dataset == ds) & (main.scheme == 'aware_strat') & main.instrument.isin(g.instrument)]
            nl = g[~g.instrument.map(lambda x: C.INSTRUMENTS.get(x.split('#')[0]) == 'lexicon')]
            foot[f'{lab} CC'] = pct(g['CC'].std())
            foot[f'{lab} PCC'] = pct(nl['PCC'].std())
            foot[f'{lab} ACC-CT [90% CI]'] = pct(g['ACC'].std())
            foot[f'{lab} ACC-AW'] = pct(ga['ACC'].std())
        d = pd.concat([d, pd.DataFrame([foot])], ignore_index=True)
    t = md(d, 'TABLE 6. Decision-rule mismatch prevalence (% of reviews) under '
              'classify-and-count (CC), probabilistic CC (PCC), and adjusted CC with error rates from the CT '
              'reviews (ACC-CT) or from rating-stratified AWARE sentences (ACC-AW). PCC is not defined for lexicons.')
    open(f'{OUT}/table6.md', 'w', encoding='utf-8').write(t)
    return t


def table6():
    b = pd.read_csv('results/cluster_benchmark.csv')
    rows = []
    for _, r in b.iterrows():
        rows.append({'Corpus': r['dataset'].upper(), 'Method': S.pretty(r['method']), 'k': int(r['k_eff']),
                     'Noise (%)': pct(r['noise_share']), 'Silhouette': f2(r['silhouette_mpnet'], 3),
                     'NPMI': f2(r['npmi'], 3), 'Diversity': f2(r['diversity']),
                     'ARI stability': f2(r['ari_stability_mean']) if np.isfinite(r['ari_stability_mean']) else 'n/a',
                     'ε² rating': f2(r['eps2_rating'], 3), "Cramér's V": f2(r['cramers_v'], 3)})
    t = md(pd.DataFrame(rows), 'TABLE 7. Clustering benchmark on test fold B. Silhouette is computed in the '
                               'MPNet space for every method; ARI stability refits k-means on bootstrap '
                               'resamples of fold A.',
           ['l', 'l', 'r', 'r', 'r', 'r', 'r', 'r', 'r', 'r'])
    open(f'{OUT}/table7.md', 'w', encoding='utf-8').write(t)
    return t


def table7():
    """The four LLMs across the three prompt tasks."""
    tl = json.load(open('results/timing_llm.json')) if os.path.exists('results/timing_llm.json') else {}
    num = json.load(open('results/numbers.json', encoding='utf-8'))
    rc = pd.read_csv('results/rates_corpus.csv')
    rc = rc[(rc.dedup == 'reviewId') & (rc.definition == 'rule') & (rc.type == 'any')]
    rj = pd.read_csv('results/rates_judge.csv') if os.path.exists('results/rates_judge.csv') else pd.DataFrame()
    jr = pd.read_csv('results/judge_vs_rule_c1.csv', index_col=0) if os.path.exists('results/judge_vs_rule_c1.csv') \
        else pd.DataFrame()
    ja = json.load(open('results/validation.json')).get('judge_aware_rev', {})
    dr = json.load(open('results/drivers.json'))
    rows = []
    for m in ('qwen3-8b', 'mistral-7b', 'phi4-mini', 'olmo2-1b'):
        key = m.replace('-', '_').upper()
        r = {'LLM': S.pretty(f'{m}#P1')}
        r['Label mass'] = (f2(float(C.load_scores('c1s', f'{m}#P1')['label_mass'].median()), 3)
                           if C.have('c1s', f'{m}#P1') else '')
        r['Prompt κ'] = num.get(f'PS_KAPPA_{key}', '')
        r['Rule / judge, C1 (%)'] = (f"{pct(jr.loc[m, 'rate_rule_same_reviews'])} / {pct(jr.loc[m, 'rate_judge'])}"
                                     if m in jr.index else '')
        r['κ judge–rule'] = f2(jr.loc[m, 'kappa']) if m in jr.index else ''
        a, b = ja.get(f'{m}#P1', {}), ja.get(f'{m}#M1', {})
        r['AWARE F1 rule / judge'] = (f"{f2(a['dominant']['f1'])} / {f2(b['dominant']['f1'])}" if a and b else '')
        r['Judge, 1–2 star cons. / contr. (%)'] = (
            f"{pct(b['flag_rate']['low_consistent'])} / {pct(b['flag_rate']['low_contradictory'])}" if b else '')
        h = dr.get('hidden_c1s', {}).get(f'complaint_rate_high|{m}#C1')
        h2 = dr.get('hidden_c2s', {}).get(f'complaint_rate_high|{m}#C1')
        r['Complaint 4–5 star, C1 / C2 (%)'] = f'{pct(h)} / {pct(h2)}' if h is not None and h2 is not None else ''
        c = dr.get('aware_scoped', {}).get(f'llm_complaint_vs_human|{m}#C1')
        r['Complaint P / R, AWARE'] = f"{f2(c['precision'])} / {f2(c['recall'])}" if c else ''
        rows.append(r)
    t = md(pd.DataFrame(rows), 'TABLE 5. Behavior of the open-weight LLMs across the three prompt tasks. Label mass is '
                               'the median probability on the label tokens (C1, polarity prompt); prompt κ is the mean '
                               "Cohen's κ between the polarity labels of the three prompt wordings (3,000 reviews). "
                               'Rule: decision-rule mismatch from the polarity prompt; judge: direct contradiction '
                               'judgment; both rates and their κ refer to the 1–2 and 4–5 star reviews among 4,000 '
                               'sampled C1 reviews. AWARE F1 '
                               'refers to review-level contradictions in which the polarity of the annotated '
                               'sentences opposes the rating; the next column gives the share of 1–2 star AWARE reviews '
                               'judged contradictory when their sentences are mostly negative (cons., consistent) or '
                               'mostly positive (contr., contradictory). Complaint shares refer to 3,000 sampled 4–5 star reviews '
                               'per corpus; P and R are precision and recall against AWARE 4–5 star reviews with at '
                               'least one negative sentence.')
    open(f'{OUT}/table5.md', 'w', encoding='utf-8').write(t)
    return t


if __name__ == '__main__':
    import sys
    for name in (sys.argv[1:] or ['table1', 'table2', 'table3', 'table4', 'table5', 'table6', 'table7']):
        try:
            print(globals()[name]()[:600])
        except Exception as e:
            import traceback
            traceback.print_exc()
            print('FAILED', name, e)
