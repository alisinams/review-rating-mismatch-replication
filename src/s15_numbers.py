"""Every number quoted in the manuscript text, computed from the results files."""
import json, os, re
import numpy as np
import pandas as pd
import common as C
import figstyle as S

MAIN = ['vader', 'textblob', 'twitter-roberta', 'hartmann-3c', 'siebert', 'distilbert-sst2',
        'nlptown-5star', 'ft-aware', 'ft-rating', 'qwen3-8b#P1', 'mistral-7b#P1', 'phi4-mini#P1',
        'olmo2-1b#P1']
LEX = ['vader', 'textblob']
NEURAL = [i for i in MAIN if i not in LEX]
LLM = ['qwen3-8b#P1', 'mistral-7b#P1', 'phi4-mini#P1', 'olmo2-1b#P1']
N = {}
DEF_PROSE = {'gap2': 'the star-gap definition', 'explicit@0.3': r'the threshold definition at $\tau$ = 0.3',
             'explicit@0.5': r'the threshold definition at $\tau$ = 0.5',
             'explicit@0.7': r'the threshold definition at $\tau$ = 0.7', 'rule': 'the decision rule'}


WORDS = ['zero', 'one', 'two', 'three', 'four', 'five', 'six', 'seven', 'eight', 'nine', 'ten', 'eleven', 'twelve',
         'thirteen']


METHOD_PROSE = {'kmeans-mpnet': 'k-means on MPNet embeddings', 'kmeans-minilm': 'k-means on MiniLM embeddings',
                'kmeans-e5': 'k-means on E5 embeddings', 'kmeans-bge': 'k-means on BGE embeddings',
                'kmeans-tfidf': 'k-means on TF-IDF vectors', 'lda': 'LDA', 'umap-hdbscan': 'UMAP with HDBSCAN'}


def signed(x, d):
    """Signed number with a true minus sign; values that round to zero carry no sign."""
    x = round(float(x), d)
    return f'{0:.{d}f}' if x == 0 else f'{x:+.{d}f}'.replace('-', chr(0x2212))


def word(n, cap=False):
    w = WORDS[int(n)] if int(n) < len(WORDS) else str(int(n))
    return w.capitalize() if cap else w


def p1(x):
    return f'{100 * x:.1f}'


def p2(x):
    return f'{100 * x:.2f}'


def f2(x):
    return f'{x:.2f}'


def f3(x):
    return f'{x:.3f}'


def comma(x):
    return f'{int(x):,}'


def corpus_numbers():
    fun = json.load(open('results/funnel.json'))
    s1 = {d['step']: d for d in fun['funnel']['C1']['steps']}
    s2 = {d['step']: d for d in fun['funnel']['C2']['steps']}
    r1 = s1['English, >=3 words (corpus R)']['remaining']
    r2 = s2['English, >=3 words (corpus R)']['remaining']
    N['C1_R'], N['C2_R'] = comma(r1), comma(r2)
    N['C2_RAW'] = comma(s2['raw records']['remaining'])
    N['C1_DUP'] = comma(s1['also unique content+score+app (corpus D)']['removed'])
    N['C2_DUP'] = comma(s2['also unique content+score+app (corpus D)']['removed'])
    N['N_REVIEWS_SCORED'] = comma(r1 + r2)
    N['N_APPS'] = '40'
    c2s = pd.read_parquet(f'{C.PROC}/c2s.parquet')
    N['C2S_N'] = comma(len(c2s))
    N['SAMPLE_N'] = comma(30000 + len(c2s))
    aw = pd.read_parquet(f'{C.PROC}/aware_sent.parquet')
    rv = pd.read_parquet(f'{C.PROC}/aware_rev.parquet')
    ct = pd.read_parquet(f'{C.PROC}/covid.parquet')
    N['AW_SENT'], N['AW_REV'] = comma(len(aw)), comma(len(rv))
    N['CT_N'] = comma((ct.split == 'test').sum())


def rq1():
    d = pd.read_csv('results/rates_corpus.csv')
    d = d[(d.dedup == 'reviewId') & d.instrument.isin(MAIN)]
    for ds, lab in (('c1s', 'C1'), ('c2s', 'C2')):
        g = d[(d.dataset == ds) & (d.type == 'any')]
        N[f'{lab}_MIN'] = p1(g.rate.min())
        N[f'{lab}_MAX'] = p1(g.rate.max())
        mn, mx = g.loc[g.rate.idxmin()], g.loc[g.rate.idxmax()]
        N[f'{lab}_MIN_CELL'] = f"{S.pretty(mn.instrument)} under {DEF_PROSE[mn.definition]}"
        N[f'{lab}_MAX_CELL'] = f"{S.pretty(mx.instrument)} under {DEF_PROSE[mx.definition]}"
        N[f'{lab}_FOLD'] = f'{g.rate.max() / max(g.rate.min(), 1e-9):.0f}'
        r = g[g.definition == 'rule']
        N[f'{lab}_CI_MAXW'] = f'{100 * (r.hi - r.lo).max():.1f}'
        N[f'{lab}_RULE_MIN'] = p1(r.rate.min())
        N[f'{lab}_RULE_MAX'] = p1(r.rate.max())
        N[f'{lab}_RULE_MIN_I'] = S.pretty(r.loc[r.rate.idxmin()].instrument)
        N[f'{lab}_RULE_MAX_I'] = S.pretty(r.loc[r.rate.idxmax()].instrument)
        gp = g[g.definition == 'gap2']
        N[f'{lab}_GAP_VADER'] = p1(gp[gp.instrument == 'vader'].rate.iloc[0])
        N[f'{lab}_GAP_TEXTBLOB'] = p1(gp[gp.instrument == 'textblob'].rate.iloc[0])
        N[f'{lab}_GAP_NEURAL_MED'] = p1(gp[gp.instrument.isin(NEURAL)].rate.median())
        # composition: share of Type B among flagged under the decision rule
        a = d[(d.dataset == ds) & (d.definition == 'rule') & (d.type == 'A')].set_index('instrument').rate
        b = d[(d.dataset == ds) & (d.definition == 'rule') & (d.type == 'B')].set_index('instrument').rate
        shareB = (b / (a + b)).dropna()
        N[f'{lab}_SHAREB_LEX'] = '/'.join(p1(shareB[i]) for i in LEX if i in shareB)
        for i in LEX:
            if i in shareB:
                N[f'{lab}_SHAREB_{i.upper()}'] = p1(shareB[i])
        nb = shareB[[i for i in NEURAL if i in shareB]]
        N[f'{lab}_SHAREB_NEURAL_MIN'] = p1(nb.min())
        N[f'{lab}_SHAREB_NEURAL_MAX'] = p1(nb.max())
        N[f'{lab}_ALLNEURAL_BDOM'] = 'yes' if (nb > 0.5).all() else 'no'
        # duplicate rule effect
        dd = pd.read_csv('results/rates_corpus.csv')
        dd = dd[(dd.dataset == ds) & (dd.type == 'any') & dd.instrument.isin(MAIN)]
        piv = dd.pivot_table(index=['instrument', 'definition'], columns='dedup', values='rate')
        diff = (piv['content'] - piv['reviewId']).abs()
        N[f'{lab}_DEDUP_MAXDIFF'] = p2(diff.max())
    # lexicon scores near zero and threshold sensitivity
    ids, texts, rating, meta = C.load('c1s')
    from s07_rates import aligned
    import mismatch as M
    w = meta['w'].values
    for i in LEX:
        sc = aligned('c1s', i, ids)
        N[f'C1_NEAR0_{i.upper()}'] = p1(float((np.abs(sc['s'].values) < 0.05).mean()))
        N[f'C1_ZERO_{i.upper()}'] = p1(float((sc['s'].values == 0).mean()))
        A, B = M.flags(sc, rating, i, 'gap2')
        fl = (np.nan_to_num(A) | np.nan_to_num(B)).astype(bool)
        zero = sc['s'].values == 0
        N[f'C1_GAP_ZERO_SHARE_{i.upper()}'] = p1(float(np.sum(w * (fl & zero)) / np.sum(w * fl)))
    g = d[(d.dataset == 'c1s') & (d.type == 'any')]
    r3 = g[g.definition == 'explicit@0.3'].set_index('instrument').rate
    r7 = g[g.definition == 'explicit@0.7'].set_index('instrument').rate
    drop = (1 - r7 / r3).dropna()
    N['C1_TAU_DROP_LEX'] = '/'.join(p1(drop[i]) for i in LEX if i in drop)
    for i in LEX:
        N[f'C1_TAU_DROP_{i.upper()}'] = p1(drop[i])
    nd = drop[[i for i in NEURAL if i in drop]]
    N['C1_TAU_DROP_NEURAL_MIN'], N['C1_TAU_DROP_NEURAL_MAX'] = p1(nd.min()), p1(nd.max())
    all_any = d[(d.type == 'any') & d.dataset.isin(['c1s', 'c2s'])]     # reviews scored by every instrument
    N['RANGE_MIN'] = p1(all_any.rate.min())
    N['RANGE_MAX'] = p1(all_any.rate.max())
    # sample versus full corpus for cheap instruments
    diffs = []
    for full, samp in (('c1', 'c1s'), ('c2', 'c2s')):
        a = d[(d.dataset == full) & (d.type == 'any')].set_index(['instrument', 'definition']).rate
        b = d[(d.dataset == samp) & (d.type == 'any')].set_index(['instrument', 'definition']).rate
        j = pd.concat([a, b], axis=1, keys=['f', 's']).dropna()
        diffs.append((j.f - j.s).abs().max())
    N['SAMPLE_FULL_MAXDIFF'] = p2(max(diffs)) if diffs else 'n/a'


def rq2():
    rep = json.load(open('results/variance_agreement.json'))
    for ds, lab in (('c1s', 'C1'), ('c2s', 'C2')):
        ag = rep[f'agreement_{ds}']
        N[f'{lab}_ALPHA_FLAG'] = f2(ag['alpha_flag'])
        N[f'{lab}_ALPHA_POL'] = f2(ag['alpha_polarity'])
        N[f'{lab}_KAPPA_MEAN'] = f2(ag['kappa_flag_mean'])
        N[f'{lab}_UNION'] = p1(ag['union_rate'])
        N[f'{lab}_INTERSECT'] = p1(ag['intersection_rate'])
        N[f'{lab}_MAJORITY'] = p1(ag['majority_rate'])
        k = pd.Series(ag['kappa_flag_pairs'])
        N[f'{lab}_KAPPA_MIN'] = f2(k.min())
        N[f'{lab}_KAPPA_MAX'] = f2(k.max())
        a, b = k.idxmax().split('|')
        N[f'{lab}_KAPPA_MAX_PAIR'] = f'{S.pretty(a)} and {S.pretty(b)}'
        v = rep[f'variance_{ds}']
        meas = v.get('instrument', 0) + v.get('definition', 0) + v.get('instrument x definition', 0)
        N[f'{lab}_VAR_INSTR'] = p1(v.get('instrument', 0))
        N[f'{lab}_VAR_DEF'] = p1(v.get('definition', 0))
        N[f'{lab}_VAR_IXD'] = p1(v.get('instrument x definition', 0))
        N[f'{lab}_VAR_MEAS'] = p1(meas)
        N[f'{lab}_VAR_APP'] = p1(v.get('app', 0))
        N[f'{lab}_VAR_IXA'] = p1(v.get('instrument x app', 0))
        N[f'{lab}_VAR_DXA'] = p1(v.get('definition x app', 0))
        N[f'{lab}_VAR_RES'] = p1(v.get('Residual', 0))
        N[f'{lab}_VAR_AXM'] = p1(v.get('instrument x app', 0) + v.get('definition x app', 0))
        vr = rep.get(f'variance_raw_{ds}', {})
        if vr:
            N[f'{lab}_VAR_RAW_MEAS'] = p1(vr['instrument'] + vr['definition'] + vr['instrument x definition'])
        vu = rep.get(f'variance_rule_{ds}', {})
        if vu:
            N[f'{lab}_VAR_RULE_INSTR'] = p1(vu['instrument'])
            N[f'{lab}_VAR_RULE_APP'] = p1(vu['app'])
        rk = rep[f'ranking_{ds}']
        N[f'{lab}_W'] = f2(rk['kendall_W'])
        N[f'{lab}_RHO_MEAN'] = f2(rk['spearman_mean'])
        N[f'{lab}_RHO_MIN'] = f2(rk['spearman_min'])
        N[f'{lab}_TOP5_J'] = f2(rk['top5_jaccard_mean'])
        tops = pd.Series(rk['top1_apps'])
        N[f'{lab}_TOP1_N'] = str(tops.nunique())
        N[f'{lab}_TOP1_N_WORD'] = word(tops.nunique())
    N['VAR_MEAS'] = f"{N['C1_VAR_MEAS']}–{N['C2_VAR_MEAS']}" if N['C1_VAR_MEAS'] != N['C2_VAR_MEAS'] else N['C1_VAR_MEAS']
    lo, hi = sorted([float(N['C1_VAR_APP']), float(N['C2_VAR_APP'])])
    N['VAR_APP'] = f'{lo:.1f}–{hi:.1f}'
    lo, hi = sorted([float(N['C1_VAR_MEAS']), float(N['C2_VAR_MEAS'])])
    N['VAR_MEAS'] = f'{lo:.1f}–{hi:.1f}'
    N['ALPHA_FLAG'] = f"{N['C1_ALPHA_FLAG']} and {N['C2_ALPHA_FLAG']}"


def variance_good():
    if not os.path.exists('results/variance_good.json'):
        return
    vg = json.load(open('results/variance_good.json'))
    N['N_GOOD_INSTR_WORD'] = word(len(vg['instruments']))
    for ds, lab in (('c1s', 'C1'), ('c2s', 'C2')):
        v = vg[f'variance_{ds}']
        N[f'{lab}_VAR_GOOD_MEAS'] = p1(v['instrument'] + v['definition'] + v['instrument x definition'])
        N[f'{lab}_VAR_GOOD_APP'] = p1(v['app'])
        u = vg[f'variance_rule_{ds}']
        N[f'{lab}_VAR_RULE_GOOD_INSTR'] = p1(u['instrument'])
        N[f'{lab}_VAR_RULE_GOOD_APP'] = p1(u['app'])
    a = sorted([float(N['C1_VAR_GOOD_MEAS']), float(N['C2_VAR_GOOD_MEAS'])])
    N['VAR_GOOD_MEAS'] = f'{a[0]:.1f}–{a[1]:.1f}'
    b = sorted([float(N['C1_VAR_RULE_GOOD_INSTR']), float(N['C2_VAR_RULE_GOOD_INSTR'])])
    N['VAR_RULE_GOOD_INSTR_MIN'], N['VAR_RULE_GOOD_INSTR_MAX'] = f'{b[0]:.1f}', f'{b[1]:.1f}'
    c = sorted([float(N['C1_VAR_MEAS']), float(N['C2_VAR_MEAS'])] + a)
    N['VAR_SHARE_PHRASE_MIN'], N['VAR_SHARE_PHRASE_MAX'] = f'{c[0]:.0f}', f'{c[-1]:.0f}'


def llm_extras():
    tl = json.load(open('results/timing_llm.json')) if os.path.exists('results/timing_llm.json') else {}
    for m in ('qwen3-8b', 'mistral-7b', 'phi4-mini', 'olmo2-1b'):
        k = f'{m}#P1|c1s'
        if k in tl:
            N[f'THR_{m.replace("-", "_").upper()}'] = f"{tl[k]['per_sec']:.0f}"
            N[f'MASS_{m.replace("-", "_").upper()}'] = f"{tl[k]['median_label_mass']:.2f}"
    # prompt sensitivity on the ps subset
    ids, texts, rating, meta = C.load('ps')
    import mismatch as M
    from s07_rates import aligned
    from sklearn.metrics import cohen_kappa_score
    rows = []
    for m in ('qwen3-8b', 'mistral-7b', 'phi4-mini', 'olmo2-1b'):
        labs = {}
        for pid in ('P1', 'P2', 'P3'):
            src = 'ps'
            tag = f'{m}#{pid}'
            if pid == 'P1':
                # P1 scores come from the corpus samples
                parts = []
                for ds in ('c1s', 'c2s'):
                    if C.have(ds, tag):
                        parts.append(C.load_scores(ds, tag))
                if not parts:
                    continue
                sc = pd.concat(parts).drop_duplicates('row_id').set_index('row_id').reindex(ids)
            else:
                if not C.have(src, tag):
                    continue
                sc = aligned(src, tag, ids)
            if sc['s'].isna().mean() > 0.05:
                continue
            labs[pid] = M.labels(sc.fillna(0), tag)
            A, B = M.flags(sc.fillna(0), rating, tag, 'rule')
            rows.append({'model': m, 'prompt': pid, 'rate': float((A | B).mean())})
        if len(labs) == 3:
            ks = [cohen_kappa_score(labs[a], labs[b]) for a, b in (('P1', 'P2'), ('P1', 'P3'), ('P2', 'P3'))]
            N[f'PS_KAPPA_{m.replace("-", "_").upper()}'] = f'{np.mean(ks):.2f}'
    ks_ = [float(v) for k, v in N.items() if k.startswith('PS_KAPPA_') and k not in ('PS_KAPPA_MIN', 'PS_KAPPA_MAX')]
    if ks_:
        N['PS_KAPPA_MIN'], N['PS_KAPPA_MAX'] = f'{min(ks_):.2f}', f'{max(ks_):.2f}'
    ms_ = [float(C.load_scores('c1s', f'{m}#P1')['label_mass'].median())
           for m in ('qwen3-8b', 'mistral-7b', 'phi4-mini', 'olmo2-1b') if C.have('c1s', f'{m}#P1')]
    if ms_:
        N['MASS_MIN'] = f'{np.floor(min(ms_) * 100) / 100:.2f}'
    if rows:
        d = pd.DataFrame(rows)
        rng = d.groupby('model').rate.agg(lambda x: x.max() - x.min())
        large = [m for m in ('qwen3-8b', 'mistral-7b', 'phi4-mini') if m in rng.index]
        if large:
            N['PS_RANGE_LARGE_MIN'], N['PS_RANGE_LARGE_MAX'] = p1(rng[large].min()), p1(rng[large].max())
            kl = [float(N[f'PS_KAPPA_{m.replace("-", "_").upper()}']) for m in large
                  if f'PS_KAPPA_{m.replace("-", "_").upper()}' in N]
            if kl:
                N['PS_KAPPA_LARGE_MIN'], N['PS_KAPPA_LARGE_MAX'] = f'{min(kl):.2f}', f'{max(kl):.2f}'
        if 'olmo2-1b' in rng.index:
            N['PS_RANGE_OLMO'] = p1(rng['olmo2-1b'])
            N['PS_KAPPA_OLMO'] = N.get('PS_KAPPA_OLMO2_1B', '')
        N['PS_RATE_RANGE_MAX'] = p1(rng.max())
        N['PS_RATE_RANGE_MIN'] = p1(rng.min())
        d.to_csv('results/prompt_sensitivity.csv', index=False)
    # precision ablation
    d = pd.read_csv('results/rates_corpus.csv')
    for ds, lab in (('c1s', 'C1'), ('c2s', 'C2')):
        g = d[(d.dataset == ds) & (d.definition == 'rule') & (d.type == 'any') & (d.dedup == 'reviewId')]
        g = g.set_index('instrument').rate
        if 'olmo2-1b#P1' in g and 'olmo2-1b-q4#P1' in g:
            N[f'{lab}_Q4_DIFF'] = p1(abs(g['olmo2-1b#P1'] - g['olmo2-1b-q4#P1']))


def judge():
    try:
        j = pd.read_csv('results/rates_judge.csv')
    except (FileNotFoundError, pd.errors.EmptyDataError):
        j = pd.DataFrame(columns=['dataset', 'task', 'subset', 'rate', 'instrument'])
    g = j[(j.dataset == 'c1s') & (j.task == 'judge') & (j.subset == 'all')]
    if len(g):
        N['JUDGE_MIN'], N['JUDGE_MAX'] = p1(g.rate.min()), p1(g.rate.max())
    g2 = j[(j.dataset == 'c2s') & (j.task == 'judge') & (j.subset == 'all')]
    if len(g2):
        N['C2_JUDGE_MIN'], N['C2_JUDGE_MAX'] = p1(g2.rate.min()), p1(g2.rate.max())
    d = pd.read_csv('results/rates_corpus.csv')
    d = d[(d.dataset == 'c1s') & (d.definition == 'rule') & (d.type == 'any') & (d.dedup == 'reviewId')]
    r = d[d.instrument.isin(LLM)].rate
    if len(r):
        N['LLM_RULE_MIN'], N['LLM_RULE_MAX'] = p1(r.min()), p1(r.max())
    # direct judgement versus the same model's polarity decision rule, on the same C1 reviews
    import mismatch as M
    from s07_rates import aligned
    from sklearn.metrics import cohen_kappa_score
    ids, texts, rating, meta = C.load('c1s')
    w = meta['w'].values
    kap, rj, rr = {}, {}, {}
    for m in ('qwen3-8b', 'mistral-7b', 'phi4-mini', 'olmo2-1b'):
        if not (C.have('c1s', f'{m}#M1') and C.have('c1s', f'{m}#P1')):
            continue
        sj = aligned('c1s', f'{m}#M1', ids)['s'].values
        ok = ~np.isnan(sj) & (np.asarray(rating, float) != 3)      # the decision rule is defined off 3 stars
        A, B = M.flags(aligned('c1s', f'{m}#P1', ids), rating, f'{m}#P1', 'rule')
        fr = (np.nan_to_num(A) | np.nan_to_num(B)).astype(bool)[ok]
        fj = sj[ok] >= 0.5
        kap[m] = cohen_kappa_score(fj, fr)
        rj[m] = np.sum(w[ok] * fj) / np.sum(w[ok])
        rr[m] = np.sum(w[ok] * fr) / np.sum(w[ok])
    if kap:
        k = pd.Series(kap)
        N['JUDGE_RULE_KAPPA_MIN'], N['JUDGE_RULE_KAPPA_MAX'] = f2(k.min()), f2(k.max())
        N['JUDGE_POLAR_MIN'], N['JUDGE_POLAR_MAX'] = p1(min(rj.values())), p1(max(rj.values()))
        N['RULE_SAME_MIN'], N['RULE_SAME_MAX'] = p1(min(rr.values())), p1(max(rr.values()))
        ratio = pd.Series(rj) / pd.Series(rr)
        N['JUDGE_RULE_RATIO_MIN'], N['JUDGE_RULE_RATIO_MAX'] = f'{ratio.min():.1f}', f'{ratio.max():.1f}'
        pd.DataFrame({'kappa': k, 'rate_judge': pd.Series(rj), 'rate_rule_same_reviews': pd.Series(rr)}).to_csv(
            'results/judge_vs_rule_c1.csv')
    # review-level validity on AWARE reviews (human sentence labels)
    v = json.load(open('results/validation.json'))
    ja = v.get('judge_aware_rev', {})
    if ja:
        anyk = next(iter(ja.values()))
        N['AW_REV_ELIG_N'] = comma(anyk['dominant']['n'])
        N['AW_REV_HUMAN_DOM'] = p1(anyk['dominant']['human_prevalence'])
        N['AW_REV_HUMAN_ANY'] = p1(anyk['any']['human_prevalence'])
        rule = pd.Series({k: x['dominant']['f1'] for k, x in ja.items() if k in MAIN})
        N['RULE_AW_F1_MIN'], N['RULE_AW_F1_MAX'] = f2(rule.min()), f2(rule.max())
        N['RULE_AW_F1_BEST'] = S.pretty(rule.idxmax())
        m1 = {k: x for k, x in ja.items() if '#M1' in k}
        if m1:
            f = pd.Series({k: x['dominant']['f1'] for k, x in m1.items()})
            N['JUDGE_AW_F1_MIN'], N['JUDGE_AW_F1_MAX'] = f2(f.min()), f2(f.max())
            N['JUDGE_AW_F1_BEST'] = S.pretty(f.idxmax()).replace(' (judge)', '')
            N['JUDGE_AW_F1_BEST_P'] = f2(m1[f.idxmax()]['dominant']['precision'])
            N['JUDGE_AW_F1_BEST_R'] = f2(m1[f.idxmax()]['dominant']['recall'])
            rate = pd.Series({k: x['dominant']['instrument_prevalence'] for k, x in m1.items()})
            N['JUDGE_AW_RATE_MIN'], N['JUDGE_AW_RATE_MAX'] = p1(rate.min()), p1(rate.max())
            # judgments on human-consistent low-rated reviews (negative text, 1-2 stars): any Yes is an error
            lc = pd.Series({k: x['flag_rate']['low_consistent'] for k, x in m1.items()})
            N['JUDGE_LOWCONS_MIN'], N['JUDGE_LOWCONS_MAX'] = p1(lc.min()), p1(lc.max())
            N['JUDGE_LOWCONS_N'] = comma(next(iter(m1.values()))['flag_rate_n']['low_consistent'])
            hi = lc[lc >= 0.5]
            N['JUDGE_LOWCONS_HIGH_N'] = word(len(hi))
            N['JUDGE_LOWCONS_HIGH_MIN'] = p1(hi.min()) if len(hi) else ''
            lcr = pd.Series({k: x['flag_rate']['low_contradictory'] for k, x in m1.items()})
            N['JUDGE_LOWCONTR_MIN'], N['JUDGE_LOWCONTR_MAX'] = p1(lcr.min()), p1(lcr.max())
            N['JUDGE_LOW_DIFF_MAX'] = f"{100 * (lc - lcr).abs().max():.0f}"
            N['JUDGE_LOW_ALL_N'] = word(int(((lc >= 0.9) & (lcr >= 0.9)).sum()))
            rl = pd.Series({k: x['flag_rate']['low_consistent'] for k, x in ja.items() if k in MAIN})
            N['RULE_LOWCONS_MAX'] = p1(rl.max())
            N['RULE_LOWCONS_NEURAL_MAX'] = p1(rl[[i for i in NEURAL if i in rl.index]].max())
            gain = pd.Series({k.split('#')[0]: x['dominant']['f1'] - ja[k.split('#')[0] + '#P1']['dominant']['f1']
                              for k, x in m1.items() if k.split('#')[0] + '#P1' in ja})
            if len(gain):
                N['JUDGE_GAIN_MIN'], N['JUDGE_GAIN_MAX'] = signed(gain.min(), 2), signed(gain.max(), 2)
                N['JUDGE_GAIN_NPOS'] = str(int((gain > 0).sum()))
                N['JUDGE_GAIN_N'] = str(len(gain))
                npos, ng = int((gain > 0.005).sum()), len(gain)
                N['JUDGE_GAIN_PHRASE'] = ('above that of the decision rule of the same model in every case' if npos == ng
                                          else 'no higher than that of the decision rule of the same model' if npos == 0
                                          else f'above that of the decision rule of the same model for {word(npos)} of '
                                               f'the {word(ng)} models')


def rq3():
    v = json.load(open('results/validation.json'))
    pa, ct, co = v['polarity_aware'], v['polarity_ct'], v['contradiction_aware_sent']
    hi, lo = v['polarity_aware_hi'], v['polarity_aware_lo']
    N['AW_HUMAN_CONTR'] = p1(next(iter(co.values()))['human_prevalence'])
    aw = pd.read_parquet(f'{C.PROC}/aware_sent.parquet')
    hb = ((aw.human == 'negative') & (aw.rating >= 4)).sum()
    ha = ((aw.human == 'positive') & (aw.rating <= 2)).sum()
    N['AW_CONTR_SHARE_B'] = p1(hb / (ha + hb))
    N['AW_CONTR_N'] = comma(next(iter(co.values()))['n'])
    f1s = pd.Series({k: x['f1'] for k, x in co.items() if k in MAIN})
    N['CONTR_F1_MIN'], N['CONTR_F1_MAX'] = f2(f1s.min()), f2(f1s.max())
    N['CONTR_F1_BEST'] = S.pretty(f1s.idxmax())
    rec = pd.Series({k: x['recall'] for k, x in co.items() if k in MAIN})
    N['CONTR_R_MIN'], N['CONTR_R_MAX'] = f2(rec.min()), f2(rec.max())
    bias = pd.Series({k: x['bias_pp'] for k, x in co.items() if k in MAIN})
    N['CONTR_BIAS_MIN'], N['CONTR_BIAS_MAX'] = signed(bias.min(), 1), signed(bias.max(), 1)
    mf = pd.Series({k: x['macro_f1_binary'] for k, x in pa.items() if k in MAIN})
    N['AW_F1_MIN'], N['AW_F1_MAX'] = f2(mf.min()), f2(mf.max())
    N['AW_F1_BEST'] = S.pretty(mf.idxmax())
    cf = pd.Series({k: x['macro_f1_binary'] for k, x in ct.items() if k in MAIN})
    N['CT_F1_MIN'], N['CT_F1_MAX'] = f2(cf.min()), f2(cf.max())
    N['CT_F1_BEST'] = S.pretty(cf.idxmax())
    J = pd.Series({k: x['tpr_neg'] - x['fpr_neg'] for k, x in ct.items() if k in MAIN})
    N['CT_J_LEX'] = '/'.join(f2(J[i]) for i in LEX if i in J)
    for i in LEX:
        N[f'CT_J_{i.upper()}'] = f2(J[i])
    N['CT_J_ALL_NEURAL_ABOVE_LEX'] = 'yes' if J[[i for i in NEURAL if i in J]].min() > J[LEX].max() else 'no'
    N['CT_J_MIN_NEURAL_I'] = S.pretty(J[[i for i in NEURAL if i in J]].idxmin())
    ENC = ['twitter-roberta', 'hartmann-3c', 'siebert', 'distilbert-sst2', 'nlptown-5star', 'ft-aware', 'ft-rating']
    for lab, src in (('CT', cf), ('AW', mf)):
        l = src[[i for i in LLM if i in src]]
        e = src[[i for i in ENC if i in src]]
        if len(l):
            N[f'{lab}_F1_LLM_MIN'], N[f'{lab}_F1_LLM_MAX'] = f2(l.min()), f2(l.max())
            N[f'{lab}_F1_LLM_BEST'] = S.pretty(l.idxmax())
        N[f'{lab}_F1_ENC_MIN'], N[f'{lab}_F1_ENC_MAX'] = f2(e.min()), f2(e.max())
    N['CT_J_NEURAL_MIN'] = f2(J[[i for i in NEURAL if i in J]].min())
    if 'olmo2-1b#P1' in J:
        N['CT_J_OLMO'] = f2(J['olmo2-1b#P1'])
    N['N_J_LOW'] = word(int((J[[i for i in MAIN if i in J]] < 0.5).sum()))
    l_ = cf[[i for i in LLM if i in cf]]
    e_ = cf[[i for i in ENC if i in cf]]
    if len(l_):
        lo_, hi_ = f2(l_.min()), f2(l_.max())
        l_, e_ = l_.round(2), e_.round(2)
        if l_.max() == e_.max() and l_.min() < e_.min():
            N['LLM_ACCURACY_SENTENCE'] = (f"The LLMs' macro-F1 on the CT reviews ranged from {lo_} ({S.pretty(l_.idxmin())}) to "
                                          f'{hi_}, against {f2(e_.min())} to {f2(e_.max())} for the encoders, so the best LLM '
                                          f'matched but did not exceed the best fine-tuned encoder.')
        elif l_.min() >= e_.min() - 1e-9 and l_.max() <= e_.max() + 1e-9:
            N['LLM_ACCURACY_SENTENCE'] = (f"The LLMs' macro-F1 on the CT reviews, {lo_} to {hi_}, matched that of the "
                                          f'fine-tuned encoders ({f2(e_.min())} to {f2(e_.max())}) rather than exceeding it.')
        elif l_.max() <= e_.max() + 1e-9:
            N['LLM_ACCURACY_SENTENCE'] = (f"The LLMs' macro-F1 on the CT reviews ranged from {lo_} ({S.pretty(l_.idxmin())}) to "
                                          f'{hi_}, against {f2(e_.min())} to {f2(e_.max())} for the encoders, so no model '
                                          f'exceeded the best fine-tuned encoder.')
        else:
            N['LLM_ACCURACY_SENTENCE'] = (f"The LLMs' macro-F1 on the CT reviews ranged from {lo_} to {hi_}, against "
                                          f'{f2(e_.min())} to {f2(e_.max())} for the encoders, with {S.pretty(l_.idxmax())} '
                                          f'above the best encoder.')
    neu = pd.Series({k: x['neutral_share'] for k, x in pa.items() if k in MAIN})
    N['AW_NEU_TWR'] = p1(neu.get('twitter-roberta', np.nan))
    # rating-stratum dependence of the negative TPR
    dt = pd.Series({k: lo[k]['tpr_neg'] - hi[k]['tpr_neg'] for k in hi if k in lo and k in MAIN})
    N['STRAT_TPR_DROP_MIN'], N['STRAT_TPR_DROP_MAX'] = p1(dt[dt > 0].min()), p1(dt[dt > 0].max())
    N['STRAT_TPR_DROP_N'] = str(int((dt > 0).sum()))
    N['STRAT_N'] = str(len(dt))
    N['STRAT_PHRASE'] = (f'For all {word(len(dt))} instruments' if (dt > 0).all()
                         else f'For {word(int((dt > 0).sum()))} of {word(len(dt))} instruments')
    q = pd.read_csv('results/quantification.csv')
    q = q[q.instrument.isin(MAIN)]
    for ds, lab in (('c1s', 'C1'), ('c2s', 'C2')):
        g = q[(q.dataset == ds) & (q.scheme == 'ct')].set_index('instrument')
        good = g[g.den_B >= 0.5]
        N[f'{lab}_CC_SD'] = p1(g.CC.std())
        N[f'{lab}_ACC_SD'] = p1(g.ACC.std())
        N[f'{lab}_CC_SD_GOOD'] = p1(good.CC.std())
        N[f'{lab}_ACC_SD_GOOD'] = p1(good.ACC.std())
        N[f'{lab}_CC_MIN_GOOD'], N[f'{lab}_CC_MAX_GOOD'] = p1(good.CC.min()), p1(good.CC.max())
        N[f'{lab}_ACC_MIN_GOOD'], N[f'{lab}_ACC_MAX_GOOD'] = p1(good.ACC.min()), p1(good.ACC.max())
        N[f'{lab}_ACC_MED_GOOD'] = p1(good.ACC.median())
        N[f'{lab}_ACCB_MIN_GOOD'], N[f'{lab}_ACCB_MAX_GOOD'] = p1(good.ACC_B.min()), p1(good.ACC_B.max())
        N[f'{lab}_CCB_MIN_GOOD'], N[f'{lab}_CCB_MAX_GOOD'] = p1(good.CC_B.min()), p1(good.CC_B.max())
        N[f'{lab}_N_GOOD'] = str(len(good))
        N[f'{lab}_N_GOOD_WORD'] = word(len(good), cap=True)
        for i in LEX:
            if i in g.index:
                N[f'{lab}_ACC_{i.upper()}'] = p1(g.loc[i, 'ACC'])
        if 'olmo2-1b#P1' in g.index:
            N[f'{lab}_ACC_OLMO'] = p1(g.loc['olmo2-1b#P1', 'ACC'])
        N[f'{lab}_N_ALL'] = str(len(g))
        ga = q[(q.dataset == ds) & (q.scheme == 'aware_strat')]
        N[f'{lab}_AW_ZERO'] = str(int((ga.ACC_B <= 1e-9).sum()))
        N[f'{lab}_AW_ZERO_WORD'] = word(int((ga.ACC_B <= 1e-9).sum()))
        N[f'{lab}_AW_N'] = str(len(ga))
        gs = q[(q.dataset == ds) & (q.scheme == 'ct_strict')].set_index('instrument')
        common = good.index.intersection(gs.index)
        N[f'{lab}_STRICT_MAXDIFF'] = p2((gs.loc[common, 'ACC'] - good.loc[common, 'ACC']).abs().max())
        # spread across instruments under paired bootstrap replicates (corpus and CT data resampled jointly)
        if os.path.exists('results/quant_boot.npz'):
            zb = np.load('results/quant_boot.npz')
            reps = [zb[f'{ds}--{i.replace("#", "__")}--ct'] for i in good.index if f'{ds}--{i.replace("#", "__")}--ct' in zb]
            if len(reps) >= 3:
                R = np.stack(reps)                       # instruments x (CC, ACC) x replicates
                sd_cc, sd_acc = np.nanstd(R[:, 0], axis=0, ddof=1), np.nanstd(R[:, 1], axis=0, ddof=1)
                ratio = sd_acc / sd_cc
                N[f'{lab}_SD_RATIO'] = f2(np.nanmedian(ratio))
                N[f'{lab}_SD_RATIO_CI'] = f'{np.nanquantile(ratio, 0.05):.2f}–{np.nanquantile(ratio, 0.95):.2f}'
                N[f'{lab}_SD_ACC_CI'] = f'{100 * np.nanquantile(sd_acc, 0.05):.1f}–{100 * np.nanquantile(sd_acc, 0.95):.1f}'
                N[f'{lab}_SD_CC_CI'] = f'{100 * np.nanquantile(sd_cc, 0.05):.1f}–{100 * np.nanquantile(sd_cc, 0.95):.1f}'
                N[f'{lab}_SD_SHARE_LOWER'] = p1(np.nanmean(sd_acc < sd_cc))
        lx = g.loc[[i for i in LEX if i in g.index]]
        N[f'{lab}_ACC_LEX'] = '/'.join(p1(x) for x in lx.ACC)
    N['SD_CC'] = f"{N['C1_CC_SD_GOOD']} and {N['C2_CC_SD_GOOD']}"
    N['SD_ACC'] = f"{N['C1_ACC_SD_GOOD']} and {N['C2_ACC_SD_GOOD']}"
    N['ACC_RANGE'] = f"{N['C1_ACC_MIN_GOOD']}–{N['C1_ACC_MAX_GOOD']}% (C1) and {N['C2_ACC_MIN_GOOD']}–{N['C2_ACC_MAX_GOOD']}% (C2)"
    N['ACC_ALL_MIN'] = f"{min(float(N['C1_ACC_MIN_GOOD']), float(N['C2_ACC_MIN_GOOD'])):.1f}"
    N['ACC_ALL_MAX'] = f"{max(float(N['C1_ACC_MAX_GOOD']), float(N['C2_ACC_MAX_GOOD'])):.1f}"
    cf = pd.read_csv('results/conformal.csv')
    cf = cf[cf.instrument.isin(MAIN)]
    N['CONF_COV_CT_MIN'], N['CONF_COV_CT_MAX'] = f2(cf.coverage_ct_holdout.min()), f2(cf.coverage_ct_holdout.max())
    N['CONF_COV_AW_MIN'], N['CONF_COV_AW_MAX'] = f2(cf.coverage_aware.min()), f2(cf.coverage_aware.max())
    c1 = cf[cf.dataset == 'c1s']
    N['CONF_CERT_MIN'], N['CONF_CERT_MAX'] = p1(c1.certain_mismatch.min()), p1(c1.certain_mismatch.max())
    lc = v['latent_class']
    N['DS_C1'], N['DS_C2'] = p1(lc['c1s']['mismatch_rate']), p1(lc['c2s']['mismatch_rate'])
    N['DS_AW_F1'] = f2(lc['aware_sent']['contradiction_f1'])


def prose_name(n):
    """Cluster label inside a sentence: lower-case initial except for proper nouns."""
    return n if n.split()[0] in ('Skype',) else n[0].lower() + n[1:]


def rq4():
    b = pd.read_csv('results/cluster_benchmark.csv')
    ks = pd.read_csv('results/k_sweep_c1.csv')
    if 'composite' in ks.columns:
        N['K_SEL'] = str(int(ks.loc[ks.composite.idxmax(), 'k']))
    N['K_BEST_SIL'] = str(int(ks.loc[ks.silhouette.idxmax(), 'k']))
    N['K_BEST_ARI'] = str(int(ks.loc[ks.ari_stability.idxmax(), 'k']))
    N['K_BEST_NPMI'] = str(int(ks.loc[ks.npmi.idxmax(), 'k']))
    ksel = ks.loc[ks.composite.idxmax()] if 'composite' in ks.columns else ks[ks.k == 14].iloc[0]
    N['KSEL_SIL'], N['KSEL_ARI'], N['KSEL_NPMI'] = f3(ksel.silhouette), f2(ksel.ari_stability), f3(ksel.npmi)
    N['SIL_RANGE'] = f'{ks.silhouette.min():.3f}–{ks.silhouette.max():.3f}'
    N['SIL_MIN'], N['SIL_MAX'] = f'{ks.silhouette.min():.3f}', f'{ks.silhouette.max():.3f}'
    for ds, lab in (('c1', 'C1'), ('c2', 'C2')):
        g = b[b.dataset == ds].set_index('method')
        for m in g.index:
            key = m.replace('-', '_').upper()
            N[f'{lab}_{key}_EPS2'] = f3(g.loc[m, 'eps2_rating'])
            N[f'{lab}_{key}_NPMI'] = f3(g.loc[m, 'npmi'])
            N[f'{lab}_{key}_ARI'] = f2(g.loc[m, 'ari_stability_mean']) if np.isfinite(g.loc[m, 'ari_stability_mean']) else 'n/a'
            N[f'{lab}_{key}_V'] = f3(g.loc[m, 'cramers_v'])
        N[f'{lab}_HDB_NOISE'] = p1(g.loc['umap-hdbscan', 'noise_share']) if 'umap-hdbscan' in g.index else 'n/a'
        N[f'{lab}_HDB_K'] = str(int(g.loc['umap-hdbscan', 'k_eff'])) if 'umap-hdbscan' in g.index else 'n/a'
        N[f'{lab}_BEST_EPS2_M'] = METHOD_PROSE.get(g.eps2_rating.idxmax(), g.eps2_rating.idxmax())
        N[f'{lab}_BEST_EPS2'] = f3(g.eps2_rating.max())
        N[f'{lab}_BEST_NPMI_M'] = METHOD_PROSE.get(g.npmi.idxmax(), g.npmi.idxmax())
    cm = json.load(open('results/cluster_mismatch.json'))
    for ds, lab in (('c1s', 'C1'), ('c2s', 'C2')):
        s = cm[ds]
        N[f'{lab}_CL_W'] = f2(s['kendall_W'])
        N[f'{lab}_CL_RHO'] = f2(s['spearman_mean'])
        el = pd.Series(s['clusters_elevated_by_n_instruments'])
        k = s['n_instruments']
        N[f'{lab}_CL_ROBUST_N'] = str(int((el >= 0.75 * k).sum()))
        N[f'{lab}_CL_ROBUST_N_WORD'] = word(int((el >= 0.75 * k).sum()), cap=False)
        N[f'{lab}_CL_ALL_N'] = str(int((el == k).sum()))
        N[f'{lab}_CL_ALL_N_WORD'] = word(int((el == k).sum()))
    # named hotspots of C1 (clusters elevated under at least three quarters of the instruments)
    cmc = pd.read_csv('results/cluster_mismatch.csv')
    names = json.load(open('results/cluster_names_c1.json'))
    g = cmc[cmc.dataset == 'c1s']
    agg = g.groupby('cluster').agg(med=('rate_B', 'median'), nel=('elevated', 'sum'), ninst=('instrument', 'nunique'))
    hot = agg[agg.nel >= 0.75 * agg.ninst].sort_values('med', ascending=False)
    if len(hot):
        parts = [f"{prose_name(names[str(c)])} ({100 * r.med:.1f}%)" for c, r in hot.iterrows()]
        lst = ', '.join(parts[:-1]) + ', and ' + parts[-1] if len(parts) > 2 else ' and '.join(parts)
        N['CLUSTER_HOTSPOT_SENTENCE'] = (f'Ordered by the median Type B rate over instruments, these clusters were {lst}.')
        short = [prose_name(names[str(c)]) for c in hot.index[:3]]
        N['HOTSPOT_SHORT'] = ', '.join(short[:-1]) + ', and ' + short[-1] if len(short) > 2 else ' and '.join(short)
        N['HOTSPOT_N'] = str(len(hot))
    lowc = agg.sort_values('med').head(2)
    N['CLUSTER_LOW_SENTENCE'] = ' and '.join(f"{prose_name(names[str(c)])} ({100 * r.med:.1f}%)" for c, r in lowc.iterrows())
    dr = json.load(open('results/drivers.json'))
    la = dr['lexicon_audit']
    N['LEX_ABSENT'] = str(la['absent_from_vader'])
    if os.path.exists(f'{C.PROC}/c1s_features.parquet'):          # share of C1 reviews with emoji (design-weighted)
        ftr = pd.read_parquet(f'{C.PROC}/c1s_features.parquet')
        ids_, _, _, meta_ = C.load('c1s')
        ftr = ftr.merge(pd.DataFrame({'row_id': ids_, 'w': meta_['w'].values}), on='row_id')
        N['C1_EMOJI_SHARE'] = p1(float(np.sum(ftr.w * ftr.has_emoji) / ftr.w.sum()))
    N['LEX_NOTNEG'] = str(la['present_not_negative'])
    N['LEX_NEG'] = str(la['negative_in_vader'])
    N['LEX_COVER'] = p1(la['token_coverage_low_rated'])
    ex = [f'“{t}”' for t in la['top_absent_terms'][:8]]
    N['LEX_EXAMPLES'] = ', '.join(ex[:-1]) + ', and ' + ex[-1]
    N['LEX_NOTNEG_WORD'] = word(la['present_not_negative'])
    for ds, lab in (('c1s', 'C1'), ('c2s', 'C2')):
        d = dr[f'drivers_{ds}']
        vr = d.get('vader_vs_roberta', {})
        if vr:
            N[f'{lab}_DIS_BASE'] = p1(vr['base_rate'])
            for k, nm in (('has_contrast', 'CONTRAST'), ('has_negation', 'NEG'), ('has_emoji', 'EMOJI'),
                          ('has_uncovered_complaint', 'UNCOV'), ('vader_coverage', 'COVER'),
                          ('caps_share', 'CAPS'), ('log_words', 'LEN'), ('oov_share', 'OOV')):
                if k in vr['or']:
                    N[f'{lab}_OR_{nm}'] = f2(vr['or'][k])
                    N[f'{lab}_OR_{nm}_CI'] = f"{vr['ci_lo'][k]:.2f}–{vr['ci_hi'][k]:.2f}"
            N[f'{lab}_DIS_R2'] = f2(vr['pseudo_r2'])
        N[f'{lab}_DISSENT_MEAN'] = p1(d['mean_dissent'])
        h = dr[f'hidden_{ds}']
        comp = {k.split('|')[1]: v for k, v in h.items() if k.startswith('complaint_rate_high|') and 'majority' not in k}
        if comp:
            N[f'{lab}_COMP_MIN'], N[f'{lab}_COMP_MAX'] = p1(min(comp.values())), p1(max(comp.values()))
            N[f'{lab}_COMP_MAJ'] = p1(h['complaint_rate_high|majority'])
        negp = {k.split('|')[1]: v for k, v in h.items() if k.startswith('negpolarity_rate_high|')}
        if negp:
            N[f'{lab}_NEGPOL_TWR'] = p1(negp.get('twitter-roberta', np.nan))
            N[f'{lab}_NEGPOL_MED'] = p1(np.median(list(negp.values())))
        cnp = {k.split('|')[1]: v for k, v in h.items() if k.startswith('complaint_not_negpolarity|')}
        if cnp:
            N[f'{lab}_COMP_NOTNEG_TWR'] = p1(cnp.get('twitter-roberta', np.nan))
    aw = dr['aware_scoped']
    N['AW_SCOPED_ALL'] = p1(aw['all_reviews']['share_with_negative_sentence'])
    N['AW_SCOPED_FULL'] = p1(aw['fully_annotated']['share_with_negative_sentence'])
    N['AW_SCOPED_NEGDOM'] = p1(aw['all_reviews']['share_negative_dominant'])
    npol = {k.split('|')[1]: x for k, x in aw.items() if k.startswith('negpol_vs_human|') and k.split('|')[1] in MAIN}
    if npol:
        b = max(npol, key=lambda k: npol[k]['recall'])
        N['AW_NEGPOL_R_MAX'] = f2(npol[b]['recall'])
        N['AW_NEGPOL_R_MAX_I'] = S.pretty(b)
    # complaint presence relative to negative text among the same sampled 4-5 star reviews (C1)
    h = dr.get('hidden_c1s', {})
    comp = [v for k, v in h.items() if k.startswith('complaint_rate_high|') and 'majority' not in k]
    negp = [v for k, v in h.items() if k.startswith('negpolarity_rate_high|')]
    if comp and negp:
        ratio = np.median(comp) / np.median(negp)
        N['COMP_RATIO'] = f'{ratio:.1f}'
        N['COMP_RATIO_PHRASE'] = ('more common than' if ratio < 1.5 else 'about twice as common as' if ratio < 2.5
                                  else 'about three times as common as' if ratio < 3.5 else 'several times as common as')
    llmc = {k.split('|')[1]: x for k, x in aw.items() if k.startswith('llm_complaint_vs_human|')}
    f1_ = lambda x: 2 * x['precision'] * x['recall'] / max(x['precision'] + x['recall'], 1e-9)
    large = ('qwen3-8b', 'mistral-7b', 'phi4-mini')
    cf1 = [f1_(llmc[f'{m}#C1']) for m in large if f'{m}#C1' in llmc]
    nf1 = [f1_(aw[f'negpol_vs_human|{m}#P1']) for m in large if f'negpol_vs_human|{m}#P1' in aw]
    if cf1 and nf1:
        N['COMP_F1_LARGE_MIN'], N['COMP_F1_LARGE_MAX'] = f2(min(cf1)), f2(max(cf1))
        N['NEGPOL_F1_LARGE_MIN'], N['NEGPOL_F1_LARGE_MAX'] = f2(min(nf1)), f2(max(nf1))
    hc = dr.get('hidden_c1s', {})
    cl = [hc[f'complaint_rate_high|{m}#C1'] for m in large if f'complaint_rate_high|{m}#C1' in hc]
    if cl:
        N['C1_COMP_LARGE_MIN'], N['C1_COMP_LARGE_MAX'] = p1(min(cl)), p1(max(cl))
    if 'complaint_rate_high|olmo2-1b#C1' in hc:
        N['C1_COMP_OLMO'] = p1(hc['complaint_rate_high|olmo2-1b#C1'])
    if llmc:
        f1 = {k: 2 * x['precision'] * x['recall'] / max(x['precision'] + x['recall'], 1e-9) for k, x in llmc.items()}
        best = max(f1, key=f1.get)
        N['AW_LLM_BEST'] = S.pretty(best).replace(' (complaint)', '')
        N['AW_LLM_BEST_P'] = f2(llmc[best]['precision'])
        N['AW_LLM_BEST_R'] = f2(llmc[best]['recall'])
        N['AW_LLM_BEST_F1'] = f2(f1[best])
        N['AW_LLM_BEST_RATE'] = p1(llmc[best]['llm_rate'])
        N['AW_LLM_RATE_MIN'] = p1(min(x['llm_rate'] for x in llmc.values()))
        N['AW_LLM_RATE_MAX'] = p1(max(x['llm_rate'] for x in llmc.values()))
        N['AW_LLM_HUMAN_RATE'] = p1(llmc[best]['human_rate'])


if __name__ == '__main__':
    for fn in (corpus_numbers, rq1, rq2, variance_good, llm_extras, judge, rq3, rq4):
        try:
            fn()
        except Exception as e:
            import traceback
            traceback.print_exc()
            print('FAILED', fn.__name__, e)
    for k, v in list(N.items()):                     # true minus sign for negative numbers
        if isinstance(v, str) and re.match(r'^-\d', v):
            N[k] = chr(0x2212) + v[1:]
    json.dump(N, open('results/numbers.json', 'w', encoding='utf-8'), indent=1, ensure_ascii=False)
    for k, v in sorted(N.items()):
        print(f'{k:28s} {v}')
