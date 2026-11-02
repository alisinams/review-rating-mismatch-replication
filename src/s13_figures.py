"""All manuscript figures, drawn in one house style (figstyle.py)."""
import json, os, sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Patch
from matplotlib.lines import Line2D
import figstyle as S
import common as C
import mismatch as M
from s07_rates import aligned

S.use()
ORDER = ['vader', 'textblob', 'twitter-roberta', 'hartmann-3c', 'siebert', 'distilbert-sst2',
         'nlptown-5star', 'ft-aware', 'ft-rating', 'qwen3-8b#P1', 'mistral-7b#P1', 'phi4-mini#P1',
         'olmo2-1b#P1']
DEFS = ['gap2', 'explicit@0.3', 'explicit@0.5', 'explicit@0.7', 'rule']
DEF_SHORT = {'gap2': 'Star gap\n≥ 2', 'explicit@0.3': 'Threshold\nτ = 0.3',
             'explicit@0.5': 'Threshold\nτ = 0.5', 'explicit@0.7': 'Threshold\nτ = 0.7',
             'rule': 'Decision\nrule'}
CORPUS = {'c1s': 'C1  Kaggle snapshot (20 apps)', 'c2s': 'C2  2026 crawl (39 apps)'}


def fam(i):
    base = i.split('#')[0]
    return C.INSTRUMENTS.get(base, 'llm')


def present(names):
    return [i for i in ORDER if i in set(names)]


# ----------------------------------------------------------------------------- Fig 1
def fig_design():
    fig, ax = plt.subplots(figsize=(S.COL2, 3.35))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 46)
    ax.axis('off')
    cols = [(1, 'Data'), (26.5, 'Measurement instruments'), (52, 'Operational definitions'),
            (76.5, 'Estimation and analysis')]
    for x, t in cols:
        ax.text(x + 11, 44.2, t, ha='center', va='center', fontsize=8.2, fontweight='bold')

    def box(x, y, w, h, title, body, color, fc='white'):
        b = FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.25,rounding_size=0.9', lw=0.8,
                           ec=color, fc=fc)
        ax.add_patch(b)
        ax.add_patch(FancyBboxPatch((x, y + h - 0.35), w, 0.35, boxstyle='square,pad=0', lw=0,
                                    fc=color))
        ax.text(x + 0.9, y + h - 1.55, title, fontsize=6.9, fontweight='bold', va='top', color=S.INK)
        ax.text(x + 0.9, y + h - 3.8, body, fontsize=6.1, va='top', color='#333333', linespacing=1.28)

    blue, grey, green, orange = (S.FAMILY_COLOR['encoder'], '#595959', S.FAMILY_COLOR['tuned'],
                                 S.FAMILY_COLOR['llm'])
    box(1, 31.5, 22, 10.6, 'C1  Kaggle snapshot',
        '20 high-traffic apps\n100,542 English reviews\nsnapshot 2026-04-15', blue)
    box(1, 19.2, 22, 10.6, 'C2  Google Play crawl',
        '19 top + 20 long-tail apps\n106,347 English reviews\ncollected 2026-09-22', blue)
    box(1, 1.0, 22, 16.4, 'Human-labeled checks',
        'AWARE: 10,973 sentences,\nhuman polarity + review star\n(Apple App Store)\n\n'
        'CT reviews: 10,977 crowd\nlabels (Google Play and\nApp Store)', '#000000')
    box(26.5, 33.3, 22, 8.8, 'Lexicons (2)', 'VADER, TextBlob', grey)
    box(26.5, 21.3, 22, 10.3, 'Fine-tuned encoders (5)',
        'TW-RoBERTa, RoBERTa-3class,\nSiEBERT, DistilBERT-SST2,\nmBERT-5star', blue)
    box(26.5, 12.0, 22, 7.6, 'In-house DeBERTa-v3 (2)',
        'human-supervised (AWARE)\nrating-supervised (C1)', green)
    box(26.5, 1.0, 22, 7.9, 'Open-weight LLMs (4)',
        'Qwen3-8B, Mistral-7B,\nPhi-4-mini, OLMo-2-1B\nzero-shot label scoring', orange)
    box(52, 30.2, 22, 11.9, 'Polarity versus star',
        'star gap ≥ 2\npolarity threshold, τ = 0.3/0.5/0.7\ninstrument decision rule\n'
        'Type A: positive text, 1–2 stars\nType B: negative text, 4–5 stars', '#332288')
    box(52, 16.6, 22, 12.2, 'LLM judgments',
        'direct contradiction judgment\n(star rating shown)\ncomplaint presence in\n4–5 star reviews',
        orange)
    box(52, 1.0, 22, 8.4, 'Preprocessing factors',
        'duplicate rule (reviewId, content)\n4-bit vs bf16 weights\nprompt wording (3 variants)', grey)
    box(76.5, 32.3, 22.5, 9.8, 'RQ1  Spread of estimates',
        'rates with bootstrap CIs\nthreshold and duplicate rules\nprompt and precision ablations', '#332288')
    box(76.5, 21.4, 22.5, 9.4, 'RQ2  Agreement and variance',
        'Krippendorff α, Cohen κ\nANOVA-type decomposition\napp-ranking stability', '#332288')
    box(76.5, 9.4, 22.5, 10.5, 'RQ3  Validity and correction',
        'accuracy vs human labels\nCC / ACC / PCC prevalence\nconformal flags, latent classes', '#000000')
    box(76.5, 1.0, 22.5, 7.6, 'RQ4  Location and causes',
        'clusters (fold A/B split)\ndisagreement drivers, lexicon audit', green)
    arrow = dict(arrowstyle='-|>', lw=0.8, color='#7F7F7F', mutation_scale=8)
    for y in (36.8, 24.5):
        ax.annotate('', xy=(26.2, y), xytext=(23.3, y), arrowprops=arrow)
    ax.annotate('', xy=(26.2, 15.6), xytext=(23.3, 15.6), arrowprops=arrow)
    for y in (36.2, 23.0, 5.0):
        ax.annotate('', xy=(51.7, y), xytext=(48.8, y), arrowprops=arrow)
    for y in (37.0, 26.0, 5.0):
        ax.annotate('', xy=(76.2, y), xytext=(74.3, y), arrowprops=arrow)
    ax.annotate('', xy=(76.2, 9.9), xytext=(23.3, 9.9),
                arrowprops=dict(arrowstyle='-|>', lw=0.75, color='#000000', ls=(0, (3, 2)),
                                mutation_scale=7))
    ax.text(50, 10.3, 'human labels estimate instrument error rates', fontsize=5.8, ha='center',
            va='bottom', style='italic', color='#333333')
    S.save(fig, 'fig1_design')



def plain_log_ticks(axis, ticks):
    """Decimal tick labels (0.5, 1, 2) on a log axis instead of powers of ten."""
    from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator
    axis.set_major_locator(FixedLocator(ticks))
    axis.set_minor_locator(NullLocator())
    axis.set_major_formatter(FuncFormatter(lambda v, _: f'{v:g}'))


FAMILY_HANDLES = [Patch(color=S.FAMILY_COLOR[k], label=l) for k, l in
                  (('lexicon', 'Lexicon'), ('encoder', 'Fine-tuned encoder'), ('tuned', 'In-house DeBERTa'),
                   ('llm', 'Open-weight LLM'))]


# ----------------------------------------------------------------------------- Fig 2
def fig_landscape():
    d = pd.read_csv('results/rates_corpus.csv')
    d = d[(d.dedup == 'reviewId') & (d.type == 'any')]
    n_inst = len(present(d[d.dataset == 'c1s'].instrument.unique()))
    fig, axes = plt.subplots(1, 2, figsize=(S.COL2, 1.35 + 0.265 * n_inst), sharey=True)
    vmax = np.nanmax(d[d.dataset.isin(['c1s', 'c2s'])]['rate']) * 100
    for ax, ds in zip(axes, ['c1s', 'c2s']):
        g = d[d.dataset == ds]
        inst = present(g.instrument.unique())
        mat = np.array([[g[(g.instrument == i) & (g.definition == df)]['rate'].mean() * 100
                         for df in DEFS] for i in inst])
        im = ax.imshow(mat, cmap=S.SEQ, vmin=0, vmax=vmax, aspect='auto')
        for (r, c), v in np.ndenumerate(mat):
            if np.isfinite(v):
                ax.text(c, r, f'{v:.1f}', ha='center', va='center', fontsize=6.2,
                        color='white' if v > 0.55 * vmax else S.INK)
        ax.set_xticks(range(len(DEFS)))
        ax.set_xticklabels([DEF_SHORT[x] for x in DEFS], fontsize=6.4)
        ax.set_yticks(range(len(inst)))
        ax.set_yticklabels([S.pretty(i) for i in inst])
        for t, i in zip(ax.get_yticklabels(), inst):
            t.set_color(S.FAMILY_COLOR[fam(i)])
        ax.grid(False)
        ax.tick_params(length=0)
        for s in ax.spines.values():
            s.set_visible(False)
        ax.set_title(CORPUS[ds], fontsize=7.8)
    cb = fig.colorbar(im, ax=axes, shrink=0.85, pad=0.015, aspect=30)
    cb.set_label('Estimated mismatch rate (% of reviews)', fontsize=7)
    cb.outline.set_linewidth(0.4)
    fig.legend(handles=FAMILY_HANDLES, loc='outside lower center', ncol=4, fontsize=6.6)
    S.save(fig, 'fig2_landscape')


# ----------------------------------------------------------------------------- Fig 3
def fig_variance():
    rep = json.load(open('results/variance_agreement.json'))
    app = pd.read_csv('results/rates_app.csv')
    fig = plt.figure(figsize=(S.COL2, 2.9))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.0, 1.45])
    ax = fig.add_subplot(gs[0])
    comps = [('instrument', 'Instrument'), ('definition', 'Definition'),
             ('instrument x definition', 'Instrument × definition'), ('app', 'App'),
             ('instrument x app', 'Instrument × app'), ('definition x app', 'Definition × app'),
             ('Residual', 'Residual (3-way)')]
    colors = ['#D55E00', '#E69F00', '#F0B97A', '#0072B2', '#56B4E9', '#A6CEE3', '#D9D9D9']
    for yi, ds in enumerate(['c1s', 'c2s']):
        v = rep.get(f'variance_{ds}', {})
        left = 0
        for (k, lab), col in zip(comps, colors):
            w = v.get(k, 0) * 100
            ax.barh(yi, w, left=left, color=col, edgecolor='white', lw=0.5, height=0.55,
                    label=lab if yi == 0 else None)
            if w >= 6:
                ax.text(left + w / 2, yi, f'{w:.0f}', ha='center', va='center', fontsize=6.3,
                        color='white' if col in ('#D55E00', '#0072B2') else S.INK)
            left += w
    ax.set_yticks([0, 1])
    ax.set_yticklabels(['C1', 'C2'])
    ax.set_xlim(0, 100)
    ax.set_xlabel('Share of variance in app-level log-odds (%)')
    ax.invert_yaxis()
    ax.grid(axis='y', visible=False)
    ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.3), ncol=2, fontsize=6.2)
    S.panel(ax, 'a')
    ax2 = fig.add_subplot(gs[1])
    g = app[(app.dataset == 'c2s') & (app.definition == 'rule')]
    inst = present(g.instrument.unique())
    rng = np.random.default_rng(3)
    for xi, i in enumerate(inst):
        s = g[g.instrument == i]
        col = S.FAMILY_COLOR[fam(i)]
        for strat, mk in (('top20', 'o'), ('longtail', 'D')):
            ss = s[s.stratum.str.startswith(strat)]
            ax2.scatter(xi + rng.uniform(-0.22, 0.22, len(ss)), ss.rate_any * 100, s=6, marker=mk,
                        facecolor=col if strat == 'top20' else 'white', edgecolor=col, lw=0.5, zorder=3)
        ax2.hlines(s.rate_any.median() * 100, xi - 0.32, xi + 0.32, color=S.INK, lw=1.1, zorder=4)
    ax2.set_ylim(-0.8, g.rate_any.max() * 100 * 1.2)
    ax2.set_xlim(-0.6, len(inst) - 0.4)
    ax2.set_xticks(range(len(inst)))
    ax2.set_xticklabels([S.pretty(i) for i in inst], rotation=55, ha='right', fontsize=6.3)
    for t, i in zip(ax2.get_xticklabels(), inst):
        t.set_color(S.FAMILY_COLOR[fam(i)])
    ax2.set_ylabel('App-level mismatch rate (%)')
    ax2.set_title('C2, decision-rule definition', fontsize=7.5)
    ax2.grid(axis='x', visible=False)
    ax2.legend(handles=[Line2D([], [], marker='o', ls='', color='#595959', ms=3.2, label='top-20 app'),
                        Line2D([], [], marker='D', ls='', mfc='white', color='#595959', ms=3.0,
                               label='long-tail app'),
                        Line2D([], [], color=S.INK, lw=1.1, label='median over apps')],
               loc='upper center', ncol=3, fontsize=6.2)
    S.panel(ax2, 'b')
    S.save(fig, 'fig4_variance')


# ----------------------------------------------------------------------------- Fig 4
def fig_agreement():
    rep = json.load(open('results/variance_agreement.json'))
    fig = plt.figure(figsize=(S.COL2, 3.1))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.3, 1.0])
    ax = fig.add_subplot(gs[0])
    ag = rep['agreement_c1s']
    names = present(ag['instruments'])
    n = len(names)
    K = np.full((n - 1, n - 1), np.nan)          # lower triangle without the empty first row
    for i in range(1, n):
        for j in range(i):
            a, b = names[i], names[j]
            K[i - 1, j] = ag['kappa_flag_pairs'].get(f'{a}|{b}', ag['kappa_flag_pairs'].get(f'{b}|{a}'))
    im = ax.imshow(K, cmap=S.SEQ, vmin=0, vmax=1)
    for (r, c), v in np.ndenumerate(K):
        if np.isfinite(v):
            ax.text(c, r, f'{v:.2f}'.replace('0.', '.', 1).replace('-', chr(0x2212)), ha='center', va='center',
                    fontsize=5.1,
                    color='white' if v > 0.6 else S.INK)
    ax.set_xticks(range(n - 1))
    ax.set_xticklabels([S.pretty(x) for x in names[:-1]], rotation=60, ha='right', fontsize=5.9)
    ax.set_yticks(range(n - 1))
    ax.set_yticklabels([S.pretty(x) for x in names[1:]], fontsize=5.9)
    for t, i in zip(ax.get_xticklabels(), names[:-1]):
        t.set_color(S.FAMILY_COLOR[fam(i)])
    for t, i in zip(ax.get_yticklabels(), names[1:]):
        t.set_color(S.FAMILY_COLOR[fam(i)])
    ax.grid(False)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    cb = fig.colorbar(im, ax=ax, shrink=0.7, pad=0.01)
    cb.set_label("Cohen's κ between mismatch flags (C1)", fontsize=6.5)
    cb.outline.set_linewidth(0.4)
    S.panel(ax, 'a', dx=-0.25)
    ax2 = fig.add_subplot(gs[1])
    width = 0.4
    for off, ds, col in ((-width / 2, 'c1s', S.OKABE[0]), (width / 2, 'c2s', S.OKABE[1])):
        vh = rep[f'agreement_{ds}']['vote_hist']
        tot = sum(vh.values())
        xs = np.array(sorted(int(k) for k in vh))
        ys = np.array([vh[str(k)] for k in xs]) / tot * 100
        ax2.bar(xs + off, ys, width=width, color=col, label='C1' if ds == 'c1s' else 'C2', lw=0)
    ax2.set_yscale('log')
    plain_log_ticks(ax2.yaxis, [0.1, 0.3, 1, 3, 10, 30, 100])
    ax2.set_xticks(xs)
    ax2.grid(axis='x', visible=False)
    ax2.set_xlabel('Number of instruments flagging the review')
    ax2.set_ylabel('Share of reviews (%, log scale)')
    ax2.legend(loc='upper right')
    S.panel(ax2, 'b')
    S.save(fig, 'fig3_agreement')


# ----------------------------------------------------------------------------- Fig 5
def fig_validation():
    from adjustText import adjust_text
    v = json.load(open('results/validation.json'))
    con = v['contradiction_aware_sent']
    fig = plt.figure(figsize=(S.COL2, 2.95))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.1, 1.0, 1.0])
    ax = fig.add_subplot(gs[0])
    names = present(con.keys())
    rec = np.array([con[x]['recall'] for x in names])
    pre = np.array([con[x]['precision'] for x in names])
    xlo, xhi = max(0.0, rec.min() - 0.08), min(1.0, rec.max() + 0.1)
    ylo, yhi = max(0.0, pre.min() - 0.08), min(1.0, pre.max() + 0.08)
    for f1 in (0.3, 0.4, 0.5, 0.6, 0.7, 0.8):
        r = np.linspace(f1 / 2 + 1e-3, 1, 400)
        p = f1 * r / (2 * r - f1)
        m = (p >= ylo) & (p <= yhi) & (r >= xlo) & (r <= xhi)
        if m.sum() < 5:
            continue
        ax.plot(r[m], p[m], color='#BFBFBF', lw=0.5, ls=':', zorder=1)
        k = np.flatnonzero(m)[0]                              # where the curve enters from the top
        ax.text(r[k] + 0.006, p[k] - 0.004, f'F1 {f1}', fontsize=4.8, color='#8C8C8C', va='top', ha='left')
    texts = []
    for nme, x_, y_ in zip(names, rec, pre):
        ax.scatter(x_, y_, s=16, color=S.FAMILY_COLOR[fam(nme)], edgecolor='white', lw=0.4, zorder=3)
        texts.append(ax.text(x_, y_, S.pretty(nme), fontsize=4.9, zorder=4, color=S.INK))
    ax.set_xlim(xlo, xhi)
    ax.set_ylim(ylo, yhi)
    adjust_text(texts, x=rec, y=pre, ax=ax, expand=(1.2, 1.5), force_text=(0.4, 0.6),
                arrowprops=dict(arrowstyle='-', lw=0.3, color='#8C8C8C'))
    ax.set_xlabel('Recall of human-labeled contradictions')
    ax.set_ylabel('Precision')
    ax.set_title('AWARE sentences', fontsize=7)
    S.panel(ax, 'a')
    ax2 = fig.add_subplot(gs[1])
    pa = v['polarity_ct']
    nm = present(pa.keys())
    ys = np.arange(len(nm))[::-1]
    for y_, n_ in zip(ys, nm):
        col = S.FAMILY_COLOR[fam(n_)]
        ax2.hlines(y_, pa[n_]['fpr_neg'], pa[n_]['tpr_neg'], color=col, lw=1.2, alpha=0.6)
        ax2.scatter(pa[n_]['fpr_neg'], y_, s=13, facecolor='white', edgecolor=col, lw=0.8, zorder=3)
        ax2.scatter(pa[n_]['tpr_neg'], y_, s=13, color=col, zorder=3)
    ax2.set_yticks(ys)
    ax2.set_yticklabels([S.pretty(x) for x in nm], fontsize=5.8)
    for t, i in zip(ax2.get_yticklabels(), nm):
        t.set_color(S.FAMILY_COLOR[fam(i)])
    ax2.set_xlim(0, 1)
    ax2.set_xlabel('Negative decision: FPR (open)\nand TPR (filled)')
    ax2.set_title('CT store reviews', fontsize=7)
    ax2.grid(axis='y', visible=False)
    S.panel(ax2, 'b', dx=-0.5)
    ax3 = fig.add_subplot(gs[2])
    ids, texts_ct, rating, meta = C.load('covid')
    hm = {'negative': 1.0, 'technical': 1.0, 'positive': 0.0}
    y = meta['human'].map(hm).values
    sel = (meta['split'].values == 'test') & ~pd.isna(y)
    ax3.plot([0, 1], [0, 1], color='#BFBFBF', lw=0.7, ls='--')
    picks = [('vader', S.FAMILY_COLOR['lexicon']), ('twitter-roberta', S.FAMILY_COLOR['encoder']),
             ('ft-aware', S.FAMILY_COLOR['tuned']), ('qwen3-8b#P1', S.FAMILY_COLOR['llm']),
             ('mistral-7b#P1', S.OKABE[4]), ('phi4-mini#P1', S.OKABE[3])]
    shown = 0
    for n_, col in picks:
        if not C.have('covid', n_) or shown == 5:
            continue
        sc = aligned('covid', n_, ids)
        ok = sel & ~sc['p_neg'].isna().values
        p = np.clip(sc['p_neg'].values[ok], 0, 1)
        t = y[ok].astype(float)
        idx = np.clip(np.digitize(p, np.linspace(0, 1, 11)) - 1, 0, 9)
        xs, yy, ss = [], [], []
        for b in range(10):
            m = idx == b
            if m.sum() >= 25:
                xs.append(p[m].mean())
                yy.append(t[m].mean())
                ss.append(m.sum())
        ss = np.array(ss, float)
        e = pa.get(n_, {}).get('ece_neg', np.nan)
        ax3.plot(xs, yy, lw=0.7, color=col, alpha=0.8)
        ax3.scatter(xs, yy, s=3 + 30 * ss / ss.sum() * len(ss) / 4, color=col, zorder=3, lw=0,
                    label=f'{S.pretty(n_)} ({e:.2f})')
        shown += 1
    ax3.set_xlim(0, 1)
    ax3.set_ylim(0, 1)
    ax3.set_xlabel('Predicted P(negative), 10 bins\n(marker area = bin size)')
    ax3.set_ylabel('Observed share negative (crowd)')
    ax3.legend(fontsize=5.0, loc='lower right', title='instrument (ECE)', title_fontsize=5.2, markerscale=0.8,
               handletextpad=0.3)
    S.panel(ax3, 'c')
    S.save(fig, 'fig5_validation')


# ----------------------------------------------------------------------------- Fig 6
def fig_quant():
    q = pd.read_csv('results/quantification.csv')
    n_inst = len(present(q[(q.dataset == 'c1s') & (q.scheme == 'ct')].instrument))
    fig, axes = plt.subplots(1, 2, figsize=(S.COL2, 1.45 + 0.21 * n_inst), sharey=True)
    for ax, ds in zip(axes, ['c1s', 'c2s']):
        g = q[(q.dataset == ds) & (q.scheme == 'ct')].set_index('instrument')
        ga = q[(q.dataset == ds) & (q.scheme == 'aware_strat')].set_index('instrument')
        names = present(g.index)[::-1]
        good = [n for n in names if g.loc[n, 'den_B'] >= 0.5]
        lo, hi = g.loc[good, 'ACC'].min() * 100, g.loc[good, 'ACC'].max() * 100
        ax.axvspan(lo, hi, color=S.FAMILY_COLOR['tuned'], alpha=0.08, lw=0)
        for yi, n in enumerate(names):
            cc, acc = g.loc[n, 'CC'] * 100, g.loc[n, 'ACC'] * 100
            col = S.FAMILY_COLOR[fam(n)]
            ax.plot([cc, acc], [yi, yi], color='#BFBFBF', lw=0.8, zorder=1)
            ax.hlines(yi, g.loc[n, 'ACC_lo'] * 100, g.loc[n, 'ACC_hi'] * 100, color=col, lw=2.2, alpha=0.35,
                      zorder=2)
            ax.scatter(cc, yi, s=15, facecolor='white', edgecolor=col, lw=0.8, zorder=3)
            ax.scatter(acc, yi, s=15, color=col, zorder=4)
            if n in ga.index:
                ax.scatter(ga.loc[n, 'ACC'] * 100, yi, marker='x', s=11, color='#595959', lw=0.7, zorder=4)
        sd_cc, sd_acc = g.loc[good, 'CC'].std() * 100, g.loc[good, 'ACC'].std() * 100
        ax.set_yticks(range(len(names)))
        ax.set_yticklabels([S.pretty(n) for n in names])
        for t, i in zip(ax.get_yticklabels(), names):
            t.set_color(S.FAMILY_COLOR[fam(i)])
        ax.set_xlim(left=-0.5)
        ax.set_xlabel('Decision-rule mismatch prevalence (% of reviews)')
        ax.set_title(f'{CORPUS[ds]}\nSD over instruments with J ≥ 0.5: CC {sd_cc:.1f} pp, ACC {sd_acc:.1f} pp',
                     fontsize=6.9)
        ax.grid(axis='y', visible=False)
    fig.legend(handles=[Line2D([], [], marker='o', ls='', mfc='white', mec='#595959', label='classify-and-count (CC)'),
                        Line2D([], [], marker='o', ls='', color='#595959', label='adjusted with CT error rates (ACC, 90% CI)'),
                        Line2D([], [], marker='x', ls='', color='#595959', label='adjusted with AWARE error rates'),
                        Patch(color=S.FAMILY_COLOR['tuned'], alpha=0.15, label='ACC range, J ≥ 0.5')],
               loc='outside lower center', ncol=4, fontsize=6.0)
    S.save(fig, 'fig6_quantification')


# ----------------------------------------------------------------------------- Fig 7
def fig_clusters():
    ks = pd.read_csv('results/k_sweep_c1.csv')
    bm = pd.read_csv('results/cluster_benchmark.csv')
    cm = pd.read_csv('results/cluster_mismatch.csv')
    names_p = 'results/cluster_names_c1.json'
    cnames = json.load(open(names_p)) if os.path.exists(names_p) else {}
    fig = plt.figure(figsize=(S.COL2, 3.45))
    gs = fig.add_gridspec(1, 3, width_ratios=[0.9, 0.9, 1.4])
    ax = fig.add_subplot(gs[0])
    for col, lab, c in (('silhouette', 'Silhouette (cosine)', S.OKABE[0]),
                        ('ari_stability', 'Bootstrap ARI', S.OKABE[1]),
                        ('npmi', 'NPMI coherence', S.OKABE[2])):
        z = (ks[col] - ks[col].min()) / (ks[col].max() - ks[col].min() + 1e-12)
        ax.plot(ks['k'], z, marker='o', ms=1.6, lw=0.6, alpha=0.6, color=c, label=lab)
    ksel = int(ks.loc[ks['composite'].idxmax(), 'k'])
    ax.plot(ks['k'], ks['composite'], color=S.INK, lw=1.3, marker='o', ms=2.0, label='Composite (mean)')
    ax.axvline(ksel, color=S.INK, lw=0.5, ls='--', zorder=0)
    ax.text(ksel + 0.4, 1.06, f'selected k = {ksel}', fontsize=5.8, ha='left', va='bottom')
    ax.set_ylim(-0.04, 1.14)
    ax.set_xticks(range(4, int(ks['k'].max()) + 1, 4))
    ax.set_xlabel('Number of clusters k (fold A)')
    ax.set_ylabel('Min-max scaled criterion')
    ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.2), ncol=2, fontsize=5.6, columnspacing=0.8)
    S.panel(ax, 'a')
    ax2 = fig.add_subplot(gs[1])
    meths = ['kmeans-mpnet', 'kmeans-minilm', 'kmeans-e5', 'kmeans-bge', 'kmeans-tfidf', 'lda', 'umap-hdbscan']
    for ds, mk in (('c1', 'o'), ('c2', 's')):
        for _, r in bm[bm.dataset == ds].iterrows():
            ax2.scatter(r['npmi'], r['eps2_rating'], marker=mk, s=17, color=S.OKABE[meths.index(r['method']) % 8],
                        edgecolor='white', lw=0.4, zorder=3)
    handles = [Line2D([], [], marker='o', ls='', color=S.OKABE[i], label=S.pretty(m), ms=3.2)
               for i, m in enumerate(meths)]
    handles += [Line2D([], [], marker='o', ls='', mfc='white', mec='#595959', label='C1', ms=3.2),
                Line2D([], [], marker='s', ls='', mfc='white', mec='#595959', label='C2', ms=3.2)]
    ax2.legend(handles=handles, loc='upper center', bbox_to_anchor=(0.5, -0.2), ncol=2, fontsize=5.4,
               columnspacing=0.6, handletextpad=0.2)
    ax2.set_xlabel('NPMI coherence (fold B)')
    ax2.set_ylabel('ε² with star rating (fold B)')
    S.panel(ax2, 'b')
    ax3 = fig.add_subplot(gs[2])
    g = cm[cm.dataset == 'c1s']
    agg = g.groupby('cluster').agg(lo=('rate_B', 'min'), hi=('rate_B', 'max'), med=('rate_B', 'median'),
                                   nel=('elevated', 'sum'), ninst=('instrument', 'nunique')).sort_values('med')
    for yi, (c, r) in enumerate(agg.iterrows()):
        robust = r['nel'] >= 0.75 * r['ninst']
        col = S.FAMILY_COLOR['llm'] if robust else '#7F7F7F'
        ax3.hlines(yi, r['lo'] * 100, r['hi'] * 100, color=col, lw=1.6, alpha=0.5)
        ax3.scatter(r['med'] * 100, yi, color=col, s=13, zorder=3)
    ax3.set_yticks(range(len(agg)))
    ax3.set_yticklabels([cnames.get(str(c), f'cluster {c}') for c in agg.index], fontsize=5.8)
    ax3.set_xlabel('Type B rate in cluster (%, fold B)')
    ax3.grid(axis='y', visible=False)
    ax3.legend(handles=[Line2D([], [], color=S.FAMILY_COLOR['llm'], lw=1.6, marker='o', ms=3,
                               label='elevated for ≥ 75% of instruments'),
                        Line2D([], [], color='#7F7F7F', lw=1.6, marker='o', ms=3, label='elevated for < 75% of instruments')],
               loc='upper center', bbox_to_anchor=(0.5, -0.2), ncol=1, fontsize=5.6,
               title='median (dot) and range over instruments', title_fontsize=5.6)
    S.panel(ax3, 'c', dx=-0.5)
    S.save(fig, 'fig7_clusters')


# ----------------------------------------------------------------------------- Fig 8
def fig_drivers():
    rep = json.load(open('results/drivers.json'))
    aud = pd.read_csv('results/lexicon_audit_c1.csv')
    fig = plt.figure(figsize=(S.COL2, 3.0))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.2, 0.8, 0.9])
    ax = fig.add_subplot(gs[0])
    dr = rep.get('drivers_c1s', {}).get('vader_vs_roberta', {})
    labels = {'has_contrast': 'contrastive marker', 'has_negation': 'negation', 'has_emoji': 'emoji',
              'caps_share': 'ALL-CAPS share (per SD)', 'has_exclaim': 'exclamation', 'has_question': 'question',
              'has_elongation': 'elongation', 'vader_coverage': 'VADER coverage (per SD)',
              'oov_share': 'non-standard tokens (per SD)', 'has_uncovered_complaint': 'uncovered complaint term',
              'log_words': 'log length (per SD)', 'rating': 'star rating (per SD)',
              'rating_extreme': 'extreme star (1 or 5)'}
    keys = sorted([k for k in labels if k in dr.get('or', {})], key=lambda k: dr['or'][k])
    for yi, k in enumerate(keys):
        o, lo, hi = dr['or'][k], dr['ci_lo'][k], dr['ci_hi'][k]
        col = S.FAMILY_COLOR['llm'] if lo > 1 else (S.FAMILY_COLOR['encoder'] if hi < 1 else '#8C8C8C')
        ax.hlines(yi, lo, hi, color=col, lw=1.3)
        ax.scatter(o, yi, color=col, s=13, zorder=3)
    ax.axvline(1, color=S.INK, lw=0.6)
    ax.set_xscale('log')
    if keys:
        xmin = min(dr['ci_lo'][k] for k in keys) * 0.9
        xmax = max(dr['ci_hi'][k] for k in keys) * 1.1
        ax.set_xlim(xmin, xmax)
        plain_log_ticks(ax.xaxis, [t for t in (0.3, 0.4, 0.5, 0.7, 1, 1.5, 2, 3, 4) if xmin <= t <= xmax])
    ax.set_yticks(range(len(keys)))
    ax.set_yticklabels([labels[k] for k in keys], fontsize=5.9)
    ax.set_xlabel('Odds ratio of VADER vs TW-RoBERTa\npolarity disagreement (C1, 95% CI)')
    ax.grid(axis='y', visible=False)
    S.panel(ax, 'a', dx=-0.62)
    ax2 = fig.add_subplot(gs[1])
    la = rep['lexicon_audit']
    top = aud.head(20).iloc[::-1]
    cat = [('#0072B2' if r.vader_negative else ('#E69F00' if r.in_vader else '#D55E00')) for r in top.itertuples()]
    ax2.barh(np.arange(len(top)), top['z'], color=cat, height=0.72, lw=0)
    ax2.set_yticks(np.arange(len(top)))
    ax2.set_yticklabels(top['term'], fontsize=5.8)
    ax2.set_ylim(-0.6, len(top) - 0.4)
    ax2.set_xlabel('Log-odds z-score,\n1–2 vs 4–5 star reviews (C1)')
    ax2.grid(axis='y', visible=False)
    ax2.legend(handles=[Patch(color='#D55E00', label=f'absent from VADER ({la["absent_from_vader"]})'),
                        Patch(color='#E69F00', label=f'in VADER, not negative ({la["present_not_negative"]})'),
                        Patch(color='#0072B2', label=f'in VADER, negative ({la["negative_in_vader"]})')],
               loc='upper center', bbox_to_anchor=(0.35, -0.24), fontsize=5.3,
               title=f'VADER status, top {la["topn"]} content words', title_fontsize=5.3,
               handlelength=0.9, handletextpad=0.4)
    S.panel(ax2, 'b', dx=-0.42)
    ax3 = fig.add_subplot(gs[2])
    rows = []
    for ds in ('c1s', 'c2s'):
        for k, val in rep.get(f'hidden_{ds}', {}).items():
            if k.startswith('complaint_rate_high|') and 'majority' not in k:
                rows.append((ds, k.split('|')[1], val))
    llms = [x for x in ['qwen3-8b#C1', 'mistral-7b#C1', 'phi4-mini#C1', 'olmo2-1b#C1'] if any(r[1] == x for r in rows)]
    width = 0.38
    top_val = 0
    for off, ds, col in ((-width / 2, 'c1s', S.OKABE[0]), (width / 2, 'c2s', S.OKABE[1])):
        vals = [next((r[2] for r in rows if r[0] == ds and r[1] == x), np.nan) * 100 for x in llms]
        ax3.bar(np.arange(len(llms)) + off, vals, width=width, color=col, lw=0)
        top_val = max([top_val] + [v for v in vals if np.isfinite(v)])
    refs = []
    for ds, ls in (('c1s', '-'), ('c2s', '--')):
        b = rep.get(f'hidden_{ds}', {}).get('negpolarity_rate_high|twitter-roberta')
        if b is not None:
            ax3.axhline(b * 100, color='#595959', lw=0.8, ls=ls, zorder=1)
            refs.append(b * 100)
    aw = rep.get('aware_scoped', {}).get('all_reviews', {}).get('share_with_negative_sentence')
    if aw is not None:
        ax3.axhline(aw * 100, color='#000000', lw=0.8, ls=':', zorder=1)
        ax3.text(0.02, aw * 100 + 0.8, 'AWARE, human labels', transform=ax3.get_yaxis_transform(), fontsize=5.2,
                 ha='left', va='bottom')
        refs.append(aw * 100)
    ax3.set_ylim(0, min(100, max([top_val] + refs + [10]) * 1.45))
    ax3.set_xlim(-0.6, max(len(llms), 1) - 0.4)
    ax3.set_xticks(range(len(llms)))
    ax3.set_xticklabels([S.pretty(x).replace(' (complaint)', '') for x in llms], rotation=30, ha='right',
                        fontsize=6)
    ax3.grid(axis='x', visible=False)
    ax3.set_ylabel('Complaint in 4–5 star reviews (%)')
    ax3.legend(handles=[Patch(color=S.OKABE[0], label='C1, LLM'), Patch(color=S.OKABE[1], label='C2, LLM'),
                        Line2D([], [], color='#595959', lw=0.8, label='C1, negative text'),
                        Line2D([], [], color='#595959', lw=0.8, ls='--', label='C2, negative text')],
               fontsize=5.2, loc='upper left', ncol=1, handlelength=1.4, borderaxespad=0.3)
    S.panel(ax3, 'c', dx=-0.3)
    S.save(fig, 'fig8_drivers')


if __name__ == '__main__':
    which = sys.argv[1:] or ['design', 'landscape', 'variance', 'agreement', 'validation', 'quant',
                             'clusters', 'drivers']
    for w in which:
        try:
            globals()[f'fig_{w}']()
        except Exception as e:
            import traceback
            traceback.print_exc()
            print('FAILED', w, e)
