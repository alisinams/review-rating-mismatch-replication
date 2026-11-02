"""One house style for every figure in the paper."""
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

# Okabe-Ito colour-blind safe qualitative palette
OKABE = ['#0072B2', '#D55E00', '#009E73', '#CC79A7', '#E69F00', '#56B4E9', '#8C8C8C', '#332288']
FAMILY_COLOR = {'lexicon': '#8C8C8C', 'encoder': '#0072B2', 'tuned': '#009E73', 'llm': '#D55E00',
                'human': '#000000'}
SEQ = LinearSegmentedColormap.from_list('seq_blue', ['#F7FBFF', '#C6DBEF', '#6BAED6', '#2171B5',
                                                    '#08306B'])
DIV = LinearSegmentedColormap.from_list('div_bo', ['#0072B2', '#DEEBF7', '#FFFFFF', '#FDD9B5',
                                                   '#D55E00'])
GRID = '#D9D9D9'
INK = '#1A1A1A'
COL1, COL2 = 3.5, 7.16          # IEEE single and double column width in inches


def use():
    mpl.rcParams.update({
        'figure.dpi': 200, 'savefig.dpi': 600, 'savefig.bbox': 'tight', 'savefig.pad_inches': 0.02,
        'font.family': 'sans-serif',
        'font.sans-serif': ['Arial', 'Helvetica', 'DejaVu Sans'],
        'font.size': 7.5, 'axes.titlesize': 8.5, 'axes.labelsize': 8, 'legend.fontsize': 7,
        'xtick.labelsize': 7, 'ytick.labelsize': 7,
        'axes.edgecolor': INK, 'axes.linewidth': 0.6, 'axes.labelcolor': INK,
        'text.color': INK, 'xtick.color': INK, 'ytick.color': INK,
        'axes.spines.top': False, 'axes.spines.right': False,
        'axes.grid': True, 'grid.color': GRID, 'grid.linewidth': 0.4, 'grid.alpha': 0.9,
        'axes.axisbelow': True,
        'xtick.major.size': 2.5, 'ytick.major.size': 2.5, 'xtick.major.width': 0.6,
        'ytick.major.width': 0.6, 'xtick.direction': 'out', 'ytick.direction': 'out',
        'legend.frameon': False, 'legend.handlelength': 1.2, 'legend.columnspacing': 1.0,
        'lines.linewidth': 1.1, 'lines.markersize': 3.4, 'patch.linewidth': 0.5,
        'axes.titlelocation': 'left', 'axes.titlepad': 4, 'axes.titleweight': 'bold',
        'figure.constrained_layout.use': True,
    })


def panel(ax, letter, dx=-0.06, dy=1.04):
    ax.text(dx, dy, letter, transform=ax.transAxes, fontsize=9, fontweight='bold', va='bottom',
            ha='left')


def nolegend_labels(ax, handles_labels=None, **kw):
    h, l = handles_labels or ax.get_legend_handles_labels()
    if h:
        ax.legend(h, l, **kw)


def save(fig, name, outdir='figures'):
    import os
    os.makedirs(outdir, exist_ok=True)
    fig.savefig(f'{outdir}/{name}.png')
    fig.savefig(f'{outdir}/{name}.pdf')
    plt.close(fig)
    print('figure', name)


PRETTY = {
    'vader': 'VADER', 'textblob': 'TextBlob', 'twitter-roberta': 'TW-RoBERTa',
    'siebert': 'SiEBERT', 'distilbert-sst2': 'DistilBERT-SST2', 'nlptown-5star': 'mBERT-5star',
    'hartmann-3c': 'RoBERTa-3class', 'ft-aware': 'DeBERTa-AWARE', 'ft-rating': 'DeBERTa-rating',
    'qwen3-8b#P1': 'Qwen3-8B', 'mistral-7b#P1': 'Mistral-7B', 'phi4-mini#P1': 'Phi-4-mini',
    'olmo2-1b#P1': 'OLMo-2-1B', 'olmo2-1b-q4#P1': 'OLMo-2-1B (4-bit)',
    'qwen3-8b#C1': 'Qwen3-8B (complaint)', 'mistral-7b#C1': 'Mistral-7B (complaint)',
    'phi4-mini#C1': 'Phi-4-mini (complaint)', 'olmo2-1b#C1': 'OLMo-2-1B (complaint)',
    'qwen3-8b#M1': 'Qwen3-8B (judge)', 'mistral-7b#M1': 'Mistral-7B (judge)',
    'phi4-mini#M1': 'Phi-4-mini (judge)', 'olmo2-1b#M1': 'OLMo-2-1B (judge)',
    'gap2': 'star gap ≥ 2', 'explicit@0.3': 'threshold, τ = 0.3', 'explicit@0.5': 'threshold, τ = 0.5',
    'explicit@0.7': 'threshold, τ = 0.7', 'rule': 'decision rule',
    'kmeans-mpnet': 'k-means / MPNet', 'kmeans-minilm': 'k-means / MiniLM',
    'kmeans-e5': 'k-means / E5', 'kmeans-bge': 'k-means / BGE',
    'kmeans-tfidf': 'k-means / TF-IDF', 'lda': 'LDA', 'umap-hdbscan': 'UMAP + HDBSCAN',
}


def pretty(x):
    return PRETTY.get(x, x)
