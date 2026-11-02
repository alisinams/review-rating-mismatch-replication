"""Operational definitions of review-rating mismatch and weighted rate estimation."""
import numpy as np
import pandas as pd

# decision-rule family per instrument
KIND = {'vader': 'lexicon', 'textblob': 'lexicon',
        'twitter-roberta': 'three', 'hartmann-3c': 'three',
        'siebert': 'binary', 'distilbert-sst2': 'binary',
        'nlptown-5star': 'five', 'ft-rating': 'five', 'ft-aware': 'three'}
LEX_CUT = 0.05
DEFS = ['gap2', 'explicit@0.3', 'explicit@0.5', 'explicit@0.7', 'rule']
THRESHOLDS = {'explicit@0.3': 0.3, 'explicit@0.5': 0.5, 'explicit@0.7': 0.7}


def kind_of(instr):
    if '#' in instr:                       # LLM prompt variants are three-way
        return 'three'
    return KIND.get(instr, 'three')


def labels(sc, instr):
    """Discrete polarity decision of the instrument: -1 negative, 0 neutral, +1 positive."""
    k = kind_of(instr)
    if k == 'lexicon':
        return np.where(sc['s'] >= LEX_CUT, 1, np.where(sc['s'] <= -LEX_CUT, -1, 0))
    if k == 'binary':
        return np.where(sc['p_pos'] >= sc['p_neg'], 1, -1)
    p = np.stack([sc['p_neg'].values, sc['p_neu'].values, sc['p_pos'].values], 1)
    return np.argmax(p, 1) - 1


def flags(sc, rating, instr, definition):
    """Return (typeA, typeB) boolean arrays for one definition."""
    r = np.asarray(rating, dtype='float64')
    if definition == 'gap2':
        d = np.asarray(sc['star_hat'], dtype='float64') - r
        return d >= 2, d <= -2
    if definition.startswith('explicit@'):
        t = THRESHOLDS[definition]
        s = np.asarray(sc['s'], dtype='float64')
        return (s >= t) & (r <= 2), (s <= -t) & (r >= 4)
    if definition == 'rule':
        lab = labels(sc, instr)
        return (lab == 1) & (r <= 2), (lab == -1) & (r >= 4)
    raise KeyError(definition)


def weighted_rate(flag, w):
    w = np.asarray(w, dtype='float64')
    return float(np.sum(w * np.asarray(flag, dtype='float64')) / np.sum(w))


def boot_ci(flag, w, strata, reps=1000, seed=42, alpha=0.05):
    """Stratified (by app) bootstrap percentile interval for a weighted rate."""
    rng = np.random.default_rng(seed)
    flag = np.asarray(flag, dtype='float64')
    w = np.asarray(w, dtype='float64')
    idx_by = [np.flatnonzero(strata == s) for s in pd.unique(strata)]
    est = np.empty(reps)
    for b in range(reps):
        take = np.concatenate([rng.choice(ix, size=len(ix), replace=True) for ix in idx_by])
        est[b] = np.sum(w[take] * flag[take]) / np.sum(w[take])
    lo, hi = np.quantile(est, [alpha / 2, 1 - alpha / 2])
    return float(lo), float(hi), float(est.std(ddof=1))
