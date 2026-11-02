"""Lexicon instruments: VADER compound and TextBlob (pattern) polarity."""
import sys
import numpy as np
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
from textblob import TextBlob
import common as C


def run_vader(ds):
    ids, texts, _, _ = C.load(ds)
    an = SentimentIntensityAnalyzer()
    s = np.array([an.polarity_scores(t)['compound'] for t in texts], dtype='float32')
    # VADER has no class probabilities; map to a pseudo-distribution via its documented cut-offs
    p_pos = np.clip((s + 1) / 2, 0, 1)
    C.save_scores(ds, 'vader', ids, s, p_neg=1 - p_pos, p_neu=np.zeros_like(s), p_pos=p_pos,
                  star=3 + 2 * s)
    print('vader', ds, len(s), float(s.mean()))


def run_textblob(ds):
    ids, texts, _, _ = C.load(ds)
    s = np.array([TextBlob(t).sentiment.polarity for t in texts], dtype='float32')
    p_pos = np.clip((s + 1) / 2, 0, 1)
    C.save_scores(ds, 'textblob', ids, s, p_neg=1 - p_pos, p_neu=np.zeros_like(s), p_pos=p_pos,
                  star=3 + 2 * s)
    print('textblob', ds, len(s), float(s.mean()))


if __name__ == '__main__':
    todo = sys.argv[1:] or C.DATASETS + C.FULL_DATASETS
    for ds in todo:
        for instr, fn in (('vader', run_vader), ('textblob', run_textblob)):
            if C.have(ds, instr):
                print('skip', ds, instr)
                continue
            fn(ds)
