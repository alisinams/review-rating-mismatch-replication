"""Off-the-shelf transformer sentiment classifiers scored on all datasets."""
import sys, time
import numpy as np
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import common as C

MODELS = {
    'twitter-roberta': ('cardiffnlp/twitter-roberta-base-sentiment-latest', 'three'),
    'siebert': ('siebert/sentiment-roberta-large-english', 'binary'),
    'distilbert-sst2': ('distilbert/distilbert-base-uncased-finetuned-sst-2-english', 'binary'),
    'nlptown-5star': ('nlptown/bert-base-multilingual-uncased-sentiment', 'five'),
    'hartmann-3c': ('j-hartmann/sentiment-roberta-large-english-3-classes', 'three'),
}
DEV = 'cuda' if torch.cuda.is_available() else 'cpu'


def probs_for(name, texts, bs=128, maxlen=128):
    mid, kind = MODELS[name]
    tok = AutoTokenizer.from_pretrained(C.resolve(mid))
    mdl = AutoModelForSequenceClassification.from_pretrained(C.resolve(mid), dtype=torch.float16).to(DEV).eval()
    id2 = {int(k): v.lower() for k, v in mdl.config.id2label.items()}
    order = np.argsort([-len(t) for t in texts])           # length-sorted batching
    out = np.zeros((len(texts), mdl.config.num_labels), dtype='float32')
    t0 = time.time()
    with torch.inference_mode():
        for i in range(0, len(order), bs):
            idx = order[i:i + bs]
            batch = [texts[j] if isinstance(texts[j], str) and texts[j].strip() else '.' for j in idx]
            enc = tok(batch, return_tensors='pt', truncation=True, max_length=maxlen, padding=True).to(DEV)
            p = torch.softmax(mdl(**enc).logits.float(), -1).cpu().numpy()
            out[idx] = p
    dt = time.time() - t0
    del mdl
    torch.cuda.empty_cache()
    return out, id2, kind, dt


def to_scores(p, id2, kind):
    n = p.shape[1]
    if kind == 'three':
        i_neg = [k for k, v in id2.items() if 'neg' in v][0]
        i_neu = [k for k, v in id2.items() if 'neu' in v][0]
        i_pos = [k for k, v in id2.items() if 'pos' in v][0]
        p_neg, p_neu, p_pos = p[:, i_neg], p[:, i_neu], p[:, i_pos]
    elif kind == 'binary':
        i_neg = [k for k, v in id2.items() if 'neg' in v or v == 'label_0'][0]
        i_pos = [k for k, v in id2.items() if 'pos' in v or v == 'label_1'][0]
        p_neg, p_pos = p[:, i_neg], p[:, i_pos]
        p_neu = np.zeros_like(p_neg)
    else:                                                   # five-star
        stars = np.array([float(v.split()[0]) for k, v in sorted(id2.items())])
        e = p @ stars
        p_neg, p_neu, p_pos = p[:, :2].sum(1), p[:, 2], p[:, 3:].sum(1)
        return p_pos - p_neg, p_neg, p_neu, p_pos, e
    s = p_pos - p_neg
    return s, p_neg, p_neu, p_pos, 3 + 2 * s


if __name__ == '__main__':
    args = sys.argv[1:]
    names = [a for a in args if a in MODELS] or list(MODELS)
    todo = [a for a in args if a not in MODELS] or C.DATASETS + C.FULL_DATASETS
    timing = {}
    for name in names:
        for ds in todo:
            if C.have(ds, name):
                print('skip', ds, name, flush=True)
                continue
            ids, texts, _, _ = C.load(ds)
            p, id2, kind, dt = probs_for(name, list(texts))
            s, pn, pu, pp, star = to_scores(p, id2, kind)
            C.save_scores(ds, name, ids, s, pn, pu, pp, star)
            timing[f'{name}|{ds}'] = {'n': len(ids), 'seconds': round(dt, 1)}
            print(f'{name} {ds} n={len(ids)} {dt:.1f}s', flush=True)
    import json, os
    p = 'results/timing_encoders.json'
    old = json.load(open(p)) if os.path.exists(p) else {}
    old.update(timing)
    json.dump(old, open(p, 'w'), indent=1)
