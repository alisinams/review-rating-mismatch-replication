"""Two in-house instruments.

ft-aware   DeBERTa-v3-base fine-tuned on the human sentence labels of AWARE
           (negative / no-opinion / positive); out-of-fold predictions on AWARE,
           full-data model applied to the remaining datasets.
ft-rating  DeBERTa-v3-base fine-tuned on Google Play star ratings of corpus C1
           (distant supervision); two-fold cross-fitting inside C1, full-data
           model applied elsewhere. Star expectation gives the text-implied rating.
"""
import json, os, time
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer, AutoModelForSequenceClassification, get_linear_schedule_with_warmup
import common as C

BASE = 'microsoft/deberta-v3-base'
DEV = 'cuda'
MAXLEN = 128


class DS(Dataset):
    def __init__(self, texts, labels, tok):
        self.t, self.y, self.tok = list(texts), labels, tok

    def __len__(self):
        return len(self.t)

    def __getitem__(self, i):
        return self.t[i], int(self.y[i]) if self.y is not None else 0


def collate(batch, tok):
    txt = [b[0] if isinstance(b[0], str) and b[0].strip() else '.' for b in batch]
    y = torch.tensor([b[1] for b in batch])
    enc = tok(txt, return_tensors='pt', truncation=True, max_length=MAXLEN, padding=True)
    return enc, y


def train(texts, labels, n_labels, epochs=2, bs=32, lr=2e-5, seed=42):
    torch.manual_seed(seed)
    tok = AutoTokenizer.from_pretrained(C.resolve(BASE))
    mdl = AutoModelForSequenceClassification.from_pretrained(C.resolve(BASE), num_labels=n_labels,
                                                             dtype=torch.float32).to(DEV)
    dl = DataLoader(DS(texts, labels, tok), batch_size=bs, shuffle=True,
                    collate_fn=lambda b: collate(b, tok))
    opt = torch.optim.AdamW(mdl.parameters(), lr=lr, weight_decay=0.01)
    steps = len(dl) * epochs
    sch = get_linear_schedule_with_warmup(opt, int(0.06 * steps), steps)
    mdl.train()
    t0 = time.time()
    for ep in range(epochs):
        for i, (enc, y) in enumerate(dl):
            enc = {k: v.to(DEV) for k, v in enc.items()}
            y = y.to(DEV)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast('cuda', dtype=torch.bfloat16):
                out = mdl(**enc, labels=y)
            out.loss.backward()
            torch.nn.utils.clip_grad_norm_(mdl.parameters(), 1.0)
            opt.step()
            sch.step()
            if i % 400 == 0:
                print(f'   ep{ep} step {i}/{len(dl)} loss {out.loss.item():.4f} '
                      f'{(time.time() - t0) / 60:.1f} min', flush=True)
    mdl.eval()
    return mdl, tok


@torch.inference_mode()
def predict(mdl, tok, texts, bs=128):
    order = np.argsort([-len(str(t)) for t in texts])
    out = np.zeros((len(texts), mdl.config.num_labels), dtype='float32')
    for i in range(0, len(order), bs):
        idx = order[i:i + bs]
        txt = [str(texts[j]) if str(texts[j]).strip() else '.' for j in idx]
        enc = tok(txt, return_tensors='pt', truncation=True, max_length=MAXLEN, padding=True).to(DEV)
        with torch.amp.autocast('cuda', dtype=torch.bfloat16):
            lg = mdl(**enc).logits
        out[idx] = torch.softmax(lg.float(), -1).cpu().numpy()
    return out


def save3(ds, instr, ids, p):
    """p columns: negative, none/neutral, positive."""
    s = p[:, 2] - p[:, 0]
    C.save_scores(ds, instr, ids, s, p[:, 0], p[:, 1], p[:, 2], 3 + 2 * s)


def save5(ds, instr, ids, p):
    stars = np.arange(1, 6, dtype='float32')
    e = p @ stars
    p_neg, p_neu, p_pos = p[:, :2].sum(1), p[:, 2], p[:, 3:].sum(1)
    C.save_scores(ds, instr, ids, p_pos - p_neg, p_neg, p_neu, p_pos, e)


def run_ft_aware():
    sent = pd.read_parquet(f'{C.PROC}/aware_sent.parquet')
    m = {'negative': 0, 'none': 1, 'positive': 2}
    sent = sent[sent['human'].isin(m)].reset_index(drop=True)
    y = sent['human'].map(m).values
    rng = np.random.default_rng(C.SEED)
    fold = rng.integers(0, 5, len(sent))
    oof = np.zeros((len(sent), 3), dtype='float32')
    accs = []
    for f in range(5):
        tr, te = fold != f, fold == f
        mdl, tok = train(sent.loc[tr, 'sentence'].values, y[tr], 3)
        oof[te] = predict(mdl, tok, sent.loc[te, 'sentence'].values)
        accs.append(float((oof[te].argmax(1) == y[te]).mean()))
        print(f'  fold {f} acc {accs[-1]:.4f}', flush=True)
        del mdl
        torch.cuda.empty_cache()
    save3('aware_sent', 'ft-aware', sent['sentence_id'].values, oof)
    mdl, tok = train(sent['sentence'].values, y, 3)
    for ds in ['c1s', 'c2s', 'aware_rev', 'covid', 'c1', 'c2']:
        if not os.path.exists(f'{C.PROC}/{ds}.parquet') or C.have(ds, 'ft-aware'):
            continue
        ids, texts, _, _ = C.load(ds)
        save3(ds, 'ft-aware', ids, predict(mdl, tok, texts))
        print('  scored', ds, flush=True)
    mdl.save_pretrained('models/ft-aware')
    tok.save_pretrained('models/ft-aware')
    del mdl
    torch.cuda.empty_cache()
    return {'oof_acc_mean': float(np.mean(accs)), 'oof_acc_folds': accs, 'n_train': len(sent)}


def run_ft_rating():
    c1 = pd.read_parquet(f'{C.PROC}/c1.parquet')
    c1 = c1[c1['keep_rid']].reset_index(drop=True)
    y = c1['score'].values - 1
    rng = np.random.default_rng(C.SEED + 1)
    half = rng.integers(0, 2, len(c1))
    oof = np.zeros((len(c1), 5), dtype='float32')
    for f in range(2):
        tr, te = half != f, half == f
        mdl, tok = train(c1.loc[tr, 'content'].values, y[tr], 5, epochs=1)
        oof[te] = predict(mdl, tok, c1.loc[te, 'content'].values)
        print(f'  half {f} acc {float((oof[te].argmax(1) == y[te]).mean()):.4f}', flush=True)
        del mdl
        torch.cuda.empty_cache()
    save5('c1', 'ft-rating', c1['reviewId'].values, oof)
    s = pd.read_parquet(f'{C.PROC}/c1s.parquet')
    mp = pd.DataFrame({'row_id': c1['reviewId'].values}).join(pd.DataFrame(oof))
    mp = mp.set_index('row_id').loc[s['reviewId'].values].values
    save5('c1s', 'ft-rating', s['reviewId'].values, mp.astype('float32'))
    mdl, tok = train(c1['content'].values, y, 5, epochs=1)
    for ds in ['c2s', 'aware_sent', 'aware_rev', 'covid', 'c2']:
        if not os.path.exists(f'{C.PROC}/{ds}.parquet') or C.have(ds, 'ft-rating'):
            continue
        ids, texts, _, _ = C.load(ds)
        save5(ds, 'ft-rating', ids, predict(mdl, tok, texts))
        print('  scored', ds, flush=True)
    mdl.save_pretrained('models/ft-rating')
    tok.save_pretrained('models/ft-rating')
    del mdl
    torch.cuda.empty_cache()
    return {'n_train': len(c1)}


if __name__ == '__main__':
    import sys
    os.makedirs('models', exist_ok=True)
    rep = {}
    which = sys.argv[1:] or ['aware', 'rating']
    if 'aware' in which:
        rep['ft-aware'] = run_ft_aware()
    if 'rating' in which:
        rep['ft-rating'] = run_ft_rating()
    p = 'results/finetune.json'
    old = json.load(open(p)) if os.path.exists(p) else {}
    old.update(rep)
    json.dump(old, open(p, 'w'), indent=1)
    print(json.dumps(rep, indent=1))
