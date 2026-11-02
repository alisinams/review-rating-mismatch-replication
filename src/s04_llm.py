"""Zero-shot LLM instruments scored by constrained label-token probabilities.

Three annotation tasks:
  P  polarity of the review text        labels negative / neutral / positive
  C  presence of a complaint            labels No / Yes
  M  text-rating contradiction (rating shown)  labels No / Yes

For every prompt a single forward pass is run and the probability mass of the
first token of each verbalised label is renormalised over the label set, which
yields a deterministic, reproducible distribution without sampling.
"""
import argparse, json, os, time
import numpy as np
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
import common as C

# developer, parameter count and numerical precision are part of the instrument definition
MODELS = {
    'qwen3-8b': ('unsloth/Qwen3-8B-bnb-4bit', '4bit'),
    'mistral-7b': ('unsloth/mistral-7b-instruct-v0.3-bnb-4bit', '4bit'),
    'phi4-mini': ('unsloth/Phi-4-mini-instruct-bnb-4bit', '4bit'),
    'olmo2-1b': ('allenai/OLMo-2-0425-1B-Instruct', 'bf16'),
    'olmo2-1b-q4': ('allenai/OLMo-2-0425-1B-Instruct', '4bit'),
}
SYS = 'You are an expert annotator of mobile app store reviews. Answer with one word only.'
MAXCHARS = 1000

PROMPTS = {
    'P1': ('Read the app review below and judge the sentiment that the user expresses about the app '
           'in the text itself. Answer with exactly one word: negative, neutral, or positive.\n\n'
           'Review: "{text}"\n\nSentiment:'),
    'P2': ('Classify the overall opinion about the app in this review as negative, neutral, or '
           'positive. Reply with one word only.\n\nReview: "{text}"\n\nLabel:'),
    'P3': ('Review: "{text}"\n\nQuestion: judging only from the wording above, is the writer\'s '
           'opinion about the app negative, neutral, or positive? Answer with one word.\n\nAnswer:'),
    'C1': ('Does the app review below report any specific problem, bug, missing feature, or '
           'dissatisfaction with the app, even if the overall tone is positive? Answer Yes or No.\n\n'
           'Review: "{text}"\n\nAnswer:'),
    'M1': ('A user gave this app {rating} out of 5 stars and wrote the review below. Judging from the '
           'wording of the text, does the sentiment of the text contradict the star rating? '
           'Answer Yes or No.\n\nReview: "{text}"\n\nAnswer:'),
}
LABELSETS = {'P': [('negative', 'neg'), ('neutral', 'neu'), ('positive', 'pos')],
             'C': [('No', 'no'), ('Yes', 'yes')],
             'M': [('No', 'no'), ('Yes', 'yes')]}


def first_token_ids(tok, words):
    """First token id of each verbalisation at the start of an assistant turn."""
    out = []
    for w in words:
        cand = tok.encode(w, add_special_tokens=False)
        out.append(cand[0])
    return out


def variant_ids(tok, words):
    """Sets of first-token ids for casing/spacing variants of every label word."""
    sets = []
    for w in words:
        ids = set()
        for v in (w, w.lower(), w.capitalize(), w.upper(), ' ' + w.lower(), ' ' + w.capitalize()):
            enc = tok.encode(v, add_special_tokens=False)
            if enc:
                ids.add(enc[0])
        sets.append(ids)
    for i in range(len(sets)):                      # drop ids shared between labels
        for j in range(len(sets)):
            if i != j:
                sets[i] -= sets[j]
    return [sorted(x) for x in sets]


def build_prompt(tok, template, text, rating=None):
    t = str(text)[:MAXCHARS].replace('"', "'")
    body = template.format(text=t, rating=rating)
    msgs = [{'role': 'system', 'content': SYS}, {'role': 'user', 'content': body}]
    kw = {}
    if 'qwen3' in str(tok.name_or_path).lower():
        kw['enable_thinking'] = False
    try:
        return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, **kw)
    except TypeError:
        msgs = [{'role': 'user', 'content': SYS + '\n\n' + body}]
        return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


def score(model, tok, prompts, label_sets, bs=48, maxlen=512):
    out = np.zeros((len(prompts), len(label_sets)), dtype='float32')
    mass = np.zeros(len(prompts), dtype='float32')
    order = np.argsort([-len(p) for p in prompts])
    t0 = time.time()
    with torch.inference_mode():
        for i in range(0, len(order), bs):
            idx = order[i:i + bs]
            enc = tok([prompts[j] for j in idx], return_tensors='pt', padding=True,
                      truncation=True, max_length=maxlen, add_special_tokens=False).to(model.device)
            try:   # last position only, no KV cache (single forward pass)
                logits = model(**enc, logits_to_keep=1, use_cache=False).logits[:, -1, :].float()
            except TypeError:
                logits = model(**enc, use_cache=False).logits[:, -1, :].float()
            lsm = torch.log_softmax(logits, -1)
            lp = torch.stack([torch.logsumexp(lsm[:, ids], -1) for ids in label_sets], -1)
            out[idx] = lp.cpu().numpy()
            mass[idx] = torch.exp(torch.logsumexp(lp, -1)).cpu().numpy()
            if i % (bs * 100) == 0:
                done = i + len(idx)
                print(f'    {done}/{len(prompts)} {done / max(time.time() - t0, 1e-9):.1f}/s', flush=True)
    p = np.exp(out - out.max(1, keepdims=True))
    p /= p.sum(1, keepdims=True)
    return p, mass, time.time() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', required=True, choices=list(MODELS))
    ap.add_argument('--datasets', nargs='+', default=['c1s', 'c2s', 'aware_sent', 'aware_rev', 'covid'])
    ap.add_argument('--prompts', nargs='+', default=['P1', 'C1', 'M1'])
    ap.add_argument('--bs', type=int, default=48)
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--high-only', action='store_true', help='restrict corpus samples to 4-5 star reviews')
    ap.add_argument('--sample', type=int, default=0, help='random subset size per corpus sample')
    args = ap.parse_args()

    pending = [(pid, ds) for pid in args.prompts for ds in args.datasets
               if not (pid[0] == 'M' and ds == 'covid') and not C.have(ds, f'{args.model}#{pid}')]
    if not pending:                                   # avoid loading the model when every output exists
        print('nothing to do for', args.model, args.prompts, flush=True)
        return
    mid, prec = MODELS[args.model]
    try:
        tok = AutoTokenizer.from_pretrained(C.resolve(mid), fix_mistral_regex=('mistral' in mid.lower()))
    except TypeError:
        tok = AutoTokenizer.from_pretrained(C.resolve(mid))
    tok.padding_side = 'left'
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    kw = dict(device_map='cuda', attn_implementation='sdpa')
    if prec == '4bit' and 'bnb-4bit' not in mid:
        from transformers import BitsAndBytesConfig
        kw['quantization_config'] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type='nf4',
                                                       bnb_4bit_compute_dtype=torch.bfloat16)
    else:
        kw['dtype'] = torch.bfloat16
    model = AutoModelForCausalLM.from_pretrained(C.resolve(mid), **kw).eval()
    timing = {}
    for pid in args.prompts:
        task = pid[0]
        words = [w for w, _ in LABELSETS[task]]
        ids = variant_ids(tok, words)
        assert all(ids), f'empty label id set for {args.model} {pid}: {ids}'
        for ds in args.datasets:
            if task == 'M' and ds in ('covid',):
                continue                                    # no star rating available
            tag = f'{args.model}#{pid}'
            if C.have(ds, tag):
                print('skip', ds, tag, flush=True)
                continue
            rid, texts, ratings, meta = C.load(ds)
            keep = np.ones(len(rid), bool)
            if ds == 'covid':
                keep &= (meta['split'].values == 'test')
            if ds in ('c1s', 'c2s') and args.high_only:
                keep &= (np.asarray(ratings, float) >= 4)
            if ds in ('c1s', 'c2s') and args.sample:
                rng = np.random.default_rng(C.SEED)
                cand = np.flatnonzero(keep)
                pick = rng.choice(cand, size=min(args.sample, len(cand)), replace=False)
                keep = np.zeros(len(rid), bool)
                keep[pick] = True
            rid, texts, ratings = rid[keep], np.asarray(texts)[keep], np.asarray(ratings)[keep]
            if args.limit:
                rid, texts, ratings = rid[:args.limit], texts[:args.limit], ratings[:args.limit]
            prompts = [build_prompt(tok, PROMPTS[pid], t, r) for t, r in zip(texts, ratings)]
            print(f'{tag} {ds} n={len(prompts)} labels={words} ids={ids}', flush=True)
            p, mass, dt = score(model, tok, prompts, ids, bs=args.bs)
            if task == 'P':
                s = p[:, 2] - p[:, 0]
                C.save_scores(ds, tag, rid, s, p[:, 0], p[:, 1], p[:, 2], 3 + 2 * s,
                              extra={'label_mass': mass})
            else:
                C.save_scores(ds, tag, rid, p[:, 1], extra={'p_yes': p[:, 1], 'label_mass': mass})
            timing[f'{tag}|{ds}'] = {'n': len(prompts), 'seconds': round(dt, 1),
                                     'per_sec': round(len(prompts) / dt, 2),
                                     'median_label_mass': float(np.median(mass)),
                                     'label_ids': ids}
            print(f'  done in {dt / 60:.1f} min ({len(prompts) / dt:.1f}/s)', flush=True)
    p = 'results/timing_llm.json'
    old = json.load(open(p)) if os.path.exists(p) else {}
    old.update(timing)
    json.dump(old, open(p, 'w'), indent=1)


if __name__ == '__main__':
    main()
