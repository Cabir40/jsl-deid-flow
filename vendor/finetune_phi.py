"""Fine-tune a ModernBERT PHI NER on CoNLL files. Standalone: needs only torch + transformers (+ accelerate).

Two uses:
  1. Continue from a shipped PHI model (adaptation to a customer's notes):
       python finetune_phi.py --base ./model --train customer.conll --out ./customer_model \
           --replay original_gold.conll --replay-frac 0.3 --lr 2e-5 --epochs 2
     Existing labels keep their trained classifier rows. A label that exists only in the new CoNLL gets a fresh
     row (the head is grown, nothing is re-initialised).
  2. Train from a raw encoder:
       python finetune_phi.py --base almanach/ModernBERT-bio-base --train gold.conll --out ./new_model

CoNLL format: one token per line, token in the FIRST column and BIO tag in the LAST column ("tok -X- -X- B-DATE"
and "tok B-DATE" both work). Blank line = sentence break; "-DOCSTART-" = document break (recommended: windows are
packed per document; without -DOCSTART- every sentence is its own document). Several files may be passed to
--train / --eval. --label-map renames tags, e.g. '{"MRN": "MEDICALRECORD", "NAME": "PATIENT"}', and maps a label
to "O" to drop it.

The default saves the final epoch. --save-best selects the best token F1 on the internal development split.
--keep-last DIR saves both (best in --out and latest in DIR). --eval scores each distinct saved model on
the supplied evaluation data and writes a per-label span report to each model folder's parent.

Recipe used for the shipped models: 3 epochs, lr 5e-5, batch 16, warmup 0.1, weight decay 0.01, max_len 512.
For continuing from a PHI model use a smaller step (lr 1e-5..3e-5, 1-2 epochs) and replay some of the
original training data to limit forgetting; always re-check every label on a held-out gold set afterwards.
"""
from __future__ import annotations

import inspect
import argparse
import json
import math
import os
import random
import shutil
import sys
import time
from collections import defaultdict
from pathlib import Path

os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import numpy as np  # noqa: E402
import torch  # noqa: E402
from transformers import (AutoModelForTokenClassification, AutoTokenizer,  # noqa: E402
                          DataCollatorForTokenClassification, Trainer, TrainerCallback, TrainingArguments)


# ----------------------------------------------------------------------------- CoNLL
def read_conll(path, label_map=None):
    """-> list of documents; a document = list of sentences; a sentence = list of (token, tag)."""
    label_map = label_map or {}
    docs, doc, sent, saw_docstart = [], [], [], False

    def flush_sent():
        nonlocal sent
        if sent:
            doc.append(sent); sent = []

    def flush_doc():
        nonlocal doc
        flush_sent()
        if doc:
            docs.append(doc); doc = []

    for line in open(path, encoding="utf-8"):
        parts = line.split()
        if not parts:
            flush_sent()
            if not saw_docstart:          # no -DOCSTART- markers: one sentence = one document
                flush_doc()
            continue
        if parts[0] == "-DOCSTART-":
            saw_docstart = True
            flush_doc(); continue
        tok, tag = parts[0], parts[-1] if len(parts) > 1 else "O"
        if tag != "O":
            pre, lab = (tag[:2], tag[2:]) if tag[1:2] == "-" else ("B-", tag)
            lab = label_map.get(lab, lab)
            tag = "O" if lab == "O" else pre + lab
        sent.append((tok, tag))
    flush_doc()
    for d in docs:                        # repair BIO: an I-X not preceded by X becomes B-X
        for s in d:
            prev = "O"
            for i, (t, g) in enumerate(s):
                if g.startswith("I-") and prev[2:] != g[2:]:
                    g = "B-" + g[2:]; s[i] = (t, g)
                prev = g
    return docs


def pack(doc, n_sub, max_len):
    """Greedily pack a document's sentences into <= max_len-2 subtoken windows -> list of (tokens, tags)."""
    budget, out, ct, cg, cn = max_len - 2, [], [], [], 0
    for s in doc:
        st, sg = [t for t, _ in s], [g for _, g in s]
        sn = sum(n_sub[t] for t in st)
        if ct and cn + sn > budget:
            out.append((ct, cg)); ct, cg, cn = [], [], 0
        if sn > budget:                   # one over-long sentence: split by words
            for t, g in zip(st, sg):
                if ct and cn + n_sub[t] > budget:
                    out.append((ct, cg)); ct, cg, cn = [], [], 0
                ct.append(t); cg.append(g); cn += n_sub[t]
        else:
            ct += st; cg += sg; cn += sn
    if ct:
        out.append((ct, cg))
    return out


def unit_windows(doc, n_sub, max_len, unit, overlap=0):
    """Keep sentences separate when requested, including during validation and final scoring."""
    if unit == "sentence":
        for sentence in doc:
            yield from pack_overlap([sentence], n_sub, max_len, overlap)
    elif overlap:
        yield from pack_overlap(doc, n_sub, max_len, overlap)
    else:
        yield from pack(doc, n_sub, max_len)


def windows(subs, budget, overlap=0, breaks=None):
    """Word-index windows [(start, end)) of <= `budget` subtokens each, consecutive windows sharing >= `overlap`
    subtokens (0 = disjoint greedy packing). `subs` = subtokens per word. With `breaks` (set of word indices that
    END a sentence) a window that does not reach the end of the text is cut after its last sentence end, if that end
    lies past half the budget, so cuts fall between sentences where possible."""
    out, s, n = [], 0, len(subs)
    while s < n:
        e, c = s, 0
        while e < n and (e == s or c + subs[e] <= budget):
            c += subs[e]; e += 1
        if e < n and breaks:
            c2, best = 0, None
            for i in range(s, e):
                c2 += subs[i]
                if i in breaks and c2 > budget // 2:
                    best = i + 1
            e = best or e
        out.append((s, e))
        if e >= n:
            break
        if overlap <= 0:
            s = e; continue
        ns, c = e, 0
        while ns > s + 1 and c < overlap:
            ns -= 1; c += subs[ns]
        s = ns
    return out


def pack_overlap(doc, n_sub, max_len, overlap):
    """Like pack(), but windows overlap by >= `overlap` subtokens, so every token near a cut is also seen with
    context on both sides. Cuts prefer sentence ends."""
    toks = [t for s in doc for t, _ in s]; tags = [g for s in doc for _, g in s]
    breaks, i = set(), -1
    for s in doc:
        i += len(s); breaks.add(i)
    out = []
    for a, b in windows([n_sub[t] for t in toks], max_len - 2, overlap, breaks):
        g = tags[a:b]
        if g and g[0].startswith("I-"):   # a window starting inside an entity: its first token is that entity's B-
            g = ["B-" + g[0][2:]] + g[1:]
        out.append((toks[a:b], g))
    return out


# ----------------------------------------------------------------------------- model
def load_model(base, labels_needed):
    """Load `base`; if it is already a token classifier keep its labels and grow the head for new ones."""
    from transformers import AutoConfig
    cfg = AutoConfig.from_pretrained(base)
    old = cfg.id2label if getattr(cfg, "architectures", None) and any(
        "TokenClassification" in a for a in cfg.architectures) else None
    if old:
        old_labels = [old[i] for i in sorted(old, key=int)]
        new = [l for l in labels_needed if l not in old_labels]
        model = AutoModelForTokenClassification.from_pretrained(base)
        if new:
            labels = old_labels + new
            head = model.classifier
            grown = torch.nn.Linear(head.in_features, len(labels), bias=head.bias is not None)
            with torch.no_grad():
                grown.weight[: len(old_labels)] = head.weight
                if head.bias is not None:
                    grown.bias[: len(old_labels)] = head.bias
            model.classifier = grown
            model.num_labels = len(labels)
        else:
            labels = old_labels
        model.config.id2label = {i: l for i, l in enumerate(labels)}
        model.config.label2id = {l: i for i, l in enumerate(labels)}
        model.config.num_labels = len(labels)
        return model, labels, new
    labels = ["O"] + [l for l in labels_needed if l != "O"]
    model = AutoModelForTokenClassification.from_pretrained(
        base, num_labels=len(labels), id2label=dict(enumerate(labels)), label2id={l: i for i, l in enumerate(labels)})
    return model, labels, labels[1:]


def encode(tok, words, tags, label2id, max_len):
    enc = tok(words, is_split_into_words=True, truncation=True, max_length=max_len)
    labs, prev = [], None
    for wi in enc.word_ids():
        labs.append(-100 if wi is None or wi == prev else label2id[tags[wi]])
        prev = wi
    return {"input_ids": enc["input_ids"], "attention_mask": enc["attention_mask"], "labels": labs}


class DS(torch.utils.data.Dataset):
    def __init__(self, items): self.items = items
    def __len__(self): return len(self.items)
    def __getitem__(self, i): return self.items[i]


# ----------------------------------------------------------------------------- eval
def spans(tags):
    out, cur = [], None
    for i, t in enumerate(tags):
        lab = None if t == "O" else t[2:]
        if lab and (t.startswith("B-") or cur is None or cur[2] != lab):
            if cur: out.append(cur)
            cur = [i, i + 1, lab]
        elif lab:
            cur[1] = i + 1
        else:
            if cur: out.append(cur)
            cur = None
    if cur: out.append(cur)
    return out


@torch.inference_mode()
def tag_windows(model, tok, windows, device, bs=32, max_len=512):
    id2 = model.config.id2label
    res = []
    for b in range(0, len(windows), bs):
        batch = windows[b:b + bs]
        enc = tok(batch, is_split_into_words=True, truncation=True, max_length=max_len, padding=True,
                  return_tensors="pt").to(device)
        arg = model(**enc).logits.argmax(-1).cpu().tolist()
        for r, w in enumerate(batch):
            tags, seen = ["O"] * len(w), set()
            for pos, wi in enumerate(enc.word_ids(r)):
                if wi is not None and wi not in seen:
                    seen.add(wi); tags[wi] = id2[arg[r][pos]]
            res.append(tags)
    return res


def eval_report(model, tok, wins, max_len, device, bs):
    st = defaultdict(lambda: [0, 0, 0]); ps = defaultdict(lambda: [0, 0])
    ov = lambda a, b: a[0] < b[1] and b[0] < a[1]  # noqa: E731
    preds = tag_windows(model.eval(), tok, [w for w, _ in wins], device, bs=bs, max_len=max_len)
    for (_, gt), pt in zip(wins, preds):
        G, P = spans(gt), spans(pt)
        for g in G:
            o = [p for p in P if ov(g, p)]
            st[g[2]][0] += 1; st[g[2]][1] += bool(o); st[g[2]][2] += any(p[2] == g[2] for p in o)
        for p in P:
            ps[p[2]][0] += 1; ps[p[2]][1] += any(ov(p, g) and g[2] == p[2] for g in G)
    L = ["| label | support | found | R | P | F1 |", "|---|---|---|---|---|---|"]
    tot = [0, 0, 0]
    for lab, (n, f, tp) in sorted(st.items(), key=lambda x: -x[1][0]):
        r = tp / n; pn, ptp = ps.get(lab, [0, 0]); p = ptp / pn if pn else 0.0
        L.append(f"| {lab} | {n} | {f / n:.3f} | {r:.3f} | {p:.3f} | {2 * p * r / (p + r) if p + r else 0:.3f} |")
        tot = [tot[0] + n, tot[1] + f, tot[2] + tp]
    if tot[0]:
        L.append(f"| **all** | {tot[0]} | {tot[1] / tot[0]:.3f} | {tot[2] / tot[0]:.3f} | | |")
    return "\n".join(L)


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", required=True, help="shipped model dir (continue) or HF encoder id (fresh)")
    ap.add_argument("--train", required=True, nargs="+", help="training CoNLL file(s)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--eval", nargs="*", default=[], help="held-out gold CoNLL file(s) for the final report")
    ap.add_argument("--replay", nargs="*", default=[], help="original-training CoNLL(s) to mix in (anti-forgetting)")
    ap.add_argument("--replay-frac", type=float, default=0.3, help="replay docs as a fraction of the --train docs")
    ap.add_argument("--label-map", default=None, help="JSON dict or path: rename tags; map to 'O' to drop")
    ap.add_argument("--epochs", type=float, default=3)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--grad-accum", type=int, default=1)
    ap.add_argument("--max-len", type=int, default=512)
    ap.add_argument("--training-unit", choices=("sentence", "document"), default="document",
                    help="use individual CoNLL sentences or pack sentences into document windows")
    ap.add_argument("--train-overlap", type=int, default=0,
                    help="subtokens shared by consecutive TRAINING windows of a long document (0 = disjoint)")
    ap.add_argument("--dev-frac", type=float, default=0.05)
    ap.add_argument("--seed", type=int, default=13)
    ap.add_argument("--device", default=None)
    ap.add_argument("--threads", type=int, default=0, help="torch CPU threads (0 = half the vCPUs)")
    ap.add_argument("--keep-last", default=None, help="also save the last epoch's model (--out keeps the best epoch's) in this folder")
    ap.add_argument("--save-best", action="store_true", help="save the best epoch instead of the latest")
    a = ap.parse_args()
    save_best = a.save_best or bool(a.keep_last)
    save_last = not save_best or bool(a.keep_last)
    if a.keep_last and Path(a.keep_last).resolve() == Path(a.out).resolve():
        ap.error("--keep-last must be different from --out")

    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    dev = a.device or ("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    if dev == "cpu":       # explicit: torch starts with one thread per physical core even when OMP_NUM_THREADS is higher
        torch.set_num_threads(a.threads or max(1, (os.cpu_count() or 1) // 2))
    lm = {}
    if a.label_map:
        lm = json.loads(Path(a.label_map).read_text()) if Path(a.label_map).exists() else json.loads(a.label_map)

    train = [d for f in a.train for d in read_conll(f, lm)]
    replay = [d for f in a.replay for d in read_conll(f, lm)]
    if replay:
        random.shuffle(replay); replay = replay[: int(len(train) * a.replay_frac)]
    evald = [d for f in a.eval for d in read_conll(f, lm)]
    final_eval = "both" if a.keep_last else "best" if save_best else "latest"
    print(f"Save latest: {save_last} | Save best: {save_best} | Final evaluation: "
          f"{final_eval if evald else 'skipped (no eval data)'}", flush=True)
    docs = train + replay
    ents = sorted({g[2:] for d in docs for s in d for _, g in s if g != "O"})
    model, labels, new = load_model(a.base, [f"{p}-{e}" for e in ents for p in ("B", "I")])
    label2id = {l: i for i, l in enumerate(labels)}
    print(f"device={dev} threads={torch.get_num_threads() if dev == 'cpu' else '-'} base={a.base} train_docs={len(train)} replay_docs={len(replay)} eval_docs={len(evald)} "
          f"labels={len(labels)} new_labels={sorted({l[2:] for l in new if l != 'O'})}", flush=True)

    tok = AutoTokenizer.from_pretrained(a.base, add_prefix_space=True)
    vocab = {t for d in docs + evald for s in d for t, _ in s}
    n_sub = {w: max(1, len(tok(w, add_special_tokens=False)["input_ids"])) for w in vocab}

    idx = list(range(len(docs))); random.shuffle(idx)
    n_dev = max(1, int(len(idx) * a.dev_frac))
    def build(ids, overlap=0):
        return [encode(tok, w, g, label2id, a.max_len) for i in ids
                for w, g in unit_windows(docs[i], n_sub, a.max_len, a.training_unit, overlap)]

    tr, dv = build(idx[n_dev:], a.train_overlap), build(idx[:n_dev])
    print(f"train windows={len(tr)} dev windows={len(dv)} training_unit={a.training_unit}", flush=True)

    def metrics(p):
        pr, lb = np.argmax(p.predictions, -1), p.label_ids
        m = lb != -100; pr, lb = pr[m], lb[m]; ent = lb != 0
        tp = int(((pr == lb) & ent).sum()); pp = int((pr != 0).sum()); gp = int(ent.sum())
        P = tp / pp if pp else 0.0; R = tp / gp if gp else 0.0
        return {"tok_p": P, "tok_r": R, "tok_f1": 2 * P * R / (P + R) if P + R else 0.0}

    steps = math.ceil(len(tr) / (a.bs * a.grad_accum))
    # transformers 5 renamed group_by_length=True to train_sampling_strategy="group_by_length" and always saves
    # safetensors (save_safetensors is gone); transformers 4 needs the old names
    ta = inspect.signature(TrainingArguments).parameters
    compat = {"train_sampling_strategy": "group_by_length"} if "train_sampling_strategy" in ta else {"group_by_length": True}
    if "save_safetensors" in ta:
        compat["save_safetensors"] = True
    args = TrainingArguments(
        output_dir=str(out / "checkpoints"), num_train_epochs=a.epochs, learning_rate=a.lr,
        per_device_train_batch_size=a.bs, per_device_eval_batch_size=a.bs * 2, gradient_accumulation_steps=a.grad_accum,
        weight_decay=0.01, warmup_steps=math.ceil(0.1 * steps * a.epochs), lr_scheduler_type="linear",
        eval_strategy="epoch", save_strategy="no", load_best_model_at_end=False,
        metric_for_best_model="tok_f1", greater_is_better=True, logging_steps=max(10, steps // 20), report_to=[],
        seed=a.seed, dataloader_num_workers=0, save_only_model=True, **compat,
        use_cpu=(dev == "cpu"))
    # Rounding short sentences to 64 would waste much of the benefit of length grouping.
    pad_multiple = None if a.training_unit == "sentence" else 64
    trainer = Trainer(model=model, args=args, train_dataset=DS(tr), eval_dataset=DS(dv),
                      data_collator=DataCollatorForTokenClassification(tok, pad_to_multiple_of=pad_multiple),
                      compute_metrics=metrics)

    class Log(TrainerCallback):
        best_f1 = None
        best_step = None
        best_epoch = None
        best_weights = None

        def on_evaluate(self, args_, state, control, metrics, model, **kw):
            score = metrics["eval_tok_f1"]
            if self.best_f1 is None or score > self.best_f1:
                self.best_f1, self.best_step, self.best_epoch = score, state.global_step, state.epoch
                # Only keep an earlier winner in memory when requested. No epoch checkpoint writes.
                if save_best:
                    self.best_weights = None
                    if state.global_step < state.max_steps:
                        self.best_weights = {k: v.detach().to("cpu", copy=True) for k, v in model.state_dict().items()}

        def on_log(self, args_, state, control, logs=None, **kw):
            if logs:
                print(f"[{time.strftime('%H:%M:%S')}] step {state.global_step}/{state.max_steps} " +
                      " ".join(f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}" for k, v in logs.items()), flush=True)

        def on_step_end(self, args_, state, control, **kw):       # for the app's progress bar: ~200 lines per run
            if state.global_step % max(1, state.max_steps // 200) == 0 or state.global_step == state.max_steps:
                print(f"[progress] step {state.global_step}/{state.max_steps} epoch {state.epoch or 0:.3f}/"
                      f"{args_.num_train_epochs:g} t {time.time():.0f}", flush=True)
    log = Log()
    trainer.add_callback(log)
    timings = {}
    def elapsed(phase, start):
        timings[phase] = round(time.perf_counter() - start, 3)
        print(f"[timing] {phase}={timings[phase]}s", flush=True)

    t0 = time.perf_counter()
    trainer.train()
    elapsed("training", t0)
    print(f"trained in {timings['training'] / 60:.1f} min; best dev tok_f1={log.best_f1}", flush=True)
    evals = [(h.get("epoch"), h["eval_tok_f1"]) for h in trainer.state.log_history if "eval_tok_f1" in h]
    last_ep, last_f1 = evals[-1]
    same = log.best_step == trainer.state.global_step
    last_dir = Path(a.keep_last) if a.keep_last else out

    def save(directory, phase):
        start = time.perf_counter()
        trainer.save_model(str(directory / "model"))
        tok.save_pretrained(str(directory / "model"))
        elapsed(phase, start)

    meta = {"base": a.base, "train": a.train, "replay": a.replay, "replay_docs": len(replay), "train_docs": len(train),
            "labels": labels, "new_labels": new, "epochs": a.epochs, "lr": a.lr, "bs": a.bs, "max_len": a.max_len,
            "training_unit": a.training_unit, "threads": torch.get_num_threads() if dev == "cpu" else None,
            "train_overlap": a.train_overlap, "train_windows": len(tr), "best_dev_tok_f1": log.best_f1,
            "best_epoch": log.best_epoch, "last_epoch": last_ep, "last_dev_tok_f1": last_f1, "dev_tok_f1_per_epoch": evals}
    meta.update(save_last=save_last, save_best=save_best, final_eval=final_eval if evald else "skip",
                eval_docs=len(evald), timings_s=timings, reused_eval=bool(evald and same and a.keep_last))
    if a.keep_last:
        meta["last_model"] = str(last_dir / "model")
    for file in {out / "eval_report.md", out / "eval_report_last.md", last_dir / "eval_report.md"}:
        file.unlink(missing_ok=True)

    wins = []
    if evald:
        start = time.perf_counter()
        wins = [w for d in evald for w in unit_windows(d, n_sub, a.max_len, a.training_unit)]
        # Sort whole windows once so similar lengths share a batch and require less padding.
        wins.sort(key=lambda w: sum(n_sub[t] for t in w[0]))
        elapsed("prepare_eval", start)

    def evaluate(phase):
        start = time.perf_counter()
        bs = min(128, max(32, a.bs)) if dev == "cpu" else min(32, a.bs)
        report = eval_report(trainer.model, tok, wins, a.max_len, dev, bs)
        elapsed(phase, start)
        print(report)
        return report + "\n"

    # Score the live final weights before restoring an earlier winner. Neither model needs a disk reload.
    if save_last:
        save(last_dir, "save_last")
        if evald:
            latest_report = evaluate("eval_last")
            (last_dir / "eval_report.md").write_text(latest_report)
            if a.keep_last:
                (out / "eval_report_last.md").write_text(latest_report)
    if save_best:
        if same and save_last:
            start = time.perf_counter()
            shutil.copytree(last_dir / "model", out / "model", dirs_exist_ok=True)
            elapsed("save_best", start)
            if evald:
                print("Best and latest are the same epoch. Reusing the evaluation report.", flush=True)
                (out / "eval_report.md").write_text(latest_report)
        else:
            if log.best_weights is not None:
                trainer.model.load_state_dict(log.best_weights)
                log.best_weights = None
            save(out, "save_best")
            if evald:
                (out / "eval_report.md").write_text(evaluate("eval_best"))
    kept = "best epoch" if save_best else "last epoch"
    (out / "train_meta.json").write_text(json.dumps({**meta, "kept": kept}, indent=2))
    if a.keep_last:
        (last_dir / "train_meta.json").write_text(json.dumps({**meta, "kept": "last epoch",
                                                               "best_model": str(out / "model")}, indent=2))
    print(f"saved {out / 'model'}  (use: python predict_phi.py --model-dir {out / 'model'} ...)")


if __name__ == "__main__":
    main()
