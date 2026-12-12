"""Train a ModernBERT PHI NER model with vendor/finetune_phi.py.

params: base (model name) + base_path, train / eval: [{name, path, kind, use}] (CoNLLs from config.yaml, the library or
        the app's cleaned CoNLLs; plain names = config.yaml data.conll; kind preannotation: a Prediction's output, made
        a CoNLL first as the Code filter stage does (steps/preconll.py); use: 25% | 300 notes, a random part), label_map ({data label: model label | O}, applied to copies
        of the CoNLLs in the job folder before training), training_unit, epochs, lr, batch, max_len, seed, threads, output, save_last, save_best
"""
from __future__ import annotations

import os
import shutil
import sys

from steps.common import VENDOR, C, load_job, run

job, P, cfg = load_job()
conll = C.named(cfg, "data", "conll")
bert = {**C.named(cfg, "models", "bert"), **C.trained_models(cfg)}
out = C.place(cfg, "bert", P["output"])                      # models/bert/<name> (the model in its model/ folder)

def conll_path(x):
    return x["path"] if isinstance(x, dict) else conll[x]


base = P.get("base_path") or bert[P["base"]]
train_paths = [conll_path(x) for x in P["train"]]
eval_paths = [conll_path(x) for x in P.get("eval") or []]
for role, items, paths in (("train", P["train"], train_paths), ("eval", P.get("eval") or [], eval_paths)):
    for i, x in enumerate(items):                        # a pre-annotation: its CoNLL first, as the Code filter stage makes it
        if not (isinstance(x, dict) and x.get("kind") == "preannotation"):
            continue
        from pathlib import Path
        from steps.preconll import from_preannotation
        lines, codes, n_notes, n_chunks, n_b, _ = from_preannotation(Path(paths[i]), x["name"])
        dst = job / "data" / f"{role}_{i}_{x['name']}.conll"
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_text("\n".join(lines) + "\n", encoding="utf-8")
        codes.to_csv(job / "data" / f"{role}_{i}_{x['name']}.codes_removed.csv", index=False)
        paths[i] = str(dst)
        print(f"pre-annotation {x['name']} ({role}) -> CoNLL as the Code filter stage makes it: {n_notes} notes, "
              f"{n_chunks} chunks, {len(codes)} clinical codes set to O, {n_b} entities -> {dst.name}", flush=True)
for role, items, paths in (("train", P["train"], train_paths), ("eval", P.get("eval") or [], eval_paths)):
    for i, x in enumerate(items):                        # use: a random part of the CoNLL (a copy in the job folder)
        if not (isinstance(x, dict) and x.get("use")):
            continue
        from pathlib import Path
        from server import labels as LBL
        u, seed = LBL.parse_use(x["use"]), int(P.get("seed") or 13)
        if not u:
            continue
        tag = f"{u[1]:g}pct" if u[0] == "pct" else f"{int(u[1])}"
        r = LBL.sample_conll(Path(paths[i]), job / "data" / f"{role}_{i}_{Path(paths[i]).stem}_use_{tag}.conll", u, seed)
        paths[i] = r["path"]
        print(f"use {x['use']} of {x['name']} ({role}): {r['kept']:,} of {r['total']:,} {r['unit']} (random, seed {seed}; "
              "the same use and seed give the same part)", flush=True)
if P.get("label_map"):                                   # the training stage's label map: on copies, never the files
    import json
    from pathlib import Path
    from server import labels as LBL
    m = LBL.clean_map(P["label_map"])
    data = job / "data"
    done = []
    for role, paths in (("train", train_paths), ("eval", eval_paths)):
        for i, src in enumerate(list(paths)):
            dst = data / f"{role}_{i}_{Path(src).stem}.conll"
            r = LBL.apply_map(Path(src), dst, m)
            paths[i] = str(dst)
            done.append({"role": role, "file": Path(src).name, "tags_changed": r["tags_changed"], "labels": LBL.stats(dst)["labels"]})
    print("label map: " + ", ".join(f"{a} -> {b}" for a, b in m.items()), flush=True)
    for d in done:
        print(f"  {d['role']:5s} {d['file']}: {d['tags_changed']} tags changed", flush=True)
    model_part = LBL.model_map_needed(Path(base), m)   # the map also renames / merges / drops the model's own labels
    msum = None
    if model_part:
        print("model labels: " + ", ".join(f"{a} -> {b}" for a, b in model_part.items()) + " (a relabeled copy of the base)", flush=True)
        msum = LBL.relabel_model(Path(base), job / "base_relabeled", model_part)
        base = msum["path"]
        for t, src in msum["merged"].items():
            print(f"  merged {' + '.join(src)} -> {t} (the new row starts as their mean)", flush=True)
        for a_, b_ in msum["renamed"].items():
            print(f"  renamed {a_} -> {b_}", flush=True)
        if msum["dropped"]:
            print(f"  dropped {', '.join(msum['dropped'])}", flush=True)
        print(f"  model outputs: {msum['labels_before']} -> {msum['labels_after']}", flush=True)
    (data / "label_map.json").write_text(json.dumps({"map": m, "files": done, "model": msum}, indent=1))
cmd = [sys.executable, VENDOR / "finetune_phi.py", "--base", base, "--out", out,
       "--train", *train_paths, "--training-unit", P.get("training_unit", "document"),
       "--epochs", P["epochs"], "--lr", P["lr"], "--bs", P["batch"], "--max-len", P["max_len"], "--seed", P["seed"]]
save_best = P.get("save_best", False)
if save_best:
    cmd.append("--save-best")
last = C.place(cfg, "bert", f"{P['output']}_last") if save_best and P.get("save_last", True) else None
if last:
    cmd += ["--keep-last", last]
if P.get("eval"):
    cmd += ["--eval", *eval_paths]
threads = int(P.get("threads") or 0) or max(1, (os.cpu_count() or 1) // 2)
cmd += ["--threads", threads]
for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[v] = str(threads)
print("command:\n  " + " ".join(str(c) for c in cmd), f"\n  CPU threads: {threads}" + (" (automatic, half the vCPUs)" if not P.get("threads") else "") + "\n",
      flush=True)
run(cmd)
# Keep this job's results available when a later experiment reuses the output name.
shutil.copyfile(out / "train_meta.json", job / "train_meta.json")
if eval_paths:
    for name in ("eval_report.md", "eval_report_last.md"):
        if (out / name).is_file():
            shutil.copyfile(out / name, job / name)
try:                                                     # keep what the app knows about it (info panels)
    from server import datainfo as _DI
    _DI.info(cfg, "bert", out / "model")
    if last:
        _DI.info(cfg, "bert", last / "model")
except Exception as _e:                                   # noqa: BLE001
    print("info:", _e, flush=True)
print("\nDONE ->", out)
