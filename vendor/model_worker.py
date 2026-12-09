#!/usr/bin/env python
"""Run a ModernBERT PHI NER model (--kind ner) or the guard model (--kind leak: P(leak) of a masked text) over many
texts, in parallel processes (used by the PHI leak check, steps/audit.py).

Input JSONL, one per line:  {"key": str, "text": str}
Output JSONL (appended; it is also the cache: keys already there are skipped):
    --kind ner   {"key", "spans": [{"start", "end", "label", "text", "conf"}]}   the bundle's predict_phi.PhiTagger
    --kind leak  {"key", "p_leak": float}     the guard model's leak question; texts over 600 words: highest 600-word piece

    python model_worker.py --kind ner  --model <PHI NER model folder> --predict-phi vendor/predict_phi.py --in notes.jsonl --out preds.jsonl
    python model_worker.py --kind leak --model <guard model folder> --in texts.jsonl --out leak.jsonl

Speed: one process with hundreds of threads is slow (short inputs, threads wait on each other). This runs --workers N
processes with --threads T each (default T = min(8, cores), N = min(cores // T, free RAM // 2 GB (ner) or 4 GB (leak))):
1 process on an 8-core box, dozens on a big one. Each worker writes <out>.part<i>, merged into --out at the end.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))


def mem_available_gb() -> float:
    for line in open("/proc/meminfo"):
        if line.startswith("MemAvailable:"):
            return int(line.split()[1]) / 1e6
    return float("nan")


def merge_parts(out: Path):
    """Append the workers' part files (also ones left by a crashed run) to the output file."""
    parts = sorted(out.parent.glob(out.name + ".part*"))
    if parts:
        with open(out, "a") as f:
            for p in parts:
                f.write(p.read_text())
                p.unlink()

GB_PER_WORKER = {"ner": 2, "leak": 4}


def run_shard(kind, model, predict_phi, todo, out_path, threads, tag=""):
    for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[v] = str(threads)                    # before torch is imported in this process
    import torch
    torch.set_num_threads(threads)
    t0 = time.time()
    if kind == "ner":
        spec = importlib.util.spec_from_file_location("predict_phi", predict_phi)
        mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
        tagger = mod.PhiTagger(str(model), device="cpu")
        fn = lambda text: {"spans": tagger.predict(text)}
    else:
        sys.path.insert(0, str(Path(model) / "code"))
        from inference import Predictor
        guard = Predictor(str(model), device="cpu")
        question = json.loads((Path(model) / "questions.json").read_text())["leak"]["instructions"]

        def fn(text, words=600):
            w = text.split(" ")
            return {"p_leak": max(guard.predict(" ".join(w[i:i + words]), "noul", question)["p_yes"]
                                  for i in range(0, max(1, len(w)), words))}
    print(f"{tag}loaded {Path(model).name} ({threads} threads) in {time.time() - t0:.0f}s", flush=True)

    t0, step = time.time(), max(10, len(todo) // 5)
    with open(out_path, "a") as f:
        for i, r in enumerate(todo, 1):
            f.write(json.dumps({"key": r["key"], **fn(r["text"])}) + "\n")
            f.flush()
            if i % step == 0 or i == len(todo):
                el = time.time() - t0
                print(f"  {tag}{i}/{len(todo)}  {el / i:.2f} s each, ~{el / i * (len(todo) - i) / 60:.1f} min left", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", required=True, choices=["ner", "leak"])
    ap.add_argument("--model", required=True)
    ap.add_argument("--predict-phi", help="--kind ner: path to the bundle's predict_phi.py")
    ap.add_argument("--in", dest="inp", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=0, help="parallel processes (0 = auto from cores and free RAM)")
    ap.add_argument("--threads", type=int, default=0, help="torch threads per process (0 = min(8, cores))")
    a = ap.parse_args()

    reqs = [json.loads(x) for x in Path(a.inp).read_text().splitlines() if x.strip()]
    out = Path(a.out)
    merge_parts(out)
    done = {json.loads(x)["key"] for x in out.read_text().splitlines() if x.strip()} if out.exists() else set()
    todo = list({r["key"]: r for r in reqs if r["key"] not in done}.values())
    print(f"{a.kind}: {len(reqs)} texts, {len(reqs) - len(todo)} cached, {len(todo)} to score", flush=True)
    if not todo:
        return

    cores, free = os.cpu_count() or 1, mem_available_gb()
    threads = a.threads or min(8, cores)
    workers = a.workers or max(1, min(cores // threads, int(free // GB_PER_WORKER[a.kind])))
    workers = min(workers, len(todo))
    print(f"{workers} worker(s) x {threads} threads ({cores} cores, {free:.0f} GB free)", flush=True)
    if workers == 1:
        run_shard(a.kind, a.model, a.predict_phi, todo, out, threads)
        return
    import multiprocessing as mp
    ctx = mp.get_context("spawn")
    procs = [ctx.Process(target=run_shard, args=(a.kind, a.model, a.predict_phi, todo[i::workers], f"{out}.part{i}",
                                                 threads, f"[w{i}] ")) for i in range(workers)]
    for p in procs:
        p.start()
    for p in procs:
        p.join()
    merge_parts(out)
    failed = [i for i, p in enumerate(procs) if p.exitcode]
    if failed:
        sys.exit(f"worker(s) {failed} failed; the results they finished are saved, rerun to score the rest")


if __name__ == "__main__":
    main()
