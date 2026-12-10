"""Audit job: windowed PHI leak check on masked text (as notebooks/01.3.1_data_audit.ipynb).

Follows vendor/leak_windows.py: masked text per note -> its windows() -> P(leak) per window -> a note is
flagged when any window has P(leak) >= threshold -> docs.jsonl, windows.jsonl, summary.json (same fields).
The one change: windows are scored on this machine instead of JSL's DM API, so no text leaves it: by the nano guard model (its `leak`
question, via vendor/model_worker.py). With a PHI Guard (params phi_guard; steps/guard.py) each note is scored as a whole.

params: datasets [{name, kind: conll|preannotation, path}], size, overlap, threshold, sample_n,
        guard {name, path} (nano; none: config.yaml models.guard, else the newest) | phi_guard {name, path} + question
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
import time

import pandas as pd

from steps.common import VENDOR, C, load_job, run, save_json, start_spark
from steps.guard import hub_meta, onnx_score, score as hub_score

job, P, cfg = load_job()
PG = P.get("phi_guard")                                      # a PHI Guard model: whole notes; else the nano guard: windows
GUARD = C.resolve(cfg, (PG or P.get("guard") or {}).get("path") or cfg["models"]["guard"])
HUB = hub_meta(GUARD) if PG else None                        # a DecisionModel of the Models Hub (Spark), else an uploaded folder
SIZE, OVERLAP, T = int(P["size"]), int(P["overlap"]), float(P["threshold"])

spec = importlib.util.spec_from_file_location("leak_windows", VENDOR / "leak_windows.py")   # windows() of a note
W = importlib.util.module_from_spec(spec); spec.loader.exec_module(W)

spark = None


def conll_masked(path, out_parquet):
    """CoNLL -> ner_chunk (NerConverterInternal) -> masked (DeIdentification, mode mask), as 01.3 section 1"""
    global spark
    if spark is None:
        spark = start_spark(cfg)
    from pyspark.ml import Pipeline
    from sparknlp.training import CoNLL
    from sparknlp_jsl.annotator import DeIdentification, NerConverterInternal
    data = CoNLL(includeDocId=True, explodeSentences=False).readDataset(spark, str(path)).withColumnRenamed("doc_id", "task_id")
    pp = Pipeline(stages=[
        NerConverterInternal().setInputCols(["sentence", "token", "label"]).setOutputCol("ner_chunk"),
        DeIdentification().setInputCols(["sentence", "token", "ner_chunk"]).setOutputCol("masked").setMode("mask")])
    pp.fit(data).transform(data).write.mode("overwrite").parquet(str(out_parquet))
    return pd.read_parquet(out_parquet, columns=["task_id", "masked"])


def masked_notes(ds, out):
    """-> DataFrame doc_id, text (the masked text): the script's {"doc_id", "text"} input"""
    path = C.resolve(cfg, ds["path"])
    if ds["kind"] == "conll":
        df = conll_masked(path, out / "masked.parquet")
        ids = df.task_id
    else:
        df = pd.read_parquet(path)
        ids = df.doc_id if "doc_id" in df else df.task_id if "task_id" in df else pd.Series(range(len(df)))
    notes = pd.DataFrame({"doc_id": ids.astype(str).values, "text": df.masked.map(lambda m: "\n".join(a["result"] for a in m)).values})
    n_all = len(notes)
    if P.get("sample_n") and int(P["sample_n"]) < n_all:
        notes = notes.sample(n=int(P["sample_n"]), random_state=13).sort_index()
    return notes.reset_index(drop=True), n_all


def ask_guard(texts, out):
    if HUB:
        global spark
        spark = spark or start_spark(cfg)
        uniq = list(dict.fromkeys(texts))
        p = dict(zip(uniq, hub_score(spark, HUB, uniq)))
        return [p[t] for t in texts]
    if PG:
        return onnx_score(GUARD, texts, P.get("question") or "leak", int(P.get("threads") or 0), int(P.get("workers") or 0))
    keys = [hashlib.sha1(w.encode()).hexdigest()[:20] for w in texts]
    cache, req = out / "dm_cache.jsonl", out / "dm_requests.jsonl"
    req.write_text("".join(json.dumps({"key": k, "text": w}) + "\n" for k, w in dict(zip(keys, texts)).items()))
    th = P.get("threads", C.threads(cfg, "audit")) or 0
    wk = P.get("workers", C.threads(cfg, "audit_workers")) or 0
    run([sys.executable, VENDOR / "model_worker.py", "--kind", "leak", "--model", GUARD, "--in", req, "--out", cache,
         "--threads", th, "--workers", wk])
    ans = {r["key"]: r["p_leak"] for r in map(json.loads, cache.read_text().splitlines())}
    return [ans.get(k) for k in keys]


def leak_check(notes, out):
    """the script's main(); notes = DataFrame doc_id, text (already de-identified)"""
    jobs, texts = [], {}
    for d, t in zip(notes.doc_id, notes.text):
        texts[d] = t
        jobs += ([(d, 0, len(t), t)] if t.strip() else []) if PG else [(d, s, e, t[s:e]) for s, e in W.windows(t, SIZE, OVERLAP)]
    print(f"{len(notes)} notes, each scored as a whole" if PG else f"{len(notes)} notes -> {len(jobs)} windows (size {SIZE}, overlap {OVERLAP})", flush=True)
    t0 = time.time()
    answers = ask_guard([w for *_, w in jobs], out)
    per = {d: {"doc_id": d, "leak": False, "p_max": None, "n_windows": 0, "unanswered": 0, "flagged": []} for d in texts}
    with open(out / "windows.jsonl", "w", encoding="utf-8") as f:
        for (d, s, e, _), p in zip(jobs, answers):
            r = per[d]; r["n_windows"] += 1
            f.write(json.dumps({"doc_id": d, "start": s, "end": e, "p_leak": p}) + "\n")
            if p is None:
                r["unanswered"] += 1; continue
            r["p_max"] = p if r["p_max"] is None else max(r["p_max"], p)
            if p >= T:
                r["leak"] = True; r["flagged"].append({"start": s, "end": e, "p": round(p, 4)})
    with open(out / "docs.jsonl", "w", encoding="utf-8") as f:
        for r in sorted(per.values(), key=lambda r: -(r["p_max"] or 0)):
            f.write(json.dumps(r) + "\n")
    summ = {"notes": len(per), "windows": len(jobs), "flagged_notes": sum(r["leak"] for r in per.values()),
            "flagged_windows": sum(len(r["flagged"]) for r in per.values()),
            "failed_requests": sum(r["unanswered"] for r in per.values()),
            "model": HUB["hub"] if HUB else PG["name"] if PG else GUARD.parent.name, "threshold": T, "size": SIZE, "overlap": OVERLAP,
            "minutes": round((time.time() - t0) / 60, 1)}
    save_json(out / "summary.json", summ)
    # for the review page: the flagged windows with their text
    w = pd.DataFrame(jobs, columns=["doc_id", "start", "end", "window"]).assign(p_leak=answers)
    w[w.p_leak >= T].sort_values("p_leak", ascending=False).to_parquet(out / "flagged_windows.parquet", index=False)
    return summ


rows = []
for ds in P["datasets"]:
    out = job / "datasets" / ds["name"]; out.mkdir(parents=True, exist_ok=True)
    print(f"\n{'=' * 20} {ds['name']} ({ds['kind']}: {ds['path']})", flush=True)
    notes, n_all = masked_notes(ds, out)
    print(f"{len(notes)} notes" + (f" (random sample of {n_all})" if len(notes) < n_all else ""), flush=True)
    s = leak_check(notes, out)
    print(json.dumps(s), flush=True)
    rows.append({"dataset": ds["name"], "kind": ds["kind"], **s})

summary = pd.DataFrame(rows)
summary["flagged_notes_%"] = (100 * summary.flagged_notes / summary.notes).round(1)
summary["clean_notes_%"] = (100 - summary["flagged_notes_%"]).round(1)
summary["flagged_windows_%"] = (100 * summary.flagged_windows / summary.windows).round(1)
summary.to_csv(job / "summary.csv", index=False)
print("\n" + summary[["dataset", "notes", "flagged_notes", "flagged_notes_%", "clean_notes_%", "windows",
                      "flagged_windows", "flagged_windows_%"]].to_string(index=False))
print("\nDONE")
