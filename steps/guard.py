"""PHI Guard models: of the Models Hub (DecisionModel stage): models/phi_guard/<name>/meta.json {type: hub, hub, mode}; the PHI leak check
scores whole notes with them in Spark; or uploaded ones, run with their own score.py (onnx_score). (The nano guard model is a folder
with questions.json and code/, run by vendor/model_worker.py.)"""
from __future__ import annotations

from steps.common import text_df
import json
import time
from pathlib import Path


def hub_meta(path: Path) -> dict | None:
    f = Path(path) / "meta.json"
    m = json.loads(f.read_text()) if f.exists() else {}
    return m if m.get("type") == "hub" else None


def score(spark, meta: dict, texts: list[str], batch: int = 1000) -> list[float | None]:
    """P(leak) of each text (None: the model gave no score); prints the leak check's progress lines"""
    import sparknlp_jsl.annotator as A
    from pyspark.ml import Pipeline
    from sparknlp.base import DocumentAssembler
    if not hasattr(A, "DecisionModel"):
        raise SystemExit("Error: DecisionModel needs Spark NLP for Healthcare 7.0.1 or newer: Config page -> licence and Update libraries")
    g = A.DecisionModel.pretrained(meta["hub"], "en", "clinical/models").setInputCols("document").setOutputCol("guard")
    if meta.get("mode"):
        g = g.setMode(meta["mode"])
    key = "harmful_leak_prob" if meta.get("mode") == "harmful" else "phi_leak_prob"
    pm = Pipeline(stages=[DocumentAssembler().setInputCol("text").setOutputCol("document"), g]).fit(text_df(spark, ""))
    out: list[float | None] = [None] * len(texts)
    t0 = time.time()
    for a in range(0, len(texts), batch):
        part = [(i, texts[i]) for i in range(a, min(a + batch, len(texts)))]
        for r in pm.transform(spark.createDataFrame(part, "i int, text string")).select("i", "guard").collect():
            p = r.guard[0].metadata.get(key) if r.guard else None
            out[r.i] = float(p) if p not in (None, "") else None
        n = a + len(part)
        each = (time.time() - t0) / n
        print(f"  {n}/{len(texts)}  {each:.3f} s each, ~{each * (len(texts) - n) / 60:.1f} min left", flush=True)
    return out


# ---------------------------------------------------------------- an uploaded phi-guard-…-onnx folder (model.onnx + its score.py)

_G = None


def _load(folder: str, threads: int) -> None:
    """in each worker process: the model's own scorer, score.py PhiGuard(folder, threads)"""
    global _G
    import importlib.util
    import sys
    spec = importlib.util.spec_from_file_location("phi_guard_score", Path(folder) / "score.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["phi_guard_score"] = mod
    spec.loader.exec_module(mod)
    _G = mod.PhiGuard(folder, threads=threads)


def _ask(a: tuple) -> tuple:
    i, text, question = a
    if question == "leak":
        return i, float(_G.score(text))
    return i, float(_G.scores(text)[1])                      # [leak, harmful, ...] (v7 and newer)


def onnx_score(folder: Path, texts: list[str], question: str = "leak", threads: int = 0, workers: int = 0) -> list[float]:
    """P(leak) (or P(harmful leak)) of each text; several processes; prints the leak check's progress lines"""
    import multiprocessing as mp
    import os
    if question == "harmful" and "def scores(" not in (Path(folder) / "score.py").read_text():
        raise SystemExit(f"Error: {Path(folder).name} only answers \"is any PHI left?\": choose that question")
    cores = os.cpu_count() or 1
    threads = threads or min(4, cores)
    workers = max(1, min(workers or cores // threads, len(texts)))
    print(f"PHI Guard {Path(folder).name}: {len(texts)} notes, {workers} process(es) x {threads} threads", flush=True)
    out: list = [None] * len(texts)
    t0, step = time.time(), max(1, len(texts) // 50)
    with mp.get_context("spawn").Pool(workers, _load, (str(folder), threads)) as pool:
        for n, (i, p) in enumerate(pool.imap_unordered(_ask, ((i, t, question) for i, t in enumerate(texts))), 1):
            out[i] = p
            if n % step == 0 or n == len(texts):
                each = (time.time() - t0) / n
                print(f"  {n}/{len(texts)}  {each:.3f} s each, ~{each * (len(texts) - n) / 60:.1f} min left", flush=True)
    return out
