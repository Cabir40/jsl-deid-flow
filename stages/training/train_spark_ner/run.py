"""Train Spark NER job: a Spark NLP NER model (MedicalNerApproach, as notebooks 1 "Clinical NER" and 4.13) on CoNLL files,
with clinical word embeddings; saved as an NER model of the app (models/ner/<output>/: embeddings + NER + converter,
steps/nermodel.py) and tried on an example note. Connect its box to Build Pipeline.

Inputs: a pre-annotation is made a CoNLL first as the Code filter stage does (steps/preconll.py); use = a random part;
label_map is applied to copies in the job folder. Eval inputs are scored after each epoch (setTestDataset).

params: train / eval [{name, path, kind, use}], epochs, lr, batch, dropout, validation_split, use_best, patience,
        embeddings, seed, label_map, output
"""
from __future__ import annotations

import threading
import time
from pathlib import Path

from steps import nermodel as NM
from steps.common import EXAMPLE_NOTE, C, load_job, save_json, start_spark

job, P, cfg = load_job()
out_dir = C.place(cfg, "ner", P["output"])                   # models/ner/<name>
data = job / "data"
data.mkdir(parents=True, exist_ok=True)

# ---- the inputs -> CoNLL files (copies in the job folder where something changes)
from server import labels as LBL  # noqa: E402

lmap = LBL.clean_map(P.get("label_map"))


def prepare(role: str, items: list) -> list[Path]:
    paths = []
    for i, x in enumerate(items):
        src = Path(x["path"])
        if x.get("kind") == "preannotation":
            from steps.preconll import from_preannotation
            lines, codes, n_notes, n_chunks, n_b, _ = from_preannotation(src, x["name"])
            src = data / f"{role}_{i}_{x['name']}.conll"
            src.write_text("\n".join(lines) + "\n", encoding="utf-8")
            print(f"pre-annotation {x['name']} ({role}) -> CoNLL as the Code filter stage makes it: {n_notes} notes, "
                  f"{len(codes)} clinical codes set to O", flush=True)
        u = LBL.parse_use(x.get("use"))
        if u:
            tag = f"{u[1]:g}pct" if u[0] == "pct" else f"{int(u[1])}"
            r = LBL.sample_conll(src, data / f"{role}_{i}_{src.stem}_use_{tag}.conll", u, int(P.get("seed") or 0) or 13)
            print(f"use {x['use']} of {x['name']} ({role}): {r['kept']:,} of {r['total']:,} {r['unit']}", flush=True)
            src = Path(r["path"])
        if lmap:
            dst = data / f"{role}_{i}_{src.stem}_mapped.conll"
            r = LBL.apply_map(src, dst, lmap)
            print(f"label map on {src.name} ({role}): {r['tags_changed']} tags changed", flush=True)
            src = dst
        paths.append(src)
    return paths


train_paths, eval_paths = prepare("train", P["train"]), prepare("eval", P.get("eval") or [])

# ---- Spark: the sentences with their tokens, labels and word embeddings
spark = start_spark(cfg)
from pyspark.ml import Pipeline  # noqa: E402
from sparknlp.annotator import WordEmbeddingsModel  # noqa: E402
from sparknlp.training import CoNLL  # noqa: E402
from sparknlp_jsl.annotator import MedicalNerApproach, NerConverterInternal  # noqa: E402


def read(paths: list[Path]):
    df = None
    for p in paths:
        d = CoNLL().readDataset(spark, str(p))
        df = d if df is None else df.unionByName(d)
    return df


t0 = time.time()
emb = WordEmbeddingsModel.pretrained(P["embeddings"], "en", "clinical/models") \
    .setInputCols(["sentence", "token"]).setOutputCol("embeddings")
train_df = read(train_paths)
n_train = train_df.count()
print(f"training sentences: {n_train:,} ({time.time() - t0:.0f} s)", flush=True)
ner = (MedicalNerApproach().setInputCols(["sentence", "token", "embeddings"]).setLabelColumn("label").setOutputCol("ner")
       .setMaxEpochs(int(P["epochs"])).setLr(float(P["lr"])).setBatchSize(int(P["batch"])).setDropout(float(P["dropout"]))
       .setRandomSeed(int(P.get("seed") or 0)).setValidationSplit(float(P.get("validation_split") or 0.0))
       .setEvaluationLogExtended(True).setEnableOutputLogs(True).setOutputLogsPath(str(job / "ner_logs"))
       .setIncludeConfidence(True).setVerbose(1))
if P.get("use_best", True):
    ner = ner.setUseBestModel(True)
if int(P.get("patience") or 0) > 0:
    ner = ner.setEarlyStoppingCriterion(0.0).setEarlyStoppingPatience(int(P["patience"]))
n_eval = 0
if eval_paths:                                               # scored after each epoch: a parquet with its embeddings
    test_df = emb.transform(read(eval_paths))
    n_eval = test_df.count()
    test_df.write.mode("overwrite").parquet(str(data / "eval.parquet"))
    ner = ner.setTestDataset(str(data / "eval.parquet"))
    print(f"eval sentences: {n_eval:,}", flush=True)

# ---- train (the per-epoch log, written by Spark NLP to ner_logs/, is copied here as it grows)
stop = threading.Event()


def follow():
    seen = {}
    while True:
        done = stop.is_set()
        for f in sorted((job / "ner_logs").glob("*.log")) if (job / "ner_logs").exists() else []:
            text = f.read_text(errors="replace")
            for line in text[seen.get(f, 0):].splitlines():
                if line.strip():
                    print("[ner] " + line.rstrip(), flush=True)
            seen[f] = len(text)
        if done:
            return
        time.sleep(2)


th = threading.Thread(target=follow, daemon=True)
th.start()
t0 = time.time()
try:
    fitted = Pipeline(stages=[emb, ner]).fit(train_df)
finally:
    stop.set()
    th.join(10)
model = fitted.stages[-1]
secs = time.time() - t0
print(f"trained in {secs / 60:.1f} min", flush=True)

# ---- the scores of each epoch
log = "\n".join(f.read_text(errors="replace") for f in sorted((job / "ner_logs").glob("*.log")))
from stages.training.train_spark_ner import progress as TP  # noqa: E402

f1s = TP.scores(log.splitlines())
top = TP.best(f1s)                                           # (eval | validation, its best micro F1)
classes = [str(c) for c in model.getClasses()]
labels = sorted({c.split("-", 1)[1] for c in classes if "-" in c})
save_json(job / "summary.json", {"model": str(out_dir), "labels": labels, "train_sentences": n_train, "eval_sentences": n_eval,
                                 "micro_f1": f1s, "best_f1": top[1] if top else None, "best_on": top[0] if top else None, "seconds": round(secs, 1)})

# ---- the NER model: embeddings + NER + converter on the pipeline's columns (document, splitter, token)
px = NM.prefix(P["output"])
fr_emb = fitted.stages[0].copy().setInputCols(["splitter", "token"]).setOutputCol(f"{px}_embeddings")
fr_ner = model.setInputCols(["splitter", "token", f"{px}_embeddings"]).setOutputCol(f"{px}_tags")
conv = NerConverterInternal().setInputCols(["splitter", "token", f"{px}_tags"]).setOutputCol(f"{px}_chunk")
hd = Pipeline(stages=NM.head()).fit(spark.createDataFrame([[""]]).toDF("text"))
base = hd.transform(spark.createDataFrame([[EXAMPLE_NOTE]]).toDF("text"))
fragment = Pipeline(stages=[fr_emb, fr_ner, conv]).fit(base)
meta = {"type": "spark_ner", "title": "Spark NER", "labels": labels, "reads": ["splitter", "token"], "chunk_col": f"{px}_chunk",
        "facts": {"trained on": ", ".join(x["name"] for x in P["train"]), "epochs": P["epochs"],
                  "embeddings": P["embeddings"], **({f"best {top[0]} micro F1": f"{top[1]:.4f}"} if top else {})}}
NM.save(out_dir, fragment, meta)
chunks = NM.try_example(spark, fragment, meta, EXAMPLE_NOTE, job)
try:                                                     # keep what the app knows about it (info panels)
    from server import datainfo as _DI
    _DI.info(cfg, "ner", out_dir)
except Exception as _e:                                   # noqa: BLE001
    print("info:", _e, flush=True)
print(f"\n[train_spark_ner] {P['output']}: {len(labels)} labels · {n_train:,} sentences"
      + (f" · best {top[0]} micro F1 {top[1]:.4f}" if top else "") + f" · example {len(chunks)} chunks\n\nDONE", flush=True)
