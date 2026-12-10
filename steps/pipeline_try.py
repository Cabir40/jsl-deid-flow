"""A saved pipeline on a text -> the job's example.json (text, masked, obfuscated, chunks).

params: pipeline (its name), path, text
"""
from __future__ import annotations

import time

from steps import nermodel as NM
from steps.common import load_job, save_json, start_spark

job, P, cfg = load_job()
spark = start_spark(cfg)
from pyspark.ml import PipelineModel  # noqa: E402

t0 = time.time()
pm = PipelineModel.load(P["path"])
print(f"loaded {P['pipeline']}: {len(pm.stages)} stages ({time.time() - t0:.0f} s)", flush=True)
res = pm.transform(spark.createDataFrame([[P["text"]]]).toDF("text"))
deid = {}                                                    # mode -> the column of the first LightDeIdentification of that mode
for st in pm.stages:
    if type(st).__name__ == "LightDeIdentification":
        deid.setdefault(st.getOrDefault("mode"), st.getOutputCol())
row = res.select(*dict.fromkeys(["ner_chunk", *deid.values()])).collect()[0]
chunks = [{"chunk": c.result, "entity": c.metadata.get("entity"), "begin": c.begin, "end": c.end, "source": c.metadata.get("ner_source", "")} for c in row.ner_chunk]
said = {mode: " ".join(a.result for a in row[c]) for mode, c in deid.items()}
save_json(job / "example.json", {"text": P["text"], "masked": said.get("mask") or NM.mask(P["text"], chunks), "obfuscated": said.get("obfuscate"), "chunks": chunks})
print(f"\n[pipeline_try] {P['pipeline']}: {len(chunks)} chunks\n\nDONE", flush=True)
