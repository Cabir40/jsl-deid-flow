"""Rule-based model job: build one rule set (server/rules.py) into its Spark NLP annotator, save it to
models/rule_based/<name>/ (the rule file + the fitted model, next to rules.yaml) and try it on an example note.

Its output, the rule set's box in the Flow, connects to Build Pipeline, which adds the rule set as a rule stage of the
pipeline. A fitted model also loads in a notebook: RegexMatcherInternalModel / ContextualParserModel /
TextMatcherInternalModel.load("models/rule_based/<name>/model").

params: rule_set {name, label, type, rules | config + options | phrases + case_sensitive}, text (optional: a note to
        try it on instead of the example)
"""
from __future__ import annotations

import time

from server.rules import mark_built
from steps.common import EXAMPLE_NOTE, load_job, rule_approach, save_json, start_spark

job, P, cfg = load_job()
rs = P["rule_set"]
text = str(P.get("text") or EXAMPLE_NOTE)

spark = start_spark(cfg)
from pyspark.ml import Pipeline  # noqa: E402
from sparknlp.base import DocumentAssembler  # noqa: E402
from sparknlp.annotator import Tokenizer  # noqa: E402

t0 = time.time()
annotator, rdir = rule_approach(cfg, rs, "entities", "document", "document", "token")
model = Pipeline(stages=[DocumentAssembler().setInputCol("text").setOutputCol("document"),
                         Tokenizer().setInputCols(["document"]).setOutputCol("token"), annotator]) \
    .fit(spark.createDataFrame([[""]]).toDF("text"))
fitted = model.stages[-1]
if not rs.get("model"):                                      # an uploaded model is already there
    fitted.write().overwrite().save(str(rdir / "model"))
    mark_built(rdir, rs)
print(f"saved {type(fitted).__name__} -> {rdir / 'model'} ({time.time() - t0:.0f} s)", flush=True)

row = model.transform(spark.createDataFrame([[text]]).toDF("text")).select("entities").collect()[0]
chunks = [{"chunk": a.result, "entity": a.metadata.get("entity") or a.metadata.get("field") or rs["label"],
           "begin": a.begin, "end": a.end, "source": rs["name"]} for a in row.entities]
masked, pos = [], 0
for c in sorted(chunks, key=lambda c: c["begin"]):
    if c["begin"] < pos:
        continue
    masked += [text[pos:c["begin"]], f"<{c['entity']}>"]
    pos = c["end"] + 1
masked.append(text[pos:])
save_json(job / "example.json", {"text": text, "masked": "".join(masked), "chunks": chunks})
print("example note: " + (", ".join(f"{c['entity']} {c['chunk']}" for c in chunks) or "no chunks"), flush=True)
print(f"\n[rule_based] {rs['name']}: {rs['type']} · label {rs['label']} · {len(chunks)} chunk(s) on the example note\n\nDONE",
      flush=True)
