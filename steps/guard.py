"""Guard models of the Models Hub (DecisionModel stage): models/decision/<name>/meta.json {type: hub, hub, mode}; the PHI leak check
scores its windows with them in Spark. (An uploaded guard model is a folder with code/, run by vendor/model_worker.py.)"""
from __future__ import annotations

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
    pm = Pipeline(stages=[DocumentAssembler().setInputCol("text").setOutputCol("document"), g]).fit(spark.createDataFrame([[""]]).toDF("text"))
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
