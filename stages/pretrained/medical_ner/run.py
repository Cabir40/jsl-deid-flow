"""Pretrained NER job (Medical NER, Zero-shot NER, FlashBERT): downloads a JSL Models Hub model, tries it on an example note and
makes it an NER model of the app: models/ner/<output>/meta.json (the hub name, labels, threshold; the model itself stays in the
Models Hub cache). Build Pipeline loads it from there (steps/nermodel.py).

params: hub, zs_labels [{label, description}] and zs_threshold (zero-shot models), output
"""
from __future__ import annotations

import json
import time

from steps import nermodel as NM
from steps.common import EXAMPLE_NOTE, C, load_job, start_spark

job, P, cfg = load_job()
out = C.place(cfg, "ner", P["output"])
if (out / "model").exists():
    raise SystemExit(f"Error: {P['output']} is a trained or uploaded NER model: use another name")
spark = start_spark(cfg)
t0 = time.time()
fragment, meta = NM.from_pretrained(spark, P["output"], P["hub"], P.get("zs_labels") or [], P.get("zs_threshold", 0.5))
print(f"loaded {P['hub']} ({time.time() - t0:.0f} s): {', '.join(meta['labels'])}", flush=True)
chunks = NM.try_example(spark, fragment, meta, EXAMPLE_NOTE, job)
out.mkdir(parents=True, exist_ok=True)
(out / "meta.json").write_text(json.dumps({**meta, "type": "hub", "hub": P["hub"], "zs_labels": P.get("zs_labels") or [],
                                           "zs_threshold": P.get("zs_threshold", 0.5), "facts": {"Models Hub": P["hub"]}}, indent=1))
print(f"\n[pretrained_ner] {P['output']}: {P['hub']} · {len(meta['labels'])} labels · example {len(chunks)} chunks\n\nDONE", flush=True)
