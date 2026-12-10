"""DecisionModel job: downloads a PHI Guard of the JSL Models Hub, tries it on a raw and a masked sentence and makes it a PHI Guard
of the app: models/phi_guard/<output>/meta.json (steps/guard.py). Connect its box to PHI leak check · PHI Guard.

params: hub, mode (leak | harmful; None: a model with one question), output
"""
from __future__ import annotations

import csv
import json

from steps.common import C, load_job, start_spark
from steps.guard import score

job, P, cfg = load_job()
out = C.place(cfg, "phi_guard", P["output"])
if out.exists() and not (out / "meta.json").exists():
    raise SystemExit(f"Error: {P['output']} is an uploaded PHI Guard: use another name")
meta = {"type": "hub", "hub": P["hub"], "mode": P.get("mode")}
spark = start_spark(cfg)
tests = ["Patient Maria Gonzalez was seen at Lakeside General on 03/14/2025, phone (217) 555-0198.",
         "Patient <NAME> was seen at <HOSPITAL> on <DATE>, phone <PHONE>."]
ps = score(spark, meta, tests)
if any(p is None for p in ps):
    raise SystemExit(f"Error: {P['hub']} gave no score")
with open(job / "report.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["example", "P(leak)"])
    w.writerows([t, f"{p:.4f}"] for t, p in zip(tests, ps))
out.mkdir(parents=True, exist_ok=True)
(out / "meta.json").write_text(json.dumps(meta, indent=1))
print(f"\n[decision_model] {P['output']}: {P['hub']}" + (f" · {P['mode']}" if P.get("mode") else "")
      + f" · P(leak) raw {ps[0]:.3f}, masked {ps[1]:.3f}\n\nDONE", flush=True)
