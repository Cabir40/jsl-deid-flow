"""A De-identification run or try (runs in a De-identification environment's Python, steps/deid_env.py): writes the job's
config.json and runs steps/deidtools/deid_job.py, the same standalone script a downloaded bundle runs.
params: server/deidsetup.run_params (+ env; preview: n rows of one table, before / after -> the job's preview.json)."""
from __future__ import annotations

import json

from steps.common import load_job

job, P, cfg = load_job()
from server import deidsetup as D  # noqa: E402

cfg["license"] = D.env(P["env"]).get("license") or cfg["license"]          # the licence the environment was built with
conf, _files = D.job_config(cfg, P, job)
(job / "config.json").write_text(json.dumps(conf, indent=1))
from steps.deidtools import deid_job  # noqa: E402

args = ["--config", str(job / "config.json")]
if P.get("preview"):
    args += ["--tables", P["tables"][0], "--preview", str(P["preview"]), "--preview-out", str(job / "preview.json")]
report = deid_job.main(args)
if report:
    import csv
    with open(job / "report.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(report[0]))
        w.writeheader(); w.writerows(report)
r = deid_job  # noqa: F841
print(f"[deid_run] {'preview ' + P['tables'][0] if P.get('preview') else (str(len(report or [])) + ' table(s) done')}\nDONE", flush=True)
