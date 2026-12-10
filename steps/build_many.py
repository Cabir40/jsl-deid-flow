"""Build several custom pipelines, one after another (two Spark builds at once can need more memory than the machine has). Each
one is its own job; one that fails does not stop the others. Stopping this job stops the build that is running.

params: pipelines [names] (server/pipelines.py)
"""
from __future__ import annotations

import signal
import sys
import time

from steps.common import load_job

job, P, cfg = load_job()
from deidflow import jobs as J  # noqa: E402
from server import pipelines as PL  # noqa: E402

current, names = None, P["pipelines"]


def on_stop(*_):
    if current is not None and J.status(current) == "running":
        J.stop(current)
    sys.exit(143)


signal.signal(signal.SIGTERM, on_stop)
failed = []
for i, name in enumerate(names, 1):
    print(f"[build_many] {i}/{len(names)} · {name}", flush=True)
    try:
        current = PL.start(cfg, name, queued=True)
    except (ValueError, FileNotFoundError) as e:
        print(f"{name}: not built: {e}", flush=True)
        failed.append(name)
        continue
    while J.status(current) == "running":
        time.sleep(2)
    print(f"{name}: {J.status(current)} (job {current.name})", flush=True)
    if J.status(current) != "done":
        failed.append(name)
    current = None
print(f"\n[build_many] {len(names) - len(failed)} of {len(names)} built" + (f" · failed: {', '.join(failed)}" if failed else ""), flush=True)
if failed:
    raise SystemExit(f"Error: not built: {', '.join(failed)} (see their own jobs)")
print("DONE")
