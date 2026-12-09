"""Run a flow: every stage that isn't done, one after another, in flow order (a stage after the stages that make its
inputs). Each stage runs as its own job (so it shows in the jobs list with its log, and a stopped pre-annotation
resumes at its first missing batch). Stopping this job stops the stage that is running.

params: flow (name of flows/<name>.yaml)
"""
from __future__ import annotations

import signal
import sys
import time
from pathlib import Path

from steps.common import load_job

job, P, cfg = load_job()
from deidflow import jobs as J  # noqa: E402
from server import flows as F  # noqa: E402

name = P["flow"]
current = None


def on_stop(*_):
    if current is not None and J.status(current) == "running":
        print(f"[flow] stopping {current.name}", flush=True)
        J.stop(current)
    sys.exit(143)


signal.signal(signal.SIGTERM, on_stop)
print(f"flow {name}: started", flush=True)
ran = 0
while True:
    flow, state = F.load(name), F.load_state(name)
    derived = F.derive(cfg, flow, state)
    todo = F.plan(flow, derived)
    if not todo:
        print(f"[flow] done: {ran} stage{'s' if ran != 1 else ''} run, nothing left", flush=True)
        break
    nxt = todo[0]
    if nxt["status"] == "run":                       # started by hand: wait for it
        jn = derived[nxt["node"]]["job"]
        current = Path(cfg["runs_dir"]) / jn
        print(f"[flow] waiting for {nxt['name']} ({jn}), already running", flush=True)
    elif nxt["status"] == "new":
        print(f"[flow] stopped at {nxt['name']}: " + "; ".join(derived[nxt['node']].get("missing") or []), flush=True)
        sys.exit(1)
    else:
        try:
            current = F.run_stage(cfg, name, nxt["node"])
        except ValueError as e:
            print(f"[flow] cannot start {nxt['name']}: {e}", flush=True)
            sys.exit(1)
        ran += 1
        print(f"[flow] {nxt['action']} {nxt['name']} -> job {current.name}", flush=True)
    t0 = time.time()
    while J.status(current) == "running":
        time.sleep(5)
    st = J.status(current)
    print(f"[flow] {nxt['name']}: {st} after {(time.time() - t0) / 60:.1f} min", flush=True)
    if st != "done":
        print(f"[flow] stopped: {nxt['name']} did not finish ({st}); see job {current.name}", flush=True)
        sys.exit(1)
    current = None
print("\nDONE")
