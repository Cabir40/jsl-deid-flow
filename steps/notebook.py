"""Notebook job: run a flow's notebook (server/notebook.py) cell by cell in the app's Python, with nbclient and an
IPython kernel. Each cell's output goes to this job's log as it comes, and into the notebook file after each cell (the
app shows it); the notebook's earlier outputs are cleared first. Stopping the job stops the kernel (and its Spark).

params: file (a notebook in <app home>/notebooks/)
"""
from __future__ import annotations

import os
import re
import signal
import time

from steps.common import C, load_job

job, P, cfg = load_job()
try:
    import nbformat
    from nbclient import NotebookClient
    from nbclient.exceptions import CellExecutionError
except ImportError:
    raise SystemExit("Error: running a notebook needs nbclient and ipykernel in the app's Python: pip install nbclient ipykernel")

from server import notebook as NB  # noqa: E402

ANSI = re.compile(r"\x1b\[[0-9;]*m")
path = NB.path_of(P["file"])
nb = nbformat.read(path, as_version=4)
meta = nb.metadata.setdefault("deidflow", {})
code = [i for i, c in enumerate(nb.cells) if c.cell_type == "code"]
for i in code:
    nb.cells[i].outputs, nb.cells[i].execution_count = [], None
meta["run"] = {"job": job.name, "status": "running", "started": time.time()}


def save():
    tmp = path.with_name(path.name + ".tmp")
    nbformat.write(nb, tmp)
    tmp.replace(path)


class Live(NotebookClient):
    """prints the kernel's output to the job log as it comes"""

    def process_message(self, msg, cell, cell_index):
        t, c = msg["msg_type"], msg.get("content") or {}
        if t == "stream":
            print(c.get("text", ""), end="", flush=True)
        elif t == "error":
            print(ANSI.sub("", "\n".join(c.get("traceback") or [])), flush=True)
        elif t in ("execute_result", "display_data"):
            txt = (c.get("data") or {}).get("text/plain")
            if txt:
                print(txt, flush=True)
        return super().process_message(msg, cell, cell_index)


def on_stop(*_):                                         # the app's Stop: the kernel is stopped with this job
    meta["run"].update({"status": "stopped", "finished": time.time()})
    save()
    print("\n[notebook] stopped", flush=True)
    os._exit(143)


signal.signal(signal.SIGTERM, on_stop)
stages = {s["node"]: (k, s["name"]) for k, s in enumerate(meta.get("stages") or [], 1)}
print(f"notebook {path.name}: {len(code)} code cells · {len(stages)} stages · kernel python3", flush=True)
client = Live(nb, timeout=None, kernel_name="python3", allow_errors=False,
              resources={"metadata": {"path": str(path.parent)}})
status, t0 = "done", time.time()
with client.setup_kernel():
    for n, i in enumerate(code, 1):
        cell = nb.cells[i]
        dm = cell.metadata.get("deidflow") or {}
        st = stages.get(dm.get("node"))
        where = f"stage {st[0]}/{len(stages)} {st[1]}" if st else dm.get("part", "")
        print(f"\n[notebook] cell {n}/{len(code)} · {where}", flush=True)
        try:
            client.execute_cell(cell, i)
        except CellExecutionError:
            status = "failed"
        save()
        if status != "done":
            break
meta["run"].update({"status": status, "finished": time.time()})
save()
print(f"\n[notebook] {status}: {n} of {len(code)} cells in {(time.time() - t0) / 60:.1f} min -> {path}", flush=True)
if status != "done":
    raise SystemExit(f"Error: the notebook stopped at cell {n}/{len(code)} ({where}); its output is in the notebook")
