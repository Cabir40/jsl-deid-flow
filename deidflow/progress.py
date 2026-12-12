"""Read a job's log for the UIs: progress (bar + text), training metrics (loss, eval F1), a one-line result, and the
error line of a failed job. Pure functions on the log text, so any UI can use them."""
from __future__ import annotations

import re

TQDM = re.compile(r"^\s*\d+%\|[^|]*\|\s*(\d+)/(\d+) \[([\d:]+)<([\d:?]+)")
FLOW_STAGE = re.compile(r"^\[flow\] (.*)$")
FETCH = re.compile(r"^\[fetch\] ([\d.]+) (GB|MB)(?: / ([\d.]+) (GB|MB))? \| file (\d+)/(\d+)")
FETCH_DONE = re.compile(r"^\[fetch\] (\S+ '[^']+' -> .*|linked .*)$")
FETCH_WARN = re.compile(r"^\[fetch\] WARNING: (.*)$")
NB_CELL = re.compile(r"^\[notebook\] cell (\d+)/(\d+) · (.*)$")
NB_END = re.compile(r"^\[notebook\] (done|failed|stopped)(?:: (.*))?$")
ERROR = re.compile(r"(Error|Exception|Traceback|Killed|OutOfMemory|failed)")


def log_lines(text: str) -> list[str]:
    return text.replace("\r", "\n").splitlines()


def step_result(step: str | None, L: list[str]) -> str | None:
    """the text of the job's last "[<step>] ..." line (its result line)"""
    if not step:
        return None
    m = _last(re.compile(r"^\[" + re.escape(step) + r"\] (.*)$"), L)
    return m.group(1) if m else None


def _last(rx, lines):
    for line in reversed(lines):
        m = rx.search(line)
        if m:
            return m
    return None


def parse(step: str, text: str, params: dict | None = None) -> dict:
    """-> {progress: {done, total, pct, text} | None, metrics: {...} | None, result: str | None, error: str | None}"""
    L = log_lines(text)
    out = {"progress": None, "metrics": None, "result": None, "error": None}

    import stages as REG                             # a stage's own parser: stages/<category>/<stage>/progress.py
    mod = REG.progress_module(step) if step not in ("fetch", "notebook", "flow_run", "update_libs", "build_many", "pipeline_try", "pipeline_notebook", "deid_env", "deid_run", "deid_bundle") else None
    if mod is not None:
        mod.parse(L, params, out)

    if step == "fetch":
        m = _last(FETCH, L)
        if m:
            unit = {"GB": 2**30, "MB": 2**20}
            done = float(m.group(1)) * unit[m.group(2)]
            total = float(m.group(3)) * unit[m.group(4)] if m.group(3) else 0
            text_ = f"{m.group(1)} {m.group(2)}" + (f" / {m.group(3)} {m.group(4)}" if total else "") + f" · file {m.group(5)}/{m.group(6)}"
            out["progress"] = {"done": int(done), "total": int(total or done or 1), "pct": done / total if total else 0.0, "text": text_}
        d, w = _last(FETCH_DONE, L), _last(FETCH_WARN, L)
        if d:
            out["result"] = d.group(1)[:160]
        if w:
            out["result"] = (out["result"] or "") + " · ⚠ " + w.group(1)

    elif step == "notebook":
        c, e = _last(NB_CELL, L), _last(NB_END, L)
        if c:
            a, b = int(c.group(1)), int(c.group(2))
            done = b if e and e.group(1) == "done" else a - 1
            out["progress"] = {"done": done, "total": b, "pct": done / max(1, b), "text": f"cell {a}/{b} · {c.group(3)}"}
        if e:
            out["result"] = e.group(2) or e.group(1)

    elif step == "update_libs":
        m = _last(re.compile(r"^\[progress\] (\d)/(\d) (.*)$"), L)
        out["result"] = step_result(step, L)
        if m:
            a, b = int(m.group(1)), int(m.group(2))
            done = b if out["result"] else a - 1
            out["progress"] = {"done": done, "total": b, "pct": done / b, "text": f"{a}/{b} · {m.group(3)}"}

    elif step in ("deid_env", "deid_run", "deid_bundle"):          # the De-identification page's jobs: [progress] k/n text, then [<step>] result
        m = _last(re.compile(r"^\[progress\] (\d+)/(\d+) (.*)$"), L)
        out["result"] = step_result(step, L)
        if m:
            a, b = int(m.group(1)), int(m.group(2))
            done = b if out["result"] else a - 1
            out["progress"] = {"done": done, "total": b, "pct": done / max(1, b), "text": f"{a}/{b} · {m.group(3)}"}

    elif step == "build_many":
        m, names = _last(re.compile(r"^\[build_many\] (\d+)/(\d+) · (.*)$"), L), (params or {}).get("pipelines") or []
        out["result"] = step_result(step, L)
        if m:
            done = len(names) if " built" in (out["result"] or "") else int(m.group(1)) - 1
            out["progress"] = {"done": done, "total": len(names), "pct": done / max(1, len(names)), "text": out["result"]}

    elif step == "pipeline_notebook":
        m = _last(re.compile(r"^cell (\d+)/(\d+)$"), L)
        out["result"] = step_result(step, L)
        if m:
            a, b = int(m.group(1)), int(m.group(2))
            done = b if out["result"] else a - 1
            out["progress"] = {"done": done, "total": b, "pct": done / b, "text": f"cell {a}/{b}"}

    elif step == "flow_run":
        st = _last(FLOW_STAGE, L)
        if st:
            out["result"] = st.group(1)

    elif mod is None:                                # a stage without progress.py: its last "[<step>] ..." line
        r = step_result(step, L)
        if r:
            out["result"] = r

    err = next((line.strip() for line in reversed(L) if ERROR.search(line) and "WARN" not in line), None)
    out["error"] = err[:300] if err else None
    return out
