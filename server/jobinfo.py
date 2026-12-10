"""Job summaries for the API: status, progress, result, resources and log, read from runs/<job>/."""
from __future__ import annotations

import csv
import json
import time
from pathlib import Path

from deidflow import jobs as J
from deidflow import progress as PG

_cache: dict[str, tuple] = {}          # job dir -> (log mtime, log size, parsed)


def job_dir(cfg: dict, name: str) -> Path:
    """a job folder by name, only inside runs_dir"""
    runs = Path(cfg["runs_dir"]).resolve()
    p = (runs / name).resolve()
    if p.parent != runs or not (p / "job.json").exists():
        raise FileNotFoundError(name)
    return p


def _parsed(job: Path, info: dict) -> dict:
    log = job / "log.txt"
    if not log.exists():
        return PG.parse(info["step"], "", info.get("params"))
    st = log.stat()
    key = str(job)
    hit = _cache.get(key)
    if hit and hit[0] == st.st_mtime and hit[1] == st.st_size:
        return hit[2]
    parsed = PG.parse(info["step"], log.read_text(errors="replace"), info.get("params"))
    _cache[key] = (st.st_mtime, st.st_size, parsed)
    return parsed


def audit_rows(job: Path) -> list[dict]:
    p = job / "summary.csv"
    if not p.exists():
        return []
    with open(p) as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        for k, v in list(r.items()):
            try:
                r[k] = float(v) if "." in v or "e" in v.lower() else int(v)
            except (ValueError, AttributeError):
                pass
    return rows


def resources(job: Path, max_points: int = 240) -> list[dict]:
    p = job / "resources.csv"
    if not p.exists():
        return []
    with open(p) as f:
        rows = [{k: float(v) for k, v in r.items() if v not in ("", None)} for r in csv.DictReader(f)]
    if len(rows) > max_points:
        step = len(rows) / max_points
        rows = [rows[int(i * step)] for i in range(max_points - 1)] + [rows[-1]]
    return rows


def summary(cfg: dict, job: Path, deep: bool = False, lines: int = 200) -> dict:
    info = J.info(job)
    st = J.status(job)
    p = _parsed(job, info)
    d = {"name": job.name, "step": info["step"], "label": info.get("label", ""), "params": info.get("params", {}),
         "status": st, "started": info.get("started"), "duration": J.duration(job),
         "progress": p["progress"], "result": p["result"], "error": p["error"] if st == "failed" else None,
         "flow": (info.get("params") or {}).get("_flow"), "pinned": (job / "pinned").exists()}
    if info["step"] == "audit":
        rows = audit_rows(job)
        if rows:
            d["result"] = "flagged " + " / ".join(f"{r.get('flagged_notes_%')}%" for r in rows)
        if deep:
            d["audit"] = rows
    if st == "done" and info["step"] == "prediction" and d["progress"]:
        d["progress"] = {**d["progress"], "done": d["progress"]["total"], "pct": 1.0,
                         "text": f"batch {d['progress']['total']}/{d['progress']['total']}"}
    if deep:
        d["metrics"] = p["metrics"]
        d["log"] = J.tail(job, lines)
        d["resources"] = resources(job)
        ex = job / "example.json"
        if ex.exists():
            d["example"] = json.loads(ex.read_text())
        if st == "running":
            d["now"] = time.time()
    return d


def forget(job: Path) -> None:
    """a deleted job"""
    _cache.pop(str(job), None)


def all_summaries(cfg: dict, step: str | None = None, limit: int = 200) -> list[dict]:
    """the newest jobs, and every older favourite"""
    out, jobs = [], J.all_jobs(cfg, step)
    for job in jobs[:limit] + [j for j in jobs[limit:] if (j / "pinned").exists()]:
        try:
            out.append(summary(cfg, job))
        except Exception as e:                      # noqa: BLE001  (a half-written job folder)
            out.append({"name": job.name, "step": job.name.split("_", 1)[-1], "status": "failed", "label": "",
                        "params": {}, "started": None, "duration": 0, "progress": None, "result": None,
                        "error": f"unreadable job: {e}", "pinned": (job / "pinned").exists()})
    return out
