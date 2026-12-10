"""Favourite jobs and deleting jobs. A job's folder (runs/<job>/) holds its log, its report and its working files; what a job
made (models, pipelines, data, predictions) is in models/ and data/ and is never touched here."""
from __future__ import annotations

import json
import os
import shutil
from pathlib import Path

from deidflow import jobs as J

from . import flows as F
from . import jobinfo as JI
from . import pipelines as PL


def pin(cfg: dict, name: str, on: bool) -> dict:
    """a favourite: listed first, and not deleted while it is one (an empty file `pinned` in its folder)"""
    f = JI.job_dir(cfg, name) / "pinned"
    f.touch() if on else f.unlink(missing_ok=True)
    return {"name": name, "pinned": on}


def _info(job: Path) -> dict:
    try:
        return J.info(job)
    except (OSError, ValueError):                            # a half-written job: it can be deleted too
        return {}


def check(cfg: dict, names: list[str]) -> list[dict]:
    """what deleting these jobs together does: [{name, label, step, size, problem (why it can't be deleted, or None), report, flows:
    [{flow, box, again}]}]; flows: boxes that show this job; again: the box has no other job left, so Run flow runs it again"""
    names = list(dict.fromkeys(names))
    jobs = {n: JI.job_dir(cfg, n) for n in names}
    queue = [j.name for j in J.all_jobs(cfg, "build_many")[:50] if J.status(j) == "running"]
    out = {}
    for n, job in jobs.items():
        i = _info(job)
        step = i.get("step") or n.split("_", 1)[-1]
        fl = ((i.get("params") or {}).get("_flow") or {}).get("flow")
        problem = "it is running: stop it first" if i and J.status(job) == "running" else \
            "it is a favourite: remove its star first" if (job / "pinned").exists() else \
            f"the flow {fl} is running" if fl and F.exists(fl) and F.runner(cfg, fl) else \
            f"it is part of {queue[-1]}, which is running" if step == PL.STEP and any(q < n for q in queue) else None
        size = sum(f.lstat().st_size for f in job.rglob("*") if not f.is_dir() or f.is_symlink())
        out[n] = {"name": n, "label": i.get("label") or "", "step": step, "size": size, "problem": problem, "flows": [],
                  "report": "evaluation report" if (job / "eval").is_dir() else "PHI leak check results" if step == "audit" else None}
    gone, runs = {n for n in names if not out[n]["problem"]}, Path(cfg["runs_dir"])
    for fl in F.names() if gone else []:
        try:
            boxes, state = {b["id"]: b.get("name") or b["id"] for b in F.load(fl)["nodes"]}, F.load_state(fl)
        except (OSError, ValueError, KeyError):
            continue
        for nid, js in state.items():
            js = [j for j in js if (runs / j / "job.json").exists()]
            if nid in boxes and js and js[-1] in gone:
                out[js[-1]]["flows"].append({"flow": fl, "box": boxes[nid], "again": not set(js) - gone})
    return list(out.values())


def _keep_example(cfg: dict, job: Path) -> None:
    """a custom pipeline built before its custom.json kept the example text: only its build job has it (pipelines.get)"""
    i = _info(job)
    name = (i.get("params") or {}).get("output")
    f = PL.built_dir(cfg, name) / "custom.json" if i.get("step") == PL.STEP and name else None
    if not f or not f.exists():
        return
    d = json.loads(f.read_text())
    if "example" in d:
        return
    d["example"], t = PL.get(cfg, name)["example"], f.stat()
    tmp = f.with_suffix(".tmp")
    tmp.write_text(json.dumps(d, indent=1, ensure_ascii=False))
    os.utime(tmp, (t.st_atime, t.st_mtime))                  # its time is the build's
    tmp.replace(f)


def delete(cfg: dict, names: list[str]) -> dict:
    """all of them, or none when one of them can't be deleted"""
    items = check(cfg, names)
    bad = [x for x in items if x["problem"]]
    if bad:
        raise ValueError("nothing was deleted: " + "; ".join(f"{x['name']}: {x['problem']}" for x in bad[:5]))
    for x in items:
        job = JI.job_dir(cfg, x["name"])                     # only a job folder right inside runs/
        _keep_example(cfg, job)
        trash = job.with_name(f".deleted_{job.name}")        # out of every list at once, then its files
        job.rename(trash)
        shutil.rmtree(trash)
        JI.forget(job)
    return {"deleted": [x["name"] for x in items], "size": sum(x["size"] for x in items)}
