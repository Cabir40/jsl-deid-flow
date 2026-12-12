"""Deleting what the app made (Data & models): a data file or a model folder in the app home's models/ or data/ layout
folders. Imported items are removed from the library instead (library.remove); config.yaml entries are never touched."""
from __future__ import annotations

import json
import shutil
from pathlib import Path

from deidflow import config as C
from deidflow import jobs as J

from . import library as LB
from . import rename as RN

KINDS = ("notes", "conll", "preannotation", "alab", "pipeline", "bert", "ner", "guard", "phi_guard")
ELSEWHERE = {"rule_based": "a rule-based model: delete it on its rule page (Contextual parser / Regex matcher / Text matcher)",
             "base_pipeline": "a JSL pretrained pipeline: it downloads again on its next use"}


def _path(cfg: dict, kind: str, ref: str) -> Path:
    """the item's file or folder, only right inside its layout folder"""
    if kind not in KINDS:
        raise ValueError(ELSEWHERE.get(kind, f"a {kind} cannot be deleted here"))
    p = C.app_outputs(cfg, kind).get(ref)
    root = C.place(cfg, kind, make=False).resolve()
    if p is None or Path(p).parent.resolve() != root:
        raise FileNotFoundError(f"{kind} {ref}: not in {root}")
    if Path(p).is_symlink() or Path(p).resolve().parent != root:
        raise ValueError(f"{ref} is a link to {Path(p).resolve()}: the app does not delete what it points to; remove the link by hand")
    return Path(p)


def _size(p: Path) -> int:
    return p.lstat().st_size if not p.is_dir() else sum(f.lstat().st_size for f in p.rglob("*") if not f.is_dir() or f.is_symlink())


def check(cfg: dict, kind: str, ref: str) -> dict:
    """{kind, ref, path, size, problem (why not), flows: [{flow, made_by}], pipelines (built with this ModernBERT model)}"""
    p = _path(cfg, kind, ref)
    problem = None
    if LB.get(kind, ref):
        problem = "it is an imported item: use Remove"
    elif kind == "pipeline" and (p / "custom.json").exists():
        problem = "a custom pipeline: delete it on the Custom Pipeline page (its definition goes with it)"
    for job in J.all_jobs(cfg)[:300]:
        if problem:
            break
        if J.status(job) == "running":
            s = json.dumps(J.info(job).get("params") or {})
            if f'"{ref}"' in s or str(p) in s or f"{ref}.parquet" in s or f"/{ref}." in s:
                problem = f"job {job.name} is running with it: wait for it, or stop it"
    flows = [{"flow": u["flow"], "made_by": [m.get("name") or m["id"] for m in u["makers"]]} for u in RN._flows_using(kind, ref, "app")]
    pipes = []
    if kind == "bert":
        mine = p.resolve()
        for name, pp in {**C.named(cfg, "models", "pipelines"), **C.app_outputs(cfg, "pipeline")}.items():
            try:
                if any(s.get("model_dir") and (Path(s["model_dir"]).resolve() == mine or mine in Path(s["model_dir"]).resolve().parents)
                       for s in LB.bert_stage_paths(Path(pp))):
                    pipes.append(name)
            except Exception:                                # noqa: BLE001  (a pipeline that can't be read: not this one's)
                continue
    return {"kind": kind, "ref": ref, "path": str(p), "size": _size(p), "problem": problem, "flows": flows, "pipelines": sorted(pipes)}


def delete(cfg: dict, kind: str, ref: str) -> dict:
    c = check(cfg, kind, ref)
    if c["problem"]:
        raise ValueError(c["problem"])
    p = _path(cfg, kind, ref)
    trash = p.with_name(f".deleted_{p.name}")             # out of every list at once, then its files
    p.rename(trash)
    shutil.rmtree(trash) if trash.is_dir() and not trash.is_symlink() else trash.unlink()
    return {"deleted": ref, "kind": kind, "size": c["size"]}
