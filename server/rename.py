"""Rename a data file or model the app holds: its file / folder in the app home, its library entry, every flow box that
uses it (and the "save as" of the stage that makes it), and the pipelines whose ModernBERT stage uses a renamed model
(relinked to the new folder). A dry run returns the same plan without changing anything.

Not renamed here: config.yaml entries (rename them on the Config page), JSL pretrained pipelines, and the
outputs of a Prediction stage (they are named after its "save as"). Files linked from outside the app home keep their
place (only the library entry is renamed). Jobs that ran before keep the old paths in their job.json; notebooks made
before the rename refer to the old name (make them again).
"""
from __future__ import annotations

import json
import os
from pathlib import Path

from deidflow import config as C
from deidflow import jobs as J
from stages.pipeline.custom_pipeline.build import rename_model

from . import flows as F
from . import library as LB
from . import stages as S

RENAMABLE = ("notes", "conll", "preannotation", "pipeline", "bert", "ner", "guard", "phi_guard", "rule_based")


def _top(cfg: dict, kind: str, p: str | Path | None) -> Path | None:
    """the entry right under the kind's layout folder that holds p (a file or a folder), else None"""
    if not p:
        return None
    root = C.place(cfg, kind, make=False).resolve()
    p = Path(p).resolve()
    if root not in p.parents:
        return None
    return root / p.relative_to(root).parts[0]


def _renamed_top(top: Path, old: str, new: str) -> Path | None:
    """top named after the old name (old, old.csv, old.parquet, ...) -> the same with the new name"""
    if top.name == old:
        return top.with_name(new)
    if top.name.startswith(old + "."):
        return top.with_name(new + top.name[len(old):])
    return None


def _swap(path: str, a: Path, b: Path) -> str:
    p = Path(path)
    p = (C.HOME / p) if not p.is_absolute() else p
    try:
        return str(b / p.resolve().relative_to(a))
    except ValueError:
        return path


def _flows_using(kind: str, ref: str, source: str) -> list[dict]:
    """[{flow, nodes: [data node ids], makers: [stage nodes that make it], users: [stage nodes it feeds]}]"""
    out = []
    for fl in F.names():
        try:
            f = F.load(fl)
        except Exception:                                    # noqa: BLE001
            continue
        by = {n["id"]: n for n in f["nodes"]}
        ids = [n["id"] for n in f["nodes"] if n.get("type") == "data" and n.get("kind") == kind
               and n.get("ref") == ref and (n.get("source") or "config") == source]
        if not ids:
            continue
        makers = [by[e["from"]] for e in f["edges"] if e["to"] in ids and by.get(e["from"], {}).get("type") == "stage"]
        users = [by[e["to"]] for e in f["edges"] if e["from"] in ids and by.get(e["to"], {}).get("type") == "stage"]
        out.append({"flow": fl, "f": f, "nodes": ids, "makers": makers, "users": users})
    return out


def rename(cfg: dict, kind: str, ref: str, source: str, new: str, dry: bool = False) -> dict:
    new, source = str(new or "").strip(), source or "config"
    if kind not in RENAMABLE:
        raise ValueError({"base_pipeline": "a JSL pretrained pipeline keeps its name", "pretrained": "a pretrained model keeps its name",
                          }.get(kind, f"a {kind} cannot be renamed"))
    if not LB.NAME_RE.match(new):
        raise ValueError("new name: letters, digits, _ . - only (up to 80)")
    if new == ref:
        raise ValueError("that is its name already")
    art = S.artifact(cfg, kind, ref, source)
    origin = art.get("origin") or ("app" if source == "app" else "config")
    if source == "config" and origin != "library":
        raise ValueError(f"{ref} is an entry of config.yaml: rename it there (Config page)")
    uses = _flows_using(kind, ref, source)
    for u in uses:
        for st in u["makers"]:
            if st.get("stage") in ("prediction", "split_data"):
                out = (st.get("params") or {}).get("output")
                raise ValueError(f"{ref} is made by {st['name']} (flow {u['flow']}): its outputs are named after its "
                                 f"save as ({out!r} -> {out}_train / {out}_part_A ...); change that instead")
    LB.check_new(cfg, kind, new)

    move, lib = None, None                               # (from, to) on disk; the library entry
    if origin == "library":
        lib = LB.get(kind, ref)
        top = _top(cfg, kind, (C.HOME / lib["path"]) if lib.get("path") and not Path(lib["path"]).is_absolute() else lib.get("path"))
        nt = _renamed_top(top, ref, new) if top else None
        if top and nt:
            move = (top, nt)
    elif art.get("exists") or (art.get("path") and Path(art["path"]).exists()):
        top = _top(cfg, kind, art["path"])
        nt = _renamed_top(top, ref, new) if top else None
        if not top or not nt:
            raise ValueError(f"{ref}: its files are not a file or folder named after it in {C.place(cfg, kind, make=False)}")
        move = (top, nt)
    if move and move[1].exists():
        raise ValueError(f"{move[1]} exists already")

    for job in J.all_jobs(cfg)[:300]:                       # never under a running job
        try:
            text = json.dumps(J.info(job).get("params") or {}) if J.status(job) == "running" else ""
        except (OSError, ValueError, KeyError):
            continue
        if text and ((move and str(move[0]) in text) or f'"{ref}"' in text):
            raise ValueError(f"job {job.name} is running with {ref}: rename it when the job is done")
    relink = []                                          # pipelines whose ModernBERT stage reads this model
    if kind == "bert" and move:
        pipes = {**C.app_outputs(cfg, "pipeline"), **C.named(cfg, "models", "pipelines")}
        for pname, pdir in pipes.items():
            if not Path(pdir).is_dir() or _top(cfg, "pipeline", pdir) is None:   # only pipelines the app holds
                continue
            for s in LB.bert_stage_paths(Path(pdir)):
                md = str(s.get("model_dir") or "")
                if md and (md == str(move[0]) or md.startswith(str(move[0]) + "/")):
                    relink.append({"pipeline": pname, "path": str(pdir), "model_dir": _swap(md, move[0], move[1])})
                    break

    plan = {"kind": kind, "old": ref, "new": new, "source": source,
            "move": [str(move[0]), str(move[1])] if move else None, "library": bool(lib),
            "flows": [{"flow": u["flow"], "boxes": len(u["nodes"]), "save_as": [st["name"] for st in u["makers"]],
                       "feeds": [st["name"] for st in u["users"]]} for u in uses],
            "relink": [{"pipeline": r["pipeline"]} for r in relink]}
    if dry:
        return plan

    if move:
        os.rename(move[0], move[1])
    if lib:
        its = LB.items()
        for it in its:
            if it["kind"] == kind and it["name"] == ref:
                it["name"] = new
                if move and it.get("path"):
                    p = _swap(it["path"], move[0], move[1])
                    it["path"] = str(Path(p).relative_to(C.HOME)) if C.HOME in Path(p).parents else p
        LB._save(its)
    for r in relink:
        LB.relink_pipeline(Path(r["path"]), Path(r["model_dir"]))
    for u in uses:
        f, ids = u["f"], set(u["nodes"])
        for st in u["users"]:
            if st.get("stage") == "custom_pipeline":
                rename_model(st.get("params"), kind, ref, new)
        for n in f["nodes"]:
            if n["id"] in ids:
                n["ref"] = new
            elif n.get("type") == "stage" and any(n is st for st in u["makers"]):
                n.setdefault("params", {})["output"] = new
            elif n.get("type") == "stage" and any(n is st for st in u["users"]) and ref in ((n.get("params") or {}).get("use") or {}):
                n["params"]["use"] = {(new if k == ref else k): v for k, v in n["params"]["use"].items()}
        F.save(u["flow"], {"nodes": f["nodes"], "edges": f["edges"]})
    if kind == "rule_based":
        _rule_based(ref, new)
    from . import pipelines as PL
    PL.renamed(cfg, kind, ref, new)
    return {**plan, "done": True}


def _rule_based(old: str, new: str) -> None:
    """a renamed rule-based model: the stages that name it in their settings (without a box), and its earlier names (saved pipelines
    keep the column of the name they were built with: server/rules.py uses)"""
    from . import rules as RU
    for fl in F.names():
        try:
            f = F.load(fl)
        except Exception:                                    # noqa: BLE001
            continue
        hit = False
        for n in f["nodes"]:
            p = n.get("params") or {}
            if n.get("type") == "stage" and S.SPECS.get(n["stage"], {}).get("step") == "rule_based" and p.get("output") == old:
                p["output"], hit = new, True
            if n.get("stage") == "build_pipeline" and old in (p.get("rules") or []):
                p["rules"], hit = [new if x == old else x for x in p["rules"]], True
        if hit:
            F.save(fl, {"nodes": f["nodes"], "edges": f["edges"]})
    a = RU.rules_dir() / new / "aliases.json"
    a.write_text(json.dumps([*(json.loads(a.read_text()) if a.exists() else []), old]))
