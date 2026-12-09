"""Merge CoNLLs: CoNLLs / pre-annotations -> the job's params"""
from __future__ import annotations


def build(cfg: dict, inputs: dict, P: dict, out: str, spec: dict) -> tuple[dict, str]:
    if not out:
        raise ValueError("save as: a name is needed")
    data = inputs["data"]
    for a in data:
        if not a.get("path"):
            raise ValueError(f"{a['ref']}: no file for this {a['kind']}")
    sp = {"inputs": [{"name": a["ref"], "kind": a["kind"], "path": a["path"]} for a in data],
          "dedupe": str(P.get("dedupe", "yes")) == "yes", "output": out}
    return sp, f"merge {', '.join(a['ref'] for a in data)} -> {out}"
