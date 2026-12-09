"""Label checker: a CoNLL / pre-annotation -> the job's params"""
from __future__ import annotations

import re


def build(cfg: dict, inputs: dict, P: dict, out: str, spec: dict) -> tuple[dict, str]:
    from server import labels as LB
    if not out:
        raise ValueError("save as: a name is needed")
    a = inputs["data"][0]
    if not a.get("path"):
        raise ValueError(f"{a['ref']}: no file for this {a['kind']}")
    if a["kind"] == "conll" and a["source"] == "app" and a["ref"] == out:
        raise ValueError("save as: another name than the input's (the input is not changed)")
    labels = list(dict.fromkeys(x for x in re.split(r"[,\s]+", str(P.get("labels") or "")) if x))
    for x in labels:
        if not LB.LABEL_RE.match(x):
            raise ValueError(f"labels: {x!r} is not a label name")
    action = "label" if P.get("action") == "label" else "report"
    sp = {"input": {"name": a["ref"], "kind": a["kind"], "path": a["path"]}, "action": action, "labels": labels,
          "min_chars": max(1, int(P.get("min_chars") or 4)), "output": out}
    return sp, f"label checker {a['ref']} -> {out}" + (" (missed repeats labelled)" if action == "label" else " (report)")
