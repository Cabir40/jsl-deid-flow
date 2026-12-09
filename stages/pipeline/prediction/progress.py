"""Prediction's log -> progress (part, batch, time left) and the result (batches per part; mode eval: the F1s)"""
from __future__ import annotations

import re

PRE_PLAN = re.compile(r"^(\d+) batches of (\d+) -> (.+)$")
PRE_ALREADY = re.compile(r"already done: (\d+) batches")
PRE_DONE = re.compile(r"done (\d+)/(\d+) \| about ([\d.]+) h left")
PRE_PART = re.compile(r"^== (.+?): (\d+) notes$")
EVAL_RESULT = re.compile(r"^\[evaluate\] (.+?): (F1 .*)$")


def parse(L: list[str], params: dict | None, out: dict) -> None:
    parts, cur = [], None                           # one or two parts (all, or test then train), each with its batches
    for line in L:
        m = PRE_PART.match(line)
        if m:
            cur = {"part": m.group(1), "notes": int(m.group(2)), "total": None, "done": 0, "left": None}
            parts.append(cur)
            continue
        if cur is None:
            if PRE_PLAN.search(line):                # older logs: no part line
                cur = {"part": "", "notes": None, "total": None, "done": 0, "left": None}
                parts.append(cur)
            else:
                continue
        if m := PRE_PLAN.search(line):
            cur["total"] = int(m.group(1))
        elif m := PRE_ALREADY.search(line):
            cur["done"] = int(m.group(1))
        elif m := PRE_DONE.search(line):
            cur["done"], cur["left"] = int(m.group(1)), m.group(3)
    if parts and parts[-1]["total"] is not None:
        c = parts[-1]
        text_ = (f"{c['part']} · " if c["part"] else "") + f"batch {c['done']}/{c['total']}"
        if c["left"] and c["done"] < c["total"]:
            text_ += f" · about {c['left']} h left"
        pp = params or {}                            # parts: per dataset, all or test + train
        n_parts = max(1, len(pp.get("datasets") or [1])) * (2 if pp.get("split") == "test_train" else 1) \
            * max(1, len(pp.get("pipelines") or [1]))   # several pipelines: each one over each dataset
        if max(n_parts, len(parts)) > 1:
            text_ = f"part {len(parts)}/{max(n_parts, len(parts))} · " + text_
        out["progress"] = {"done": c["done"], "total": c["total"], "pct": c["done"] / max(1, c["total"]), "text": text_}
        out["result"] = " · ".join((f"{x['part']} " if x["part"] else "") + (f"{x['notes']} notes, " if x["notes"] else "")
                                   + f"{x['done']}/{x['total']} batches" for x in parts if x["total"] is not None)
    ev = [x for x in map(EVAL_RESULT.match, L) if x]       # mode eval: the scores of each finished part
    if ev:
        out["result"] = " · ".join(f"{x.group(1)} {x.group(2).split(' · ')[0]}" for x in ev)
