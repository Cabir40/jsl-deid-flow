"""Data splitter: one input (notes, a CoNLL or a pre-annotation) -> its job params"""
from __future__ import annotations

import re

NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,19}$")
OLD = ("train", "test", "dev")                           # the names of a train / test (/ dev) split: <out>_train, ...


def parts_of(P: dict) -> list[dict]:
    """the parts [{name, pct}] of a splitter's settings; older ones have test % and dev % (train: the rest)"""
    if P.get("parts"):
        return [{"name": str(x.get("name") or "").strip(), "pct": x.get("pct")} for x in P["parts"]]
    test, dev = float(P.get("test_pct") or 20), float(P.get("dev_pct") or 0)
    return [{"name": "train", "pct": round(100 - test - dev, 6)}, {"name": "test", "pct": test}] + ([{"name": "dev", "pct": dev}] if dev else [])


def split_outputs(out: str, parts: list[dict]) -> dict[str, str]:
    """a Data splitter's output names (same rule as web/src/stages.ts splitOutputs): <out>_train / _test / _dev, any other
    part <out>_part_<name>"""
    return {x["name"]: f"{out}_{x['name']}" if x["name"] in OLD else f"{out}_part_{x['name']}" for x in parts}


def check(parts: list[dict]) -> list[dict]:
    """-> the parts with numbers; ValueError: what is wrong with them"""
    if not 2 <= len(parts) <= 20:
        raise ValueError("parts: 2 to 20 parts")
    out, seen = [], set()
    for x in parts:
        n = x["name"]
        if not NAME.match(n):
            raise ValueError(f"part name {n!r}: letters, digits, _ and - (up to 20), starting with a letter or digit")
        if n.lower() in seen:
            raise ValueError(f"part name {n}: twice")
        seen.add(n.lower())
        try:
            pct = float(x["pct"])
        except (TypeError, ValueError):
            raise ValueError(f"part {n}: its % must be a number")
        if not 0 < pct < 100:
            raise ValueError(f"part {n}: its % must be above 0 and below 100")
        out.append({"name": n, "pct": pct})
    tot = sum(x["pct"] for x in out)
    if abs(tot - 100) > 0.01:
        raise ValueError(f"parts: they add up to {tot:g}%, not 100%")
    return out


def build(cfg: dict, inputs: dict, P: dict, out: str, spec: dict) -> tuple[dict, str]:
    a = inputs["data"][0]
    out = out or a["ref"]                                # save as left empty: the input's name -> <input>_part_A, <input>_train ... (as the Flow names it)
    if not a.get("path"):
        raise ValueError(f"{a['ref']}: no file for this {a['kind']}")
    parts = check(parts_of(P))
    strat = str(P.get("stratify") or "").strip()
    if strat and a["kind"] == "conll":
        raise ValueError("stratify: a CoNLL has no columns: leave it empty")
    sp = {"input": {"name": a["ref"], "kind": a["kind"], "path": a["path"]}, "parts": parts,
          "stratify": strat or None, "seed": int(P.get("seed") or (cfg["data"].get("split") or {}).get("random_state") or 42),
          "outputs": split_outputs(out, parts), "output": out}
    if P.get("existing") == "replace":
        sp["existing"] = "replace"
    shares = " · ".join(f"{x['name']} {x['pct']:g}%" for x in parts)
    return sp, f"split {a['ref']}: {shares}" + (f" · stratified by {strat}" if strat else "")
