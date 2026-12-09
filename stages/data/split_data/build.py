"""Data splitter: one input (notes, a CoNLL or a pre-annotation) -> its job params"""
from __future__ import annotations


def split_outputs(out: str, dev: bool) -> dict[str, str]:
    """a Data splitter's output names (same rule as web/src/stages.ts splitOutputs)"""
    return {"train": f"{out}_train", "test": f"{out}_test", **({"dev": f"{out}_dev"} if dev else {})}


def build(cfg: dict, inputs: dict, P: dict, out: str, spec: dict) -> tuple[dict, str]:
    a = inputs["data"][0]
    out = out or f"{a['ref']}_split"                     # save as left empty: <input>_split (as the Flow names it)
    if not a.get("path"):
        raise ValueError(f"{a['ref']}: no file for this {a['kind']}")
    try:
        test, dev = float(P.get("test_pct") or 20), float(P.get("dev_pct") or 0)
    except (TypeError, ValueError):
        raise ValueError("test % and dev %: numbers, e.g. 20 and 10")
    if not (0 < test < 100 and 0 <= dev < 100 and test + dev < 100):
        raise ValueError("test % and dev %: test above 0, and test + dev below 100 (train is the rest)")
    strat = str(P.get("stratify") or "").strip()
    if strat and a["kind"] == "conll":
        raise ValueError("stratify: a CoNLL has no columns: leave it empty")
    sp = {"input": {"name": a["ref"], "kind": a["kind"], "path": a["path"]}, "test_pct": test, "dev_pct": dev,
          "stratify": strat or None, "seed": int(P.get("seed") or (cfg["data"].get("split") or {}).get("random_state") or 42),
          "outputs": split_outputs(out, dev > 0), "output": out}
    if P.get("existing") == "replace":
        sp["existing"] = "replace"
    shares = f"train {100 - test - dev:g}% · test {test:g}%" + (f" · dev {dev:g}%" if dev else "")
    return sp, f"split {a['ref']}: {shares}" + (f" · stratified by {strat}" if strat else "")
