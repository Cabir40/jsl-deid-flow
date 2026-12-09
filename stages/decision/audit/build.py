"""PHI leak check: CoNLLs / pre-annotations -> its job params"""
from __future__ import annotations


def build(cfg: dict, inputs: dict, P: dict, out: str, spec: dict) -> tuple[dict, str]:
    guard = inputs.get("guard") or []
    if not guard and not cfg["models"].get("guard"):
        raise ValueError("no guard model yet: connect a DecisionModel (Pretrained models), or upload one")
    ds = [{"name": a["ref"], "kind": "conll" if a["kind"] == "conll" else "preannotation", "path": a["path"]}
          for a in inputs["datasets"]]
    sp = {"datasets": ds, "size": int(P.get("size") or 1200), "overlap": int(P.get("overlap") or 200),
          "threshold": float(P.get("threshold") or 0.5), "sample_n": int(P.get("sample_n") or 0) or None,
          "threads": int(P.get("threads") or 0), "workers": int(P.get("workers") or 0)}
    if guard:
        sp["guard"] = {"name": guard[0]["ref"], "path": guard[0]["path"]}
    return sp, "audit " + ", ".join(d["name"] for d in ds) + (f" · guard {guard[0]['ref']}" if guard else "")
