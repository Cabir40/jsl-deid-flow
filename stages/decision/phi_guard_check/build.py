"""PHI leak check with a PHI Guard: CoNLLs / pre-annotations + the model -> the leak check job's params (whole notes)"""
from __future__ import annotations


def build(cfg: dict, inputs: dict, P: dict, out: str, spec: dict) -> tuple[dict, str]:
    g = inputs["phi_guard"][0]
    if not g.get("path"):
        raise ValueError(f"{g['ref']}: no folder for this PHI Guard model")
    ds = [{"name": a["ref"], "kind": "conll" if a["kind"] == "conll" else "preannotation", "path": a["path"]} for a in inputs["datasets"]]
    th = P.get("threshold")
    sp = {"datasets": ds, "phi_guard": {"name": g["ref"], "path": g["path"]}, "question": "harmful" if P.get("question") == "harmful" else "leak",
          "size": 0, "overlap": 0, "threshold": float(0.5 if th in (None, "") else th), "sample_n": int(P.get("sample_n") or 0) or None,
          "threads": int(P.get("threads") or 0), "workers": int(P.get("workers") or 0)}
    if not 0 < sp["threshold"] < 1:
        raise ValueError("threshold: between 0 and 1, e.g. 0.5")
    return sp, f"PHI Guard check {', '.join(d['name'] for d in ds)} · {g['ref']}"
