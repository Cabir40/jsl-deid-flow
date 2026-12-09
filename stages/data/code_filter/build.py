"""Code filter: a pre-annotation or a CoNLL -> its job params"""
from __future__ import annotations


def build(cfg: dict, inputs: dict, P: dict, out: str, spec: dict) -> tuple[dict, str]:
    if not out:
        raise ValueError("save as: a name is needed")
    a = inputs["data"][0]
    sp = {"input": {"name": a["ref"], "kind": a["kind"], "path": a["path"]}, "dedupe": str(P.get("dedupe", "yes")) == "yes",
          "sample_n": int(P.get("sample_n") or 0) or None, "output": out}
    return sp, f"code filter {a['ref']} -> {out}"
