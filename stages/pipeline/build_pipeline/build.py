"""Build Pipeline: a base pipeline + (optional) a ModernBERT model + rule sets -> its job params"""
from __future__ import annotations

from deidflow import pretrained as PT


def build(cfg: dict, inputs: dict, P: dict, out: str, spec: dict) -> tuple[dict, str]:
    if not out:
        raise ValueError("save as: a name is needed")
    b = inputs["base"][0]
    base = {"kind": "jsl", "name": cfg["models"]["base_pipelines"].get(b["ref"], b["ref"])} if b["kind"] == "base_pipeline" \
        else {"kind": "saved", "name": b["ref"], "path": b["path"]}
    model = inputs.get("model") or []
    sp = {"base": base, "base_ref": b["ref"], "output": out,
          "model": {"name": model[0]["ref"], "path": model[0]["path"]} if model else None,
          "mode": P.get("mode") or "replace", "min_conf": float(P.get("min_conf") or 0.0)}
    ner = inputs.get("ner") or []                        # NER models (models/ner): merged with the pipeline's NER chunks
    if ner:
        if len({a["ref"] for a in ner}) < len(ner):
            raise ValueError("the same NER model is connected twice")
        for a in ner:
            if a["kind"] == "ner" and not a.get("path"):
                raise ValueError(f"{a['ref']}: no folder for this NER model")
        hub = cfg["models"].get("pretrained") or {}      # pretrained: name in the app -> Models Hub name
        for a in ner:
            if a["kind"] == "pretrained" and a["ref"] not in hub:
                raise ValueError(f"{a['ref']}: no such pretrained model (Data & models)")
        sp["ner"] = [{"name": a["ref"], "pretrained": PT.check(hub[a["ref"]])} if a["kind"] == "pretrained"
                     else {"name": a["ref"], "path": a["path"]} for a in ner]
        zs = next((x["pretrained"] for x in sp["ner"] if PT.needs_labels(x.get("pretrained") or "")), None)
        if zs:
            sp.update(PT.zero_shot_params(zs, P, spec))
    names = P.get("rules") or []                         # rule sets ticked on the stage page, + rule set boxes connected
    names = [x.strip() for x in (names.split(",") if isinstance(names, str) else names) if x and str(x).strip()]
    names = list(dict.fromkeys(names + [a["ref"] for a in inputs.get("rules") or []]))
    if names:                                            # rule stages: the expanded rule sets go into the job
        from server import rules as RU
        sp["rules"] = RU.for_job(names)
    return sp, f"pipeline {out}" + (f" ({b['ref']} + {model[0]['ref']})" if model else f" ({b['ref']})") \
        + (f" + NER {', '.join(a['ref'] for a in ner)}" if ner else "") \
        + (f" + rules {', '.join(names)}" if names else "")
