"""Train ModernBERT: a base model + training (and eval) CoNLLs / pre-annotations -> its job params"""
from __future__ import annotations


def build(cfg: dict, inputs: dict, P: dict, out: str, spec: dict) -> tuple[dict, str]:
    from server import labels as LB
    if not out:
        raise ValueError("save as: a name is needed")
    for a in inputs["train"] + inputs.get("eval", []):
        if not a.get("path"):
            raise ValueError(f"{a['ref']}: no file for this {'pre-annotation' if a['kind'] == 'preannotation' else 'CoNLL'}")
    b = inputs["base"][0]
    use = P.get("use") or {}                             # {CoNLL name: '25%' | '300'}: a random part of that CoNLL

    def item(a):
        x = {"name": a["ref"], "path": a["path"], "kind": a["kind"]}   # kind preannotation: made a CoNLL by the job
        if LB.parse_use(use.get(a["ref"])):              # checked here; '', all, 100% = the whole file
            x["use"] = str(use[a["ref"]]).strip()
        return x
    sp = {"base": b["ref"], "base_path": b["path"], "train": [item(a) for a in inputs["train"]],
          "eval": [item(a) for a in inputs.get("eval", [])], "epochs": float(P.get("epochs") or 3),
          "lr": float(P.get("lr") or 2e-5), "batch": int(P.get("batch") or 16), "max_len": int(P.get("max_len") or 512),
          "seed": int(P.get("seed") or 13), "threads": int(P.get("threads") or 0) or None, "output": out}
    lm = LB.clean_map(P.get("label_map"))
    if lm:
        sp["label_map"] = lm                             # applied by the job to copies of the CoNLLs, before training
    used = [f"{x['name']} {x['use']}" for x in sp["train"] + sp["eval"] if x.get("use")]
    return sp, f"training {out}" + (f" · {len(lm)} labels mapped" if lm else "") \
        + (f" · use {', '.join(used)}" if used else "")
