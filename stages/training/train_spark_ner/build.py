"""Train Spark NER: training (and eval) CoNLLs / pre-annotations -> the job's params"""
from __future__ import annotations


def build(cfg: dict, inputs: dict, P: dict, out: str, spec: dict) -> tuple[dict, str]:
    from server import labels as LB
    if not out:
        raise ValueError("save as: a name is needed")
    for a in inputs["train"] + inputs.get("eval", []):
        if not a.get("path"):
            raise ValueError(f"{a['ref']}: no file for this {'pre-annotation' if a['kind'] == 'preannotation' else 'CoNLL'}")
    use = P.get("use") or {}                             # {input name: '25%' | '300'}: a random part of it

    def item(a):
        x = {"name": a["ref"], "path": a["path"], "kind": a["kind"]}
        if LB.parse_use(use.get(a["ref"])):
            x["use"] = str(use[a["ref"]]).strip()
        return x
    num = lambda k, d, t=float: t(P.get(k) if P.get(k) not in (None, "") else d)   # noqa: E731
    sp = {"train": [item(a) for a in inputs["train"]], "eval": [item(a) for a in inputs.get("eval", [])],
          "epochs": num("epochs", 20, int), "lr": num("lr", 0.001), "batch": num("batch", 32, int),
          "dropout": num("dropout", 0.5), "validation_split": num("validation_split", 0.1),
          "use_best": str(P.get("use_best", "yes")) == "yes", "patience": num("patience", 5, int),
          "embeddings": str(P.get("embeddings") or "embeddings_clinical"), "seed": num("seed", 0, int), "output": out}
    if not 0 <= sp["validation_split"] < 1:
        raise ValueError("validation split: a share between 0 and 1, e.g. 0.1")
    if sp["epochs"] < 1:
        raise ValueError("epochs: at least 1")
    lm = LB.clean_map(P.get("label_map"))
    if lm:
        sp["label_map"] = lm                             # applied to copies of the CoNLLs, before training
    used = [f"{x['name']} {x['use']}" for x in sp["train"] + sp["eval"] if x.get("use")]
    return sp, f"Spark NER {out} · {sp['epochs']} epochs" + (f" · {len(lm)} labels mapped" if lm else "") \
        + (f" · use {', '.join(used)}" if used else "")
