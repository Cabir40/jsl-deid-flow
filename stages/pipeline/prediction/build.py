"""Prediction: datasets x pipelines -> its job params (mode eval: + the evaluation settings)"""
from __future__ import annotations

from deidflow import config as C

NO_GROUND_TRUTH = "evaluation needs ground truth: notes have none, connect a CoNLL or a pre-annotation (or switch to prediction only)"


def prediction_outputs(out: str, refs: list[str], split: str, pipes: list[str] | None = None,
                       suffix: str = "") -> list[list[str]]:
    """One name per pipeline and dataset. A custom prefix keeps the original naming convention."""
    bases = []
    for pipe in pipes or [""]:
        for ref in refs or [""]:
            if not out:
                bases.append(f"{ref}_pred_{pipe}{suffix}")
            else:
                prefix = f"{out}_{pipe}" if len(pipes or []) > 1 else out
                bases.append(f"{prefix}_{ref}" if len(refs) > 1 else prefix)
    return [[f"{b}_test", f"{b}_train"] if split == "test_train" else [b] for b in bases]


def prediction_job_outputs(p: dict, pipeline: str | None = None) -> list[str]:
    """a Prediction job's output names from its params: datasets[].outputs ({part: name}, or with several pipelines
    {pipeline: {part: name}}; `pipeline`: only that one's), or (older jobs) outputs / output"""
    if p.get("datasets"):
        out = []
        for d in p["datasets"]:
            o = d.get("outputs") or {}
            if p.get("pipelines"):
                out += [n for pn, parts in o.items() if pipeline in (None, pn) for n in parts.values()]
            else:
                out += list(o.values())
        return out
    return list((p.get("outputs") or {}).values()) or ([p["output"]] if p.get("output") else [])


def missing(inputs: dict, P: dict) -> list[str]:
    if (P or {}).get("mode") == "eval" and any(a["kind"] == "notes" for a in inputs.get("data") or []):
        return [NO_GROUND_TRUTH]
    return []


def build(cfg: dict, inputs: dict, P: dict, out: str, spec: dict) -> tuple[dict, str]:
    from server import labels as LB
    pips, data = inputs["pipeline"], inputs["data"]
    pnames = [a["ref"] for a in pips]
    if len(set(pnames)) < len(pnames):
        raise ValueError("the same pipeline is connected twice")
    refs = [a["ref"] for a in data]
    dup = sorted({r for r in refs if refs.count(r) > 1})
    if dup:
        raise ValueError(f"two inputs are called {', '.join(dup)}: their outputs would get the same name")
    for a in data:
        if a["kind"] != "notes" and not a.get("path"):
            raise ValueError(f"{a['ref']}: no file for this {a['kind']}")
    split, ev = P.get("split", "all"), P.get("mode") == "eval"
    multi = len(pips) > 1
    suffix = P.get("notebook_suffix", "")
    names = prediction_outputs(out, refs, split, pnames, suffix)
    if not out:
        from server.stages import OUT_NAME_RE
        flat = [name for group in names for name in group]
        if any(not OUT_NAME_RE.fullmatch(name) for name in flat) or len(set(flat)) != len(flat):
            raise ValueError("Automatic output names must be valid and unique. Enter a shorter custom name in Save as.")
        out = f"{refs[0]}_pred_{pnames[0]}{suffix}"

    def outs_of(i):                                      # dataset i's outputs: {part: name}, or per pipeline
        one = lambda o: dict(zip(["test", "train"], o)) if split == "test_train" else {"all": o[0]}   # noqa: E731
        return {pn: one(names[j * len(data) + i]) for j, pn in enumerate(pnames)} if multi else one(names[i])
    use = P.get("use") or {}                             # {dataset name: '25%' | '300'}: a random part of it, before the split
    for a in data:
        LB.parse_use(use.get(a["ref"]))                  # checked here ('', all, 100% = every note)
    sp = {"datasets": [{"kind": a["kind"], "name": a["ref"], "path": a.get("path"), "outputs": outs_of(i),
                        **({"use": str(use[a["ref"]]).strip()} if LB.parse_use(use.get(a["ref"])) else {})}
                       for i, a in enumerate(data)],
          "split": split, "pipeline": LB.pipeline_ref(pips[0]), "output": out, "mode": "eval" if ev else "predict",
          # batch size: config (auto = 2 x CPUs); a run that continues saved batches takes their size from them (run.py)
          "batch_size": C.batch_size(cfg)}
    if multi:
        sp["pipelines"] = [LB.pipeline_ref(a) for a in pips]   # each one over each dataset, in this order
    if int(P.get("repartition") or 0) > 0:
        sp["repartition"] = int(P["repartition"])        # Spark partitions per batch; else config.yaml spark.repartition
    if int(P.get("n_sample") or 0) > 0:
        sp["n_sample"] = int(P["n_sample"])              # a fixed random sample of N notes, before the split
    if split in ("test", "train", "test_train"):
        ts = float(P.get("test_size") or (cfg["data"].get("split") or {}).get("test_size") or 0.25)
        if not 0 < ts < 1:
            raise ValueError("test size: a share between 0 and 1, e.g. 0.25")
        sp["test_size"] = ts
    lm = {}
    if ev:                                               # the evaluation: as 04.5 (labels ignored, then the map, both sides)
        ign = P.get("ignore")
        ign = [x.strip() for x in (ign.split(",") if isinstance(ign, str) else ign or []) if x and x.strip()]
        for x in ign:
            if not LB.LABEL_RE.match(x):
                raise ValueError(f"ignored labels: {x!r} is not a label name")
        sp["ignore"], sp["chunk_col"] = ign, str(P.get("chunk_col") or "ner_chunk")
        lm = LB.clean_map(P.get("label_map"))
        if lm:
            sp["label_map"] = lm
    return sp, f"prediction {out} ({', '.join(refs)})" + (f" × {len(pips)} pipelines" if multi else "") \
        + (" + evaluation" if ev else "") \
        + (" (test + train)" if split == "test_train" else "") + (f" · N sample {sp['n_sample']}" if sp.get("n_sample") else "") \
        + "".join(f" · use {d['name']} {d['use']}" for d in sp["datasets"] if d.get("use")) \
        + (f" · {len(lm)} labels mapped" if lm else "")
