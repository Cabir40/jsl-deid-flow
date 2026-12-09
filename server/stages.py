"""Stage types, the catalog of data / models (from config.yaml + the app's own outputs), and how a stage's inputs and
parameters become a job of steps/<step>.py. Used by the API (stage pages, flows) and by the flow runner."""
from __future__ import annotations

import re
from pathlib import Path

from deidflow import config as C

# stage type -> the step it runs, its inputs (key, data kinds, min, max, edge role) and the kind of data it makes
SPECS = {
    # notes / a CoNLL / a pre-annotation -> train / test (/ dev) parts of the same kind ("out": the input's kind)
    "split_data": {"label": "Data splitter", "step": "split_data", "icon": "⑃", "out": None,
                   "inputs": [("data", ["notes", "conll", "preannotation"], 1, 1, None)]},
    # a rule set (models/rule_based/<name>/rules.yaml) built into its fitted annotator; its box feeds Build Pipeline
    "rule_based": {"label": "Rule-based model", "step": "rule_based", "icon": "R", "out": "rule_based", "inputs": []},
    "build_pipeline": {"label": "Build Pipeline", "step": "build_pipeline", "icon": "T", "out": "pipeline",
                "inputs": [("base", ["base_pipeline", "pipeline"], 1, 1, None), ("model", ["bert"], 0, 1, None),
                           ("rules", ["rule_based"], 0, 99, None)]},
    # Prediction: a pipeline's chunks for notes, a CoNLL or a pre-annotation; mode eval also scores them against the
    # CoNLL's / pre-annotation's labels (it replaced the Evaluate stage)
    "prediction": {"label": "Prediction", "step": "prediction", "icon": "▶", "out": "preannotation",
                    # several pipelines: each one runs over each dataset (an output per pipeline and dataset), compared in the report
                    "inputs": [("data", ["notes", "conll", "preannotation"], 1, 99, None), ("pipeline", ["pipeline", "base_pipeline"], 1, 9, None)]},
    "code_filter": {"label": "Code filter → CoNLL", "step": "code_filter", "icon": "⌫", "out": "conll",
                    "inputs": [("data", ["preannotation", "conll"], 1, 1, None)]},
    "audit": {"label": "PHI leak check", "step": "audit", "icon": "?", "out": None,
              "inputs": [("datasets", ["conll", "preannotation"], 1, 99, None)]},
    "train_bert": {"label": "Train ModernBERT", "step": "train_bert", "icon": "◆", "out": "bert",
                   # pre-annotations too: the job makes each one a CoNLL first, as the Code filter stage does
                   "inputs": [("base", ["bert"], 1, 1, None), ("train", ["conll", "preannotation"], 1, 99, "train"),
                              ("eval", ["conll", "preannotation"], 0, 99, "eval")]},
}
# shown in the palette, not runnable yet
COMING = {"label_checker": "Label checker → CoNLL", "merge_conll": "Merge CoNLLs", "train_spark_ner": "Train Spark NER"}
KINDS = ["notes", "conll", "preannotation", "pipeline", "base_pipeline", "bert", "guard", "rule_based"]


def public_specs() -> dict:
    return {"stages": {k: {**{x: v[x] for x in ("label", "step", "icon", "out")}, 
                           "inputs": [{"key": a, "kinds": b, "min": c, "max": d, "role": e} for a, b, c, d, e in v["inputs"]]}
                       for k, v in SPECS.items()},
            "coming": COMING, "kinds": KINDS}


# ---------------------------------------------------------------- catalog

# a name the app gives an output folder / file (save as): no path separators, no leading dot, so it stays in its folder
OUT_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9 _.\-]{0,119}$")


def app_path(cfg: dict, kind: str, ref: str) -> Path:
    """where the app keeps (or will keep) an output of this kind: models/pipelines/<ref>, models/bert/<ref>/model,
    data/preannotation/<ref>.parquet, data/conll/<ref>.conll (a folder copied in by hand keeps its own layout)"""
    if not OUT_NAME_RE.match(str(ref or "")):
        raise ValueError(f"{ref!r}: not a valid output name (letters, digits, space _ . -; no / or leading .)")
    found = C.trained_models(cfg) if kind == "bert" else C.app_outputs(cfg, kind)
    if ref in found:
        return found[ref]
    return {"pipeline": C.place(cfg, "pipeline", ref), "preannotation": C.place(cfg, "preannotation", f"{ref}.parquet"),
            "bert": C.place(cfg, "bert", ref, "model"), "conll": C.place(cfg, "conll", f"{ref}.conll"),
            "rule_based": C.place(cfg, "rule_based", ref), "notes": C.place(cfg, "notes", f"{ref}.csv")}[kind]


def _app_exists(kind: str, p: Path) -> bool:
    if kind == "rule_based":
        return (p / "rules.yaml").exists()
    if kind == "preannotation":
        return (p.is_dir() and any(p.glob("*.parquet"))) or (p.is_file() and p.suffix == ".parquet")
    if kind == "bert":
        return (p / "config.json").exists()
    return p.exists() and (p.is_dir() or p.stat().st_size > 0)


def catalog(cfg: dict) -> list[dict]:
    """every data file / model the app knows: config.yaml entries, imports (library.yaml), and what is in the app home's
    models/ and data/ folders (the app's outputs, and folders / files copied in by hand)"""
    items = []

    lib = {(i["kind"], i["name"]): i for i in C.library_items()}
    imported = {(i["kind"], str(C.HOME / i["path"])) for i in C.library_items() if i.get("path")}

    def own(kind, found):                                 # a layout folder's items that are not imports (listed above)
        def is_import(p):
            p = str(p)
            return any(kk == kind and (p == q or p.startswith(q + "/") or q.startswith(p + "/")) for kk, q in imported)
        return {k: p for k, p in found.items() if not is_import(p)}

    def add(kind, ref, source, path=None, detail="", exists=None):
        p = Path(path) if path else None
        li = lib.get((kind, ref)) if source == "config" else None
        items.append({"id": f"{source}:{kind}:{ref}", "kind": kind, "ref": ref, "source": source,
                      "origin": "app" if source == "app" else "library" if li else "config",
                      "path": str(p) if p else None, "exists": (p.exists() if p else None) if exists is None else exists,
                      "detail": (li.get("note") and "⚠ " + li["note"]) or detail if li else detail,
                      "size": li.get("size") if li else None, "from": (li or {}).get("source", {}).get("type")})

    for k, p in C.named(cfg, "data", "notes").items():
        add("notes", k, "config", p, "notes file")
    for k, p in own("notes", C.app_outputs(cfg, "notes")).items():
        add("notes", k, "app", p, "in data/notes")
    for k, p in C.named(cfg, "data", "conll").items():
        add("conll", k, "config", p, "CoNLL")
    for k, p in own("conll", C.app_outputs(cfg, "conll")).items():
        add("conll", k, "app", p, "in data/conll")
    for k, p in C.named(cfg, "data", "preannotation").items():
        add("preannotation", k, "config", p, "pre-annotation")
    for k, p in own("preannotation", C.app_outputs(cfg, "preannotation")).items():
        n = len(list(p.glob("*.parquet"))) if p.is_dir() else 1
        add("preannotation", k, "app", p, f"{n} parquet file{'s' if n != 1 else ''}", exists=n > 0)
    for k, p in C.named(cfg, "models", "pipelines").items():
        add("pipeline", k, "config", p, "saved pipeline")
    for k, p in own("pipeline", C.app_outputs(cfg, "pipeline")).items():
        add("pipeline", k, "app", p, "in models/pipelines")
    for k, v in (cfg["models"].get("base_pipelines") or {}).items():
        add("base_pipeline", k, "config", None, v, exists=True)
    for k, p in C.named(cfg, "models", "bert").items():
        add("bert", k, "config", p, "ModernBERT")
    for k, p in own("bert", C.trained_models(cfg)).items():
        add("bert", k, "app", p, "in models/bert")
    guards = dict(cfg["models"].get("guards") or {})
    g = cfg["models"].get("guard")
    if g and str(C.resolve(cfg, g)) not in {str(C.resolve(cfg, v)) for v in guards.values()}:
        guards = {"guard": g, **guards}
    for k, v in guards.items():
        p = C.resolve(cfg, v)
        add("guard", k, "config", p, "PHI leak decision model" + (" · in use" if g and p == C.resolve(cfg, g) else ""))
    from . import rules as RU
    for r in RU.listing():                                # rule sets: models/rule_based/<name>/rules.yaml
        p = C.place(cfg, "rule_based", r["name"], make=False)
        add("rule_based", r["name"], "app", p, (f"⚠ {r['error']}" if r.get("error") else
            f"{r['type']} · {r['label']} · {r['size']} {r.get('unit') or ''}" + (" · model built" if (p / "model").exists() else "")))
    known = {str(C.resolve(cfg, v)) for v in guards.values()}
    for k, p in own("guard", C.app_outputs(cfg, "guard")).items():
        if str(p) not in known:
            add("guard", k, "app", p, "in models/decision" + (" · in use" if g and p == C.resolve(cfg, g) else ""))
    return items


def artifact(cfg: dict, kind: str, ref: str, source: str, cat: list[dict] | None = None) -> dict:
    """a data node -> {kind, ref, source, path, exists}; app outputs that don't exist yet get their future path"""
    for e in cat if cat is not None else catalog(cfg):
        if (e["kind"], e["ref"], e["source"]) == (kind, ref, source):
            return e
    if source == "app" and kind in ("pipeline", "preannotation", "bert", "conll", "rule_based", "notes") and OUT_NAME_RE.match(str(ref or "")):
        p = app_path(cfg, kind, ref)
        return {"id": f"app:{kind}:{ref}", "kind": kind, "ref": ref, "source": source, "path": str(p),
                "exists": _app_exists(kind, p), "detail": "not made yet"}
    return {"id": f"{source}:{kind}:{ref}", "kind": kind, "ref": ref, "source": source, "path": None, "exists": False,
            "detail": "not in config.yaml"}


# ---------------------------------------------------------------- inputs -> job

def _role_ok(want: str | None, role: str | None) -> bool:
    if want is None:
        return True
    return (role or "train") == want


def prediction_outputs(out: str, refs: list[str], split: str, pipes: list[str] | None = None) -> list[list[str]]:
    """a Prediction stage's output names, per dataset (same rule as web/src/stages.ts predictionOutputs): one dataset ->
    <out> (split test_train: <out>_test, <out>_train); several -> <out>_<dataset> (+ _test / _train). Several pipelines:
    one list per pipeline and dataset (pipeline after pipeline), each named <out>_<pipeline>[_<dataset>][_test / _train]"""
    outs = [out] if len(pipes or []) <= 1 else [f"{out}_{p}" for p in pipes]
    bases = [o if len(refs) <= 1 else f"{o}_{r}" for o in outs for r in (refs or [""])]
    return [[f"{b}_test", f"{b}_train"] if split == "test_train" else [b] for b in bases]


def split_outputs(out: str, dev: bool) -> dict[str, str]:
    """a Data splitter's output names (same rule as web/src/stages.ts splitOutputs)"""
    return {"train": f"{out}_train", "test": f"{out}_test", **({"dev": f"{out}_dev"} if dev else {})}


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


NO_GROUND_TRUTH = "evaluation needs ground truth: notes have none, connect a CoNLL or a pre-annotation (or switch to prediction only)"


def missing(stage: str, inputs: dict[str, list], params: dict | None = None) -> list[str]:
    """what a stage still needs, in words"""
    if stage not in SPECS:
        return [f"'{COMING.get(stage, stage)}' can't run yet (next version)"]
    out = []
    for key, kinds, mn, mx, _ in SPECS[stage]["inputs"]:
        n = len(inputs.get(key) or [])
        what = " / ".join(k.replace("_", " ") for k in kinds)
        if n < mn:
            out.append(f"{key}: needs {'a' if mn == 1 else mn} {what}" + (" (or more)" if mx > 1 else ""))
        if n > mx:
            out.append(f"{key}: only {mx} {what} allowed, {n} connected")
    if stage == "prediction" and (params or {}).get("mode") == "eval" and any(a["kind"] == "notes" for a in inputs.get("data") or []):
        out.append(NO_GROUND_TRUTH)
    return out


def build(cfg: dict, stage: str, inputs: dict[str, list], params: dict) -> tuple[str, dict, str]:
    """-> (step, the step's params, a label); inputs = {key: [artifact, ...]} with resolved artifacts"""
    miss = missing(stage, inputs, params)
    if miss:
        raise ValueError("; ".join(miss))
    P = dict(params or {})
    out = str(P.get("output") or "").strip()
    if out and not OUT_NAME_RE.match(out):
        raise ValueError(f"save as: {out!r} is not a valid name (letters, digits, space _ . -; no / or leading .)")
    if stage == "split_data":
        a = inputs["data"][0]
        out = out or f"{a['ref']}_split"                 # save as left empty: <input>_split (as the Flow names it)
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
        return "split_data", sp, f"split {a['ref']}: {shares}" + (f" · stratified by {strat}" if strat else "")
    if stage == "build_pipeline":
        if not out:
            raise ValueError("save as: a name is needed")
        b = inputs["base"][0]
        base = {"kind": "jsl", "name": cfg["models"]["base_pipelines"].get(b["ref"], b["ref"])} if b["kind"] == "base_pipeline" \
            else {"kind": "saved", "name": b["ref"], "path": b["path"]}
        model = inputs.get("model") or []
        sp = {"base": base, "base_ref": b["ref"], "output": out,
              "model": {"name": model[0]["ref"], "path": model[0]["path"]} if model else None,
              "mode": P.get("mode") or "replace", "min_conf": float(P.get("min_conf") or 0.0)}
        names = P.get("rules") or []                     # rule sets ticked on the stage page, + rule set boxes connected
        names = [x.strip() for x in (names.split(",") if isinstance(names, str) else names) if x and str(x).strip()]
        names = list(dict.fromkeys(names + [a["ref"] for a in inputs.get("rules") or []]))
        if names:                                        # rule stages: the expanded rule sets go into the job
            from . import rules as RU
            sp["rules"] = RU.for_job(names)
        return "build_pipeline", sp, f"pipeline {out}" + (f" ({b['ref']} + {model[0]['ref']})" if model else f" ({b['ref']})") \
            + (f" + rules {', '.join(names)}" if names else "")
    if stage == "rule_based":
        from . import rules as RU
        if not out:
            raise ValueError("rule set: pick one (models/rule_based/<name>/rules.yaml)")
        rs = RU.for_job([out])[0]
        sp = {"rule_set": rs}
        if str(P.get("text") or "").strip():
            sp["text"] = str(P["text"])[:20000]          # a note to try it on (default: the example note)
        return "rule_based", sp, f"rule-based model {out} ({rs['type']} · {rs['label']})"
    if stage == "code_filter":
        if not out:
            raise ValueError("save as: a name is needed")
        a = inputs["data"][0]
        sp = {"input": {"name": a["ref"], "kind": a["kind"], "path": a["path"]}, "dedupe": str(P.get("dedupe", "yes")) == "yes",
              "sample_n": int(P.get("sample_n") or 0) or None, "output": out}
        return "code_filter", sp, f"code filter {a['ref']} -> {out}"
    if stage == "prediction":
        from . import labels as LB
        pips, data = inputs["pipeline"], inputs["data"]
        pnames = [a["ref"] for a in pips]
        if len(set(pnames)) < len(pnames):
            raise ValueError("the same pipeline is connected twice")
        if not out:
            raise ValueError("save as: a name is needed")
        refs = [a["ref"] for a in data]
        dup = sorted({r for r in refs if refs.count(r) > 1})
        if dup:
            raise ValueError(f"two inputs are called {', '.join(dup)}: their outputs would get the same name")
        for a in data:
            if a["kind"] != "notes" and not a.get("path"):
                raise ValueError(f"{a['ref']}: no file for this {a['kind']}")
        split, ev = P.get("split", "all"), P.get("mode") == "eval"
        multi = len(pips) > 1
        names = prediction_outputs(out, refs, split, pnames if multi else None)   # pipeline after pipeline, dataset after dataset

        def outs_of(i):                                  # dataset i's outputs: {part: name}, or per pipeline
            one = lambda o: dict(zip(["test", "train"], o)) if split == "test_train" else {"all": o[0]}   # noqa: E731
            return {pn: one(names[j * len(data) + i]) for j, pn in enumerate(pnames)} if multi else one(names[i])
        use = P.get("use") or {}                         # {dataset name: '25%' | '300'}: a random part of it, before the split
        for a in data:
            LB.parse_use(use.get(a["ref"]))              # checked here ('', all, 100% = every note)
        sp = {"datasets": [{"kind": a["kind"], "name": a["ref"], "path": a.get("path"), "outputs": outs_of(i),
                            **({"use": str(use[a["ref"]]).strip()} if LB.parse_use(use.get(a["ref"])) else {})}
                           for i, a in enumerate(data)],
              "split": split, "pipeline": LB.pipeline_ref(pips[0]), "output": out, "mode": "eval" if ev else "predict",
              # batch size: no longer in the form; a stage that saved one keeps it (so a stopped run resumes), else config
              "batch_size": int(P.get("batch_size") or ((cfg.get("defaults") or {}).get("preannotation") or {}).get("batch_size") or 128)}
        if multi:
            sp["pipelines"] = [LB.pipeline_ref(a) for a in pips]   # each one over each dataset, in this order
        if int(P.get("repartition") or 0) > 0:
            sp["repartition"] = int(P["repartition"])    # Spark partitions per batch; else config.yaml spark.repartition
        if int(P.get("n_sample") or 0) > 0:
            sp["n_sample"] = int(P["n_sample"])          # a fixed random sample of N notes, before the split
        if split in ("test", "train", "test_train"):
            ts = float(P.get("test_size") or (cfg["data"].get("split") or {}).get("test_size") or 0.25)
            if not 0 < ts < 1:
                raise ValueError("test size: a share between 0 and 1, e.g. 0.25")
            sp["test_size"] = ts
        lm = {}
        if ev:                                           # the evaluation: as 04.5 (labels ignored, then the map, both sides)
            ign = P.get("ignore")
            ign = [x.strip() for x in (ign.split(",") if isinstance(ign, str) else ign or []) if x and x.strip()]
            for x in ign:
                if not LB.LABEL_RE.match(x):
                    raise ValueError(f"ignored labels: {x!r} is not a label name")
            sp["ignore"], sp["chunk_col"] = ign, str(P.get("chunk_col") or "ner_chunk")
            lm = LB.clean_map(P.get("label_map"))
            if lm:
                sp["label_map"] = lm
        return "prediction", sp, f"prediction {out} ({', '.join(refs)})" + (f" × {len(pips)} pipelines" if multi else "") \
            + (" + evaluation" if ev else "") \
            + (" (test + train)" if split == "test_train" else "") + (f" · N sample {sp['n_sample']}" if sp.get("n_sample") else "") \
            + "".join(f" · use {d['name']} {d['use']}" for d in sp["datasets"] if d.get("use")) \
            + (f" · {len(lm)} labels mapped" if lm else "")
    if stage == "audit":
        ds = [{"name": a["ref"], "kind": "conll" if a["kind"] == "conll" else "preannotation", "path": a["path"]}
              for a in inputs["datasets"]]
        sp = {"datasets": ds, "size": int(P.get("size") or 1200), "overlap": int(P.get("overlap") or 200),
              "threshold": float(P.get("threshold") or 0.5), "sample_n": int(P.get("sample_n") or 0) or None,
              "threads": int(P.get("threads") or 0), "workers": int(P.get("workers") or 0)}
        return "audit", sp, "audit " + ", ".join(d["name"] for d in ds)
    if stage == "train_bert":
        if not out:
            raise ValueError("save as: a name is needed")
        for a in inputs["train"] + inputs.get("eval", []):
            if not a.get("path"):
                raise ValueError(f"{a['ref']}: no file for this {'pre-annotation' if a['kind'] == 'preannotation' else 'CoNLL'}")
        b = inputs["base"][0]
        from . import labels as LB
        use = P.get("use") or {}                         # {CoNLL name: '25%' | '300'}: a random part of that CoNLL

        def item(a):
            x = {"name": a["ref"], "path": a["path"], "kind": a["kind"]}   # kind preannotation: made a CoNLL by the job
            if LB.parse_use(use.get(a["ref"])):          # checked here; '', all, 100% = the whole file
                x["use"] = str(use[a["ref"]]).strip()
            return x
        sp = {"base": b["ref"], "base_path": b["path"], "train": [item(a) for a in inputs["train"]],
              "eval": [item(a) for a in inputs.get("eval", [])], "epochs": float(P.get("epochs") or 3),
              "lr": float(P.get("lr") or 2e-5), "batch": int(P.get("batch") or 16), "max_len": int(P.get("max_len") or 512),
              "seed": int(P.get("seed") or 13), "threads": int(P.get("threads") or 0) or None, "output": out}
        lm = LB.clean_map(P.get("label_map"))
        if lm:
            sp["label_map"] = lm                         # applied by the job to copies of the CoNLLs, before training
        used = [f"{x['name']} {x['use']}" for x in sp["train"] + sp["eval"] if x.get("use")]
        return "train_bert", sp, f"training {out}" + (f" · {len(lm)} labels mapped" if lm else "") \
            + (f" · use {', '.join(used)}" if used else "")
    raise ValueError(f"unknown stage {stage}")


def resolve_inputs(cfg: dict, stage: str, picked: dict[str, list[str]]) -> dict[str, list]:
    """stage pages send catalog ids per input key -> resolved artifacts"""
    cat = catalog(cfg)
    by_id = {e["id"]: e for e in cat}
    res = {}
    for key, ids in (picked or {}).items():
        res[key] = []
        for i in ids or []:
            if i in by_id:
                res[key].append(by_id[i])
            else:
                source, kind, ref = i.split(":", 2)
                res[key].append(artifact(cfg, kind, ref, source, cat))
    return res
