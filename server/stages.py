"""Stage types (the plugins in stages/<category>/<stage>/, see stages/__init__.py), the catalog of data / models (from
config.yaml + the app's own outputs), and how a stage's inputs and parameters become a job (the stage's build.py). Used
by the API (stage pages, flows) and by the flow runner."""
from __future__ import annotations

import re
from pathlib import Path

import stages as REG
from deidflow import config as C
from deidflow import pretrained as PT
from stages.data.split_data.build import parts_of, split_outputs  # noqa: F401  (used by flows, notebook)
from stages.pipeline.prediction.build import NO_GROUND_TRUTH, prediction_job_outputs, prediction_outputs  # noqa: F401

# stage type -> {label, group, step, icon, out, inputs: [(key, data kinds, min, max, edge role)], ...} from stage.yaml
SPECS = {k: {**{x: v[x] for x in ("label", "group", "step", "icon", "out", "hidden")},
             "inputs": [(i["key"], i["kinds"], i["min"], i["max"], i["role"]) for i in v["inputs"]]}
         for k, v in REG.specs().items()}
# shown in the palette, not runnable yet (stages/groups.yaml coming)
COMING = {k: v["label"] for k, v in REG.coming().items()}
KINDS = ["notes", "conll", "preannotation", "alab", "pipeline", "base_pipeline", "pretrained", "bert", "ner", "guard", "phi_guard", "rule_based"]


def public_specs(cfg: dict | None = None) -> dict:
    return {**REG.public(cfg), "kinds": KINDS}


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
            "rule_based": C.place(cfg, "rule_based", ref), "notes": C.place(cfg, "notes", f"{ref}.csv"),
            "ner": C.place(cfg, "ner", ref), "phi_guard": C.place(cfg, "phi_guard", ref)}[kind]


def _app_exists(kind: str, p: Path) -> bool:
    if kind == "rule_based":
        return (p / "rules.yaml").exists()
    if kind == "preannotation":
        return (p.is_dir() and any(p.glob("*.parquet"))) or (p.is_file() and p.suffix == ".parquet")
    if kind == "bert":
        return (p / "config.json").exists()
    if kind == "ner" or kind == "phi_guard":
        return (p / "meta.json").exists()
    return p.exists() and (p.is_dir() or p.stat().st_size > 0)


def ner_meta(p: Path) -> dict:
    """an NER model's meta.json (models/ner/<name>/): type, labels, the columns it reads, its chunk column"""
    import json
    try:
        return json.loads((Path(p) / "meta.json").read_text())
    except (OSError, ValueError):
        return {}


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
    for k, p in C.named(cfg, "data", "alab").items():
        add("alab", k, "config", p, "Annotation Lab JSON export")
    for k, p in own("alab", C.app_outputs(cfg, "alab")).items():
        add("alab", k, "app", p, "in data/alab")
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
    for k, v in (cfg["models"].get("pretrained") or {}).items():   # JSL Models Hub NER models, by name
        t = PT.type_of(v)
        add("pretrained", k, "config", None, f"{v} · {t[1] if t else '⚠ not an NER model the app can use'}", exists=bool(t))
    for k, p in C.named(cfg, "models", "bert").items():
        add("bert", k, "config", p, "ModernBERT")
    for k, p in own("bert", C.trained_models(cfg)).items():
        add("bert", k, "app", p, "in models/bert")
    ners = [(k, p, "config") for k, p in C.named(cfg, "models", "ner").items()]   # NER models: meta.json + model/
    for k, p, source in ners + [(k, p, "app") for k, p in own("ner", C.app_outputs(cfg, "ner")).items()]:
        m = ner_meta(p)
        add("ner", k, source, p, (f"{m.get('title') or m.get('type')} · {', '.join((m.get('labels') or [])[:8])}"
                                + (" …" if len(m.get("labels") or []) > 8 else "")) if m else "⚠ no meta.json", exists=bool(m))
    guards = dict(cfg["models"].get("guards") or {})
    g = cfg["models"].get("guard")
    made = {str(p) for p in C.app_outputs(cfg, "guard").values()}      # in models/decision: listed below by their own names
    if g and str(C.resolve(cfg, g)) not in {str(C.resolve(cfg, v)) for v in guards.values()} | made:
        guards = {"guard": g, **guards}
    for k, v in guards.items():
        p = C.resolve(cfg, v)
        add("guard", k, "config", p, "PHI leak decision model" + (" · in use" if g and p == C.resolve(cfg, g) else ""))
    from . import rules as RU
    for r in RU.listing():                                # rule sets: models/rule_based/<name>/rules.yaml
        p = C.place(cfg, "rule_based", r["name"], make=False)
        add("rule_based", r["name"], "app", p, (f"⚠ {r['error']}" if r.get("error") else
            f"{r['type']} · {r['label']} · {r['size']} {r.get('unit') or ''} · " + {"built": "built", "edited": "edited after its build", "new": "not built yet"}.get(r["state"], r["state"])))
    known = {str(C.resolve(cfg, v)) for v in guards.values()}
    for k, p in own("guard", C.app_outputs(cfg, "guard")).items():
        if str(p) not in known:
            add("guard", k, "app", p, "in models/decision" + (" · in use" if g and p == C.resolve(cfg, g) else ""))
    for k, p in C.named(cfg, "models", "phi_guards").items():
        add("phi_guard", k, "config", p, "PHI Guard (ONNX)")
    for k, p in own("phi_guard", C.app_outputs(cfg, "phi_guard")).items():
        m = ner_meta(p)
        add("phi_guard", k, "app", p, f"DecisionModel {m['hub']}" if m.get("hub") else "PHI Guard (ONNX)", exists=bool(m) or (p / "model.onnx").exists())
    return items


def artifact(cfg: dict, kind: str, ref: str, source: str, cat: list[dict] | None = None) -> dict:
    """a data node -> {kind, ref, source, path, exists}; app outputs that don't exist yet get their future path"""
    for e in cat if cat is not None else catalog(cfg):
        if (e["kind"], e["ref"], e["source"]) == (kind, ref, source):
            return e
    if source == "app" and kind in ("pipeline", "preannotation", "bert", "conll", "rule_based", "notes", "ner", "phi_guard") and OUT_NAME_RE.match(str(ref or "")):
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


def missing(stage: str, inputs: dict[str, list], params: dict | None = None) -> list[str]:
    """what a stage still needs, in words: the input counts of its stage.yaml, + its build.py missing() if any"""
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
    mod = REG.build_module(stage)
    if mod is not None and hasattr(mod, "missing"):
        out += mod.missing(inputs, params or {})
    return out


def build(cfg: dict, stage: str, inputs: dict[str, list], params: dict) -> tuple[str, dict, str]:
    """-> (step, the step's params, a label); inputs = {key: [artifact, ...]} with resolved artifacts"""
    if stage == "conll_generator" and "local_path" in params:
        from stages.data.conll_generator.build import local_export
        if inputs.get("export"):
            raise ValueError("Choose either a library export or a local JSON path.")
        inputs = {"export": [local_export(str(params["local_path"] or ""))]}
    miss = missing(stage, inputs, params)
    if miss:
        raise ValueError("; ".join(miss))
    P = dict(params or {})
    out = str(P.get("output") or "").strip()
    if stage == "conll_generator" and not out:
        out = Path(inputs["export"][0].get("path") or "").stem
    if out and not OUT_NAME_RE.match(out):
        raise ValueError(f"save as: {out!r} is not a valid name (letters, digits, space _ . -; no / or leading .)")
    spec = REG.spec(stage)
    mod = REG.build_module(stage)
    sp, label = (mod.build if mod is not None else REG.generic_build)(cfg, inputs, P, out, spec)
    return spec["step"], sp, label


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
