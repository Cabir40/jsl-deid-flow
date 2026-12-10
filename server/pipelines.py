"""The custom pipelines of the Custom Pipeline page: one definition each, <app home>/custom_pipelines/<name>.json {description,
stages, example, saved}, apart from what it builds, models/pipelines/<name>/ (whose custom.json keeps the list it was built from).
So a definition can be edited without touching the built pipeline, and the two are compared (status). A custom pipeline built
without a definition (from a flow, or before there were definitions) is listed too: its custom.json is its definition."""
from __future__ import annotations

import json
import os
import re
import shutil
import time
from pathlib import Path

import stages as REG
from deidflow import config as C
from deidflow import jobs as J

from . import evalscore
from . import flows as F
from . import stages as S

NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.\-]{0,79}$")
STEP = "custom_pipeline"


def home() -> Path:
    d = C.HOME / "custom_pipelines"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _file(name: str) -> Path:
    if name == "new":                                        # the page's address of a new one
        raise ValueError("choose another name than new")
    if not NAME_RE.match(str(name or "")):
        raise ValueError("name: letters, digits, _ . - only (up to 80)")
    return home() / f"{name}.json"


def _json(p: Path) -> dict:
    try:
        d = json.loads(p.read_text())
        return d if isinstance(d, dict) else {}
    except (OSError, ValueError):
        return {}


def built_dir(cfg: dict, name: str) -> Path:
    return C.place(cfg, "pipeline", name, make=False)


def _built(cfg: dict) -> dict[str, dict]:
    """the built custom pipelines: name -> their custom.json"""
    return {n: _json(p / "custom.json") for n, p in C.app_outputs(cfg, "pipeline").items() if (p / "custom.json").exists()}


def clean(v):
    """a list of stages without its empty parts, to compare two"""
    if isinstance(v, dict):
        return {k: x for k, x in ((k, clean(x)) for k, x in v.items() if k not in ("args", "pick")) if x not in (None, "", {}, [])}
    return [clean(x) for x in v] if isinstance(v, list) else v


def get(cfg: dict, name: str) -> dict:
    f, b = _file(name), _json(built_dir(cfg, name) / "custom.json")
    if not f.exists() and not b.get("stages"):
        raise FileNotFoundError(f"no custom pipeline {name}")
    d = _json(f) or b
    if "example" not in d:                                   # built before custom.json kept it: the build job has it
        d["example"] = next((P.get("example") for P in (J.info(j).get("params") or {} for j in J.all_jobs(cfg, STEP)) if P.get("output") == name), "")
    return {"name": name, "description": str(d.get("description") or ""), "stages": d.get("stages") or [], "example": str(d.get("example") or "")}


def save(cfg: dict, name: str, body: dict, was: str | None = None) -> dict:
    """was: the pipeline this is an edit of (another name: it is renamed, its built pipeline and flow boxes with it); None: a new one"""
    f = _file(name)
    stages = body.get("stages")
    if not isinstance(stages, list) or not all(isinstance(s, dict) and s.get("type") for s in stages):
        raise ValueError("stages: a list of stages")
    if name != was and (f.exists() or built_dir(cfg, name).exists()):
        raise ValueError(f"there is already a pipeline named {name}: choose another name")
    if was and was != name:
        get(cfg, was)                                        # it exists
        _not_running(cfg, was)
        if built_dir(cfg, was).exists():
            from . import rename as RN
            RN.rename(cfg, "pipeline", was, "app", name)
        _file(was).unlink(missing_ok=True)
    d = {"description": str(body.get("description") or "").strip()[:300], "example": str(body.get("example") or ""),
         "stages": [{k: v for k, v in s.items() if k not in ("args", "pick")} for s in stages], "saved": time.time()}
    tmp = f.with_suffix(".tmp")
    tmp.write_text(json.dumps(d, indent=1, ensure_ascii=False))
    tmp.replace(f)
    return get(cfg, name)


def _not_running(cfg: dict, name: str) -> None:
    for job in J.all_jobs(cfg)[:100]:
        if J.status(job) == "running" and f'"{name}"' in json.dumps(J.info(job).get("params") or {}):
            raise ValueError(f"job {job.name} is running with {name}: wait for it, or stop it")


def delete(cfg: dict, name: str) -> dict:
    """the definition and the pipeline built from it (only one a Custom Pipeline job made: it has a custom.json)"""
    get(cfg, name)
    _not_running(cfg, name)
    d, f = built_dir(cfg, name), _file(name)
    gone = (d / "custom.json").exists()
    if gone:
        shutil.rmtree(d)
    f.unlink(missing_ok=True)
    shutil.rmtree(C.HOME / "cache" / "pipeline_share" / name, ignore_errors=True)   # its example notebook
    return {"deleted": name, "built": gone}


def renamed(cfg: dict, kind: str, old: str, new: str) -> None:
    """server/rename.py renamed a model or a pipeline: the definitions, and the lists kept with the built pipelines, follow"""
    from stages.pipeline.custom_pipeline.build import rename_model
    if kind == "pipeline" and _file(old).exists() and NAME_RE.match(new) and not _file(new).exists():
        _file(old).rename(_file(new))
    for f in [*home().glob("*.json"), *_template_dir().glob("*.json"), *(p / "custom.json" for p in C.app_outputs(cfg, "pipeline").values() if (p / "custom.json").exists())]:
        d, t = _json(f), f.stat().st_mtime
        before = json.dumps(d)
        rename_model(d, kind, old, new)
        if json.dumps(d) != before:
            f.write_text(json.dumps(d, indent=1, ensure_ascii=False))
            os.utime(f, (t, t))                              # its time is the build's (status: a model changed since)


# ---------------------------------------------------------------- templates: lists of stages to start from

def _template_dir() -> Path:
    d = home() / "templates"
    d.mkdir(exist_ok=True)
    return d


def templates() -> list[dict]:
    """the app's own (stages/pipeline/custom_pipeline/templates.yaml), then yours (<app home>/custom_pipelines/templates/<key>.json)"""
    own = [{**_json(f), "key": f.stem, "yours": True} for f in sorted(_template_dir().glob("*.json"))]
    return [{**t, "yours": False} for t in REG.spec(STEP)["templates"]] + sorted((t for t in own if t.get("stages")), key=lambda t: t["label"].lower())


def save_template(cfg: dict, body: dict) -> dict:
    """{label, description, example, stages, replace}: a list of stages as a template; its Models Hub models are kept by their hub names,
    so it also works after they were taken out of the app"""
    label, stages = " ".join(str(body.get("label") or "").split())[:60], body.get("stages")
    key = re.sub(r"[^a-z0-9]+", "_", label.lower()).strip("_")
    if not key:
        raise ValueError("the template needs a name")
    if not isinstance(stages, list) or not stages or not all(isinstance(s, dict) and s.get("type") for s in stages):
        raise ValueError("stages: a list of stages")
    if key == "default" or any(key == t["key"] for t in REG.spec(STEP)["templates"]):
        raise ValueError(f"{label} is a template of the app: choose another name")
    f = _template_dir() / f"{key}.json"
    if f.exists() and not body.get("replace"):
        raise ValueError(f"there is already a template {_json(f).get('label') or key}: choose another name, or replace it")
    hub = cfg["models"].get("pretrained") or {}
    refs = [s["model"]["ref"] for s in stages if (s.get("model") or {}).get("kind") == "pretrained"]
    d = {"label": label, "description": str(body.get("description") or "").strip()[:300], "example": str(body.get("example") or ""),
         "hub": {r: hub[r] for r in refs if r in hub}, "stages": [{k: v for k, v in s.items() if k not in ("args", "pick")} for s in stages], "saved": time.time()}
    f.write_text(json.dumps(d, indent=1, ensure_ascii=False))
    return {**d, "key": key, "yours": True}


def delete_template(key: str) -> None:
    f = next((f for f in _template_dir().glob("*.json") if f.stem == key), None)
    if not f:
        raise FileNotFoundError(f"no template of yours named {key}")
    f.unlink()


def inputs_of(stages: list) -> dict[str, list[str]]:
    """the catalog ids of the models a list of stages uses, per input of the stage"""
    out: dict[str, list[str]] = {}
    for s in stages:
        m = s.get("model") or {}
        key = next((i["key"] for i in REG.spec(STEP)["inputs"] if m.get("kind") in i["kinds"]), None)
        if key and m.get("ref"):
            out.setdefault(key, []).append(f"{m.get('source') or 'config'}:{m['kind']}:{m['ref']}")
    return out


def start(cfg: dict, name: str, queued: bool = False) -> Path:
    """build it: its own job (queued: started by build_many, which holds its place)"""
    d = get(cfg, name)
    if not queued or _activity(cfg).get(name) == "building":
        _not_building(cfg, name)
    step, params, label = S.build(cfg, STEP, S.resolve_inputs(cfg, STEP, inputs_of(d["stages"])), {**d, "output": name})
    return J.start(cfg, step, params, label)


def _not_building(cfg: dict, name: str) -> None:
    if _activity(cfg).get(name):
        raise ValueError(f"{name} is being built already")


def start_many(cfg: dict, names: list[str]) -> Path:
    """several: one after another (steps/build_many.py)"""
    names = list(dict.fromkeys(names))
    for n in names:
        get(cfg, n)
        _not_building(cfg, n)
    return J.start(cfg, "build_many", {"pipelines": names}, f"build {len(names)} custom pipelines: {', '.join(names[:4])}{' …' if len(names) > 4 else ''}")


def _activity(cfg: dict) -> dict[str, str]:
    """name -> building | queued"""
    out, jobs = {}, J.all_jobs(cfg)[:100]
    for job in jobs:
        if job.name.endswith("_build_many") and J.status(job) == "running":
            began = {J.info(j)["params"].get("output") for j in jobs if j.name.endswith("_" + STEP) and j.name > job.name}
            out.update({n: "queued" for n in J.info(job)["params"]["pipelines"] if n not in began})
    out.update({J.info(j)["params"].get("output"): "building" for j in jobs if j.name.endswith("_" + STEP) and J.status(j) == "running"})
    return out


def _scores(cfg: dict) -> dict[str, dict]:
    """each pipeline's latest evaluation (tokens, all labels without O): {f1, found, dataset, notes, job, time}"""
    out = {}
    for job in J.all_jobs(cfg, "prediction")[:200]:
        try:
            s = evalscore.load(job / "eval", C.place(cfg, "preannotation", make=False)) or {}
        except (OSError, ValueError, KeyError):
            continue
        for d in s.get("datasets") or []:
            name = d.get("pipeline") or (s.get("pipeline") or {}).get("name")
            if name and name not in out and d.get("scores"):
                a = evalscore.as_view(d)["scores"][-1]
                out[name] = {"f1": a.get("F1"), "found": a.get("found"), "dataset": d.get("name"), "notes": d.get("notes"), "job": job.name,
                             "time": (job / "eval" / "summary.json").stat().st_mtime}
    return out


def _changed_models(stages: list, arts: dict, t: float) -> list[str]:
    """the models that changed after time t (the build)"""
    out = []
    for s in stages:
        m = s.get("model") or {}
        a = arts.get((m.get("kind"), m.get("ref"))) or {}
        f = {"rule_based": "rules.yaml", "ner": "meta.json", "bert": "config.json"}.get(m.get("kind"))
        p = Path(a["path"]) / f if f and a.get("path") else None
        if p and p.exists() and p.stat().st_mtime > t:
            out.append(m["ref"])
    return out


def listing(cfg: dict) -> list[dict]:
    built, busy, scores, cat = _built(cfg), _activity(cfg), _scores(cfg), S.catalog(cfg)
    arts = {(a["kind"], a["ref"]): a for a in cat if a["exists"] is not False}
    hub, types = cfg["models"].get("pretrained") or {}, REG.spec(STEP)["annotators"]
    from stages.pipeline.custom_pipeline.build import check, key
    flows: dict[str, set] = {}
    for fl in F.names():
        try:
            nodes = F.load(fl)["nodes"]
        except Exception:                                    # noqa: BLE001
            continue
        for n in nodes:
            ref = n.get("ref") if n.get("kind") == "pipeline" else (n.get("params") or {}).get("output") if n.get("stage") == STEP else None
            if ref:
                flows.setdefault(str(ref), set()).add(fl)
    last = {}
    for job in J.all_jobs(cfg, STEP)[:200]:                  # newest first
        n = (J.info(job).get("params") or {}).get("output")
        last.setdefault(n, {"name": job.name, "status": J.status(job)})
    out = []
    for name in sorted({f.stem for f in home().glob("*.json")} | set(built), key=str.lower):
        try:
            d = get(cfg, name)
        except (ValueError, FileNotFoundError):
            continue
        b, st = built.get(name), d["stages"]
        t = (built_dir(cfg, name) / "custom.json").stat().st_mtime if b else None
        models = [s["model"] for s in st if (s.get("model") or {}).get("ref")]
        used = {key(m): arts[(m["kind"], m["ref"])] for m in models if (m["kind"], m["ref"]) in arts}
        problems = check(st, types, used, hub)
        changed = _changed_models(st, arts, t) if b else []
        state = "new" if not b else "edited" if clean(b.get("stages") or []) != clean(st) else "older" if changed else "built"
        out.append({"name": name, "description": d["description"], "stages": len(st), "models": [{"kind": "pretrained", "ref": (s.get("set") or {}).get("model") or "ner_clinical", "rule": False} for s in st if s["type"] == "MedicalNerModel"]
                    + [{"kind": s["model"]["kind"], "ref": s["model"]["ref"], "rule": s["type"] == "rules"} for s in st if (s.get("model") or {}).get("ref")],
                    "state": state, "busy": busy.get(name), "changed": changed, "problems": problems, "built": t, "labels": (b or {}).get("labels") or [],
                    "flows": sorted(flows.get(name, ())), "job": last.get(name), "score": scores.get(name), "saved": _json(_file(name)).get("saved")})
    return out


def test(cfg: dict, name: str, text: str) -> Path:
    """the built pipeline on a text (steps/pipeline_try.py)"""
    get(cfg, name)
    d = built_dir(cfg, name)
    if not (d / "custom.json").exists():
        raise ValueError(f"{name} is not built yet: build it first")
    if not text.strip():
        raise ValueError("a text to try it on is needed")
    return J.start(cfg, "pipeline_try", {"pipeline": name, "path": str(d), "text": text[:100000]}, f"test {name}")
