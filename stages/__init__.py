"""Stage plugins. Every folder stages/<category>/<stage>/ with a stage.yaml is a stage type of the app:

  stage.yaml    what the app needs to show and wire it: label, icon, category, inputs, output kind, the settings form
                (fields), the stage page's text. See stages/README.md.
  build.py      build(cfg, inputs, P, out, spec) -> (job params, label): the stage's inputs + settings -> its job's params
                (optional: without it the job gets the settings, the inputs and the output name as they are);
                missing(inputs, P) -> [problems] (optional): checks beyond the input counts
  run.py        the job: run as `python -m stages.<category>.<stage>.run --job <runs/...>` (steps/common.load_job reads
                its params). Several stages can share one job: stage.yaml step: <the key of the stage whose run.py runs>
  progress.py   parse(lines, params, out) (optional): the job's progress bar / result line from its log; without it the
                last "[<step>] ..." line is the result

The categories (their order, names and the stages still to come) are in stages/groups.yaml. Adding a stage = adding a
folder; the server reads them when it starts.
"""
from __future__ import annotations

import importlib
from functools import lru_cache
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent
FIELD_TYPES = ("text", "int", "float", "select", "column", "textarea", "combo", "bool", "pipeline", "parts")


@lru_cache(maxsize=1)
def groups() -> list[dict]:
    """[{key, label, coming: [{key, label}]}] in sidebar / palette order"""
    g = yaml.safe_load((ROOT / "groups.yaml").read_text()) or {}
    return [{"key": x["key"], "label": x["label"], "coming": list(x.get("coming") or [])} for x in g.get("groups") or []]


def _inputs(raw: list, where: str) -> list[dict]:
    out = []
    for i in raw or []:
        if not i.get("key") or not i.get("kinds"):
            raise ValueError(f"{where}: an input needs key and kinds")
        out.append({"key": str(i["key"]), "kinds": list(i["kinds"]), "min": int(i.get("min", 1)),
                    "max": int(i.get("max", 1)), "role": i.get("role")})
    return out


def _fields(raw: list, where: str) -> list[dict]:
    out = []
    for f in raw or []:
        if not f.get("key"):
            raise ValueError(f"{where}: a field needs a key")
        t = f.get("type", "text")
        if t not in FIELD_TYPES:
            raise ValueError(f"{where}: field {f['key']}: type one of {', '.join(FIELD_TYPES)}")
        out.append({**f, "type": t, "label": f.get("label") or f["key"]})
    return out


@lru_cache(maxsize=1)
def specs() -> dict[str, dict]:
    """stage key -> its spec (stage.yaml + key, group, dir, module), in category order, then `order`, then key"""
    order = {g["key"]: i for i, g in enumerate(groups())}
    found = {}
    for f in sorted(ROOT.glob("*/*/stage.yaml")):
        d = yaml.safe_load(f.read_text()) or {}
        key = str(d.get("key") or f.parent.name)
        where = f"stages/{f.parent.parent.name}/{f.parent.name}/stage.yaml"
        if key in found:
            raise ValueError(f"{where}: stage {key} is defined twice")
        grp = str(d.get("group") or f.parent.parent.name)
        if grp not in order:
            raise ValueError(f"{where}: category {grp!r} is not in stages/groups.yaml")
        label = str(d.get("label") or key)
        found[key] = {**d, "key": key, "group": grp, "label": label, "title": str(d.get("title") or label),
                      "icon": str(d.get("icon") or "•"), "step": str(d.get("step") or key), "out": d.get("out"),
                      "order": d.get("order", 100), "hidden": bool(d.get("hidden")), "blurb": str(d.get("blurb") or "").strip(),
                      "inputs": _inputs(d.get("inputs"), where), "fields": _fields(d.get("fields"), where),
                      "templates": yaml.safe_load((f.parent / "templates.yaml").read_text()) if (f.parent / "templates.yaml").exists() else [],
                      "dir": f.parent, "module": "stages." + ".".join(f.parent.relative_to(ROOT).parts)}
    return dict(sorted(found.items(), key=lambda kv: (order[kv[1]["group"]], kv[1]["order"], kv[0])))


def spec(key: str) -> dict | None:
    return specs().get(key)


def coming() -> dict[str, dict]:
    """stages shown in the palette, not runnable yet: key -> {label, group}"""
    return {c["key"]: {"label": c["label"], "group": g["key"]} for g in groups() for c in g["coming"]}


# ---------------------------------------------------------------- a stage's code

def _owner(step: str, file: str) -> dict | None:
    """the stage that holds <file> for this step: the stage whose key is the step, else one whose step it is"""
    s = specs()
    if step in s and (s[step]["dir"] / file).exists():
        return s[step]
    return next((x for x in s.values() if x["step"] == step and (x["dir"] / file).exists()), None)


def step_module(step: str) -> str:
    """the module a job of this step runs (`python -m <it>`): a stage's run.py, else steps/<step>.py (fetch, notebook,
    flow_run: jobs of the app, not stages)"""
    o = _owner(step, "run.py")
    return f"{o['module']}.run" if o else f"steps.{step}"


def step_file(step: str) -> Path:
    o = _owner(step, "run.py")
    return o["dir"] / "run.py" if o else ROOT.parent / "steps" / f"{step}.py"


def build_module(key: str):
    """the build.py of the stage (or of the stage whose job it runs); None: the generic build"""
    sp = spec(key)
    if sp is None:
        return None
    for s in (sp, _owner(sp["step"], "build.py")):
        if s and (s["dir"] / "build.py").exists():
            return importlib.import_module(f"{s['module']}.build")
    return None


def progress_module(step: str):
    o = _owner(step, "progress.py")
    return importlib.import_module(f"{o['module']}.progress") if o else None


def generic_build(cfg: dict, inputs: dict, P: dict, out: str, spec: dict) -> tuple[dict, str]:
    """a stage without build.py: its job gets its settings (the form's fields), its inputs and the output name"""
    if spec.get("out") and not out:
        raise ValueError("save as: a name is needed")
    sp = {f["key"]: P.get(f["key"], f.get("default")) for f in spec["fields"] if f["key"] != "output"}
    sp["inputs"] = {k: [{"name": a["ref"], "kind": a["kind"], "path": a.get("path")} for a in arts]
                    for k, arts in inputs.items()}
    sp["output"] = out
    names = [a["ref"] for arts in inputs.values() for a in arts]
    return sp, f"{spec['label'].lower()} " + ", ".join(names) + (f" -> {out}" if out else "")


# ---------------------------------------------------------------- what the UI gets

def _cfg_value(cfg: dict, path: str):
    """a field's default_from: a dotted path into config.yaml; threads.<name>: the effective thread count"""
    if path.startswith("threads."):
        from deidflow import config as C
        return C.threads(cfg, path.split(".", 1)[1])
    cur = cfg
    for k in path.split("."):
        if not isinstance(cur, dict) or cur.get(k) in (None, ""):
            return None
        cur = cur[k]
    return cur


def field_default(f: dict, cfg: dict | None):
    v = _cfg_value(cfg, f["default_from"]) if cfg and f.get("default_from") else None
    return f.get("default", "") if v is None else v


def public(cfg: dict | None = None) -> dict:
    """the stage types, categories and coming stages for the UI (fields with their defaults from config.yaml)"""
    st = {}
    for k, s in specs().items():
        st[k] = {**{x: s[x] for x in ("label", "title", "group", "step", "icon", "out", "blurb", "hidden", "inputs")},
                 "fields": [{kk: vv for kk, vv in {**f, "default": field_default(f, cfg)}.items() if kk != "default_from"}
                            for f in s["fields"]],
                 **{x: s[x] for x in ("rule_type", "uploads", "annotators") if s.get(x)}}
    com = coming()
    return {"stages": st, "coming": {k: v["label"] for k, v in com.items()},
            "groups": [{"key": g["key"], "label": g["label"],
                        "stages": [k for k, s in specs().items() if s["group"] == g["key"] and not s["hidden"]],
                        "coming": [c["key"] for c in g["coming"]]} for g in groups()]}
