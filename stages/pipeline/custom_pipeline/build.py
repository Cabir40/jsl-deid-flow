"""Custom Pipeline: its list of stages (annotators.yaml part of stage.yaml) + the models they use -> its job params.

A stage of the list: {type, in: {input: column | [columns]}, out: its column, set: {setting: value}, model: {kind, ref, source},
more: "parameter: value" lines}. The job gets the same list, each stage with args (its settings as Python values), and models
{"kind:ref": what the job needs to load it}."""
from __future__ import annotations

import ast
import re

from deidflow import pretrained as PT

COL_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]{0,99}$")
PARAM_RE = re.compile(r"^[a-z][A-Za-z0-9]{1,60}$")
FIXED = {"inputCol", "inputCols", "outputCol", "explodeSplits", "explodeSentences", "lazyAnnotator"}   # the list's columns; one row per note


def key(m: dict) -> str:
    return f"{m.get('kind')}:{m.get('ref')}"


def rename_model(params: dict, kind: str, old: str, new: str) -> None:
    """a model got another name: the stages that use it (server/rename.py, server/notebook.py)"""
    for s in (params or {}).get("stages") or []:
        if isinstance(s, dict) and (s.get("model") or {}).get("kind") == kind and s["model"].get("ref") == old:
            s["model"] = {**s["model"], "ref": new}


def on(x: dict, settings: dict) -> bool:
    return all(settings.get(k) in v for k, v in (x.get("show_if") or {}).items())


def settings_of(t: dict, s: dict) -> dict:
    return {f["key"]: f.get("default") if (s.get("set") or {}).get(f["key"]) is None else s["set"][f["key"]] for f in t.get("fields") or []}


def reads_token(a: dict | None, hub: dict) -> bool:
    """does this model read tokens: ModernBERT, FlashBERT, the multitask models and regex matchers read the text alone"""
    if not a or a["kind"] == "bert" or (a["kind"] == "rule_based" and str(a.get("detail") or "").startswith("regex")):
        return False
    return not (a["kind"] == "pretrained" and (PT.type_of(hub.get(a["ref"], "")) or ("",))[0] in ("flashbert", "multitask", "hub_regex"))


def _labels(text, what: str) -> list[str]:
    from server import labels as LB
    out = [x.strip() for x in str(text or "").replace("\n", ",").split(",") if x.strip()]
    for x in out:
        if not LB.LABEL_RE.match(x):
            raise ValueError(f"{what}: {x!r} is not a label name")
    return list(dict.fromkeys(out))


def _rename(text, what: str) -> dict[str, str]:
    from server import labels as LB
    out = {}
    for line in filter(str.strip, str(text or "").splitlines()):
        a, sep, b = (x.strip() for x in line.partition(":"))
        if not sep or not LB.LABEL_RE.match(a) or not LB.LABEL_RE.match(b):
            raise ValueError(f"{what}: {line.strip()!r}: write LABEL: NEW_LABEL")
        if a in out:
            raise ValueError(f"{what}: {a} is listed twice")
        out[a] = b
    return out


def _value(f: dict, v):
    """a setting as the annotator's Python value; None: not set"""
    k = f["key"]
    if f.get("as") == "list":
        return _labels(v, k) or None
    if f.get("as") == "dict":
        return _rename(v, k) or None
    if f.get("as") == "lines":
        return [x for x in str(v or "").splitlines() if x] or None
    if f["type"] == "bool":
        return v is True or str(v).lower() == "true"
    if f["type"] == "select":
        if v not in f["options"]:
            raise ValueError(f"{k}: {v!r} is not one of {', '.join(f['options'])}")
        return v
    v = f.get("default") if v == "" else v
    if v in (None, ""):
        return None
    if f["type"] in ("int", "float"):
        try:
            v = int(v) if f["type"] == "int" else float(v)
        except (TypeError, ValueError):
            raise ValueError(f"{k}: a {'whole ' if f['type'] == 'int' else ''}number")
        lo, hi = f.get("range") or (v, v)
        if not lo <= v <= hi:
            raise ValueError(f"{k}: between {lo} and {hi}")
    return v


def _more(text) -> dict:
    """other parameters, one per line: name: value (a Python / JSON value, else a text)"""
    out = {}
    for line in filter(str.strip, str(text or "").splitlines()):
        k, sep, v = (x.strip() for x in line.partition(":"))
        if not sep or not PARAM_RE.match(k) or not v:
            raise ValueError(f"other parameters: {line.strip()!r}: write parameter: value, e.g. geoConsistency: True")
        if k in FIXED:
            raise ValueError(f"other parameters: {k} is not for here (the stage's columns are set above; every note stays one row)")
        try:
            out[k] = ast.literal_eval({"true": "True", "false": "False"}.get(v, v))
        except (ValueError, SyntaxError):
            out[k] = v
    return out


def check(stages: list, types: dict, arts: dict, hub: dict) -> list[str]:
    """what is wrong with the list, as "stage 3 · Tokenizer: ..." (same rules as web/src/pipeline.ts)"""
    bad, made, seen = [], {}, set()                          # made: column -> (type, the text a token column is of)
    for i, s in enumerate(stages, 1):
        t = types.get(s.get("type")) if isinstance(s, dict) else None
        if not t:
            bad.append(f"stage {i}: unknown annotator {s.get('type') if isinstance(s, dict) else s!r}")
            continue
        say = lambda msg: bad.append(f"stage {i} · {t.get('title') or s['type']}: {msg}")   # noqa: E731, B023
        sets, ins, model = settings_of(t, s), s.get("in") or {}, None
        if t.get("kinds"):
            m = s.get("model") or {}
            model = arts.get(key(m))
            if m.get("kind") not in t["kinds"] or not m.get("ref"):
                say("choose a model")
            elif not model:
                say(f"{m['ref']} is not connected")
            elif m["kind"] == "pretrained" and ((PT.type_of(hub.get(m["ref"], "")) or ("",))[0] in PT.RULES) != (s["type"] == "rules"):
                say(f"{m['ref']} is not {'a rule' if s['type'] == 'rules' else 'an NER'} model")
            elif key(m) in seen:
                say(f"{m['ref']} is used twice")
            seen.add(key(m))
        for r in t.get("reads") or []:
            if not on(r, sets) or (t.get("kinds") and r["key"] == "token" and not reads_token(model, hub)):
                continue
            cols = ins.get(r["key"])
            cols = cols if isinstance(cols, list) else [cols] if cols else []
            if not cols:
                say(f"no {r['type']} column as input")
            if len(set(cols)) < len(cols):
                say("the same input twice")
            for c in cols:
                if c not in made:
                    say(f"input {c}: no stage above makes it")
                elif made[c][0] != r["type"]:
                    say(f"input {c} is a {made[c][0]} column, not {r['type']}")
                elif r["key"] == "token" and any(x["key"] == "text" for x in t["reads"]) and made[c][1] != ins.get("text"):
                    say(f"{c} holds the tokens of {made[c][1]}, not of {ins.get('text')}")
        out = s.get("out")
        if not COL_RE.match(str(out or "")) or out == "text":
            say(f"{out!r} is not a column name (letters, digits, _)")
        elif out in made:
            say(f"output {out}: a stage above makes it already")
        else:
            made[out] = (t["makes"], ins.get("text") if t["makes"] == "token" else None)
    if made.get("ner_chunk", ("",))[0] != "chunk":
        bad.append("no stage makes the chunk column ner_chunk: Prediction and evaluation read it")
    for k, a in arts.items():
        if k not in seen:
            bad.append(f"{a['ref']} is connected, but no stage uses it")
    return bad


def _spec() -> dict:
    import stages as REG
    return REG.spec("custom_pipeline")


def _stages(P: dict, spec: dict) -> list:
    v = P.get("stages")
    return v if isinstance(v, list) else next(f["default"] for f in spec["fields"] if f["key"] == "stages")


def missing(inputs: dict, P: dict) -> list[str]:
    from deidflow import config as C
    spec = _spec()
    return check(_stages(P, spec), spec["annotators"], {key(a): a for arts in inputs.values() for a in arts},
                 C.load()["models"].get("pretrained") or {})


def build(cfg: dict, inputs: dict, P: dict, out: str, spec: dict) -> tuple[dict, str]:
    if not out:
        raise ValueError("save as: a name is needed")
    from deidflow import config as C
    there = C.place(cfg, "pipeline", out, make=False)
    if there.exists() and not (there / "custom.json").exists():
        raise ValueError(f"save as: {out} is a pipeline that was not made here (Build Pipeline, or copied in): choose another name")
    hub, arts = cfg["models"].get("pretrained") or {}, {key(a): a for x in inputs.values() for a in x}
    types, stages, models = spec["annotators"], [], {}
    for i, s in enumerate(_stages(P, spec), 1):              # missing() has checked the columns and the models
        t = types[s["type"]]
        try:
            sets = settings_of(t, s)
            args = {f["key"]: _value(f, sets[f["key"]]) for f in t.get("fields") or [] if on(f, sets) and not t.get("kinds")}
            if s["type"] == "InternalDocumentSplitter" and args["splitMode"] == "recursive" and args["chunkOverlap"] >= args["chunkSize"]:
                raise ValueError("chunkOverlap: smaller than chunkSize")
            args = {k: v for k, v in args.items() if v is not None}
            if t.get("kinds"):
                models[key(s["model"])] = _model(cfg, arts[key(s["model"])], hub, sets, t)
            else:
                args.update(_more(s.get("more")))
        except ValueError as e:
            raise ValueError(f"stage {i} · {t.get('title') or s['type']}: {e}") from e
        stages.append({**s, "args": args})
    if sum(PT.type_of(m.get("pretrained") or "") == PT.type_of("zeroshot_multitask") for m in models.values()) > 1:
        raise ValueError("only one zero-shot multitask model fits in a pipeline")
    names = [s["args"]["model"] for s in stages if s["type"] == "MedicalNerModel"] + [m["name"] for m in models.values()]
    return {"output": out, "stages": stages, "models": models, "example": str(P.get("example") or "").strip()}, \
        f"custom pipeline {out} ({len(stages)} stages: {', '.join(names[:4])}{f' + {len(names) - 4} more' if len(names) > 4 else ''})"


def _model(cfg: dict, a: dict, hub: dict, sets: dict, t: dict) -> dict:
    """what the job needs to load a model"""
    if a["kind"] == "rule_based":
        from server import rules as RU
        return {"name": a["ref"], "rules": RU.for_job([a["ref"]])[0]}
    if a["kind"] == "pretrained":
        if a["ref"] not in hub:
            raise ValueError(f"{a['ref']}: no such pretrained model (Data & models)")
        name = PT.check(hub[a["ref"]])
        return {"name": a["ref"], "pretrained": name, **(PT.zero_shot_params(name, sets, t) if PT.needs_labels(name) else {}),
                **(_converter(sets, t) if PT.type_of(name)[0] in ("ner", "bert_ner") else {})}
    if not a.get("path"):
        raise ValueError(f"{a['ref']}: no folder for this model")
    if a["kind"] == "ner":
        return {"name": a["ref"], "path": a["path"], **_converter(sets, t)}
    conf = _value({"key": "min confidence", "type": "float", "default": 0, "range": [0, 1]}, sets["min_conf"])
    return {"name": a["ref"], "path": a["path"], "bert": True, "min_conf": conf}


def _converter(sets: dict, t: dict) -> dict:
    """the settings of an NER model's NerConverterInternal"""
    c = {f["key"]: _value(f, sets[f["key"]]) for f in t["fields"] if f.get("for") == ["ner"]}
    c = {k: v for k, v in c.items() if v is not None}
    return {"converter": c} if c else {}
