"""Rule-based models: the models of the Contextual parser, Regex matcher and Text matcher stages, which Build Pipeline can add to a
pipeline (as notebooks 1.2 ContextualParser and 40 / 40.1 Rule Based Entity Matchers). Each is a folder of the app home,
models/rule_based/<name>/:

  rules.yaml    the definition (what the editor changes), of one type:
    regex         RegexMatcherInternal: Java regexes over the note text; the match is the chunk, so context words go in a
                  lookbehind (?<=...) / lookahead (?=...). `parts` are named pieces used in rules as <<PART>>. Java needs
                  lookbehinds of bounded length: no * or + inside.
    contextual    ContextualParser: a token regex with prefix / suffix context words (its JSON config) and / or a dictionary;
                  one label per model
    phrases       TextMatcherInternal: a list of words / phrases
                regex and phrases models can have several labels: `label` is the default, a rule or phrase can have its own
                ({regex | phrase, label}). model: true = an uploaded fitted Spark model: its rules are inside it (no editing)
  example.txt   its own example text (Test, Build and its notebook use it)
  share/        its example notebook and download (server/rulenb.py)
  model/        the fitted Spark model, made by a build (the stage, or Build Pipeline); built.json: which definition it is of
  rules.txt | config.json (+ dictionary.csv) | phrases.csv     the annotator's own files, written by a build

The editor also takes plain content instead of YAML (convert): text lines, CSV or JSON. A Build Pipeline job gets the
expanded rules in its params, so a pipeline keeps the rules it was built with."""
from __future__ import annotations

import ast
import csv
import hashlib
import io
import json
import re
import shutil
import warnings
from pathlib import Path

import yaml

from deidflow import config as C

NAME_RE = re.compile(r"^[A-Za-z0-9_.-]{1,64}$")
LABEL_RE = re.compile(r"^[A-Za-z0-9_.-]{1,60}$")
PART_RE = re.compile(r"<<([A-Za-z_][A-Za-z0-9_]*)>>")
TYPES = ("regex", "contextual", "phrases")
CP_KEYS = {"ruleScope", "regex", "completeMatchRegex", "matchScope", "prefix", "suffix", "contextLength",
           "contextException", "exceptionDistance"}
# the True / False parameters of each annotator, by their own names (caseSensitive = setCaseSensitive):
#   (the annotator's default, what a rules.yaml without it means, the value a new model starts with)
# Contextual parser: a new model starts as the parsers of the de-id pipeline notebooks (completeContextMatch True, the rest False)
OPTIONS = {"contextual": {"caseSensitive": (False, False, False), "prefixAndSuffixMatch": (False, False, False),
                          "shortestContextMatch": (False, False, False), "optionalContextRules": (False, False, False),
                          "completeContextMatch": (False, False, True)},
           "phrases": {"caseSensitive": (True, False, False), "mergeOverlapping": (False, True, True), "enableStemmer": (False, False, False),
                       "enableLemmatizer": (False, False, False), "excludePunctuation": (True, True, True)},
           "regex": {}}
WITH = {"contextual": "Contextual parser", "regex": "Regex matcher", "phrases": "Text matcher"}
ITEM = {"regex": "regex", "phrases": "phrase"}

def rules_dir() -> Path:
    return C.place(C.load(), "rule_based")


def _files() -> dict[str, Path]:
    """name -> models/rule_based/<name>/rules.yaml"""
    return {f.parent.name: f for f in sorted(rules_dir().glob("*/rules.yaml"))}


# ---------------------------------------------------------------- rules.yaml -> a checked model

def _items(raw, kind: str, default: str) -> list[dict]:
    """rules / phrases in any of their YAML forms -> [{name, text, label}] (not checked yet)"""
    if isinstance(raw, dict):                                # {name: regex | {regex, label}}
        raw = [{"name": str(k), **(v if isinstance(v, dict) else {kind: v})} for k, v in raw.items()]
    out = []
    for i, x in enumerate(raw or [], 1):
        x = x if isinstance(x, dict) else {kind: x}
        t = x.get(kind)
        out.append({"name": str(x.get("name") or f"rule{i}"), "text": "" if t is None else str(t), "label": str(x.get("label") or default or "")})
    return out


def _item_error(typ: str, text: str, label: str) -> str | None:
    """what is wrong with one (expanded) rule or phrase, or None"""
    if not text.strip():
        return "empty"
    if "\n" in text or "\r" in text:
        return "more than one line"
    if not label:
        return "no label: give it one, or set the default label"
    if not LABEL_RE.match(label):
        return f"label {label!r}: letters, digits, _ . - only"
    if typ == "phrases":
        return "'#' is not allowed (it separates a phrase from its label)" if "#" in text else None
    try:
        _check_java(text, "regex")
    except ValueError as e:
        return str(e).removeprefix("regex: ")
    return None


def parse(text: str, name: str = "") -> dict:
    """YAML text -> a checked model: name, type, labels, items [{name, text, label}] (regex, phrases) or config + options +
    dictionary (contextual); ValueError says what is wrong"""
    try:
        rs = yaml.safe_load(text) or {}
    except yaml.YAMLError as e:
        raise ValueError(f"not valid YAML: {str(e)[:300]}") from e
    if not isinstance(rs, dict):
        raise ValueError("the definition is a YAML mapping (type, label, rules ...)")
    rs = {**rs, "name": name or rs.get("name") or ""}
    if rs["name"] and not NAME_RE.match(rs["name"]):
        raise ValueError("name: letters, digits, _ . - only")
    typ = rs.get("type")
    if typ not in TYPES:
        raise ValueError(f"type: one of {', '.join(TYPES)}")
    rs["label"] = str(rs.get("label") or "")
    if rs["label"] and not LABEL_RE.match(rs["label"]):
        raise ValueError("label: a label name such as NAME (letters, digits, _ . -)")
    opts = dict(rs.get("options") or {})
    if typ == "phrases" and "case_sensitive" in rs:          # older files
        opts.setdefault("caseSensitive", rs["case_sensitive"])
    bad = set(opts) - set(OPTIONS[typ])
    if bad:
        raise ValueError(f"options: unknown option(s) {', '.join(sorted(bad))} (allowed: {', '.join(OPTIONS[typ]) or 'none'})")
    rs["options"] = {k: bool(v) for k, v in opts.items()}
    if rs.get("model"):                                      # an uploaded fitted Spark model: its rules and labels are inside it
        rs.update(model=True, labels=[])
        return rs
    if typ == "contextual":
        cfg, d = rs.get("config") or {}, rs.get("dictionary")
        if not rs["label"]:
            raise ValueError("label: the entity this parser finds, e.g. MEDICALRECORD")
        if not isinstance(cfg, dict) or not (cfg.get("regex") or d):
            raise ValueError("config: needs a regex (the ContextualParser JSON fields), or a dictionary")
        bad = set(cfg) - CP_KEYS
        if bad:
            raise ValueError(f"config: unknown field(s) {', '.join(sorted(bad))} (allowed: {', '.join(sorted(CP_KEYS))})")
        if cfg.get("regex"):
            _compile(str(cfg["regex"]), "config.regex")
        if d:
            d = d if isinstance(d, dict) else {"content": d}
            rows = [x for x in str(d.get("content") or "").splitlines() if x.strip()]
            if not rows:
                raise ValueError("dictionary: empty")
            rs["dictionary"] = {"content": "\n".join(rows) + "\n", "delimiter": str(d.get("delimiter") or _delimiter(rows)),
                                "orientation": "vertical" if d.get("orientation") == "vertical" else "horizontal"}
        rs.update(config=cfg, labels=[rs["label"]])
        return rs
    kind = ITEM[typ]
    items = _items(rs.get("rules" if typ == "regex" else "phrases"), kind, rs["label"])
    if not items:
        raise ValueError(f"at least one {kind}")
    parts = {str(k): str(v) for k, v in (rs.get("parts") or {}).items()} if typ == "regex" else {}
    for x in items:
        x["text"] = _expand(x["text"], parts, x["name"]) if typ == "regex" else x["text"].strip()
        err = _item_error(typ, x["text"], x["label"])
        if err:
            raise ValueError(f"{x['name'] if typ == 'regex' else repr(x['text'][:60])}: {err}")
    rs.update(items=items, parts=parts, labels=list(dict.fromkeys(x["label"] for x in items)))
    return rs


def _expand(rx: str, parts: dict, where: str, depth: int = 0) -> str:
    if depth > 12:
        raise ValueError(f"{where}: <<parts>> nested too deep (a part using itself?)")

    def sub(m):
        if m.group(1) not in parts:
            raise ValueError(f"{where}: unknown part <<{m.group(1)}>> (parts: {', '.join(parts) or 'none'})")
        return _expand(parts[m.group(1)], parts, f"{where} > {m.group(1)}", depth + 1)
    return PART_RE.sub(sub, rx)


def _compile(rx: str, where: str):
    import regex
    try:
        return regex.compile(rx)
    except regex.error as e:
        raise ValueError(f"{where}: not a valid regex ({e})") from e


def _check_java(rx: str, where: str) -> None:
    """compiles it, and checks what Java needs that Python allows: a lookbehind of bounded length"""
    _compile(rx, where)
    i = 0
    while True:
        m = re.compile(r"\(\?<[=!]").search(rx, i)
        if not m:
            return
        depth, j, cls = 1, m.end(), False
        while j < len(rx) and depth:
            c = rx[j]
            if c == "\\":
                j += 2
                continue
            if cls:
                cls = c != "]"
            elif c == "[":
                cls = True
            elif c == "(":
                depth += 1
            elif c == ")":
                depth -= 1
            elif c in "*+" or (c == "{" and re.match(r"\{\d+,\}", rx[j:])):
                raise ValueError(f"{where}: a lookbehind (?<=...) / (?<!...) needs a bounded length for Java: use "
                                 f"{{0,3}} instead of * / + / {{n,}} (at character {j})")
            j += 1
        i = m.end()


def _delimiter(rows: list[str]) -> str:
    return max(("\t", ",", ";", "|"), key=lambda d: (sum(d in r for r in rows), d == ","))


# ---------------------------------------------------------------- content (text, CSV, JSON, YAML) <-> rules.yaml

HEAD = {"item": {"regex", "rule", "pattern", "phrase", "text", "term", "word", "keyword", "entity_text", "chunk"},
        "label": {"label", "entity", "tag", "type"}, "name": {"name", "id", "rule_name"}}


def _detect(content: str, typ: str) -> str:
    t = content.lstrip("\ufeff \n\r\t")
    if t[:1] in "{[":
        try:
            json.loads(t)
            return "json"
        except ValueError:
            if typ == "contextual" or re.match(r'^[\[{]\s*["\[{]', t):
                return "json"                                # meant as JSON: its error is the useful one
    if re.search(r"^(type|rules|phrases|config|parts)\s*:", t, re.M):
        return "yaml"
    if typ == "contextual":
        return "json"
    head = [x.strip().strip('"').lower() for x in re.split(r"[,;\t|]", t.splitlines()[0] if t else "")]
    return "csv" if head and head[0] and all(h in set().union(*HEAD.values()) for h in head) else "text"


def _from_text(content: str, typ: str) -> list[dict]:
    """one regex / phrase per line; its own label at the end: regex~LABEL, phrase#LABEL (or a tab and the label)"""
    sep, out = "~" if typ == "regex" else "#", []
    for n, line in enumerate(content.splitlines(), 1):
        line = line.rstrip("\r")
        if not line.strip():
            continue
        m = re.match(r"^(.*?)(?:" + sep + r"|\t)\s*([A-Za-z][A-Za-z0-9_.-]{0,59})\s*$", line)
        out.append({"line": n, "text": m.group(1) if m else line, "label": m.group(2) if m else ""})
    return out


def _from_csv(content: str, typ: str) -> list[dict]:
    """columns by their header (phrase | regex ..., label | entity ..., name); without a header: the item, then its label"""
    rows = [x for x in content.lstrip("\ufeff").splitlines() if x.strip()]
    d = _delimiter(rows[:1]) if rows and any(c in rows[0] for c in ",;\t|") else ","
    data = list(csv.reader(io.StringIO("\n".join(rows)), delimiter=d))
    head = [x.strip().lower() for x in data[0]] if data else []
    if head and all(h in set().union(*HEAD.values()) for h in head) and any(h in HEAD["item"] for h in head):
        col = {k: next((i for i, h in enumerate(head) if h in v), None) for k, v in HEAD.items()}
        data, first = data[1:], 2
    else:
        col, first = {"item": 0, "label": 1 if len(head) > 1 else None, "name": None}, 1
        head = head[:2]
    out = []
    for n, r in enumerate(data, first):
        x = {"line": n, **{k: (r[i].strip() if k != "item" else r[i]) if i is not None and i < len(r) else "" for k, i in col.items()}}
        x["text"] = x.pop("item")
        if len(r) > len(head):
            x["error"] = f"{len(r)} columns, expected {len(head)}: put a value with a {d!r} in double quotes"
        out.append(x)
    return out


def _from_json(content: str, typ: str) -> list[dict]:
    """["x", ...] · [{phrase | regex, label, name}, ...] · {"LABEL": ["x", ...]} · EntityRuler's [{label, patterns: [...]}]"""
    d = json.loads(content)
    if isinstance(d, dict) and any(k in d for k in ("rules", "phrases")):
        d = d.get("rules") or d.get("phrases")
    out = []
    if isinstance(d, dict):
        for lab, v in d.items():
            if not isinstance(v, (list, str)):
                raise ValueError(f"{lab}: expected a list of {'regexes' if typ == 'regex' else 'phrases'}")
            out += [{"text": str(x), "label": str(lab)} for x in (v if isinstance(v, list) else [v])]
    elif isinstance(d, list):
        for x in d:
            if not isinstance(x, dict):
                out.append({"text": str(x), "label": ""})
                continue
            low = {str(k).lower(): v for k, v in x.items()}
            get = lambda k: next((low[h] for h in low if h in HEAD[k]), None)   # noqa: E731,B023
            if isinstance(low.get("patterns"), list):
                out += [{"text": str(p), "label": str(get("label") or "")} for p in low["patterns"]]
            else:
                out.append({"text": str(get("item") or ""), "label": str(get("label") or ""), "name": str(get("name") or "")})
    else:
        raise ValueError("a JSON list or object is expected")
    return [{"line": i, **x} for i, x in enumerate(out, 1)]


def _dump(d: dict) -> str:
    return yaml.safe_dump(d, sort_keys=False, allow_unicode=True, width=1000)


def _to_yaml(typ: str, items: list[dict], label: str, options: dict, description: str, fmt: str) -> str:
    """checked items -> rules.yaml; made_from: the editor opens it again in that format"""
    labs = {x["label"] for x in items}
    base = label if label in labs else next(iter(labs)) if len(labs) == 1 else ""
    kind, rows = ITEM[typ], []
    for i, x in enumerate(items, 1):
        nm = x.get("name") if x.get("name") and x["name"] != f"rule{i}" else None
        rows.append(x["text"] if x["label"] == base and not nm else
                    {**({"name": nm} if nm else {}), kind: x["text"], **({"label": x["label"]} if x["label"] != base else {})})
    return _dump({"type": typ, **({"label": base} if base else {}), **({"description": description} if description else {}), "made_from": fmt,
                  **({"options": options} if options else {}), "rules" if typ == "regex" else "phrases": rows})


def _content(rs: dict, fmt: str) -> str:
    """a checked model -> its content in a format of the editor"""
    if rs["type"] == "contextual":
        return json.dumps({"entity": rs["label"], **rs["config"]}, indent=2, ensure_ascii=False)
    kind, items = ITEM[rs["type"]], rs["items"]
    names = any(not re.match(r"^rule\d+$", x["name"]) for x in items)
    if fmt == "json":
        return json.dumps([{**({"name": x["name"]} if names else {}), kind: x["text"], "label": x["label"]} for x in items], indent=1, ensure_ascii=False)
    if fmt == "csv":
        f = io.StringIO()
        w = csv.writer(f, lineterminator="\n")
        w.writerow([kind, "label"] + (["name"] if names else []))
        w.writerows([x["text"], x["label"]] + ([x["name"]] if names else []) for x in items)
        return f.getvalue()
    return "".join(f"{x['text']}{'~' if rs['type'] == 'regex' else '#'}{x['label']}\n" for x in items)


class _Json(ast.NodeTransformer):
    """true / false / null inside a Python dict (JSON habits) -> their values"""
    def visit_Name(self, n):
        v = {"true": True, "false": False, "null": None}
        return ast.copy_location(ast.Constant(v[n.id]), n) if n.id in v else n


def _repeated(keys: list, values: list) -> list[str]:
    return [f"{k} is given {keys.count(k)} times: the last one ({values[len(keys) - 1 - keys[::-1].index(k)]}) is used"
            for k in dict.fromkeys(keys) if keys.count(k) > 1]


def from_notebook(typ: str, content: str) -> dict | None:
    """a pasted notebook cell (Python, not JSON): a ContextualParser dict, or strings with rule~LABEL / phrase#LABEL lines, and
    the annotator's .setXxx(True | False) calls -> {content, format, options, notes}; None: not such a cell. Nothing is run."""
    src = "\n".join("" if re.match(r"^\s*[!%]", x) else x for x in content.strip().splitlines())
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")                  # "\d" in a plain string: Python keeps the backslash
            tree = ast.parse(src)
    except (SyntaxError, ValueError):
        return None
    sets = {}
    for n in ast.walk(tree):
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr.startswith("set") and len(n.args) == 1 \
                and isinstance(n.args[0], ast.Constant) and isinstance(n.args[0].value, bool):
            k = n.func.attr[3:4].lower() + n.func.attr[4:]
            if k in OPTIONS[typ]:
                sets[k] = n.args[0].value
    notes = []
    if any(isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr in ("setJsonPath", "setEntities", "setOutputCol") for n in ast.walk(tree)):
        sets = {**{k: v[0] for k, v in OPTIONS[typ].items()}, **sets}        # the annotator is in the cell: exactly its parameters
        notes = ["parameters of the cell: " + ", ".join(f"{k} {v}" for k, v in sets.items())] if sets else []
    if typ == "contextual":
        ds = [n for n in ast.walk(tree) if isinstance(n, ast.Dict) and any(isinstance(k, ast.Constant) and k.value in ("entity", "ruleScope") for k in n.keys)]
        if not ds:
            return None
        if len(ds) > 1:
            raise ValueError(f"{len(ds)} parsers in this cell: one model has one parser, paste them one by one")
        try:
            keys, vals = [k.value for k in ds[0].keys], [ast.literal_eval(_Json().visit(v)) for v in ds[0].values]
        except (ValueError, AttributeError):
            raise ValueError("the parser's dict uses variables: write their values into it")
        d = dict(zip(keys, vals))
        if isinstance(d.get("regex"), str) and re.search(r"\\\\[dDwWsSbB]", d["regex"]):      # r"\\d": a raw string needs one backslash
            d["regex"] = d["regex"].replace("\\\\", "\\")
            notes.append('the regex had doubled backslashes (\\\\d) in an r"..." string: read as \\d')
        if any(isinstance(n, ast.Attribute) and n.attr == "setDictionary" for n in ast.walk(tree)):
            notes.append("the cell uses a dictionary file: paste its rows into the dictionary field")
        return {"content": json.dumps(d, indent=2, ensure_ascii=False), "format": "json", "options": sets, "notes": notes + _repeated(keys, vals)}
    sep, lines = "~" if typ == "regex" else "#", []
    own = [n.args[-1].value for n in ast.walk(tree) if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)        # its delimiter
           and n.func.attr in ("setExternalRules", "setDelimiter") and n.args and isinstance(n.args[-1], ast.Constant)
           and isinstance(n.args[-1].value, str) and len(n.args[-1].value) == 1]
    seps = "[" + re.escape("".join(own)) + "]" if own else "[~#]"
    for n in sorted((n for n in ast.walk(tree) if isinstance(n, ast.Constant) and isinstance(n.value, str)), key=lambda n: (n.lineno, n.col_offset)):
        rows = [x.strip() if typ == "phrases" else x for x in n.value.splitlines() if x.strip()]
        hits = [re.match(r"^(.+)" + seps + r"([A-Za-z][A-Za-z0-9_.-]*)\s*$", x) for x in rows]
        if rows and all(hits):
            lines += [f"{m.group(1)}{sep}{m.group(2)}" for m in hits]
    if not lines and any(isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr.startswith("set") for n in ast.walk(tree)):
        raise ValueError("this notebook cell has no rules in it: paste the cell that defines them (lines like regex~LABEL)")
    return {"content": "\n".join(lines) + "\n", "format": "text", "options": sets, "notes": notes} if lines else None


def convert(typ: str, content: str, fmt: str = "auto", label: str = "", options: dict | None = None, description: str = "",
            dictionary: dict | None = None) -> dict:
    """the editor's content -> {format, yaml (None while something is wrong), rows [{line, name, text, label, error}], labels, errors,
    notes}. YAML content is kept as it is (with its comments, parts and options)"""
    if typ not in TYPES:
        raise ValueError(f"type: one of {', '.join(TYPES)}")
    content = str(content or "")
    fmt = _detect(content, typ) if fmt not in ("text", "csv", "json", "yaml") else fmt
    out = {"format": fmt, "yaml": None, "rows": [], "labels": [], "errors": [], "notes": []}
    if content.strip() and fmt != "yaml" and _json(content) is None:         # a notebook cell: the editor gets it as clean content
        try:
            nb = from_notebook(typ, content)
        except ValueError as e:
            return {**out, "errors": [str(e)]}
        if nb:
            r = convert(typ, nb["content"], nb["format"], label, {**(options or {}), **nb["options"]}, description, dictionary)
            return {**r, "clean": {"content": nb["content"], "format": nb["format"], "options": {**(options or {}), **nb["options"]}},
                    "notes": ["read from a notebook cell", *nb["notes"], *r["notes"]]}
    label, dic = str(label or "").strip(), dictionary if dictionary and str(dictionary.get("content") or "").strip() else None
    opts = {k: bool((options or {}).get(k, v[2])) for k, v in OPTIONS[typ].items()}      # every parameter, False ones too
    if not content.strip() and not (typ == "contextual" and dic):
        return {**out, "errors": ["paste or type the rules first"]}
    try:
        if fmt == "yaml":
            rs = parse(content)
            if rs["type"] != typ:
                raise ValueError(f"this is a {WITH[rs['type']]} definition (type: {rs['type']}): use that page")
            out.update(yaml=content, labels=rs["labels"], rows=[{"line": i, **x, "error": None} for i, x in enumerate(rs.get("items") or [], 1)])
            return out
        if typ == "contextual":
            if fmt != "json":
                raise ValueError("a Contextual parser is a JSON config (or YAML)")
            pairs = []
            d = json.loads(content, object_pairs_hook=lambda p: (pairs.append(p), dict(p))[1]) if content.strip() else {}
            if pairs:
                out["notes"] += _repeated([k for k, _ in pairs[-1]], [v for _, v in pairs[-1]])
            if not isinstance(d, dict):
                raise ValueError("the config is one JSON object: {\"entity\": ..., \"regex\": ...}")
            text = _dump({"type": typ, "label": str(d.pop("entity", "") or label), **({"description": description} if description else {}),
                          "made_from": "json", "config": d, **({"options": opts} if opts else {}), **({"dictionary": dic} if dic else {})})
            out.update(yaml=text, labels=parse(text)["labels"])
            return out
        rows = {"text": _from_text, "csv": _from_csv, "json": _from_json}[fmt](content, typ)
    except json.JSONDecodeError as e:
        return {**out, "errors": [f"not valid JSON{' (or a notebook cell)' if fmt == 'json' else ''}: {e.msg} (line {e.lineno}, column {e.colno})"]}
    except (ValueError, csv.Error) as e:
        return {**out, "errors": [str(e)]}
    seen, keep, dup = set(), [], 0
    for i, x in enumerate(rows, 1):
        x["text"] = x["text"] if typ == "regex" else x["text"].strip()
        x["label"], x["name"] = x["label"] or label, x.get("name") or ""
        x["error"] = x.get("error") or _item_error(typ, x["text"], x["label"])
        if (x["text"], x["label"]) in seen:
            dup += 1
            continue
        seen.add((x["text"], x["label"]))
        keep.append(x)
    n_bad = sum(bool(x["error"]) for x in keep)
    out.update(rows=keep, labels=list(dict.fromkeys(x["label"] for x in keep if x["label"])))
    if dup:
        out["notes"].append(f"{dup} repeated line{'s' if dup > 1 else ''} left out")
    if not keep:
        out["errors"].append("no rules found")
    elif n_bad:
        out["errors"].append(f"{n_bad} of {len(keep)} lines have a problem: see the table")
    else:
        out["yaml"] = _to_yaml(typ, keep, label, opts, description, fmt)
        try:
            parse(out["yaml"])
        except ValueError as e:
            out.update(yaml=None, errors=[str(e)])
    return out


def editable(text: str, fmt: str | None = None) -> dict:
    """a rules.yaml -> what the editor shows: {format, content, label, options, description, dictionary}; fmt: in that format
    (default: the one it was made from, else the YAML itself)"""
    rs = parse(text)
    fmt = fmt or rs.get("made_from") or "yaml"
    return {"format": fmt, "content": text if fmt == "yaml" else _content(rs, fmt), "label": rs["label"],
            "options": {k: rs["options"].get(k, v[1]) for k, v in OPTIONS[rs["type"]].items()},
            "description": str(rs.get("description") or ""), "dictionary": rs.get("dictionary"),
            "note": "shared parts are written out in every rule; YAML keeps them" if fmt != "yaml" and rs.get("parts") else None}


# ---------------------------------------------------------------- the models: list, save, delete, build state

def _size(rs: dict) -> tuple[int, str]:
    if rs.get("model"):
        return 1, "fitted model"
    if rs["type"] == "contextual":
        n = len(rs["dictionary"]["content"].splitlines()) if rs.get("dictionary") else 0
        return 1, "parser" + (f" + dictionary ({n} rows)" if n else "")
    n, unit = len(rs["items"]), "rule" if rs["type"] == "regex" else "phrase"
    return n, unit if n == 1 else unit + "s"


def summary(rs: dict) -> dict:
    n, unit = _size(rs)
    return {"name": rs["name"], "labels": rs["labels"], "label": ", ".join(rs["labels"]) or "from the model", "type": rs["type"],
            "description": str(rs.get("description") or ""), "size": n, "unit": unit, "uploaded": bool(rs.get("model"))}


def _job(rs: dict, d: Path) -> dict:
    """a checked model -> what a job needs to build it (steps/common.py rule_approach)"""
    job = {"name": rs["name"], "label": ", ".join(rs["labels"]), "type": rs["type"]}
    if rs.get("model"):
        return {**job, "label": "from the model", "model": str(d / "model")}
    if rs["type"] == "contextual":
        return {**job, "config": rs["config"], "options": rs["options"], **({"dictionary": rs["dictionary"]} if rs.get("dictionary") else {})}
    many = {"labels": [x["label"] for x in rs["items"]]} if len(rs["labels"]) > 1 else {}
    if rs["type"] == "regex":
        keys, rules = set(), {}
        for x in rs["items"]:                                # names are keys: a repeated one gets a number
            k, i = x["name"], 2
            while k in keys:
                k, i = f"{x['name']}_{i}", i + 1
            keys.add(k)
            rules[k] = x["text"]
        return {**job, "rules": rules, **many}
    o = dict(rs["options"])
    return {**job, "phrases": [x["text"] for x in rs["items"]], "case_sensitive": o.pop("caseSensitive", False), **({"options": o} if o else {}), **many}


def separator(regexes) -> str:
    """what separates a regex from its label in rules.txt: a character no rule uses"""
    rx = "".join(regexes)
    return next(c for c in "~§¦¤" if c not in rx)


# what a model starts with until it has its own (the made-up note of the JSL notebooks)
EXAMPLE = """Name : Hendrickson, Ora, Record date: 2093-01-13, MR #719435.
Dr. John Green, ID: 1231511863, IP 203.120.223.13.
He is a 60-year-old male was admitted to the Day Hospital for cystectomy on 01/13/93.
Patient's VIN : 1HGBH41JXMN109286, SSN #333-44-6666, Driver's license no: A334455B.
Phone (302) 786-5227, 0295 Keats Street, San Francisco, E-MAIL: smith@gmail.com."""


def example(name: str) -> str:
    """the model's own example text (example.txt, saved with it)"""
    f = rules_dir() / name / "example.txt"
    return f.read_text(encoding="utf-8") if f.exists() else EXAMPLE


def save_example(name: str, text: str) -> None:
    if name not in _files():
        raise FileNotFoundError(f"no rule-based model {name}")
    text = str(text).replace("\r\n", "\n")[:20000]
    f = rules_dir() / name / "example.txt"
    if text.strip() and text != EXAMPLE:
        f.write_text(text, encoding="utf-8")
    else:                                                    # empty, or the default: no text of its own
        f.unlink(missing_ok=True)


def model_zip(name: str) -> bytes:
    """the built (or uploaded) Spark model as a zip: <name>_model/, to load with <Class>Model.load"""
    import zipfile
    job, d = for_job([name])[0], rules_dir() / name
    if state(d, job) not in ("built", "uploaded"):
        raise ValueError(f"{name} is not built with its present rules: build it first")
    b = io.BytesIO()
    with zipfile.ZipFile(b, "w", zipfile.ZIP_DEFLATED) as z:
        for f in sorted(p for p in (d / "model").rglob("*") if p.is_file()):
            z.write(f, f"{name}_model/{f.relative_to(d / 'model')}")
    return b.getvalue()


def digest(job: dict) -> str:
    return hashlib.sha1(json.dumps({k: v for k, v in job.items() if k != "name"}, sort_keys=True).encode()).hexdigest()[:16]


def mark_built(folder: Path, job: dict) -> None:
    """after a build: which definition model/ is of"""
    (Path(folder) / "built.json").write_text(json.dumps({"digest": digest(job)}))


def state(d: Path, job: dict) -> str:
    """uploaded | built | edited (the rules changed after the build) | new (never built)"""
    if job.get("model"):
        return "uploaded"
    if not (d / "model" / "metadata").is_dir():
        return "new"
    try:
        return "built" if json.loads((d / "built.json").read_text())["digest"] == digest(job) else "edited"
    except (OSError, ValueError, KeyError):                  # built before built.json: by time
        return "built" if (d / "model" / "metadata").stat().st_mtime >= (d / "rules.yaml").stat().st_mtime else "edited"


_PIPE_COLS: dict[str, tuple[float, set]] = {}


def column(name: str) -> str:
    """the chunk column of a rule-based model in a pipeline"""
    return "entity_rules_" + re.sub(r"[^A-Za-z0-9_]", "_", name)


def _pipeline_columns(p: Path) -> set[str]:
    """the rule columns of a saved pipeline (kept until it is saved again)"""
    t = (p / "metadata").stat().st_mtime if (p / "metadata").is_dir() else 0.0
    k = str(p)
    if k not in _PIPE_COLS or _PIPE_COLS[k][0] != t:
        cols = set()
        for f in p.glob("stages/*/metadata/part-*"):
            m = re.search(r'"outputCol":"(entity_rules_[A-Za-z0-9_]+)"', f.read_text(errors="replace"))
            if m:
                cols.add(m.group(1))
        f = p / "custom.json"                                # a Custom Pipeline: its columns can have any name
        cols |= {column(r) for r in json.loads(f.read_text()).get("rules") or []} if f.exists() else set()
        _PIPE_COLS[k] = (t, cols)
    return _PIPE_COLS[k][1]


def uses(cfg: dict) -> dict[str, dict]:
    """rule-based model name -> {flows: [...], pipelines: [{name, older: saved before its last change}]}"""
    from . import flows as F
    pipes = {**C.app_outputs(cfg, "pipeline"), **C.named(cfg, "models", "pipelines")}
    flows = {}
    for f in sorted((C.HOME / "flows").glob("*.yaml")):
        try:
            nodes = F.load(f.stem)["nodes"]
        except Exception:                                    # noqa: BLE001
            continue
        for n in nodes:
            if n.get("kind") == "rule_based":
                flows.setdefault(str(n.get("ref")), set()).add(f.stem)
            for r in (n.get("params") or {}).get("rules") or [] if n.get("stage") == "build_pipeline" else []:
                flows.setdefault(str(r), set()).add(f.stem)
    out = {}
    files = _files()
    for name, f in files.items():
        ps, was = [], f.parent / "aliases.json"              # earlier names, unless another model has that name now
        cols = {column(n) for n in [name, *(json.loads(was.read_text()) if was.exists() else [])] if n == name or n not in files}
        for pn, p in pipes.items():
            p = Path(p)
            if p.is_dir() and cols & _pipeline_columns(p):
                ps.append({"name": pn, "older": (p / "metadata").stat().st_mtime < f.stat().st_mtime})
        out[name] = {"flows": sorted(flows.get(name, ())), "pipelines": ps}
    return out


def listing() -> list[dict]:
    out = []
    for name, f in _files().items():
        try:
            rs = parse(f.read_text(), name)
            out.append({**summary(rs), "state": state(f.parent, _job(rs, f.parent)), "changed": f.stat().st_mtime, "error": None})
        except (ValueError, OSError) as e:
            m = re.search(r"^type:\s*(\w+)", f.read_text(errors="replace"), re.M)
            out.append({"name": name, "error": str(e), "label": "", "labels": [], "type": m.group(1) if m else "", "description": "", "size": 0,
                        "unit": "", "uploaded": False, "state": "error", "changed": f.stat().st_mtime})
    return out


def get(name: str) -> dict:
    files = _files()
    if name not in files:
        raise FileNotFoundError(f"no rule-based model {name}")
    text = files[name].read_text()
    try:
        info, err, ed = summary(parse(text, name)), None, editable(text)
    except ValueError as e:
        info, err, ed = {"name": name}, str(e), {"format": "yaml", "content": text, "label": "", "options": {}, "description": "", "dictionary": None, "note": None}
    return {**info, "yaml": text, "error": err, "edit": ed, "example": example(name), "path": str(files[name])}


def save(name: str, text: str, new: bool = False) -> dict:
    if not NAME_RE.match(name):
        raise ValueError("name: letters, digits, _ . - only (up to 64)")
    rs = parse(text, name)                                   # only a valid definition is saved
    d = rules_dir() / name
    if new and d.exists():
        raise ValueError(f"there is already a rule-based model named {name}")
    if not new and (d / "rules.yaml").exists():
        try:
            old = parse((d / "rules.yaml").read_text(), name)
        except ValueError:
            old = {}
        if bool(old.get("model")) != bool(rs.get("model")):
            raise ValueError("an uploaded Spark model cannot become a rule list (or the other way round): make a new model")
    if rs.get("model") and not (d / "model" / "metadata").is_dir():
        raise ValueError("model: true is for uploaded Spark models: upload its zip")
    d.mkdir(parents=True, exist_ok=True)
    (d / "rules.yaml").write_text(text)
    return get(name)


def delete(name: str) -> bool:
    d = rules_dir() / name
    if not NAME_RE.match(name) or not (d / "rules.yaml").exists():
        raise FileNotFoundError(f"no rule-based model {name}")
    shutil.rmtree(d)                                         # its definition, rule file and fitted model
    return True


def for_job(names: list[str]) -> list[dict]:
    """the expanded definitions a job needs (so a pipeline keeps the rules it was built with)"""
    files, out = _files(), []
    for name in names:
        if name not in files:
            raise ValueError(f"rule-based model {name}: not found")
        try:
            rs = parse(files[name].read_text(), name)
        except ValueError as e:
            raise ValueError(f"rule-based model {name}: {e}") from e
        job = _job(rs, files[name].parent)
        if job.get("model") and not Path(job["model"], "metadata").is_dir():
            raise ValueError(f"rule-based model {name}: its model folder is missing")
        out.append(job)
    return out


def test_job(text: str | None, name: str | None) -> dict:
    """what ▶ Test runs: a definition (YAML text, saved or not), or the saved model `name`"""
    if text:
        rs = parse(text)
        if rs.get("model"):
            raise ValueError("an uploaded model is tested from the list")
        return {**_job(rs, Path()), "name": "test"}
    return for_job([str(name or "")])[0]


# ---------------------------------------------------------------- upload: a zip's files -> a rule-based model

MODEL_TYPES = {"ContextualParserModel": "contextual", "RegexMatcherInternalModel": "regex", "TextMatcherInternalModel": "phrases"}


def spark_class(d: Path) -> str | None:
    """the class of a saved Spark stage (a folder with metadata/part-*), without its package"""
    for f in sorted((Path(d) / "metadata").glob("part-*")):
        try:
            return str(json.loads(f.read_text().splitlines()[0])["class"]).rsplit(".", 1)[-1]
        except (ValueError, KeyError, IndexError, OSError):
            continue
    return None


def from_files(folder: Path, name: str, want: str | None = None) -> list[str]:
    """an unpacked upload -> a model in models/rule_based; returns [its name]. It can hold, in this order:
      rules.yaml (or one .yaml)     a definition of the app (its fitted model is built again)
      a saved Spark model           ContextualParserModel / RegexMatcherInternalModel / TextMatcherInternalModel, used as it is
      .json (+ a .csv / .tsv)       a ContextualParser config (+ its dictionary), or a rule / phrase list
      .txt / .csv                   a rule / phrase list (see convert)
    want: only this type (the page it was uploaded on)"""
    files = sorted(p for p in folder.rglob("*") if p.is_file() and not p.name.startswith("."))
    saved = [d for d in sorted(folder.rglob("metadata")) if d.is_dir() and spark_class(d.parent)]
    models = [d.parent for d in saved if spark_class(d.parent) in MODEL_TYPES]
    free = [p for p in files if not any(d.parent in p.parents for d in saved)]          # not a saved model's own files
    own = [p for p in free if p.name == "example.txt"]
    free = [p for p in free if p not in own]
    yamls = [p for p in free if p.suffix.lower() in (".yaml", ".yml")]
    yamls = [p for p in yamls if p.name == "rules.yaml"] or yamls
    model = None
    if len(yamls) > 1 or (not yamls and len(models) > 1):
        raise ValueError(f"{len(yamls) or len(models)} models found: upload them one by one")
    if yamls:
        text = yamls[0].read_text(encoding="utf-8")
        if parse(text, name).get("model"):
            if not models:
                raise ValueError("rules.yaml says model: true, but there is no saved Spark model next to it")
            model = models[0]
    elif models:
        model = models[0]
        cls = spark_class(model)
        text = _dump({"type": MODEL_TYPES[cls], "model": True, "description": f"uploaded {cls}: its rules and labels are in the model"})
    else:
        js, txt = ([p for p in free if p.suffix.lower() in x] for x in ((".json",), (".txt", ".csv", ".tsv")))
        if saved and not js and not txt:
            raise ValueError(f"the saved Spark model is a {spark_class(saved[0].parent)}: expected a ContextualParserModel, RegexMatcherInternalModel "
                             "or TextMatcherInternalModel")
        main = js[0] if len(js) == 1 and len(txt) <= 1 else txt[0] if len(txt) == 1 and not js else None
        if main is None:
            raise ValueError("no rule-based model found: a saved Spark model, rules.yaml, or one .json, .csv or .txt file with the rules")
        body = main.read_text(encoding="utf-8")
        is_cp = main in js and isinstance(_json(body), dict) and bool(set(_json(body)) & (CP_KEYS | {"entity"}))
        if want is None and not is_cp and main not in js:
            want = "regex" if re.search(r"~[A-Za-z0-9_.-]+\s*$", body.strip().splitlines()[0] if body.strip() else "") else "phrases"
        r = convert("contextual" if is_cp else want or "phrases", body, description=f"uploaded {main.name}",
                    dictionary={"content": txt[0].read_text(encoding="utf-8")} if is_cp and txt else None)
        if not r["yaml"]:
            first = next((f"line {x['line']}: {x['error']}" for x in r["rows"] if x.get("error")), "")
            raise ValueError(f"{main.name}: {'; '.join(r['errors'])}" + (f" ({first})" if first else ""))
        text = r["yaml"]
    rs = parse(text, name)
    if want and rs["type"] != want:
        raise ValueError(f"this is a {WITH[rs['type']]} model: upload it on the {WITH[rs['type']]} page")
    if (rules_dir() / name).exists():
        raise ValueError(f"there is already a rule-based model named {name}")
    if model is not None:
        shutil.copytree(model, rules_dir() / name / "model")
        (rules_dir() / name / "rules.yaml").write_text(text)
    else:
        save(name, text, new=True)
    if own:                                                  # a model's download from this app: its example text too
        save_example(name, own[0].read_text(encoding="utf-8"))
    return [name]


def _json(text: str):
    try:
        return json.loads(text)
    except ValueError:
        return None
