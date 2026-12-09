"""Rule sets: rule-based NER stages that Build Pipeline can add to a pipeline (as notebooks 1.2 ContextualParser and 40
Rule Based Entity Matchers). One YAML file per rule set, of one of three types:

  regex       RegexMatcherInternal: Java regexes over the note text; the match is the chunk, so context words go in a
              lookbehind (?<=...) / lookahead (?=...). `parts` are named pieces used in rules as <<PART>> (e.g. one
              NAME pattern shared by every cue rule). Java needs lookbehinds of bounded length: no * or + inside.
  contextual  ContextualParser: a token regex with prefix / suffix context words (its JSON config), for one-token
              entities such as IDs.
  phrases     TextMatcherInternal: an exact list of words / phrases.

Every chunk gets the rule set's `label`. Each rule set is a folder of the app home, models/rule_based/<name>/: its
rules.yaml (the definition), and the annotator file (rules.txt | config.json | phrases.csv) and fitted model (model/)
a Build Pipeline job saves there, to load them in a notebook as well. The sets in the repo's models/rule_based are
"built-in" (copied into a separate app home on the first start); a Build Pipeline job gets the expanded sets in its
params, so a pipeline keeps the rules it was built with.
"""
from __future__ import annotations

import re
import shutil
from pathlib import Path

import yaml

from deidflow import config as C

SHIPPED = C.APP_DIR / "models" / "rule_based"       # the rule sets in the repo (copied into a separate app home once)
NAME_RE = re.compile(r"^[A-Za-z0-9_.-]{1,64}$")
LABEL_RE = re.compile(r"^[A-Za-z0-9_.-]{1,60}$")
PART_RE = re.compile(r"<<([A-Za-z_][A-Za-z0-9_]*)>>")
TYPES = ("regex", "contextual", "phrases")
CP_KEYS = {"ruleScope", "regex", "completeMatchRegex", "matchScope", "prefix", "suffix", "contextLength",
           "contextException", "exceptionDistance"}
CP_OPTIONS = {"caseSensitive", "prefixAndSuffixMatch", "completeContextMatch", "shortestContextMatch", "optionalContextRules"}

TEMPLATES = {
    "regex": """# RegexMatcherInternal: one Java regex per rule; the match is the chunk.
# Put context words in a lookbehind (?<=...) or lookahead (?=...): they are not part of the chunk.
# Java needs a bounded lookbehind: use \\s{1,3}, not \\s+ or \\s*, inside (?<=...).
label: MY_LABEL
type: regex
description: what it finds
parts:                     # named pieces, used in rules as <<NAME>>
  WORD: '[A-Z][a-z]{1,30}'
rules:
  after_cue: '(?<=\\b(?i:cue|other cue)\\s?:?\\s{1,3})<<WORD>>'
""",
    "contextual": """# ContextualParser: the regex is matched token by token; prefix / suffix words must be within contextLength
# characters. Best for one-token entities (IDs, codes). See notebook 1.2 for every field.
label: MY_LABEL
type: contextual
description: what it finds
config:
  ruleScope: sentence
  matchScope: token
  completeMatchRegex: 'true'
  regex: '\\d{6,10}'
  prefix: [account, acct]
  suffix: []
  contextLength: 30
  contextException: []
  exceptionDistance: 10
options:
  caseSensitive: false
  prefixAndSuffixMatch: false
  shortestContextMatch: true
  optionalContextRules: false
""",
    "phrases": """# TextMatcherInternal: exact words / phrases (one chunk per match).
label: MY_LABEL
type: phrases
description: what it finds
case_sensitive: false
phrases:
  - first phrase
  - second phrase
""",
}


def rules_dir() -> Path:
    """models/rule_based: one folder per rule set (rules.yaml + the rule file and fitted model Build Pipeline saves)"""
    return C.place(C.load(), "rule_based")


def _files() -> dict[str, tuple[Path, str]]:
    """name -> (models/rule_based/<name>/rules.yaml, "built-in" | "yours"); built-in = one that ships with the app"""
    d = rules_dir()
    return {f.parent.name: (f, "built-in" if (SHIPPED / f.parent.name / "rules.yaml").exists() else "yours")
            for f in sorted(d.glob("*/rules.yaml"))}


def parse(text: str, name: str = "") -> dict:
    """YAML text -> a checked rule set; ValueError says what is wrong"""
    try:
        rs = yaml.safe_load(text) or {}
    except yaml.YAMLError as e:
        raise ValueError(f"not valid YAML: {str(e)[:300]}") from e
    if not isinstance(rs, dict):
        raise ValueError("a rule set is a YAML mapping (label, type, ...)")
    rs = {**rs, "name": name or rs.get("name") or ""}
    if rs["name"] and not NAME_RE.match(rs["name"]):
        raise ValueError("name: letters, digits, _ . - only")
    if rs.get("type") not in TYPES:
        raise ValueError(f"type: one of {', '.join(TYPES)}")
    if not LABEL_RE.match(str(rs.get("label") or "")):
        raise ValueError("label: a label name such as NAME (letters, digits, _ . -)")
    rs["label"] = str(rs["label"])
    if rs["type"] == "regex":
        rules = rs.get("rules")
        if isinstance(rules, list):
            rules = {f"rule{i + 1}": r for i, r in enumerate(rules)}
        if not isinstance(rules, dict) or not rules:
            raise ValueError("rules: at least one regex (a mapping rule_name: regex)")
        rs["rules"] = {str(k): str(v) for k, v in rules.items()}
        rs["parts"] = {str(k): str(v) for k, v in (rs.get("parts") or {}).items()}
        rs["expanded"] = {k: _expand(v, rs["parts"], k) for k, v in rs["rules"].items()}
        for k, rx in rs["expanded"].items():
            _check_java(rx, k)
    elif rs["type"] == "contextual":
        cfg = rs.get("config") or {}
        if not isinstance(cfg, dict) or not cfg.get("regex"):
            raise ValueError("config: needs at least a regex (the ContextualParser JSON fields)")
        bad = set(cfg) - CP_KEYS
        if bad:
            raise ValueError(f"config: unknown field(s) {', '.join(sorted(bad))} (allowed: {', '.join(sorted(CP_KEYS))})")
        _compile(str(cfg["regex"]), "config.regex")
        opts = rs.get("options") or {}
        bad = set(opts) - CP_OPTIONS
        if bad:
            raise ValueError(f"options: unknown option(s) {', '.join(sorted(bad))} (allowed: {', '.join(sorted(CP_OPTIONS))})")
        rs["config"], rs["options"] = cfg, {k: bool(v) for k, v in opts.items()}
    else:
        ph = [str(p).strip() for p in rs.get("phrases") or [] if str(p).strip()]
        if not ph:
            raise ValueError("phrases: at least one word or phrase")
        if any("#" in p for p in ph):
            raise ValueError("phrases: '#' is not allowed in a phrase")
        rs["phrases"], rs["case_sensitive"] = ph, bool(rs.get("case_sensitive", False))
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
    if "~" in rx:
        raise ValueError(f"{where}: '~' is not allowed (it separates a rule from its label)")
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


def summary(rs: dict) -> dict:
    n = len(rs["rules"]) if rs["type"] == "regex" else len(rs["phrases"]) if rs["type"] == "phrases" else 1
    return {"name": rs["name"], "label": rs["label"], "type": rs["type"], "description": str(rs.get("description") or ""),
            "size": n, "unit": {"regex": "rules", "phrases": "phrases", "contextual": "parser"}[rs["type"]]}


def listing() -> list[dict]:
    out = []
    for name, (f, src) in _files().items():
        try:
            out.append({**summary(parse(f.read_text(), name)), "source": src, "error": None})
        except (ValueError, OSError) as e:
            out.append({"name": name, "source": src, "error": str(e), "label": "", "type": "", "description": "", "size": 0})
    return out


def get(name: str) -> dict:
    files = _files()
    if name not in files:
        raise FileNotFoundError(f"no rule set {name}")
    f, src = files[name]
    text = f.read_text()
    try:
        info, err = summary(parse(text, name)), None
    except ValueError as e:
        info, err = {"name": name}, str(e)
    return {**info, "source": src, "yaml": text, "error": err, "builtin": src == "built-in", "path": str(f)}


def save(name: str, text: str) -> dict:
    if not NAME_RE.match(name):
        raise ValueError("name: letters, digits, _ . - only")
    parse(text, name)                                    # only a valid rule set is saved
    d = rules_dir() / name
    d.mkdir(parents=True, exist_ok=True)
    (d / "rules.yaml").write_text(text)
    return get(name)


def delete(name: str) -> bool:
    d = rules_dir() / name
    if not NAME_RE.match(name) or not (d / "rules.yaml").exists() or (SHIPPED / name / "rules.yaml").exists():
        raise FileNotFoundError(f"{name}: not one of your rule sets (built-in sets cannot be deleted)")
    shutil.rmtree(d)                                     # its rules.yaml, rule file and fitted model
    return True


def for_job(names: list[str]) -> list[dict]:
    """the expanded rule sets a Build Pipeline job needs (so the pipeline keeps the rules it was built with)"""
    files, out = _files(), []
    for name in names:
        if name not in files:
            raise ValueError(f"rule set {name}: not found")
        try:
            rs = parse(files[name][0].read_text(), name)
        except ValueError as e:
            raise ValueError(f"rule set {name}: {e}") from e
        job = {"name": name, "label": rs["label"], "type": rs["type"]}
        if rs["type"] == "regex":
            job["rules"] = rs["expanded"]
        elif rs["type"] == "contextual":
            job["config"], job["options"] = rs["config"], rs["options"]
        else:
            job["phrases"], job["case_sensitive"] = rs["phrases"], rs["case_sensitive"]
        out.append(job)
    return out


def test(text: str, sample: str, name: str = "") -> dict:
    """a rule set (YAML text, saved or not) on a sample text, in Python (regex and phrases; the Java matcher gives the
    same spans for these rules). ContextualParser needs Spark: Build Pipeline's example note shows its chunks."""
    import regex
    rs = parse(text, name)
    spans = []
    if rs["type"] == "regex":
        for k, rx in rs["expanded"].items():
            for m in regex.finditer(rx, sample):
                if m.end() > m.start():
                    spans.append({"start": m.start(), "end": m.end(), "label": rs["label"], "text": m.group(0), "source": k})
    elif rs["type"] == "phrases":
        flags = 0 if rs["case_sensitive"] else regex.IGNORECASE
        for p in rs["phrases"]:
            for m in regex.finditer(r"(?<![\w])" + regex.escape(p) + r"(?![\w])", sample, flags):
                spans.append({"start": m.start(), "end": m.end(), "label": rs["label"], "text": m.group(0), "source": p})
    else:
        return {"spans": [], "note": "a ContextualParser runs in Spark: build a pipeline with it and look at its example note"}
    by = {}
    for s in sorted(spans, key=lambda s: (s["start"], -s["end"])):  # the same span from several rules: once
        k = (s["start"], s["end"])
        if k in by:
            by[k]["source"] += f", {s['source']}"
        else:
            by[k] = s
    return {"spans": list(by.values()), "note": None}
