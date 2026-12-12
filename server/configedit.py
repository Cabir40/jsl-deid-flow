"""Edit config.yaml from the app: structured changes (set / rename / delete a key, keeping the file's comments and
layout: ruamel round-trip) or the whole text. Every save is validated first (a broken config never reaches the file),
refuses to overwrite a file that changed on disk since it was read, and keeps the previous file in
<app home>/config_backups/ (newest 20)."""
from __future__ import annotations

import re
import shutil
import time
from io import StringIO
from pathlib import Path

import yaml
from ruamel.yaml import YAML
from ruamel.yaml.comments import CommentedMap

from deidflow import config as C

BACKUPS = C.HOME / "config_backups"
KEEP = 20
NAME_RE = re.compile(r"^[A-Za-z0-9_.-]{1,80}$")
MEM_RE = re.compile(r"^\d+(\.\d+)?[kKmMgGtT]?$")
ENTRY_SECTIONS = [("data", "notes"), ("data", "conll"), ("data", "preannotation"), ("data", "alab"),
                  ("models", "pipelines"), ("models", "bert"), ("models", "base_pipelines"), ("models", "pretrained")]


def _yaml() -> YAML:
    y = YAML()
    y.preserve_quotes = True
    y.width = 4096                        # never re-wrap long lines
    y.indent(mapping=2, sequence=4, offset=2)
    return y


def state(path: Path) -> dict:
    text = path.read_text()
    return {"path": str(path), "raw": text, "mtime": path.stat().st_mtime, "values": yaml.safe_load(text) or {},
            "backups": backups()}


def problems(d) -> list[str]:
    """what is wrong with a config (plain dict from the file)"""
    if not isinstance(d, dict):
        return ["the file must be a YAML mapping (key: value lines)"]
    out = []
    sp = d.get("spark") or {}
    if not isinstance(sp, dict):
        out.append("spark: must be a mapping")
        sp = {}
    dm = str(sp.get("driver_memory") or "").strip()
    if dm and dm.lower() != "auto" and not MEM_RE.match(dm) and not re.fullmatch(r"(100|[1-9]\d?)(\.\d+)?%", dm):
        out.append(f"spark.driver_memory: {dm!r}: auto, a share of the RAM like 80%, or a size like 200G or 16000M")
    rep = sp.get("repartition")
    if rep not in (None, "", "auto") and not re.fullmatch(r"\d+", str(rep)):
        out.append(f"spark.repartition: auto or a number, not {rep!r}")
    if sp.get("params") is not None and not isinstance(sp.get("params"), dict):
        out.append("spark.params: must be a mapping (setting: value)")
    th = d.get("threads") or {}
    if not isinstance(th, dict):
        out.append("threads: must be a mapping")
        th = {}
    for k, v in th.items():
        if k not in C.THREAD_DEFAULTS:
            out.append(f"threads.{k}: unknown setting (known: {', '.join(C.THREAD_DEFAULTS)})")
        elif k == "onnx" and str(v) != "auto" and not re.fullmatch(r"\d+", str(v)):
            out.append(f"threads.onnx: auto or a number, not {v!r}")
        elif k != "onnx" and not re.fullmatch(r"\d+", str(v)):
            out.append(f"threads.{k}: a number (0 = automatic), not {v!r}")
    split = (d.get("data") or {}).get("split") or {}
    if isinstance(split, dict) and split.get("test_size") is not None:
        try:
            ts = float(split["test_size"])
            if not 0 < ts < 1:
                raise ValueError
        except (TypeError, ValueError):
            out.append(f"data.split.test_size: a fraction between 0 and 1, not {split['test_size']!r}")
    for sec, sub in ENTRY_SECTIONS:
        m = (d.get(sec) or {}).get(sub) if isinstance(d.get(sec), dict) else None
        if m is None:
            continue
        if not isinstance(m, dict):
            out.append(f"{sec}.{sub}: must be a mapping (name: path)")
            continue
        for k, v in m.items():
            if not NAME_RE.match(str(k)):
                out.append(f"{sec}.{sub}: name {k!r}: letters, digits, _ . - only")
            if not isinstance(v, str) or not v.strip():
                out.append(f"{sec}.{sub}.{k}: needs a path (text)")
    for k in ("work_dir", "models_dir", "data_dir", "runs_dir", "python", "license"):
        if d.get(k) is not None and not isinstance(d.get(k), str):
            out.append(f"{k}: must be a path (text)")
    return out


def _check_and_write(path: Path, text: str, base_mtime: float | None) -> None:
    if base_mtime is not None and abs(path.stat().st_mtime - float(base_mtime)) > 1e-6:
        raise ValueError("config.yaml changed on disk since you opened it: reload the page, then edit again")
    try:
        d = yaml.safe_load(text)
    except yaml.YAMLError as e:
        raise ValueError(f"not valid YAML: {e}")
    bad = problems(d)
    if bad:
        raise ValueError("; ".join(bad))
    tmp = path.with_name(f".{path.name}.check")
    tmp.write_text(text)
    try:
        C.load(tmp)                                     # the app can read it (paths, library merge, defaults)
    except Exception as e:                              # noqa: BLE001
        raise ValueError(f"the app cannot read it: {e}")
    finally:
        tmp.unlink(missing_ok=True)
    BACKUPS.mkdir(parents=True, exist_ok=True)
    shutil.copy2(path, BACKUPS / f"config-{time.strftime('%Y%m%d-%H%M%S')}.yaml")
    for old in backups()[KEEP:]:
        (BACKUPS / old["name"]).unlink(missing_ok=True)
    new = path.with_name(f".{path.name}.new")
    new.write_text(text)
    new.replace(path)                                   # atomic: a job starting now reads the old or the new file


def save_text(path: Path, text: str, base_mtime: float | None) -> dict:
    _check_and_write(path, text, base_mtime)
    return state(path)


def apply_changes(path: Path, changes: list[dict], base_mtime: float | None) -> dict:
    """changes: [{path: [k1, k2, ...], value: x} | {path, delete: true} | {path, rename: new_key}]"""
    y = _yaml()
    data = y.load(path.read_text()) or CommentedMap()
    for ch in changes:
        keys = [str(k) for k in ch.get("path") or []]
        if not keys:
            raise ValueError("empty change path")
        parent = data
        for k in keys[:-1]:
            if not isinstance(parent.get(k), dict):
                if ch.get("delete"):
                    parent = None
                    break
                parent[k] = CommentedMap()
            parent = parent[k]
        last = keys[-1]
        if parent is None:
            continue
        if ch.get("delete"):
            parent.pop(last, None)
        elif ch.get("rename"):
            new = str(ch["rename"])
            if not NAME_RE.match(new):
                raise ValueError(f"name {new!r}: letters, digits, _ . - only")
            if last in parent and new != last:
                if new in parent:
                    raise ValueError(f"{'.'.join(keys[:-1])} already has {new!r}")
                pos = list(parent.keys()).index(last)
                val = parent.pop(last)
                parent.insert(pos, new, val)
        else:
            parent[last] = ch.get("value")
    buf = StringIO()
    y.dump(data, buf)
    return save_text(path, buf.getvalue(), base_mtime)


def backups() -> list[dict]:
    if not BACKUPS.exists():
        return []
    fs = sorted(BACKUPS.glob("config-*.yaml"), reverse=True)
    return [{"name": f.name, "time": f.stat().st_mtime, "size": f.stat().st_size} for f in fs]


def restore(path: Path, name: str) -> dict:
    f = (BACKUPS / name).resolve()
    if f.parent != BACKUPS.resolve() or not f.exists():
        raise ValueError(f"no backup {name}")
    return save_text(path, f.read_text(), None)
