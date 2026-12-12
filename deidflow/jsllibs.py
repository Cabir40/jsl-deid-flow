"""Which Spark NLP libraries the jobs use. The Docker image (or your Python env) has the versions of the licence it was built
with; a licence only opens its own version. After a licence of another version is uploaded, the update_libs job installs that
version into <app home>/cache/jsl_libs/<version>/ (kept on the data volume: a rebuilt container still has it), and jobs whose
licence asks for that version put this folder first on their path. Nothing installed is changed, so the older version is
there again with its licence."""
from __future__ import annotations

import json
import os
import re
import sys
from functools import lru_cache
from pathlib import Path

VERSION_RE = re.compile(r"^\d+\.\d+\.\d+[A-Za-z0-9.+-]*$")


def root() -> Path:
    from . import config as C
    return C.HOME / "cache" / "jsl_libs"


@lru_cache(maxsize=1)
def built_in() -> tuple[str | None, str | None]:
    """(spark-nlp-jsl, spark-nlp) of the Python env itself, without the folders below"""
    import importlib.metadata as M
    import sysconfig
    vers = {}
    for d in M.distributions(path=list({sysconfig.get_paths()[k] for k in ("purelib", "platlib")})):
        vers[(d.metadata["Name"] or "").lower().replace("_", "-")] = d.version
    return vers.get("spark-nlp-jsl"), vers.get("spark-nlp")


def wanted(cfg: dict) -> tuple[str, str] | None:
    """(JSL_VERSION, PUBLIC_VERSION) of the licence"""
    try:
        k = json.loads(Path(cfg["license"]).read_text())
    except (OSError, ValueError):
        return None
    v = str(k.get("JSL_VERSION") or ""), str(k.get("PUBLIC_VERSION") or "")
    return v if all(VERSION_RE.match(x) for x in v) else None


def folder(v: tuple[str, str]) -> Path:
    return root() / f"jsl-{v[0]}_nlp-{v[1]}"


def status(cfg: dict) -> dict:
    """{licence, installed: the versions jobs run with, ok, where: image | volume}"""
    w, b = wanted(cfg), built_in()
    vol = bool(w and (folder(w) / "ok.json").exists())
    use = w if vol else b
    return {"licence": w, "installed": use if use[0] else None, "ok": w is None or tuple(use) == tuple(w),
            "where": "volume" if vol else "image"}


def activate(cfg: dict) -> None:
    """before the first import of sparknlp: the licence's version on sys.path (and on Spark's Python workers' path)"""
    if os.environ.get("DEIDFLOW_ENV"):                 # a De-identification environment: its own libraries, nothing else
        w, b = wanted(cfg), built_in()
        if w and tuple(b) != tuple(w):
            raise SystemExit(f"Error: the environment {os.environ['DEIDFLOW_ENV']} has Spark NLP for Healthcare {b[0]}, the licence is for "
                             f"{w[0]}: build the environment again (De-identification -> Environments)")
        return
    st = status(cfg)
    if not st["ok"]:
        have = st["installed"][0] if st["installed"] else "none"
        raise SystemExit(f"Error: the licence is for Spark NLP for Healthcare {st['licence'][0]}, the installed libraries are {have}: "
                         "Config page -> Update libraries")
    if st["where"] != "volume":
        return
    d = str(folder(st["licence"]))
    if d not in sys.path:
        sys.path.insert(0, d)
    rest = [p for p in os.environ.get("PYTHONPATH", "").split(os.pathsep) if p and p != d]
    os.environ["PYTHONPATH"] = os.pathsep.join([d, *rest])
