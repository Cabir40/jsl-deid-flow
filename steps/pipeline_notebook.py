"""Make a notebook of a custom pipeline: how to use it (server/pipenb.py) or how it is built (server/pipebuild.py). Its cells are run here, in a copy laid out like the download,
and the notebook with their results is kept in the app home's cache.

params: pipeline (its name), kind (use | build)
"""
from __future__ import annotations

import contextlib
import io
import json
import os
import shutil
import tempfile
from pathlib import Path

from steps.common import load_job, start_spark

job, P, cfg = load_job()
from deidflow import config as C  # noqa: E402
from deidflow import jsllibs  # noqa: E402
from server import pipenb as NB  # noqa: E402

from server import pipebuild as PB  # noqa: E402

name, kind = P["pipeline"], P.get("kind") or "use"
libs = jsllibs.status(cfg)["installed"]
if kind == "build":
    x = PB.params(cfg, name)
    key, cs, beside = PB.key(cfg, x), PB.cells(cfg, x, libs[0] if libs else "?"), PB.model_files(cfg, x)
else:
    x = NB.facts(cfg, name)
    key, cs, beside = NB.key(cfg, x), NB.cells(x, libs[0] if libs else "?"), NB.files(x, None)
(C.HOME / "cache").mkdir(exist_ok=True)
work = Path(tempfile.mkdtemp(prefix="pipenb_", dir=C.HOME / "cache"))
try:
    NB.lay_out(beside, work)
    spark = start_spark(cfg)
    ns, printed, todo, here = {"__name__": "__main__", "spark": spark}, [], [src for _, src, run in cs if run], os.getcwd()
    os.chdir(work)
    try:
        for i, src in enumerate(todo, 1):
            print(f"cell {i}/{len(todo)}", flush=True)
            with contextlib.redirect_stdout(io.StringIO()) as said:
                exec(compile(src, f"<cell {i}>", "exec"), ns)            # noqa: S102  (cells this app wrote)
            printed.append(said.getvalue())
    finally:
        os.chdir(here)
    f, k = NB.paths(name, kind)
    f.parent.mkdir(parents=True, exist_ok=True)
    k.unlink(missing_ok=True)                                            # not right until it is whole
    f.write_text(json.dumps(NB.notebook(cs, printed), indent=1, ensure_ascii=False), encoding="utf-8")
    k.write_text(key)
finally:
    shutil.rmtree(work, ignore_errors=True)
print(f"\n[pipeline_notebook] {f.name}: {len(todo)} cells run\n\nDONE", flush=True)
