"""Build Pipeline's log -> its result line (stages, example chunks)"""
from __future__ import annotations

import re

from deidflow.progress import _last, step_result

TEACHER_LOADED = re.compile(r"^loaded (\S+): (\d+) stages")
TEACHER_EXAMPLE = re.compile(r"^example note: (\d+) chunks")


def parse(L: list[str], params: dict | None, out: dict) -> None:
    r, lo, ex = step_result("build_pipeline", L), _last(TEACHER_LOADED, L), _last(TEACHER_EXAMPLE, L)
    if r:
        out["result"] = r
    elif lo:
        out["result"] = f"{lo.group(2)} stages" + (f" · example {ex.group(1)} chunks" if ex else "")
