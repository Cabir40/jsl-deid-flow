"""the job's result line: its last "[label_checker] ..." line, up to " -> " """
from __future__ import annotations

from deidflow.progress import step_result


def parse(L: list[str], params: dict | None, out: dict) -> None:
    r = step_result("label_checker", L)
    if r:
        out["result"] = r.split(" -> ")[0]
