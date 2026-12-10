"""PHI leak check's log -> progress (dataset, windows, time left)"""
from __future__ import annotations

import re

from deidflow.progress import _last

AUDIT_PROGRESS = re.compile(r"^\s*(\d+)/(\d+)\s+([\d.]+) s each(?:, ~([\d.]+) min left)?")
AUDIT_DATASET = re.compile(r"^={5,} (\S+) \((\w+):")


def parse(L: list[str], params: dict | None, out: dict) -> None:
    ds = _last(AUDIT_DATASET, L)
    n_ds = len((params or {}).get("datasets") or []) or None
    seen = sum(1 for line in L if AUDIT_DATASET.search(line))
    p = _last(AUDIT_PROGRESS, L)
    if p:
        a, b = int(p.group(1)), int(p.group(2))
        text_ = (f"{ds.group(1)} · " if ds else "") + f"{'notes' if (params or {}).get('phi_guard') else 'windows'} {a:,}/{b:,}"
        if p.group(4) and a < b:
            text_ += f" · ~{p.group(4)} min left"
        if n_ds and n_ds > 1:
            text_ = f"dataset {seen}/{n_ds} · " + text_
        out["progress"] = {"done": a, "total": b, "pct": a / max(1, b), "text": text_}
