"""Train ModernBERT's log -> progress (steps, epochs), metrics (loss, eval token F1), the best eval F1"""
from __future__ import annotations

import re

from deidflow.progress import TQDM, _last

TRAIN_PROGRESS = re.compile(r"\[progress\] step (\d+)/(\d+) epoch ([\d.]+)/([\d.]+)")
TRAIN_LOG = re.compile(r"^\[\d\d:\d\d:\d\d\] step (\d+)/(\d+) (.*)$")          # finetune_phi.py's Log callback
TRAIN_BEST = re.compile(r"best dev tok_f1=([\d.]+)")


def parse(L: list[str], params: dict | None, out: dict) -> None:
    loss, evals, total = [], [], None
    for line in L:
        m = TRAIN_LOG.match(line)
        if not m:
            continue
        s, total = int(m.group(1)), int(m.group(2))
        kv = dict(x.split("=", 1) for x in m.group(3).split() if "=" in x)
        try:
            if "loss" in kv:
                loss.append([s, float(kv["loss"])])
            if "eval_tok_f1" in kv:
                evals.append([s, float(kv["eval_tok_f1"])])
        except ValueError:
            pass
    p = _last(TRAIN_PROGRESS, L)
    bars = [m.groups() for m in map(TQDM.search, L) if m]
    if p:
        a, b, e, E = int(p.group(1)), int(p.group(2)), float(p.group(3)), p.group(4)
        total = total or b
        left = next((x[3] for x in reversed(bars) if int(x[1]) == b), None)
        text_ = f"step {a:,}/{b:,} · epoch {e:.2f}/{E}"
        if left and "?" not in left and a < b:
            text_ += f" · ~{left} left"
        out["progress"] = {"done": a, "total": b, "pct": a / max(1, b), "text": text_}
    elif bars:
        b = max(int(x[1]) for x in bars)
        a = int(next(x for x in reversed(bars) if int(x[1]) == b)[0])
        out["progress"] = {"done": a, "total": b, "pct": a / max(1, b), "text": f"step {a:,}/{b:,}"}
    out["metrics"] = {"loss": loss, "eval_f1": evals, "total_steps": total}
    best = _last(TRAIN_BEST, L)
    if best:
        out["result"] = f"best eval tok F1 {float(best.group(1)):.4f}"
    elif evals:
        out["result"] = f"eval tok F1 {evals[-1][1]:.4f}"
