"""Train Spark NER's log -> progress (epochs) and the scores so far (Spark NLP's per-epoch log, copied as "[ner] ..." lines)"""
from __future__ import annotations

import re

from deidflow.progress import _last, step_result

EPOCH = re.compile(r"^\[ner\] .*?Epoch (\d+)/(\d+)")
MICRO = re.compile(r"Micro-average\s+prec:\s*\S+,\s*rec:\s*\S+,\s*f1:\s*([\d.]+|NaN)")


def scores(lines) -> dict[str, list[float]]:
    """the micro F1 per epoch of each scored part: {"validation": [...], "eval": [...]} (Spark NLP calls eval "test")"""
    out, part = {"validation": [], "eval": []}, None
    for x in lines:
        if "Quality on validation dataset" in x:
            part = "validation"
        elif "Quality on test dataset" in x:
            part = "eval"
        elif part and (m := MICRO.search(x)):
            out[part].append(0.0 if m.group(1) == "NaN" else float(m.group(1)))
            part = None
    return out


def best(sc: dict) -> tuple[str, float] | None:
    """the score that picks the best epoch: the eval inputs' if there are any, else the validation split's"""
    k = "eval" if sc["eval"] else "validation"
    return (k, max(sc[k])) if sc[k] else None


def parse(L: list[str], params: dict | None, out: dict) -> None:
    e = _last(EPOCH, L)
    sc = scores(x for x in L if x.startswith("[ner] "))
    b_ = best(sc)
    if e:
        a, b = int(e.group(1)), int(e.group(2))
        done = a if any("DONE" == x.strip() for x in L) else a - 1
        out["progress"] = {"done": done, "total": b, "pct": done / max(1, b),
                           "text": f"epoch {a}/{b}" + (f" · {b_[0]} micro F1 {sc[b_[0]][-1]:.3f}" if b_ else "")}
    if b_:
        out["result"] = f"best {b_[0]} micro F1 {b_[1]:.4f}"
    r = step_result("train_spark_ner", L)
    if r:
        out["result"] = r
