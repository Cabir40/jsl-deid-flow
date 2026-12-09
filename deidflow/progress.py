"""Read a job's log for the UIs: progress (bar + text), training metrics (loss, eval F1), a one-line result, and the
error line of a failed job. Pure functions on the log text, so any UI can use them."""
from __future__ import annotations

import re

TQDM = re.compile(r"^\s*\d+%\|[^|]*\|\s*(\d+)/(\d+) \[([\d:]+)<([\d:?]+)")
TRAIN_PROGRESS = re.compile(r"\[progress\] step (\d+)/(\d+) epoch ([\d.]+)/([\d.]+)")
TRAIN_LOG = re.compile(r"^\[\d\d:\d\d:\d\d\] step (\d+)/(\d+) (.*)$")          # finetune_phi.py's Log callback
TRAIN_BEST = re.compile(r"best dev tok_f1=([\d.]+)")
PRE_PLAN = re.compile(r"^(\d+) batches of (\d+) -> (.+)$")
PRE_ALREADY = re.compile(r"already done: (\d+) batches")
PRE_DONE = re.compile(r"done (\d+)/(\d+) \| about ([\d.]+) h left")
PRE_NOTES = re.compile(r": (\d+) notes$")
PRE_PART = re.compile(r"^== (.+?): (\d+) notes$")
AUDIT_PROGRESS = re.compile(r"^\s*(\d+)/(\d+)\s+([\d.]+) s each(?:, ~([\d.]+) min left)?")
AUDIT_DATASET = re.compile(r"^={5,} (\S+) \((\w+):")
TEACHER_LOADED = re.compile(r"^loaded (\S+): (\d+) stages")
TEACHER_EXAMPLE = re.compile(r"^example note: (\d+) chunks")
FLOW_STAGE = re.compile(r"^\[flow\] (.*)$")
STEP_RESULT = re.compile(r"^\[(build_pipeline|code_filter|rule_based|split_data)\] (.*)$")
EVAL_RESULT = re.compile(r"^\[evaluate\] (.+?): (F1 .*)$")
FETCH = re.compile(r"^\[fetch\] ([\d.]+) (GB|MB)(?: / ([\d.]+) (GB|MB))? \| file (\d+)/(\d+)")
FETCH_DONE = re.compile(r"^\[fetch\] (\S+ '[^']+' -> .*|linked .*)$")
FETCH_WARN = re.compile(r"^\[fetch\] WARNING: (.*)$")
NB_CELL = re.compile(r"^\[notebook\] cell (\d+)/(\d+) · (.*)$")
NB_END = re.compile(r"^\[notebook\] (done|failed|stopped)(?:: (.*))?$")
ERROR = re.compile(r"(Error|Exception|Traceback|Killed|OutOfMemory|failed)")


def log_lines(text: str) -> list[str]:
    return text.replace("\r", "\n").splitlines()


def _last(rx, lines):
    for line in reversed(lines):
        m = rx.search(line)
        if m:
            return m
    return None


def parse(step: str, text: str, params: dict | None = None) -> dict:
    """-> {progress: {done, total, pct, text} | None, metrics: {...} | None, result: str | None, error: str | None}"""
    L = log_lines(text)
    out = {"progress": None, "metrics": None, "result": None, "error": None}

    if step == "train_bert":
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

    elif step == "prediction":
        parts, cur = [], None                       # one or two parts (all, or test then train), each with its batches
        for line in L:
            m = PRE_PART.match(line)
            if m:
                cur = {"part": m.group(1), "notes": int(m.group(2)), "total": None, "done": 0, "left": None}
                parts.append(cur)
                continue
            if cur is None:
                if PRE_PLAN.search(line):            # older logs: no part line
                    cur = {"part": "", "notes": None, "total": None, "done": 0, "left": None}
                    parts.append(cur)
                else:
                    continue
            if m := PRE_PLAN.search(line):
                cur["total"] = int(m.group(1))
            elif m := PRE_ALREADY.search(line):
                cur["done"] = int(m.group(1))
            elif m := PRE_DONE.search(line):
                cur["done"], cur["left"] = int(m.group(1)), m.group(3)
        if parts and parts[-1]["total"] is not None:
            c = parts[-1]
            text_ = (f"{c['part']} · " if c["part"] else "") + f"batch {c['done']}/{c['total']}"
            if c["left"] and c["done"] < c["total"]:
                text_ += f" · about {c['left']} h left"
            pp = params or {}                        # parts: per dataset, all or test + train
            n_parts = max(1, len(pp.get("datasets") or [1])) * (2 if pp.get("split") == "test_train" else 1) \
                * max(1, len(pp.get("pipelines") or [1]))   # several pipelines: each one over each dataset
            if max(n_parts, len(parts)) > 1:
                text_ = f"part {len(parts)}/{max(n_parts, len(parts))} · " + text_
            out["progress"] = {"done": c["done"], "total": c["total"], "pct": c["done"] / max(1, c["total"]), "text": text_}
            out["result"] = " · ".join((f"{x['part']} " if x["part"] else "") + (f"{x['notes']} notes, " if x["notes"] else "")
                                       + f"{x['done']}/{x['total']} batches" for x in parts if x["total"] is not None)
        ev = [x for x in map(EVAL_RESULT.match, L) if x]       # mode eval: the scores of each finished part
        if ev:
            out["result"] = " · ".join(f"{x.group(1)} {x.group(2).split(' · ')[0]}" for x in ev)

    elif step == "audit":
        ds = _last(AUDIT_DATASET, L)
        n_ds = len((params or {}).get("datasets") or []) or None
        seen = sum(1 for line in L if AUDIT_DATASET.search(line))
        p = _last(AUDIT_PROGRESS, L)
        if p:
            a, b = int(p.group(1)), int(p.group(2))
            text_ = (f"{ds.group(1)} · " if ds else "") + f"windows {a:,}/{b:,}"
            if p.group(4) and a < b:
                text_ += f" · ~{p.group(4)} min left"
            if n_ds and n_ds > 1:
                text_ = f"dataset {seen}/{n_ds} · " + text_
            out["progress"] = {"done": a, "total": b, "pct": a / max(1, b), "text": text_}

    elif step == "build_pipeline":
        r, lo, ex = _last(STEP_RESULT, L), _last(TEACHER_LOADED, L), _last(TEACHER_EXAMPLE, L)
        if r:
            out["result"] = r.group(2)
        elif lo:
            out["result"] = f"{lo.group(2)} stages" + (f" · example {ex.group(1)} chunks" if ex else "")

    elif step == "rule_based":
        r = _last(STEP_RESULT, L)
        if r:
            out["result"] = r.group(2)

    elif step == "code_filter":
        r = _last(STEP_RESULT, L)
        if r:
            out["result"] = r.group(2).split(" -> ")[0]

    elif step == "fetch":
        m = _last(FETCH, L)
        if m:
            unit = {"GB": 2**30, "MB": 2**20}
            done = float(m.group(1)) * unit[m.group(2)]
            total = float(m.group(3)) * unit[m.group(4)] if m.group(3) else 0
            text_ = f"{m.group(1)} {m.group(2)}" + (f" / {m.group(3)} {m.group(4)}" if total else "") + f" · file {m.group(5)}/{m.group(6)}"
            out["progress"] = {"done": int(done), "total": int(total or done or 1), "pct": done / total if total else 0.0, "text": text_}
        d, w = _last(FETCH_DONE, L), _last(FETCH_WARN, L)
        if d:
            out["result"] = d.group(1)[:160]
        if w:
            out["result"] = (out["result"] or "") + " · ⚠ " + w.group(1)

    elif step == "split_data":
        r = _last(STEP_RESULT, L)
        if r:
            out["result"] = r.group(2).split(" -> ")[0]

    elif step == "notebook":
        c, e = _last(NB_CELL, L), _last(NB_END, L)
        if c:
            a, b = int(c.group(1)), int(c.group(2))
            done = b if e and e.group(1) == "done" else a - 1
            out["progress"] = {"done": done, "total": b, "pct": done / max(1, b), "text": f"cell {a}/{b} · {c.group(3)}"}
        if e:
            out["result"] = e.group(2) or e.group(1)

    elif step == "flow_run":
        st = _last(FLOW_STAGE, L)
        if st:
            out["result"] = st.group(1)

    err = next((line.strip() for line in reversed(L) if ERROR.search(line) and "WARN" not in line), None)
    out["error"] = err[:300] if err else None
    return out
