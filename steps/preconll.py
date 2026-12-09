"""Pre-annotation (a Prediction's parquet: doc_id, text, ner_chunk, token) -> a CoNLL in the gold format, as
notebooks/03.3.1: the teacher's chunks on the teacher's own tokens (a blank line between splitter chunks), repeated note
texts dropped, and chunks with an ID label that are clinical concept codes set back to O (vendor/code_filter.py).
Used by the Code filter job and by training on a pre-annotation (the same CoNLL either way)."""
from __future__ import annotations

import collections
import re
import sys
from pathlib import Path

import pandas as pd

from steps.common import VENDOR

sys.path.insert(0, str(VENDOR))
import code_filter as CF  # noqa: E402

CTX = 70
WORD = re.compile(r"\w+(?:[-/.:@'+]\w+)*|[^\w\s]")            # the ModernBERT models' word split (predict_phi.py)


def mark(text, s, e, ctx=CTX):
    return (text[max(0, s - ctx):s] + "⟦" + text[s:e] + "⟧" + text[e:e + ctx]).replace("\r\n", "\n").replace("\r", "\n").replace("\n", " ⏎ ")


def from_preannotation(src: Path, name: str, dedupe: bool = True, sample_n: int | None = None):
    """03.3.1 §1 (load), §2 (code filter), §4 (CoNLL on the teacher's token grid) -> (CoNLL lines, the codes set
    to O (doc_id, start, end, label, surface, context), notes, chunks, entities in the CoNLL, chunks per label)"""
    pre = pd.read_parquet(src)
    if "doc_id" not in pre:
        pre["doc_id"] = [f"{i:06d}" for i in range(len(pre))]
    pre["doc_id"] = pre["doc_id"].astype(str)
    df = pre.drop_duplicates("text") if dedupe else pre
    if sample_n and int(sample_n) < len(df):
        df = df.sample(n=int(sample_n), random_state=13)
    df = df.sort_values("doc_id").reset_index(drop=True)
    print(f"{name}: {len(pre)} rows, {pre.text.nunique()} unique notes, {len(df)} used", flush=True)
    text = dict(zip(df.doc_id, df.text))

    spans = pd.DataFrame([{"doc_id": d, "start": int(a["begin"]), "end": int(a["end"]) + 1,
                           "label": str(dict(a["metadata"]).get("entity")), "surface": a["result"]}
                          for d, cell in zip(df.doc_id, df.ner_chunk) for a in cell],
                         columns=["doc_id", "start", "end", "label", "surface"])
    found = set()
    for d, g in spans.groupby("doc_id"):
        _, removed = CF.filter_spans(text[d], [[r.start, r.end, r.label] for r in g.itertuples()])
        found |= {(d, s, e) for s, e, _ in removed}
    spans["code"] = [(r.doc_id, r.start, r.end) in found for r in spans.itertuples()]
    codes = spans[spans.code].drop(columns="code").copy()
    codes["context"] = [mark(text[r.doc_id], r.start, r.end) for r in codes.itertuples()]
    chunks = {d: sorted((r.start, r.end, r.label) for r in g.itertuples() if not r.code) for d, g in spans.groupby("doc_id")}

    has_tokens = "token" in df.columns
    lines, n_b = [], 0
    for row in df.itertuples(index=False):
        d = row.doc_id
        t, sp = text[d], chunks.get(d, [])
        if has_tokens:
            # the teacher's splitter chunks overlap (~40 chars), so its tokens repeat there: each token span once, in order
            # (the first copy of each, as 03.3.1: its sentence number decides where the blank lines go)
            toks = sorted({(int(a["begin"]), int(a["end"])): a for a in reversed(list(row.token))}.values(), key=lambda a: int(a["begin"]))
            grid = [(int(a["begin"]), int(a["end"]) + 1, a["result"]) for a in toks]
            sent = [dict(a["metadata"]).get("sentence") for a in toks]
        else:
            grid = [(m.start(), m.end(), m.group()) for m in WORD.finditer(t)]
            sent = None
        lines += [f"-DOCSTART- -X- -{d}- O", ""]
        prev, prev_end = None, None
        for i, (s, e, w) in enumerate(grid):
            if sent is not None:
                brk = i > 0 and sent[i] != sent[i - 1]
            else:
                brk = prev_end is not None and re.search(r"\n[ \t\r]*\n", t[prev_end:s])
            if brk and lines[-1] != "":
                lines.append("")
            hit = next((x for x in sp if x[0] < e and s < x[1]), None)
            tag = "O" if hit is None else ("I-" if hit == prev else "B-") + hit[2]
            n_b += tag.startswith("B-")
            lines.append(f"{w} NN NN {tag}")
            prev, prev_end = hit, e
        if lines[-1] != "":
            lines.append("")
    before = collections.Counter(spans.label)
    return lines, codes, len(df), len(spans), n_b, before
