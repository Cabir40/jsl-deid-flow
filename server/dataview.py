"""The data viewer: the notes of a notes file, a CoNLL or a pre-annotation, page by page, and one note's text with its
labelled spans (a CoNLL's tags, a pre-annotation's ner_chunk). An index per file (where each note is, its size and its
labels) is kept in memory until the file changes, so a 45 MB CoNLL is read once and then one note at a time.
"""
from __future__ import annotations

import re
from collections import Counter
from pathlib import Path

from . import evalscore as E

KINDS = ("notes", "conll", "preannotation")
_CACHE: dict = {}
_ANN = {"document", "sentence", "splitter", "token", "ner_chunk", "masked", "obfuscated", "embeddings", "ner",
        "ner_chunk_merged", "deid_chunk"}


def _files(p: Path) -> list[Path]:
    return sorted(p.glob("*.parquet")) if p.is_dir() else [p]


def _sig(p: Path):
    fs = _files(p) if p.is_dir() else [p]
    return tuple((f.name, f.stat().st_mtime, f.stat().st_size) for f in fs)


def _cached(kind: str, p: Path, build):
    key, s = (kind, str(p)), _sig(p)
    hit = _CACHE.get(key)
    if hit and hit[0] == s:
        return hit[1]
    v = build(p)
    _CACHE[key] = (s, v)
    return v


# ---------------------------------------------------------------- indexes

def _notes_index(p: Path) -> dict:
    import pandas as pd
    df = pd.read_csv(p) if p.suffix == ".csv" else pd.read_parquet(p)
    if "text" not in df:
        raise ValueError(f"{p.name}: no text column (it has {', '.join(map(str, df.columns))})")
    df["text"] = df["text"].fillna("").astype(str)
    ids = df["doc_id"].astype(str).tolist() if "doc_id" in df else [f"{i:06d}" for i in range(len(df))]
    return {"df": df, "docs": [{"doc_id": d, "length": len(t)} for d, t in zip(ids, df["text"])],
            "columns": [str(c) for c in df.columns if c != "text"]}


def _conll_index(p: Path) -> dict:
    """notes by -DOCSTART- (a file without them: one note per sentence, as evalscore.conll_notes): byte range, tokens,
    entities per label (an entity starts at B-X, or at I-X not after X)"""
    docs, cur, n, prev = [], None, 0, None
    with open(p, "rb") as f:
        off = 0
        for raw in f:
            if raw.startswith(b"-DOCSTART-"):
                n += 1
                parts = raw.split()
                did = parts[2].decode(errors="replace").strip("-") if len(parts) > 2 else ""
                cur = {"doc_id": did if did and did != "X" else f"{n:06d}", "off": off, "len": 0, "tokens": 0, "labels": Counter()}
                docs.append(cur)
                prev = None
            else:
                parts = raw.split()
                if len(parts) >= 2:
                    if cur is None:                          # no DOCSTART: a note per sentence
                        cur = {"doc_id": f"s{len(docs):06d}", "off": off, "len": 0, "tokens": 0, "labels": Counter()}
                        docs.append(cur)
                    tag = parts[-1].decode(errors="replace")
                    lab = tag[2:] if tag[:2] in ("B-", "I-") else None
                    if lab and not (tag.startswith("I-") and prev == lab):
                        cur["labels"][lab] += 1
                    prev = lab
                    cur["tokens"] += 1
                else:
                    prev = None
                    if not n and cur is not None:
                        cur["len"] = off + len(raw) - cur["off"]
                        cur = None
                        off += len(raw)
                        continue
            if cur is not None:
                cur["len"] = off + len(raw) - cur["off"]
            off += len(raw)
    return {"docs": docs, "columns": []}


def _pre_index(p: Path) -> dict:
    import pyarrow as pa
    import pyarrow.parquet as pq
    files = _files(p)
    if not files:
        raise FileNotFoundError(f"{p}: no parquet file")
    schema = pq.ParquetFile(files[0]).schema_arrow
    names = schema.names
    if "text" not in names:
        raise ValueError(f"{p.name}: no text column (it has {', '.join(names)})")
    idc = next((c for c in ("doc_id", "task_id") if c in names), None)
    meta = [f.name for f in schema if f.name not in _ANN and f.name != "text" and not pa.types.is_nested(f.type)]
    docs = []
    for fi, f in enumerate(files):
        cols = [c for c in (idc, "length" if "length" in names else "text", "ner_chunk" if "ner_chunk" in names else None) if c]
        t = pq.read_table(f, columns=cols).to_pydict()
        n_rows = len(t[cols[0]]) if cols else 0
        for r in range(n_rows):
            ln = t["length"][r] if "length" in t else len(t["text"][r] or "")
            labs = Counter()
            for a in (t["ner_chunk"][r] or []) if "ner_chunk" in t else []:
                md = a.get("metadata") or {}
                md = md if isinstance(md, dict) else dict(md)
                labs[md.get("entity") or "?"] += 1
            docs.append({"doc_id": str(t[idc][r]) if idc else f"{len(docs):06d}", "length": int(ln or 0), "labels": labs,
                         "file": fi, "row": r})
    return {"docs": docs, "columns": [c for c in meta if c not in (idc, "length", "batch")], "files": files,
            "has_chunks": "ner_chunk" in names, "has_masked": "masked" in names, "idc": idc}


def index(kind: str, p: Path) -> dict:
    return _cached(kind, p, {"notes": _notes_index, "conll": _conll_index, "preannotation": _pre_index}[kind])


# ---------------------------------------------------------------- list and one note

def _texts(kind: str, p: Path, ix: dict) -> list[str]:
    """lower-cased note texts for the search (pre-annotations: read once, on the first search)"""
    if kind == "notes":
        return ix.setdefault("_low", [t.lower() for t in ix["df"]["text"]])
    if kind == "conll" and "_low" not in ix:                  # the words only, not the tags
        data = p.read_bytes()
        ix["_low"] = [" ".join(ln.split(None, 1)[0] for ln in data[d["off"]:d["off"] + d["len"]].decode("utf-8", errors="replace")
                               .lower().splitlines() if ln.strip() and not ln.startswith("-docstart-")) for d in ix["docs"]]
    if "_low" not in ix:
        import pyarrow.parquet as pq
        low = []
        for f in ix["files"]:
            low += [(t or "").lower() for t in pq.read_table(f, columns=["text"]).column("text").to_pylist()]
        ix["_low"] = low
    return ix["_low"]


def listing(kind: str, p: Path, offset: int = 0, limit: int = 100, q: str = "", label: str = "") -> dict:
    ix = index(kind, p)
    docs = ix["docs"]
    sel = list(range(len(docs)))
    if label:
        sel = [i for i in sel if docs[i].get("labels", {}).get(label)]
    if q:
        ql = q.lower()
        low = _texts(kind, p, ix)                            # a note id, or text of the note (CoNLL: its words)
        sel = [i for i in sel if ql in docs[i]["doc_id"].lower() or ql in low[i]]
    rows = []
    for i in sel[offset:offset + limit]:
        d = docs[i]
        r = {"i": i, "doc_id": d["doc_id"]}
        if kind == "conll":
            r["tokens"] = d["tokens"]
        else:
            r["length"] = d["length"]
        if kind == "notes":
            r["preview"] = re.sub(r"\s+", " ", ix["df"]["text"].iat[i][:180])
        if "labels" in d:
            r["chunks"] = sum(d["labels"].values())
            r["labels"] = dict(d["labels"].most_common())
        rows.append(r)
    all_labels = Counter()
    for d in docs:
        for k in d.get("labels", {}):
            all_labels[k] += 1                               # notes with this label
    return {"kind": kind, "path": str(p), "total": len(docs), "shown": len(sel), "columns": ix["columns"],
            "labels": dict(all_labels.most_common()), "rows": rows}


def note(kind: str, p: Path, i: int) -> dict:
    ix = index(kind, p)
    if not 0 <= i < len(ix["docs"]):
        raise IndexError(f"no note {i}")
    d = ix["docs"][i]
    out = {"i": i, "doc_id": d["doc_id"], "kind": kind, "spans": [], "fields": {}, "masked": None, "text_rebuilt": kind == "conll"}
    if kind == "notes":
        row = ix["df"].iloc[i]
        out["text"] = row["text"]
        out["fields"] = {c: (None if str(row[c]) == "nan" else str(row[c])) for c in ix["columns"]}
    elif kind == "conll":
        with open(p, "rb") as f:
            f.seek(d["off"])
            lines = f.read(d["len"]).decode("utf-8", errors="replace").splitlines(keepends=True)
        notes = E.conll_notes_lines(lines)
        nt = notes[0] if notes else {"text": "", "gold": []}
        out["text"] = nt["text"]
        out["spans"] = [{"start": s["start"], "end": s["end"], "label": s["label"], "text": s["text"]} for s in nt["gold"]]
    else:
        import pyarrow.parquet as pq
        cols = ["text"] + [c for c in ("ner_chunk", "masked") if c in pq.ParquetFile(ix["files"][d["file"]]).schema_arrow.names] + ix["columns"]
        row = pq.read_table(ix["files"][d["file"]], columns=cols).slice(d["row"], 1).to_pylist()[0]
        out["text"] = row["text"] or ""
        for a in row.get("ner_chunk") or []:
            md = a.get("metadata") or {}
            md = md if isinstance(md, dict) else dict(md)
            out["spans"].append({"start": int(a["begin"]), "end": int(a["end"]) + 1, "label": md.get("entity") or "?",
                                 "text": a.get("result") or "", "conf": md.get("confidence"), "source": md.get("ner_source")})
        if row.get("masked"):
            out["masked"] = "\n".join(a.get("result") or "" for a in row["masked"])
        out["fields"] = {c: (None if row.get(c) is None else str(row.get(c))) for c in ix["columns"]}
    out["length"] = len(out["text"])
    out["labels"] = dict(Counter(s["label"] for s in out["spans"]).most_common())
    return out


# ---------------------------------------------------------------- columns (the Data splitter's stratify picker)

def _columns(kind: str, p: Path) -> list[dict]:
    """the plain columns of notes / a pre-annotation (not text, not annotations): name, distinct values, the commonest"""
    import collections
    if kind == "notes" and not (p.suffix == ".parquet" or p.is_dir()):
        import pandas as pd
        df = pd.read_csv(p)
        data = {str(c): df[c].tolist() for c in df.columns if str(c) != "text"}
    else:
        import pyarrow as pa
        import pyarrow.parquet as pq
        files = _files(p)
        schema = pq.ParquetFile(files[0]).schema_arrow
        plain = [f.name for f in schema if f.name not in ("text", "masked", "obfuscated", "batch")
                 and not (pa.types.is_nested(f.type) or pa.types.is_binary(f.type))]
        tabs = [pq.read_table(f, columns=plain) for f in files]
        data = {c: [v for t in tabs for v in t.column(c).to_pylist()] for c in plain}
    out = []
    for c, vals in data.items():
        cnt = collections.Counter("(empty)" if v is None or str(v) in ("", "nan") else str(v) for v in vals)
        out.append({"name": c, "distinct": len(cnt), "top": [[v, n] for v, n in cnt.most_common(4)]})
    return out


def columns(kind: str, p: Path) -> list[dict]:
    if kind not in ("notes", "preannotation"):
        return []
    return _cached(f"columns:{kind}", p, lambda q: _columns(kind, q))
