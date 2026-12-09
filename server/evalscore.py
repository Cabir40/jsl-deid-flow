"""Evaluation of a pipeline's chunks against a dataset's labels: the notes and their ground-truth spans from a CoNLL or
a pre-annotation, the label map, the scores and the error list. A port of notebook 04.5 (B.5 label mapping, B.6
`score_spans`, B.7 errors); pure Python, no Spark, so the job and the API can both use it.

A span is {"start", "end" (exclusive), "label", "text", "source"}.
"""
from __future__ import annotations

import re
from collections import Counter, defaultdict
from pathlib import Path

# 04.5 B.5 LABEL_MAP: a common coarse scheme, so that different names for the same PHI don't count as errors
COARSE = {**{k: "NAME" for k in ["PATIENT", "DOCTOR", "USERNAME"]},
          **{k: "LOCATION" for k in ["HOSPITAL", "ORGANIZATION", "STREET", "CITY", "STATE", "COUNTRY", "ZIP",
                                     "LOCATION_OTHER", "LOCATION-OTHER"]},
          **{k: "ID" for k in ["IDNUM", "MEDICALRECORD", "SSN", "ACCOUNT", "LICENSE", "DLN", "HEALTHPLAN",
                               "VIN", "PLATE", "BIOID"]},
          **{k: "CONTACT" for k in ["PHONE", "FAX", "EMAIL", "URL", "IP"]}}
WORD = re.compile(r"\S+")


# ---------------------------------------------------------------- the notes and their ground truth

def conll_notes(path: Path) -> list[dict]:
    """a CoNLL -> [{doc_id, text, gold}]: the note's text is rebuilt from its tokens (a space between tokens, a line break
    between sentences), so every token's offsets are known. An entity starts at B-X, or at I-X not after X (as the app's
    label counts); a sentence break ends it. A file with no -DOCSTART- lines: each sentence is a note."""
    with open(path, encoding="utf-8", errors="replace") as f:
        return conll_notes_lines(f)


def conll_notes_lines(lines) -> list[dict]:
    """conll_notes on lines of text (a whole file, or one note's lines as the data viewer reads them)"""
    docs, cur, n = [], None, 0

    def new(doc_id):
        d = {"doc_id": doc_id, "sents": []}
        docs.append(d)
        return d

    for line in lines:
        p = line.split()
        if line.startswith("-DOCSTART-"):
            n += 1
            did = p[2].strip("-") if len(p) > 2 else ""
            cur = new(did if did and did != "X" else f"{n:06d}")
            cur["sents"].append([])
            continue
        if len(p) < 2:                                      # sentence break
            if cur is not None and cur["sents"] and cur["sents"][-1]:
                cur["sents"].append([])
            continue
        if cur is None or (not n and cur["sents"] and not cur["sents"][-1]):
            cur = new(f"s{len(docs):06d}")                  # no DOCSTART: a note per sentence
            cur["sents"].append([])
        cur["sents"][-1].append((" ".join(p[:-3]) if len(p) >= 4 else p[0], p[-1]))
    out, seen = [], Counter()
    for d in docs:
        sents = [s for s in d["sents"] if s]
        if not sents:
            continue
        text, gold, pos = [], [], 0
        for si, s in enumerate(sents):
            if si:
                text.append("\n"); pos += 1
            span, prev = None, None
            for ti, (tok, tag) in enumerate(s):
                if ti:
                    text.append(" "); pos += 1
                b, e = pos, pos + len(tok)
                text.append(tok); pos = e
                lab = tag[2:] if tag[:2] in ("B-", "I-") else None
                if lab and tag.startswith("I-") and prev == lab and span:
                    span["end"] = e
                else:
                    if span:
                        gold.append(span)
                    span = {"start": b, "end": e, "label": lab, "source": "gold"} if lab else None
                prev = lab
            if span:
                gold.append(span)
        t = "".join(text)
        for g in gold:
            g["text"] = t[g["start"]:g["end"]]
        seen[d["doc_id"]] += 1
        did = d["doc_id"] if seen[d["doc_id"]] == 1 else f"{d['doc_id']}#{seen[d['doc_id']]}"
        out.append({"doc_id": did, "text": t, "gold": gold})
    return out


def chunk_spans(chunks, default_source: str = "") -> list[dict]:
    """a Spark NLP chunk column's annotations (as pyarrow / Spark rows give them) -> spans"""
    out = []
    for a in chunks or []:
        md = a.get("metadata") or {}
        md = md if isinstance(md, dict) else dict(md)
        out.append({"start": int(a["begin"]), "end": int(a["end"]) + 1, "label": md.get("entity") or "?",
                    "text": a.get("result") or "", "source": md.get("ner_source") or default_source})
    return out


def preannotation_notes(path: Path, dedupe: bool = True, extra: tuple = ()) -> list[dict]:
    """a pre-annotation (parquet file or folder of batch files) -> [{doc_id, text, gold, *extra}]: the ground truth is
    its ner_chunk (the teacher's chunks); each text once (as 04.5 0.1); a repeated doc_id gets #2, #3, ...; `extra`
    columns are kept when the file has them"""
    import pyarrow.parquet as pq
    path = Path(path)
    files = sorted(path.glob("*.parquet")) if path.is_dir() else [path]
    if not files:
        raise FileNotFoundError(f"{path}: no parquet file")
    cols = pq.ParquetFile(files[0]).schema_arrow.names
    if "text" not in cols or "ner_chunk" not in cols:
        raise ValueError(f"{path.name}: needs the columns text and ner_chunk (has {', '.join(cols)})")
    idc = next((c for c in ("doc_id", "task_id") if c in cols), None)
    ext = [c for c in extra if c in cols and c not in ("text", "ner_chunk", idc)]
    out, texts, seen = [], set(), Counter()
    for f in files:
        t = pq.read_table(f, columns=[c for c in ("text", "ner_chunk", idc, *ext) if c]).to_pydict()
        for i, text in enumerate(t["text"]):
            if not text or (dedupe and text in texts):
                continue
            texts.add(text)
            did = str(t[idc][i]) if idc else f"{len(out):06d}"
            seen[did] += 1
            out.append({"doc_id": did if seen[did] == 1 else f"{did}#{seen[did]}", "text": text,
                        "gold": chunk_spans(t["ner_chunk"][i], "preannotation"), **{c: t[c][i] for c in ext}})
    return out


# ---------------------------------------------------------------- label map

def map_spans(spans: list[dict], label_map: dict, ignore: set) -> list[dict]:
    """04.5 map_labels: each label renamed by label_map (unlisted kept); a raw or mapped label that is 'O' or in
    `ignore` drops the span. The label before mapping is kept as raw_label."""
    out = []
    for s in spans:
        lab = label_map.get(s["label"], s["label"])
        if s["label"] in ignore or lab == "O" or lab in ignore:
            continue
        out.append({**s, "label": lab, "raw_label": s["label"]})
    return out


# ---------------------------------------------------------------- scores and errors (04.5 B.6 / B.7)

def _ov(a, b):
    return a["start"] < b["end"] and b["start"] < a["end"]


def score(notes: list[dict]) -> list[dict]:
    """per-label rows + ALL for notes = [{text, gold, pred}] (mapped spans). Columns as 04.5 B.6: support, found (gold
    chunks touched by any prediction, whatever its label: the text gets masked), R / P / F1 (same label, any overlap),
    F1_exact (same start, end and label), n_pred, leaked_chunks, leaked_tokens, leaked_chars"""
    g_st = defaultdict(lambda: [0, 0, 0, 0, 0])      # support, found, any-overlap TP, leaked chars, leaked tokens
    p_st = defaultdict(lambda: [0, 0, 0])            # predicted, any-overlap TP, exact TP
    for nt in notes:
        G, P, text = nt["gold"], nt["pred"], nt["text"]
        masked = {i for p in P for i in range(p["start"], p["end"])}
        exact = {(g["start"], g["end"], g["label"]) for g in G}
        for g in G:
            hit = [p["label"] for p in P if _ov(g, p)]
            c = g_st[g["label"]]
            c[0] += 1; c[1] += bool(hit); c[2] += g["label"] in hit
            c[3] += sum(i not in masked and not text[i].isspace() for i in range(g["start"], min(g["end"], len(text))))
            for w in WORD.finditer(text[g["start"]:g["end"]]):
                c[4] += any(i not in masked and text[i].isalnum() for i in range(g["start"] + w.start(), g["start"] + w.end()))
        for p in P:
            c = p_st[p["label"]]
            c[0] += 1; c[1] += any(_ov(p, g) and g["label"] == p["label"] for g in G)
            c[2] += (p["start"], p["end"], p["label"]) in exact

    def row(lab, n, f, tp, leak, leak_tok, pn, ptp, ex):
        r, p = (tp / n if n else None), (ptp / pn if pn else None)
        rd = lambda x: None if x is None else round(x, 4)  # noqa: E731
        return {"label": lab, "support": n, "found": rd(f / n if n else None), "R": rd(r), "P": rd(p),
                "F1": rd(2 * p * r / (p + r) if n and pn and p + r else (0.0 if n and pn else None)),
                "F1_exact": rd(2 * ex / (n + pn) if n + pn else None), "n_pred": pn,
                "leaked_chunks": n - f, "leaked_tokens": leak_tok, "leaked_chars": leak}
    labs = sorted(set(g_st) | set(p_st), key=lambda l: (-g_st[l][0] if l in g_st else 0, l))
    rows = [row(l, *(g_st[l] if l in g_st else [0] * 5), *(p_st[l] if l in p_st else [0] * 3)) for l in labs]
    tot = [sum((g_st[l] if l in g_st else [0] * 5)[i] for l in labs) for i in range(5)] + \
          [sum((p_st[l] if l in p_st else [0] * 3)[i] for l in labs) for i in range(3)]
    rows.append(row("ALL", *tot))
    return rows


def errors(notes: list[dict], context: int = 40) -> list[dict]:
    """04.5 B.7: missed = a ground-truth chunk no prediction touches (it stays unmasked); fp = a prediction with no ground
    truth under it; wrong = it overlaps ground truth of other labels only. With the note text around it."""
    out = []
    for nt in notes:
        G, P, text = nt["gold"], nt["pred"], nt["text"]

        def ctx(s, e):
            return {"left": text[max(0, s - context):s], "right": text[e:e + context]}
        for g in G:
            if not any(_ov(g, p) for p in P):
                out.append({"status": "missed", "doc_id": nt["doc_id"], "start": g["start"], "end": g["end"],
                            "label": g["label"], "raw_label": g.get("raw_label", g["label"]), "text": text[g["start"]:g["end"]],
                            "source": g.get("source") or "", "other": "", **ctx(g["start"], g["end"])})
        for p in P:
            hit = [g for g in G if _ov(p, g)]
            if not hit or p["label"] not in {g["label"] for g in hit}:
                out.append({"status": "wrong" if hit else "fp", "doc_id": nt["doc_id"], "start": p["start"], "end": p["end"],
                            "label": p["label"], "raw_label": p.get("raw_label", p["label"]), "text": text[p["start"]:p["end"]],
                            "source": p.get("source") or "", "other": " | ".join(f"{g['label']}: {text[g['start']:g['end']]}" for g in hit),
                            **ctx(p["start"], p["end"])})
    return out


def confusion(notes: list[dict]) -> dict:
    """span-level confusion matrix of mapped spans: a ground-truth chunk counts in its label's row, in the column of the
    prediction that overlaps it (its own label if any prediction has it, else the label overlapping it most), or in
    column O when nothing touches it (missed); a prediction with no ground truth under it counts in row O (false
    positive). -> {labels, matrix: rows = ground truth + O, columns = predicted + O}"""
    cnt = Counter()
    for nt in notes:
        G, P = nt["gold"], nt["pred"]
        for g in G:
            hit = [p for p in P if _ov(g, p)]
            if not hit:
                cnt[(g["label"], "O")] += 1
            elif any(p["label"] == g["label"] for p in hit):
                cnt[(g["label"], g["label"])] += 1
            else:
                best = max(hit, key=lambda p: min(g["end"], p["end"]) - max(g["start"], p["start"]))
                cnt[(g["label"], best["label"])] += 1
        for p in P:
            if not any(_ov(p, g) for g in G):
                cnt[("O", p["label"])] += 1
    support = Counter()
    for (a, b), n in cnt.items():
        support[a] += n; support[b] += n
    labels = sorted((l for l in support if l != "O"), key=lambda l: (-support[l], l)) + ["O"]
    return {"labels": labels, "matrix": [[cnt.get((a, b), 0) for b in labels] for a in labels]}


def averages(rows: list[dict]) -> dict:
    """classification-report averages over the labels with ground truth: macro (each label alike) and weighted (by
    support); micro = the ALL row"""
    labs = [r for r in rows if r["label"] != "ALL" and r["support"]]
    out = {}
    for name, w in (("macro", lambda r: 1), ("weighted", lambda r: r["support"])):
        tot = sum(w(r) for r in labs)
        avg = lambda k: round(sum((r[k] or 0) * w(r) for r in labs) / tot, 4) if tot else None   # noqa: E731
        out[name] = {"P": avg("P"), "R": avg("R"), "F1": avg("F1"), "support": sum(r["support"] for r in labs)}
    return out


def raw_counts(notes: list[dict], key: str) -> dict:
    return dict(Counter(s["label"] for nt in notes for s in nt[key]).most_common())


# ---------------------------------------------------------------- one dataset's report (the Prediction stage's evaluation)

def report(out_dir: Path, k: int, name: str, kind: str, path: str, notes: list[dict], label_map: dict, ignore: set,
           seconds: float, text_rebuilt: bool) -> dict:
    """notes = [{doc_id, text, gold, pred}] (raw labels) -> writes <k>_<..>_errors.csv/.json and _notes.jsonl to out_dir;
    -> the dataset's entry of eval/summary.json"""
    import json
    import pandas as pd
    mapped = [{"doc_id": n["doc_id"], "text": n["text"], "gold": map_spans(n["gold"], label_map, ignore),
               "pred": map_spans(n["pred"], label_map, ignore)} for n in notes]
    rows, errs = score(mapped), errors(mapped)
    stem = f"{k}_" + re.sub(r"[^\w.-]+", "_", name)[:80]
    pd.DataFrame(errs, columns=["status", "doc_id", "start", "end", "label", "raw_label", "text", "source", "other",
                                "left", "right"]).to_csv(out_dir / f"{stem}_errors.csv", index=False)
    (out_dir / f"{stem}_errors.json").write_text(json.dumps(errs))
    with open(out_dir / f"{stem}_notes.jsonl", "w", encoding="utf-8") as f:
        for n in notes:
            f.write(json.dumps({"doc_id": n["doc_id"], "text": n["text"],
                                "gold": [[s["start"], s["end"], s["label"]] for s in n["gold"]],
                                "pred": [[s["start"], s["end"], s["label"], s["source"]] for s in n["pred"]]}) + "\n")
    return {"k": k, "name": name, "kind": kind, "path": path, "notes": len(notes), "text_rebuilt": text_rebuilt,
            "seconds": round(seconds, 1), "gold_chunks": sum(len(n["gold"]) for n in mapped),
            "pred_chunks": sum(len(n["pred"]) for n in mapped), "raw_gold": raw_counts(notes, "gold"),
            "raw_pred": raw_counts(notes, "pred"), "scores": rows, "averages": averages(rows), "confusion": confusion(mapped),
            "errors": {s: sum(e["status"] == s for e in errs) for s in ("missed", "fp", "wrong")}, "stem": stem}
