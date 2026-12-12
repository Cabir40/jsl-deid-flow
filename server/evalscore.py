"""Evaluation of a pipeline's chunks against a dataset's labels: the notes and their ground truth from a CoNLL or a
pre-annotation, the label map, the scores and the error list; pure Python, no Spark, so the job and the API can both use it.
Two levels: tokens (notebook 04.4: every token gets the label of the chunk over it, else O; the numbers of sklearn's
classification_report) and chunks (notebook 04.5: B.5 label mapping, B.6 `score_spans`, B.7 errors).

A span is {"start", "end" (exclusive), "label", "text", "source"}.
"""
from __future__ import annotations

import json
import os
import re
import threading
from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
from pathlib import Path

SCORING = 3                                                  # how the scores are counted; a report of an older way is counted again (load)
LONG = 100_000                                               # characters: a longer note is many texts under one -DOCSTART-

# 04.5 B.5 LABEL_MAP: a common coarse scheme, so that different names for the same PHI don't count as errors
COARSE = {**{k: "NAME" for k in ["PATIENT", "DOCTOR", "USERNAME"]},
          **{k: "LOCATION" for k in ["HOSPITAL", "ORGANIZATION", "STREET", "CITY", "STATE", "COUNTRY", "ZIP",
                                     "LOCATION_OTHER", "LOCATION-OTHER"]},
          **{k: "ID" for k in ["IDNUM", "MEDICALRECORD", "SSN", "ACCOUNT", "LICENSE", "DLN", "HEALTHPLAN",
                               "VIN", "PLATE", "BIOID"]},
          **{k: "CONTACT" for k in ["PHONE", "FAX", "EMAIL", "URL", "IP"]}}
WORD = re.compile(r"\S+")
TOKEN = re.compile(r"\w+|[^\w\s]")                           # only for a dataset and a pipeline that have no token column
FIELDS = re.compile(r"[ \t\r\n]+")                          # a CoNLL line's: not at a no-break space, which can be in a token


# ---------------------------------------------------------------- the notes and their ground truth

def conll_notes(path: Path) -> list[dict]:
    """a CoNLL -> [{doc_id, text, gold, tokens}]: the note's text is rebuilt from its tokens as Spark NLP's CoNLL reader does it
    (explodeSentences=False: a space between tokens, an empty line after a sentence), so every token's offsets are known.
    tokens: [start, end, tag]. An entity starts at B-X, or at I-X not after X (as the app's label counts); a sentence break
    ends it. A file with no -DOCSTART- lines: each sentence is a note."""
    with open(path, encoding="utf-8", errors="replace") as f:
        return [x for n in conll_notes_lines(f, "\n\n") for x in (_cut(n) if len(n["text"]) >= LONG else [n])]


def _cut(note: dict, size: int = 3000) -> list[dict]:
    """a "note" that is thousands of sentences under one -DOCSTART- (sentence-wise CoNLLs): several sentences per note, ids <id>:<n>"""
    out, start, text = [], 0, note["text"]
    gold, gi = sorted(note["gold"], key=lambda g: g["start"]), 0
    toks, ti = note["tokens"], 0
    while start < len(text):
        end = len(text) if len(text) - start <= size else text.rfind("\n\n", start, start + size)
        if end <= start:                                     # one sentence longer than that
            end = text.find("\n\n", start)
            end = len(text) if end < 0 else end
        mine = []
        while gi < len(gold) and gold[gi]["start"] < end:    # an entity never crosses a sentence break
            mine.append({**gold[gi], "start": gold[gi]["start"] - start, "end": gold[gi]["end"] - start})
            gi += 1
        t0 = ti
        while ti < len(toks) and toks[ti][0] < end:
            ti += 1
        if text[start:end].strip():
            out.append({"doc_id": f"{note['doc_id']}:{len(out) + 1}", "text": text[start:end], "gold": mine,
                        "tokens": [[a - start, b - start, tag] for a, b, tag in toks[t0:ti]]})
        start = end + 2
    return out


def conll_notes_lines(lines, gap: str = "\n") -> list[dict]:
    """conll_notes on lines of text (a whole file, or one note's lines as the data viewer reads them: gap = one line break)"""
    docs, cur, n = [], None, 0

    def new(doc_id):
        d = {"doc_id": doc_id, "sents": []}
        docs.append(d)
        return d

    for line in lines:
        p = [x for x in FIELDS.split(line) if x]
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
        text, gold, toks, pos = [], [], [], 0
        for si, s in enumerate(sents):
            if si:
                text.append(gap); pos += len(gap)
            span, prev = None, None
            for ti, (tok, tag) in enumerate(s):
                if ti:
                    text.append(" "); pos += 1
                b, e = pos, pos + len(tok)
                text.append(tok); pos = e
                toks.append([b, e, tag])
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
        if gap != "\n" and not d["sents"][-1]:               # the empty line after the last sentence, as Spark NLP keeps it
            text.append(gap)
        t = "".join(text)
        for g in gold:
            g["text"] = t[g["start"]:g["end"]]
        seen[d["doc_id"]] += 1
        did = d["doc_id"] if seen[d["doc_id"]] == 1 else f"{d['doc_id']}#{seen[d['doc_id']]}"
        out.append({"doc_id": did, "text": t, "gold": gold, "tokens": toks})
    return out


def code_points(text: str, spans: list[dict]) -> list[dict]:
    """Spark counts positions as Java does: an emoji (any character above U+FFFF) is two. -> positions in the Python text"""
    if not spans or not text or max(text) <= "\uffff":
        return spans
    at = []                                                  # UTF-16 position -> position in the text
    for i, c in enumerate(text):
        at += [i, i] if c > "\uffff" else [i]
    at.append(len(text))
    get = lambda k: at[min(max(k, 0), len(at) - 1)]          # noqa: E731
    return [{**s, "start": get(s["start"]), "end": get(s["end"])} for s in spans]


def chunk_spans(chunks, default_source: str = "", text: str | None = None) -> list[dict]:
    """a Spark NLP chunk column's annotations (as pyarrow / Spark rows give them) -> spans; text: the note, for positions in it"""
    out = []
    for a in chunks or []:
        md = a.get("metadata") or {}
        md = md if isinstance(md, dict) else dict(md)
        out.append({"start": int(a["begin"]), "end": int(a["end"]) + 1, "label": md.get("entity") or "?",
                    "text": a.get("result") or "", "source": md.get("ner_source") or default_source})
    return code_points(text, out) if text else out


def tag_tokens(tokens, gold: list[dict], text: str) -> list[list]:
    """ground-truth tokens [start, end, tag] from a Spark NLP token column (None: words and signs of the text) and the chunks,
    as IOBTagger tags them: a token that lies wholly in a chunk, the first such chunk; B- where the chunk starts. A splitter's
    overlaps repeat tokens: each place once (04.4's dropDuplicates)"""
    if tokens is None:
        spans = [(m.start(), m.end()) for m in TOKEN.finditer(text)]
    else:
        at = code_points(text, [{"start": int(a["begin"]), "end": int(a["end"]) + 1} for a in tokens])
        spans = sorted({(a["start"], a["end"]) for a in at})
    starts, tags = [a for a, _ in spans], ["O"] * len(spans)
    for g in gold:
        for i in range(bisect_left(starts, g["start"]), bisect_left(starts, g["end"])):
            if spans[i][1] <= g["end"] and tags[i] == "O":
                tags[i] = ("B-" if spans[i][0] == g["start"] else "I-") + g["label"]
    return [[a, b, t] for (a, b), t in zip(spans, tags)]


def preannotation_notes(path: Path, dedupe: bool = True, extra: tuple = (), tokens: bool = False) -> list[dict]:
    """a pre-annotation (parquet file or folder of batch files) -> [{doc_id, text, gold, *extra}]: the ground truth is
    its ner_chunk (the teacher's chunks); each text once (as 04.5 0.1); a repeated doc_id gets #2, #3, ...; `extra`
    columns are kept when the file has them; tokens: also its token column as ground-truth tokens (None: it has none)"""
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
    tokc = "token" if tokens and "token" in cols else None
    out, texts, seen = [], set(), Counter()
    for f in files:
        t = pq.read_table(f, columns=[c for c in ("text", "ner_chunk", idc, tokc, *ext) if c]).to_pydict()
        for i, text in enumerate(t["text"]):
            if not text or (dedupe and text in texts):
                continue
            texts.add(text)
            did = str(t[idc][i]) if idc else f"{len(out):06d}"
            seen[did] += 1
            gold = chunk_spans(t["ner_chunk"][i], "preannotation", text)
            out.append({"doc_id": did if seen[did] == 1 else f"{did}#{seen[did]}", "text": text, "gold": gold, **{c: t[c][i] for c in ext}})
            if tokens:
                out[-1]["tokens"] = tag_tokens(t[tokc][i] or [], gold, text) if tokc else None
    return out


# ---------------------------------------------------------------- label map

def map_spans(spans: list[dict], label_map: dict, ignore: set) -> list[dict]:
    """04.5 map_labels: each label renamed by label_map (unlisted kept); a raw or mapped label that is 'O' or in
    `ignore` drops the span. The label before mapping is kept as raw_label; two spans that are the same after it count once."""
    out, seen = [], set()
    for s in spans:
        lab = label_map.get(s["label"], s["label"])
        if s["label"] in ignore or lab == "O" or lab in ignore or (s["start"], s["end"], lab) in seen:
            continue
        seen.add((s["start"], s["end"], lab))
        out.append({**s, "label": lab, "raw_label": s["label"]})
    return out


def scored(notes: list[dict], label_map: dict, ignore: set) -> list[dict]:
    """notes with raw labels -> what is scored: gold and pred after the map; cover = every prediction, also those whose label is
    not scored (the pipeline masks their text all the same: found / leaked count with it); neutral = how many predictions were
    left out because only ground truth that is not scored lies under them (neither right nor wrong)"""
    out = []
    for n in notes:
        gold, pred = map_spans(n["gold"], label_map, ignore), map_spans(n["pred"], label_map, ignore)
        kept = {(g["start"], g["end"]) for g in gold}
        dropped = [g for g in n["gold"] if (g["start"], g["end"]) not in kept]
        real = [p for p in pred if any(_ov(p, g) for g in gold) or not any(_ov(p, g) for g in dropped)]
        out.append({"doc_id": n["doc_id"], "text": n["text"], "gold": gold, "pred": real, "cover": n["pred"], "neutral": len(pred) - len(real)})
    return out


# ---------------------------------------------------------------- token level (04.4: merged_df + classification_report)

def token_rows(note: dict) -> list[tuple]:
    """the note's tokens as 04.4's merged_df has them: (start, end, ground-truth tag, predicted tag, ner_source). Every token a
    predicted chunk touches gets its label (B- the first of them, then I-); a later chunk overwrites an earlier one; else O"""
    toks = sorted(note["tokens"], key=lambda t: t[0])
    starts, pred = [t[0] for t in toks], [("O", "O")] * len(toks)
    for p in sorted(note["pred"], key=lambda s: s["start"]):
        i = max(0, bisect_right(starts, p["start"]) - 1)
        while i > 0 and toks[i - 1][1] > p["start"]:         # tokens that overlap each other
            i -= 1
        first = True
        while i < len(toks) and toks[i][0] < p["end"]:
            if toks[i][1] > p["start"]:
                pred[i], first = (("B-" if first else "I-") + p["label"], p.get("source") or ""), False
            i += 1
    return [(a, b, g, *pr) for (a, b, g), pr in zip(toks, pred)]


def _prf(tp: int, n_pred: int, n: int) -> tuple:
    """precision, recall, F1 as sklearn with zero_division=0"""
    return tp / n_pred if n_pred else 0.0, tp / n if n else 0.0, 2 * tp / (n_pred + n) if n_pred + n else 0.0


def classification(pairs: Counter) -> dict:
    """{(truth, predicted): tokens} -> what classification_report(truth, pred, labels=list(truth.unique()), zero_division=0) gives:
    a row per label (a label that is only predicted: support 0, in no average) and the averages, without O (the labels without
    it) and with it. With O, and no label that is only predicted, micro avg is sklearn's accuracy"""
    n, n_pred, tp = Counter(), Counter(), Counter()
    for (g, p), c in pairs.items():
        n[g] += c; n_pred[p] += c; tp[g] += c * (g == p)
    rd = lambda t: dict(zip(("P", "R", "F1"), (round(x, 4) for x in t)))   # noqa: E731
    labs = sorted(set(n) | set(n_pred), key=lambda l: (l != "O", -n[l], l))

    def avgs(ls):
        if not ls:
            return None
        vs, tot = [_prf(tp[l], n_pred[l], n[l]) for l in ls], sum(n[l] for l in ls)
        return {"micro": {**rd(_prf(sum(tp[l] for l in ls), sum(n_pred[l] for l in ls), tot)), "support": tot},
                "macro": {**rd(sum(v[i] for v in vs) / len(ls) for i in range(3)), "support": tot},
                "weighted": {**rd(sum(v[i] * n[l] for v, l in zip(vs, ls)) / tot for i in range(3)), "support": tot}}
    real = [l for l in labs if n[l]]
    return {"rows": [{"label": l, "support": n[l], "n_pred": n_pred[l], **rd(_prf(tp[l], n_pred[l], n[l]))} for l in labs],
            "averages": avgs([l for l in real if l != "O"]), "averages_o": avgs(real), "accuracy": all(n[l] for l in n_pred)}


def token_report(notes: list[dict], label_map: dict, ignore: set) -> dict:
    """04.4's three reports over every token of the notes [{tokens, pred}] (raw labels): phi (PHI or O), labels (after the map; a
    label mapped to O or ignored is O on both sides) and raw (before it); each one for plain labels and for the B- / I- tags (bio).
    leaked: ground-truth tokens no prediction touches, whatever its label"""
    raw = Counter()
    for nt in notes:
        raw.update((g, p) for _a, _b, g, p, _s in token_rows(nt))

    def mapped(tag, how, bio):
        pre, lab = (tag[:2], tag[2:]) if tag[:2] in ("B-", "I-") else ("", tag)
        if how != "raw" and lab != "O":
            to = label_map.get(lab, lab)
            lab = "O" if lab in ignore or to in ignore or to == "O" else "PHI" if how == "phi" else to
        return "O" if lab == "O" else (pre if bio else "") + lab

    out = {"tokens": sum(raw.values())}
    for key, bio in (("plain", False), ("bio", True)):
        v = out[key] = {}
        for how in ("phi", "labels", "raw"):
            c, leaked = Counter(), Counter()
            for (g, p), k in raw.items():
                g2 = mapped(g, how, bio)
                c[(g2, mapped(p, how, bio))] += k
                leaked[g2] += k * (g2 != "O" and p == "O")
            v[how] = classification(c)
            for r in v[how]["rows"]:
                r["leaked_tokens"] = None if r["label"] == "O" else leaked[r["label"]]
            if how == "labels":
                n = Counter()
                for (g, p), k in c.items():
                    n[g] += k; n[p] += k
                labs = sorted((l for l in n if l != "O"), key=lambda l: (-n[l], l)) + ["O"]
                v["confusion"] = {"labels": labs, "matrix": [[0 if a == b == "O" else c.get((a, b), 0) for b in labs] for a in labs]}
                out["phi_tokens"], out["leaked_tokens"] = sum(k for (g, _p), k in c.items() if g != "O"), sum(leaked.values())
    return out


def as_view(x: dict, level: str = "token", o: bool = False, bio: bool = False) -> dict:
    """a dataset's entry of the report as it is shown: its scores (per label + the row ALL), averages and confusion of one level.
    Token level: o = the label O counts as a label too (a row, and in the averages), bio = B-X and I-X are two labels; ALL = the
    micro average (with o and every predicted label in the ground truth: sklearn's accuracy), with macro_F1, PHI_* (PHI or not,
    whatever the options) and the leaked tokens; reports: the rows and averages of labels, phi and raw. A report without token scores: chunks"""
    T = x.get("token")
    out = {k: v for k, v in x.items() if k != "token"}
    if level != "token" or not T:
        return {**out, "level": "chunk"}
    V = T["bio" if bio else "plain"]

    def one(r):
        rows = [q if q["support"] else {**q, "R": None, "F1": None} for q in r["rows"] if o or q["label"] != "O"]
        return {"rows": rows, "averages": r["averages_o" if o else "averages"] or {}, "accuracy": bool(o and r["accuracy"])}
    reps = {k: one(V[k]) for k in ("labels", "phi", "raw")}
    L, phi = reps["labels"], next((r for r in T["plain"]["phi"]["rows"] if r["label"] == "PHI"), {})
    mic, n = L["averages"].get("micro") or {}, T["phi_tokens"]
    total = {"label": "ALL", "support": mic.get("support", 0), "n_pred": sum(r["n_pred"] for r in L["rows"] if r["support"]),
             **{k: mic.get(k) for k in ("P", "R", "F1")}, "macro_F1": (L["averages"].get("macro") or {}).get("F1"),
             **{f"PHI_{k}": phi.get(k) if n else None for k in ("P", "R", "F1")}, "leaked_tokens": T["leaked_tokens"], "tokens": n,
             "found": round(1 - T["leaked_tokens"] / n, 4) if n else None}
    return {**out, "level": "token", "o": o, "bio": bio, "all_tokens": T["tokens"], "scores": [*L["rows"], total],
            "averages": {k: v for k, v in L["averages"].items() if k != "micro"}, "confusion": V["confusion"], "reports": reps}


# ---------------------------------------------------------------- chunk level: scores and errors (04.5 B.6 / B.7)

def _ov(a, b):
    return a["start"] < b["end"] and b["start"] < a["end"]


def _covered(nt: dict) -> bytearray:
    """a 1 for every character of the note a prediction covers, whatever its label"""
    c = bytearray(len(nt["text"]))
    for p in nt.get("cover", nt["pred"]):
        a, b = max(0, p["start"]), min(len(c), p["end"])
        if b > a:
            c[a:b] = b"\1" * (b - a)
    return c


def _masked(text: str, cov: bytearray, g: dict) -> str:
    """a ground-truth chunk: full (no letter or digit of it stays readable) | part | none"""
    span = range(g["start"], min(g["end"], len(text)))
    al = [i for i in span if text[i].isalnum()] or list(span)
    left = sum(not cov[i] for i in al)
    return "full" if not left else "none" if left == len(al) else "part"


def _readable(text: str, cov: bytearray, g: dict) -> list[str]:
    """the words of a ground-truth chunk with a letter or digit that stays readable"""
    return [w.group() for w in WORD.finditer(text[g["start"]:g["end"]])
            if any(text[i].isalnum() and not cov[i] for i in range(g["start"] + w.start(), g["start"] + w.end()))]


def score(notes: list[dict]) -> list[dict]:
    """per-label rows + ALL for notes = [{text, gold, pred, cover}] (scored()).
      R / P / F1        same label, any overlap · F1_exact: same start, end and label
      found             share of the ground-truth chunks with a letter or digit masked, whatever the label
      masked            share of them with every letter and digit masked
      partial_chunks    masked in part: the rest stays readable · leaked_chunks: nothing of them is masked
      leaked_tokens     words of ground-truth chunks (of `tokens`) with a readable letter or digit · leaked_chars: their characters"""
    K = ("support", "full", "part", "tp", "chars", "words", "leaked")
    g_st = defaultdict(lambda: dict.fromkeys(K, 0))
    p_st = defaultdict(lambda: [0, 0, 0])            # predicted, any-overlap TP, exact TP
    for nt in notes:
        G, P, text, cov = nt["gold"], nt["pred"], nt["text"], _covered(nt)
        exact = {(g["start"], g["end"], g["label"]) for g in G}
        for g in G:
            c, how = g_st[g["label"]], _masked(text, cov, g)
            c["support"] += 1; c["full"] += how == "full"; c["part"] += how == "part"
            c["tp"] += any(p["label"] == g["label"] and _ov(g, p) for p in P)
            c["chars"] += sum(not cov[i] and not text[i].isspace() for i in range(g["start"], min(g["end"], len(text))))
            c["words"] += sum(any(ch.isalnum() for ch in w.group()) for w in WORD.finditer(text[g["start"]:g["end"]]))
            c["leaked"] += len(_readable(text, cov, g))
        for p in P:
            c = p_st[p["label"]]
            c[0] += 1; c[1] += any(_ov(p, g) and g["label"] == p["label"] for g in G)
            c[2] += (p["start"], p["end"], p["label"]) in exact

    def row(lab, g, pn, ptp, ex):
        n = g["support"]
        r, p = (g["tp"] / n if n else None), (ptp / pn if pn else None)
        rd = lambda x: None if x is None else round(x, 4)  # noqa: E731
        f1 = None if not n else 2 * p * r / (p + r) if p and r else 0.0          # nothing predicted: 0, not "no score"
        return {"label": lab, "support": n, "found": rd((g["full"] + g["part"]) / n if n else None), "masked": rd(g["full"] / n if n else None),
                "R": rd(r), "P": rd(p), "F1": rd(f1), "F1_exact": rd(2 * ex / (n + pn) if n + pn else None), "n_pred": pn,
                "leaked_chunks": n - g["full"] - g["part"], "partial_chunks": g["part"], "tokens": g["words"], "leaked_tokens": g["leaked"], "leaked_chars": g["chars"]}
    zero = dict.fromkeys(K, 0)
    labs = sorted(set(g_st) | set(p_st), key=lambda l: (-(g_st[l]["support"] if l in g_st else 0), l))
    rows = [row(l, g_st[l] if l in g_st else zero, *(p_st[l] if l in p_st else [0] * 3)) for l in labs]
    rows.append(row("ALL", {k: sum(g_st[l][k] for l in labs if l in g_st) for k in K}, *(sum(p_st[l][i] for l in labs if l in p_st) for i in range(3))))
    return rows


def errors(notes: list[dict], context: int = 40) -> list[dict]:
    """04.5 B.7: missed = a ground-truth chunk of which nothing is masked; partial = a part of it stays readable (other: that part);
    fp = a prediction with no ground truth under it; wrong = it overlaps ground truth of other labels only. With the note text around it."""
    out = []
    for nt in notes:
        G, P, text, cov = nt["gold"], nt["pred"], nt["text"], _covered(nt)

        def ctx(s, e):
            return {"left": text[max(0, s - context):s], "right": text[e:e + context]}
        for g in G:
            how = _masked(text, cov, g)
            if how != "full":
                out.append({"status": "missed" if how == "none" else "partial", "doc_id": nt["doc_id"], "start": g["start"], "end": g["end"],
                            "label": g["label"], "raw_label": g.get("raw_label", g["label"]), "text": text[g["start"]:g["end"]],
                            "source": g.get("source") or "", "other": " ".join(_readable(text, cov, g)) if how == "part" else "", **ctx(g["start"], g["end"])})
        for p in P:
            hit = [g for g in G if _ov(p, g)]
            if not hit or p["label"] not in {g["label"] for g in hit}:
                out.append({"status": "wrong" if hit else "fp", "doc_id": nt["doc_id"], "start": p["start"], "end": p["end"],
                            "label": p["label"], "raw_label": p.get("raw_label", p["label"]), "text": text[p["start"]:p["end"]],
                            "source": p.get("source") or "", "other": " | ".join(f"{g['label']}: {text[g['start']:g['end']]}" for g in hit),
                            **ctx(p["start"], p["end"])})
    return out


OTHER = "not scored"                                         # masked by a prediction whose label is not scored


def confusion(notes: list[dict]) -> dict:
    """span-level confusion matrix of mapped spans: a ground-truth chunk counts in its label's row, in the column of the
    prediction that overlaps it (its own label if any prediction has it, else the label overlapping it most), in column "not scored"
    when only a prediction of a label that is not scored masks it, or in column O when nothing does (missed); a prediction with no
    ground truth under it counts in row O (false positive). -> {labels, matrix: rows = ground truth + O, columns = predicted + O}"""
    cnt = Counter()
    for nt in notes:
        G, P = nt["gold"], nt["pred"]
        for g in G:
            hit = [p for p in P if _ov(g, p)]
            if not hit:
                cnt[(g["label"], OTHER if any(_ov(g, p) for p in nt.get("cover", P)) else "O")] += 1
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
    labels = sorted((l for l in support if l not in ("O", OTHER)), key=lambda l: (-support[l], l)) + ([OTHER] if support[OTHER] else []) + ["O"]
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

def error_context(row: dict) -> str:
    """Join the saved slices with the original whitespace and punctuation."""
    return "".join(row.get(key) or "" for key in ("left", "text", "right"))


def report(out_dir: Path, k: int, name: str, kind: str, path: str, notes: list[dict], label_map: dict, ignore: set,
           seconds: float, text_rebuilt: bool) -> dict:
    """notes = [{doc_id, text, gold, tokens, pred}] (raw labels) -> writes <k>_<..>_errors.csv/.json and _notes.jsonl to out_dir;
    -> the dataset's entry of eval/summary.json"""
    import pandas as pd
    mapped = scored(notes, label_map, ignore)
    rows, errs = score(mapped), errors(mapped)
    stem = f"{k}_" + re.sub(r"[^\w.-]+", "_", name)[:80]
    error_rows = pd.DataFrame(errs, columns=["status", "doc_id", "start", "end", "label", "raw_label", "text", "source", "other",
                                             "left", "right"])
    error_rows["context"] = [error_context(row) for row in errs]
    error_rows.to_csv(out_dir / f"{stem}_errors.csv", index=False, lineterminator="\r\n")
    (out_dir / f"{stem}_errors.json").write_text(json.dumps(errs))
    with open(out_dir / f"{stem}_notes.jsonl", "w", encoding="utf-8") as f:
        for n in notes:
            f.write(json.dumps({"doc_id": n["doc_id"], "text": n["text"],
                                "gold": [[s["start"], s["end"], s["label"]] for s in n["gold"]],
                                "pred": [[s["start"], s["end"], s["label"], s["source"]] for s in n["pred"]], "tokens": n["tokens"]}) + "\n")
    return {"k": k, "name": name, "kind": kind, "path": path, "notes": len(notes), "text_rebuilt": text_rebuilt,
            "seconds": round(seconds, 1), "gold_chunks": sum(len(n["gold"]) for n in mapped),
            "pred_chunks": sum(len(n["pred"]) for n in mapped), "raw_gold": raw_counts(notes, "gold"),
            "raw_pred": raw_counts(notes, "pred"), "neutral": sum(n["neutral"] for n in mapped), "scores": rows, "averages": averages(rows), "confusion": confusion(mapped),
            "token": token_report(notes, label_map, ignore),
            "errors": {s: sum(e["status"] == s for e in errs) for s in ("missed", "partial", "fp", "wrong")}, "stem": stem}


def saved_notes(f: Path):
    """the notes of a <stem>_notes.jsonl as report() takes them, one by one (tokens: None in a report from before token scores)"""
    with open(f, encoding="utf-8") as h:
        for line in h:
            n = json.loads(line)
            yield {"doc_id": n["doc_id"], "text": n["text"], "tokens": n.get("tokens"),
                   "gold": [{"start": a, "end": b, "label": c, "source": "gold"} for a, b, c in n["gold"]],
                   "pred": [{"start": a, "end": b, "label": c, "source": s} for a, b, c, s in n["pred"]]}


def _add_tokens(x: dict, notes: list[dict], out_root: Path | None):
    """the ground-truth tokens of an older report's notes: a CoNLL's are the words of its rebuilt text; a pre-annotation's are read
    from its file, else the predictions' file, else the text is cut into words and signs"""
    if x["kind"] == "conll":
        for n in notes:
            toks, first, gi = [], {g["start"] for g in n["gold"]}, 0
            gold = sorted(n["gold"], key=lambda g: g["start"])
            for m in WORD.finditer(n["text"]):
                while gi < len(gold) and gold[gi]["end"] <= m.start():
                    gi += 1
                g = gold[gi] if gi < len(gold) and gold[gi]["start"] < m.end() else None
                toks.append([m.start(), m.end(), "O" if not g else ("B-" if m.start() in first else "I-") + g["label"]])
            n["tokens"] = toks
        return
    import pyarrow.parquet as pq
    cols: dict[str, list] = {}                               # text -> its token column
    want = {n["text"] for n in notes}
    for src in (Path(x.get("path") or "-"), out_root / x["output"] if out_root and x.get("output") else Path("-")):
        for f in (sorted(src.glob("*.parquet")) if src.is_dir() else [src] if src.is_file() else []) if want - set(cols) else []:
            if {"text", "token"} <= set(pq.ParquetFile(f).schema_arrow.names):
                for b in pq.ParquetFile(f).iter_batches(batch_size=200, columns=["text", "token"]):
                    for t, tok in zip(b.column(0).to_pylist(), b.column(1)):
                        if t in want and t not in cols:
                            cols[t] = tok.as_py() or []
    for n in notes:
        n["tokens"] = tag_tokens(cols.get(n["text"]), n["gold"], n["text"])


_LOAD = threading.Lock()


def load(eval_dir: Path, out_root: Path | None = None) -> dict | None:
    """a job's eval/summary.json; None: no report. One counted in an older way is counted again from its saved notes and predictions
    (the old one stays as summary_v<n>.json), so every report, and a comparison of two, counts the same way; out_root: the folder
    of the predictions (data/preannotation)"""
    f = Path(eval_dir) / "summary.json"
    if not f.exists():
        return None
    d = json.loads(f.read_text())
    if d.get("scoring") == SCORING or not d.get("datasets"):
        return d
    with _LOAD:
        d = json.loads(f.read_text())                        # another request may have done it meanwhile
        if d.get("scoring") == SCORING:
            return d
        lm, ign, new = {k: v for k, v in (d.get("label_map") or {}).items() if k and v}, set(d.get("ignore") or []), []
        for x in d["datasets"]:
            nf = Path(eval_dir) / f"{x['stem']}_notes.jsonl"
            if not nf.exists():
                return d                                     # nothing to count from: as it was
            notes = list(saved_notes(nf))
            if (d.get("scoring") or 1) < 2:                  # positions as Spark counts them
                for n in notes:
                    n["pred"] = code_points(n["text"], n["pred"])
                    n["gold"] = n["gold"] if x["kind"] == "conll" else code_points(n["text"], n["gold"])
            if any(n["tokens"] is None for n in notes):
                _add_tokens(x, notes, out_root)
            e = report(Path(eval_dir), x["k"], x["name"], x["kind"], x.get("path") or "", notes, lm, ign, x.get("seconds") or 0, bool(x.get("text_rebuilt")))
            new.append({**x, **e})
        t, old = f.stat().st_mtime, f.with_name(f"summary_v{d.get('scoring') or 1}.json")
        if not old.exists():
            old.write_text(f.read_text())
        d = {**d, "datasets": new, "scoring": SCORING}
        tmp = f.with_suffix(".tmp")
        tmp.write_text(json.dumps(d, indent=1, default=str))
        os.utime(tmp, (t, t))                                # its time is the evaluation's
        tmp.replace(f)
        return d
