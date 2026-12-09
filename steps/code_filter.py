"""Code filter job (as notebooks/03.3.1_silver_data_audit + utils/code_filter.py): teacher chunks / CoNLL entities with an
ID label that are clinical concept codes (SNOMED, CPT, ICD, LOINC, GUIDs, ...) go back to O; nothing else changes.

Output: the cleaned CoNLL in the gold format (-DOCSTART- -X- -<note>- O, `word POS POS TAG`, a blank line between
sentences) -> data/conll/<output>.conll, ready for training; and in the job folder codes_removed.csv (every code
set to O, with its context) and summary.json.

  pre-annotation input (03.2 parquet: doc_id, text, ner_chunk, token): the teacher's chunks on the teacher's own tokens
      (a blank line between splitter chunks), as 03.3.1 §4; repeated note texts are dropped first (dedupe).
  CoNLL input: its own tokens, POS columns, sentences and -DOCSTART- numbers are kept; only the codes' tags change.

params: input {name, kind: preannotation | conll, path}, dedupe (bool), sample_n, output
"""
from __future__ import annotations

import collections
import re
import sys
from pathlib import Path

import pandas as pd

from steps.common import VENDOR, C, load_job, save_json

job, P, cfg = load_job()
sys.path.insert(0, str(VENDOR))
import code_filter as CF  # noqa: E402

inp = P["input"]
src = Path(inp["path"])
out = C.place(cfg, "conll", f"{P['output']}.conll")          # data/conll/<name>.conll
tmp = out.with_name(out.name + ".tmp")
CTX = 70
WORD = re.compile(r"\w+(?:[-/.:@'+]\w+)*|[^\w\s]")            # the ModernBERT models' word split (predict_phi.py)


def mark(text, s, e, ctx=CTX):
    return (text[max(0, s - ctx):s] + "⟦" + text[s:e] + "⟧" + text[e:e + ctx]).replace("\r\n", "\n").replace("\r", "\n").replace("\n", " ⏎ ")


def from_preannotation():
    """03.3.1 §1 (load), §2 (code filter), §4 (CoNLL on the teacher's token grid)"""
    pre = pd.read_parquet(src)
    if "doc_id" not in pre:
        pre["doc_id"] = [f"{i:06d}" for i in range(len(pre))]
    pre["doc_id"] = pre["doc_id"].astype(str)
    df = pre.drop_duplicates("text") if P.get("dedupe", True) else pre
    if P.get("sample_n") and int(P["sample_n"]) < len(df):
        df = df.sample(n=int(P["sample_n"]), random_state=13)
    df = df.sort_values("doc_id").reset_index(drop=True)
    print(f"{inp['name']}: {len(pre)} rows, {pre.text.nunique()} unique notes, {len(df)} used", flush=True)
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


def from_conll():
    """the code filter on a CoNLL (as 01.4.1 §6): the note text = its tokens joined by spaces; -DOCSTART- ids kept"""
    docs, cur = [], None
    for line in src.read_text(encoding="utf-8").splitlines():
        if line.startswith("-DOCSTART-"):
            cur = {"head": line, "rows": []}
            docs.append(cur)
        elif cur is not None:
            cur["rows"].append(line)
        elif line.strip():                                       # no -DOCSTART- at the top: one note
            cur = {"head": "-DOCSTART- -X- -1- O", "rows": [line]}
            docs.append(cur)
    lines, code_rows, n_ent, n_b, before = [], [], 0, 0, collections.Counter()
    for n, doc in enumerate(docs, 1):
        rows = [r.split() for r in doc["rows"]]
        tok = [i for i, r in enumerate(rows) if len(r) >= 2]
        offs, pos = {}, 0
        for k, i in enumerate(tok):
            pos += 1 if k else 0
            offs[i] = (pos, pos + len(rows[i][0])); pos += len(rows[i][0])
        full = " ".join(rows[i][0] for i in tok)
        spans, curs = [], None
        for i in tok:
            t = rows[i][-1]
            if t.startswith("B-") or (t.startswith("I-") and (curs is None or curs[2] != t[2:])):
                curs = [i, i, t[2:]]; spans.append(curs)
            elif t.startswith("I-"):
                curs[1] = i
            else:
                curs = None
        n_ent += len(spans)
        before.update(lab for *_, lab in spans)
        did = (re.findall(r"-(\S+)-", doc["head"]) or ["X"])[-1]
        if did == "X":                                           # -DOCSTART- -X- -X- O: number the notes (gold format)
            did = str(n)
            doc["head"] = f"-DOCSTART- -X- -{n}- O"
        for a, b, lab in spans:
            s, e = offs[a][0], offs[b][1]
            if lab.upper() in CF.ID_LABELS and CF.is_code(full[s:e], full[max(0, s - 80):s], full[e:e + 20]):
                for i in tok:
                    if a <= i <= b:
                        rows[i][-1] = "O"
                code_rows.append({"doc_id": did, "start": s, "end": e, "label": lab, "surface": full[s:e], "context": mark(full, s, e)})
        lines.append(doc["head"])
        for r in rows:
            lines.append(" ".join(r) if r else "")
        prev = None                                              # entities after: the same span rule as before
        for i in tok:
            t = rows[i][-1]
            if t.startswith("B-") or (t.startswith("I-") and prev != t[2:]):
                n_b += 1
            prev = t[2:] if t != "O" else None
        if lines[-1] != "":
            lines.append("")
    codes = pd.DataFrame(code_rows, columns=["doc_id", "start", "end", "label", "surface", "context"])
    print(f"{inp['name']}: {len(docs)} notes, {n_ent} entities", flush=True)
    return lines, codes, len(docs), n_ent, n_b, before


lines, codes, n_notes, n_chunks, n_b, before = from_preannotation() if inp["kind"] == "preannotation" else from_conll()
codes.to_csv(job / "codes_removed.csv", index=False)
tmp.write_text("\n".join(lines) + "\n", encoding="utf-8")
tmp.replace(out)
gone = collections.Counter(codes.label)
per_label = sorted(({"label": k, "before": int(v), "codes": int(gone.get(k, 0))} for k, v in before.items()), key=lambda r: -r["before"])
summ = {"input": inp["name"], "kind": inp["kind"], "notes": n_notes, "entities_before": n_chunks,
        "id_labelled": int(sum(v for k, v in before.items() if str(k).upper() in CF.ID_LABELS)),
        "codes": int(len(codes)), "notes_with_codes": int(codes.doc_id.nunique()) if len(codes) else 0,
        "entities_after": int(n_b), "conll": str(out), "per_label": per_label}
save_json(job / "summary.json", summ)
try:
    from server import labels as LBL
    LBL.stats(out)                                       # its labels, kept for the app (Flow inspector)
except Exception as e:                                   # noqa: BLE001
    print("label stats:", e, flush=True)
try:                                                     # keep what the app knows about it (info panels)
    from server import datainfo as _DI
    _DI.info(cfg, "conll", out)
except Exception as _e:                                   # noqa: BLE001
    print("info:", _e, flush=True)
if len(codes):
    print("\nmost frequent codes:\n" + codes.groupby(["surface", "label"]).size().sort_values(ascending=False).head(15).to_string(), flush=True)
print(f"\n[code_filter] {summ['codes']} codes set to O in {summ['notes_with_codes']} of {n_notes} notes · "
      f"{n_b} entities in the CoNLL -> {out}\n\nDONE", flush=True)
