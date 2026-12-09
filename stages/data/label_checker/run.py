"""Label checker job: label errors inside each note of a CoNLL, found without a model -> report.csv + data/conll/<output>.conll.

  missed repeat   the exact words (same case) of an entity, unlabelled elsewhere in the same note and sentence-internal;
                  action label: they get the entity's label in the output
  two labels      the same words with different labels in one note: reported, never changed (and not used for repeats)

params: input {name, kind: conll | preannotation, path}, action: report | label, labels (empty = all), min_chars, output
"""
from __future__ import annotations

import collections
import csv
import re

from steps.common import C, load_job, save_json
from steps.conllio import DOC, read_notes, write_notes

job, P, cfg = load_job()
out = C.place(cfg, "conll", f"{P['output']}.conll")
check = set(P.get("labels") or [])


def entities(rows: list) -> list[tuple[int, int, str]]:
    """rows = [line index, word, tag] or None (sentence end) -> [(first row, after last row, label)]"""
    ents, cur = [], None
    for i, r in enumerate(rows + [None]):
        bio, _, lab = (r[2] if r else "O").partition("-")
        if cur and not (bio == "I" and lab == cur[1]):
            ents.append((cur[0], i, cur[1]))
            cur = None
        if lab and not cur:
            cur = (i, lab)
    return ents


notes, rows_out, changed_notes = read_notes(P["input"]), [], set()
for d, note in enumerate(notes):
    rows = [None if not x.strip() or x.startswith(DOC) else [i, x.split()[0], x.split()[-1]] for i, x in enumerate(note)]
    at = collections.defaultdict(collections.Counter)                # words -> label counts in this note
    for a, b, lab in entities(rows):
        at[tuple(r[1] for r in rows[a:b])][lab] += 1
    for ws, labs in sorted(at.items(), key=lambda kv: -len(kv[0])):  # longest first: "John Smith" before "Smith"
        if sum(ch.isalnum() for w in ws for ch in w) < P["min_chars"] or (check and not check & set(labs)):
            continue
        if len(labs) > 1:
            rows_out.append([d + 1, "two labels", " ".join(ws), " / ".join(f"{k} {v}x" for k, v in labs.most_common()), ""])
            continue
        lab = next(iter(labs))
        for a in range(len(rows) - len(ws) + 1):
            span = rows[a:a + len(ws)]
            if any(r is None or r[2] != "O" for r in span) or tuple(r[1] for r in span) != ws:
                continue
            ctx = [r[1] if r else "⏎" for r in rows[max(0, a - 6):a]] + ["[" + " ".join(ws) + "]"] \
                + [r[1] if r else "⏎" for r in rows[a + len(ws):a + len(ws) + 6]]
            rows_out.append([d + 1, "missed repeat", " ".join(ws), lab, " ".join(ctx)])
            for k, r in enumerate(span):
                r[2] = f"{'I' if k else 'B'}-{lab}"                  # taken: a shorter entity does not match inside it
                if P["action"] == "label":
                    note[r[0]] = re.sub(r"\S+$", lambda _, t=r[2]: t, note[r[0]].rstrip()) + "\n"
                    changed_notes.add(d)

with open(job / "report.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["note", "finding", "words", "label", "context"])
    w.writerows(rows_out)
if not notes:
    raise SystemExit("Error: the input has no notes")
write_notes(cfg, out, notes)
n = collections.Counter(r[1] for r in rows_out)
per = collections.Counter(r[3] for r in rows_out if r[1] == "missed repeat")
print("missed repeats per label: " + (", ".join(f"{k} {v}" for k, v in per.most_common()) or "none"), flush=True)
save_json(job / "summary.json", {"conll": str(out), "notes": len(notes), "missed": n["missed repeat"], "two_labels": n["two labels"],
                                 "changed_notes": len(changed_notes), "per_label": dict(per)})
print(f"\n[label_checker] {n['missed repeat']} missed repeats" + (f" labelled in {len(changed_notes)} notes" if P["action"] == "label" else "")
      + f" · {n['two labels']} with two labels · {len(notes)} notes -> {out}\n\nDONE", flush=True)
