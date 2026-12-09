"""Label filter job: one CoNLL (or pre-annotation) -> a CoNLL with only some labels (data/conll/<output>.conll).

Tokens of the other labels become O; an I- tag left without its start becomes B-. Then notes without entities and
repeated notes are dropped if asked. Words, sentences and the other columns stay as they are.

params: input {name, kind: conll | preannotation, path}, mode: drop | keep, labels [...], drop_empty, dedupe, output
"""
from __future__ import annotations

import collections
import re

from steps.common import C, load_job, save_json
from steps.conllio import DOC, read_notes, words, write_notes

job, P, cfg = load_job()
out = C.place(cfg, "conll", f"{P['output']}.conll")
chosen = set(P["labels"])
gone = (lambda lab: lab not in chosen) if P["mode"] == "keep" else (lambda lab: lab in chosen)
before, after = collections.Counter(), collections.Counter()      # entities (B- tags) per label


def filtered(note: list[str]) -> tuple[list[str], int]:
    res, prev, n = [], None, 0
    for x in note:
        if not x.strip() or x.startswith(DOC):
            res.append(x)
            prev = None
            continue
        body = x.rstrip()
        tag = body.split()[-1]
        bio, _, lab = tag.partition("-")
        if lab and bio in ("B", "I"):
            before[lab] += bio == "B"
            if gone(lab):
                new, prev = "O", None
            else:
                new = tag if bio == "B" or prev == lab else f"B-{lab}"
                after[lab] += new[0] == "B"
                n += new[0] == "B"
                prev = lab
            if new != tag:
                x = re.sub(r"\S+$", lambda _: new, body) + "\n"
        else:
            prev = None
        res.append(x)
    return res, n


notes = read_notes(P["input"])
kept, seen, n_empty, n_rep = [], set(), 0, 0
for note in notes:
    f, n = filtered(note)
    if P.get("dedupe"):
        w = words(note)
        if w in seen:
            n_rep += 1
            continue
        seen.add(w)
    if P.get("drop_empty") and not n:
        n_empty += 1
        continue
    kept.append(f)
missing = sorted(chosen - set(before))
if missing:
    print(f"not in {P['input']['name']}: {', '.join(missing)}", flush=True)
if not kept:
    raise SystemExit("Error: no note is left after the filter")
print("entities per label (before -> after; repeated and dropped notes counted too):", flush=True)
for lab, n in before.most_common():
    print(f"  {lab:20s} {n:>7,} -> {after[lab]:,}", flush=True)
write_notes(cfg, out, kept)
save_json(job / "summary.json", {"conll": str(out), "notes_before": len(notes), "notes": len(kept), "repeated": n_rep,
                                 "empty": n_empty, "before": dict(before), "after": dict(after)})
print(f"\n[label_filter] {len(kept)} of {len(notes)} notes · {sum(after.values()):,} of {sum(before.values()):,} entities kept"
      f" -> {out}\n\nDONE", flush=True)
