"""Merge CoNLLs job: the inputs' notes, in input order, into one CoNLL (data/conll/<output>.conll).

A note is a -DOCSTART- block; a file with fewer than 2 of them is one note. A pre-annotation is made a CoNLL first, as
the Code filter stage makes it (its clinical codes set to O). dedupe: a note with the same words as an earlier one is
dropped (the first input wins). Labels stay as they are.

params: inputs [{name, kind: conll | preannotation, path}], dedupe, output
"""
from __future__ import annotations

from steps.common import C, load_job, save_json
from steps.conllio import read_notes, words, write_notes

job, P, cfg = load_job()
out = C.place(cfg, "conll", f"{P['output']}.conll")

merged, seen, rows = [], set(), []
for x in P["inputs"]:
    notes, kept = read_notes(x), 0
    for n in notes:
        if P.get("dedupe", True):
            w = words(n)
            if w in seen:
                continue
            seen.add(w)
        merged.append(n)
        kept += 1
    rows.append({"name": x["name"], "kind": x["kind"], "notes": len(notes), "kept": kept})
    print(f"{x['name']} ({x['kind']}): {len(notes)} notes, {kept} kept", flush=True)
if not merged:
    raise SystemExit("Error: the inputs have no notes")
write_notes(cfg, out, merged)
dropped = sum(r["notes"] - r["kept"] for r in rows)
save_json(job / "summary.json", {"conll": str(out), "inputs": rows, "notes": len(merged), "dropped": dropped})
print(f"\n[merge_conll] {len(merged)} notes from {len(rows)} inputs" + (f" ({dropped} repeated dropped)" if dropped else "")
      + f" -> {out}\n\nDONE", flush=True)
