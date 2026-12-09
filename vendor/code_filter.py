"""Code-only filter for silver (teacher-labelled) data: un-tag clinical CONCEPT codes the teacher labels as identifiers.

Why only codes: general false-positive cleanups of silver data cost the student model recall. The commonest teacher
false positive is a terminology code (SNOMED / CPT / ICD / LOINC, problem-list or order-catalogue ids, GUIDs) tagged
IDNUM / USERNAME / PHONE / ZIP / SSN / DLN. Those codes repeat across patients and identify a concept, not a person, so removing them cannot teach the
model to skip a real identifier. Nothing else is touched.

A tagged span is a CODE (-> O) when it is ID-labelled, looks like a code, and is NOT preceded by an identifier cue
(MRN, FIN, account, accession, order #, specimen, encounter, CSN, NPI, DEA, ...), and at least one of:
  - it is a GUID (8-4-4-4-12 hex, with or without the tokenizer's spaces around "-")
  - a code-system cue (SNOMED, CPT, ICD, LOINC, HCPCS, RxNorm, "code") sits within the 4 tokens before it
  - it sits alone inside brackets right after text, e.g. "Hypertension ( 38341003 )", and is code-shaped
    (all digits >= 5, ICD-10 shape like I10 / E11.9, CPT-like 4 digits + letter, or a long base64/alnum id)

    python vendor/code_filter.py --in silver.conll --out silver_nocodes.conll
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

ID_LABELS = {"IDNUM", "USERNAME", "PHONE", "FAX", "ZIP", "SSN", "DLN", "ACCOUNT", "MEDICALRECORD", "HEALTHPLAN",
             "DEVICE", "BIOID", "LICENSE", "URL", "IP"}
GUID = re.compile(r"^[0-9a-f]{8}\s?-\s?[0-9a-f]{4}\s?-\s?[0-9a-f]{4}\s?-\s?[0-9a-f]{4}\s?-\s?[0-9a-f]{12}$", re.I)
SHAPES = [re.compile(p) for p in (
    r"^\d{5,18}$",                              # SNOMED concept ids, problem-list numbers, CPT (5 digits)
    r"^\d{4}[A-Z]$",                            # CPT category II / III
    r"^[A-TV-Z]\d[0-9AB](\s?\.\s?[0-9A-TV-Z]{1,4})?$",  # ICD-10-CM (spaces: the notes are tokenized)
    r"^\d{3}(\s?\.\s?\d{1,2})?$",               # ICD-9 inside brackets only (checked by the bracket rule)
    r"^\d{1,7}\s?-\s?\d$",                      # LOINC
    r"^[A-Za-z0-9+/=_]{16,}$",                  # base64 / long alphanumeric catalogue ids
)]
SYSTEM_CUE = re.compile(r"\b(snomed|sct|cpt|icd|icd-?9|icd-?10|loinc|hcpcs|rxnorm|ndc|code|codes)\b", re.I)
ID_CUE = re.compile(r"\b(mrn|fin|acct|account|accession|acc|order|specimen|encounter|enc|csn|npi|dea|member|policy|"
                    r"claim|subscriber|license|licence|dob|ssn|phone|tel|fax|pager|mrn#|id|#)\b", re.I)


def is_code(text: str, left: str, right: str) -> bool:
    """text = the tagged span, left / right = the note text just before / after it (space-tokenized)."""
    t = text.strip()
    if not t or not re.search(r"\d", t) and not GUID.match(t):
        return False
    lw = left.split()[-4:]
    if ID_CUE.search(" ".join(lw[-3:])):
        return False                             # "MRN : 12345678" stays an identifier
    if GUID.match(t):
        return True
    shaped = any(p.match(t) for p in SHAPES)
    if shaped and SYSTEM_CUE.search(" ".join(lw)):
        return True
    in_brackets = bool(re.search(r"[(\[]\s*$", left)) and bool(re.match(r"^\s*[)\]]", right))
    before = left.rstrip()[:-1].rstrip() if in_brackets else ""
    return bool(in_brackets and shaped and before and re.search(r"[A-Za-z]{3,}\s*$", before))


def filter_spans(text: str, spans):
    """[[s, e, LABEL], ...] -> (kept, removed)"""
    keep, rem = [], []
    for s, e, lab in spans:
        if str(lab).upper() in ID_LABELS and is_code(text[s:e], text[max(0, s - 80):s], text[e:e + 20]):
            rem.append([s, e, lab])
        else:
            keep.append([s, e, lab])
    return keep, rem


def conll(inp: Path, out: Path):
    docs, cur = [], None
    for line in inp.read_text(encoding="utf-8").splitlines():
        if line.startswith("-DOCSTART-"):
            if cur is not None:
                docs.append(cur)
            cur = []
        elif cur is not None:
            cur.append(line)
    if cur is not None:
        docs.append(cur)
    n_rem, outl = 0, []
    for rows in docs:
        toks = [r.split(" ") for r in rows]
        text, offs, pos = [], [], 0
        for t in toks:
            if len(t) < 2:
                offs.append(None); continue
            if text:
                pos += 1
            offs.append((pos, pos + len(t[0]))); text.append(t[0]); pos += len(t[0])
        full = " ".join(text)
        spans, cur = [], None                    # BIO -> spans of row indices
        for i, t in enumerate(toks):
            tag = t[-1] if len(t) >= 2 else "O"
            if tag.startswith("B-") or (tag.startswith("I-") and (cur is None or cur[2] != tag[2:])):
                cur = [i, i, tag[2:]]; spans.append(cur)
            elif tag.startswith("I-") and cur is not None:
                cur[1] = i
            elif len(t) >= 2:
                cur = None
        for a, b, lab in spans:
            s, e = offs[a][0], offs[b][1]
            if lab.upper() in ID_LABELS and is_code(full[s:e], full[max(0, s - 80):s], full[e:e + 20]):
                for i in range(a, b + 1):
                    toks[i][-1] = "O"
                n_rem += 1
        outl.append("-DOCSTART- -X- -X- O")
        outl += [" ".join(t) for t in toks]
    out.write_text("\n".join(outl) + "\n", encoding="utf-8")
    print(f"{len(docs)} docs, {n_rem} code spans set to O -> {out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp")
    ap.add_argument("--out")
    a = ap.parse_args()
    conll(Path(a.inp), Path(a.out))
