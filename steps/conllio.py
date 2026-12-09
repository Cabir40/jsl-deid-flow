"""CoNLL files as notes (lists of lines), for the data processing stages (Merge CoNLLs, Label filter)"""
from __future__ import annotations

from pathlib import Path

DOC = "-DOCSTART-"


def notes_of(lines: list[str]) -> list[list[str]]:
    """a CoNLL's lines (with line ends) -> its notes: -DOCSTART- blocks; a file with fewer than 2 of them is one note"""
    from server import labels as LBL
    _, units, unit = LBL.conll_units(lines)
    if unit == "notes":
        return units
    body = [x for u in units for x in u]
    return [[f"{DOC} -X- -X- O\n", "\n"] + body] if any(x.strip() for x in body) else []


def words(note: list[str]) -> tuple:
    return tuple(x.split()[0] for x in note if x.strip() and not x.startswith(DOC))


def read_notes(x: dict) -> list[list[str]]:
    """an input {name, kind: conll | preannotation, path} -> its notes; a pre-annotation is made a CoNLL first, as the Code
    filter stage makes it (steps/preconll.py: its clinical codes set to O)"""
    if x["kind"] == "preannotation":
        from steps.preconll import from_preannotation
        lines, codes, n_notes, *_ = from_preannotation(Path(x["path"]), x["name"])
        print(f"pre-annotation {x['name']} -> CoNLL as the Code filter stage makes it: {n_notes} notes, "
              f"{len(codes)} clinical codes set to O", flush=True)
        return notes_of([ln + "\n" for ln in lines])
    return notes_of(Path(x["path"]).read_text(encoding="utf-8", errors="replace").splitlines(keepends=True))


def write_notes(cfg: dict, out: Path, notes: list[list[str]]) -> None:
    """the notes -> out (replaced at once when complete), + its labels and facts for the app's panels"""
    tmp = out.with_suffix(".conll.tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        for n in notes:
            n = n if n[-1].endswith("\n") else n[:-1] + [n[-1] + "\n"]     # a file may end without a line end
            f.writelines(n)
            if n[-1].strip():
                f.write("\n")
    tmp.replace(out)
    try:
        from server import datainfo, labels
        labels.stats(out)
        datainfo.info(cfg, "conll", out)
    except Exception as e:                               # noqa: BLE001
        print("info:", e, flush=True)
