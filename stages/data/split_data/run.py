"""Data splitter job: notes, a CoNLL or a pre-annotation -> parts of the same kind (train / test (/ dev), or any parts: A, B, ...), by percentage,
optionally stratified by a column (notes and pre-annotations: e.g. DOCUMENT_TYPE). Identical note texts always land in
the same part, so no note is in two parts; a CoNLL is split by note (-DOCSTART- block), or by sentence when it holds
one note. The same input, shares and seed give the same parts.

Outputs (named <output>_train, _test, _dev, any other part <output>_part_<name>), of the input's kind: data/notes/<name>.csv (.parquet when
the input is parquet), data/conll/<name>.conll, data/preannotation/<name>.parquet (one file, the input's own columns
and types); the job folder: summary.json (the parts, and the stratify column's values per part).

params: input {name, kind, path}, parts [{name, pct}] (older jobs: test_pct, dev_pct), stratify (a column, or None), seed, outputs {part: name},
        output, existing (replace: outputs that exist are written over; else the job stops before changing anything)
"""
from __future__ import annotations

import collections
from pathlib import Path

from stages.data.split_data.build import parts_of
from steps.common import C, load_job, save_json

job, P, cfg = load_job()
inp = P["input"]
kind, src = inp["kind"], Path(inp["path"])
SHARES = [(x["name"], float(x["pct"]) / 100) for x in parts_of(P)]   # the first part gets what the others leave
SEED = int(P.get("seed") or 42)
STRAT = (P.get("stratify") or "").strip() or None
OUTS = P["outputs"]
PARTS = [n for n, _f in SHARES]
PARQUET_NOTES = kind == "notes" and (src.suffix == ".parquet" or src.is_dir())


def out_path(part: str) -> Path:
    name = OUTS[part]
    if kind == "notes":
        return C.place(cfg, "notes", f"{name}{'.parquet' if PARQUET_NOTES else '.csv'}")
    return C.place(cfg, kind, f"{name}.{'conll' if kind == 'conll' else 'parquet'}")


# ---- outputs that exist (before anything is read): only files, and only when the run says replace
found = C.app_outputs(cfg, kind)
there = []
for p in PARTS:
    f, nm = out_path(p), OUTS[p]
    if nm in found and found[nm] != f:
        raise SystemExit(f"Error: {nm} exists as {found[nm].name} (another file or job): use another save as")
    if f.exists():
        if f.is_dir():
            raise SystemExit(f"Error: {f} is a folder (another job's output): use another save as")
        there.append(nm)
if there and P.get("existing") != "replace":
    raise SystemExit(f"Error: {', '.join(there)} exist already: run again and choose Replace, or use another save as. "
                     "Nothing was changed")


def assign(n: int, y: list | None) -> list[str]:
    """unit (a group of identical texts) -> its part, with the shares asked for; y: each unit's stratify value. The parts after
    the first are cut off in turn (each its share of all), the first keeps the rest: train / test (/ dev) cut test, then dev, as before"""
    from sklearn.model_selection import train_test_split
    if n < len(SHARES):
        raise SystemExit(f"Error: {n} unit(s) to split into {len(SHARES)} parts: too few")

    def cut(ids, frac, yy, what):
        if yy is not None:
            cnt = collections.Counter(yy)
            yy = [v if cnt[v] >= 2 else "(rare)" for v in yy]          # a value with one unit cannot be in two parts
            try:
                return train_test_split(ids, test_size=frac, random_state=SEED, stratify=yy)
            except ValueError as e:
                print(f"{what}: a stratified split is not possible here ({e}): a random split", flush=True)
        return train_test_split(ids, test_size=frac, random_state=SEED)

    part, rest, left = [SHARES[0][0]] * n, list(range(n)), 1.0
    for name, f in SHARES[1:]:
        if len(rest) < 2:
            raise SystemExit(f"Error: {n} unit(s): too few for these parts ({name} gets none)")
        rest, got = cut(rest, min(f / left, 1 - 1 / len(rest)), [y[i] for i in rest] if y is not None else None, name)
        for i in got:
            part[i] = name
        left -= f
    return part


def groups(keys: list[str]) -> tuple[list[int], list[int]]:
    """-> (each row's unit, each unit's first row): rows with the same key (note text) are one unit"""
    first, of = {}, []
    for k in keys:
        of.append(first.setdefault(k, len(first)))
    firsts = [0] * len(first)
    for i in range(len(keys) - 1, -1, -1):
        firsts[of[i]] = i
    return of, firsts


def strat_values(col: list) -> list[str]:
    return ["(empty)" if v is None or str(v) in ("", "nan", "NaT", "None") else str(v) for v in col]


summary = {"input": inp["name"], "kind": kind, "parts": [{"name": nm, "pct": round(f * 100, 6)} for nm, f in SHARES], "seed": SEED, "stratify": STRAT}
by_part = collections.defaultdict(collections.Counter)                 # stratify value -> rows per part
rows_per_part = collections.Counter()

if kind == "conll":
    from server import labels as LBL
    if STRAT:
        raise SystemExit("Error: a CoNLL has no columns to stratify by: leave stratify empty")
    lines = src.read_text(encoding="utf-8", errors="replace").splitlines(keepends=True)
    head, units, unit = LBL.conll_units(lines)
    keys = [" ".join(x.split()[0] for x in u if x.strip() and not x.startswith("-DOCSTART-")) for u in units]
    of, firsts = groups(keys)
    part_of = assign(len(firsts), None)
    print(f"CoNLL {inp['name']}: {len(units)} {unit}, {len(firsts)} distinct", flush=True)
    for p in PARTS:
        keep = [u for i, u in enumerate(units) if part_of[of[i]] == p]
        LBL.write_conll_units(out_path(p), head, keep)
        rows_per_part[p] = len(keep)
    summary["unit"] = unit
else:
    import pyarrow as pa
    import pyarrow.parquet as pq
    if kind == "notes" and not PARQUET_NOTES:
        import pandas as pd
        df = pd.read_csv(src)
        cols = [str(c) for c in df.columns]
        text = df["text"].fillna("").astype(str).tolist() if "text" in df else None
        col = df[STRAT].tolist() if STRAT and STRAT in df else None
        n_rows = len(df)
    else:
        files = sorted(src.glob("*.parquet")) if src.is_dir() else [src]
        table = pa.concat_tables([pq.read_table(f) for f in files], promote_options="default")
        cols = table.column_names
        text = [t or "" for t in table.column("text").to_pylist()] if "text" in cols else None
        col = table.column(STRAT).to_pylist() if STRAT and STRAT in cols else None
        n_rows = table.num_rows
    if STRAT and col is None:
        raise SystemExit(f"Error: no column {STRAT!r} in {inp['name']} (it has {', '.join(c for c in cols if c != 'text')})")
    of, firsts = groups(text if text is not None else [str(i) for i in range(n_rows)])
    sv = strat_values(col) if col is not None else None
    y = [sv[i] for i in firsts] if sv is not None else None       # a unit's value: its first row's
    part_of = assign(len(firsts), y)
    rows = {p: [i for i in range(n_rows) if part_of[of[i]] == p] for p in PARTS}
    print(f"{inp['name']}: {n_rows} rows, {len(firsts)} distinct note texts"
          + (f" · stratified by {STRAT} ({len(set(y))} values)" if y is not None else ""), flush=True)
    for p in PARTS:
        f = out_path(p)
        tmp = f.with_name(f.name + ".tmp")
        if kind == "notes" and not PARQUET_NOTES:
            df.iloc[rows[p]].to_csv(tmp, index=False)
        else:
            pq.write_table(table.take(pa.array(rows[p], type=pa.int64())), tmp)
        tmp.replace(f)
        rows_per_part[p] = len(rows[p])
        if sv is not None:
            for i in rows[p]:
                by_part[sv[i]][p] += 1
    summary["unit"] = "rows (identical texts together)"

summary["parts"] = {p: {"name": OUTS[p], "rows": rows_per_part[p], "path": str(out_path(p))} for p in PARTS}
if by_part:
    summary["strata"] = [{"value": v, **{p: c[p] for p in PARTS}} for v, c in sorted(by_part.items(), key=lambda x: -sum(x[1].values()))]
    print(f"\n{STRAT} per part (rows):", flush=True)
    print(f"  {'value':<28}" + "".join(f"{p:>9}" for p in PARTS) + "   " + " ".join(f"{p} %" for p in PARTS), flush=True)
    for r in summary["strata"][:25]:
        tot = sum(r[p] for p in PARTS) or 1
        print(f"  {str(r['value'])[:28]:<28}" + "".join(f"{r[p]:>9,}" for p in PARTS) + "   "
              + " ".join(f"{100 * r[p] / tot:>5.1f}" for p in PARTS), flush=True)
save_json(job / "summary.json", summary)
try:                                                     # keep what the app knows about them (info panels)
    from server import datainfo as _DI
    for p in PARTS:
        _DI.info(cfg, kind, out_path(p))
except Exception as _e:                                   # noqa: BLE001
    print("info:", _e, flush=True)
total = sum(rows_per_part.values()) or 1
print("\n[split_data] " + " · ".join(f"{p} {rows_per_part[p]:,} ({100 * rows_per_part[p] / total:.0f}%)" for p in PARTS)
      + (f" · stratified by {STRAT}" if STRAT else "") + " -> " + ", ".join(OUTS[p] for p in PARTS) + "\n\nDONE", flush=True)
