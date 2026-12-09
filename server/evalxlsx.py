"""The evaluation report of a Prediction job (eval/summary.json) as an Excel workbook: the same tables as the app's
report. Numbers and label names only: no note text (the errors with their text stay in errors.csv)."""
from __future__ import annotations

import io
import re

from openpyxl import Workbook
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter

# the pipeline x dataset / per-label scores: (key in a score row, header, lower is better)
MCOLS = [("P", "P", False), ("R", "R", False), ("F1", "F1", False), ("found", "found", False),
         ("leaked_chunks", "leaked", True)]
RATE = "0.000"
BOLD = Font(bold=True)
DIM = Font(color="808080")
BEST = Font(bold=True, color="1E7B45")
HEAD = PatternFill("solid", fgColor="DDE4EE")
GROUP = PatternFill("solid", fgColor="C9D5E6")
AVG = PatternFill("solid", fgColor="F1F3F6")
LEFT = Border(left=Side(style="medium", color="8090A8"))
CENTER = Alignment(horizontal="center", vertical="center")


def _pipe(d: dict, x: dict) -> str:
    return x.get("pipeline") or (d.get("pipeline") or {}).get("name") or "pipeline"


def _ds(x: dict) -> str:
    return x.get("dataset") or x["name"]


def _all(x: dict | None) -> dict:
    return x["scores"][-1] if x and x.get("scores") else {}


def _best(vals: list, lower: bool):
    v = [a for a in vals if a is not None]
    return (min(v) if lower else max(v)) if v else None


def _sheet_name(wb: Workbook, name: str) -> str:
    base = re.sub(r"[\[\]:*?/\\]", "_", name)[:31]
    out, i = base, 2
    while out in wb.sheetnames:
        suf = f" ({i})"
        out, i = base[:31 - len(suf)] + suf, i + 1
    return out


def _head(ws, row: int, values: list, col: int = 1, fill=HEAD):
    for j, v in enumerate(values):
        c = ws.cell(row, col + j, v)
        c.font, c.fill = BOLD, fill


def _widths(ws, first: int = 28, rest: int = 10):
    for j in range(1, ws.max_column + 1):
        ws.column_dimensions[get_column_letter(j)].width = first if j == 1 else rest


def _put(ws, r: int, c: int, v, rate: bool = False, best=None, sep: bool = False):
    cell = ws.cell(r, c, v)
    if rate and isinstance(v, (int, float)):
        cell.number_format = RATE
    if v is not None and best is not None and v == best:
        cell.font = BEST
    if sep:
        cell.border = LEFT
    return cell


def _grouped(ws, row_names: list[str], groups: list[str], value, first_head: str, extra: list | None = None,
             avg_rows: set = frozenset(), note: str = ""):
    """two header rows (a merged group header over P / R / F1 / found / leaked) and a row per name;
    value(row, group, key) -> number or None; the best of each row and key over the groups in green"""
    ex = extra or []
    n0 = 1 + len(ex)
    ws.cell(1, 1, first_head).font = BOLD
    for j, (h, _f) in enumerate(ex):
        ws.cell(1, 2 + j, h).font = BOLD
    for g, name in enumerate(groups):
        c0 = n0 + 1 + g * len(MCOLS)
        ws.merge_cells(start_row=1, start_column=c0, end_row=1, end_column=c0 + len(MCOLS) - 1)
        c = ws.cell(1, c0, name)
        c.font, c.fill, c.alignment, c.border = BOLD, GROUP, CENTER, LEFT
        for j, (_k, h, _l) in enumerate(MCOLS):
            cc = ws.cell(2, c0 + j, h)
            cc.font, cc.fill, cc.alignment = BOLD, HEAD, CENTER
            if j == 0:
                cc.border = LEFT
    for j in range(1, n0 + 1):
        ws.merge_cells(start_row=1, start_column=j, end_row=2, end_column=j)
        ws.cell(1, j).fill = HEAD
        ws.cell(1, j).alignment = Alignment(vertical="center")
    for i, rn in enumerate(row_names):
        r = 3 + i
        ws.cell(r, 1, rn)
        for j, (_h, f) in enumerate(ex):
            ws.cell(r, 2 + j, f(rn))
        for j, (k, _h, lower) in enumerate(MCOLS):
            vals = [value(rn, g, k) for g in groups]
            b = _best(vals, lower)
            for g, v in enumerate(vals):
                _put(ws, r, n0 + 1 + g * len(MCOLS) + j, v, not lower, b, sep=(j == 0))
        if rn in avg_rows:
            for c in range(1, ws.max_column + 1):
                ws.cell(r, c).fill = AVG
    if note:
        ws.cell(4 + len(row_names), 1, note).font = DIM
    ws.freeze_panes = ws.cell(3, n0 + 1)
    _widths(ws, 30, 9)
    for j in range(2, n0 + 1):
        ws.column_dimensions[get_column_letter(j)].width = 11


def workbook(d: dict, job: str) -> bytes:
    runs = d.get("datasets") or []
    pipes = list(dict.fromkeys(_pipe(d, x) for x in runs))
    dsn = list(dict.fromkeys(_ds(x) for x in runs))
    cell = {(_pipe(d, x), _ds(x)): x for x in runs}
    wb = Workbook()

    # ---- pipelines x datasets (all labels, micro) + all datasets (mean; leaked: total)
    ws = wb.active
    ws.title = "Pipelines vs datasets"
    groups = dsn + (["all datasets"] if len(dsn) > 1 else [])

    def pv(pn, g, k):
        if g != "all datasets":
            return _all(cell.get((pn, g))).get(k)
        vs = [_all(cell.get((pn, dn))).get(k) for dn in dsn]
        vs = [v for v in vs if v is not None]
        if not vs:
            return None
        return sum(vs) if k == "leaked_chunks" else round(sum(vs) / len(vs), 4)
    _grouped(ws, pipes, groups, pv, "pipeline",
             note=f"job {job} · all labels (micro) · P / R / F1: same label, any overlap · found: share of the ground-truth "
                  "chunks touched by any prediction (masked) · leaked: ground-truth chunks no prediction touches · "
                  "all datasets: mean (leaked: total) · best of each column in green (leaked: the fewest)")

    # ---- every run, one row (for filters and pivots)
    ws = wb.create_sheet("Runs")
    head = ["pipeline", "dataset", "kind", "notes", "gold chunks", "predicted chunks", "P", "R", "F1", "F1 exact", "found",
            "leaked chunks", "leaked tokens", "leaked chars", "macro P", "macro R", "macro F1", "weighted P", "weighted R",
            "weighted F1", "errors missed", "errors fp", "errors wrong label", "seconds", "predictions"]
    _head(ws, 1, head)
    for i, x in enumerate(runs):
        a, av, er = _all(x), x.get("averages") or {}, x.get("errors") or {}
        mac, wei = av.get("macro") or {}, av.get("weighted") or {}
        vals = [_pipe(d, x), _ds(x), x.get("kind"), x.get("notes"), x.get("gold_chunks"), x.get("pred_chunks"),
                a.get("P"), a.get("R"), a.get("F1"), a.get("F1_exact"), a.get("found"), a.get("leaked_chunks"),
                a.get("leaked_tokens"), a.get("leaked_chars"), mac.get("P"), mac.get("R"), mac.get("F1"), wei.get("P"),
                wei.get("R"), wei.get("F1"), er.get("missed"), er.get("fp"), er.get("wrong"), x.get("seconds"),
                x.get("output")]
        for j, v in enumerate(vals):
            _put(ws, 2 + i, 1 + j, v, rate=6 <= j <= 10 or 14 <= j <= 19)
    ws.auto_filter.ref = f"A1:{get_column_letter(len(head))}{1 + len(runs)}"
    ws.freeze_panes = "C2"
    _widths(ws, 30, 11)
    ws.column_dimensions["B"].width = 28
    ws.column_dimensions[get_column_letter(len(head))].width = 50

    # ---- per dataset: labels x pipelines
    for dn in dsn:
        ws = wb.create_sheet(_sheet_name(wb, f"Labels {dn}"))
        rs = [cell.get((pn, dn)) for pn in pipes]
        first = next((x for x in rs if x), None)
        sup: dict[str, int] = {}
        for x in rs:
            for s in (x or {}).get("scores", []):
                if s["label"] != "ALL":
                    sup[s["label"]] = max(sup.get(s["label"], 0), s.get("support") or 0)
        labels = sorted(sup, key=lambda lab: (-sup[lab], lab))
        avgs = ["macro avg", "weighted avg"] if first and first.get("averages") else []
        rows = ["all (micro)"] + labels + avgs

        def lv(rn, pn, k, dn=dn):
            x = cell.get((pn, dn))
            if not x:
                return None
            if rn in ("macro avg", "weighted avg"):
                return None if k in ("found", "leaked_chunks") else (x.get("averages") or {}).get(rn.split()[0], {}).get(k)
            lab = "ALL" if rn == "all (micro)" else rn
            return next((s.get(k) for s in x["scores"] if s["label"] == lab), None)

        def support(rn, first=first, sup=sup):
            if rn == "all (micro)":
                return _all(first).get("support")
            if rn in ("macro avg", "weighted avg"):
                return ((first or {}).get("averages") or {}).get(rn.split()[0], {}).get("support")
            return sup.get(rn)
        _grouped(ws, rows, pipes, lv, f"label · {dn}", extra=[("support", support)], avg_rows={"all (micro)", *avgs},
                 note="labels after the map · best of each label in green (leaked: the fewest) · macro / weighted: "
                      "P, R, F1 over the labels with ground truth")

    # ---- per dataset: the confusion matrices side by side (shared ground-truth rows, a column group per pipeline)
    for dn in dsn:
        cms = [(cell.get((pn, dn)) or {}).get("confusion") for pn in pipes]
        if not any(cms):
            continue
        ws = wb.create_sheet(_sheet_name(wb, f"Confusion {dn}"))
        tot: dict[str, int] = {}
        for c in cms:
            for i, a in enumerate((c or {}).get("labels", [])):
                for j, b in enumerate(c["labels"]):
                    tot[a] = tot.get(a, 0) + c["matrix"][i][j]
                    tot[b] = tot.get(b, 0) + c["matrix"][i][j]
        cols = sorted((lab for lab in tot if lab != "O"), key=lambda lab: (-tot[lab], lab)) + ["O"]

        def at(c, a, b):
            if not c or a not in c["labels"] or b not in c["labels"]:
                return 0
            return c["matrix"][c["labels"].index(a)][c["labels"].index(b)]
        gold = {a: max(sum(at(c, a, b) for b in cols) for c in cms) for a in cols}
        rows = [a for a in cols if a == "O" or gold[a] > 0]
        mx = max([1] + [at(c, a, b) for c in cms for a in rows for b in cols if a != b])
        ws.cell(1, 1, "truth ↓ · predicted →").font = BOLD
        ws.cell(1, 2, "gold").font = BOLD
        for j in (1, 2):
            ws.merge_cells(start_row=1, start_column=j, end_row=2, end_column=j)
            ws.cell(1, j).fill = HEAD
        for g, pn in enumerate(pipes):
            c0, c = 3 + g * len(cols), cms[g]
            ws.merge_cells(start_row=1, start_column=c0, end_row=1, end_column=c0 + len(cols) - 1)
            missed = sum(at(c, a, "O") for a in rows if a != "O")
            fp = sum(at(c, "O", b) for b in cols)
            h = ws.cell(1, c0, f"{pn} · missed {missed} · false positives {fp}" if c else f"{pn} (did not run)")
            h.font, h.fill, h.alignment, h.border = BOLD, GROUP, CENTER, LEFT
            for j, b in enumerate(cols):
                hc = ws.cell(2, c0 + j, "missed" if b == "O" else b)
                hc.font, hc.fill = BOLD, HEAD
                hc.alignment = Alignment(horizontal="center", vertical="bottom", text_rotation=90)
                if j == 0:
                    hc.border = LEFT
        for i, a in enumerate(rows):
            r = 3 + i
            ws.cell(r, 1, "false positive" if a == "O" else a).font = BOLD
            if a != "O":
                ws.cell(r, 2, gold[a]).font = DIM
            for g, c in enumerate(cms):
                rs = sum(at(c, a, b) for b in cols)
                for j, b in enumerate(cols):
                    v = at(c, a, b) if c else None
                    cc = ws.cell(r, 3 + g * len(cols) + j, v if v else None)
                    cc.alignment = CENTER
                    if j == 0:
                        cc.border = LEFT
                    if v:
                        if a == b and a != "O":
                            alpha = 0.15 + 0.5 * (v / rs if rs else 0)
                            base = (63, 214, 143)
                        else:
                            alpha = 0.12 + 0.55 * v / mx
                            base = (240, 100, 90)
                        rgb = "".join(f"{round(255 - alpha * (255 - x)):02X}" for x in base)
                        cc.fill = PatternFill("solid", fgColor=rgb)
        ws.cell(4 + len(rows), 1, "rows: ground truth · columns: predicted (span level, after the map) · diagonal (green): "
                                  "the same label · off the diagonal (red): another label (the one overlapping it most) · "
                                  "column missed: no prediction touches it · row false positive: a prediction with no "
                                  "ground truth under it").font = DIM
        ws.freeze_panes = "C3"
        ws.column_dimensions["A"].width = 22
        ws.column_dimensions["B"].width = 7
        for j in range(3, 3 + len(pipes) * len(cols)):
            ws.column_dimensions[get_column_letter(j)].width = 5.5
        ws.row_dimensions[2].height = 95

    # ---- the classification report of every run, one row per label
    ws = wb.create_sheet("Classification report")
    head = ["pipeline", "dataset", "label", "support", "found", "recall", "precision", "F1", "F1 exact", "predicted",
            "leaked chunks", "leaked tokens", "leaked chars"]
    _head(ws, 1, head)
    r = 2
    for x in runs:
        for s in x.get("scores", []):
            vals = [_pipe(d, x), _ds(x), "micro avg (all)" if s["label"] == "ALL" else s["label"], s.get("support"),
                    s.get("found"), s.get("R"), s.get("P"), s.get("F1"), s.get("F1_exact"), s.get("n_pred"),
                    s.get("leaked_chunks"), s.get("leaked_tokens"), s.get("leaked_chars")]
            for j, v in enumerate(vals):
                _put(ws, r, 1 + j, v, rate=4 <= j <= 8)
            if s["label"] == "ALL":
                for j in range(1, len(head) + 1):
                    ws.cell(r, j).fill = AVG
            r += 1
        for name, v in (x.get("averages") or {}).items():
            vals = [_pipe(d, x), _ds(x), f"{name} avg", v.get("support"), None, v.get("R"), v.get("P"), v.get("F1")]
            for j, a in enumerate(vals):
                _put(ws, r, 1 + j, a, rate=4 <= j <= 8).fill = AVG
            r += 1
    ws.auto_filter.ref = f"A1:{get_column_letter(len(head))}{r - 1}"
    ws.freeze_panes = "D2"
    _widths(ws, 30, 11)
    ws.column_dimensions["B"].width = 28
    ws.column_dimensions["C"].width = 18

    # ---- raw labels (before the map) and what they are scored as
    ws = wb.create_sheet("Raw labels")
    _head(ws, 1, ["pipeline", "dataset", "raw label", "ground truth", "predicted", "scored as"])
    lm, ign = d.get("label_map") or {}, set(d.get("ignore") or [])
    r = 2
    for x in runs:
        for lab in sorted(set(x.get("raw_gold", {})) | set(x.get("raw_pred", {}))):
            to = "ignored" if lab in ign else "not scored" if lm.get(lab) == "O" else lm.get(lab, lab)
            for j, v in enumerate([_pipe(d, x), _ds(x), lab, x.get("raw_gold", {}).get(lab),
                                   x.get("raw_pred", {}).get(lab), to]):
                ws.cell(r, 1 + j, v)
            r += 1
    ws.auto_filter.ref = f"A1:F{max(r - 1, 1)}"
    ws.freeze_panes = "A2"
    _widths(ws, 30, 14)
    ws.column_dimensions["B"].width = 28

    # ---- settings
    ws = wb.create_sheet("Settings")
    ws.column_dimensions["A"].width = 22
    ws.column_dimensions["B"].width = 40
    ws.column_dimensions["C"].width = 70
    rows = [("job", job, ""), ("chunk column", d.get("chunk_col"), "")]
    rows += [("pipeline", p.get("name"), p.get("kind")) for p in (d.get("pipelines") or ([d["pipeline"]] if d.get("pipeline") else []))]
    seen = set()
    for x in runs:
        if _ds(x) not in seen:
            seen.add(_ds(x))
            rows.append(("dataset", _ds(x), f"{x.get('kind')} · {x.get('path')}"))
    rows += [("label map", a, b) for a, b in lm.items()]
    rows += [("ignored", a, "") for a in sorted(ign)]
    for i, (a, b, c) in enumerate(rows):
        ws.cell(1 + i, 1, a).font = BOLD
        ws.cell(1 + i, 2, b)
        ws.cell(1 + i, 3, c)

    buf = io.BytesIO()
    wb.save(buf)
    return buf.getvalue()
