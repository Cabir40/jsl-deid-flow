"""Labels of CoNLL files: entity counts per label (kept on disk once computed, until the file changes), label mapping
(file label -> new label, or O to drop it), and the labels a ModernBERT model knows.

A flow's CoNLL node can carry a `label_map`; the stage that reads the node gets a mapped copy (made once, cached in
data/conll/_mapped/), never the original file changed."""
from __future__ import annotations

import hashlib
import json
import re
import time
from pathlib import Path

from deidflow import config as C

CACHE = C.HOME / "cache" / "labels"
LABEL_RE = re.compile(r"^[A-Za-z0-9_.-]{1,60}$")


def _key(path: Path) -> Path:
    return CACHE / (hashlib.sha1(str(path.resolve()).encode()).hexdigest()[:20] + ".json")


def stats(path: Path) -> dict:
    """{labels: {LABEL: entities}, tokens, notes} of a CoNLL file; an entity starts at B-X, or at I-X not after X"""
    path = Path(path)
    st = path.stat()
    k = _key(path)
    if k.exists():
        c = json.loads(k.read_text())
        if c.get("v") == 2 and c.get("mtime") == st.st_mtime and c.get("size") == st.st_size:
            return c
    labels, tokens, notes, prev = {}, 0, 0, None
    with open(path, encoding="utf-8", errors="replace") as f:
        for line in f:
            if line.startswith("-DOCSTART-"):
                notes += 1; prev = None
                continue
            p = line.split()
            if len(p) < 2:                                  # a sentence break ends an entity
                prev = None
                continue
            tokens += 1
            t = p[-1]
            if t.startswith("B-") or (t.startswith("I-") and prev != t[2:]):
                labels[t[2:]] = labels.get(t[2:], 0) + 1
            prev = t[2:] if t[:2] in ("B-", "I-") else None
    c = {"v": 2, "path": str(path), "mtime": st.st_mtime, "size": st.st_size, "notes": notes or (1 if tokens else 0), "tokens": tokens,
         "labels": dict(sorted(labels.items(), key=lambda x: -x[1])), "computed": time.time()}
    CACHE.mkdir(parents=True, exist_ok=True)
    k.write_text(json.dumps(c))
    return c


def clean_map(m: dict | None) -> dict:
    """a label map from the browser / flow file: only real changes, valid names; 'O' = drop the label"""
    out = {}
    for a, b in (m or {}).items():
        a, b = str(a).strip(), str(b).strip()
        if not a or not b or a == b:
            continue
        if not LABEL_RE.match(a) or not LABEL_RE.match(b):
            raise ValueError(f"label map {a!r} -> {b!r}: letters, digits, _ . - only")
        out[a] = b
    return out


USE_RE = re.compile(r"^\s*(?:(\d+(?:\.\d+)?)\s*%|(\d+))\s*$")


def parse_use(v) -> tuple[str, float] | None:
    """how much of a CoNLL to use: '25%' -> ('pct', 25.0), '300' -> ('n', 300) notes; '', 'all', '100%' -> None (all)"""
    s = str(v if v is not None else "").strip().lower()
    if s in ("", "all"):
        return None
    m = USE_RE.match(s)
    if not m:
        raise ValueError(f"use {v!r}: a share like 25% or a number of notes like 300")
    if m[1] is not None:
        pct = float(m[1])
        if not 0 < pct <= 100:
            raise ValueError(f"use {v!r}: a share between 0 and 100%")
        return None if pct == 100 else ("pct", pct)
    n = int(m[2])
    if n < 1:
        raise ValueError(f"use {v!r}: at least 1 note")
    return ("n", n)


def conll_units(lines: list[str]) -> tuple[list[str], list[list[str]], str]:
    """a CoNLL's lines (with their line ends) -> (lines before the first unit, units, "notes" | "sentences"): a unit is
    a note (-DOCSTART- block), or a sentence when the file has fewer than 2 notes (its -DOCSTART- line then stays on top)"""
    n_doc = sum(1 for x in lines if x.startswith("-DOCSTART-"))
    head, units, cur = [], [], None
    if n_doc >= 2:                                       # notes: a -DOCSTART- line starts one
        for x in lines:
            if x.startswith("-DOCSTART-"):
                cur = [x]; units.append(cur)
            elif cur is None:
                head.append(x)
            else:
                cur.append(x)
        return head, units, "notes"
    for x in lines:                                      # sentences: a blank line ends one
        if x.startswith("-DOCSTART-"):
            head.append(x)
            continue
        if not x.strip():
            if cur:
                cur.append(x); cur = None
            elif units:
                units[-1].append(x)                      # extra blank lines stay with the sentence before
            else:
                head.append(x)
            continue
        if cur is None:
            cur = []; units.append(cur)
        cur.append(x)
    return head, units, "sentences"


def write_conll_units(dst: Path, head: list[str], units: list[list[str]]) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    with open(dst, "w", encoding="utf-8") as f:
        f.writelines(head)
        for u in units:
            f.writelines(u)
            if u and u[-1].strip():                      # the last unit of the file may end without a blank line
                f.write("\n")


def sample_conll(src: Path, dst: Path, use: tuple[str, float], seed: int = 13) -> dict:
    """a random part of a CoNLL -> dst (the kept units in their file order). The unit is a note (-DOCSTART- block); a
    file with fewer than 2 notes is sampled by sentence (its -DOCSTART- line kept on top). A number counts notes, or
    sentences in a file sampled by sentence"""
    import random
    lines = Path(src).read_text(encoding="utf-8", errors="replace").splitlines(keepends=True)
    head, units, unit = conll_units(lines)
    total = len(units)
    k = max(1, int(total * use[1] / 100 + 0.5)) if use[0] == "pct" else int(use[1])   # half up, as the page shows it
    k = min(k, total)
    keep = sorted(random.Random(seed).sample(range(total), k)) if k < total else list(range(total))
    write_conll_units(dst, head, [units[i] for i in keep])
    return {"unit": unit, "total": total, "kept": len(keep), "path": str(dst)}


def apply_map(src: Path, dst: Path, m: dict) -> dict:
    """src CoNLL -> dst with the labels mapped (O = drop), then I-X that doesn't follow X -> B-X; everything else as is"""
    n_changed, prev = 0, None
    tmp = dst.with_name(dst.name + ".tmp")
    dst.parent.mkdir(parents=True, exist_ok=True)
    with open(src, encoding="utf-8") as fi, open(tmp, "w", encoding="utf-8") as fo:
        for line in fi:
            p = line.split()
            if line.startswith("-DOCSTART-") or len(p) < 2:      # a new note or sentence: the BIO repair starts again
                prev = None
                fo.write(line)
                continue
            t = p[-1]
            if t[:2] in ("B-", "I-"):
                lab = m.get(t[2:], t[2:])
                new = "O" if lab == "O" else t[:2] + lab
                if new.startswith("I-") and prev != lab:
                    new = "B-" + lab
                if new != t:
                    n_changed += 1
                p[-1] = new
                prev = None if new == "O" else lab
            else:
                prev = None
            fo.write(" ".join(p) + "\n")
    tmp.replace(dst)
    return {"tags_changed": n_changed, "path": str(dst)}


def mapped_dst(cfg: dict, src: Path, m: dict) -> Path:
    """where the mapped copy of src for this map is kept (nothing is made)"""
    m = clean_map(m)
    if not m:
        return Path(src)
    h = hashlib.sha1((str(Path(src).resolve()) + json.dumps(m, sort_keys=True)).encode()).hexdigest()[:10]
    return C.place(cfg, "conll", "_mapped", f"{Path(src).stem}__{h}.conll")


def mapped_path(cfg: dict, src: Path, m: dict) -> Path:
    """the mapped copy of src for this map (made now if missing or older than src)"""
    m = clean_map(m)
    if not m:
        return Path(src)
    dst = mapped_dst(cfg, src, m)
    if not dst.exists() or dst.stat().st_mtime < Path(src).stat().st_mtime:
        apply_map(Path(src), dst, m)
    return dst


def model_labels(model_dir: Path) -> list[str]:
    """the entity labels a ModernBERT model predicts (config.json id2label, without B- / I-)"""
    cfgf = Path(model_dir) / "config.json"
    if not cfgf.exists():
        return []
    id2 = json.loads(cfgf.read_text()).get("id2label") or {}
    return sorted({v[2:] for v in id2.values() if v[:2] in ("B-", "I-")})


def model_map_needed(model_dir: Path, m: dict) -> dict:
    """the part of a label map that changes the model's own labels (keys it has, mapped to something else)"""
    have = set(model_labels(model_dir))
    return {a: b for a, b in clean_map(m).items() if a in have}


def relabel_model(base: Path, out: Path, m: dict) -> dict:
    """a copy of a token-classification model with its labels mapped: labels mapped to the same target are merged
    (the new output row starts as the mean of their rows, as notebook 04.2), renamed ones keep their row, O drops it.
    B- and I- rows stay separate. Saves model + tokenizer to `out`; the base folder is not touched."""
    import shutil
    import torch
    from transformers import AutoModelForTokenClassification
    m = clean_map(m)
    model = AutoModelForTokenClassification.from_pretrained(str(base))
    old = model.config.id2label
    rows: dict[str, list[int]] = {}
    for i in sorted(old, key=int):
        t = old[i]
        if t == "O":
            rows.setdefault("O", []).append(int(i)); continue
        lab = m.get(t[2:], t[2:])
        if lab == "O":
            continue                                       # dropped
        rows.setdefault(t[:2] + lab, []).append(int(i))
    if "O" in rows:                                        # O first
        rows = {"O": rows.pop("O"), **rows}
    head = model.classifier
    new = torch.nn.Linear(head.in_features, len(rows), bias=head.bias is not None)
    with torch.no_grad():
        for j, idx in enumerate(rows.values()):
            new.weight[j] = head.weight[idx].mean(0)
            if head.bias is not None:
                new.bias[j] = head.bias[idx].mean(0)
    model.classifier = new
    model.num_labels = len(rows)
    labels = list(rows)
    model.config.id2label = {i: l for i, l in enumerate(labels)}
    model.config.label2id = {l: i for i, l in enumerate(labels)}
    model.config.num_labels = len(labels)
    out.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(out))
    for f in Path(base).iterdir():                         # the tokenizer is unchanged: copy its files
        if f.is_file() and (f.name.startswith(("tokenizer", "special_tokens", "vocab", "merges")) or f.suffix in (".model", ".txt")):
            shutil.copy2(f, out / f.name)
    merged = {t: [old[i] for i in idx] for t, idx in rows.items() if len(idx) > 1}
    dropped = sorted({old[i][2:] for i in old if old[i] != "O" and m.get(old[i][2:]) == "O"})
    renamed = {old[idx[0]][2:]: t[2:] for t, idx in rows.items() if len(idx) == 1 and t != "O" and old[idx[0]] != t}
    return {"labels_before": len(old), "labels_after": len(labels), "merged": merged, "renamed": renamed, "dropped": dropped,
            "path": str(out)}


# ---------------------------------------------------------------- labels of pre-annotations and pipelines (evaluation)

def preannotation_stats(cfg: dict, path: Path) -> dict:
    """{labels: {LABEL: chunks}, notes} of a pre-annotation: its ner_chunk labels (from the app's data info, kept)"""
    from . import datainfo as DI
    d = DI.info(cfg, "preannotation", path)
    rows = (d.get("table") or {}).get("rows") or []
    notes = next((v for k, v in d.get("facts") or [] if k.startswith("notes")), "")
    return {"labels": {str(k): int(v) for k, v in rows}, "notes": int(str(notes).split(" ")[0].replace(",", "") or 0)
            if str(notes)[:1].isdigit() else 0, "tokens": 0}


def pipeline_ref(art: dict) -> dict:
    """a pipeline artifact -> {kind: base | saved | app, name} (as the pre-annotation and evaluation jobs get it)"""
    return {"kind": "base" if art["kind"] == "base_pipeline" else "saved" if art["source"] == "config" else "app",
            "name": art["ref"]}


def _pl_key(pk: dict) -> Path:
    return CACHE / ("pl_" + hashlib.sha1(f"{pk['kind']}:{pk['name']}".encode()).hexdigest()[:20] + ".json")


def save_pipeline_seen(cfg: dict, pk: dict, counts: dict, job: str) -> None:
    """an evaluation's predicted labels, kept for the pipeline (the label mapping table shows them next time)"""
    k = _pl_key(pk)
    c = json.loads(k.read_text()) if k.exists() else {"pipeline": pk, "labels": {}, "jobs": []}
    for lab, n in counts.items():
        c["labels"][lab] = max(int(c["labels"].get(lab, 0)), int(n))
    c["jobs"] = (c["jobs"] + [job])[-20:]
    CACHE.mkdir(parents=True, exist_ok=True)
    k.write_text(json.dumps(c))


def _stage_meta(stage: Path) -> dict:
    f = next(iter(sorted((stage / "metadata").glob("part-*"))), None)
    try:
        return json.loads(f.read_text().splitlines()[0]) if f else {}
    except (ValueError, IndexError, OSError):
        return {}


def _static_pipeline_labels(pdir: Path, out_col: str = "ner_chunk") -> tuple[list[str], int]:
    """what a saved pipeline's chunk column can hold, from the stage files: NER model classes (NER converters' and
    mergers' white / black lists applied) and ModernBERT stages' labels. Rule stages (contextual parsers, regex / text
    matchers) keep their labels in binary files: they are counted, not read. -> (labels, rule stages)"""
    from . import library as L
    if (pdir / "custom.json").exists():                        # a Custom Pipeline: its build knew every label, renamed ones too
        d = json.loads((pdir / "custom.json").read_text())
        return sorted(d["labels"]), int(d.get("unknown") or 0)   # unknown: the Models Hub's rule models, their labels are not listed
    cols: dict[str, set] = {}
    bert_dirs = {b.get("stage"): b.get("model_dir") for b in L.bert_stage_paths(pdir) if b.get("model_dir")}
    n_rules = 0
    for st in sorted((pdir / "stages").iterdir()) if (pdir / "stages").is_dir() else []:
        m = _stage_meta(st)
        pm, cls = m.get("paramMap") or {}, str(m.get("class", ""))
        out, ins = pm.get("outputCol"), pm.get("inputCols") or []
        if isinstance(ins, str):
            ins = [ins]
        if not out:
            continue
        if pm.get("classes"):                                   # NER model
            cols[out] = {c[2:] for c in pm["classes"] if c[:2] in ("B-", "I-")}
        elif st.name in bert_dirs:                              # ModernBERT (AnnotationConverter)
            cols[out] = set(model_labels(Path(str(bert_dirs[st.name]))))
        elif "NerConverter" in cls or "Merge" in cls or "MERGE" in st.name or "NER_CONVERTER" in st.name:
            labs = set().union(*[cols.get(c, set()) for c in ins]) if ins else set()
            wl, bl = set(pm.get("whiteList") or []), set(pm.get("blackList") or [])
            cols[out] = (labs & wl if wl else labs) - bl
        elif any(x in cls for x in ("ContextualParser", "RegexMatcher", "TextMatcher", "EntityRuler")):
            n_rules += 1
            cols[out] = {pm["entityValue"]} if pm.get("entityValue") else set()
    labels = cols.get(out_col)
    if labels is None:
        labels = set().union(*cols.values()) if cols else set()
    return sorted(labels), n_rules


def pipeline_labels(cfg: dict, art: dict) -> dict:
    """the labels a pipeline predicts, as well as the app can tell without running it: {labels, seen, static, rules,
    note}. seen = labels it really predicted (the app's evaluations of it, and pre-annotations it made)."""
    pk = pipeline_ref(art)
    seen: dict[str, int] = {}
    k = _pl_key(pk)
    if k.exists():
        seen.update(json.loads(k.read_text()).get("labels") or {})
    from deidflow import jobs as J
    n = 0
    for jd in J.all_jobs(cfg, "prediction"):                 # pre-annotations made with this pipeline
        if n >= 3:
            break
        try:
            p = J.info(jd).get("params") or {}
        except (OSError, ValueError):
            continue
        if pk not in (p.get("pipelines") or [p.get("pipeline")]):
            continue
        from . import stages as S_
        outs = S_.prediction_job_outputs(p, pk.get("name") if p.get("pipelines") else None)
        for o in outs:
            d = C.place(cfg, "preannotation", f"{o}.parquet", make=False)
            if d.is_dir() and any(d.glob("*.parquet")):
                try:
                    for lab, c in preannotation_stats(cfg, d)["labels"].items():
                        seen[lab] = max(seen.get(lab, 0), c)
                    n += 1
                except Exception:                              # noqa: BLE001
                    pass
    pdir = None
    if pk["kind"] == "base":
        name = (cfg["models"].get("base_pipelines") or {}).get(art["ref"], art["ref"])
        cache = C.spark_params(cfg).get("spark.jsl.settings.pretrained.cache_folder") or str(Path.home() / "cache_pretrained")
        hits = sorted(Path(cache).glob(f"{name}_*")) if Path(cache).exists() else []
        pdir = hits[-1] if hits else None
    elif art.get("path"):
        pdir = Path(art["path"])
    static, rules = _static_pipeline_labels(pdir) if pdir and pdir.is_dir() else ([], 0)
    note = ""
    if not pdir or not pdir.is_dir():
        note = "the pipeline is not on this machine yet (a JSL one downloads on first use)"
    elif rules and not seen:
        note = f"{rules} rule stages: their labels show once the pipeline has run here (evaluation or pre-annotation)"
    return {"labels": sorted(set(static) | set(seen)), "seen": seen, "static": static, "rules": rules, "note": note}
