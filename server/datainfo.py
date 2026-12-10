"""What the app knows about each data file / model: counts, columns, labels, stages, ... Computed once (when it is
imported, made by a stage, or first looked at) and kept in <app home>/cache/info/ until the file changes.

info(cfg, kind, path) -> {kind, path, size, facts: [[name, value], ...], table: {title, columns, rows} | None}
"""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

from deidflow import config as C

CACHE = C.HOME / "cache" / "info"
VERSION = 2


def _sig(p: Path) -> list:
    """what decides that the cached info is stale: size + newest mtime (+ file count for folders)"""
    if p.is_file():
        st = p.stat()
        return [st.st_size, st.st_mtime, 1]
    fs = [f for f in p.rglob("*") if f.is_file()]
    return [sum(f.stat().st_size for f in fs), max((f.stat().st_mtime for f in fs), default=0), len(fs)]


def _human(n: float) -> str:
    return f"{n / 2**30:.2f} GB" if n >= 2**30 else f"{n / 2**20:.1f} MB" if n >= 2**20 else f"{max(1, round(n / 1024))} KB"


def info(cfg: dict, kind: str, path: str | Path | None, ref: str = "") -> dict:
    if kind in C.BY_NAME:
        return {**_base_pipeline(cfg, ref, str(path or "").split(" · ")[0]), "kind": kind}
    p = Path(str(path))
    if not p.exists():
        return {"kind": kind, "path": str(p), "missing": True, "facts": [["state", "not on disk (yet)"]], "table": None}
    sig = _sig(p)
    k = CACHE / (hashlib.sha1(f"{kind}:{p.resolve()}".encode()).hexdigest()[:20] + ".json")
    if k.exists():
        c = json.loads(k.read_text())
        if c.get("v") == VERSION and c.get("sig") == sig:
            return c
    fn = {"notes": _notes, "conll": _conll, "preannotation": _preannotation, "bert": _bert, "pipeline": _pipeline,
          "guard": _guard, "rule_based": _rule_based, "ner": _ner, "phi_guard": _phi_guard}.get(kind)
    out = fn(p) if fn else {"facts": [], "table": None}
    out = {"v": VERSION, "sig": sig, "kind": kind, "path": str(p), "size": sig[0], "computed": time.time(), **out}
    out["facts"] = [["size", _human(sig[0])]] + out["facts"]
    CACHE.mkdir(parents=True, exist_ok=True)
    k.write_text(json.dumps(out, default=str))
    return out


def _phi_guard(p: Path) -> dict:
    if (p / "meta.json").exists():                       # a DecisionModel of the Models Hub
        m = json.loads((p / "meta.json").read_text())
        return {"facts": [["Models Hub", m.get("hub")], ["question", m.get("mode") or "leak"]], "table": None}
    c = json.loads((p / "config.json").read_text()) if (p / "config.json").exists() else {}
    facts = [["type", "ONNX, run by its score.py"]] + [[k, str(c[k])] for k in ("threshold", "params") if c.get(k) is not None]
    return {"facts": facts + ([["outputs", ", ".join(map(str, c["outputs"]))]] if isinstance(c.get("outputs"), list) else []), "table": None}


def _ner(p: Path) -> dict:
    """an NER model of models/ner/<name>/ (Train Spark NER): its meta.json"""
    m = json.loads((p / "meta.json").read_text()) if (p / "meta.json").exists() else {}
    facts = [["type", m.get("title") or m.get("type") or "?"], ["labels", ", ".join(m.get("labels") or []) or "?"],
             ["reads", ", ".join(m.get("reads") or [])], ["chunk column", m.get("chunk_col") or "?"]]
    facts += [[k, str(v)] for k, v in (m.get("facts") or {}).items()]
    return {"facts": facts, "table": None}


def _notes(p: Path) -> dict:
    import pandas as pd
    df = pd.read_parquet(p) if p.suffix == ".parquet" or p.is_dir() else pd.read_csv(p, sep="\t" if p.suffix == ".tsv" else ",")
    facts = [["notes (rows)", f"{len(df):,}"], ["columns", ", ".join(map(str, df.columns))]]
    table = None
    if "text" in df:
        L = df.text.fillna("").astype(str).str.len()
        facts += [["text length", f"avg {L.mean():,.0f} · median {L.median():,.0f} · max {L.max():,} chars"],
                  ["empty texts", f"{int((L == 0).sum()):,}"], ["repeated texts", f"{int(df.text.duplicated().sum()):,}"]]
    else:
        facts.append(["⚠ text", "no `text` column: pre-annotation needs one"])
    for col in ("PATIENT_EMPI", "patient_id"):
        if col in df:
            facts.append(["patients", f"{df[col].nunique():,} ({col})"])
    for col in ("NOTE_DATE", "note_date", "DATE"):
        if col in df:
            d = pd.to_datetime(df[col], errors="coerce").dropna()
            if len(d):
                facts.append(["dates", f"{d.min():%Y-%m-%d} → {d.max():%Y-%m-%d} ({col})"])
            break
    for col in ("DOCUMENT_TYPE", "document_type", "DOCUMENT_TITLE"):
        if col in df:
            vc = df[col].fillna("—").astype(str).value_counts()
            table = {"title": f"{col} · {vc.size} values", "columns": [col, "notes"],
                     "rows": [[k, int(v)] for k, v in vc.head(15).items()]}
            break
    return {"facts": facts, "table": table}


def _conll(p: Path) -> dict:
    from . import labels as LB
    st = LB.stats(p)
    sents = 0
    with open(p, encoding="utf-8", errors="replace") as f:
        prev_blank = True
        for line in f:
            blank = not line.strip() or line.startswith("-DOCSTART-")
            sents += (not blank and prev_blank)
            prev_blank = blank
    n_ent = sum(st["labels"].values())
    return {"facts": [["notes", f"{st['notes']:,}"], ["sentences", f"{sents:,}"], ["tokens", f"{st['tokens']:,}"],
                      ["entities", f"{n_ent:,} · {len(st['labels'])} labels"]],
            "table": {"title": "entities per label", "columns": ["label", "entities"], "rows": [[k, v] for k, v in st["labels"].items()]}}


def _preannotation(p: Path) -> dict:
    import collections
    import pyarrow.parquet as pq
    files = sorted(p.glob("*.parquet")) if p.is_dir() else [p]
    if not files:
        return {"facts": [["state", "no parquet file yet"]], "table": None}
    cols = pq.ParquetFile(files[0]).schema_arrow.names            # top-level columns (not the nested leaves)
    labels, n_rows, n_chunks, texts = collections.Counter(), 0, 0, set()
    for f in files:
        t = pq.read_table(f, columns=[c for c in ("text", "ner_chunk") if c in cols]).to_pydict()
        n_rows += len(t.get("text") or t.get("ner_chunk") or [])
        for cell in t.get("ner_chunk") or []:
            for a in cell or []:
                labels[(a.get("metadata") or {}).get("entity", "?") if isinstance(a.get("metadata"), dict)
                       else dict(a.get("metadata") or []).get("entity", "?")] += 1
                n_chunks += 1
        texts.update(hash(x) for x in t.get("text") or [])
    facts = [["notes (rows)", f"{n_rows:,}" + (f" · {len(texts):,} unique texts" if texts else "")],
             ["batch files", str(len(files))], ["chunks", f"{n_chunks:,} · {n_chunks / max(1, n_rows):.1f} per note · {len(labels)} labels"],
             ["columns", ", ".join(cols)]]
    if "masked" not in cols:
        facts.append(["⚠ masked", "no `masked` column: the PHI leak check needs one"])
    return {"facts": facts, "table": {"title": "chunks per label", "columns": ["label", "chunks"],
                                      "rows": [[k, v] for k, v in labels.most_common()]}}


def _bert(p: Path) -> dict:
    cfgf = p / "config.json"
    if not cfgf.exists():
        return {"facts": [["⚠ config.json", "missing: not a model folder"]], "table": None}
    c = json.loads(cfgf.read_text())
    ents = sorted({v[2:] for v in (c.get("id2label") or {}).values() if v[:2] in ("B-", "I-")})
    facts = [["type", f"{c.get('model_type', '?')} · {c.get('num_hidden_layers', '?')} layers · hidden {c.get('hidden_size', '?')}"],
             ["max length", str(c.get("max_position_embeddings", "?"))], ["labels", f"{len(ents)}: {', '.join(ents)}"]]
    meta = p.parent / "train_meta.json"
    if meta.exists():                                  # trained by the app (finetune_phi.py)
        m = json.loads(meta.read_text())
        facts += [["trained from", str(m.get("base"))], ["train data", ", ".join(Path(x).name for x in m.get("train") or [])],
                  ["data size", f"{m.get('train_docs')} notes · {m.get('train_windows')} windows"],
                  ["best dev tok F1", f"{m.get('best_dev_tok_f1') or 0:.4f}"]]
        new = sorted({x[2:] for x in m.get("new_labels") or [] if x != "O"})
        if new:
            facts.append(["new labels", ", ".join(new)])
    return {"facts": facts, "table": None}


def _pipeline(p: Path) -> dict:
    from . import library as L
    stages = sorted(d.name for d in (p / "stages").iterdir() if d.is_dir()) if (p / "stages").is_dir() else []
    names = ["_".join(s.split("_")[1:-1]) or s for s in stages]
    facts = [["stages", str(len(stages))]]
    for s in L.bert_stage_paths(p):
        facts.append(["ModernBERT stage", f"{s.get('model_dir')} · " + ("✓ found here" if s.get("ok") else "✗ not on this machine: relink it")])
    return {"facts": facts, "table": {"title": "stages", "columns": ["#", "stage"], "rows": [[i, n] for i, n in enumerate(names)]}}


def _guard(p: Path) -> dict:
    facts = []
    q = p / "questions.json"
    if q.exists():
        qs = json.loads(q.read_text())
        names = list(qs) if isinstance(qs, dict) else [x.get("name", "?") if isinstance(x, dict) else str(x) for x in qs]
        facts.append(["questions", ", ".join(map(str, names))])
    run = p / "run.json"
    if run.exists():
        r = json.loads(run.read_text())
        for k in ("encoder", "base", "model"):
            if k in r:
                facts.append([k, str(r[k])[:120]])
    return {"facts": facts, "table": None}


def _base_pipeline(cfg: dict, ref: str, name: str) -> dict:
    cache = C.spark_params(cfg).get("spark.jsl.settings.pretrained.cache_folder") or str(Path.home() / "cache_pretrained")
    hits = sorted(Path(cache).glob(f"{name}_*")) if name and Path(cache).exists() else []
    facts = [["JSL model", name or "?"],
             ["downloaded", f"yes · {_human(sum(f.stat().st_size for f in hits[-1].rglob('*') if f.is_file()))} in {cache}" if hits
              else "not yet: it downloads with the licence on first use"]]
    return {"kind": "base_pipeline", "path": None, "facts": facts, "table": None}


def _rule_based(p: Path) -> dict:
    """a rule set's folder: its rules.yaml, and what Rule-based model / Build Pipeline built from it"""
    from . import rules as RU
    try:
        rs = RU.parse((p / "rules.yaml").read_text(), p.name)
    except (ValueError, OSError) as e:
        return {"facts": [["rules.yaml", f"⚠ {e}"]], "table": None}
    built = (p / "model").exists()
    facts = [["labels", ", ".join(rs["labels"]) or "in the model"], ["type", {"regex": "RegexMatcherInternal", "contextual": "ContextualParser",
                                                "phrases": "TextMatcherInternal"}[rs["type"]]],
             ["description", str(rs.get("description") or "—")],
             ["fitted model", f"{p / 'model'} (load it with <Class>Model.load)" if built else "not built yet (run a Rule-based model stage)"]]
    table = None
    if rs.get("model"):
        pass
    elif rs["type"] == "regex":
        table = {"title": "rules", "columns": ["rule", "label", "regex (parts expanded)"], "rows": [[x["name"], x["label"], x["text"][:160] + ("…" if len(x["text"]) > 160 else "")] for x in rs["items"][:200]]}
    elif rs["type"] == "phrases":
        table = {"title": "phrases", "columns": ["phrase", "label"], "rows": [[x["text"], x["label"]] for x in rs["items"][:200]]}
    return {"facts": facts, "table": table}
