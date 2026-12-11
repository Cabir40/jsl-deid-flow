"""Prediction job (the Prediction stage, earlier "Pre-annotate"): run a de-id pipeline over notes, a CoNLL or a
pre-annotation in batches (as notebooks/03.2, batch version); mode eval also scores the predictions against the input's
labels (as notebook 04.5, which the Evaluate stage did before).

Every finished batch is saved at once as data/preannotation/<output>.parquet/batch_NNN.snappy.parquet; a re-run with
the same output name continues with the first missing batch (after checking that the saved batches hold the same rows).
The input: notes (a CSV / parquet with text), a CoNLL (the note text is rebuilt from its tokens as Spark NLP's
CoNLL reader does it: a space between tokens, an empty line between sentences) or a pre-annotation (its text; each text once). Mode eval: the ground truth is the
CoNLL's tags or the pre-annotation's ner_chunk; after each part's batches, its predictions are read back from the
output and scored: job/eval/summary.json + per part errors / notes files (the Evaluate report).

Several datasets: each one in turn, with its own outputs (server/stages.py prediction_outputs), and one evaluation
report with a row per dataset and part.

params: datasets [{kind: notes | conll | preannotation, name, path, outputs {all} | {test, train}, use (25% | 300)}] (older jobs: data
        {kind, name, path} or notes = a name in config data.notes, with output / outputs at the top level), split (all |
        test_train; older jobs: test | train), pipeline {kind: saved | base | app, name}, batch_size, test_size,
        n_sample (every dataset; a dataset's use wins), repartition, mode (predict | eval), and for eval: ignore [labels], label_map, chunk_col
"""
from __future__ import annotations

import gc
import json
import re
import shutil
import time
from pathlib import Path

import pandas as pd

from steps.common import C, load_job, save_json, start_spark
from server import evalscore as E
from server import labels as LBL

job, P, cfg = load_job()
COLS = ["doc_id", "PATIENT_EMPI", "DOCUMENT_TYPE", "DOCUMENT_TITLE", "DOCUMENT_STATUS", "NOTE_DATE",
        "DOCUMENT_EVENT_ID", "CHILD_EVENT_ID", "text", "length"]          # kept when the data has them
OUT_COLS = ["document", "splitter", "token", "ner_chunk", "ner_label", "masked", "obfuscated"]   # kept when the pipeline makes them
if P.get("mode") == "eval" and P.get("chunk_col") and P["chunk_col"] not in OUT_COLS:
    OUT_COLS.append(P["chunk_col"])                                   # the column that is scored
batch_size = int(P["batch_size"])

EVAL = P.get("mode") == "eval"
split = P.get("split", "all")
if P.get("datasets"):
    DS = P["datasets"]
else:                                                            # older jobs: one input, its outputs at the top level
    D0 = P.get("data") or {"kind": "notes", "name": P["notes"], "path": None}
    DS = [{**D0, "outputs": P["outputs"] if split == "test_train" else {split if split in ("test", "train") else "all": P["output"]}}]
MANY = len(DS) > 1
PIPES = P.get("pipelines") or [P["pipeline"]]                   # several: each one over each dataset (the same parts)
MULTI = len(PIPES) > 1


def load_data(D):
    """-> (notes frame with doc_id + text (+ the notes' columns), {doc_id: (ground-truth spans, its tokens)})"""
    gold = {}
    if D["kind"] == "notes":
        path = Path(D["path"]) if D.get("path") else C.named(cfg, "data", "notes")[D["name"]]
        df = pd.read_csv(path) if path.suffix == ".csv" else pd.read_parquet(path)
        if EVAL:
            raise SystemExit(f"{D['name']}: evaluation needs ground truth: notes have none (connect a CoNLL or a pre-annotation)")
        print(f"notes {D['name']}: {len(df)} notes", flush=True)
    elif D["kind"] == "conll":
        notes = E.conll_notes(Path(D["path"]))
        df = pd.DataFrame({"doc_id": [n["doc_id"] for n in notes], "text": [n["text"] for n in notes]})
        gold = {n["doc_id"]: (n["gold"], n.get("tokens")) for n in notes}
        print(f"CoNLL {D['name']}: {len(df)} notes, {sum(len(g) for g, _t in gold.values())} labelled chunks · the note text is rebuilt "
              "from its tokens (a space between tokens, an empty line between sentences, as Spark NLP reads a CoNLL)", flush=True)
    else:
        notes = E.preannotation_notes(Path(D["path"]), extra=tuple(COLS), tokens=EVAL)
        df = pd.DataFrame([{k: v for k, v in n.items() if k not in ("gold", "tokens")} for n in notes])
        gold = {n["doc_id"]: (n["gold"], n.get("tokens")) for n in notes}
        print(f"pre-annotation {D['name']}: {len(df)} notes (each text once), {sum(len(g) for g, _t in gold.values())} chunks in its "
              "ner_chunk" + (" = the ground truth" if EVAL else ""), flush=True)
    if "length" not in df:
        df["length"] = df.text.str.len()
    if "doc_id" not in df:
        df["doc_id"] = [f"{i:06d}" for i in range(len(df))]       # the row number in the notes file
    n_long = int((df.length >= 100000).sum())
    df = df[df.length < 100000].reset_index(drop=True)
    if n_long:
        print(f"WARNING: {n_long} notes of 100,000+ characters left out", flush=True)
    if not len(df):
        raise SystemExit(f"Error: {D['name']}: no notes to predict" + (f" (all {n_long} have 100,000+ characters)" if n_long else ""))
    return df, gold


def outputs_of(D, pk):
    """dataset D's output names {part: name} for pipeline pk (several pipelines: D["outputs"][pipeline name])"""
    return D["outputs"][pk["name"]] if MULTI else D["outputs"]


def split_parts(D, df):
    """-> [(part, notes, output name of the first pipeline)]: N sample (fixed, before the split), then the split (as 03.2)"""
    seed = (cfg["data"].get("split") or {}).get("random_state", 42)
    u = LBL.parse_use(D.get("use")) if D.get("use") else None
    if u:                                                        # use (this dataset): a fixed random part, before the split
        n = max(1, int(len(df) * u[1] / 100 + 0.5)) if u[0] == "pct" else int(u[1])   # half up, as the page shows it
        if n < len(df):
            n_all = len(df)
            df = df.sample(n=n, random_state=seed).sort_index().reset_index(drop=True)
            print(f"use {D['use']} of {D['name']}: {len(df)} of {n_all} notes (random, seed {seed}; the same use gives the "
                  "same notes)", flush=True)
    elif P.get("n_sample") and int(P["n_sample"]) < len(df):   # N sample (every dataset): a fixed random sample
        n_all = len(df)
        df = df.sample(n=int(P["n_sample"]), random_state=seed).sort_index().reset_index(drop=True)
        print(f"N sample: {len(df)} of {n_all} notes (random, seed {seed}; the same N gives the same notes)", flush=True)
    outs = outputs_of(D, PIPES[0])
    if split in ("test", "train", "test_train"):
        from sklearn.model_selection import train_test_split
        sp = cfg["data"].get("split") or {}
        test_size = float(P.get("test_size") or sp.get("test_size") or 0.25)
        strat = sp.get("stratify") if sp.get("stratify") in df.columns else None
        if sp.get("stratify") and not strat:
            print(f"stratify column {sp['stratify']} is not in the notes: a random split", flush=True)
        try:
            train_df, test_df = train_test_split(df, test_size=test_size, random_state=sp.get("random_state", 42),
                                                 stratify=df[strat] if strat else None)
        except ValueError as e:                          # e.g. a small N sample: a patient with one note
            print(f"a stratified split is not possible here ({e}): a random split", flush=True)
            train_df, test_df = train_test_split(df, test_size=test_size, random_state=sp.get("random_state", 42))
        print(f"split: test {len(test_df)} / train {len(train_df)} notes (test size {test_size})", flush=True)
        if split == "test_train":
            parts = [("test", test_df, outs["test"]), ("train", train_df, outs["train"])]
        else:                                                    # older jobs: one part
            parts = [(split, test_df if split == "test" else train_df, outs[split])]
    else:
        parts = [("all", df, outs["all"])]
    if P.get("sample_n"):                                        # older jobs only
        parts = [(a, d.head(int(P["sample_n"])), o) for a, d, o in parts]
    print(f"{D['name']}: " + " · ".join(f"{a} {len(d)} notes -> {o}" for a, d, o in parts), flush=True)
    return parts


EXISTING = P.get("existing") or "continue"                     # an output that holds saved batches: continue | replace
BATCH_FILE = re.compile(r"^(batch_\d+\.snappy\.parquet|_tmp_batch_\d+|_source\.json)$")


def pipeline_dir(pk):
    return None if pk["kind"] == "base" else (C.named(cfg, "models", "pipelines") if pk["kind"] == "saved" else C.app_outputs(cfg, "pipeline")).get(pk["name"])


def made_by(pk):
    """which pipeline, and which build of it: kept with an output (_source.json)"""
    d = pipeline_dir(pk)
    m = Path(d) / "metadata" if d else None
    return {"kind": pk["kind"], "name": pk["name"], "built": round(m.stat().st_mtime, 1) if m and m.is_dir() else None}


def size_of(out_dir) -> int:
    """the batch size of an output: a run that continues saved batches cuts the notes as they were cut (the first saved batch's
    rows), whatever the batch size is now; else the job's (0: no batches, every note at once)"""
    files = sorted(Path(out_dir).glob("batch_*.snappy.parquet")) if EXISTING != "replace" else []
    if files and files[0].name == "batch_000.snappy.parquet":
        import pyarrow.parquet as pq
        return pq.ParquetFile(files[0]).metadata.num_rows or batch_size
    return batch_size


def saved_batches(out_dir, selected_df, pk):
    """-> ({batch: rows} of the saved batches, a problem or None): each saved batch must hold the same notes (ids and texts) as now, made
    by the same build of the same pipeline: else an evaluation would score old predictions as this pipeline's"""
    done, bad = {}, []
    files, now, src = sorted(out_dir.glob("batch_*.snappy.parquet")), made_by(pk), out_dir / "_source.json"
    if files and src.exists():
        was = json.loads(src.read_text())
        if was.get("built") != now["built"] or (not now["built"] and (was.get("kind"), was.get("name")) != (now["kind"], now["name"])):
            return {}, f"its saved batches were made by {'an earlier build of ' if was.get('name') == now['name'] else ''}{was.get('name')}, not by {now['name']} as it is now"
    elif files and now["built"] and min(f.stat().st_mtime for f in files) < now["built"]:      # an output from before _source.json
        return {}, f"its saved batches are older than the build of {now['name']}"
    ids = lambda d: sorted(zip(d["doc_id"].astype(str), d["text"].fillna("").astype(str).map(hash)))   # noqa: E731
    bs = size_of(out_dir) or len(selected_df)
    for f in files:
        k = int(re.match(r"batch_(\d+)\.", f.name)[1])
        saved = pd.read_parquet(f, columns=["doc_id", "text"])
        if ids(saved) != ids(selected_df.iloc[k * bs:(k + 1) * bs]):
            bad.append(f.name)
        done[k] = len(saved)
    return done, (f"{len(bad)} of its {len(done)} saved batches hold other notes than now ({', '.join(bad[:3])}"
                  f"{' …' if len(bad) > 3 else ''})" if bad else None)


for _pk in PIPES:                                                # told now, not after Spark has started
    if _pk["kind"] != "base" and not (pipeline_dir(_pk) and Path(pipeline_dir(_pk)).exists()):
        raise SystemExit(f"Error: the pipeline {_pk['name']} is not there: build it first")

# ---- every dataset first (a wrong file fails before Spark starts): its parts and their outputs
todo_parts = []                                                  # (D, part, notes, output name, gold)
for i, D in enumerate(DS):
    if MANY:
        print(f"\ndataset {i + 1}/{len(DS)}: {D['name']} ({D['kind']})", flush=True)
    df, gold = load_data(D)
    todo_parts += [(D, part, d, o, gold) for part, d, o in split_parts(D, df)]
# several pipelines: the same parts (the same notes and split) for each one, its own outputs; pipeline after pipeline
todo_parts = [(pk, D, part, d, outputs_of(D, pk)[part], gold) for pk in PIPES for (D, part, d, _o, gold) in todo_parts]
if MULTI:
    print("pipelines: " + " · ".join(f"{pk['name']} ({pk['kind']})" for pk in PIPES) + " · each one over each dataset", flush=True)

# ---- outputs that exist already (before Spark starts): continue their saved batches, or replace them
problems = []
for pk, D, part, d, o, gold in todo_parts:
    out_dir = C.place(cfg, "preannotation", f"{o}.parquet")
    if not out_dir.exists():
        continue
    other = sorted(f.name for f in out_dir.iterdir() if not BATCH_FILE.match(f.name))
    if other:                                                    # not a Prediction output: never touched
        raise SystemExit(f"Error: {out_dir} holds other files than a Prediction job's batches ({', '.join(other[:3])}): "
                         "use another output name")
    if EXISTING == "replace":
        gone = [f for f in out_dir.iterdir() if BATCH_FILE.match(f.name)]
        for f in gone:
            shutil.rmtree(f) if f.is_dir() else f.unlink()
        if gone:
            print(f"replace: {o} - its {len(gone)} saved batch files deleted, predicted again", flush=True)
        continue
    _, bad = saved_batches(out_dir, d.reset_index(drop=True), pk)
    if bad:
        problems.append(o)
        print(f"{o}: {bad}", flush=True)
if problems:                                                     # the first line of the error: short (the job list shows 300 chars)
    raise SystemExit(f"Error: {', '.join(problems)} hold an earlier run with other notes or another build of the pipeline (see the log): "
                     "nothing was changed. Run again and choose Replace, or use another output name")

# ---- the pipeline
spark = start_spark(cfg)
from sparknlp.pretrained import PretrainedPipeline  # noqa: E402
from pyspark.sql import functions as F  # noqa: E402
def load_pipeline(pk):
    if pk["kind"] == "base":
        name = cfg["models"]["base_pipelines"][pk["name"]]
        print("pipeline: JSL pretrained", name, flush=True)
        return PretrainedPipeline(name, "en", "clinical/models").model
    pdir = C.named(cfg, "models", "pipelines")[pk["name"]] if pk["kind"] == "saved" else C.app_outputs(cfg, "pipeline")[pk["name"]]
    print("pipeline:", pdir, flush=True)
    return PretrainedPipeline.from_disk(str(pdir)).model


pk = PIPES[0]
repartition_num = int(P.get("repartition") or C.repartition(cfg))
print(f"partitions per batch: {repartition_num} (never more than the batch's rows)", flush=True)


def run_part(label, part_df, out_name, model, pk):
    """03.2 run_in_batches: every finished batch saved at once; a re-run continues with the first missing batch"""
    selected_df = part_df.reset_index(drop=True)
    print(f"\n== {label}: {len(selected_df)} notes", flush=True)
    out_dir = C.place(cfg, "preannotation", f"{out_name}.parquet")   # data/preannotation/<name>.parquet
    assert not list(out_dir.glob("part-*")), f"{out_dir} has an output of another run: use another output name"
    out_dir.mkdir(parents=True, exist_ok=True)
    keep = [c for c in COLS if c in selected_df.columns]
    bs = size_of(out_dir) or len(selected_df)                     # 0: one batch, every note at once
    if batch_size and bs != batch_size:
        print(f"its saved batches have {bs} notes each: the rest is cut the same way (not {batch_size})", flush=True)
    n_batches = (len(selected_df) + bs - 1) // bs
    done, bad = saved_batches(out_dir, selected_df, pk)          # checked before Spark started; again, to be safe
    if bad:
        raise SystemExit(f"Error: {out_name}: {bad}. Run again and choose 'Replace', or use another output name")
    save_json(out_dir / "_source.json", made_by(pk))
    todo = [b for b in range(n_batches) if b not in done]
    print(f"{n_batches} batches of {bs} -> {out_dir}\n\talready done: {len(done)} batches"
          + (f" | starting with batch {todo[0]}" if todo else " | nothing left to do"), flush=True)
    times = []
    for b in todo:
        t0 = time.time()
        batch_df = selected_df.iloc[b * bs:(b + 1) * bs][keep]
        batch_df = batch_df.fillna({c: "" for c in batch_df.select_dtypes("object").columns})
        sdf = spark.createDataFrame(batch_df).repartition(min(repartition_num, len(batch_df)))
        res = model.transform(sdf)
        if EVAL and chunk_col not in res.columns:            # told before the first batch, not after the last
            raise SystemExit(f"Error: {pk['name']} makes no `{chunk_col}` column: nothing to evaluate")
        tmp = out_dir / f"_tmp_batch_{b:03d}"
        res.select(*keep, *[c for c in OUT_COLS if c in res.columns]).withColumn("batch", F.lit(b))\
            .repartition(1).write.mode("overwrite").parquet(str(tmp))
        next(tmp.glob("part-*.parquet")).rename(out_dir / f"batch_{b:03d}.snappy.parquet")
        shutil.rmtree(tmp)
        times.append(time.time() - t0)
        n_done = len(done) + len(times)
        print(f"\tbatch {b}: {len(batch_df)} rows, {times[-1]:.0f} sec | done {n_done}/{n_batches} | "
              f"about {sum(times) / len(times) * (n_batches - n_done) / 3600:.1f} h left", flush=True)
        del sdf, res, batch_df; gc.collect(); spark.catalog.clearCache()
    try:                                                 # keep what the app knows about it (info panels)
        from server import datainfo as _DI
        _DI.info(cfg, "preannotation", out_dir)
    except Exception as _e:                               # noqa: BLE001
        print("info:", _e, flush=True)
    print(f"[part] {label} done -> {out_dir}", flush=True)
    return out_dir


# ---- mode eval: each part's predictions (read back from its output, so a resumed run scores every batch) vs the labels
label_map = {k: v for k, v in (P.get("label_map") or {}).items() if k and v}
ignore = set(P.get("ignore") or [])
chunk_col = P.get("chunk_col") or "ner_chunk"
eval_dir = job / "eval"
summary = {"pipeline": PIPES[0], "pipelines": PIPES, "chunk_col": chunk_col, "label_map": label_map, "ignore": sorted(ignore), "datasets": [],
           "inputs": [{k: v for k, v in D.items() if k != "outputs"} for D in DS], "mode": "eval", "scoring": E.SCORING}
seen_pred = {}                                                    # pipeline name -> {label: predicted chunks}


def eval_part(k, pk, D, part, part_df, out_dir, seconds, gold):
    import pyarrow.parquet as pq
    eval_dir.mkdir(exist_ok=True)
    files = sorted(out_dir.glob("batch_*.snappy.parquet"))
    cols = pq.ParquetFile(files[0]).schema_arrow.names
    if chunk_col not in cols:
        raise SystemExit(f"the pipeline makes no `{chunk_col}` column: nothing to evaluate")
    ids = [str(x) for x in part_df.doc_id]
    texts, pred = dict(zip(ids, part_df.text)), {}
    no_tok = {i for i in ids if gold.get(i, ([], None))[1] is None}    # a pre-annotation without a token column: the pipeline's tokens
    toks = {}
    for f in files:
        if no_tok and "token" in cols:
            t = pq.read_table(f, columns=["doc_id", "token"]).to_pydict()
            toks.update((str(d), tk or []) for d, tk in zip(t["doc_id"], t["token"]) if str(d) in no_tok)
        t = pq.read_table(f, columns=["doc_id", chunk_col]).to_pydict()
        for did, ch in zip(t["doc_id"], t[chunk_col]):
            pred[str(did)] = E.chunk_spans(ch, text=texts.get(str(did)))
    lost = sum(i not in pred for i in ids)
    if lost:
        print(f"WARNING: {lost} notes have no prediction in {out_dir.name}", flush=True)
    notes_ = []
    for i in ids:
        g, tk = gold.get(i, ([], None))
        notes_.append({"doc_id": i, "text": texts[i], "gold": g, "pred": pred.get(i, []),
                       "tokens": E.tag_tokens(toks.get(i), g, texts[i]) if tk is None else tk})
    name = D["name"] if part == "all" else f"{D['name']}_{part}"
    entry = E.report(eval_dir, k, name, D["kind"], D.get("path") or "", notes_, label_map, ignore, seconds, D["kind"] == "conll")
    entry["output"], entry["pipeline"], entry["dataset"] = out_dir.name, pk["name"], name
    summary["datasets"].append(entry)
    save_json(eval_dir / "summary.json", summary)            # after every part: a stopped job keeps what it has
    seen = seen_pred.setdefault(pk["name"], {})
    for lab, c in entry["raw_pred"].items():
        seen[lab] = seen.get(lab, 0) + c
    a, T = entry["scores"][-1], entry["token"]
    f3 = lambda x: "—" if x is None else f"{x:.3f}"  # noqa: E731
    m = (T["plain"]["labels"]["averages"] or {}).get("micro") or {}
    h = (T["plain"]["phi"]["averages"] or {}).get("micro") or {}
    print(f"[evaluate] {pk['name'] + ' · ' if MULTI else ''}{name}: tokens: F1 {f3(m.get('F1'))} · P {f3(m.get('P'))} · R {f3(m.get('R'))} · PHI or not: F1 {f3(h.get('F1'))}"
          f" · leaked {T['leaked_tokens']} of {T['phi_tokens']} PHI tokens | chunks: F1 {f3(a['F1'])} · leaked {a['leaked_chunks']} of {a['support']}, {a['partial_chunks']} more in part", flush=True)


if EVAL:
    if label_map:
        print("label map: " + ", ".join(f"{a} -> {b}" for a, b in sorted(label_map.items())), flush=True)
    if ignore:
        print("ignored labels (both sides): " + ", ".join(sorted(ignore)), flush=True)
outs, model, loaded = [], None, None
for k, (pk, D, part, part_df, out_name, gold) in enumerate(todo_parts):
    if loaded != pk:                                     # the next pipeline: one in memory at a time
        model = None; gc.collect(); spark.catalog.clearCache()
        if MULTI:
            print(f"\n#### pipeline {PIPES.index(pk) + 1}/{len(PIPES)}: {pk['name']}", flush=True)
        model, loaded = load_pipeline(pk), pk
    t0 = time.time()
    label = part if not MANY else D["name"] if part == "all" else f"{D['name']} {part}"
    label = f"{pk['name']} · {label}" if MULTI else label
    outs.append(run_part(label, part_df, out_name, model, pk))
    if EVAL:
        eval_part(k, pk, D, part, part_df, outs[-1], time.time() - t0, gold)
if EVAL:
    try:                                                 # the labels each pipeline really predicts (label mapping tables)
        from server import labels as LB
        for pk_ in PIPES:
            if seen_pred.get(pk_["name"]):
                LB.save_pipeline_seen(cfg, pk_, seen_pred[pk_["name"]], job.name)
    except Exception as e:                               # noqa: BLE001
        print("labels:", e, flush=True)
print("\nDONE", " ".join(map(str, outs)))
