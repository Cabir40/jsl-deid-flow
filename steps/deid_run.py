"""A De-identification run (runs in a De-identification environment's Python, steps/deid_env.py): for each table of a mapping,
  1. extract   Snowflake -> data/snowflake/<DB>/<SCHEMA>/<TABLE>/ as parquet (steps/deidtools/snowflake_unload.py: COPY INTO the user
               stage, GET with retries, the row count checked, the stage emptied); a table already extracted (_EXTRACTED.json) is kept
               unless extract = fresh
  2. de-identify, batch by batch (steps/deidtools/batching.py: the files grouped by data_<a>_<b>, files_per_batch each; a batch with
               _SUCCESS is done, so a re-run continues): structured columns with StructuredDeidentification (the map's value = the entity;
               "" = kept as it is), free_text columns through the chosen pipeline -> <COLUMN>_DEID (the original column is dropped)
     -> data/deid/<DB>/<SCHEMA>/<TABLE>.parquet/<batch>/
Columns in the data but not in the map stop the table (a new column never passes through unchecked).

params: env, connection (a Snowflake connection's name), mapping (name), tables [names] (empty: every table of the map), extract
(skip | keep | fresh), deidentify (bool), files_per_batch (0: one batch per file group), seed, days, seconds, ref_source,
unnormalized_date_mode, pipeline {kind, name} (for free_text columns), text_col (the pipeline's output column: obfuscated | masked),
blob_to_text (RTF / XML / HTML -> text before the pipeline)
"""
from __future__ import annotations

import gc
import json
import time
from pathlib import Path

from steps.common import C, load_job, save_json, start_spark

job, P, cfg = load_job()
from server import deidsetup as D  # noqa: E402
cfg["license"] = D.env(P["env"]).get("license") or cfg["license"]          # the licence the environment was built with

mp = D.get_mapping(P["mapping"])
DB, SCHEMA, tmap = mp["database"], mp["schema"], mp["tables"]
tables = P.get("tables") or list(tmap)
missing = [t for t in tables if t not in tmap]
if missing:
    raise SystemExit(f"Error: not in the mapping {P['mapping']}: {', '.join(missing)}")
FREE = {"free_text"}
ext_root = Path(cfg["data_dir"]) / "snowflake" / DB / SCHEMA
out_root = Path(cfg["data_dir"]) / "deid" / DB / SCHEMA
EXTRACT, DEID = P.get("extract") or "keep", P.get("deidentify", True)
fmt = lambda s: f"{int(s) // 3600}h {int(s) % 3600 // 60:02d}m {int(s) % 60:02d}s"   # noqa: E731
print(f"mapping {P['mapping']}: {DB}.{SCHEMA} · {len(tables)} table(s) · extract: {EXTRACT} · de-identify: {'yes' if DEID else 'no'}", flush=True)
report = []

# ---- 1. extract
if EXTRACT != "skip":
    from steps.deidtools.snowflake_unload import UnloadConfig, unload_table
    conn = D.connection_params(P["connection"])
    ucfg = UnloadConfig(database=DB, schema=SCHEMA, local_dir=str(ext_root))
    for i, t in enumerate(tables, 1):
        mark = ext_root / t / "_EXTRACTED.json"
        if EXTRACT == "keep" and mark.exists():
            print(f"[progress] {i}/{len(tables)} extract {t}: kept ({json.loads(mark.read_text())['rows']:,} rows, extracted before)", flush=True)
            continue
        print(f"[progress] {i}/{len(tables)} extract {t}", flush=True)
        t0 = time.time()
        res = unload_table(t, conn, ucfg)
        save_json(mark, {"rows": res["rows"], "time": time.time(), "seconds": round(time.time() - t0, 1), "job": job.name})
        print(f"    {t}: {res['rows']:,} rows · {fmt(time.time() - t0)}", flush=True)

if not DEID:
    print(f"\n[deid_run] extracted {len(tables)} table(s) -> {ext_root}\nDONE", flush=True)
    raise SystemExit(0)

# ---- 2. de-identify: check every table first (before Spark starts)
import pyarrow.parquet as pq  # noqa: E402
from steps.deidtools.batching import make_batches, pending_batches  # noqa: E402
plans = []
for t in tables:
    src = ext_root / t
    files = sorted(src.glob("*.parquet")) if src.is_dir() else []
    if not files:
        raise SystemExit(f"Error: {t}: no extracted data in {src}: run with extract")
    cols = pq.ParquetFile(files[0]).schema_arrow.names
    m = tmap[t]
    unmapped = [c for c in cols if c not in m]
    if unmapped:
        raise SystemExit(f"Error: {t}: {len(unmapped)} column(s) in the data are not in the mapping: {', '.join(unmapped[:10])}"
                         f"{' …' if len(unmapped) > 10 else ''}. Give each one an action (\"\" keeps it) and run again")
    gone = [c for c in m if c not in cols]
    if gone:
        print(f"note: {t}: {len(gone)} mapped column(s) are not in the data: {', '.join(gone[:10])}", flush=True)
    column_map = {c: v for c, v in m.items() if c in cols and v and v not in FREE}          # set_col_mappings
    free = [c for c, v in m.items() if c in cols and v in FREE]
    plans.append((t, src, column_map, free))
if any(f for *_, f in plans) and not P.get("pipeline"):
    raise SystemExit("Error: the mapping has free_text columns: choose a pipeline for them")

spark = start_spark(cfg)
from sparknlp_jsl.structured_deidentification import StructuredDeidentification  # noqa: E402
repart = C.repartition(cfg)
seed, days, seconds = int(P.get("seed", 10)), int(P.get("days", 14)), int(P.get("seconds", 1209600))
pipe, text_col = None, P.get("text_col") or "obfuscated"
if any(f for *_, f in plans):
    from sparknlp.pretrained import PretrainedPipeline
    pk = P["pipeline"]
    if pk["kind"] == "base":
        pipe = PretrainedPipeline(cfg["models"]["base_pipelines"].get(pk["name"], pk["name"]), "en", "clinical/models").model
    else:
        pdir = {**C.named(cfg, "models", "pipelines"), **C.app_outputs(cfg, "pipeline")}.get(pk["name"])
        if not pdir:
            raise SystemExit(f"Error: no pipeline {pk['name']}")
        pipe = PretrainedPipeline.from_disk(str(pdir)).model
    print(f"free text: pipeline {pk['name']} · output column {text_col} -> <COLUMN>_DEID", flush=True)


def run_deid_pipeline(df, col_list):
    """the user's run_deid_pipeline: each column becomes `text`, the pipeline runs, its output's first result is <col>_DEID"""
    for col in col_list:
        df = df.withColumnRenamed(col, "text")
        keep = [c for c in df.columns if c != "text"]
        res = pipe.transform(df)
        if text_col not in res.columns:
            raise SystemExit(f"Error: the pipeline makes no `{text_col}` column (it has {', '.join(res.columns)}): choose its output column")
        df = res.selectExpr(*[f"`{c}`" for c in keep], f"{text_col}.result[0] as `{col}_DEID`")
    return df


total = sum(1 for _ in plans)
for i, (t, src, column_map, free) in enumerate(plans, 1):
    t0 = time.time()
    out = out_root / f"{t}.parquet"
    batches = make_batches(str(src), str(out), int(P.get("files_per_batch") or 0) or None)
    todo = pending_batches(batches)
    print(f"\n== {t}: {len(column_map)} structured column(s), {len(free)} free text · {len(batches)} batch(es), {len(todo)} to run", flush=True)
    obf = StructuredDeidentification(spark, column_map, columnsSeed={c: seed for c in column_map}, obfuscateRefSource=P.get("ref_source") or "faker",
                                     unnormalizedDateMode=P.get("unnormalized_date_mode") or "skip", seconds=seconds, days=days) if column_map else None
    rows = 0
    for j, b in enumerate(todo, 1):
        print(f"[progress] {i}/{total} {t} · batch {j}/{len(todo)} ({b['name']}, {len(b['files'])} files)", flush=True)
        tb = time.time()
        df = spark.read.parquet(*b["files"]).repartition(repart)
        res = obf.obfuscateColumns(df, outputAsArray=False) if obf else df
        if free:
            if P.get("blob_to_text"):
                from steps.deidtools.text_utils import run_blob_to_text
                res = run_blob_to_text(res, free)
            res = run_deid_pipeline(res, free)
        res.write.mode("overwrite").parquet(b["out"])
        n = spark.read.parquet(b["out"]).count()
        rows += n
        print(f"\tbatch {b['name']}: {n:,} rows · {fmt(time.time() - tb)}", flush=True)
        del df, res; gc.collect(); spark.catalog.clearCache()
    done = sum(1 for b in batches if (Path(b["out"]) / "_SUCCESS").exists())
    report.append({"table": t, "batches": len(batches), "done": done, "rows_this_run": rows, "structured_columns": len(column_map),
                   "free_text_columns": len(free), "kept_columns": sum(1 for v in tmap[t].values() if not v), "seconds": round(time.time() - t0, 1),
                   "output": str(out)})
    print(f"    {t}: {done}/{len(batches)} batches done · {rows:,} rows this run · {fmt(time.time() - t0)}", flush=True)

import csv  # noqa: E402
with open(job / "report.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(report[0]) if report else ["table"])
    w.writeheader(); w.writerows(report)
save_json(job / "summary.json", {"mapping": P["mapping"], "database": DB, "schema": SCHEMA, "tables": report})
print(f"\n[deid_run] {len(report)} table(s) de-identified · {sum(r['rows_this_run'] for r in report):,} rows this run -> {out_root}\nDONE", flush=True)
