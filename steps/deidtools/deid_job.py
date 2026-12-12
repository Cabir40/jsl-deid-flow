"""Structured + free-text de-identification of Snowflake tables, as one standalone script: the De-identification page runs
this file, and its download bundle holds the same file, so a run anywhere (a laptop, a VM, Dataproc, EMR) does the same.

    python deid_job.py --config config.json                       # every table in config["tables"]
    python deid_job.py --config config.json --tables A,B          # some of them
    python deid_job.py --config config.json --preview 20 --tables A --preview-out preview.json   # 20 rows, before / after

For each table:
  1. extract   Snowflake (read-only is enough) -> <extract_dir>/<TABLE>/ as parquet. method "unload": COPY INTO your user stage,
               GET, row count checked, stage emptied (snowflake_unload.py); method "select": the rows streamed with SELECT
               (no stage). A table extracted before (_EXTRACTED.json) is kept unless extract = fresh; extract = skip uses the
               parquet already in <extract_dir>/<TABLE>/.
  2. de-identify batch by batch (batching.py: files grouped by data_<a>_<b>; a batch with _SUCCESS is done, so a re-run continues):
               structured columns with StructuredDeidentification (the map's value is the entity, "" keeps the column),
               free_text columns through the NLP pipeline -> obfuscated <COLUMN> and <COLUMN>_MASKED in both mode
               or <COLUMN>_DEID in single-output mode (the raw value is dropped)
               -> <target>/<TABLE>.parquet/<batch>/
A column in the data but not in the map stops its table: a new column never passes through unchecked.

config.json (paths relative to the config file's folder):
  license            the Spark NLP for Healthcare licence JSON
  snowflake          {account, user, role, warehouse, secrets_file | token_env}: the token comes from the secrets file's
                     "password", else the environment variable token_env (default SNOWFLAKE_TOKEN); never from this file
  database, schema   the Snowflake source;  extract: keep | fresh | skip;  extract_method: unload | select
  extract_dir        where the extracted parquet goes;  target: where the de-identified tables go (local path, gs://, s3a://, abfss://)
  mapping            {TABLE: {COLUMN: action}}: "" keep, "free_text" the pipeline, any other a StructuredDeidentification entity
  tables             the tables to run (empty: every table of the mapping)
  pipeline           {path, text_col: both | obfuscated | masked, bert_model, bert_utils}: bert_* re-point a ModernBERT stage (bundles)
  deid               {seed, days, seconds, ref_source, unnormalized_date_mode};  files_per_batch (0: one batch per file group)
  blob_to_text       RTF / XML / HTML -> plain text before the pipeline (text_utils.py)
  spark              {master, driver_memory, params}: used when no Spark session is running yet (spark-submit / Dataproc: theirs)
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import shutil
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))                    # batching.py, snowflake_unload.py, text_utils.py next to this file

FREE = {"free_text"}


def log(*a):
    print(*a, flush=True)


def fmt(s):
    return f"{int(s) // 3600}h {int(s) % 3600 // 60:02d}m {int(s) % 60:02d}s"


# ---------------------------------------------------------------- config

class Cfg(dict):
    def __init__(self, path):
        self.path = Path(path).resolve()
        super().__init__(json.loads(self.path.read_text()))

    def p(self, key, default=None):
        """a path of the config: relative to the config file's folder; URLs (gs://, s3a://, …) as they are"""
        v = self.get(key, default)
        if v is None:
            return None
        v = str(v)
        return v if "://" in v else str((self.path.parent / v).resolve())

    def sub(self, v):
        return None if v is None else v if "://" in str(v) else str((self.path.parent / str(v)).resolve())


def snowflake_params(cfg):
    sf = dict(cfg.get("snowflake") or {})
    sec = sf.pop("secrets_file", None)
    env = sf.pop("token_env", None) or "SNOWFLAKE_TOKEN"
    token = None
    if sec and Path(cfg.sub(sec)).exists():
        token = json.loads(Path(cfg.sub(sec)).read_text()).get("password")
    token = token or os.environ.get(env)
    if not token:
        raise SystemExit(f"Error: no Snowflake token: put it in the secrets file ({sec or 'none set'}) as \"password\", or in the environment variable {env}")
    return {**{k: v for k, v in sf.items() if v}, "password": token}


# ---------------------------------------------------------------- 1. extract

def extract_select(conn_params, db, schema, table, out, rows_per_file=500_000):
    """the rows streamed with SELECT (read-only access is enough; no stage): data_0_<n>_0.parquet files, dates and timestamps
    as text, as the unload writes them (snowflake_unload.build_select)"""
    import pyarrow.parquet as pq
    import snowflake.connector
    from snowflake_unload import UnloadConfig, build_select
    shutil.rmtree(out, ignore_errors=True)
    os.makedirs(out, exist_ok=True)
    ucfg = UnloadConfig(database=db, schema=schema, local_dir=str(Path(out).parent))
    n = k = 0
    with snowflake.connector.connect(**conn_params) as conn, conn.cursor() as cur:
        cur.execute(build_select(cur, ucfg, table))
        buf, size = [], 0
        for b in cur.fetch_arrow_batches():
            buf.append(b); size += b.num_rows
            if size >= rows_per_file:
                import pyarrow as pa
                pq.write_table(pa.concat_tables(buf), f"{out}/data_0_{k}_0.snappy.parquet"); n += size; k += 1; buf, size = [], 0
        if buf:
            import pyarrow as pa
            pq.write_table(pa.concat_tables(buf), f"{out}/data_0_{k}_0.snappy.parquet"); n += size
    return n


def extract(cfg, tables):
    mode = cfg.get("extract") or "keep"
    if mode == "skip":
        return
    from snowflake_unload import UnloadConfig, unload_table
    conn = snowflake_params(cfg)
    root = Path(cfg.p("extract_dir"))
    db, schema, method = cfg["database"].upper(), cfg["schema"].upper(), cfg.get("extract_method") or "unload"
    for i, t in enumerate(tables, 1):
        mark = root / t / "_EXTRACTED.json"
        if mode == "keep" and mark.exists():
            log(f"[progress] {i}/{len(tables)} extract {t}: kept ({json.loads(mark.read_text())['rows']:,} rows, extracted before)")
            continue
        log(f"[progress] {i}/{len(tables)} extract {t} ({method})")
        t0 = time.time()
        rows = extract_select(conn, db, schema, t, str(root / t)) if method == "select" else \
            unload_table(t, conn, UnloadConfig(database=db, schema=schema, local_dir=str(root)))["rows"]
        mark.write_text(json.dumps({"rows": rows, "time": time.time(), "seconds": round(time.time() - t0, 1), "method": method}))
        log(f"    {t}: {rows:,} rows · {fmt(time.time() - t0)}")


# ---------------------------------------------------------------- 2. de-identify

def plan(cfg, mapping, tables, src_root):
    """per table: (table, source folder, column_map (set_col_mappings), free-text columns); stops on unmapped columns"""
    import pyarrow.parquet as pq
    out = []
    for t in tables:
        src = Path(src_root) / t
        files = sorted(src.glob("*.parquet")) if src.is_dir() else []
        if not files:
            raise SystemExit(f"Error: {t}: no extracted data in {src}: run with extract")
        cols = pq.ParquetFile(files[0]).schema_arrow.names
        m = mapping[t]
        unmapped = [c for c in cols if c not in m]
        if unmapped:
            raise SystemExit(f"Error: {t}: {len(unmapped)} column(s) in the data are not in the mapping: {', '.join(unmapped[:10])}"
                             f"{' …' if len(unmapped) > 10 else ''}. Give each one an action (\"\" keeps it) and run again")
        gone = [c for c in m if c not in cols]
        if gone:
            log(f"note: {t}: {len(gone)} mapped column(s) are not in the data: {', '.join(gone[:10])}")
        out.append((t, src, {c: v for c, v in m.items() if c in cols and v and v not in FREE}, [c for c, v in m.items() if c in cols and v in FREE]))
    return out


def ram_gb():
    try:
        import psutil
        return psutil.virtual_memory().total / 2**30
    except ImportError:
        return 16.0


def start_spark(cfg):
    """the running Spark session (spark-submit, Dataproc, a notebook), else Spark NLP for Healthcare started with the licence"""
    from pyspark.sql import SparkSession
    s = SparkSession.getActiveSession()
    if s is not None:
        log("Spark: the session already running")
        return s
    import sparknlp_jsl
    os.environ.setdefault("PYSPARK_PYTHON", sys.executable)  # Spark's Python workers: this Python (Spark refuses two versions)
    keys = json.loads(Path(cfg.p("license")).read_text())
    os.environ.update({k: str(v) for k, v in keys.items() if v})
    sp = cfg.get("spark") or {}
    dm = str(sp.get("driver_memory") or "auto")
    if dm == "auto" or dm.endswith("%"):
        dm = f"{max(2, int(ram_gb() * (50 if dm == 'auto' else float(dm[:-1])) / 100))}G"
    params = {"spark.driver.memory": dm, "spark.master": sp.get("master") or "local[*]", "spark.kryoserializer.buffer.max": "2000M",
              "spark.driver.maxResultSize": "0", **{k: str(v) for k, v in (sp.get("params") or {}).items()}}
    s = sparknlp_jsl.start(keys["SECRET"], params=params)
    s.sparkContext.setLogLevel("ERROR")
    log(f"Spark started | master {s.sparkContext.master} ({s.sparkContext.defaultParallelism} tasks at once) | driver memory {dm}")
    return s


def relink_bert(pipeline_dir, model_dir, utils_dir):
    """point a ModernBERT stage (an AnnotationConverter whose function runs predict_phi.py) at model_dir and utils_dir: a pipeline
    saved on another machine keeps that machine's paths inside the stage"""
    import base64
    import types
    import cloudpickle
    n = 0
    for f in sorted(Path(pipeline_dir).glob("stages/*AnnotationConverter*/metadata/part-*")):
        lines = f.read_text().splitlines()
        m = json.loads(lines[0])
        pm = m.get("paramMap") or {}
        if not pm.get("functionStr"):
            continue
        fn = cloudpickle.loads(base64.b64decode(pm["functionStr"]))
        names = fn.__code__.co_freevars
        if "model_dir" not in names:
            continue
        cells = dict(zip(names, [c.cell_contents for c in fn.__closure__]))
        cells["model_dir"], cells["utils_dir"] = str(model_dir), str(utils_dir)
        fn2 = types.FunctionType(fn.__code__, fn.__globals__, fn.__name__, fn.__defaults__, tuple(types.CellType(cells[k]) for k in names))
        pm["functionStr"] = base64.b64encode(cloudpickle.dumps(fn2)).decode()
        f.write_text("\n".join([json.dumps(m, separators=(",", ":")), *lines[1:]]) + "\n")
        (f.parent / f".{f.name}.crc").unlink(missing_ok=True)
        n += 1
    return n


def load_pipeline(cfg):
    pc = cfg.get("pipeline") or {}
    if not pc.get("path"):
        return None, None
    from pyspark.ml import PipelineModel
    path = cfg.sub(pc["path"])
    if pc.get("bert_model"):
        n = relink_bert(path, cfg.sub(pc["bert_model"]), cfg.sub(pc.get("bert_utils") or "vendor"))
        log(f"pipeline: its {n} ModernBERT stage(s) use {cfg.sub(pc['bert_model'])}")
    log(f"pipeline: {path}")
    return PipelineModel.load(path), pc.get("text_col") or "obfuscated"


def text_outputs(col, mode):
    """Pipeline annotation columns and their corresponding table column names."""
    if mode == "both":
        return {"obfuscated": col, "masked": f"{col}_MASKED"}
    return {mode: f"{col}_DEID"}


def quote_col(col):
    return "`" + col.replace("`", "``") + "`"


def run_deid_pipeline(pipe, text_col, df, col_list):
    """Run the pipeline once per free-text column and keep the requested outputs."""
    taken = {c.casefold() for c in df.columns}
    for col in col_list:
        for out in text_outputs(col, text_col).values():
            if out == col:
                continue
            if out.casefold() in taken:
                raise SystemExit(f"Error: the de-identification output column `{out}` already exists")
            taken.add(out.casefold())
    # Keep other columns with names reserved by the NLP pipeline under temporary aliases.
    reserved = {"text", "obfuscated", "masked"}
    saved = {}
    for name in df.columns:
        if name.casefold() in reserved:
            alias = f"_deid_input_{name.casefold()}"
            while alias.casefold() in taken:
                alias += "_"
            saved[name] = alias
            taken.add(alias.casefold())
    for col in col_list:
        renamed = {name: alias for name, alias in saved.items() if name != col and name in df.columns}
        for name, alias in renamed.items():
            df = df.withColumnRenamed(name, alias)
        keep = [quote_col(c) for c in df.columns if c != col]
        res = pipe.transform(df.withColumnRenamed(col, "text"))
        outputs = text_outputs(col, text_col)
        missing = [name for name in outputs if name not in res.columns]
        if missing:
            raise SystemExit(f"Error: the pipeline is missing free-text output(s): {', '.join(missing)}. Check the pipeline or select another free-text output.")
        df = res.selectExpr(*keep, *(f"{quote_col(name)}.result[0] as {quote_col(out)}" for name, out in outputs.items()))
        for name, alias in renamed.items():
            df = df.withColumnRenamed(alias, name)
    return df


def deidentify(spark, cfg, tables_plan, pipe, text_col, df_of=None):
    """structured + free text for each table's batches; df_of (preview): the table's rows given, nothing written"""
    from sparknlp_jsl.structured_deidentification import StructuredDeidentification
    d = cfg.get("deid") or {}
    seed = int(d.get("seed", 10))

    def obfuscator(column_map):
        return StructuredDeidentification(spark, column_map, columnsSeed={c: seed for c in column_map}, obfuscateRefSource=d.get("ref_source") or "faker",
                                          unnormalizedDateMode=d.get("unnormalized_date_mode") or "mask", seconds=int(d.get("seconds", 1209600)),
                                          days=int(d.get("days", 14))) if column_map else None

    def one(df, column_map, free, obf):
        res = obf.obfuscateColumns(df, outputAsArray=False) if obf else df
        if free:
            if pipe is None:
                raise SystemExit("Error: the mapping has free_text columns: set pipeline.path")
            if cfg.get("blob_to_text"):
                from text_utils import run_blob_to_text
                res = run_blob_to_text(res, free)
            res = run_deid_pipeline(pipe, text_col, res, free)
        return res

    if df_of is not None:
        (t, _src, column_map, free), = tables_plan
        return one(df_of, column_map, free, obfuscator(column_map))

    from batching import is_done, make_batches, pending_batches
    target = cfg.p("target")
    repart = int((cfg.get("spark") or {}).get("repartition") or 0) or 2 * (os.cpu_count() or 2)
    report = []
    for i, (t, src, column_map, free) in enumerate(tables_plan, 1):
        t0 = time.time()
        out = f"{target.rstrip('/')}/{t}.parquet"
        if "://" not in out:
            os.makedirs(out, exist_ok=True)
        batches = make_batches(str(src), out, int(cfg.get("files_per_batch") or 0) or None)
        if free and text_col == "both" and "://" not in out:
            import pyarrow.parquet as pq
            expected = {name for c in free for name in text_outputs(c, text_col).values()}
            for batch in batches:
                if is_done(batch):
                    part = next(Path(batch["out"]).glob("part-*.parquet"), None)
                    if part is None or not expected.issubset(pq.ParquetFile(part).schema_arrow.names):
                        raise SystemExit(f"Error: {out} has completed batches with different free-text output columns. Choose a new target folder.")
        todo = pending_batches(batches) if "://" not in out else batches
        log(f"\n== {t}: {len(column_map)} structured column(s), {len(free)} free text · {len(batches)} batch(es), {len(todo)} to run")
        obf, rows = obfuscator(column_map), 0
        for j, b in enumerate(todo, 1):
            log(f"[progress] {i}/{len(tables_plan)} {t} · batch {j}/{len(todo)} ({b['name']}, {len(b['files'])} files)")
            tb = time.time()
            res = one(spark.read.parquet(*b["files"]).repartition(repart), column_map, free, obf)
            res.write.mode("overwrite").parquet(b["out"])
            n = spark.read.parquet(b["out"]).count()
            rows += n
            log(f"\tbatch {b['name']}: {n:,} rows · {fmt(time.time() - tb)}")
            del res; gc.collect(); spark.catalog.clearCache()
        report.append({"table": t, "batches": len(batches), "rows_this_run": rows, "structured_columns": len(column_map), "free_text_columns": len(free),
                       "seconds": round(time.time() - t0, 1), "output": out})
        log(f"    {t}: {len(batches)} batch(es) · {rows:,} rows this run · {fmt(time.time() - t0)}")
    return report


# ---------------------------------------------------------------- preview: a few rows, before / after

def sample_rows(cfg, table, n):
    """n rows of a table: from its extracted parquet if there is one, else a SELECT … LIMIT n (read-only)"""
    import pyarrow.parquet as pq
    src = Path(cfg.p("extract_dir")) / table
    files = sorted(src.glob("*.parquet")) if src.is_dir() else []
    if files:
        import pyarrow as pa
        parts = []
        for file in files:
            for batch in pq.ParquetFile(file).iter_batches(batch_size=n):
                part = batch.slice(0, n)
                parts.append(part)
                n -= part.num_rows
                if n == 0:
                    return pa.Table.from_batches(parts).to_pandas(), "extracted parquet"
        data = pa.Table.from_batches(parts) if parts else pq.ParquetFile(files[0]).schema_arrow.empty_table()
        return data.to_pandas(), "extracted parquet"
    import snowflake.connector
    from snowflake_unload import UnloadConfig, build_select
    with snowflake.connector.connect(**snowflake_params(cfg)) as conn, conn.cursor() as cur:
        q = build_select(cur, UnloadConfig(database=cfg["database"], schema=cfg["schema"], local_dir="."), table) + f" LIMIT {int(n)}"
        cur.execute(q)
        return cur.fetch_pandas_all(), "Snowflake"


def preview(cfg, mapping, table, n, out):
    df, where = sample_rows(cfg, table, n)
    m = mapping[table]
    unmapped = [c for c in df.columns if c not in m]
    column_map = {c: v for c, v in m.items() if c in df.columns and v and v not in FREE}
    free = [c for c, v in m.items() if c in df.columns and v in FREE]
    spark = start_spark(cfg)
    pipe, text_col = load_pipeline(cfg) if free else (None, None)
    mapped = df.drop(columns=unmapped)
    rows = mapped.astype(str).where(mapped.notna(), None)
    order_col = "_deid_preview_row"
    while order_col.casefold() in {c.casefold() for c in rows.columns}:
        order_col += "_"
    # one partition: a pandas frame is otherwise split per CPU, each part a Python worker (slow on a big machine)
    indexed = [(i, *r) for i, r in enumerate(rows.itertuples(index=False, name=None))]
    schema = ", ".join([f"{order_col} bigint", *(f"{quote_col(c)} string" for c in rows.columns)])
    sdf = spark.createDataFrame(spark.sparkContext.parallelize(indexed, 1), schema)
    res = deidentify(spark, cfg, [(table, None, column_map, free)], pipe, text_col, df_of=sdf).orderBy(order_col).drop(order_col).toPandas()
    cols = []
    for c in rows.columns:
        outputs = text_outputs(c, text_col) if c in free else {}
        col = {"column": c, "action": m[c] or "keep", "out": next(iter(outputs.values()), c)}
        if len(outputs) > 1:
            col["outputs"] = outputs
        cols.append(col)
    Path(out).write_text(json.dumps({"table": table, "from": where, "rows": len(rows), "unmapped": unmapped, "columns": cols,
                                     "before": rows.to_dict(orient="records"), "after": res.astype(str).where(res.notna(), None).to_dict(orient="records")}, default=str))
    log(f"[deid_job] preview {table}: {len(rows)} rows from {where} -> {out}")


# ---------------------------------------------------------------- main

def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--tables", default="", help="comma-separated: these tables only")
    ap.add_argument("--preview", type=int, default=0, help="n rows of one table, before / after (nothing is written but --preview-out)")
    ap.add_argument("--preview-out", default="preview.json")
    a = ap.parse_args(argv)
    cfg = Cfg(a.config)
    mapping = json.loads(Path(cfg.p("mapping")).read_text())
    tables = [t for t in a.tables.split(",") if t] or cfg.get("tables") or list(mapping)
    missing = [t for t in tables if t not in mapping]
    if missing:
        raise SystemExit(f"Error: not in the mapping: {', '.join(missing)}")
    if a.preview:
        return preview(cfg, mapping, tables[0], a.preview, a.preview_out)
    log(f"{cfg.get('database')}.{cfg.get('schema')} · {len(tables)} table(s) · extract: {cfg.get('extract') or 'keep'} · target {cfg.p('target')}")
    t0 = time.time()
    extract(cfg, tables)
    if cfg.get("deidentify", True) is False:
        log(f"\n[deid_job] extracted {len(tables)} table(s) -> {cfg.p('extract_dir')}")
        return []
    tp = plan(cfg, mapping, tables, cfg.p("extract_dir"))
    spark = start_spark(cfg)
    pipe, text_col = load_pipeline(cfg) if any(f for *_, f in tp) else (None, None)
    report = deidentify(spark, cfg, tp, pipe, text_col)
    Path(cfg.path.parent / "report.json").write_text(json.dumps(report, indent=1))
    log(f"\n[deid_job] {len(report)} table(s) de-identified · {sum(r['rows_this_run'] for r in report):,} rows this run · {fmt(time.time() - t0)} -> {cfg.p('target')}")
    return report


if __name__ == "__main__":
    main()
