"""
Snowflake -> local Parquet extractor for whole tables.

Steps per table:
  1. COPY INTO a private folder in your user stage (@~/unload/<DB>/<SCHEMA>/<TABLE>/) as Parquet.
     Date/timestamp columns are written as strings, so very old dates are kept exactly
     and Spark has no calendar/rebase problems.
  2. GET the files to the local folder, with retries. A retry downloads only the files
     that are still missing.
  3. Verify that the local row count equals the rows Snowflake unloaded.
  4. REMOVE the files from the stage, but only after a complete, verified download.

All settings come from outside, through UnloadConfig. Nothing is hardcoded here.

Usage in a notebook:
    from jsl_utils.snowflake_unload import UnloadConfig, run_tables, resume_download

    cfg = UnloadConfig(
        database="EDW_STG",
        schema="CLINICAL",
        local_dir=f"{work_dir}/data/base_tables",
    )
    results = run_tables(table_list, CONNECTION_PARAMETERS, cfg)

    # if a download failed but the stage files are still there (same cfg):
    resume_download("FCT_CLIN_PROCEDURE", CONNECTION_PARAMETERS, cfg)
"""

import os
import shutil
import time
from dataclasses import dataclass
from pathlib import Path

import pyarrow.parquet as pq
import snowflake.connector


# ----------------------------------------------------------------------------
# Settings: set these from the notebook
# ----------------------------------------------------------------------------
@dataclass
class UnloadConfig:
    database: str                          # e.g. "EDW_STG"
    schema: str                            # e.g. "CLINICAL"
    local_dir: str                         # one sub-folder per table is created here
    ts_fmt: str = "YYYY-MM-DD HH24:MI:SS"  # format for timestamp columns written as strings
    convert_tz_to_utc: bool = True         # TIMESTAMP_TZ / LTZ -> UTC before formatting
    max_file_size: int = 100_000_000       # ~100 MB per Parquet file
    parallel: int = 32                     # parallel downloads; halves on each retry
    retries: int = 3
    files_per_get: int = 200               # missing files requested per GET call on retries

    def __post_init__(self):
        self.database = self.database.upper()
        self.schema = self.schema.upper()

    def stage(self, table_name):
        # one stage folder per database/schema/table, so same-named tables in two schemas never mix
        return f"@~/unload/{self.database}/{self.schema}/{table_name}/"

    def local_path(self, table_name):
        return os.path.abspath(os.path.join(self.local_dir, table_name))


# ----------------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------------
def _fmt_duration(seconds):
    h, rem = divmod(int(seconds), 3600)
    m, s = divmod(rem, 60)
    return f"{h}h {m:02d}m {s:02d}s"


def _list_stage_files(cur, stage):
    rows = cur.execute(f"LIST {stage}").fetchall()
    return {os.path.basename(r[0]) for r in rows}


def _local_parquet_files(out):
    return {f for f in os.listdir(out) if f.endswith(".parquet")}


def _local_row_count(out):
    return sum(pq.ParquetFile(os.path.join(out, f)).metadata.num_rows
               for f in _local_parquet_files(out))


def build_select(cur, cfg, table_name):
    """SELECT for the table, with all date/timestamp columns converted to strings."""
    cur.execute(
        f"""SELECT COLUMN_NAME, DATA_TYPE
            FROM {cfg.database}.INFORMATION_SCHEMA.COLUMNS
            WHERE TABLE_SCHEMA = %s AND TABLE_NAME = %s
            ORDER BY ORDINAL_POSITION""",
        (cfg.schema, table_name),
    )
    columns = cur.fetchall()
    if not columns:
        raise RuntimeError(f"{table_name}: no columns found in {cfg.database}.{cfg.schema} "
                           f"(wrong name or no access?)")

    cols = []
    for name, dtype in columns:
        q = f'"{name}"'
        if dtype in ("TIMESTAMP_TZ", "TIMESTAMP_LTZ"):
            expr = f"CONVERT_TIMEZONE('UTC', {q})::TIMESTAMP_NTZ" if cfg.convert_tz_to_utc else f"{q}::TIMESTAMP_NTZ"
            cols.append(f"TO_VARCHAR({expr}, '{cfg.ts_fmt}') AS {q}")
        elif dtype == "TIMESTAMP_NTZ":
            cols.append(f"TO_VARCHAR({q}, '{cfg.ts_fmt}') AS {q}")
        elif dtype == "DATE":
            cols.append(f"TO_VARCHAR({q}, 'YYYY-MM-DD') AS {q}")
        else:
            cols.append(q)
    return f"SELECT {', '.join(cols)} FROM {cfg.database}.{cfg.schema}.{table_name}"


# ----------------------------------------------------------------------------
# Step 1: unload to stage
# ----------------------------------------------------------------------------
def _copy_to_stage(cur, cfg, table_name):
    stage = cfg.stage(table_name)
    cur.execute(f"REMOVE {stage}")   # clear leftovers from earlier runs
    result = cur.execute(f"""
        COPY INTO {stage}
        FROM ({build_select(cur, cfg, table_name)})
        FILE_FORMAT = (TYPE = PARQUET)
        HEADER = TRUE
        MAX_FILE_SIZE = {cfg.max_file_size}
        OVERWRITE = TRUE
    """).fetchone()
    return result[0] if result else 0   # rows_unloaded


# ----------------------------------------------------------------------------
# Step 2: download with retries (only missing files)
# ----------------------------------------------------------------------------
def _download(cur, cfg, table_name, out, parallel=None):
    stage = cfg.stage(table_name)
    target = Path(out).as_uri() + "/"     # local folder as a file URL for GET
    parallel = parallel or cfg.parallel
    stage_files = _list_stage_files(cur, stage)
    if not stage_files:
        raise RuntimeError(f"{table_name}: no files in {stage} - nothing was unloaded")

    def _clean_parts():
        for f in os.listdir(out):                       # drop broken partial downloads
            if f.endswith(".part"):
                os.remove(os.path.join(out, f))

    _clean_parts()
    missing = sorted(stage_files - _local_parquet_files(out))
    if not missing:
        print(f"    all {len(stage_files)} files already present")
        return stage_files

    for attempt in range(1, cfg.retries + 1):
        print(f"    attempt {attempt}: downloading {len(missing)} of {len(stage_files)} files (parallel={parallel})")
        try:
            if len(missing) == len(stage_files):
                cur.execute(f"GET {stage} '{target}' PARALLEL = {parallel}")
            else:
                # request only the missing files; '[.]' avoids backslash escaping in SQL strings
                for i in range(0, len(missing), cfg.files_per_get):
                    chunk = missing[i:i + cfg.files_per_get]
                    pattern = ".*(" + "|".join(f.replace(".", "[.]") for f in chunk) + ")$"
                    cur.execute(f"GET {stage} '{target}' PARALLEL = {parallel} PATTERN = '{pattern}'")
        except Exception as e:
            print(f"    attempt {attempt} error: {e}")

        # check right after the download, so a successful attempt ends here
        _clean_parts()
        missing = sorted(stage_files - _local_parquet_files(out))
        if not missing:
            print(f"    {len(stage_files)}/{len(stage_files)} files downloaded")
            return stage_files
        print(f"    {len(missing)} files still missing")
        parallel = max(4, parallel // 2)

    raise RuntimeError(f"{table_name}: {len(missing)} files still missing after {cfg.retries} attempts; "
                       f"stage files kept - run resume_download() to continue")


# ----------------------------------------------------------------------------
# Public functions
# ----------------------------------------------------------------------------
def unload_table(table_name, conn_params, cfg):
    """Full extract of one table: COPY INTO -> GET -> verify -> REMOVE."""
    out = cfg.local_path(table_name)
    shutil.rmtree(out, ignore_errors=True)   # fresh start, no mixing with older extracts
    os.makedirs(out, exist_ok=True)

    with snowflake.connector.connect(**conn_params) as conn, conn.cursor() as cur:
        rows_unloaded = _copy_to_stage(cur, cfg, table_name)
        print(f"    {rows_unloaded:,} rows unloaded to stage")
        if rows_unloaded == 0:
            print(f"    {table_name} is empty - nothing to download")
            return {"table": table_name, "rows": 0, "path": out}

        _download(cur, cfg, table_name, out)
        local_rows = _local_row_count(out)
        if local_rows != rows_unloaded:
            raise RuntimeError(f"{table_name}: row count mismatch - Snowflake {rows_unloaded:,}, "
                               f"local {local_rows:,}; stage files kept")

        cur.execute(f"REMOVE {cfg.stage(table_name)}")

    return {"table": table_name, "rows": local_rows, "path": out}


def resume_download(table_name, conn_params, cfg, parallel=None):
    """Continue a failed download from files still in the stage (no new COPY INTO).
    Use the same cfg (database/schema) as the original unload."""
    out = cfg.local_path(table_name)
    os.makedirs(out, exist_ok=True)
    with snowflake.connector.connect(**conn_params) as conn, conn.cursor() as cur:
        _download(cur, cfg, table_name, out, parallel=parallel)
        local_rows = _local_row_count(out)
        print(f"    {table_name}: {local_rows:,} rows downloaded")
        cur.execute(f"REMOVE {cfg.stage(table_name)}")
    return {"table": table_name, "rows": local_rows, "path": out}


def run_tables(table_list, conn_params, cfg):
    """Extract several tables of one schema; a failure in one table does not stop the others."""
    print(f"source: {cfg.database}.{cfg.schema}  ->  {os.path.abspath(cfg.local_dir)}\n")
    results = []
    for table_name in table_list:
        print(f"started {table_name}")
        start = time.time()
        try:
            res = unload_table(table_name, conn_params, cfg)
            res["status"] = "ok"
        except Exception as e:
            print(f"    FAILED: {e}")
            res = {"table": table_name, "rows": None, "path": None, "status": f"failed: {e}"}
        res["duration"] = _fmt_duration(time.time() - start)
        print(f"    {table_name} -> {res['duration']}\n")
        results.append(res)

    print("SUMMARY")
    for r in results:
        rows = f"{r['rows']:,}" if r["rows"] is not None else "-"
        print(f"  {r['table']:<25} {r['status'][:40]:<40} {rows:>15}  {r['duration']}")
    return results
