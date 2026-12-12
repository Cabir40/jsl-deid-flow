"""Read source metadata in the selected Deid environment without fetching table rows."""
import json
import sys
from pathlib import Path


def snowflake_info(cur, database, schema):
    db = '"' + database.replace('"', '""') + '"'
    cur.execute(f"""
        SELECT t.TABLE_NAME, c.COL_NAMES, t.ROW_COUNT, t.BYTES
        FROM {db}.INFORMATION_SCHEMA.TABLES t
        LEFT JOIN (
            SELECT TABLE_SCHEMA, TABLE_NAME, TO_JSON(ARRAY_AGG(COLUMN_NAME)) AS COL_NAMES
            FROM {db}.INFORMATION_SCHEMA.COLUMNS
            WHERE TABLE_SCHEMA = %s
            GROUP BY TABLE_SCHEMA, TABLE_NAME
        ) c ON c.TABLE_SCHEMA = t.TABLE_SCHEMA AND c.TABLE_NAME = t.TABLE_NAME
        WHERE t.TABLE_SCHEMA = %s
    """, (schema, schema))
    return {name: {"names": json.loads(cols) if cols is not None else None, "rows": rows, "bytes": size}
            for name, cols, rows, size in cur.fetchall()}


def local_info(root, tables):
    import pyarrow.parquet as pq

    if not root.is_dir():
        raise ValueError("Local source folder is unavailable")
    result = {}
    for name in tables:
        if name in ("", ".", "..") or Path(name).name != name:
            continue
        folder = root / name
        try:
            if folder.is_symlink() or not folder.is_dir():
                continue
            columns, rows, size = set(), 0, 0
            files = list(folder.glob("*.parquet"))
            if not files:
                continue
            for file in files:
                if file.is_symlink() or not file.is_file():
                    raise ValueError("Invalid Parquet file")
                meta = pq.read_metadata(file)
                columns.update(meta.schema.to_arrow_schema().names)
                rows += meta.num_rows
                size += file.stat().st_size
            result[name] = {"names": sorted(columns), "rows": rows, "bytes": size}
        except (OSError, ValueError):
            result[name] = {"error": "Could not read all Parquet file metadata"}
    return result


if __name__ == "__main__":
    source = json.loads(Path(sys.argv[1]).read_text())
    args = json.load(sys.stdin)
    if source.pop("type", "snowflake") == "local":
        info = local_info(Path(source["path"]), args["tables"])
    else:
        import snowflake.connector
        with snowflake.connector.connect(**{k: v for k, v in source.items() if v}, login_timeout=40) as conn, conn.cursor() as cur:
            info = snowflake_info(cur, args["database"], args["schema"])
    print(json.dumps({t: info[t] for t in args["tables"] if t in info}))
