import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import pyarrow as pa
import pyarrow.parquet as pq

from server import deidsetup
from steps.deidtools.table_info import snowflake_info


class TableInfoTest(unittest.TestCase):
    def test_schema_query(self):
        cursor = Mock()
        cursor.fetchall.return_value = [("EMPTY", '["A","B","C"]', 0, 0), ("VIEW", None, None, None)]
        result = snowflake_info(cursor, "RAW_STG", "CERNER")
        cursor.execute.assert_called_once()
        sql, args = cursor.execute.call_args.args
        self.assertIn('"RAW_STG".INFORMATION_SCHEMA.TABLES', sql)
        self.assertIn('"RAW_STG".INFORMATION_SCHEMA.COLUMNS', sql)
        self.assertEqual(args, ("CERNER", "CERNER"))
        self.assertEqual(result["EMPTY"], {"names": ["A", "B", "C"], "rows": 0, "bytes": 0})
        self.assertIsNone(result["VIEW"]["names"])
        self.assertIsNone(result["VIEW"]["rows"])
        self.assertIsNone(result["VIEW"]["bytes"])

    def test_local_source(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            conn = root / "local.json"
            conn.write_text(json.dumps({"type": "local", "path": tmp}))
            table = root / "VISITS"
            table.mkdir()
            for n in (1, 2):
                pq.write_table(pa.table({"id": list(range(n)), "tag": ["x"] * n}), table / f"{n}.parquet")
            (root / "BAD").mkdir()
            (root / "BAD" / "bad.parquet").write_bytes(b"bad")
            mapping = {"database": "DB", "schema": "S", "tables": {"VISITS": {"id": "", "old_tag": ""}, "MISSING": {}, "BAD": {}, "../": {}}}
            runtime = {"name": "test", "python": sys.executable, "java_home": ""}
            with patch.object(deidsetup, "get_mapping", return_value=mapping), \
                 patch.object(deidsetup, "env", return_value=runtime), \
                 patch.object(deidsetup, "connection", return_value={"_file": str(conn)}):
                result = deidsetup.table_info("map", "source", "test")
            self.assertEqual(set(result["tables"]), {"VISITS", "BAD"})
            self.assertIn("error", result["tables"]["BAD"])
            self.assertEqual(result["tables"]["VISITS"],
                             {"columns": 2, "mapping_only": ["old_tag"], "source_only": ["tag"],
                              "rows": 3, "bytes": sum(f.stat().st_size for f in table.iterdir())})
