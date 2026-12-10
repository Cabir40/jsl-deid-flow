"""The editor's ▶ Test of rule-based models: a small Spark session that stays ready, so a test after the first takes about a
second. server/ruletest.py starts it when it is needed and talks to it over a local socket; it ends after 10 minutes without a
test. It fits the definition it is sent (saved or not) in a temporary folder, or loads an uploaded model, and returns the chunks
of the text. Nothing is kept, and the text is not logged. It also runs the cells of a model's example notebook."""
from __future__ import annotations

import json
import os
import sys
import tempfile
import threading
import time
from multiprocessing.connection import Listener
from pathlib import Path

from deidflow import config as C
from deidflow import jsllibs
from steps.common import rule_approach, start_spark

IDLE = 600


def main(address: str) -> None:
    cfg = C.load()
    libs = jsllibs.status(cfg)["installed"]
    spark = start_spark(cfg, {"spark.driver.memory": "2G", "spark.master": "local[2]", "spark.ui.enabled": "false"})
    from pyspark.ml import Pipeline
    from sparknlp.annotator import Tokenizer
    from sparknlp.base import DocumentAssembler
    last = [time.time()]

    def run(rs: dict, text: str) -> list[dict]:
        with tempfile.TemporaryDirectory() as tmp:
            a, _ = rule_approach(cfg, rs, "entities", "document", "document", "token", Path(tmp))
            df = spark.createDataFrame([[text]]).toDF("text")
            row = Pipeline(stages=[DocumentAssembler().setInputCol("text").setOutputCol("document"),
                                   Tokenizer().setInputCols(["document"]).setOutputCol("token"), a]).fit(df).transform(df).select("entities").collect()[0]
        return [{"start": x.begin, "end": x.end + 1, "text": x.result, "label": x.metadata.get("entity") or x.metadata.get("field") or rs["label"],
                 "source": x.metadata.get("normalized") or ""} for x in row.entities]

    def cells(codes: list[str], folder: str) -> list[str]:
        """the code cells of an example notebook the app wrote (server/rulenb.py), in this session -> what each printed"""
        import contextlib
        import io
        ns, out, here = {"__name__": "__main__", "spark": spark}, [], os.getcwd()
        os.chdir(folder)
        try:
            for code in codes:
                with contextlib.redirect_stdout(io.StringIO()) as f:
                    exec(compile(code, "<cell>", "exec"), ns)        # noqa: S102
                out.append(f.getvalue())
        finally:
            os.chdir(here)
        return out

    def watch() -> None:
        while time.time() - last[0] < IDLE:
            time.sleep(5)
        Path(address).unlink(missing_ok=True)
        spark.stop()
        os._exit(0)

    run({"name": "warm-up", "label": "X", "type": "regex", "rules": {"a": "a"}}, "a")       # the first run is the slow one
    Path(address).unlink(missing_ok=True)
    with Listener(address, "AF_UNIX") as srv:
        threading.Thread(target=watch, daemon=True).start()
        print("ready", flush=True)
        while True:
            try:
                with srv.accept() as con:
                    q = json.loads(con.recv_bytes())
                    if q.get("quit"):
                        break
                    last[0] = time.time() + 120                      # not idle while it works
                    try:
                        out = {"spans": run(q["rule_set"], q["text"])} if q.get("rule_set") else {"cells": cells(q["cells"], q["folder"])} if q.get("cells") else {}
                    except Exception as e:                           # noqa: BLE001  (the rule's own problem: shown in the editor)
                        out = {"error": next((x for x in str(e).splitlines() if x.strip()), type(e).__name__)[:400]}
                    con.send_bytes(json.dumps({**out, "libs": libs}).encode())
                    last[0] = time.time()
            except (EOFError, OSError, ValueError):                  # the other side went away
                continue
    Path(address).unlink(missing_ok=True)
    spark.stop()


if __name__ == "__main__":
    main(sys.argv[1])
