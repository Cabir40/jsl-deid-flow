"""Update libraries job: installs the Spark NLP versions of the licence into <app home>/cache/jsl_libs/ (deidflow/jsllibs.py),
starts Spark with them once (this downloads their Java part and checks the licence), then makes them the jobs' versions.
If anything fails, nothing changes. The licence's secret is never printed.

params: {} (the versions come from the licence file)
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

from deidflow import jsllibs as JL
from steps.common import load_job

job, P, cfg = load_job()
v = JL.wanted(cfg)
if not v:
    raise SystemExit("Error: no licence with JSL_VERSION and PUBLIC_VERSION: upload it on the Config page")
keys = json.loads(Path(cfg["license"]).read_text())
secret = str(keys.get("SECRET") or "")
if not secret:
    raise SystemExit("Error: the licence has no SECRET")
final, tmp = JL.folder(v), JL.root() / f".tmp_{job.name}"
hide = [str(x) for k, x in keys.items() if x and "VERSION" not in k and len(str(x)) > 6]


def run(cmd: list, env: dict, what: str) -> None:
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env={**os.environ, **env})
    for line in p.stdout:
        for h in hide:
            line = line.replace(h, "***")
        print(line.rstrip(), flush=True)
    if p.wait():
        raise SystemExit(f"Error: {what} failed (exit {p.returncode}); the installed libraries were not changed")


# the same sentence through a licensed annotator: the Java part loads, the licence is accepted, Python workers find the libraries
CHECK = '''
import json, os, sys
keys = json.load(open(sys.argv[1]))
os.environ.update({k: str(x) for k, x in keys.items() if x})
os.environ["PYSPARK_PYTHON"] = sys.executable
import sparknlp_jsl, sparknlp
print("python libraries: spark-nlp-jsl", sparknlp_jsl.version(), "| spark-nlp", sparknlp.version(), flush=True)
spark = sparknlp_jsl.start(keys["SECRET"], params=json.loads(sys.argv[2]))
spark.sparkContext.setLogLevel("ERROR")
from pyspark.ml import Pipeline
from sparknlp.base import DocumentAssembler
from sparknlp_jsl.annotator import RegexMatcherInternal
open(sys.argv[3], "w").write("\\\\d{4}-\\\\d{2}-\\\\d{2}~DATE\\n")
df = spark.createDataFrame([["Seen on 2024-01-15."]]).toDF("text")
m = RegexMatcherInternal().setInputCols(["document"]).setOutputCol("c").setExternalRules(sys.argv[3], "~").setStrategy("MATCH_ALL")
r = Pipeline(stages=[DocumentAssembler().setInputCol("text").setOutputCol("document"), m]).fit(df).transform(df).collect()[0].c
assert [a.result for a in r] == ["2024-01-15"], r
w = spark.sparkContext.parallelize([1], 1).map(lambda _: __import__("sparknlp_jsl").__file__).collect()[0]
assert w == sparknlp_jsl.__file__, f"Spark's Python workers use other libraries: {w}"
print("Spark check passed", flush=True)
'''
try:
    tmp.mkdir(parents=True)
    print(f"[progress] 1/3 installing spark-nlp-jsl {v[0]} and spark-nlp {v[1]}", flush=True)
    run([sys.executable, "-m", "pip", "install", "--no-deps", "--no-cache-dir", "--disable-pip-version-check", "--progress-bar", "off",
         "--target", str(tmp), f"spark-nlp=={v[1]}", f"spark-nlp-jsl=={v[0]}"],
        {"PIP_EXTRA_INDEX_URL": f"https://pypi.johnsnowlabs.com/{secret}"}, "pip install")
    print("[progress] 2/3 starting Spark with them (downloads their Java part the first time)", flush=True)
    from deidflow import config as C
    import fcntl
    with open(C.HOME / "cache" / "spark_start.lock", "w") as lock:        # as every Spark start: one at a time
        fcntl.flock(lock, fcntl.LOCK_EX)
        run([sys.executable, "-c", CHECK, str(cfg["license"]), json.dumps({**C.spark_params(cfg), "spark.driver.memory": "4G"}),
             str(job / "check_rules.txt")], {"PYTHONPATH": str(tmp)}, "the Spark check")
    print("[progress] 3/3 switching the jobs to them", flush=True)
    (tmp / "ok.json").write_text(json.dumps({"jsl": v[0], "nlp": v[1], "installed": time.strftime("%Y-%m-%d %H:%M:%S")}))
    if final.exists():                                       # a reinstall
        shutil.rmtree(final)
    tmp.rename(final)
finally:
    shutil.rmtree(tmp, ignore_errors=True)
print(f"\n[update_libs] jobs now use Spark NLP for Healthcare {v[0]} (spark-nlp {v[1]})\n\nDONE", flush=True)
