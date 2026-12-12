"""Shared by the job scripts: read the job, start Spark, run a helper script with live output."""
from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

APP_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(APP_DIR))
from deidflow import config as C  # noqa: E402

VENDOR = APP_DIR / "vendor"


def load_job():
    """-> (job dir, params, cfg) of the job this script runs; also starts the resource monitor"""
    ap = argparse.ArgumentParser()
    ap.add_argument("--job", required=True)
    job = Path(ap.parse_args().job)
    info = json.loads((job / "job.json").read_text())
    os.environ["DEIDFLOW_JOB_DIR"] = str(job.resolve())      # start_spark reads the log when Spark cannot start
    threading.Thread(target=monitor, args=(job,), daemon=True).start()
    return job, info["params"], C.load(info["config"])


def monitor(job: Path, every: float = 5.0) -> None:
    """every `every` s, one line in job/resources.csv: the machine's CPU % and RAM, and the job's own CPU (cores) and
    RAM, summed over this process and everything it started (Spark JVM, Spark's Python workers, model processes)"""
    import psutil
    me, ncpu = psutil.Process(), psutil.cpu_count() or 1

    def group_procs():
        out = {}
        for p in [me, *me.children(recursive=True)]:
            try:
                ct = p.cpu_times()
                out[p.pid] = (ct.user + ct.system, p.memory_info().rss, p.create_time())
            except psutil.Error:
                pass
        return out

    path = job / "resources.csv"
    new = not path.exists()
    with open(path, "a", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["t", "cpu_pct", "ram_used_gb", "ram_total_gb", "job_cores", "job_cpu_pct", "job_ram_gb", "job_procs"])
        t0 = t_prev = time.time()
        last = {pid: v[0] for pid, v in group_procs().items()}
        psutil.cpu_percent(None)
        while True:
            time.sleep(every)
            now, procs = time.time(), group_procs()
            used = sum(c - last.get(pid, 0 if created > t_prev else c) for pid, (c, _, created) in procs.items())
            cores = max(0.0, used / (now - t_prev))
            vm = psutil.virtual_memory()
            w.writerow([round(now - t0), psutil.cpu_percent(None), round((vm.total - vm.available) / 2**30, 2),
                        round(vm.total / 2**30, 1), round(cores, 2), round(100 * cores / ncpu, 1),
                        round(sum(r for _, r, _ in procs.values()) / 2**30, 2), len(procs)])
            f.flush()
            last, t_prev = {pid: v[0] for pid, v in procs.items()}, now


def start_spark(cfg: dict, override: dict | None = None):
    """Spark NLP for Healthcare session. Licence from cfg["license"] (never printed)."""
    if not Path(cfg["license"]).exists():
        raise SystemExit(f"no Spark NLP for Healthcare licence at {cfg['license']}: upload it on the Config page")
    keys = json.loads(Path(cfg["license"]).read_text())
    if not keys.get("SECRET") or not keys.get("SPARK_NLP_LICENSE"):
        raise SystemExit(f"the licence file {cfg['license']} has no values yet: paste your licence's values into it, "
                         "or upload the licence JSON on the Config page")
    from deidflow import jsllibs
    jsllibs.activate(cfg)                                     # the libraries of the licence's version (Config: Update libraries)
    os.environ.update({k: str(v) for k, v in keys.items() if v})
    os.environ.setdefault("PYSPARK_PYTHON", sys.executable)   # Spark's Python workers (ModernBERT stages) use this env
    os.environ["OMP_NUM_THREADS"] = str(C.threads(cfg, "spark_python_workers") or 1)   # torch threads per Spark Python worker
    os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
    from pyspark.sql import SparkSession
    active = SparkSession.getActiveSession()
    if active is not None:     # a notebook of a flow: its stages share one session (a 2nd sparknlp_jsl.start fails)
        print("Spark: the session already running in this Python process (started by an earlier stage)", flush=True)
        return active
    import fcntl
    import shutil
    import sparknlp_jsl
    java = Path(os.environ["JAVA_HOME"]) / "bin" / "java" if os.environ.get("JAVA_HOME") else shutil.which("java")
    if not java or not Path(java).exists():
        raise SystemExit("Error: no Java for Spark" + (f" (JAVA_HOME={os.environ['JAVA_HOME']} has no bin/java)" if os.environ.get("JAVA_HOME") else
                         " (no java on the PATH, no JAVA_HOME)") + f": install Java 11 in the app's environment ({sys.prefix}): "
                         "conda install -c conda-forge openjdk=11, then start the app again from that environment")
    params = {**C.spark_params(cfg), **(override or {})}
    # one Spark start at a time: the first start on a machine downloads Spark NLP's jars into the shared Ivy cache, and
    # two jobs doing that at once corrupt it (the JVM then exits); later starts only wait a few seconds
    lock_path = C.HOME / "cache" / "spark_start.lock"
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with open(lock_path, "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        try:
            spark = sparknlp_jsl.start(keys["SECRET"], params=dict(params))
        except Exception as e:                                # noqa: BLE001
            if "JAVA_GATEWAY_EXITED" in str(e):
                raise SystemExit(_why_no_spark(java)) from e
            raise
        finally:
            fcntl.flock(lock, fcntl.LOCK_UN)
    spark.sparkContext.setLogLevel("ERROR")
    sc, conf = spark.sparkContext, spark.sparkContext.getConf()
    print(f"Spark started | master {sc.master} ({sc.defaultParallelism} tasks at once) | driver memory "
          f"{conf.get('spark.driver.memory')} | ONNX threads {conf.get('spark.jsl.settings.onnx.intraOpNumThreads')} | "
          f"torch threads per Python worker {os.environ['OMP_NUM_THREADS']}", flush=True)
    extra = {k: v for k, v in params.items() if k not in ("spark.driver.memory", "spark.master",
                                                           "spark.jsl.settings.onnx.intraOpNumThreads")}
    if extra:
        print("Spark params from config:", ", ".join(f"{k}={conf.get(k)}" for k in extra), flush=True)
    return spark


def _why_no_spark(java) -> str:
    """Spark's JVM ended at the start: the reason it printed in the job's log (above), in one line"""
    log = Path(os.environ.get("DEIDFLOW_JOB_DIR") or ".") / "log.txt"
    lines = log.read_text(errors="replace").splitlines() if log.exists() else []
    hit = lambda *ks: next((l.strip() for l in lines if any(k in l for k in ks)), "")   # noqa: E731
    net = hit("Server access error")
    if net or hit("unresolved dependency"):
        why = net.split("(", 1)[-1].rstrip(")") if net else "not found"
        return ("Error: Spark could not download its jar files (Spark NLP, from Maven) into cache/ivy2: " + why[:300]
                + ". This machine needs to reach https://repo1.maven.org; behind a company proxy or certificate, Java has to trust it "
                "(JAVA_TOOL_OPTIONS=-Djavax.net.ssl.trustStore=<your system's Java cacerts>; see the README). The full log has the details")
    return (f"Error: Spark's Java process ({java}) ended at the start: see the lines above in the log (full log). Common causes: "
            "too little free memory for spark.driver_memory in config.yaml, or another Java than 11")


def text_df(spark, *texts):
    """a small dataframe of texts (column text) in ONE partition. spark.createDataFrame([[text]]) splits even one row into a
    partition per CPU, each needing its own Python worker: on a 384-CPU machine every fit and test then starts hundreds of
    workers (measured: 30 s instead of 2 s for five small fits with 128 CPUs). Never .coalesce(1) instead: slower still."""
    return spark.createDataFrame(spark.sparkContext.parallelize([(t,) for t in texts], 1), ["text"])


def run(cmd: list) -> None:
    """run a helper script, its output goes to this job's log"""
    p = subprocess.Popen([str(c) for c in cmd], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    for line in p.stdout:
        if "Warning" not in line:
            print(line.rstrip(), flush=True)
    if p.wait():
        raise RuntimeError(f"{Path(str(cmd[1])).name} failed (exit {p.returncode})")


def save_json(path: Path, obj) -> None:
    path.write_text(json.dumps(obj, indent=1, default=str))


# ---------------------------------------------------------------- rule-based stages (Rule-based model, Build Pipeline)

# a made-up note every pipeline / rule set is tried on
EXAMPLE_NOTE = ("Record date: 2093-01-13. David Hale, M.D. IP: 203.120.223.13. ID: 1231511863. Name: Hendrickson, Ora "
                "MR. # 719435 Date: 01/13/93. PCP: Oliveira, 25 years-old. Cocke County Baptist Hospital, 0295 Keats Street. "
                "Phone (302) 786-5227. Created By: Miller, Tom R RN; Recorder: Novak, Peter W APRN. Witnessed by Anna Lopez. "
                "Slides were read at ACME MOLECULAR LABS; seen at Lakeside General Emergency Room.")


def rule_approach(cfg: dict, rs: dict, col: str, doc_col: str, tok_in: str, tok: str, folder: Path | None = None):
    """a rule set (server/rules.py for_job) -> (its unfitted annotator, its folder models/rule_based/<name>/); the
    annotator's rule file is written there: rules.txt (regex), config.json (contextual) or phrases.csv (phrases)"""
    from sparknlp_jsl.annotator import ContextualParserApproach, RegexMatcherInternal, TextMatcherInternal
    rdir = folder or C.place(cfg, "rule_based", rs["name"])   # folder: a test writes its files elsewhere
    rdir.mkdir(parents=True, exist_ok=True)
    if rs.get("model"):                                      # an uploaded fitted model: used as it is (never saved over)
        import sparknlp_jsl.annotator as A
        from server.rules import spark_class
        cls = spark_class(Path(rs["model"]))
        a = getattr(A, cls).load(rs["model"]).setInputCols([doc_col] if rs["type"] == "regex" else [tok_in, tok]).setOutputCol(col)
        print(f"rule set {rs['name']}: uploaded {cls} -> {col}", flush=True)
        return a, rdir
    if rs["type"] == "regex":
        f = rdir / "rules.txt"
        labs = rs.get("labels") or [rs["label"]] * len(rs["rules"])          # labels: one per rule (several labels)
        from server.rules import separator
        sep = separator(rs["rules"].values())
        f.write_text("".join(f"{rx}{sep}{lab}\n" for rx, lab in zip(rs["rules"].values(), labs)))
        a = RegexMatcherInternal().setInputCols([doc_col]).setOutputCol(col).setExternalRules(str(f), sep).setStrategy("MATCH_ALL")
    elif rs["type"] == "contextual":
        f = rdir / "config.json"
        f.write_text(json.dumps({"entity": rs["label"], **rs["config"]}))
        a = ContextualParserApproach().setInputCols([tok_in, tok]).setOutputCol(col).setJsonPath(str(f))
        if rs.get("dictionary"):
            d = rdir / "dictionary.csv"
            d.write_text(rs["dictionary"]["content"])
            a = a.setDictionary(str(d), options={"delimiter": rs["dictionary"]["delimiter"], "orientation": rs["dictionary"]["orientation"]})
        for k, v in (rs.get("options") or {}).items():
            getattr(a, "set" + k[0].upper() + k[1:])(bool(v))
    else:
        f = rdir / "phrases.csv"
        labs = rs.get("labels") or [rs["label"]] * len(rs["phrases"])
        f.write_text("".join(f"{ph}#{lab}\n" for ph, lab in zip(rs["phrases"], labs)))
        a = (TextMatcherInternal().setInputCols([tok_in, tok]).setOutputCol(col).setEntities(str(f)).setDelimiter("#")
             .setCaseSensitive(bool(rs.get("case_sensitive"))).setMergeOverlapping(True))
        for k, v in (rs.get("options") or {}).items():       # mergeOverlapping, enableStemmer, enableLemmatizer, excludePunctuation
            getattr(a, "set" + k[0].upper() + k[1:])(bool(v))
    if rs.get("options"):
        print(f"{type(a).__name__}: " + " ".join(f".set{k[0].upper() + k[1:]}({bool(v)})" for k, v in
              {**({"caseSensitive": rs["case_sensitive"]} if "case_sensitive" in rs else {}), **rs["options"]}.items()), flush=True)
    size = len(rs.get("rules") or rs.get("phrases") or [1])
    print(f"rule set {rs['name']}: {type(a).__name__} · label {rs['label']} · {size} {rs['type']} rule(s) -> {col}", flush=True)
    return a, rdir
