"""Build a De-identification environment: its own Python 3.10, Java 11 and the Spark NLP libraries of a licence, plus the
Snowflake connector, so a de-identification run is isolated from the app's own Python.

With conda (found on the PATH, CONDA_EXE, or ~/miniconda3 / ~/anaconda3 / ~/miniforge3 / ~/mambaforge): a conda environment
with python=3.10 and openjdk=11 from conda-forge (no root needed). Without conda: a Python virtual environment (uv, else the
app's Python) and the machine's own Java 11.

params: name, method (auto | conda | venv), python (3.10 | 3.11 | 3.12: numpy 1.26, needed by pyspark 3.5, has no 3.13+ build), java (8 | 11 | 17: conda; a venv uses the machine's Java), ca_bundle (a CA file: pip, conda and Java trust it; for a company proxy that
inspects HTTPS), truststore (Java's: a cacerts file), rebuild (an environment with this name is replaced)
Writes <app home>/envs/<name>/ (the environment) and <app home>/envs/<name>.json (what the runs need to use it).
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

from steps.common import C, load_job

job, P, cfg = load_job()
APP = C.APP_DIR
name = P["name"]
root = C.HOME / "envs"
prefix, meta_f = root / name, root / f"{name}.json"
lic = Path(cfg["license"])
keys = json.loads(lic.read_text()) if lic.exists() else {}
if not keys.get("SECRET") or not keys.get("JSL_VERSION"):
    raise SystemExit(f"Error: no Spark NLP for Healthcare licence at {lic}: upload it on the Config page first")
SECRET = keys["SECRET"]
STEPS = 6


def say(k: int, text: str) -> None:
    print(f"[progress] {k}/{STEPS} {text}", flush=True)


def sh(cmd: list, env: dict | None = None, what: str = "") -> None:
    """run a command, its output in the log (the licence secret never)"""
    print("$ " + " ".join(str(c) for c in cmd).replace(SECRET, "***"), flush=True)
    p = subprocess.Popen([str(c) for c in cmd], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env={**os.environ, **(env or {})})
    for line in p.stdout:
        print(line.rstrip().replace(SECRET, "***"), flush=True)
    if p.wait():
        raise SystemExit(f"Error: {what or cmd[0]} failed (exit {p.returncode}): see the log")


def find_conda() -> str | None:
    for c in (os.environ.get("CONDA_EXE"), shutil.which("conda"), shutil.which("mamba"),
              *(str(Path.home() / d / "bin" / "conda") for d in ("miniconda3", "anaconda3", "miniforge3", "mambaforge"))):
        if c and Path(c).exists():
            return c
    return None


ca, ts = (P.get("ca_bundle") or "").strip(), (P.get("truststore") or "").strip()
for f_, what in ((ca, "CA bundle"), (ts, "Java truststore")):
    if f_ and not Path(f_).is_file():
        raise SystemExit(f"Error: {what} {f_}: no such file")
tls = {k: ca for k in ("PIP_CERT", "SSL_CERT_FILE", "REQUESTS_CA_BUNDLE", "CURL_CA_BUNDLE", "AWS_CA_BUNDLE", "CONDA_SSL_VERIFY")} if ca else {}
java_opts = f"-Djavax.net.ssl.trustStore={ts} -Djavax.net.ssl.trustStorePassword=changeit" if ts else ""

if prefix.exists():
    if not P.get("rebuild"):
        raise SystemExit(f"Error: the environment {name} exists: build it again with 'rebuild', or use another name")
    if not (prefix / ".deidflow_env").exists():
        raise SystemExit(f"Error: {prefix} is not an environment the app built: nothing was changed")
    print(f"rebuild: removing {prefix}", flush=True)
    shutil.rmtree(prefix)
root.mkdir(parents=True, exist_ok=True)
t0 = time.time()

# ---- 1. Python (+ Java)
PYV, JV = str(P.get("python") or "3.10"), str(P.get("java") or "11")
if PYV not in ("3.10", "3.11", "3.12") or JV not in ("8", "11", "17"):
    raise SystemExit("Error: Python 3.10, 3.11 or 3.12, Java 8, 11 or 17 (what Spark 3.5, numpy 1.26, torch and transformers support)")
method = P.get("method") or "auto"
conda = find_conda() if method in ("auto", "conda") else None
if method == "conda" and not conda:
    raise SystemExit("Error: no conda found (PATH, CONDA_EXE, ~/miniconda3 …): choose venv, or install Miniconda")
if conda:
    say(1, f"conda environment: python {PYV} + openjdk {JV}")
    sh([conda, "create", "-y", "-q", "-p", prefix, "--override-channels", "-c", "conda-forge", f"python={PYV}", f"openjdk={JV}"], tls, "conda create")
    py, java_home = prefix / "bin" / "python", prefix / "lib" / "jvm"
    method = "conda"
else:
    say(1, "Python virtual environment (the machine's Java)")
    uv = shutil.which("uv")
    if uv:
        sh([uv, "venv", "--seed", "--python", PYV, prefix], tls, "uv venv")
    else:
        exe = shutil.which(f"python{PYV}") or (sys.executable if sys.version.startswith(PYV + ".") else None)
        if not exe:
            raise SystemExit(f"Error: no python{PYV} on this machine for a venv: install it, or use conda (it brings its own)")
        sh([exe, "-m", "venv", prefix], tls, "venv")
    py = prefix / "bin" / "python"
    jh = os.environ.get("JAVA_HOME")
    java = Path(jh) / "bin" / "java" if jh else shutil.which("java")
    if not java or not Path(java).exists():
        raise SystemExit("Error: no Java on this machine for a venv environment: install Java 11, or use conda (it brings its own)")
    java_home = Path(os.path.realpath(java)).parent.parent
    method = "venv"
(prefix / ".deidflow_env").write_text(json.dumps({"name": name, "built": time.time()}))
env = {**tls, "JAVA_HOME": str(java_home), "PATH": f"{prefix / 'bin'}:{java_home / 'bin'}:{os.environ.get('PATH', '')}",
       **({"JAVA_TOOL_OPTIONS": java_opts} if java_opts else {})}
pip = [py, "-m", "pip", "install", "--disable-pip-version-check", "-q"]

# ---- 2.–4. Python packages: the app's tested versions, torch (CPU), Snowflake and the free-text tools
say(2, "pip, torch (CPU)")
sh([*pip, "--upgrade", "pip"], env, "pip upgrade")
sh([*pip, "torch==2.10.0", "--index-url", "https://download.pytorch.org/whl/cpu"], env, "torch")
say(3, "the app's packages (docker/requirements.txt)")
sh([*pip, "-r", APP / "docker" / "requirements.txt"], env, "requirements")
say(4, "Snowflake connector and the text tools")
sh([*pip, "setuptools", "snowflake-connector-python", "striprtf", "beautifulsoup4", "lxml", "openpyxl"], env, "snowflake + text tools")   # setuptools: distutils for pyspark 3.5 on Python 3.12

# ---- 5. Spark NLP + Spark NLP for Healthcare, the licence's versions
say(5, f"spark-nlp {keys.get('PUBLIC_VERSION')} + spark-nlp-jsl {keys['JSL_VERSION']}")
sh([*pip, f"spark-nlp=={keys['PUBLIC_VERSION']}", f"spark-nlp-jsl=={keys['JSL_VERSION']}", "--extra-index-url",
    f"https://pypi.johnsnowlabs.com/{SECRET}"], env, "spark-nlp-jsl")

# ---- 6. a check: the imports, Java, and a Spark NLP start with the licence
say(6, "check: imports, Java and a Spark start")
check = ("import json, os, sys, sparknlp, sparknlp_jsl, snowflake.connector, torch, transformers;"
         "k = json.load(open(sys.argv[1])); os.environ.update({a: str(b) for a, b in k.items() if b});"
         "s = sparknlp_jsl.start(k['SECRET'], params={'spark.driver.memory': '2G', 'spark.master': 'local[2]',"
         " 'spark.jars.ivy': sys.argv[2]}); n = s.range(3).count();"
         "print('[check] spark-nlp', sparknlp.version(), '· spark-nlp-jsl', sparknlp_jsl.version(), '· java',"
         " s.sparkContext._jvm.java.lang.System.getProperty('java.version'), '· rows', n)")
sh([py, "-c", check, lic, C.HOME / "cache" / "ivy2"], env, "the check")

jver = subprocess.run([str(java_home / "bin" / "java"), "-version"], capture_output=True, text=True).stderr.split('"')
meta = {"name": name, "method": method, "python_version": PYV, "java_version": jver[1] if len(jver) > 1 else JV, "python": str(py), "java_home": str(java_home), "env": {k: v for k, v in env.items() if k != "PATH"},
        "path_prefix": [str(prefix / "bin"), str(java_home / "bin")], "jsl_version": keys["JSL_VERSION"], "public_version": keys.get("PUBLIC_VERSION"),
        "license": str(lic), "built": time.time(), "job": job.name, "ok": True}
tmp = meta_f.with_suffix(".tmp")
tmp.write_text(json.dumps(meta, indent=1))
tmp.replace(meta_f)
print(f"\n[deid_env] {name} ready · {method} · JSL {keys['JSL_VERSION']} · {(time.time() - t0) / 60:.0f} min", flush=True)
print("DONE")
