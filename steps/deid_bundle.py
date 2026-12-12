"""A De-identification bundle, to run a de-identification on any machine or a cluster (Dataproc, EMR, …) without the app. Two zips
that unzip into the same folder:
  what = script     the standalone script (deid_job.py) and its helpers, config.json, the mapping, the licence, predict_phi.py,
                    setup_env.sh, run.sh, a notebook and Dataproc helpers: everything but the pipeline
  what = pipeline   pipeline/ (+ bert_model/ for a ModernBERT stage): the names config.json uses
-> the job's bundle.zip.
The Snowflake token is never in it: snowflake_secret.json is a blank to fill in (or set SNOWFLAKE_TOKEN). The licence is.
params: server/deidsetup.run_params"""
from __future__ import annotations

import json
import shutil
import zipfile
from pathlib import Path

from steps.common import C, load_job

job, P, cfg = load_job()
from server import deidsetup as D  # noqa: E402

out = job / "bundle"
shutil.rmtree(out, ignore_errors=True)
out.mkdir()
conf, files = D.job_config(cfg, P, out, bundle=True)
PIPE = {k: v for k, v in files.items() if k in ("pipeline", "bert_model")}


def pack(n_tables: int, what: str) -> None:
    z = job / "bundle.zip"
    n = 0
    with zipfile.ZipFile(z, "w", zipfile.ZIP_DEFLATED, compresslevel=1) as zf:
        for f in sorted(out.rglob("*")):
            if f.is_file():
                zf.write(f, f.relative_to(out).as_posix())       # keeps the file mode (setup_env.sh, run.sh stay runnable)
                n += 1
    shutil.rmtree(out)
    print(f"\n[deid_bundle] {what} · {n} files · {z.stat().st_size / 2**20:.0f} MB{f' · {n_tables} table(s)' if n_tables else ''}\nDONE", flush=True)
    raise SystemExit(0)


if P.get("what") == "pipeline":                              # pipeline/ (+ bert_model/) only
    for f_ in out.iterdir():
        f_.unlink()
    for dst, src in PIPE.items():
        print(f"copy {src} -> {dst}", flush=True)
        shutil.copytree(src, out / dst)
    (out / "PIPELINE.md").write_text(f"Pipeline {P['pipeline']}: unzip this next to deid_job.py (it makes pipeline/"
                                     f"{' and bert_model/' if 'bert_model' in PIPE else ''}, the names config.json uses).\n")
    pack(0, f"pipeline zip {P['pipeline']}")
files = {k: v for k, v in files.items() if k not in PIPE}
(out / "config.json").write_text(json.dumps(conf, indent=1))
tools = C.APP_DIR / "steps" / "deidtools"
for f in ("deid_job.py", "batching.py", "snowflake_unload.py", "text_utils.py"):
    shutil.copy2(tools / f, out / f)
for dst, src in files.items():
    print(f"copy {src} -> {dst}", flush=True)
    (out / dst).parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(src, out / dst) if Path(src).is_dir() else shutil.copy2(src, out / dst)
if conf.get("snowflake"):
    (out / "snowflake_secret.json").write_text(json.dumps({"password": ""}, indent=1) + "\n")
keys = json.loads(Path(cfg["license"]).read_text())
jsl, nlp = keys.get("JSL_VERSION"), keys.get("PUBLIC_VERSION")
req = (C.APP_DIR / "docker" / "requirements.txt").read_text() + "setuptools\nsnowflake-connector-python\nstriprtf\nbeautifulsoup4\nlxml\n"
(out / "requirements.txt").write_text(req)
mp = D.get_mapping(P["mapping"])
tables = P["tables"] or list(mp["tables"])

(out / "setup_env.sh").write_text(f'''#!/usr/bin/env bash
# Python 3.10 + Java 11 + the packages + Spark NLP for Healthcare {jsl} (from the licence in license.json), in ./env
# conda if there is one (it brings Java 11), else a venv with the machine's Java. Behind a company proxy: export PIP_CERT=<CA file>.
set -euo pipefail
cd "$(dirname "$0")"
SECRET=$(python3 -c "import json; print(json.load(open('license.json'))['SECRET'])")
if command -v conda >/dev/null; then
  conda create -y -p ./env -c conda-forge --override-channels python=${PYTHON:-3.10} openjdk=${JAVA:-11}   # PYTHON=3.12 JAVA=17 ./setup_env.sh
  PY=./env/bin/python
else
  python3 -m venv ./env && PY=./env/bin/python          # Python 3.10, 3.11 or 3.12
fi
$PY -m pip install -q --upgrade pip
$PY -m pip install -q torch==2.10.0 --index-url https://download.pytorch.org/whl/cpu
$PY -m pip install -q -r requirements.txt
$PY -m pip install -q spark-nlp=={nlp} spark-nlp-jsl=={jsl} --extra-index-url "https://pypi.johnsnowlabs.com/$SECRET"
echo "ready: ./run.sh"
''')
(out / "run.sh").write_text('''#!/usr/bin/env bash
# the de-identification: every table in config.json (or: ./run.sh --tables A,B · a try: ./run.sh --tables A --preview 10)
set -euo pipefail
cd "$(dirname "$0")"
[ -d env/lib/jvm ] && export JAVA_HOME="$PWD/env/lib/jvm"
export PYSPARK_PYTHON="$PWD/env/bin/python"            # Spark's workers: the same Python
exec ./env/bin/python deid_job.py --config config.json "$@"
''')
bucket = "gs://YOUR_BUCKET/deid"
(out / "dataproc").mkdir()
(out / "dataproc" / "init_action.sh").write_text(f'''#!/usr/bin/env bash
# Dataproc initialization action: on every node, the bundle in /opt/deid and Spark NLP for Healthcare {jsl} in the cluster's Python
# (the same path on every node: a ModernBERT stage reads its model from there). Metadata: bundle-uri=gs://…/bundle.zip,
# pipeline-uri=gs://…/pipeline.zip (the separate pipeline download; not needed without free_text columns)
set -euxo pipefail
URI=$(/usr/share/google/get_metadata_value attributes/bundle-uri)
mkdir -p /opt/deid && gsutil cp "$URI" /tmp/bundle.zip && unzip -oq /tmp/bundle.zip -d /opt/deid
PURI=$(/usr/share/google/get_metadata_value attributes/pipeline-uri || true)
[ -n "$PURI" ] && gsutil cp "$PURI" /tmp/pipeline.zip && unzip -oq /tmp/pipeline.zip -d /opt/deid
SECRET=$(python3 -c "import json; print(json.load(open('/opt/deid/license.json'))['SECRET'])")
pip install -q torch==2.10.0 --index-url https://download.pytorch.org/whl/cpu
grep -v -E '^(pyspark|#)' /opt/deid/requirements.txt > /tmp/deid_req.txt     # the cluster's own Spark stays
pip install -q -r /tmp/deid_req.txt
pip install -q spark-nlp=={nlp} spark-nlp-jsl=={jsl} --extra-index-url "https://pypi.johnsnowlabs.com/$SECRET"
mkdir -p /opt/deid/jars && gsutil cp "$(dirname "$URI")/jars/*.jar" /opt/deid/jars/ 2>/dev/null || true
''')
(out / "dataproc" / "submit.sh").write_text(f'''#!/usr/bin/env bash
# 1. upload: gsutil cp bundle.zip pipeline.zip {bucket}/   (+ the two jars into {bucket}/jars/, see README.md)
# 2. a cluster with the init action:  gcloud dataproc clusters create deid --region=REGION --image-version=2.2-debian12 \\
#      --initialization-actions={bucket}/init_action.sh --metadata=bundle-uri={bucket}/bundle.zip,pipeline-uri={bucket}/pipeline.zip --num-workers=2
# 3. this: submit the job (the token: --properties spark.yarn.appMasterEnv.SNOWFLAKE_TOKEN=… or fill snowflake_secret.json first)
set -euo pipefail
gcloud dataproc jobs submit pyspark /opt/deid/deid_job.py --cluster="${{CLUSTER:-deid}}" --region="${{REGION:?set REGION}}" \\
  --properties="spark.jars=/opt/deid/jars/spark-nlp-assembly-{nlp}.jar,/opt/deid/jars/spark-nlp-jsl-{jsl}.jar,spark.kryoserializer.buffer.max=2000M" \\
  -- --config /opt/deid/config.json "$@"
''')
nb = {"cells": [
    {"cell_type": "markdown", "metadata": {}, "source": [f"# De-identification · {mp['database']}.{mp['schema']}\n",
                                                          f"{len(tables)} table(s). Made by the DEID Flow app. The same steps as `run.sh`, cell by cell; settings in `config.json`."]},
    {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": [
        "import json, sys\n", "sys.path.insert(0, '.')\n", "import deid_job as D\n",
        "cfg = D.Cfg('config.json')\n", "mapping = json.load(open(cfg.p('mapping')))\n",
        "tables = cfg.get('tables') or list(mapping)\n", "tables"]},
    {"cell_type": "markdown", "metadata": {}, "source": ["## 1. Preview 10 rows of the first table"]},
    {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": [
        "D.preview(cfg, mapping, tables[0], 10, 'preview.json')\n", "import pandas as pd\n", "pv = json.load(open('preview.json'))\n",
        "pd.concat({'Original': pd.DataFrame(pv['before']), 'De-identified': pd.DataFrame(pv['after'])}, axis=1)"]},
    {"cell_type": "markdown", "metadata": {}, "source": ["## 2. extract from Snowflake (skipped for a local input)"]},
    {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": ["D.extract(cfg, tables)"]},
    {"cell_type": "markdown", "metadata": {}, "source": ["## 3. de-identify, batch by batch (a re-run continues)"]},
    {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": [
        "plan = D.plan(cfg, mapping, tables, cfg.p('extract_dir'))\n", "spark = D.start_spark(cfg)\n",
        "pipe, text_col = D.load_pipeline(cfg) if any(f for *_, f in plan) else (None, None)\n",
        "report = D.deidentify(spark, cfg, plan, pipe, text_col)\n", "pd.DataFrame(report)"]}],
    "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}}, "nbformat": 4, "nbformat_minor": 5}
(out / "deid_run.ipynb").write_text(json.dumps(nb, indent=1))
src_txt = (f"Snowflake {mp['database']}.{mp['schema']} (read-only is enough), extract method `{P['extract_method']}`" if conf.get("snowflake")
           else "the extracted parquet in `input/<TABLE>/` (put it there: one folder per table, files `data_<a>_<b>_<c>.parquet`)")
(out / "README.md").write_text(f"""# De-identification bundle · {mp['database']}.{mp['schema']}

{len(tables)} table(s): {', '.join(tables[:20])}{' …' if len(tables) > 20 else ''}
Source: {src_txt}. Output: `output/deid/<TABLE>.parquet/<batch>/` (set `target` in config.json: a path, gs://, s3a://, abfss://).

**The pipeline is a separate download** (⬇ Pipeline in the app): unzip it here, next to deid_job.py; it makes `pipeline/`
(and `bert_model/` for a ModernBERT stage), the folders config.json points at. A mapping without free_text columns needs none.

**Contains the Spark NLP for Healthcare licence (`license.json`)** and the mapping: keep this bundle where only you can read it.
The Snowflake token is not in it: put it in `snowflake_secret.json` (`{{"password": "…"}}`) or `export SNOWFLAKE_TOKEN=…`.

## On a machine

    ./setup_env.sh                 # once: ./env with Python 3.10, Java 11 (conda) and Spark NLP for Healthcare {jsl}
    ./run.sh --tables {tables[0]} --preview 10    # compare original and de-identified rows in preview.json
    ./run.sh                       # every table; ./run.sh --tables A,B for some; a stopped run continues with the batches not done

Or open `deid_run.ipynb` (the same steps, cell by cell).

## On Dataproc

1. `gsutil cp bundle.zip pipeline.zip dataproc/init_action.sh {bucket}/`
2. The two Spark NLP jars into `{bucket}/jars/`: `spark-nlp-assembly-{nlp}.jar` (Maven / the Spark NLP releases) and
   `spark-nlp-jsl-{jsl}.jar` (`https://pypi.johnsnowlabs.com/<SECRET>/spark-nlp-jsl-{jsl}.jar`, SECRET from license.json)
3. Create the cluster with the init action (see `dataproc/submit.sh`), then `REGION=… ./dataproc/submit.sh`

On a cluster, set `target` (and, with extract skip, `extract_dir`) to gs:// paths. Extracting from Snowflake runs on the driver
(COPY INTO + GET to its disk): extract on one machine (or a single-node cluster) and copy `output/extracted/` to GCS, or use a
single-node cluster for small tables. Not yet tested on Dataproc by the app.

## Settings (config.json)

`deid`: seed {P['seed']} · days {P['days']} · seconds {P['seconds']} · fake values {P['ref_source']} · unreadable dates {P['unnormalized_date_mode']}
· `files_per_batch` {P['files_per_batch'] or 'one batch per file group'} · `pipeline.text_col` {P['text_col']} · `blob_to_text` {P['blob_to_text']}
""")
for f in ("setup_env.sh", "run.sh", "dataproc/init_action.sh", "dataproc/submit.sh"):
    (out / f).chmod(0o755)
pack(len(tables), "script bundle")
