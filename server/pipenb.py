"""The example notebook of a custom pipeline, and its downloads. The notebook needs nothing of this app (a licence file, pip, a Spark
session): it loads the saved pipeline next to it and runs it on the pipeline's example text and on a few notes at once. Its cells
(except licence, install and Spark start) are run when it is made (steps/pipeline_notebook.py), on a copy laid out like the
download, so the results in it are real. The licence is never in it.

A ModernBERT stage holds only the path of its model, and its function as compiled Python, which another Python version can't read.
So the download brings the model (modernbert/), and the notebook has the function as code and puts it into the stage again."""
from __future__ import annotations

import ast
import hashlib
import json
import os
import shutil
import zipfile
from pathlib import Path

from deidflow import config as C
from deidflow import jobs as J
from deidflow import jsllibs

from . import library as L
from . import pipelines as PL
from .rulenb import INSTALL, LICENCE, VERSIONS, _block

VERSION = hashlib.sha1(b"".join((C.APP_DIR / f).read_bytes() for f in ("server/pipenb.py", "server/pipebuild.py", "server/rulenb.py", "steps/bertstage.py"))).hexdigest()[:12]   # the code that writes the cells: changed, they are made again
STEP = "pipeline_notebook"
PREDICT = C.APP_DIR / "vendor" / "predict_phi.py"
NOTES = ["Patient Emma Wilson, 50 years old, was seen by Dr. John Lee at Royal Medical Clinic on 11/05/2024.",
         "Call her at (302) 555-0142 or write to emma.wilson@example.com. SSN: 212-33-4444.",
         "No acute distress. Blood pressure 120/80, follow up in two weeks."]


def share(name: str) -> Path:
    return C.HOME / "cache" / "pipeline_share" / name


def facts(cfg: dict, name: str) -> dict:
    """the built pipeline: its folder, custom.json, example text, ModernBERT stage and size"""
    d = PL.get(cfg, name)
    folder = PL.built_dir(cfg, name)
    if not (folder / "custom.json").exists():
        raise ValueError(f"{name} is not built yet: build it first")
    if PL._activity(cfg).get(name):
        raise ValueError(f"{name} is being built: wait for it")
    b = json.loads((folder / "custom.json").read_text())
    bert = next(iter(L.bert_stage_paths(folder)), None)
    if bert and not bert.get("ok"):
        raise ValueError(f"the ModernBERT model of {name} is not on this machine ({bert.get('error') or bert.get('model_dir')})")
    size = sum(f.stat().st_size for f in folder.rglob("*") if f.is_file())
    from steps.common import EXAMPLE_NOTE
    return {"name": name, "folder": folder, "built": b, "description": d["description"], "text": d["example"].strip() or EXAMPLE_NOTE, "bert": bert, "size": size}


def key(cfg: dict, x: dict) -> str:
    """changes when the notebook has to be made again"""
    f = x["folder"] / "custom.json"
    return hashlib.sha1(json.dumps([VERSION, x["name"], x["description"], x["text"], x["built"], f.stat().st_mtime, x["bert"], jsllibs.status(cfg)["installed"]],
                                   default=str).encode()).hexdigest()[:16]


def _bert_function() -> str:
    """steps/bertstage.py make_phi_ner_fn as it is, without this app's default path"""
    src = (C.APP_DIR / "steps" / "bertstage.py").read_text()
    fn = next(n for n in ast.parse(src).body if isinstance(n, ast.FunctionDef) and n.name == "make_phi_ner_fn")
    return ast.get_source_segment(src, fn).replace("utils_dir=VENDOR", "utils_dir")


def cells(x: dict, jsl: str) -> list[tuple[str, str, bool]]:
    """[(markdown | code, source, run it here)]"""
    name, b, bert, M, K = x["name"], x["built"], x["bert"], "markdown", "code"
    stages = b.get("stages") or []
    deid = {}                                                # mode -> its column
    for s in stages:
        if s["type"] == "LightDeIdentification":
            deid.setdefault((s.get("set") or {}).get("mode") or "mask", s["out"])
    models = [s["model"]["ref"] for s in stages if s.get("model")]
    folders = f"`{name}_pipeline`" + (" and `modernbert`" if bert else "")
    out = [(M, f"# {name}\n\n" + (f"{x['description']}\n\n" if x["description"] else "") + "A de-identification pipeline for clinical notes, saved as a Spark `PipelineModel`.\n\n"
            f"| | |\n|---|---|\n| models | {', '.join(f'`{m}`' for m in models)} |\n| labels | {', '.join(f'`{t}`' for t in b.get('labels') or [])}"
            + (" + those of its Models Hub rule models" if b.get("unknown") else "") + f" |\n| outputs | `ner_chunk`{''.join(f', `{c}`' for c in deid.values())} |\n| made with | Spark NLP for Healthcare {jsl} |\n\n"
            f"Keep the folder{'s' if bert else ''} {folders} (in the download) next to this notebook. You need a Spark NLP for Healthcare licence file.", False),
           (M, "## Setup", False), (K, LICENCE, False),
           (K, INSTALL + ('\n# ModernBERT runs in Python, beside Spark\n! pip install -q torch "transformers>=4.48" cloudpickle pyarrow' if bert else ""), False),
           (K, "import os\nimport sys\n\nimport sparknlp\nimport sparknlp_jsl\nfrom pyspark.ml import PipelineModel\nfrom pyspark.sql import functions as F\nfrom sparknlp.annotator import *\n"
               "from sparknlp.base import *\nfrom sparknlp_jsl.annotator import *", True),
           (M, "## Spark session", False),
           (K, ('os.environ["PYSPARK_PYTHON"] = sys.executable   # Spark\'s Python workers run ModernBERT: the same Python as here\n\n' if bert else "")
               + f'params = {{"spark.driver.memory": "{"4G" if x["size"] < 300e6 else "16G"}", "spark.kryoserializer.buffer.max": "2000M", "spark.driver.maxResultSize": "2000M"}}\n\n'
               'spark = sparknlp_jsl.start(license_keys["SECRET"], params=params)\nspark.sparkContext.setLogLevel("ERROR")', False), (K, VERSIONS, True),
           (K, f'PIPELINE_PATH = os.path.abspath("{name}_pipeline")', True)]
    if bert:
        s = bert["settings"]
        args = "".join(f", {k}={s[k]!r}" for k in ("max_len", "batch_size", "min_conf", "threads", "quantize") if k in s)
        out += [(M, "## The ModernBERT stage\n\nOne stage of the pipeline is a Python function that runs a ModernBERT model. A saved pipeline keeps the function in a form that only the same "
                    "Python version and the same folders can use, so it is put in again here, with the folder `modernbert` (the model and `predict_phi.py`). Run this before loading the pipeline.", False),
                (K, _bert_function(), True),
                (K, f'''import base64
import json
from pathlib import Path

import cloudpickle

BERT_PATH = os.path.abspath("modernbert")
phi_ner = make_phi_ner_fn(BERT_PATH, BERT_PATH{args})

for f in Path(PIPELINE_PATH).glob("stages/*AnnotationConverter*/metadata/part-*"):
    stage = json.loads(f.read_text().splitlines()[0])
    stage["paramMap"]["functionStr"] = base64.b64encode(cloudpickle.dumps(phi_ner)).decode()
    f.write_text(json.dumps(stage) + "\\n")
    (f.parent / f".{{f.name}}.crc").unlink(missing_ok=True)   # the checksum of the old content
    print("ModernBERT stage ready:", stage["paramMap"]["outputCol"])''', True)]
    show = "\n".join(f'print("\\n{"Masked" if m == "mask" else "Obfuscated"}\\n" + "-" * 30)\nprint(row["{c}"][0].result)' for m, c in deid.items())
    cols = "".join(f', F.col("{c}.result")[0].alias("{c}")' for c in deid.values())
    out += [(M, "## Load the pipeline", False),
            (K, '''pipeline = PipelineModel.load(PIPELINE_PATH)

for i, stage in enumerate(pipeline.stages, 1):
    inputs = stage.getInputCols() if stage.hasParam("inputCols") else [stage.getOrDefault("inputCol")]
    print(f"{i:>2}  {type(stage).__name__:<36} {', '.join(inputs)} -> {stage.getOutputCol()}")''', True),
            (M, "## Example text", False), (K, f'text = {_block(x["text"])}\n\ndata = spark.createDataFrame(spark.sparkContext.parallelize([(text,)], 1), ["text"])\nresult = pipeline.transform(data).cache()', True),
            (M, "### The entities it finds", False),
            (K, '''result.select(F.explode("ner_chunk").alias("c")) \\
    .select(F.col("c.result").alias("chunk"), F.col("c.metadata")["entity"].alias("label"), F.col("c.begin").alias("begin"),
            F.col("c.end").alias("end"), F.col("c.metadata")["ner_source"].alias("found_by")) \\
    .show(200, truncate=False)''', True)]
    if deid:
        out += [(M, "### The de-identified text", False), (K, "row = result.collect()[0]\n" + show, True)]
    out += [(M, "## Your own notes\n\nOne note per row, in a column `text`; other columns are kept. Made-up notes here; for a file: `notes = spark.createDataFrame(pd.read_csv(\"notes.csv\"))`.", False),
            (K, "notes = spark.createDataFrame(spark.sparkContext.parallelize([   # one partition: a list split per CPU is slow on big machines\n" + "".join(f"    ({i}, {json.dumps(t)}),\n" for i, t in enumerate(NOTES, 1)) + '], 1), ["note_id", "text"])\n\n'
                f'notes_result = pipeline.transform(notes)\nnotes_result.select("note_id", F.size("ner_chunk").alias("entities"){cols}).orderBy("note_id").show(truncate=False)', True)]
    if bert:
        out.append((M, "`LightPipeline` is not for this pipeline: it leaves out the ModernBERT stage without a warning. Use `pipeline.transform`, as above.", False))
    else:
        first = next(iter(deid.values()), None)
        out += [(M, "### LightPipeline: fast on single texts", False),
                (K, f'light = LightPipeline(pipeline)\nanswer = light.fullAnnotate({json.dumps(NOTES[0])})[0]\n\nfor chunk in answer["ner_chunk"]:\n    print(chunk.result, "->", chunk.metadata["entity"])'
                    + (f'\nprint()\nprint(answer["{first}"][0].result)' if first else ""), True)]
    return out


def notebook(cs: list, printed: list[str]) -> dict:
    outs, n, res = iter(printed), 0, []
    for i, (kind, src, run) in enumerate(cs):
        c = {"cell_type": kind, "id": f"c{i:02d}", "metadata": {}, "source": src}
        if kind == "code":
            t = next(outs) if run else ""
            n += run
            c.update(execution_count=n if run else None, outputs=[{"output_type": "stream", "name": "stdout", "text": t}] if t else [])
        res.append(c)
    return {"cells": res, "nbformat": 4, "nbformat_minor": 5,
            "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}, "language_info": {"name": "python"}}}


def paths(name: str, kind: str) -> tuple[Path, Path]:
    """(the notebook, its key) of a kind: use (load the built pipeline and run it) | build (its stages as code: server/pipebuild.py)"""
    d = share(name)
    return (d / f"{name}_build.ipynb", d / "key_build") if kind == "build" else (d / f"{name}.ipynb", d / "key")


def key_now(cfg: dict, name: str, kind: str) -> str:
    if kind == "build":
        from . import pipebuild as PB
        return PB.key(cfg, PB.params(cfg, name))
    return key(cfg, facts(cfg, name))


def ready(cfg: dict, name: str, kind: str = "use") -> Path | None:
    """the notebook, if it is there and still right"""
    f, k = paths(name, kind)
    now = key_now(cfg, name, kind)
    return f if f.exists() and k.exists() and k.read_text() == now else None


def start(cfg: dict, name: str, kind: str = "use") -> Path:
    """the job that makes the notebook (the one that is running, if there is one)"""
    key_now(cfg, name, kind)                                 # what is missing: told here, not by a job
    for job in J.all_jobs(cfg, STEP)[:20]:
        q = J.info(job)["params"]
        if J.status(job) == "running" and (q.get("pipeline"), q.get("kind") or "use") == (name, kind):
            return job
    return J.start(cfg, STEP, {"pipeline": name, "kind": kind}, f"{'build' if kind == 'build' else 'example'} notebook of {name}")


# ---------------------------------------------------------------- the files of a download

def files(x: dict, nb: Path | None) -> list[tuple[str, Path | str]]:
    """[(name in the zip, a file or a text)]; nb: with the notebook"""
    name, out = x["name"], []
    out += [(f"{name}_pipeline/{f.relative_to(x['folder'])}", f) for f in sorted(x["folder"].rglob("*")) if f.is_file()]
    if x["bert"]:
        m = Path(x["bert"]["model_dir"])
        out += [(f"modernbert/{f.relative_to(m)}", f) for f in sorted(m.rglob("*")) if f.is_file()] + [("modernbert/predict_phi.py", PREDICT)]
    if nb:
        out += [(f"{name}.ipynb", nb), ("example.txt", x["text"])]
    elif x["bert"]:
        out.append(("README.txt", f"{name}_pipeline: the saved Spark pipeline. modernbert: the model of its ModernBERT stage.\nThe stage has to be pointed at that folder before the pipeline is "
                                  "loaded: the pipeline's example notebook (Custom Pipeline page: Notebook) has the code.\n"))
    return out


def lay_out(entries: list[tuple[str, Path | str]], work: Path) -> None:
    """the files of a download as a folder: large files are linked, small ones copied (the notebook writes into one)"""
    for rel, src in entries:
        p = work / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        if isinstance(src, str):
            continue
        if src.stat().st_size > 2**20:
            try:
                os.link(src, p)
                continue
            except OSError:                                  # another disk
                pass
        shutil.copy(src, p)


class _Out:
    """what zipfile writes to: collected, and handed on piece by piece"""
    def __init__(self):
        self.buf, self.pos = bytearray(), 0

    def write(self, b):
        self.buf += b
        self.pos += len(b)
        return len(b)

    def tell(self):
        return self.pos

    def flush(self):
        pass

    def take(self) -> bytes:
        b = bytes(self.buf)
        self.buf.clear()
        return b


def stream(top: str, entries: list[tuple[str, Path | str]]):
    """a zip (its files in the folder top, if any), made while it is sent: no second copy of a large model on the disk or in memory"""
    out = _Out()
    with zipfile.ZipFile(out, "w", allowZip64=True) as z:
        for rel, src in entries:
            big = not isinstance(src, str) and src.stat().st_size > 2**24      # model weights: hardly smaller when compressed
            info = zipfile.ZipInfo(f"{top}/{rel}" if top else rel)
            info.compress_type = zipfile.ZIP_STORED if big else zipfile.ZIP_DEFLATED
            info.external_attr = 0o644 << 16
            if isinstance(src, str):
                z.writestr(info, src)
            else:
                with z.open(info, "w", force_zip64=True) as w, open(src, "rb") as r:
                    while b := r.read(2**20):
                        w.write(b)
                        if len(out.buf) > 2**20:
                            yield out.take()
            yield out.take()
    yield out.take()
