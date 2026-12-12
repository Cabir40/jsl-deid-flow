"""The example notebook of a rule-based model, and its download: a notebook that needs nothing of this app (a licence file, pip, a
Spark session), with the model's own rules, annotator parameters and example text: it fits the annotator, runs the example,
saves the model, loads it again and runs it on the text. Its cells (except licence, install and Spark start) are run here when it is
made (steps/rule_tester.py), so the results in it are real, and the zip holds the model they saved. The licence is never in it."""
from __future__ import annotations

import hashlib
import json
import shutil
import tempfile
import zipfile
from pathlib import Path

from deidflow import config as C
from deidflow import jsllibs

from . import rules as RU

VERSION = 2                                                  # raise it when the notebook's cells change: made again
CLASS = {"contextual": ("ContextualParserApproach", "ContextualParserModel"), "regex": ("RegexMatcherInternal", "RegexMatcherInternalModel"),
         "phrases": ("TextMatcherInternal", "TextMatcherInternalModel")}

LICENCE = '''import json, os

# your Spark NLP for Healthcare licence, as spark_jsl.json next to this notebook (Google Colab asks for it)
if "spark_jsl.json" not in os.listdir():
    from google.colab import files
    license_keys = files.upload()
    os.rename(list(license_keys.keys())[0], "spark_jsl.json")

with open("spark_jsl.json") as f:
    license_keys = json.load(f)

# the licence's keys as variables and environment variables
locals().update(license_keys)
os.environ.update({k: str(v) for k, v in license_keys.items() if v})'''
INSTALL = '''# pyspark, Spark NLP and Spark NLP for Healthcare, in the versions of your licence (Java 8 or 11 is needed)
! pip install --upgrade -q pyspark==3.5.1 spark-nlp==$PUBLIC_VERSION "numpy<2" "pandas<3"
! pip install --upgrade -q spark-nlp-jsl==$JSL_VERSION --extra-index-url https://pypi.johnsnowlabs.com/$SECRET'''
IMPORTS = '''import os

import sparknlp
import sparknlp_jsl
from pyspark.ml import Pipeline
from pyspark.sql import functions as F
from sparknlp.annotator import *
from sparknlp.base import *
from sparknlp_jsl.annotator import *'''
START = '''params = {"spark.driver.memory": "4G", "spark.kryoserializer.buffer.max": "2000M", "spark.driver.maxResultSize": "2000M"}

spark = sparknlp_jsl.start(license_keys["SECRET"], params=params)
spark.sparkContext.setLogLevel("ERROR")'''
VERSIONS = '''print("Spark NLP Version :", sparknlp.version())
print("Spark NLP_JSL Version :", sparknlp_jsl.version())'''
HEAD = '''document_assembler = DocumentAssembler() \\
    .setInputCol("text") \\
    .setOutputCol("document")

tokenizer = Tokenizer() \\
    .setInputCols(["document"]) \\
    .setOutputCol("token")'''
SHOW = '''def show_chunks(df, col="entities"):
    df.select(F.explode(col).alias("c")) \\
      .select(F.col("c.result").alias("chunk"), F.col("c.begin").alias("begin"), F.col("c.end").alias("end"),
              F.coalesce(F.col("c.metadata")["entity"], F.col("c.metadata")["field"]).alias("label")) \\
      .show(200, truncate=False)'''


def _lit(s: str) -> str:
    """a Python literal: r"..." where that is readable and right"""
    return f'r"{s}"' if "\\" in s and '"' not in s and not s.endswith("\\") and "\n" not in s and "\r" not in s else json.dumps(s, ensure_ascii=False)


def _block(s: str) -> str:
    """a longer text as a literal: triple quotes where that is safe"""
    return f'"""{s}"""' if "\\" not in s and '"""' not in s and not s.endswith('"') and "\r" not in s else repr(s)


def _sets(o: dict) -> str:
    return "".join(f" \\\n    .set{k[0].upper() + k[1:]}({bool(v)})" for k, v in o.items())


def _definition(rs: dict, var: str = "matcher", doc: str = "document", token: str | None = "token", out: str = "entities", pre: str = "") -> list[str]:
    """the model's rules -> its file, and the annotator with its own parameters (as steps/common.py rule_approach builds it);
    var: its name in the code, doc / token / out: its columns, pre: before its file names"""
    if rs["type"] == "contextual":
        cfg = ",\n".join(f"    {json.dumps(k)}: {_lit(v) if isinstance(v, str) else repr(v)}" for k, v in {"entity": rs["label"], **rs["config"]}.items())
        d = rs.get("dictionary")
        files = f'import json\n\nparser_config = {{\n{cfg}\n}}\n\nwith open("{pre}config.json", "w", encoding="utf-8") as f:\n    json.dump(parser_config, f)'
        if d:
            files += f'\n\n# the dictionary: it replaces the regex\nwith open("{pre}dictionary.csv", "w", encoding="utf-8") as f:\n    f.write({_block(d["content"])})'
        ann = (f'{var} = ContextualParserApproach() \\\n    .setInputCols(["{doc}", "{token}"]) \\\n    .setOutputCol("{out}") \\\n'
               f'    .setJsonPath(os.path.abspath("{pre}config.json"))' + _sets(rs.get("options") or {})
               + (f' \\\n    .setDictionary(os.path.abspath("{pre}dictionary.csv"), options={{"delimiter": {json.dumps(d["delimiter"])}, "orientation": {json.dumps(d["orientation"])}}})' if d else ""))
        return [files, ann]
    if rs["type"] == "regex":
        labs = rs.get("labels") or [rs["label"]] * len(rs["rules"])
        sep = RU.separator(rs["rules"].values())
        rows = "\n".join(f"    ({_lit(rx)}, {json.dumps(lab)})," for rx, lab in zip(rs["rules"].values(), labs))
        return [f'# (regex, label)\nrules = [\n{rows}\n]\n\nwith open("{pre}rules.txt", "w", encoding="utf-8") as f:\n    for regex, label in rules:\n        f.write(f"{{regex}}{sep}{{label}}\\n")',
                f'{var} = RegexMatcherInternal() \\\n    .setInputCols(["{doc}"]) \\\n    .setOutputCol("{out}") \\\n'
                f'    .setExternalRules(os.path.abspath("{pre}rules.txt"), "{sep}") \\\n    .setStrategy("MATCH_ALL")']
    labs = rs.get("labels") or [rs["label"]] * len(rs["phrases"])
    text = "".join(f"{p}#{lab}\n" for p, lab in zip(rs["phrases"], labs))
    opts = {"caseSensitive": bool(rs.get("case_sensitive")), "mergeOverlapping": True, **(rs.get("options") or {})}
    return [f'# phrase#label\nphrases = {_block(text)}\n\nwith open("{pre}phrases.csv", "w", encoding="utf-8") as f:\n    f.write(phrases)',
            f'{var} = TextMatcherInternal() \\\n    .setInputCols(["{doc}", "{token}"]) \\\n    .setOutputCol("{out}") \\\n'
            f'    .setEntities(os.path.abspath("{pre}phrases.csv")) \\\n    .setDelimiter("#")' + _sets(opts)]


def cells(name: str, rs: dict, info: dict, text: str, jsl: str) -> list[tuple[str, str, bool]]:
    """[(markdown | code, source, run it here)]"""
    typ, (approach, model) = rs["type"], CLASS[rs["type"]]
    labs = ", ".join(f"`{x}`" for x in info["labels"]) or "in the model"
    cols = '["document"]' if typ == "regex" else '["document", "token"]'
    M, K = "markdown", "code"
    out = [(M, f"# {name} · {RU.WITH[typ]}\n\n" + (f"{info['description']}\n\n" if info["description"] else "")
            + f"| | |\n|---|---|\n| annotator | `{model if rs.get('model') else approach}` |\n| labels | {labs} |\n| content | {info['size']} {info['unit']} |\n"
            f"| made with | Spark NLP for Healthcare {jsl} |\n\n"
            + (f"Keep the folder `{name}_model` (in the download) next to this notebook." if rs.get("model") else
               "This notebook has everything it needs: the rules, the annotator parameters and the example text. The download also has the saved "
               f"model, `{name}_model`.") + " You need a Spark NLP for Healthcare licence file.", False),
           (M, "## Setup", False), (K, LICENCE, False), (K, INSTALL, False), (K, IMPORTS, True),
           (M, "## Spark session", False), (K, START, False), (K, VERSIONS, True),
           (M, "## Example text", False), (K, f"text = {_block(text)}\n\ndata = spark.createDataFrame(spark.sparkContext.parallelize([(text,)], 1), [\"text\"])", True)]
    if not rs.get("model"):
        files, ann = _definition(rs)
        out += [(M, f"## {name}: rules", False), (K, files, True), (M, f"## {approach} with its parameters", False), (K, ann, True),
                (M, "## Pipeline: fit and transform", False), (K, HEAD, True),
                (K, 'pipeline = Pipeline(stages=[\n    document_assembler,\n    tokenizer,\n    matcher\n])\n\nempty_data = spark.createDataFrame(spark.sparkContext.parallelize([("",)], 1), ["text"])\n'
                    "model = pipeline.fit(empty_data)\n\nresult = model.transform(data)", True),
                (M, "## Result", False), (K, SHOW + "\n\nshow_chunks(result)", True),
                (M, "## Save the model", False), (K, f'MODEL_PATH = os.path.abspath("{name}_model")\n\nmodel.stages[-1].write().overwrite().save(MODEL_PATH)\nprint("saved", type(model.stages[-1]).__name__)', True)]
    else:
        out += [(K, f'MODEL_PATH = os.path.abspath("{name}_model")', True), (K, HEAD, True), (K, SHOW, True)]
    out += [(M, "## Load the saved model and test it", False),
            (K, f'loaded = {model}.load(MODEL_PATH) \\\n    .setInputCols({cols}) \\\n    .setOutputCol("entities")\n\n'
                "loaded_pipeline = Pipeline(stages=[document_assembler, tokenizer, loaded]).fit(data)\n\nshow_chunks(loaded_pipeline.transform(data))", True),
            (M, "### LightPipeline: fast on single texts", False),
            (K, 'light = LightPipeline(loaded_pipeline)\n\nfor chunk in light.fullAnnotate(text)[0]["entities"]:\n'
                '    print(chunk.result, "->", chunk.metadata.get("entity") or chunk.metadata.get("field"))', True)]
    return out


def _key(name: str, job: dict, info: dict, text: str, libs) -> str:
    return hashlib.sha1(json.dumps([VERSION, name, RU.digest(job), info["description"], text, libs]).encode()).hexdigest()[:16]


def make(cfg: dict, name: str) -> Path:
    """models/rule_based/<name>/share/: <name>.ipynb and <name>.zip, made (and run) again when the model or its text changed"""
    from . import ruletest as RT
    job = RU.for_job([name])[0]
    folder = RU.rules_dir() / name
    info, text = RU.summary(RU.parse((folder / "rules.yaml").read_text(), name)), RU.example(name)
    libs = jsllibs.status(cfg)["installed"]
    share, key = folder / "share", _key(name, job, info, text, libs)
    if (share / "key").exists() and (share / "key").read_text() == key and (share / f"{name}.zip").exists():
        return share
    cs = cells(name, job, info, text, libs[0] if libs else "?")
    (C.HOME / "cache").mkdir(exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix="rulenb_", dir=C.HOME / "cache"))
    try:
        if job.get("model"):
            shutil.copytree(job["model"], work / f"{name}_model")
        outs = iter(RT.run_cells(cfg, [src for kind, src, run in cs if run], work))
        nb_cells, n = [], 0
        for i, (kind, src, run) in enumerate(cs):
            c = {"cell_type": kind, "id": f"c{i:02d}", "metadata": {}, "source": src}
            if kind == "code":
                t = next(outs) if run else ""
                n += run
                c.update(execution_count=n if run else None, outputs=[{"output_type": "stream", "name": "stdout", "text": t}] if t else [])
            nb_cells.append(c)
        nb = {"cells": nb_cells, "nbformat": 4, "nbformat_minor": 5, "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
                                                                                "language_info": {"name": "python"}}}
        (work / f"{name}.ipynb").write_text(json.dumps(nb, indent=1, ensure_ascii=False), encoding="utf-8")
        (work / "example.txt").write_text(text, encoding="utf-8")
        shutil.copy(folder / "rules.yaml", work / "rules.yaml")          # to upload it into another DEID Flow app
        new = folder / ".share_new"
        shutil.rmtree(new, ignore_errors=True)
        new.mkdir()
        with zipfile.ZipFile(new / f"{name}.zip", "w", zipfile.ZIP_DEFLATED) as z:
            for f in sorted(p for p in work.rglob("*") if p.is_file()):
                z.write(f, f"{name}/{f.relative_to(work)}")
        shutil.copy(work / f"{name}.ipynb", new / f"{name}.ipynb")
        (new / "key").write_text(key)
        shutil.rmtree(share, ignore_errors=True)
        new.rename(share)
        return share
    finally:
        shutil.rmtree(work, ignore_errors=True)
