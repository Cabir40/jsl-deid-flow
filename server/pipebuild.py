"""The build notebook of a custom pipeline: the saved list of stages as code, annotator by annotator, with the rules of its rule-based
models, the parameters and the model names; it fits the pipeline, runs the example text and saves it. The same annotators as
stages/pipeline/custom_pipeline/run.py makes. And the stages as a table, with the files one can download for each model."""
from __future__ import annotations

import builtins
import hashlib
import json
import keyword
import re
from pathlib import Path

import stages as REG
from deidflow import config as C
from deidflow import jsllibs
from deidflow import pretrained as PT

from . import pipelines as PL
from . import rules as RU
from . import stages as S
from .rulenb import CLASS, INSTALL, LICENCE, VERSIONS, _block, _definition, _lit

NOT_SET = ("detector", "model", "lang", "priority")                  # as in custom_pipeline/run.py
HUB_CLASS = {"ner": "MedicalNerModel", "bert_ner": "MedicalBertForTokenClassifier", "zero_shot": "PretrainedZeroShotNER", "multitask": "PretrainedZeroShotMultiTask",
             "flashbert": "MedicalFlashBertForTokenClassifier"}


def params(cfg: dict, name: str) -> dict:
    """the saved definition as its build job gets it: {stages (with args), models, ...}; ValueError: something has to be fixed first"""
    d = PL.get(cfg, name)
    _, p, _ = S.build(cfg, PL.STEP, S.resolve_inputs(cfg, PL.STEP, PL.inputs_of(d["stages"])), {**d, "output": name})
    from steps.common import EXAMPLE_NOTE
    return {**p, "name": name, "description": d["description"], "text": d["example"].strip() or EXAMPLE_NOTE}


def key(cfg: dict, p: dict) -> str:
    from .pipenb import VERSION
    return hashlib.sha1(json.dumps([VERSION, p, jsllibs.status(cfg)["installed"]], sort_keys=True, default=str).encode()).hexdigest()[:16]


def hub_folder(cfg: dict, hub: str) -> Path | None:
    """a Models Hub model in the cache (downloaded by a build)"""
    root = Path(C.spark_params(cfg).get("spark.jsl.settings.pretrained.cache_folder") or Path.home() / "cache_pretrained")
    if ":" in hub:                                           # a stage of a JSL pipeline
        from steps.nermodel import stage_folder
        return stage_folder(root, hub) if root.exists() else None
    return next(iter(sorted((d for lang in ("en", "xx") for d in root.glob(f"{hub}_{lang}_*") if d.is_dir()), reverse=True)), None) if root.exists() else None


def hub_class(cfg: dict, hub: str) -> str:
    t = (PT.type_of(hub) or ("",))[0]
    if t in HUB_CLASS:
        return HUB_CLASS[t]
    d = hub_folder(cfg, hub)                                 # a rule model: its class is in its files, else by its name
    if t == "hub_stage" and not d:
        raise ValueError(f"{hub.split(':')[0]} is not downloaded yet: build the pipeline once first")
    return (RU.spark_class(d) if d else None) or ("RegexMatcherInternalModel" if t == "hub_regex" else "ContextualParserModel" if hub.endswith("_parser") else "TextMatcherInternalModel")


def ner_meta(m: dict) -> dict:
    try:
        return json.loads((Path(m["path"]) / "meta.json").read_text())
    except (OSError, ValueError, KeyError):
        return {}


def model_of(p: dict, s: dict) -> dict | None:
    return p["models"].get(f"{s['model']['kind']}:{s['model']['ref']}") if s.get("model") else None


def config_file(rs: dict) -> tuple[str, str] | None:
    """a rule-based model's rules as the file its annotator reads: (end of the file name, content); None: an uploaded model"""
    if rs.get("model"):
        return None
    if rs["type"] == "contextual":
        return "config.json", json.dumps({"entity": rs["label"], **rs["config"]}, indent=2, ensure_ascii=False) + "\n"
    if rs["type"] == "regex":
        sep = RU.separator(rs["rules"].values())
        return "rules.txt", "".join(f"{rx}{sep}{lab}\n" for rx, lab in zip(rs["rules"].values(), rs.get("labels") or [rs["label"]] * len(rs["rules"])))
    return "phrases.csv", "".join(f"{x}#{lab}\n" for x, lab in zip(rs["phrases"], rs.get("labels") or [rs["label"]] * len(rs["phrases"])))


# ---------------------------------------------------------------- stages -> code

def _py(v) -> str:
    return _lit(v) if isinstance(v, str) else "[" + ", ".join(map(_py, v)) + "]" if isinstance(v, (list, tuple)) else repr(v)


def _chain(head: str, sets: list[tuple[str, object]]) -> str:
    return head + "".join(f" \\\n    .set{k[0].upper() + k[1:]}({_py(v)})" for k, v in sets)


def _columns(s: dict) -> list[str]:
    return [c for v in (s.get("in") or {}).values() for c in (v if isinstance(v, list) else [v]) if c]


def _inputs(s: dict) -> list[str]:
    if s["type"] == "InternalDocumentSplitter":
        return [s["in"][k] for k in ["text", *{"sentence": ["sentence"], "token": ["token"]}.get(s["args"]["splitMode"], [])]]
    return _columns(s)


class _Names:
    """a Python name per stage, each one once"""
    def __init__(self):
        self.used = {"jsl_pipeline", "jsl_stages", "text", "data", "result", "spark", "pipeline", "model", "empty_data", "row", "F", "N", "os", "sys", "json", "license_keys", "params", "phi_ner", "make_phi_ner_fn"}

    def __call__(self, want: str) -> str:
        base = re.sub(r"\W", "_", want).strip("_") or "stage"
        base = f"m_{base}" if base[0].isdigit() or keyword.iskeyword(base) or hasattr(builtins, base) else base
        n, k = base, 2
        while n in self.used:
            n, k = f"{base}_{k}", k + 1
        self.used.add(n)
        return n


SNAKE = {"DocumentAssembler": "document_assembler", "SentenceDetector": "sentence_detector", "InternalDocumentSplitter": "document_splitter", "Tokenizer": "tokenizer",
         "ChunkMergeModel": "chunk_merger", "IOBTagger": "iob_tagger", "WordEmbeddingsModel": "word_embeddings", "LightDeIdentification": "deidentification"}


def _ner(cfg: dict, s: dict, m: dict, names: _Names, emb: dict, taken: set) -> tuple[list[str], list[str], str]:
    """an NER or Models Hub model -> (code blocks, the names of its stages, what it is)"""
    text, token, out, ref = s["in"]["text"], s["in"].get("token"), s["out"], s["model"]["ref"]
    meta = {} if m.get("pretrained") else ner_meta(m)
    hub = m.get("pretrained") or (meta.get("hub") if meta.get("type") == "hub" else None)
    zs, th = (m.get("zs_labels") or [], m.get("zs_threshold", 0.5)) if m.get("pretrained") else (meta.get("zs_labels") or [], meta.get("zs_threshold", 0.5))
    conv = list((m.get("converter") or {}).items())
    v = names(ref)
    if not hub:                                              # trained here or uploaded: its folder comes with the download
        path = f'os.path.abspath("models/{ref}/model")'
        if meta.get("type") == "spark_stage":
            cls, kind = meta["class"], meta["kind"]
            get = f"{cls}.load({path})"
        else:
            reads, chunk = meta.get("reads") or [], meta.get("chunk_col") or ""
            new = {"splitter": text, "token": token, "token_doc": token, **({} if "splitter" in reads else {"document": text}), chunk: out}
            code = (f"# trained in the DEID Flow app: a few stages that end in one chunk column\n{v} = PipelineModel.load({path})\n\ncolumns = {({k: x for k, x in new.items() if x})!r}\n"
                    f"for stage in {v}.stages:\n    stage.setInputCols([columns.get(c, c) for c in stage.getInputCols()])\n    stage.setOutputCol(columns.get(stage.getOutputCol(), stage.getOutputCol()))")
            code += "".join(f"\n{v}.stages[-1].set{k[0].upper() + k[1:]}({_py(x)})" for k, x in conv)
            return [code], [f"*{v}.stages"], "NER model trained in the app"
    else:
        kind, cls = PT.type_of(hub)[0], hub_class(cfg, hub)
        get = f'{cls}.pretrained("{hub}", "en", "clinical/models")'
        if kind == "hub_stage":                              # the JSL pipeline is loaded once, its stages by their output column
            pipe, _, col = hub.partition(":")
            first = [] if pipe in emb else [f'from sparknlp.pretrained import PretrainedPipeline\n\n# models the Models Hub has only inside this pipeline\njsl_pipeline = PretrainedPipeline("{pipe}", "en", "clinical/models")\n'
                                            "jsl_stages = {stage.getOutputCol(): stage for stage in jsl_pipeline.model.stages}"]
            emb[pipe] = True
            return [*first, _chain(f'{v} = jsl_stages["{col}"]', [("inputCols", [text] if cls == "RegexMatcherInternalModel" else [text, token]), ("outputCol", out)])], [v], cls
        if kind in PT.RULES:
            return [_chain(f"{v} = {get}", [("inputCols", [text] if cls == "RegexMatcherInternalModel" else [text, token]), ("outputCol", out)])], [v], cls
        if kind == "multitask":
            return [_chain(f"{v} = {get}", [("inputCols", [text]), ("outputCol", out), ("entities", [f"{x['label']}::{x['description']}" if x.get("description") else x["label"] for x in zs]),
                                            ("entityThreshold", float(th))])], [v], cls
        if kind == "flashbert":
            return [_chain(f"{v} = {get}", [("inputCols", [text]), ("outputCol", out)])], [v], cls
    tags, c, blocks, used = f"{out}_tags", names(f"{v}_converter"), [], []
    if kind == "ner":
        if (text, token) not in emb:                         # once per pair of columns: every clinical NER model reads the same vectors
            e = names("word_embeddings")
            col, k = "embeddings", 2
            while col in taken:                              # a column of the list, or of other embeddings
                col, k = f"embeddings_{k}", k + 1
            taken.add(col)
            emb[(text, token)] = (e, col)
            blocks.append(_chain(f'{e} = WordEmbeddingsModel.pretrained("embeddings_clinical", "en", "clinical/models")', [("inputCols", [text, token]), ("outputCol", emb[(text, token)][1])]))
            used.append(e)
        blocks.append(_chain(f"{v} = {get}", [("inputCols", [text, token, emb[(text, token)][1]]), ("outputCol", tags)]))
    elif kind == "bert_ner":
        blocks.append(_chain(f"{v} = {get}", [("inputCols", [token, text]), ("outputCol", tags)]))
    else:
        blocks.append(_chain(f"{v} = {get}", [("inputCols", [text, token]), ("outputCol", tags), ("labels", [x["label"] for x in zs]), ("predictionThreshold", float(th))]))
    blocks.append(_chain(f"{c} = NerConverterInternal()", [("inputCols", [text, token, tags]), ("outputCol", out), *conv]))
    return blocks, [*used, v, c], cls


def _title(T: dict, s: dict) -> str:
    t = T[s["type"]]
    return s["model"]["ref"] if s.get("model") else (s.get("args") or {}).get(t.get("name_by") or "") or t.get("title") or s["type"]


def cells(cfg: dict, p: dict, jsl: str) -> list[tuple[str, str, bool]]:
    """[(markdown | code, source, run it here)]"""
    from .pipenb import _bert_function
    M, K, name, names, emb, sources = "markdown", "code", p["name"], _Names(), {}, {}
    T = REG.spec(PL.STEP)["annotators"]
    ms = [(s, model_of(p, s)) for s in p["stages"]]
    bert = next((m for _, m in ms if m and m.get("bert")), None)
    own = [s["model"]["ref"] for s, m in ms if m and ((m.get("rules") or {}).get("model") or (m.get("path") and not m.get("bert") and ner_meta(m).get("type") != "hub"))]
    heavy = any(s["type"] in ("WordEmbeddingsModel", "MedicalNerModel") for s in p["stages"]) or any(m and not m.get("rules") and not m.get("bert") and (PT.type_of(m.get("pretrained") or "") or ("",))[0] not in ("hub_regex", "hub_rules") for _, m in ms)
    need = ([f"`modernbert` (the ModernBERT model `{bert['name']}`)"] if bert else []) + [f"`models/{r}`" for r in own]
    title = lambda s: _title(T, s)                           # noqa: E731
    rows = "\n".join(f"| {i} | {title(s)} | {', '.join(f'`{c}`' for c in _inputs(s)) or '`text`'} | `{s['out']}` |" for i, s in enumerate(p["stages"], 1))
    out = [(M, f"# {name}: how it is built\n\n" + (f"{p['description']}\n\n" if p["description"] else "")
            + "Every annotator of the pipeline, in order, with its parameters, its rules or its model. The notebook fits the pipeline, runs it on the example text and saves it.\n\n"
            f"| # | stage | inputs | output |\n|---|---|---|---|\n{rows}\n\nMade with Spark NLP for Healthcare {jsl}. You need a licence file"
            + (f", and next to this notebook {' and '.join(need)}: in the download *Notebook + models*." if need else ". Models of the JSL Models Hub are downloaded by name.") , False),
           (M, "## Setup", False), (K, LICENCE, False),
           (K, INSTALL + ('\n# ModernBERT runs in Python, beside Spark\n! pip install -q torch "transformers>=4.48" cloudpickle pyarrow' if bert else ""), False),
           (K, "import json\nimport os\nimport sys\n\nimport sparknlp\nimport sparknlp_jsl\nfrom pyspark.ml import Pipeline, PipelineModel\nfrom pyspark.sql import functions as F\n"
               'from sparknlp.annotator import *\nfrom sparknlp.base import *\nfrom sparknlp_jsl.annotator import *\n\nos.makedirs("configs", exist_ok=True)   # the rule files', True),
           (M, "## Spark session", False),
           (K, ('os.environ["PYSPARK_PYTHON"] = sys.executable   # Spark\'s Python workers run ModernBERT: the same Python as here\n\n' if bert else "")
               + f'params = {{"spark.driver.memory": "{"16G" if heavy else "4G"}", "spark.kryoserializer.buffer.max": "2000M", "spark.driver.maxResultSize": "2000M"}}\n\n'
               'spark = sparknlp_jsl.start(license_keys["SECRET"], params=params)\nspark.sparkContext.setLogLevel("ERROR")', False), (K, VERSIONS, True)]
    order, deid, taken = [], {}, {s["out"] for s in p["stages"]}
    for i, (s, m) in enumerate(ms, 1):
        h, ins, a = f"## {i} · {title(s)}", _inputs(s), {k: v for k, v in (s.get("args") or {}).items() if k not in NOT_SET}
        arrow = f"{', '.join(f'`{c}`' for c in ins) or '`text`'} → `{s['out']}`"
        if m and m.get("rules"):                             # a rule-based model of the app
            rs, v = m["rules"], names(s["model"]["ref"])
            approach, fitted = CLASS[rs["type"]]
            labs = ", ".join(f"`{x}`" for x in dict.fromkeys(rs.get("labels") or [rs["label"]]))
            text, token = s["in"]["text"], s["in"].get("token")
            if rs.get("model"):
                out += [(M, f"{h}\n\n`{fitted}`, an uploaded model · {arrow}", False),
                        (K, _chain(f'{v} = {fitted}.load(os.path.abspath("models/{s["model"]["ref"]}/model"))', [("inputCols", [text] if rs["type"] == "regex" else [text, token]), ("outputCol", s["out"])]), True)]
            else:
                files, code = _definition(rs, v, text, token, s["out"], f"configs/{s['model']['ref']}_")
                out += [(M, f"{h}\n\n`{approach}` · {arrow} · label{'s' if ',' in labs else ''} {labs}", False), (K, files, True), (K, code, True)]
            order.append(v)
            sources[s["out"]] = [s["out"]]
        elif m and m.get("bert"):
            v = names("modernbert")
            threads = int(C.threads(cfg, "spark_python_workers") or 1)
            out += [(M, f"{h}\n\nModernBERT, run by an `AnnotationConverter`: a Python function that gets the text pieces and returns chunks · {arrow}. The folder `modernbert` holds the model and `predict_phi.py`.", False),
                    (K, _bert_function(), True),
                    (K, f'BERT_PATH = os.path.abspath("modernbert")\n\n{v} = AnnotationConverter(f=make_phi_ner_fn(BERT_PATH, BERT_PATH, min_conf={m["min_conf"]!r}, threads={threads})) \\\n'
                        f'    .setInputCol("{s["in"]["text"]}") \\\n    .setOutputCol("{s["out"]}") \\\n    .setOutputAnnotatorType("chunk")', True)]
            order.append(v)
            sources[s["out"]] = ["modernbert", s["out"]]
        elif m:
            blocks, used, what = _ner(cfg, s, m, names, emb, taken)
            out += [(M, f"{h}\n\n`{what}`{' of the JSL Models Hub' if m.get('pretrained') else ''} · {arrow}" if what[0].isupper() and " " not in what else f"{h}\n\n{what} · {arrow}", False),
                    (K, "\n\n".join(blocks), True)]
            order += used
            sources[s["out"]] = [s["out"]]
        else:
            typ = s["type"]
            v = names(f"{SNAKE.get(typ, typ)}_{(s['args'].get('mode') or 'mask')}" if typ == "LightDeIdentification" else s["args"]["model"] if typ == "MedicalNerModel" else f"{s['in']['tags']}_converter" if typ == "NerConverterInternal" else SNAKE.get(typ, typ))
            cls, head, first = typ, None, {}
            if typ == "SentenceDetector":
                cls = s["args"].get("detector") or "SentenceDetectorDLModel"
                if cls == "SentenceDetectorDLModel":
                    hub = s["args"].get("model") or "sentence_detector_dl_healthcare"
                    head = f'{v} = {cls}.pretrained("{hub}", "en"' + (', "clinical/models")' if "healthcare" in hub else ")")
            elif typ in ("WordEmbeddingsModel", "MedicalNerModel"):
                head = f'{v} = {cls}.pretrained("{s["args"]["model"]}", "{s["args"].get("lang") or "en"}", "clinical/models")'
            elif typ == "NerConverterInternal":
                sources[s["out"]] = [s["out"]]
            elif typ == "InternalDocumentSplitter":
                first = {"enableSentenceIncrement": True}
                if a["splitMode"] == "recursive":
                    first.update(splitPatterns=[rf"\s+|(?<=\G.{{{a['chunkSize']}}})"], patternsAreRegex=True)
            elif typ == "ChunkMergeModel":
                src, how = list(dict.fromkeys(x for c in ins for x in sources[c])), s["args"]["priority"]
                first = {"mergeOverlapping": True, "resetSentenceIndices": True, **(
                    {"orderingFeatures": ["ChunkConfidence", "ChunkBegin"], "selectionStrategy": "Sequential"} if how == "confidence" else
                    {"orderingFeatures": ["ChunkPrecedence", "ChunkBegin"], "chunkPrecedence": "ner_source", "chunkPrecedenceValuePrioritization": src,
                     "selectionStrategy": "DiverseLonger" if how == "longer" else "Sequential"})}
                sources[s["out"]] = src
            elif typ == "LightDeIdentification":
                deid.setdefault(a.get("mode") or "mask", s["out"])
            cols = [("inputCol", "text")] if typ == "DocumentAssembler" else [("inputCols", ins)]
            out += [(M, f"{h}\n\n`{cls}` · {arrow}", False), (K, _chain(head or f"{v} = {cls}()", [*cols, ("outputCol", s["out"]), *{**first, **a}.items()]), True)]
            order.append(v)
    show = "\n".join(f'print("\\n{"Masked" if k == "mask" else "Obfuscated"}\\n" + "-" * 30)\nprint(row["{c}"][0].result)' for k, c in deid.items())
    out += [(M, "## The pipeline", False),
            (K, "pipeline = Pipeline(stages=[\n" + "".join(f"    {v},\n" for v in order) + '])\n\nempty_data = spark.createDataFrame(spark.sparkContext.parallelize([("",)], 1), ["text"])\nmodel = pipeline.fit(empty_data)\nprint(len(model.stages), "stages")', True),
            (M, "## Try it on the example text", False), (K, f'text = {_block(p["text"])}\n\ndata = spark.createDataFrame(spark.sparkContext.parallelize([(text,)], 1), ["text"])\nresult = model.transform(data).cache()', True),
            (K, '''result.select(F.explode("ner_chunk").alias("c")) \\
    .select(F.col("c.result").alias("chunk"), F.col("c.metadata")["entity"].alias("label"), F.col("c.begin").alias("begin"),
            F.col("c.end").alias("end"), F.col("c.metadata")["ner_source"].alias("found_by")) \\
    .show(200, truncate=False)''', True)]
    if deid:
        out.append((K, "row = result.collect()[0]\n" + show, True))
    out += [(M, "## Save the pipeline", False), (K, f'model.write().overwrite().save(os.path.abspath("{name}_pipeline"))\nprint("saved {name}_pipeline")', True)]
    return out


# ---------------------------------------------------------------- files

def model_files(cfg: dict, p: dict) -> list[tuple[str, Path | str]]:
    """what the notebook needs beside it: [(path, a file or a text)]: the ModernBERT model, models trained or uploaded here, the rule files"""
    from .pipenb import PREDICT
    out = []
    for s in p["stages"]:
        m = model_of(p, s)
        if not m:
            continue
        ref, rs = s["model"]["ref"], m.get("rules")
        folder = None
        if m.get("bert"):
            out += [(f"modernbert/{f.relative_to(m['path'])}", f) for f in sorted(Path(m["path"]).rglob("*")) if f.is_file()] + [("modernbert/predict_phi.py", PREDICT)]
        elif rs and rs.get("model"):
            folder = Path(rs["model"])
        elif rs:
            end, text = config_file(rs)
            out.append((f"configs/{ref}_{end}", text))
            if rs.get("dictionary"):
                out.append((f"configs/{ref}_dictionary.csv", rs["dictionary"]["content"]))
        elif not m.get("pretrained") and ner_meta(m).get("type") != "hub":
            folder = Path(m["path"]) / "model"
        if folder:
            out += [(f"models/{ref}/model/{f.relative_to(folder)}", f) for f in sorted(folder.rglob("*")) if f.is_file()]
    return out


def _size(d: Path | None) -> int | None:
    return sum(f.stat().st_size for f in d.rglob("*") if f.is_file()) if d and d.is_dir() else None


def model_folder(cfg: dict, s: dict, m: dict) -> Path | None:
    """the files of a stage's model on this machine, if they are there"""
    rs = m.get("rules")
    d = Path(rs["model"]) if rs and rs.get("model") else RU.rules_dir() / s["model"]["ref"] / "model" if rs else hub_folder(cfg, m["pretrained"]) if m.get("pretrained") else Path(m["path"])
    if rs and not rs.get("model") and RU.state(RU.rules_dir() / s["model"]["ref"], rs) != "built":
        return None                                          # never built, or its rules changed since
    return d if d and d.is_dir() else None


def table(cfg: dict, name: str) -> list[dict]:
    """every stage: annotator, inputs, output, settings, and what can be downloaded for it"""
    p, out = params(cfg, name), []
    T = REG.spec(PL.STEP)["annotators"]
    for i, s in enumerate(p["stages"], 1):
        m, a = model_of(p, s), s.get("args") or {}
        row = {"n": i, "title": _title(T, s), "inputs": _inputs(s) or ["text"], "output": s["out"], "kind": (s.get("model") or {}).get("kind"),
               "settings": " · ".join(f"{k} {v if isinstance(v, str) else json.dumps(v)}" for k, v in a.items()), "config": None, "size": None, "note": ""}
        if not m:
            row["annotator"] = a.get("detector") or s["type"]
            if a.get("model"):
                row["size"], row["note"], row["kind"] = _size(hub_folder(cfg, a["model"])), f"Models Hub: {a['model']}", "pretrained"
        elif m.get("rules"):
            rs = m["rules"]
            row["annotator"] = CLASS[rs["type"]][1 if rs.get("model") else 0]
            c = config_file(rs)
            if c:
                row["config"] = {"file": f"{s['model']['ref']}_{c[0]}", "text": c[1][:200000]}
            row["settings"] = " · ".join(f"{k} {bool(v)}" for k, v in {**({"caseSensitive": rs["case_sensitive"]} if "case_sensitive" in rs else {}), **(rs.get("options") or {})}.items())
            row["size"] = _size(model_folder(cfg, s, m))
            row["note"] = "" if row["size"] else "not built with its present rules"
        else:
            hub = m.get("pretrained")
            row["annotator"] = "AnnotationConverter (ModernBERT)" if m.get("bert") else hub_class(cfg, hub) if hub else ner_meta(m).get("title") or "NER model"
            row["size"] = _size(model_folder(cfg, s, m))
            row["settings"] = " · ".join(filter(None, [f"min confidence {m['min_conf']}" if m.get("bert") else "", *(f"{k} {v if isinstance(v, str) else json.dumps(v)}" for k, v in (m.get("converter") or {}).items()),
                                                       f"labels {', '.join(x['label'] for x in m['zs_labels'])} · threshold {m.get('zs_threshold')}" if m.get("zs_labels") else ""]))
            row["note"] = f"Models Hub: {hub}" if hub else ""
        out.append(row)
    return out
