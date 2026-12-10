"""NER models of the app (data kind ner): models/ner/<name>/

  model/      a Spark PipelineModel fragment: it reads a de-id pipeline's document / sentence / token columns (document,
              splitter, token) and ends in one chunk column, ner_<name>_chunk; its own columns all start with ner_<name>_
  meta.json   {type, title, labels, reads, chunk_col, facts}

Made by the Train Spark NER stage. A pretrained model of the JSL Models Hub becomes the same kind of fragment when a pipeline
is built (from_pretrained). Build Pipeline adds the fragment's stages before the pipeline's NER
merger and gives the merger its chunk column (stages/pipeline/build_pipeline/run.py add_ner_models)."""
from __future__ import annotations

import json
import re
from pathlib import Path

READS = ["document", "splitter", "token"]


def prefix(name: str) -> str:
    """the column prefix of an NER model: ner_<name> (letters, digits, _)"""
    return "ner_" + re.sub(r"[^A-Za-z0-9_]", "_", name)


def head():
    """document, sentences (splitter) and tokens, as a de-id pipeline's first stages make them: to fit a fragment and to
    try it on an example note"""
    from sparknlp.annotator import SentenceDetector, Tokenizer
    from sparknlp.base import DocumentAssembler
    return [DocumentAssembler().setInputCol("text").setOutputCol("document"),
            SentenceDetector().setInputCols(["document"]).setOutputCol("splitter"),
            Tokenizer().setInputCols(["splitter"]).setOutputCol("token")]


def save(out_dir: Path, fragment, meta: dict) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    fragment.write().overwrite().save(str(out_dir / "model"))
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=1))
    print(f"saved NER model -> {out_dir} (reads {', '.join(meta['reads'])} -> {meta['chunk_col']})", flush=True)


def load(path: Path):
    """-> (the fragment PipelineModel, meta)"""
    from pyspark.ml import PipelineModel
    path = Path(path)
    if not (path / "meta.json").exists():
        raise SystemExit(f"Error: {path} is not an NER model of the app (no meta.json)")
    meta = json.loads((path / "meta.json").read_text())
    if meta["type"] == "hub":                                # a Pretrained models stage: the model is in the Models Hub cache
        from pyspark.sql import SparkSession
        return from_pretrained(SparkSession.getActiveSession(), path.name, meta["hub"], meta["zs_labels"], meta["zs_threshold"])
    if meta["type"] == "spark_stage":                        # an uploaded NER stage alone (server/library.py wrap_ner)
        import sparknlp_jsl.annotator as A
        m = getattr(A, meta["class"]).load(str(path / "model"))
        fragment, meta["labels"] = trained(m, meta["kind"], meta["chunk_col"].removesuffix("_chunk"), path.name)
        return fragment, meta
    return PipelineModel.load(str(path / "model")), meta


def _fit(parts: list):
    from pyspark.ml import Pipeline
    from pyspark.sql import SparkSession
    df = SparkSession.getActiveSession().createDataFrame([[""]]).toDF("text")
    return Pipeline(stages=parts).fit(Pipeline(stages=head()).fit(df).transform(df))


def trained(m, kind: str, px: str, what: str):
    """a NER stage with its own labels (kind ner: MedicalNerModel + clinical embeddings, bert_ner: MedicalBertForTokenClassifier)
    -> (a fragment: [embeddings,] the stage, its converter; its labels)"""
    from sparknlp_jsl.annotator import NerConverterInternal
    tags = f"{px}_tags"
    conv = NerConverterInternal().setInputCols(["splitter", "token", tags]).setOutputCol(f"{px}_chunk")
    if kind == "bert_ner":
        parts = [m.setInputCols(["token", "splitter"]).setOutputCol(tags), conv]
    else:
        from sparknlp.annotator import WordEmbeddingsModel
        if m.getStorageRef() != "clinical":
            raise SystemExit(f"Error: {what} needs the word embeddings {m.getStorageRef()!r}: only models trained with embeddings_clinical can be added")
        emb = WordEmbeddingsModel.pretrained("embeddings_clinical", "en", "clinical/models") \
            .setInputCols(["splitter", "token"]).setOutputCol(f"{px}_embeddings")
        parts = [emb, m.setInputCols(["splitter", "token", f"{px}_embeddings"]).setOutputCol(tags), conv]
    return _fit(parts), sorted({str(c).split("-", 1)[1] for c in m.getClasses() if "-" in str(c)})


def stage_folder(cache: str | Path, ref: str) -> Path | None:
    """<pipeline>:<output column> -> that stage's folder in the Models Hub cache (None: the pipeline is not downloaded yet)"""
    pipe, _, col = ref.partition(":")
    for d in sorted(Path(cache).glob(f"{pipe}_en_*"), reverse=True):
        for st in (d / "stages").iterdir() if (d / "stages").is_dir() else []:
            f = next(iter(sorted((st / "metadata").glob("part-*"))), None)
            if f and json.loads(f.read_text().splitlines()[0])["paramMap"].get("outputCol") == col:
                return st
    return None


def from_pretrained(spark, name: str, hub: str, labels: list[dict], threshold: float):
    """a JSL Models Hub NER model (deidflow/pretrained.py: its type from its name) -> (a fragment, meta). Zero-shot models look
    for `labels` [{label, description}] (descriptions: multitask only) and drop chunks below `threshold`"""
    import sparknlp_jsl.annotator as A
    from deidflow import pretrained as PT
    kind, title = PT.type_of(hub)
    px, names, reads = prefix(name), [x["label"] for x in labels], ["splitter", "token"]

    def get(cls):
        m = cls.pretrained(hub, "en", "clinical/models")
        if m is None:
            raise SystemExit(f"Error: {hub}: the JSL Models Hub has no such model for this licence and version (check the name)")
        return m

    if kind in PT.RULES:                                     # a ready rule model: its class shows once it is loaded
        from pyspark.ml import PipelineModel
        if kind == "hub_stage":                              # only that stage is loaded, not the pipeline
            from server.rules import spark_class
            cache = spark.conf.get("spark.jsl.settings.pretrained.cache_folder", str(Path.home() / "cache_pretrained"))
            d = stage_folder(cache, hub)
            if not d:
                from sparknlp.pretrained import PretrainedPipeline
                PretrainedPipeline(hub.split(":")[0], "en", "clinical/models")    # downloads it
                d = stage_folder(cache, hub)
            if not d:
                raise SystemExit(f"Error: {hub.split(':')[0]} has no stage that makes {hub.split(':')[1]}")
            cls = spark_class(d)
            m = getattr(A, cls).load(str(d))
        else:
            m = get(A.ContextualParserModel if hub.endswith("_parser") else A.RegexMatcherInternalModel)
            cls = m._java_obj.getClass().getSimpleName()
            if type(m).__name__ != cls:
                m = get(getattr(A, cls))
        reads = ["document"] if cls == "RegexMatcherInternalModel" else ["document", "token_doc"]
        fragment = PipelineModel(stages=[m.setInputCols(reads).setOutputCol(f"{px}_chunk")])
        return fragment, {"type": kind, "title": f"pretrained {cls} {hub}", "labels": [], "reads": reads, "chunk_col": f"{px}_chunk"}
    if kind == "multitask":
        ents = [f"{x['label']}::{x['description']}" if x.get("description") else x["label"] for x in labels]
        reads = ["document"]
        fragment = _fit([get(A.PretrainedZeroShotMultiTask).setInputCols(reads).setOutputCol(f"{px}_chunk").setEntities(ents)
                         .setEntityThreshold(float(threshold))])
    elif kind == "flashbert":                                # the whole note -> chunks, in one stage
        if not hasattr(A, "MedicalFlashBertForTokenClassifier"):
            raise SystemExit("Error: FlashBERT needs Spark NLP for Healthcare 7.0.2 or newer: Config page -> licence and Update libraries")
        reads = ["document"]
        m = get(A.MedicalFlashBertForTokenClassifier).setInputCols(reads).setOutputCol(f"{px}_chunk")
        fragment, names = _fit([m]), sorted(map(str, m.getClasses()))
    elif kind == "zero_shot":
        fragment = _fit([get(A.PretrainedZeroShotNER).setInputCols(reads).setOutputCol(f"{px}_tags").setLabels(names)
                         .setPredictionThreshold(float(threshold)),
                         A.NerConverterInternal().setInputCols([*reads, f"{px}_tags"]).setOutputCol(f"{px}_chunk")])
    else:
        fragment, names = trained(get(A.MedicalNerModel if kind == "ner" else A.MedicalBertForTokenClassifier), kind, px, hub)
    return fragment, {"type": kind, "title": f"pretrained {title} {hub}", "labels": names, "reads": reads, "chunk_col": f"{px}_chunk"}


def chunks_of(row_col) -> list[dict]:
    return [{"chunk": a.result, "entity": a.metadata.get("entity"), "begin": a.begin, "end": a.end,
             "confidence": a.metadata.get("confidence")} for a in row_col]


def mask(text: str, chunks: list[dict]) -> str:
    out, pos = [], 0
    for c in sorted(chunks, key=lambda c: c["begin"]):
        if c["begin"] < pos:
            continue
        out += [text[pos:c["begin"]], f"<{c['entity']}>"]
        pos = c["end"] + 1
    return "".join(out + [text[pos:]])


def try_example(spark, fragment, meta: dict, text: str, job: Path) -> list[dict]:
    """the fragment on a note -> example.json (the job page shows it), its chunks"""
    from pyspark.ml import PipelineModel
    from steps.common import save_json
    df = spark.createDataFrame([[text]]).toDF("text")
    from pyspark.ml import Pipeline
    hd = Pipeline(stages=head()).fit(df)
    row = PipelineModel(stages=list(hd.stages) + list(fragment.stages)).transform(df).select(meta["chunk_col"]).collect()[0]
    chunks = chunks_of(row[0])
    save_json(job / "example.json", {"text": text, "masked": mask(text, chunks), "chunks": chunks})
    print(f"example note: {len(chunks)} chunks\n" + "\n".join(f"  {str(c['entity']):14s} {c['chunk']}" for c in chunks), flush=True)
    return chunks
