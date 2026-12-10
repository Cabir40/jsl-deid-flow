"""Custom Pipeline job: a de-id pipeline made from a list of stages (params stages, in this order), without a JSL pipeline as
its base; saved to models/pipelines/<output> and tested on an example note.

Each stage reads columns of the stages above it and makes one column:
  text      DocumentAssembler, SentenceDetectorDLModel / SentenceDetector, InternalDocumentSplitter, Tokenizer
  NER       WordEmbeddingsModel, MedicalNerModel, NerConverterInternal, each as its own stage
  models    ModernBERT (steps/bertstage.py), NER models, yours or pretrained (steps/nermodel.py), rule-based models (steps/common.py)
  chunks    ChunkMergeModel: merges chunk columns, drops and renames labels
  outputs   IOBTagger, LightDeIdentification
Next to the saved pipeline, custom.json: the labels of its ner_chunk, its rule-based models, its list of stages. The job's
report.csv: every annotator with its columns and settings.

params: output, example, stages [{type, in, out, model, args}], models {"kind:ref": {name, path | pretrained | rules, ...}}
        (stages/pipeline/custom_pipeline/build.py)
"""
from __future__ import annotations

import csv
import json
import time

from deidflow import pretrained as PT
from steps import bertstage
from steps import nermodel as NM
from steps.common import EXAMPLE_NOTE, C, load_job, rule_approach, save_json, start_spark

job, P, cfg = load_job()
out = C.place(cfg, "pipeline", P["output"])                  # models/pipelines/<name>
spark = start_spark(cfg)
import sparknlp.annotator as N  # noqa: E402
import sparknlp_jsl.annotator as A  # noqa: E402
from pyspark.ml import Estimator, Pipeline, PipelineModel  # noqa: E402
from sparknlp.base import DocumentAssembler  # noqa: E402

empty = spark.createDataFrame([[""]]).toDF("text")
stages, report = [], []                                      # the fitted stages; (annotator, reads, makes, settings) of each
text_stages = []                                             # document / token stages so far: what a Tokenizer or a rule is fitted behind
labels, sources = {}, {}                                     # chunk column -> its labels / the ner_source values of its chunks


NOT_SET = ("detector", "model", "lang", "priority")                  # settings of the list that are no parameters of the annotator


def setter(k):
    return "set" + k[0].upper() + k[1:]


def annotator_class(s):
    name = s["args"].get("detector", "SentenceDetectorDLModel") if s["type"] == "SentenceDetector" else s["type"]
    return DocumentAssembler if name == "DocumentAssembler" else getattr(A, name, None) or getattr(N, name)


for i, s in enumerate(P["stages"], 1):                       # a wrong parameter name: told before any model is loaded
    if not s.get("model"):
        wrong = [k for k in s["args"] if k not in NOT_SET and not hasattr(annotator_class(s), setter(k))]
        if wrong:
            raise SystemExit(f"Error: stage {i}: {annotator_class(s).__name__} has no parameter {', '.join(wrong)}")


# ---- one function per kind of stage: -> its fitted Spark stages
def fit(a):
    """an approach is fitted behind the text stages; a converter behind everything so far (it reads a model's tags)"""
    behind = stages if type(a).__name__ == "NerConverterInternal" else text_stages
    return Pipeline(stages=[*behind, a]).fit(empty).stages[-1] if isinstance(a, Estimator) else a


def columns(s):
    """the columns a stage reads, in the order of its inputs"""
    return [c for v in (s.get("in") or {}).values() for c in (v if isinstance(v, list) else [v]) if c]


def plain(s, a=None, ins=None, **args):
    """an annotator with its columns and parameters (setX(v) for each x: v)"""
    a, ins = a or annotator_class(s)(), ins or columns(s)
    a = (a.setInputCol("text") if s["type"] == "DocumentAssembler" else a.setInputCols(ins)).setOutputCol(s["out"])
    args = {**args, **{k: v for k, v in s["args"].items() if k not in NOT_SET}}
    for k, v in args.items():
        getattr(a, setter(k))(v)
    report.append((type(a).__name__, ", ".join(ins) or "text", s["out"], " · ".join(f"{k} {v if isinstance(v, str) else json.dumps(v)}" for k, v in args.items())))
    return [fit(a)]


def sentences(s):
    if annotator_class(s).__name__ != "SentenceDetectorDLModel":
        return plain(s)
    name = s["args"].get("model") or "sentence_detector_dl_healthcare"
    a = N.SentenceDetectorDLModel.pretrained(name, "en", *(["clinical/models"] if "healthcare" in name else []))
    if a is None:
        raise SystemExit(f"Error: {name}: the JSL Models Hub has no such SentenceDetectorDLModel (check the name)")
    return plain(s, a)


def hub(s):
    """a pretrained annotator by its Models Hub name: word embeddings, MedicalNerModel"""
    cls, name, lang = annotator_class(s), s["args"]["model"], s["args"].get("lang") or "en"
    a = cls.pretrained(name, lang, "clinical/models")
    if a is None:
        raise SystemExit(f"Error: {name} ({lang}): the JSL Models Hub has no such {cls.__name__} for this licence and version (check the name and the language)")
    if s["type"] == "MedicalNerModel":
        labels[s["out"]] = {str(c).split("-", 1)[1] for c in a.getClasses() if "-" in str(c)}
    st = plain(s, a)
    report[-1] = (*report[-1][:3], " · ".join(filter(None, [name, report[-1][3]])))
    return st


def converter(s):
    white, black, new = (s["args"].get(k) or () for k in ("whiteList", "blackList", "replaceLabels"))
    labels[s["out"]] = {dict(new).get(x, x) for x in labels.get(s["in"]["tags"], ()) if x not in black and (not white or x in white)}
    sources[s["out"]] = [s["out"]]
    found.append(s["out"])
    return plain(s)


def splitter(s):
    mode, n = s["args"]["splitMode"], s["args"].get("chunkSize")
    pat = {"splitPatterns": [rf"\s+|(?<=\G.{{{n}}})"], "patternsAreRegex": True} if mode == "recursive" else {}   # at spaces, or after n characters
    need = {"sentence": ["sentence"], "token": ["token"]}.get(mode, [])
    return plain(s, ins=[s["in"][k] for k in ["text", *need]], enableSentenceIncrement=True, **pat)


def merger(s):
    """who wins where chunks overlap (priority), by the order of the columns = the ner_source values of their chunks"""
    ins = columns(s)
    src = list(dict.fromkeys(x for c in ins for x in sources[c]))
    how = {"orderingFeatures": ["ChunkConfidence", "ChunkBegin"], "selectionStrategy": "Sequential"} if s["args"]["priority"] == "confidence" else \
        {"orderingFeatures": ["ChunkPrecedence", "ChunkBegin"], "chunkPrecedence": "ner_source", "chunkPrecedenceValuePrioritization": src,
         "selectionStrategy": "DiverseLonger" if s["args"]["priority"] == "longer" else "Sequential"}
    black, white, new = (s["args"].get(k) or () for k in ("blackList", "whiteList", "replaceDict"))
    labels[s["out"]] = {dict(new).get(x, x) for c in ins for x in labels[c] if x not in black and (not white or x in white)}
    sources[s["out"]] = src
    return plain(s, mergeOverlapping=True, resetSentenceIndices=True, **how)


def ner(s, m):
    text, token, col = s["in"]["text"], s["in"].get("token"), s["out"]
    if m.get("bert"):
        from server.labels import model_labels
        labels[col], sources[col] = set(model_labels(m["path"])), ["modernbert", col]
        report.append((f"ModernBERT {m['name']}", text, col, f"min confidence {m['min_conf']}"))
        return [bertstage.bert_stage(cfg, m, m["min_conf"], text).setOutputCol(col)]
    frag, meta = NM.from_pretrained(spark, m["name"], m["pretrained"], m.get("zs_labels") or [], m.get("zs_threshold", 0.5)) \
        if m.get("pretrained") else NM.load(m["path"])
    reads = {c for st in frag.stages for c in st.getInputCols()}
    new = {"splitter": text, "token": token, "token_doc": token, **({} if "splitter" in reads else {"document": text}), meta["chunk_col"]: col}
    for st in frag.stages:                                   # the app's NER models read splitter and token, or document: this list's columns
        st.setInputCols([new.get(c, c) for c in st.getInputCols()]).setOutputCol(new.get(st.getOutputCol(), st.getOutputCol()))
        report.append((type(st).__name__, ", ".join(st.getInputCols()), st.getOutputCol(), m.get("pretrained") or m["name"]))
    conv = m.get("converter") or {}
    if conv and type(frag.stages[-1]).__name__ != "NerConverterInternalModel":
        raise SystemExit(f"Error: {m['name']} has no NerConverterInternal: {', '.join(conv)} can't be set (use a ChunkMergeModel behind it)")
    for k, v in conv.items():
        getattr(frag.stages[-1], setter(k))(v)
    if conv:
        report[-1] = (*report[-1][:3], " · ".join([report[-1][3], *(f"{k} {v if isinstance(v, str) else json.dumps(v)}" for k, v in conv.items())]))
    white, black = conv.get("whiteList") or (), conv.get("blackList") or ()
    labels[col] = {x for x in meta.get("labels") or [] if x not in black and (not white or x in white)}
    sources[col] = list(dict.fromkeys([col, meta["chunk_col"]]))
    print(f"NER model {m['name']} ({meta.get('title') or meta.get('type')}: {', '.join(meta.get('labels') or [])}) -> {col}", flush=True)
    return list(frag.stages)


def rules(s, m):
    """a rule-based model: fitted here, and saved to models/rule_based/<name>/model (an uploaded one is used as it is)"""
    from server.rules import mark_built
    rs, text, token = m["rules"], s["in"]["text"], s["in"].get("token")
    a, rdir = rule_approach(cfg, rs, s["out"], text, text, token)
    st = fit(a)
    if not rs.get("model"):
        st.write().overwrite().save(str(rdir / "model"))
        mark_built(rdir, rs)
    labels[s["out"]], sources[s["out"]] = set(rs.get("labels") or [rs["label"]]), [s["out"]]
    report.append((type(st).__name__, ", ".join(st.getInputCols()), s["out"], m["name"]))
    return [st]


# ---- the stages, top to bottom
SPECIAL = {"SentenceDetector": sentences, "InternalDocumentSplitter": splitter, "ChunkMergeModel": merger, "WordEmbeddingsModel": hub, "MedicalNerModel": hub,
           "NerConverterInternal": converter}
TEXT = ("DocumentAssembler", "SentenceDetector", "InternalDocumentSplitter", "Tokenizer")
found = []                                                   # the models' chunk columns
for s in P["stages"]:
    if s.get("model"):
        m = P["models"][f"{s['model']['kind']}:{s['model']['ref']}"]
        new = (rules if m.get("rules") else ner)(s, m)       # ner: also the Models Hub's ready rule models
        found.append(s["out"])
    else:
        new = SPECIAL.get(s["type"], plain)(s)
    stages += new
    if s["type"] in TEXT:
        text_stages += new
print("\n".join(f"  {i:>2} {a:<34} {b} -> {c}" for i, (a, b, c, _) in enumerate(report, 1)), flush=True)

# ---- save
pm = PipelineModel(stages=stages)
pm.write().overwrite().save(str(out))
labs = sorted(labels["ner_chunk"])
save_json(out / "custom.json", {"labels": labs, "example": P.get("example") or "", "unknown": sum((PT.type_of(m.get("pretrained") or "") or ("",))[0] in PT.RULES for m in P["models"].values()), "rules": [m["name"] for m in P["models"].values() if m.get("rules")],
                                "stages": [{k: v for k, v in s.items() if k != "args"} for s in P["stages"]]})
with open(job / "report.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["#", "annotator", "inputs", "output", "settings"])
    w.writerows([i, *r] for i, r in enumerate(report, 1))
print(f"saved -> {out}\nlabels: {', '.join(labs)}", flush=True)

# ---- the example note
text = P.get("example") or EXAMPLE_NOTE
t0 = time.time()
deid = {s["args"]["mode"]: s["out"] for s in reversed(P["stages"]) if s["type"] == "LightDeIdentification"}   # the first of each mode
row = pm.transform(spark.createDataFrame([[text]]).toDF("text")).select(*dict.fromkeys(["ner_chunk", *deid.values(), *found])).collect()[0]
chunks = [{"chunk": c.result, "entity": c.metadata.get("entity"), "begin": c.begin, "end": c.end, "source": c.metadata.get("ner_source", "")}
          for c in row.ner_chunk]
by_stage = {c: [{"chunk": a.result, "entity": a.metadata.get("entity") or a.metadata.get("field"), "begin": a.begin, "end": a.end}
                for a in row[c]] for c in found}
said = {mode: " ".join(a.result for a in row[c]) for mode, c in deid.items()}
save_json(job / "example.json", {"text": text, "masked": said.get("mask") or NM.mask(text, chunks), "obfuscated": said.get("obfuscate"),
                                 "chunks": chunks, "rule_chunks": by_stage})
print(f"example note ({time.time() - t0:.0f} s): {len(chunks)} chunks\n" + "\n".join(f"  {str(c['entity']):14s} {c['chunk']}" for c in chunks), flush=True)
try:                                                         # keep what the app knows about it (info panels)
    from server import datainfo as _DI
    _DI.info(cfg, "pipeline", out)
except Exception as _e:                                      # noqa: BLE001
    print("info:", _e, flush=True)
print(f"\n[custom_pipeline] {len(stages)} stages · {len(found)} models · example {len(chunks)} chunks\n\nDONE", flush=True)
