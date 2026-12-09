"""Teacher pipeline job: a de-id base pipeline (JSL pretrained, or a saved pipeline) + (optional) a trained ModernBERT
PHI NER model as its NER stage; saved to models/pipelines/<output> and tested on an example note.

With a model (as notebooks 02.3 / 04.3 / 04.5):
  replace          the base's NER block (stages 4 .. its NER merger: embeddings, NER models, converters, zero-shot) is
                   replaced by ModernBERT + a copy of the merger that reads only ModernBERT   (04.3 / 04.5 bert_pipeline)
  keep_zero_shot   the same, but the base's zero-shot NER stage stays; the merger reads ModernBERT first, then zero-shot,
                   so on the same span ModernBERT wins                                         (02.3)
Stages 0-3 (document, splitter, tokenizers) and every rule stage after the merger stay as they are. The ModernBERT stage
runs vendor/predict_phi.py in Spark's Python workers; torch threads per worker = config threads.spark_python_workers.

NER models (params ner, steps/nermodel.py): yours (models/ner/<name>, Train Spark NER) or pretrained ones of the JSL Models
Hub (zero-shot models find zs_labels above zs_threshold); their stages go before the NER merger (deid_merged_ner_chunk), which also reads their chunks.

Rule stages (params rules, from server/rules.py): each rule set becomes a fitted RegexMatcherInternal /
ContextualParser / TextMatcherInternal stage placed before the pipeline's rule merger (deid_merged_ner_rulebased, or
deid_merged_parse1), whose inputs get its column; so its chunks are merged with the other rule chunks (the longer one
wins) and then with the NER chunks, as the base's own rule stages. Each rule set's annotator file and fitted model are
also saved to models/rule_based/<name>/ (rules.txt | config.json | phrases.csv, and model/), next to its rules.yaml.

params: base {kind: jsl | saved, name, path}, model {name, path} | None, mode, min_conf, output,
        ner [{name, path | pretrained}], zs_labels [{label, description}], zs_threshold,
        rules [{name, label, type: regex | contextual | phrases, rules | config + options | phrases + case_sensitive}]
"""
from __future__ import annotations

import json
import re
import time

from steps.common import EXAMPLE_NOTE, VENDOR, C, load_job, rule_approach, save_json, start_spark

job, P, cfg = load_job()
out = C.place(cfg, "pipeline", P["output"])                  # models/pipelines/<name>
b = P["base"] if isinstance(P["base"], dict) else {"kind": "jsl", "name": cfg["models"]["base_pipelines"][P["base"]]}
model = P.get("model")

spark = start_spark(cfg)
from pyspark.ml import PipelineModel  # noqa: E402
from sparknlp.pretrained import PretrainedPipeline  # noqa: E402
from sparknlp_jsl.annotator import AnnotationConverter  # noqa: E402

t0 = time.time()
base = PretrainedPipeline(b["name"], "en", "clinical/models").model if b["kind"] == "jsl" else PipelineModel.load(str(b["path"]))
stages = list(base.stages)
print(f"loaded {b['name']}: {len(stages)} stages ({time.time() - t0:.0f} s)", flush=True)


def make_phi_ner_fn(model_dir, utils_dir=VENDOR, max_len=512, batch_size=16, min_conf=0.0, threads=None, quantize=False):
    """AnnotationConverter function (04.5 cell 11): document annotations -> ModernBERT PHI chunks. Spark runs it in its
    Python workers; the model is loaded there on first use and kept on the predict_phi module (once per worker)."""
    model_dir, utils_dir = str(model_dir), str(utils_dir)

    def phi_ner(annotations):
        import sys
        sys.path[:] = [p for p in sys.path if not p.endswith(".jar")]
        import torch
        if utils_dir not in sys.path:
            sys.path.insert(0, utils_dir)
        import predict_phi
        from sparknlp.annotation import Annotation
        if threads:
            torch.set_num_threads(threads)
        taggers = predict_phi.__dict__.setdefault("_SPARK_TAGGERS", {})
        key = (model_dir, quantize)
        if key not in taggers:
            taggers.clear()
            import transformers
            transformers.utils.logging.disable_progress_bar()
            tagger = predict_phi.PhiTagger(model_dir, max_len=max_len, batch_size=batch_size)
            if quantize:
                tagger.m = torch.ao.quantization.quantize_dynamic(tagger.m, {torch.nn.Linear}, dtype=torch.qint8)
            taggers[key] = tagger
        chunks = []
        for doc in annotations:
            for sp in taggers[key].predict(doc.result):
                if sp["conf"] >= min_conf:
                    chunks.append(Annotation(
                        "chunk", doc.begin + sp["start"], doc.begin + sp["end"] - 1, sp["text"],
                        {"entity": sp["label"], "confidence": str(sp["conf"]), "chunk": str(len(chunks)),
                         "sentence": doc.metadata.get("sentence", "0"), "ner_source": "modernbert"}, []))
        return chunks
    return phi_ner


def out_col(st):
    return st.getOutputCol() if st.hasParam("outputCol") else None


if model:
    head = [out_col(st) for st in stages[:4]]
    if head != ["document", "splitter", "token", "token_doc"]:
        raise SystemExit(f"unexpected base: stages 0-3 make {head}, not document / splitter / token / token_doc")
    merger_i = next((i for i, st in enumerate(stages) if out_col(st) == "deid_merged_ner_chunk"), None)
    if merger_i is None:
        raise SystemExit("the base has no NER merger (a stage making deid_merged_ner_chunk): cannot place ModernBERT")
    block = stages[4:merger_i]
    keep = [st for st in block if "ZeroShot" in type(st).__name__ or "zero_shot" in (out_col(st) or "")] \
        if P.get("mode") == "keep_zero_shot" else []
    for st in keep:
        ins = st.getInputCols() if st.hasParam("inputCols") else [st.getInputCol()]
        if not set(ins) <= set(head):
            raise SystemExit(f"zero-shot stage {type(st).__name__} reads {ins}: not only stages 0-3, so it cannot be kept")
    if P.get("mode") == "keep_zero_shot" and not keep:
        print("no zero-shot stage in the base's NER block: same as replace", flush=True)
    threads = int(C.threads(cfg, "spark_python_workers") or 1)
    bert = (AnnotationConverter(f=make_phi_ner_fn(model["path"], min_conf=float(P.get("min_conf") or 0.0), threads=threads))
            .setInputCol("splitter").setOutputCol("ner_deid_modernbert").setOutputAnnotatorType("chunk"))
    merger = stages[merger_i].copy().setInputCols(["ner_deid_modernbert"] + [out_col(st) for st in keep])
    if keep:
        merger = merger.setOrderingFeatures(["ChunkBegin"])     # on the same span the first column (ModernBERT) wins
    print("NER block replaced:\n" + "\n".join(f"  {4 + i:>2} {type(st).__name__:<32} -> {out_col(st)}"
                                              + ("   (kept)" if st in keep else "") for i, st in enumerate(block)), flush=True)
    print(f"ModernBERT stage: {model['name']} ({model['path']}), torch threads per worker {threads}", flush=True)
    pm = PipelineModel(stages=stages[:4] + keep + [bert, merger] + stages[merger_i + 1:])
else:
    pm = base


def add_ner_models(pm, models):
    """NER models (models/ner/<name>, or pretrained ones by their Models Hub name; steps/nermodel.py) -> their stages right before the NER merger, which reads their
    chunk column too (last: on the same span the base's NER, or ModernBERT, wins)"""
    from steps import nermodel as NM
    stages = list(pm.stages)
    cols = [out_col(st) for st in stages]
    mi = next((i for i, c in enumerate(cols) if c == "deid_merged_ner_chunk"), None)
    if mi is None:
        raise SystemExit("Error: the pipeline has no NER merger (a stage making deid_merged_ner_chunk): cannot add NER models")
    new = []
    for m in models:
        frag, meta = NM.from_pretrained(spark, m["name"], m["pretrained"], P.get("zs_labels") or [], P.get("zs_threshold", 0.5)) \
            if m.get("pretrained") else NM.load(m["path"])
        need = [c for c in meta["reads"] if c not in cols[:mi]]
        if need:
            raise SystemExit(f"Error: NER model {m['name']} reads {', '.join(need)}: the pipeline has no such column before its NER merger")
        fcols = [out_col(st) for st in frag.stages]
        if set(fcols) & set(cols):
            raise SystemExit(f"Error: NER model {m['name']}: the pipeline already has its columns (built with it before?)")
        stages[mi:mi], cols[mi:mi] = list(frag.stages), fcols
        mi += len(frag.stages)
        new.append(meta["chunk_col"])
        print(f"NER model {m['name']} ({meta.get('title') or meta.get('type')}: {', '.join(meta.get('labels') or [])}) -> {meta['chunk_col']}", flush=True)
    merger = stages[mi].copy().setInputCols(list(stages[mi].getInputCols()) + new)
    stages[mi] = merger
    print(f"NER merger reads them too ({', '.join(merger.getInputCols())})", flush=True)
    return PipelineModel(stages=stages), new


def add_rule_stages(pm, rule_sets):
    """each rule set -> a fitted rule stage before the rule merger; the merger also reads its column"""
    from pyspark.ml import Pipeline
    stages = list(pm.stages)
    cols = [out_col(st) for st in stages]
    mi = next((i for i, c in enumerate(cols) if c in ("deid_merged_ner_rulebased", "deid_merged_parse1")), None)
    if mi is None:
        raise SystemExit("the pipeline has no rule merger (a stage making deid_merged_ner_rulebased or deid_merged_parse1): "
                         "cannot add rule stages")
    tok = "token_doc" if "token_doc" in cols else "token"           # the token column over the whole note, as the base's
    tok_st = stages[cols.index(tok)]                                 # own ContextualParsers read it
    tok_in = (tok_st.getInputCols() if tok_st.hasParam("inputCols") else [tok_st.getInputCol()])[0]
    approaches, new, dirs = [], [], []
    for rs in rule_sets:
        col = "entity_rules_" + re.sub(r"[^A-Za-z0-9_]", "_", rs["name"])
        if col in cols or col in new:
            raise SystemExit(f"rule set {rs['name']}: the pipeline already has a column {col} (built with it before?)")
        a, rdir = rule_approach(cfg, rs, col, "document", tok_in, tok)
        approaches.append(a)
        new.append(col)
        dirs.append(rdir)
    k = max(cols.index(c) for c in {"document", tok_in, tok}) + 1    # fit behind the base's own document / token stages
    fitted = Pipeline(stages=stages[:k] + approaches).fit(spark.createDataFrame([[""]]).toDF("text")).stages[k:]
    for st, rdir, rs in zip(fitted, dirs, rule_sets):                # to load it in a notebook: <Class>Model.load(path)
        if rs.get("model"):                                          # an uploaded model is already there
            continue
        st.write().overwrite().save(str(rdir / "model"))
        print(f"saved {type(st).__name__} -> {rdir / 'model'}", flush=True)
    merger = stages[mi].copy().setInputCols(list(stages[mi].getInputCols()) + new)
    print(f"rule merger {cols[mi]} reads them too ({len(merger.getInputCols())} rule columns)", flush=True)
    return PipelineModel(stages=stages[:mi] + list(fitted) + [merger] + stages[mi + 1:]), new


ner_cols = []
if P.get("ner"):
    pm, ner_cols = add_ner_models(pm, P["ner"])
rule_cols = []
if P.get("rules"):
    pm, rule_cols = add_rule_stages(pm, P["rules"])
pm.write().overwrite().save(str(out))
print(f"saved -> {out}", flush=True)

EXAMPLE = EXAMPLE_NOTE
t0 = time.time()
cols = ["ner_chunk", "masked"] + (["ner_deid_modernbert"] if model else []) + ner_cols + rule_cols
res = pm.transform(spark.createDataFrame([[EXAMPLE]]).toDF("text")).select(*cols).collect()[0]
chunks = [{"chunk": c.result, "entity": c.metadata.get("entity"), "begin": c.begin, "end": c.end,
           "source": c.metadata.get("ner_source", "")} for c in res.ner_chunk]
n_bert = len(res.ner_deid_modernbert) if model else 0
by_rules = {c: [{"chunk": a.result, "entity": a.metadata.get("entity") or a.metadata.get("field"), "begin": a.begin, "end": a.end}
                for a in res[c]]
            for c in ner_cols + rule_cols}
save_json(job / "example.json", {"text": EXAMPLE, "masked": " ".join(m.result for m in res.masked), "chunks": chunks,
                                 "modernbert_chunks": n_bert, "rule_chunks": by_rules})
print(f"example note ({time.time() - t0:.0f} s): {len(chunks)} chunks" + (f", ModernBERT found {n_bert}" if model else "")
      + "\n" + "\n".join(f"  {c['entity']:14s} {c['chunk']}" for c in chunks), flush=True)
for c, found in by_rules.items():
    print(f"{'NER model' if c in ner_cols else 'rule stage'} {c}: {len(found)} chunk(s) on the example: " + ", ".join(f"{a['entity']} {a['chunk']}" for a in found), flush=True)
print("\nmasked:", " ".join(m.result for m in res.masked))
try:                                                     # keep what the app knows about it (info panels)
    from server import datainfo as _DI
    _DI.info(cfg, "pipeline", out)
except Exception as _e:                                   # noqa: BLE001
    print("info:", _e, flush=True)
print(f"\n[build_pipeline] {len(pm.stages)} stages · {b['name']}" + (f" + ModernBERT {model['name']} ({P.get('mode') or 'replace'})" if model else "")
      + (f" + NER {', '.join(m['name'] for m in P['ner'])}" if P.get("ner") else "")
      + (f" + rules {', '.join(r['name'] for r in P['rules'])}" if P.get("rules") else "")
      + f" · example {len(chunks)} chunks\n\nDONE", flush=True)
