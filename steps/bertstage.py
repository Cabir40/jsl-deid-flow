"""The ModernBERT PHI NER stage of a pipeline (Build Pipeline, Custom Pipeline): an AnnotationConverter that runs
vendor/predict_phi.py in Spark's Python workers. Its function is nested, so cloudpickle saves it inside the pipeline by value:
a saved pipeline needs the model folder and vendor/, not this module."""
from __future__ import annotations

from steps.common import VENDOR, C

COL = "ner_deid_modernbert"


def make_phi_ner_fn(model_dir, utils_dir=VENDOR, max_len=512, batch_size=16, min_conf=0.0, threads=None, quantize=False):
    """AnnotationConverter function: document annotations -> ModernBERT PHI chunks. Spark runs it in its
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


def bert_stage(cfg: dict, model: dict, min_conf: float, input_col: str = "splitter"):
    """a trained ModernBERT model {name, path} -> its stage: the text pieces -> chunks (column ner_deid_modernbert)"""
    from sparknlp_jsl.annotator import AnnotationConverter
    threads = int(C.threads(cfg, "spark_python_workers") or 1)
    print(f"ModernBERT stage: {model['name']} ({model['path']}), torch threads per worker {threads}", flush=True)
    return (AnnotationConverter(f=make_phi_ner_fn(model["path"], min_conf=float(min_conf or 0.0), threads=threads))
            .setInputCol(input_col).setOutputCol(COL).setOutputAnnotatorType("chunk"))
