"""Medical NER, Zero-shot NER, FlashBERT: a Models Hub NER model (+ the labels of a zero-shot one) -> the job's params"""
from __future__ import annotations

from deidflow import pretrained as PT

OF = {"medical_ner": ("ner", "bert_ner"), "zero_shot_ner": ("zero_shot", "multitask"), "flashbert": ("flashbert",)}


def build(cfg: dict, inputs: dict, P: dict, out: str, spec: dict) -> tuple[dict, str]:
    if not out:
        raise ValueError("name of the model box: a name is needed")
    hub = PT.check(str(P.get("model") or "").strip())
    if PT.type_of(hub)[0] not in OF[spec["key"]]:
        raise ValueError(f"{hub} is a {PT.type_of(hub)[1]} model: use {'it in Custom Pipeline or Build Pipeline' if PT.type_of(hub)[0] in PT.RULES else 'its own stage (Pretrained models)'}")
    sp = {"hub": hub, "output": out, **PT.zero_shot_params(hub, P, spec)}
    return sp, f"{spec['label']} {out} ({hub})"
