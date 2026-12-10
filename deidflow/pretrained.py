"""Pretrained NER models of the JSL Models Hub, used as inputs (data kind pretrained): already trained, downloaded by name with
the licence on first use. Build Pipeline adds them to a pipeline (steps/nermodel.py from_pretrained). How a model is loaded
follows from its name."""
from __future__ import annotations

import re

# always in the app; more: Flow -> + Models Hub, Data & models -> + Add, or config.yaml models.pretrained
BUILT_IN = {"zeroshot_deid_medium": "zeroshot_ner_deid_subentity_merged_medium",
            "zeroshot_deid_large": "zeroshot_ner_deid_subentity_merged_large",
            "zeroshot_multitask_base": "zeroshot_multitask_base",
            "flashbert_deid": "flashbert_token_classifier_ner_deid_subentity_v4"}
TYPES = [("multitask", re.compile(r"^zeroshot_multitask"), "zero-shot multitask"),
         ("zero_shot", re.compile(r"^zeroshot_ner"), "zero-shot NER"),
         ("flashbert", re.compile(r"^flashbert_token_classifier_ner"), "FlashBERT"),
         ("bert_ner", re.compile(r"^bert_token_classifier_ner"), "BERT NER"),
         ("ner", re.compile(r"^ner_"), "clinical NER"),
         ("hub_regex", re.compile(r"^(email|url|ip|date)_matcher$"), "regex matcher"),        # ready rule models: the text alone
         ("hub_stage", re.compile(r"^clinical_deidentification_[a-z0-9_]+:[A-Za-z0-9_]+$"), "stage of a JSL pipeline"),   # <pipeline>:<its output column>
         ("hub_rules", re.compile(r"^[a-z0-9_]+_(matcher|parser)$"), "rule model")]            # contextual parsers, text matchers: + tokens
RULES = ("hub_regex", "hub_rules", "hub_stage")
REF_RE = re.compile(r"^[A-Za-z0-9_.:-]{3,200}$")


def type_of(name: str) -> tuple[str, str] | None:
    """a Models Hub name -> (type, its name in the app), None: not a kind of model the app can add to a pipeline"""
    return next(((t, label) for t, rx, label in TYPES if rx.match(name or "")), None)


def check(name: str) -> str:
    if not REF_RE.match(name or "") or not type_of(name):
        raise ValueError("a JSL Models Hub name: an NER model (it starts with ner_, zeroshot_ner, zeroshot_multitask, "
                         "flashbert_token_classifier_ner or bert_token_classifier_ner) or a rule model (it ends with _parser or _matcher)")
    return name


def needs_labels(name: str) -> bool:
    t = type_of(name)
    return bool(t and t[0] in ("zero_shot", "multitask"))


def parse_labels(text) -> list[dict]:
    """one per line: LABEL, LABEL: description or LABEL::description -> [{label, description}]"""
    from server import labels as LB
    out = []
    for line in str(text or "").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        name, _, desc = line.partition("::") if "::" in line else line.partition(":")
        name = name.strip()
        if not LB.LABEL_RE.match(name):
            raise ValueError(f"zero-shot labels: {name!r} is not a label name (letters, digits, _ . -)")
        if any(x["label"] == name for x in out):
            raise ValueError(f"zero-shot labels: {name} is listed twice")
        out.append({"label": name, "description": " ".join(desc.split())})
    if not out:
        raise ValueError("zero-shot labels: at least one, e.g. NAME: a person's name")
    return out


def zero_shot_params(hub: str, P: dict, spec: dict) -> dict:
    """the settings zs_labels, zs_threshold of a stage -> job params ({} for a model with its own labels)"""
    if not needs_labels(hub):
        return {}
    text = P.get("zs_labels")
    if text is None:                                     # a stage saved before this setting existed: the form's default
        text = next(f["default"] for f in spec["fields"] if f["key"] == "zs_labels")
    th = P.get("zs_threshold")
    try:
        th = float(0.5 if th in (None, "") else th)
    except (TypeError, ValueError):
        raise ValueError("zero-shot min confidence: a number, e.g. 0.5")
    if not 0 <= th <= 1:
        raise ValueError("zero-shot min confidence: between 0 and 1, e.g. 0.5")
    return {"zs_labels": parse_labels(text), "zs_threshold": th}
