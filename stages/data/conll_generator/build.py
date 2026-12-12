"""Prepare a CoNLL Generator job from a library export."""
from pathlib import Path

from steps.alab_conll import SELECTIONS


def build(cfg: dict, inputs: dict, params: dict, out: str, spec: dict) -> tuple[dict, str]:
    artifact = inputs["export"][0]
    path = artifact.get("path")
    if artifact.get("kind") != "alab" or not path or not Path(path).is_file():
        raise ValueError("choose an existing Annotation Lab JSON export")
    selection = params.get("selection") or "prefer_gold"
    sentences = params.get("sentences") or "lines"
    if selection not in SELECTIONS or sentences not in ("lines", "document"):
        raise ValueError("invalid completion selection or sentence mode")
    if not out:
        raise ValueError("save as: a name is needed")
    return {"path": path, "output": out, "selection": selection, "sentences": sentences,
            "excluded": str(params.get("excluded") or "").split(","),
            "replace": params.get("replace") == "replace"}, f"Generate CoNLL from {artifact['ref']}"
