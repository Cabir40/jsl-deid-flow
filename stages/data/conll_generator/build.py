"""Prepare a CoNLL Generator job from a library export or a local JSON file."""
from pathlib import Path

from steps.alab_conll import SELECTIONS, TOKEN_PATTERNS


def local_export(value: str) -> dict:
    try:
        path = Path(value.strip()).expanduser()
        if not path.is_absolute() or path.suffix.lower() != ".json":
            raise ValueError("Enter an absolute path to a .json file on the app server.")
        if not path.is_file():
            raise ValueError("JSON file not found on the app server. Check the path and permissions.")
        with path.open("rb"):
            pass
    except (OSError, RuntimeError) as exc:
        raise ValueError("Cannot read the JSON file on the app server.") from exc
    return {"kind": "alab", "ref": path.stem, "path": str(path)}


def build(cfg: dict, inputs: dict, params: dict, out: str, spec: dict) -> tuple[dict, str]:
    artifact = inputs["export"][0]
    path = artifact.get("path")
    if artifact.get("kind") != "alab" or not path or not Path(path).is_file():
        raise ValueError("choose an existing Annotation Lab JSON export")
    selection = params.get("selection") or "prefer_gold"
    sentences = params.get("sentences") or "lines"
    if selection not in SELECTIONS or sentences not in ("lines", "document"):
        raise ValueError("invalid completion selection or sentence mode")
    pos = params.get("pos") or "clinical"
    if pos not in ("clinical", "none"):
        raise ValueError("invalid POS mode")
    default_mode = ((cfg.get("defaults") or {}).get("conll_generator") or {}).get("slash_mode", "keep")
    slash_mode = params.get("slash_mode") or default_mode
    if slash_mode not in TOKEN_PATTERNS:
        raise ValueError("invalid slash mode")
    if not out:
        raise ValueError("save as: a name is needed")
    return {"path": path, "pos": pos, "slash_mode": slash_mode, "output": out, "selection": selection, "sentences": sentences,
            "excluded": str(params.get("excluded") or "").split(","),
            "replace": params.get("replace") == "replace"}, f"Generate CoNLL from {artifact['ref']}"
