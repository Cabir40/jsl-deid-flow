"""DecisionModel: a PHI Guard of the Models Hub -> the job's params"""
from __future__ import annotations


def build(cfg: dict, inputs: dict, P: dict, out: str, spec: dict) -> tuple[dict, str]:
    if not out:
        raise ValueError("name of the model box: a name is needed")
    model = P.get("model") or "phi_guard_3m_v0.7"
    if model not in next(f["options"] for f in spec["fields"] if f["key"] == "model"):
        raise ValueError(f"{model}: not a PHI Guard model for this stage")
    # v0.7 models answer several questions (setMode); v0.6 ones only "is any PHI left"
    mode = ("harmful" if P.get("mode") == "harmful" else "leak") if "v0.7" in model else None
    return {"hub": model, "mode": mode, "output": out}, f"DecisionModel {out} ({model}{f' · {mode}' if mode else ''})"
