"""A rule set (models/rule_based/<name>/rules.yaml) -> the rule-based job's params. Shared by Contextual parser, Regex
matcher and Text matcher (stage.yaml rule_type: the rule set type each one builds) and the older Rule-based model."""
from __future__ import annotations


def build(cfg: dict, inputs: dict, P: dict, out: str, spec: dict) -> tuple[dict, str]:
    import stages as REG
    from server import rules as RU
    if not out:
        raise ValueError("rule set: pick one (models/rule_based/<name>/rules.yaml)")
    rs = RU.for_job([out])[0]
    want = spec.get("rule_type")                         # Contextual parser / Regex matcher / Text matcher: one type each
    if want and rs["type"] != want:
        other = next((s["label"] for s in REG.specs().values() if s.get("rule_type") == rs["type"]), rs["type"])
        raise ValueError(f"rule set {out} is of type {rs['type']}: build it with the {other} stage")
    sp = {"rule_set": rs}
    if str(P.get("text") or "").strip():
        sp["text"] = str(P["text"])[:20000]              # a note to try it on (default: the example note)
    return sp, f"rule-based model {out} ({rs['type']} · {rs['label']})"
