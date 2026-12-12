"""CoNLL Generator job result."""
from deidflow.progress import step_result


def parse(lines: list[str], params: dict | None, out: dict) -> None:
    result = step_result("conll_generator", lines)
    if result:
        out["result"] = result.split(" -> ")[0]
