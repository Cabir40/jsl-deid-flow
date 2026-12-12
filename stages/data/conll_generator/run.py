"""Convert an uploaded export and publish the resulting CoNLL in the app's data catalog."""
from pathlib import Path

from steps.alab_conll import convert
from steps.common import C, load_job, save_json

job, params, cfg = load_job()
output = C.place(cfg, "conll", f"{params['output']}.conll")
try:
    counts = convert(Path(params["path"]), output, selection=params["selection"], sentences=params["sentences"],
                     pos=params.get("pos", "clinical"), cfg=cfg, slash_mode=params.get("slash_mode", "keep"),
                     excluded=params["excluded"], replace=params["replace"],
                     progress=lambda done, total: print(f"[conll_generator] {done}/{total} tasks checked", flush=True))
except (OSError, ValueError) as exc:
    raise SystemExit(f"Error: {exc}") from None
save_json(job / "summary.json", {**counts, "conll": str(output)})
skipped = counts["whitespace_spans_skipped"]
skipped_note = f" · {skipped} whitespace-only spans skipped" if skipped else ""
print(f"[conll_generator] {counts['documents']} documents · {counts['entities']} entities · {counts['tokens']} tokens"
      f"{skipped_note} -> {output.name}", flush=True)
print(f"Gold: {counts['gold']} · Other completions: {counts['other_completed']} · Skipped tasks: {counts['skipped']}", flush=True)
print("DONE", flush=True)
