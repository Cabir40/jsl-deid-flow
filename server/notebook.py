"""The notebook of a flow: a Jupyter notebook that runs the flow's stages in flow order with the app's own step code
(each stage's run.py in stages/, copied into the cells) and the job params the flow starts each stage with (flows.run_stage ->
stages.build), so it saves the same pipelines, predictions and models. Notebooks are kept in <app home>/notebooks/;
the notebook job (steps/notebook.py) runs one in the app's Python and writes the cells' output into it.

A notebook is a snapshot: the flow (as saved), the stages' params and the step code as they were when it was made. The
helpers the step code imports (steps/common.py, server/, vendor/) and config.yaml are read when it runs; its first cell
says so if they changed since.
"""
from __future__ import annotations

import ast
import copy
import hashlib
import json
import pprint
import re
import time
from pathlib import Path

from deidflow import config as C

from . import flows as F
from . import labels as LB
from . import stages as S
import stages as REG  # noqa: E402
from stages.pipeline.custom_pipeline.build import rename_model  # noqa: E402

APP_DIR = Path(__file__).resolve().parents[1]
NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.\-]{0,150}\.ipynb$")
SUFFIX_RE = re.compile(r"^[A-Za-z0-9_.\-]{0,20}$")
CODE_DIRS = ("stages", "steps", "server", "vendor", "deidflow")


def nb_dir() -> Path:
    d = C.HOME / "notebooks"
    d.mkdir(parents=True, exist_ok=True)
    return d


def path_of(name: str) -> Path:
    if not NAME_RE.match(name or ""):
        raise ValueError(f"{name!r} is not a notebook name")
    p = nb_dir() / name
    if not p.exists():
        raise FileNotFoundError(f"no notebook {name}")
    return p


def code_hash() -> str:
    """one hash over the app's Python code (what the notebook's step code imports)"""
    h = hashlib.sha1()
    for d in CODE_DIRS:
        for f in sorted((APP_DIR / d).rglob("*.py")):
            h.update(str(f.relative_to(APP_DIR)).encode())
            h.update(f.read_bytes())
    return h.hexdigest()[:12]


def _file_hash(p: str | Path) -> str:
    p = Path(p)
    return hashlib.sha1(p.read_bytes()).hexdigest()[:12] if p.exists() else ""


# ---------------------------------------------------------------- the flow -> stages with their job params

def _suffixed(flow: dict, sfx: str) -> dict:
    """a copy of the flow whose stages save under <output><sfx> (and the boxes they make renamed with them), so the
    notebook writes next to the flow's outputs, never over them. Rule sets keep their names (they are rule definitions)."""
    flow = copy.deepcopy(flow)
    nodes = {n["id"]: n for n in flow["nodes"]}
    renamed: dict[str, str] = {}                          # data node ref -> its new ref
    for nid in F.order(flow):
        st = nodes[nid]
        p = st.setdefault("params", {})
        if p.get("use"):                                  # Train: per-input settings follow renamed inputs
            p["use"] = {renamed.get(k, k): v for k, v in p["use"].items()}
        if st["stage"] not in S.SPECS or S.SPECS[st["stage"]]["step"] == "rule_based":   # rule sets keep their names
            continue
        out = str(p.get("output") or "").strip()
        automatic = st["stage"] == "prediction" and not out
        if not out and not automatic:
            continue
        made = [nodes[e["to"]] for e in flow["edges"] if e["from"] == nid and nodes.get(e["to"], {}).get("type") == "data"]
        if st["stage"] == "prediction":
            ins = [nodes[e["from"]] for e in flow["edges"] if e["to"] == nid and nodes.get(e["from"], {}).get("type") == "data"
                   and nodes[e["from"]]["kind"] in ("notes", "conll", "preannotation")]
            split = p.get("split", "all")
            pipes = [nodes[e["from"]] for e in flow["edges"] if e["to"] == nid and nodes.get(e["from"], {}).get("kind") in ("pipeline", "base_pipeline")]
            pp = [n["ref"] for n in pipes]
            ppo = [renamed_from(n, renamed) for n in pipes]
            old = [o for x in S.prediction_outputs(out, [renamed_from(n, renamed) for n in ins], split, ppo) for o in x]
            if automatic:
                p["notebook_suffix"] = sfx
            new = [o for x in S.prediction_outputs("" if automatic else out + sfx, [n["ref"] for n in ins],
                                                    split, pp, sfx if automatic else "") for o in x]
            ren = dict(zip(old, new))
        elif st["stage"] == "split_data":
            parts = S.parts_of(p)
            ren = {S.split_outputs(out, parts)[k]: v for k, v in S.split_outputs(out + sfx, parts).items()}
        else:
            ren = {out: out + sfx}
        if not automatic:
            p["output"] = out + sfx
        for d in made:
            if d["ref"] in ren:
                for e in flow["edges"]:
                    if e["from"] == d["id"] and nodes.get(e["to"], {}).get("stage") == "custom_pipeline":
                        rename_model(nodes[e["to"]].get("params"), d["kind"], d["ref"], ren[d["ref"]])
                renamed[d["ref"]] = ren[d["ref"]]
                d["ref"] = ren[d["ref"]]
    return flow


def renamed_from(node: dict, renamed: dict) -> str:
    """a data node's ref before _suffixed renamed it"""
    back = {v: k for k, v in renamed.items()}
    return back.get(node["ref"], node["ref"])


def stage_job(cfg: dict, flow: dict, nid: str) -> dict:
    """what flows.run_stage would start for this stage, without starting it -> {step, params, label, mapped}"""
    inputs = F.gather(cfg, flow, nid)
    mapped = []
    for arts in inputs.values():                          # label-mapped CoNLLs: the stage reads the mapped copy
        for a in arts:
            if a.get("label_map") and a.get("path"):
                dst = LB.mapped_dst(cfg, Path(a["path"]), a["label_map"])
                mapped.append({"ref": a["ref"], "src": a["path"], "map": LB.clean_map(a["label_map"]), "dst": str(dst)})
                a["mapped_from"], a["path"] = a["path"], str(dst)
    node = next(n for n in flow["nodes"] if n["id"] == nid)
    step, params, label = S.build(cfg, node["stage"], inputs, node.get("params") or {})
    if step == "prediction":
        params["existing"] = "continue"                  # as a flow run: saved batches are continued
    if step == "split_data":
        params["existing"] = "replace"                   # a notebook re-run writes its parts again
    return {"step": step, "params": params, "label": label, "mapped": mapped,
            "inputs": [a["ref"] for arts in inputs.values() for a in arts]}


# ---------------------------------------------------------------- step code -> cells

def _step_cells(step: str, nid: str, var: str) -> tuple[str, list[str]]:
    """the step's code (its stage's run.py) -> (its docstring, code cells): load_job() replaced by nb_job(...), split at its
    '# ----' sections"""
    src = REG.step_file(step).read_text()
    tree = ast.parse(src)
    doc = ast.get_docstring(tree) or ""
    lines = src.splitlines()
    start = tree.body[0].end_lineno if doc else 0         # after the docstring
    spans = [(n.lineno, n.end_lineno) for n in tree.body]
    top = lambda i: not any(a <= i + 1 <= b for a, b in spans)   # noqa: E731  line i (0-based) is between statements
    cells, cur = [], []
    for i in range(start, len(lines)):
        x = lines[i]
        if x.startswith("from __future__ import"):
            continue
        if x.strip() == "job, P, cfg = load_job()":
            x = f'job, P, cfg = nb_job("{step}", "{nid}", {var})   # the app: job, P, cfg = load_job() (runs/<time>_{step}/job.json)'
        if x.startswith("# ----") and top(i) and any(c.strip() for c in cur):
            cells.append(cur)
            cur = []
        cur.append(x)
    cells.append(cur)
    out = []
    for c in cells:
        while c and not c[0].strip():
            c.pop(0)
        while c and not c[-1].strip():
            c.pop()
        if c:
            out.append("\n".join(c))
    return doc, out


def _md(text: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": text}


def _code(text: str, **meta) -> dict:
    return {"cell_type": "code", "metadata": meta, "execution_count": None, "outputs": [], "source": text}


SETUP = '''# ---- setup: the app's code and its home (models/, data/, config.yaml), as when this notebook was made
import datetime, hashlib, json, os, sys, time
from pathlib import Path

APP_DIR = Path({app!r})        # the app's code: stages/, steps/, server/, vendor/, deidflow/
HOME = Path({home!r})          # the app home (DEIDFLOW_HOME): models/, data/, config.yaml
CONFIG = Path({config!r})
NB_NAME = {nb!r}
RUNS = HOME / "notebooks" / (NB_NAME[:-6] + "_runs")   # each stage's job folder: job.json, reports, examples

os.environ["DEIDFLOW_HOME"] = str(HOME)          # before the app's modules are imported
sys.path.insert(0, str(APP_DIR))
from deidflow import config as C                  # noqa: E402
from server import labels as LB                   # noqa: E402  (label-mapped CoNLL copies)


def _code_hash():
    h = hashlib.sha1()
    for d in {dirs!r}:
        for f in sorted((APP_DIR / d).rglob("*.py")):
            h.update(str(f.relative_to(APP_DIR)).encode()); h.update(f.read_bytes())
    return h.hexdigest()[:12]


if _code_hash() != {code!r}:
    print("NOTE: the app's code changed since this notebook was made: the stage cells below hold the step code as it was "
          "then; the helpers they import (steps/common.py, server/, vendor/) are today's. Make a new notebook for the same "
          "code as the app's jobs.")
if hashlib.sha1(CONFIG.read_bytes()).hexdigest()[:12] != {cfg_hash!r}:
    print(f"NOTE: {{CONFIG}} changed since this notebook was made (Spark, threads, split settings are read from it).")


def nb_job(step, node, params):
    """a stage's job folder, as the app's runs/<time>_<step>/: job.json with its params -> (folder, params, cfg)"""
    job = RUNS / f"{{time.strftime('%Y%m%d-%H%M%S')}}_{{node}}_{{step}}"
    job.mkdir(parents=True, exist_ok=True)
    (job / "job.json").write_text(json.dumps({{"step": step, "label": f"notebook {{NB_NAME}} · {{node}}", "params": params,
                                              "config": str(CONFIG), "started": time.time()}}, indent=1, default=str))
    print(f"[notebook] {{node}} ({{step}}) -> job folder {{job}}", flush=True)
    return job, params, C.load(CONFIG)


print(f"app {{APP_DIR}} · home {{HOME}} · Python {{sys.version.split()[0]}} · {{datetime.datetime.now():%Y-%m-%d %H:%M}}")'''


def _var(nid: str) -> str:
    v = re.sub(r"\W", "_", nid)
    return f"P_{v}" if not v[0].isdigit() else f"P_n{v}"


def generate(cfg: dict, name: str, suffix: str = "_nb") -> dict:
    """flows/<name>.yaml (as saved) -> notebooks/<name>_<time>.ipynb; suffix: added to every output name ('' = the
    flow's own names: the notebook then writes the flow's outputs)"""
    suffix = str(suffix or "").strip()
    if not SUFFIX_RE.match(suffix):
        raise ValueError("suffix: letters, digits, _ . - (up to 20)")
    flow0 = F.load(name)
    flow = _suffixed(flow0, suffix) if suffix else flow0
    nodes = {n["id"]: n for n in flow["nodes"]}
    stamp = time.strftime("%Y%m%d-%H%M%S")
    nb_name = f"{name}_{stamp}.ipynb"
    stages, skipped = [], []
    for nid in F.order(flow):
        n = nodes[nid]
        if n["stage"] not in S.SPECS:
            skipped.append((n["name"], "this stage type cannot run yet"))
            continue
        try:
            stages.append({"node": nid, "name": n["name"], **stage_job(cfg, flow, nid)})
        except (ValueError, KeyError, FileNotFoundError) as e:
            skipped.append((n["name"], str(e)))
    if not stages:
        raise ValueError("no stage of this flow can run: " + "; ".join(f"{a}: {b}" for a, b in skipped))
    produced = {nid: [nodes[e["to"]]["ref"] for e in flow["edges"] if e["from"] == nid and nodes.get(e["to"], {}).get("type") == "data"]
                for nid in nodes}

    cells = []
    rows = "\n".join(f"| {i} | {s['name']} | `{s['step']}` | {', '.join(s['inputs']) or '—'} | {', '.join(produced[s['node']]) or '—'} |"
                     for i, s in enumerate(stages, 1))
    out_note = (f"Every output is saved under its flow name + **`{suffix}`**, next to the flow's own outputs (never over "
                "them), so the two can be compared." if suffix else
                "Outputs are saved under **the flow's own names**: running this notebook writes the flow's outputs (a "
                "Prediction whose outputs exist continues their saved batches; a pipeline or model is saved again).")
    cells.append(_md(
        f"# Flow `{name}` as a notebook\n\n"
        f"Made by the DEID Flow app on {time.strftime('%Y-%m-%d %H:%M')} from `flows/{name}.yaml` as saved. It runs the "
        "flow's stages in flow order with **the app's own step code** (each stage's `run.py`, copied into the cells below) and "
        "**the settings the flow starts each stage's job with**, so it saves the same pipelines, predictions and models as "
        "the flow run.\n\n"
        f"| # | stage | step | inputs | outputs |\n|---|---|---|---|---|\n{rows}\n\n{out_note}\n\n"
        "Differences from a flow run: every stage runs (a flow run skips the stages that are done), all in this one Python "
        "process (one Spark session for every stage), and each stage's job folder (job.json, reports) is under "
        f"`notebooks/{nb_name[:-6]}_runs/`, not `runs/`."
        + ("\n\nNot in this notebook: " + "; ".join(f"**{a}** ({b})" for a, b in skipped) if skipped else "")))
    cells.append(_code(SETUP.format(app=str(APP_DIR), home=str(C.HOME), config=str(cfg["_path"]), nb=nb_name,
                                    dirs=CODE_DIRS, code=code_hash(), cfg_hash=_file_hash(cfg["_path"])), deidflow={"part": "setup"}))
    for i, s in enumerate(stages, 1):
        doc, code = _step_cells(s["step"], s["node"], _var(s["node"]))
        first = doc.split("\n\n")[0].replace("\n", " ")
        cells.append(_md(f"## {i} · {s['name']}\n\n`{REG.step_file(s['step']).relative_to(APP_DIR)}` · {s['label']}\n\n"
                         f"inputs: {', '.join(s['inputs']) or '—'} · outputs: {', '.join(produced[s['node']]) or '—'}\n\n> {first}"))
        prep = "".join(f"\n# the label-mapped copy of {m['ref']} (the flow makes it when the stage starts)\n"
                       f"LB.mapped_path(C.load(CONFIG), Path({m['src']!r}), {m['map']!r})" for m in s["mapped"])
        cells.append(_code(f"# ---- the job params the flow starts this stage with (server/stages.py build)\n"
                           f"{_var(s['node'])} = {pprint.pformat(s['params'], width=112, sort_dicts=False)}{prep}",
                           deidflow={"part": "params", "stage": i, "node": s["node"]}))
        for k, c in enumerate(code):
            cells.append(_code(c, deidflow={"part": "code", "stage": i, "node": s["node"], "cell": k}))
    cells.append(_md("## Done\n\nOutputs: " + ", ".join(f"`{o}`" for s in stages for o in produced[s["node"]]) + "."))

    meta = {"flow": name, "flow_saved": flow0.get("saved"), "made": time.time(), "suffix": suffix, "code": code_hash(),
            "stages": [{"node": s["node"], "name": s["name"], "step": s["step"], "outputs": produced[s["node"]]} for s in stages],
            "skipped": [{"name": a, "why": b} for a, b in skipped]}
    nb = {"cells": cells, "nbformat": 4, "nbformat_minor": 5,
          "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
                       "language_info": {"name": "python"}, "deidflow": meta}}
    for c in nb["cells"]:                                 # nbformat 4.5: every cell has an id
        c["id"] = hashlib.sha1(json.dumps(c["source"]).encode() + str(len(c)).encode()).hexdigest()[:8]
    seen = set()
    for k, c in enumerate(nb["cells"]):
        while c["id"] in seen:
            c["id"] = hashlib.sha1((c["id"] + str(k)).encode()).hexdigest()[:8]
        seen.add(c["id"])
    p = nb_dir() / nb_name
    p.write_text(json.dumps(nb, indent=1, ensure_ascii=False))
    return {"name": nb_name, **summary(p)}


# ---------------------------------------------------------------- the notebooks

def summary(p: Path) -> dict:
    try:
        nb = json.loads(p.read_text())
    except (OSError, ValueError):
        return {"name": p.name, "broken": True}
    m = (nb.get("metadata") or {}).get("deidflow") or {}
    code = [c for c in nb.get("cells", []) if c.get("cell_type") == "code"]
    ran = [c for c in code if c.get("execution_count")]
    err = any(o.get("output_type") == "error" for c in code for o in c.get("outputs") or [])
    return {"name": p.name, "flow": m.get("flow"), "made": m.get("made"), "suffix": m.get("suffix", ""),
            "stages": m.get("stages") or [], "skipped": m.get("skipped") or [], "cells": len(code), "ran": len(ran),
            "error": err, "run": m.get("run"), "size": p.stat().st_size, "modified": p.stat().st_mtime}


def listing(flow: str | None = None) -> list[dict]:
    out = [summary(p) for p in nb_dir().glob("*.ipynb")]
    return sorted([x for x in out if not flow or x.get("flow") == flow], key=lambda x: -(x.get("made") or 0))


def read(name: str) -> dict:
    return json.loads(path_of(name).read_text())


def delete(name: str) -> None:
    import shutil
    p = path_of(name)
    runs = p.with_name(p.name[:-6] + "_runs")             # its stages' job folders (made by running it)
    p.unlink()
    if runs.is_dir():
        shutil.rmtree(runs)
