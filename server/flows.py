"""Flows: a DEID flow is a graph of data nodes (notes, CoNLL, pre-annotations, pipelines, models) and stage nodes
(build pipeline, prediction, code filter, PHI leak check, train ModernBERT), saved as flows/<name>.yaml.

Which jobs a stage has run is kept apart, in flows/<name>.state.json, so saving the drawing never loses a run and the
flow runner never overwrites the user's edits.
"""
from __future__ import annotations

import json
import re
import time
from pathlib import Path

import yaml

from deidflow import config as C
from deidflow import jobs as J

from . import jobinfo as JI
from . import labels as LB_
from . import stages as S

FLOWS = C.HOME / "flows"
NAME_RE = re.compile(r"^[A-Za-z0-9_.-]{1,64}$")


def _path(name: str, suffix: str = ".yaml") -> Path:
    if not NAME_RE.match(name or ""):
        raise ValueError(f"bad flow name {name!r}: letters, digits, _ . - only")
    FLOWS.mkdir(exist_ok=True)
    return FLOWS / f"{name}{suffix}"


def names() -> list[str]:
    FLOWS.mkdir(exist_ok=True)
    return sorted(p.stem for p in FLOWS.glob("*.yaml"))


def exists(name: str) -> bool:
    return _path(name).exists()


def load(name: str) -> dict:
    p = _path(name)
    if not p.exists():
        raise FileNotFoundError(name)
    f = yaml.safe_load(p.read_text()) or {}
    nodes, edges = f.get("nodes") or [], f.get("edges") or []
    _move_data_maps(nodes, edges)
    _rule_stage_types(nodes)
    return {"name": name, "nodes": nodes, "edges": edges, "saved": p.stat().st_mtime}


def _rule_stage_types(nodes: list) -> None:
    """a Rule-based model box of an older flow opens as the stage of its rule set's type (Contextual parser, Regex
    matcher or Text matcher: stage.yaml rule_type); one whose rule set is not found stays as it was (it still runs)"""
    olds = [n for n in nodes if n.get("type") == "stage" and n.get("stage") == "rule_based"]
    if not olds:
        return
    import stages as REG
    from . import rules as RU
    types = {r["name"]: r["type"] for r in RU.listing() if not r.get("error")}
    by_type = {s["rule_type"]: k for k, s in REG.specs().items() if s.get("rule_type") and not s["hidden"]}
    for n in olds:
        k = by_type.get(types.get(str((n.get("params") or {}).get("output") or "")))
        if k:
            if str(n.get("name") or "") in ("", "rule_based", "Rule-based model"):
                n["name"] = REG.spec(k)["label"]
            n["stage"] = k


def _move_data_maps(nodes: list, edges: list) -> None:
    """a label map kept on a CoNLL box moves into the training / prediction stage the box feeds"""
    by_id = {n.get("id"): n for n in nodes}
    for n in nodes:
        m = n.pop("label_map", None) if n.get("type") == "data" else None
        if not m:
            continue
        for e in edges:
            st = by_id.get(e.get("to"))
            if e.get("from") == n.get("id") and st and st.get("stage") in ("train_bert", "train_spark_ner", "prediction"):
                params = st.setdefault("params", {}) or {}
                st["params"] = params
                params["label_map"] = {**m, **(params.get("label_map") or {})}


def validate(flow: dict) -> dict:
    nodes, ids = [], set()
    for n in flow.get("nodes") or []:
        nid = str(n.get("id", ""))
        if not nid or nid in ids:
            raise ValueError(f"node id {nid!r} is empty or repeated")
        ids.add(nid)
        base = {"id": nid, "x": round(float(n.get("x", 0))), "y": round(float(n.get("y", 0)))}
        if n.get("type") == "data":
            if n.get("kind") not in S.KINDS:
                raise ValueError(f"{nid}: unknown data kind {n.get('kind')!r}")
            if n.get("source") not in ("config", "app"):
                raise ValueError(f"{nid}: source must be config or app")
            d = {**base, "type": "data", "kind": n["kind"], "source": n["source"], "ref": str(n.get("ref") or "")}
            lm = LB_.clean_map(n.get("label_map")) if n["kind"] == "conll" else {}
            if lm:
                d["label_map"] = lm
            nodes.append(d)
        elif n.get("type") == "stage":
            if n.get("stage") not in S.SPECS and n.get("stage") not in S.COMING:
                raise ValueError(f"{nid}: unknown stage {n.get('stage')!r}")
            nodes.append({**base, "type": "stage", "stage": n["stage"], "name": str(n.get("name") or n["stage"]),
                          "params": dict(n.get("params") or {}),
                          **({"order": int(n["order"])} if isinstance(n.get("order"), (int, float)) else {})})
        else:
            raise ValueError(f"{nid}: type must be data or stage")
    edges, seen = [], set()
    for e in flow.get("edges") or []:
        a, b = str(e.get("from")), str(e.get("to"))
        if a not in ids or b not in ids or a == b or (a, b) in seen:
            continue
        seen.add((a, b))
        edges.append({"from": a, "to": b, **({"role": e["role"]} if e.get("role") else {})})
    return {"nodes": nodes, "edges": edges}


def save(name: str, flow: dict) -> dict:
    clean = validate(flow)
    _path(name).write_text(f"# DEID flow '{name}', saved by the app {time.strftime('%Y-%m-%d %H:%M:%S')}\n"
                           + yaml.safe_dump(clean, sort_keys=False, allow_unicode=True, width=120))
    return load(name)


def load_state(name: str) -> dict:
    p = _path(name, ".state.json")
    return json.loads(p.read_text()) if p.exists() else {}


def add_run(name: str, node_id: str, job_name: str) -> None:
    st = load_state(name)
    st.setdefault(node_id, []).append(job_name)
    _path(name, ".state.json").write_text(json.dumps(st, indent=1))


# ---------------------------------------------------------------- inputs, status, plan

def gather(cfg: dict, flow: dict, nid: str, cat: list | None = None) -> dict[str, list]:
    """a stage's inputs from its incoming edges: {input key: [artifact, ...]}"""
    nodes = {n["id"]: n for n in flow["nodes"]}
    st = nodes[nid]
    if st["stage"] not in S.SPECS:
        return {}
    spec = S.SPECS[st["stage"]]["inputs"]
    res = {key: [] for key, *_ in spec}
    cat = cat if cat is not None else S.catalog(cfg)
    for e in flow["edges"]:
        if e["to"] != nid or e["from"] not in nodes or nodes[e["from"]]["type"] != "data":
            continue
        src = nodes[e["from"]]
        for key, kinds, _, _, role in spec:
            if src["kind"] in kinds and S._role_ok(role, e.get("role")):
                res[key].append({**S.artifact(cfg, src["kind"], src["ref"], src["source"], cat), "node": src["id"],
                                 **({"label_map": src["label_map"]} if src.get("label_map") else {})})
                break
    return res


def _untouched(path: str | None, since: float) -> bool:
    """nothing in the output (the folder, or its files one level down) changed since the job started"""
    if not path or not since:
        return False
    p = Path(path)
    try:
        return max([p.stat().st_mtime] + ([f.stat().st_mtime for f in p.iterdir()] if p.is_dir() else [])) < since
    except OSError:
        return False


def derive(cfg: dict, flow: dict, state: dict) -> dict:
    """the live status of every node: stages from their latest job, data nodes from the disk"""
    cat = S.catalog(cfg)
    nodes = {n["id"]: n for n in flow["nodes"]}
    runs_dir = Path(cfg["runs_dir"])
    out, started = {}, {}
    for n in flow["nodes"]:
        if n["type"] != "stage":
            continue
        runs = [r for r in state.get(n["id"], []) if (runs_dir / r / "job.json").exists()]
        if n["stage"] not in S.SPECS:
            out[n["id"]] = {"status": "soon", "missing": S.missing(n["stage"], {}), "runs": 0}
            continue
        miss = S.missing(n["stage"], gather(cfg, flow, n["id"], cat), n.get("params"))
        if runs:
            s = JI.summary(cfg, runs_dir / runs[-1])
            status = {"running": "run"}.get(s["status"], s["status"])
            out[n["id"]] = {"status": status, "job": s["name"], "progress": s["progress"], "result": s["result"],
                            "error": s["error"], "duration": s["duration"], "runs": len(runs), "missing": miss}
            started[n["id"]] = s.get("started") or 0
        else:
            out[n["id"]] = {"status": "new" if miss else "notrun", "missing": miss, "runs": 0}
    producer = {e["to"]: e["from"] for e in flow["edges"] if nodes.get(e["from"], {}).get("type") == "stage"}
    for n in flow["nodes"]:
        if n["type"] != "data":
            continue
        a = S.artifact(cfg, n["kind"], n["ref"], n["source"], cat)
        d = {"exists": bool(a["exists"]), "path": a["path"], "detail": a["detail"]}
        if n["id"] in producer:
            ps = out.get(producer[n["id"]], {}).get("status")
            if ps == "failed" and d["exists"] and _untouched(a["path"], started.get(producer[n["id"]], 0)):
                ps = None                                # a failed run that wrote nothing to it: what is there is complete
            d["state"] = "partial" if (d["exists"] and ps in ("run", "stopped", "failed")) else \
                ("ready" if d["exists"] else "planned")
        else:
            d["state"] = "ready" if d["exists"] else "missing"
        out[n["id"]] = d
    return out


def order(flow: dict) -> list[str]:
    """stage ids in run order: a stage after the stages that make its inputs; of the stages that can run, the one with the lowest
    "order" (set in the stage list), then the one further left / higher in the drawing"""
    nodes = {n["id"]: n for n in flow["nodes"]}
    deps = {nid: set() for nid, n in nodes.items() if n["type"] == "stage"}
    makes = {e["to"]: e["from"] for e in flow["edges"] if nodes.get(e["from"], {}).get("type") == "stage"}
    for e in flow["edges"]:
        if e["to"] in deps and e["from"] in makes:
            deps[e["to"]].add(makes[e["from"]])
    done, out = set(), []
    while len(out) < len(deps):
        rank = lambda s: (nodes[s].get("order", 10**9), nodes[s]["x"], nodes[s]["y"])   # noqa: E731
        ready = sorted((s for s in deps if s not in done and deps[s] <= done), key=rank)
        if not ready:                                   # a cycle: the rest in position order
            out += sorted((s for s in deps if s not in done), key=rank)
            break
        out.append(ready[0]); done.add(ready[0])
    return out


def plan(flow: dict, derived: dict) -> list[dict]:
    """what ▶ Run flow does: every stage that isn't done, in order"""
    nodes = {n["id"]: n for n in flow["nodes"]}
    out = []
    for sid in order(flow):
        st = derived.get(sid, {}).get("status")
        if st in ("done", "soon"):
            continue
        what = {"stopped": "resume" if nodes[sid]["stage"] == "prediction" else "run again", "failed": "run again",
                "run": "wait (running)", "new": "blocked: needs input"}.get(st, "run")
        out.append({"node": sid, "name": nodes[sid]["name"], "status": st, "action": what})
    return out


def run_stage(cfg: dict, name: str, nid: str, existing: str | None = None) -> Path:
    flow = load(name)
    node = next((n for n in flow["nodes"] if n["id"] == nid and n["type"] == "stage"), None)
    if node is None:
        raise ValueError(f"no stage {nid} in flow {name}")
    st = load_state(name).get(nid, [])
    if st:
        last = Path(cfg["runs_dir"]) / st[-1]
        if (last / "job.json").exists() and J.status(last) == "running":
            raise ValueError(f"{node['name']} is already running ({st[-1]})")
    inputs = gather(cfg, flow, nid)
    for arts in inputs.values():                        # mapped CoNLL inputs: the stage reads the mapped copy
        for a in arts:
            if a.get("label_map") and a.get("path"):
                a["mapped_from"] = a["path"]
                a["path"] = str(LB_.mapped_path(cfg, Path(a["path"]), a["label_map"]))
    step, params, label = S.build(cfg, node["stage"], inputs, node.get("params") or {})
    params["_flow"] = {"flow": name, "node": nid}
    if existing and step in ("prediction", "split_data"):   # outputs that exist: continue (Prediction) | replace
        params["existing"] = existing
        label += " · replace" if existing == "replace" else ""
    job = J.start(cfg, step, params, f"{name} · {node['name']} · {label}")
    add_run(name, nid, job.name)
    return job


def runner(cfg: dict, name: str) -> str | None:
    """the running flow_run job of this flow, if any"""
    for job in J.all_jobs(cfg, "flow_run")[:50]:
        try:
            if J.info(job)["params"].get("flow") == name and J.status(job) == "running":
                return job.name
        except Exception:                                    # noqa: BLE001
            pass
    return None


# ---------------------------------------------------------------- starter flow

def template(cfg: dict) -> dict:
    """a starter flow from config.yaml, the round of the DEID flow:
    JSL base + ModernBERT -> Build Pipeline -> Prediction -> Code filter -> cleaned CoNLL -> Train ModernBERT -> new model
    (whose next round is a new teacher), and a PHI leak check of the pre-annotation"""
    d = cfg.get("defaults") or {}
    bases = list((cfg["models"].get("base_pipelines") or {}))
    base = "optimized_v2" if "optimized_v2" in bases else (bases[0] if bases else "optimized_v2")
    notes = next(iter(cfg["data"].get("notes") or {}), "")
    conlls = list(cfg["data"].get("conll") or {})
    gold = next((c for c in conlls if "gold" in c), conlls[0] if conlls else "")
    berts = list(cfg["models"].get("bert") or {})
    pa, au, tb = d.get("preannotation") or {}, d.get("audit") or {}, d.get("train_bert") or {}
    bert = tb.get("base") if tb.get("base") in berts else (berts[0] if berts else "")
    t_out, p_out = f"pipeline_{base}_bert", "pred_flow"
    c_out, m_out = f"{p_out}_train_nocodes", f"{bert or 'bert'}_flow_ft"

    def node(id_, x, y, **kw):
        return {"id": id_, "x": x, "y": y, **kw}
    nodes = [
        node("base", 20, 30, type="data", kind="base_pipeline", source="config", ref=base),
        node("bert", 20, 140, type="data", kind="bert", source="config", ref=bert),
        node("build_pipeline", 210, 85, type="stage", stage="build_pipeline", name="Build Pipeline",
             params={"mode": "replace", "min_conf": 0.0, "output": t_out}),
        node("pipeline_out", 400, 85, type="data", kind="pipeline", source="app", ref=t_out),
        node("notes", 400, 200, type="data", kind="notes", source="config", ref=notes),
        node("pre", 590, 140, type="stage", stage="prediction", name="Prediction",
             params={"split": "test_train", "test_size": float((cfg["data"].get("split") or {}).get("test_size") or 0.25),
                     "output": p_out}),
        node("pre_test", 780, 200, type="data", kind="preannotation", source="app", ref=f"{p_out}_test"),
        node("pre_train", 780, 80, type="data", kind="preannotation", source="app", ref=f"{p_out}_train"),
        node("cf", 970, 60, type="stage", stage="code_filter", name="Code filter",
             params={"dedupe": "yes", "sample_n": 0, "output": c_out}),
        node("cf_out", 1160, 60, type="data", kind="conll", source="app", ref=c_out),
        node("leak", 970, 230, type="stage", stage="audit", name="PHI leak check",
             params={"size": int(au.get("size") or 1200), "overlap": int(au.get("overlap") or 200),
                     "threshold": float(au.get("threshold") or 0.5), "sample_n": int(au.get("sample_n") or 0),
                     "threads": 0, "workers": 0}),
        node("gold", 1160, 170, type="data", kind="conll", source="config", ref=gold),
        node("train", 1350, 110, type="stage", stage="train_bert", name="Train ModernBERT",
             params={"epochs": float(tb.get("epochs") or 3), "lr": float(tb.get("lr") or 2e-5), "batch": int(tb.get("batch") or 16),
                     "max_len": int(tb.get("max_len") or 512), "seed": int(tb.get("seed") or 13), "threads": 0, "output": m_out}),
        node("model_out", 1540, 110, type="data", kind="bert", source="app", ref=m_out),
    ]
    E = [("base", "build_pipeline"), ("bert", "build_pipeline"), ("build_pipeline", "pipeline_out"), ("pipeline_out", "pre"), ("notes", "pre"),
         ("pre", "pre_train"), ("pre", "pre_test"), ("pre_train", "cf"), ("cf", "cf_out"), ("pre_test", "leak"), ("bert", "train"), ("cf_out", "train"),
         ("train", "model_out")]
    edges = [{"from": a, "to": b} for a, b in E] + [{"from": "gold", "to": "train", "role": "eval"}]
    return {"nodes": nodes, "edges": edges}


def link_existing(cfg: dict, name: str) -> int:
    """a new flow's stages adopt the latest finished app job with the same step and output name"""
    flow = load(name)
    n = 0
    for node in flow["nodes"]:
        if node["type"] != "stage" or node["stage"] not in S.SPECS or not node.get("params", {}).get("output"):
            continue
        step = S.SPECS[node["stage"]]["step"]
        for job in J.all_jobs(cfg, step):
            try:
                if J.info(job)["params"].get("output") == node["params"]["output"] and J.status(job) == "done":
                    add_run(name, node["id"], job.name); n += 1
                    break
            except Exception:                                # noqa: BLE001
                pass
    return n


def create(cfg: dict, name: str, from_template: bool = True) -> dict:
    if exists(name):
        raise ValueError(f"flow {name} exists")
    save(name, template(cfg) if from_template else {"nodes": [], "edges": []})
    if from_template:
        link_existing(cfg, name)
    return load(name)
