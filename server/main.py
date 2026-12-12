"""deidflow API + web app (FastAPI). One process serves the built React app (web/dist) and the JSON API under /api.

    python -m uvicorn server.main:app --host 0.0.0.0 --port 8501

Every request reads config.yaml again, so config edits show up without a restart. Jobs run as separate processes
(deidflow/jobs.py), so restarting this server never stops a running job.
"""
from __future__ import annotations

import os
import socket
import sys
import threading
import time
from collections import deque
from pathlib import Path

import psutil
from fastapi import Body, FastAPI, HTTPException, Query, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, JSONResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles

APP_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(APP_DIR))
from deidflow import config as C  # noqa: E402
from deidflow import jobs as J  # noqa: E402

from . import flows as F  # noqa: E402
from . import configedit as CE  # noqa: E402
from . import datainfo as DI  # noqa: E402
from . import dataview as DV  # noqa: E402
from . import rules as RU  # noqa: E402
from . import pipelines as PL  # noqa: E402

C.ensure_layout(C.load())                                # models/ + data/ folders; the repo's rule sets
from . import jobinfo as JI  # noqa: E402
from . import jobedit as JE  # noqa: E402
from . import labels as LBL  # noqa: E402
from . import notebook as NBK  # noqa: E402
from . import rename as RN  # noqa: E402
from . import library as LB  # noqa: E402
from . import stages as S  # noqa: E402

app = FastAPI(title="deidflow", docs_url="/api/docs", openapi_url="/api/openapi.json")
CONFIG = os.environ.get("DEIDFLOW_CONFIG", str(C.DEFAULT_CONFIG))
WEB = APP_DIR / "web" / "dist"


def cfg() -> dict:
    try:
        return C.load(CONFIG)
    except Exception as e:                                       # noqa: BLE001
        raise HTTPException(500, f"cannot read the config {CONFIG}: {e}")


def bad(e: Exception, code: int = 400):
    raise HTTPException(code, str(e))


# ---------------------------------------------------------------- machine

SYS = {"cpu_pct": 0.0, "hist": deque(maxlen=900)}


def _sampler():
    psutil.cpu_percent(None)
    while True:
        cpu = psutil.cpu_percent(interval=2)
        vm = psutil.virtual_memory()
        SYS.update(cpu_pct=cpu, ram_used_gb=round((vm.total - vm.available) / 2**30, 1), ram_total_gb=round(vm.total / 2**30, 1))
        SYS["hist"].append([round(time.time()), cpu, SYS["ram_used_gb"]])


threading.Thread(target=_sampler, daemon=True).start()


@app.get("/api/system")
def system():
    return {"host": socket.gethostname(), "cpus": os.cpu_count(), "cpu_pct": SYS["cpu_pct"],
            "ram_used_gb": SYS.get("ram_used_gb"), "ram_total_gb": SYS.get("ram_total_gb"),
            "hist": list(SYS["hist"])[-150:], "time": time.time()}


# ---------------------------------------------------------------- config / catalog

@app.get("/api/config")
def get_config():
    c = cfg()
    check = C.check(c)
    return {"path": c["_path"], "work_dir": c["work_dir"], "models_dir": c["models_dir"], "data_dir": c["data_dir"], "runs_dir": c["runs_dir"],
            "python": c["python"], "check": check, "ok": sum(1 for r in check if r["exists"] is not False), "total": len(check),
            "defaults": c.get("defaults") or {}, "split": (c.get("data") or {}).get("split") or {},
            "threads": {k: C.threads(c, k) for k in C.THREAD_DEFAULTS}, "onnx_threads": C.onnx_threads(c),
            "repartition": C.repartition(c), "spark": C.spark_params(c), "cpus": os.cpu_count(), "home": str(C.HOME),
            "license": LB.license_status(c),
            "raw": Path(c["_path"]).read_text(), **S.public_specs(c)}


@app.get("/api/catalog")
def get_catalog():
    return S.catalog(cfg())


# ---------------------------------------------------------------- jobs

@app.get("/api/jobs")
def list_jobs(step: str | None = None, limit: int = 200):
    return JI.all_summaries(cfg(), step, limit)


@app.get("/api/jobs/{name}")
def get_job(name: str, lines: int = Query(200, le=5000)):
    c = cfg()
    try:
        return JI.summary(c, JI.job_dir(c, name), deep=True, lines=lines)
    except FileNotFoundError as e:
        bad(e, 404)


@app.get("/api/jobs/{name}/log", response_class=PlainTextResponse)
def get_log(name: str):
    c = cfg()
    try:
        p = JI.job_dir(c, name) / "log.txt"
    except FileNotFoundError as e:
        bad(e, 404)
    return p.read_text(errors="replace").replace("\r", "\n") if p.exists() else ""


@app.post("/api/jobs/{name}/stop")
def stop_job(name: str):
    c = cfg()
    try:
        job = JI.job_dir(c, name)
    except FileNotFoundError as e:
        bad(e, 404)
    J.stop(job)
    return JI.summary(c, job)


@app.get("/api/app/version")
def app_version(fetch: bool = False):
    """this install's git state: its commit, the remote's new commits, local changes, running jobs (fetch: ask the remote now)"""
    from . import appupdate
    return appupdate.status(fetch)


@app.post("/api/app/update")
def app_update():
    """pull the remote's new commits (fast-forward only), rebuild the web app, restart the server"""
    from . import appupdate
    try:
        r = appupdate.update()
    except (ValueError, RuntimeError) as e:
        bad(e)
    if r["pulled"]:
        appupdate.restart()
    return r


# ---------------------------------------------------------------- De-identification (structured + free text, Snowflake)

def _deid(fn, *a):
    try:
        return fn(*a)
    except FileNotFoundError as e:
        bad(e, 404)
    except (ValueError, OSError) as e:
        bad(e)


@app.get("/api/deid")
def deid_state():
    """the De-identification page: environments, Snowflake connections (no tokens), mappings, the actions a mapping can use"""
    from . import deidsetup as D
    return {"envs": D.envs(), "connections": D.connections(), "mappings": D.mappings(), "actions": D.ACTIONS, "ca": D.ca_default()}


@app.post("/api/deid/envs")
def deid_env_build(body: dict = Body(...)):
    from . import deidsetup as D
    c = cfg()
    return JI.summary(c, _deid(D.build_env, c, body))


@app.delete("/api/deid/envs/{name}")
def deid_env_delete(name: str):
    from . import deidsetup as D
    return _deid(D.delete_env, cfg(), name)


@app.post("/api/deid/connections")
def deid_conn_save(body: dict = Body(...)):
    from . import deidsetup as D
    return _deid(D.save_connection, body)


@app.delete("/api/deid/connections/{name}")
def deid_conn_delete(name: str):
    from . import deidsetup as D
    return _deid(D.delete_connection, name)


@app.post("/api/deid/connections/{name}/test")
def deid_conn_test(name: str, body: dict = Body(...)):
    """{env}: connect with the environment's Snowflake connector: user, role, warehouse, databases"""
    from . import deidsetup as D
    return _deid(D.ask, name, str(body.get("env") or ""), "test")


@app.post("/api/deid/mappings")
def deid_map_save(body: dict = Body(...)):
    from . import deidsetup as D
    return _deid(D.save_mapping, body)


@app.get("/api/deid/mappings/{name}")
def deid_map_get(name: str):
    from . import deidsetup as D
    return _deid(D.get_mapping, name)


@app.delete("/api/deid/mappings/{name}")
def deid_map_delete(name: str):
    from . import deidsetup as D
    return _deid(D.delete_mapping, name)


@app.post("/api/deid/mappings/{name}/table-info")
def deid_table_info(name: str, body: dict = Body(...)):
    from . import deidsetup as D
    return _deid(D.table_info, name, str(body.get("connection") or ""), str(body.get("env") or ""))


@app.post("/api/deid/mappings/{name}/check")
def deid_map_check(name: str, body: dict = Body(...)):
    """{connection, env}: the mapping against Snowflake's columns"""
    from . import deidsetup as D
    return _deid(D.check_mapping, name, str(body.get("connection") or ""), str(body.get("env") or ""))


@app.post("/api/deid/runs")
def deid_run_start(body: dict = Body(...)):
    from . import deidsetup as D
    c = cfg()
    return JI.summary(c, _deid(D.start_run, c, body))


@app.post("/api/deid/try")
def deid_try_start(body: dict = Body(...)):
    """{env, source, mapping, table, rows, pipeline, …}: a few rows of one table, before / after (the job's preview.json)"""
    from . import deidsetup as D
    c = cfg()
    return JI.summary(c, _deid(D.start_try, c, body))


@app.post("/api/deid/bundle")
def deid_bundle_start(body: dict = Body(...)):
    """the run's settings -> a bundle.zip job (script, utils, config, mapping, licence, pipeline, setup / run / Dataproc scripts)"""
    from . import deidsetup as D
    c = cfg()
    return JI.summary(c, _deid(D.start_bundle, c, body))


@app.get("/api/jobs/{name}/preview")
def deid_preview(name: str):
    import json as _json
    try:
        f = JI.job_dir(cfg(), name) / "preview.json"
    except FileNotFoundError as e:
        bad(e, 404)
    return _json.loads(f.read_text()) if f.exists() else None


@app.get("/api/jobs/{name}/bundle.zip")
def deid_bundle_file(name: str):
    try:
        f = JI.job_dir(cfg(), name) / "bundle.zip"
    except FileNotFoundError as e:
        bad(e, 404)
    if not f.exists():
        bad(FileNotFoundError("no bundle (yet)"), 404)
    what = (J.info(f.parent).get("params") or {}).get("what") or "script"
    return FileResponse(f, filename=f"{'pipeline' if what == 'pipeline' else 'deid_script'}_{name}.zip", media_type="application/zip")


@app.post("/api/jobs/{name}/pin")
def pin_job(name: str, body: dict = Body(...)):
    """{on}: a favourite or not"""
    try:
        return JE.pin(cfg(), name, bool(body.get("on")))
    except FileNotFoundError as e:
        bad(e, 404)


@app.post("/api/jobs/delete")
def delete_jobs(body: dict = Body(...)):
    """{names, check}: delete the jobs' folders (log, report, working files; never what they made); check: only tell what it would do"""
    names = [str(n) for n in body.get("names") or []]
    if not names:
        bad(ValueError("names: which jobs"))
    try:
        return {"jobs": JE.check(cfg(), names)} if body.get("check") else JE.delete(cfg(), names)
    except FileNotFoundError as e:
        bad(FileNotFoundError(f"no job {e}"), 404)
    except ValueError as e:
        bad(e)


@app.post("/api/stages/{stage}/start")
def start_stage(stage: str, body: dict = Body(...)):
    """stage pages: {inputs: {key: [catalog id, ...]}, params: {...}}"""
    c = cfg()
    try:
        step, params, label = S.build(c, stage, S.resolve_inputs(c, stage, body.get("inputs") or {}), body.get("params") or {})
    except (ValueError, KeyError) as e:
        bad(e)
    job = J.start(c, step, params, body.get("label") or label)
    return JI.summary(c, job)


# ---------------------------------------------------------------- results

@app.get("/api/jobs/{name}/audit/{dataset}/windows")
def audit_windows(name: str, dataset: str, offset: int = 0, limit: int = Query(200, le=2000)):
    import pandas as pd
    c = cfg()
    try:
        job = JI.job_dir(c, name)
    except FileNotFoundError as e:
        bad(e, 404)
    p = (job / "datasets" / dataset / "flagged_windows.parquet").resolve()
    if job not in p.parents or not p.exists():
        return {"total": 0, "rows": []}
    df = pd.read_parquet(p)
    rows = df.iloc[offset:offset + limit]
    return {"total": len(df), "docs": int(df.doc_id.nunique()) if len(df) else 0,
            "rows": [{"i": offset + i, "doc_id": str(r.doc_id), "p_leak": float(r.p_leak), "start": int(r.start),
                      "end": int(r.end), "window": r.window} for i, r in enumerate(rows.itertuples())]}


@app.get("/api/jobs/{name}/codes")
def code_filter_codes(name: str, offset: int = 0, limit: int = Query(300, le=5000)):
    """a code filter job: summary.json and the codes it set to O (codes_removed.csv)"""
    import csv as _csv
    import json as _json
    c = cfg()
    try:
        job = JI.job_dir(c, name)
    except FileNotFoundError as e:
        bad(e, 404)
    summ = _json.loads((job / "summary.json").read_text()) if (job / "summary.json").exists() else None
    rows = []
    if (job / "codes_removed.csv").exists():
        with open(job / "codes_removed.csv", newline="") as f:
            rows = list(_csv.DictReader(f))
    return {"summary": summ, "total": len(rows), "rows": rows[offset:offset + limit]}


@app.get("/api/jobs/{name}/report")
def job_report(name: str, offset: int = 0, limit: int = Query(300, le=5000)):
    """any stage's result table: the report.csv its job wrote (shown on the job page as it is)"""
    import csv as _csv
    try:
        f = JI.job_dir(cfg(), name) / "report.csv"
    except FileNotFoundError as e:
        bad(e, 404)
    if not f.exists():
        return {"columns": [], "total": 0, "rows": []}
    with open(f, newline="", encoding="utf-8") as fh:
        rd = _csv.reader(fh)
        cols, rows = next(rd, []), list(rd)
    return {"columns": cols, "total": len(rows), "rows": rows[offset:offset + limit]}


def _eval(c: dict, job: Path) -> dict | None:
    from . import evalscore
    return evalscore.load(job / "eval", C.place(c, "preannotation", make=False))


@app.get("/api/jobs/{name}/eval")
def eval_report(name: str, level: str = "token", o: bool = False, bio: bool = False):
    """an evaluation job: eval/summary.json (scores per dataset and label, raw label counts, settings), at token or chunk level;
    tokens: with or without the label O in the metrics, with or without the B- / I- tags (evalscore.as_view)"""
    from . import evalscore
    c = cfg()
    try:
        job = JI.job_dir(c, name)
    except FileNotFoundError as e:
        bad(e, 404)
    d = _eval(c, job) or {"datasets": [], "pending": True}
    if any(not x.get("token") for x in d["datasets"]):       # an old report that could not be counted again
        level = "chunk"
    d = {**d, "level": level, "datasets": [evalscore.as_view(x, level, o, bio) for x in d["datasets"]]}
    for x in d["datasets"]:                                  # a pre-annotation's labels are a pipeline's, not hand-checked: whose
        if x["kind"] == "preannotation" and x.get("path"):
            x["truth_by"] = _made_by(c, Path(x["path"]))
    return d


def _made_by(c: dict, out: Path) -> str | None:
    """the pipeline that predicted a pre-annotation: its _source.json, else the Prediction job that has it as an output"""
    import json as _json
    f = out / "_source.json"
    if f.exists():
        return _json.loads(f.read_text()).get("name")
    name = out.name.removesuffix(".parquet")
    for job in J.all_jobs(c, "prediction")[:300]:
        p = J.info(job).get("params") or {}
        for pk in p.get("pipelines") or [p.get("pipeline") or {}]:
            if isinstance(pk, dict) and name in S.prediction_job_outputs(p, pk.get("name") if p.get("pipelines") else None):
                return pk.get("name")
    return None


def _eval_file(name: str, k: int, suffix: str) -> Path:
    c = cfg()
    job = JI.job_dir(c, name)
    ds = next((d for d in (_eval(c, job) or {}).get("datasets", []) if d["k"] == k), None)
    if ds is None or not (job / "eval" / f"{ds['stem']}{suffix}").exists():
        raise FileNotFoundError(f"{name}: no dataset {k}")
    return job / "eval" / f"{ds['stem']}{suffix}"


@app.get("/api/jobs/{name}/eval/{k}/errors")
def eval_errors(name: str, k: int, status: str = "", label: str = "", q: str = "", offset: int = 0,
                limit: int = Query(200, le=2000)):
    """an evaluation's error list for one dataset (missed / partial / fp / wrong, with the text around it), filtered"""
    import json as _json
    try:
        rows = _json.loads(_eval_file(name, k, "_errors.json").read_text())
    except FileNotFoundError as e:
        bad(e, 404)
    counts = {"status": {}, "label": {}}
    for r in rows:
        counts["status"][r["status"]] = counts["status"].get(r["status"], 0) + 1
        counts["label"][r["label"]] = counts["label"].get(r["label"], 0) + 1
    if status:
        rows = [r for r in rows if r["status"] == status]
    if label:
        rows = [r for r in rows if r["label"] == label or r.get("raw_label") == label]
    if q:
        ql = q.lower()
        rows = [r for r in rows if ql in r["text"].lower() or ql in str(r["doc_id"]).lower()]
    return {"total": len(rows), "counts": counts, "rows": rows[offset:offset + limit]}


@app.get("/api/jobs/{name}/eval/{k}/errors.csv")
def eval_errors_csv(name: str, k: int):
    import csv
    from io import StringIO
    from urllib.parse import quote

    from fastapi.responses import StreamingResponse
    from . import evalscore

    try:
        f = _eval_file(name, k, "_errors.csv")
        with f.open(encoding="utf-8", newline="") as src:
            columns = next(csv.reader(src), [])
    except FileNotFoundError as e:
        bad(e, 404)
    filename = f"{name}_{f.name}"
    if "context" in columns or not {"left", "text", "right"}.issubset(columns):
        return FileResponse(f, filename=filename, media_type="text/csv")

    def lines():
        with f.open(encoding="utf-8", newline="") as src:
            reader = csv.DictReader(src)
            buf = StringIO(newline="")
            writer = csv.DictWriter(buf, fieldnames=[*columns, "context"])
            writer.writeheader()
            for row in reader:
                writer.writerow({**row, "context": evalscore.error_context(row)})
                if buf.tell() >= 65536:
                    yield buf.getvalue()
                    buf.seek(0)
                    buf.truncate()
            if buf.tell():
                yield buf.getvalue()

    quoted = quote(filename)
    disposition = f"attachment; filename*=utf-8''{quoted}" if quoted != filename else f'attachment; filename="{filename}"'
    return StreamingResponse(lines(), media_type="text/csv", headers={"Content-Disposition": disposition})


@app.get("/api/jobs/{name}/eval/{k}/tokens.csv")
def eval_tokens_csv(name: str, k: int):
    """every token of one dataset with its ground-truth and predicted label (04.4's merged_df; begin / end inclusive, labels
    before the map), B- / I- tags in their own columns"""
    import csv as _csv
    import io
    from fastapi.responses import StreamingResponse
    from . import evalscore
    try:
        f = _eval_file(name, k, "_notes.jsonl")
    except FileNotFoundError as e:
        bad(e, 404)
    plain = lambda t: t[2:] if t[:2] in ("B-", "I-") else t   # noqa: E731

    def lines():
        buf = io.StringIO()
        w = _csv.writer(buf)
        w.writerow(["doc_id", "begin", "end", "token", "gt_label", "pred_label", "ner_source", "gt_tag", "pred_tag"])
        for n in evalscore.saved_notes(f):
            w.writerows((n["doc_id"], a, b - 1, n["text"][a:b], plain(g), plain(p), s, g, p) for a, b, g, p, s in (evalscore.token_rows(n) if n["tokens"] else []))
            yield buf.getvalue()
            buf.seek(0); buf.truncate()
        yield buf.getvalue()
    return StreamingResponse(lines(), media_type="text/csv",
                             headers={"Content-Disposition": f'attachment; filename="{name}_{f.name.removesuffix("_notes.jsonl")}_tokens.csv"'})


@app.get("/api/jobs/{name}/eval.xlsx")
def eval_xlsx(name: str, o: bool = False, bio: bool = False):
    """the evaluation report as an Excel workbook (scores, per label, confusion matrices, raw labels, settings; no note text)"""
    from fastapi.responses import Response
    from . import evalxlsx
    c = cfg()
    try:
        job = JI.job_dir(c, name)
    except FileNotFoundError as e:
        bad(e, 404)
    d = _eval(c, job)
    if not d:
        bad(f"{name}: no evaluation yet", 404)
    return Response(evalxlsx.workbook(d, name, o, bio),
                    media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                    headers={"Content-Disposition": f'attachment; filename="{name}_eval.xlsx"'})


_CONLL_INDEX: dict[str, tuple] = {}


def _conll_index(path: Path) -> list[dict]:
    """the notes of a CoNLL file: id, byte range, tokens, entities (cached until the file changes)"""
    import re as _re
    st = path.stat()
    hit = _CONLL_INDEX.get(str(path))
    if hit and hit[0] == (st.st_mtime, st.st_size):
        return hit[1]
    docs, cur, off = [], None, 0
    with open(path, "rb") as f:
        for raw in f:
            if raw.startswith(b"-DOCSTART-"):
                ids = _re.findall(rb"-(\S+)-", raw)
                cur = {"doc_id": (ids[-1].decode() if ids else str(len(docs) + 1)), "off": off, "len": 0, "tokens": 0, "entities": 0}
                docs.append(cur)
            elif cur is None and raw.strip():
                cur = {"doc_id": "1", "off": off, "len": 0, "tokens": 0, "entities": 0}
                docs.append(cur)
            if cur is not None:
                cur["len"] = off + len(raw) - cur["off"]
                parts = raw.split()
                if len(parts) >= 2 and not raw.startswith(b"-DOCSTART-"):
                    cur["tokens"] += 1
                    cur["entities"] += parts[-1].startswith(b"B-")
            off += len(raw)
    _CONLL_INDEX[str(path)] = ((st.st_mtime, st.st_size), docs)
    return docs


def _job_conll(name: str) -> Path:
    """the cleaned CoNLL a code filter job wrote (only inside the app home's data/ and models/)"""
    import json as _json
    c = cfg()
    try:
        job = JI.job_dir(c, name)
    except FileNotFoundError as e:
        bad(e, 404)
    sj = job / "summary.json"
    made = _json.loads(sj.read_text()).get("conll") if sj.exists() else None
    if not made:
        bad(FileNotFoundError("this job wrote no CoNLL (yet)"), 404)
    p = Path(made).resolve()
    if not any(r in p.parents for r in C.layout_roots(c)) or not p.exists():
        bad(FileNotFoundError(f"the CoNLL is gone: {p}"), 404)
    return p


@app.get("/api/jobs/{name}/conll")
def job_conll(name: str, doc: str | None = None, offset: int = 0, limit: int = Query(200, le=2000), codes_only: bool = False):
    """a code filter job's cleaned CoNLL: the list of notes, or one note's sentences [[word, tag], ...]"""
    import csv as _csv
    p = _job_conll(name)
    docs = _conll_index(p)
    if doc is None:
        sel = docs
        if codes_only:
            job = JI.job_dir(cfg(), name)
            with open(job / "codes_removed.csv", newline="") as f:
                ids = {r["doc_id"] for r in _csv.DictReader(f)}
            sel = [d for d in docs if d["doc_id"] in ids]
        return {"path": str(p), "size": p.stat().st_size, "notes": len(docs), "shown": len(sel),
                "list": [{k: d[k] for k in ("doc_id", "tokens", "entities")} for d in sel[offset:offset + limit]]}
    d = next((x for x in docs if x["doc_id"] == doc), None)
    if d is None:
        bad(FileNotFoundError(f"no note {doc}"), 404)
    with open(p, "rb") as f:
        f.seek(d["off"])
        text = f.read(d["len"]).decode("utf-8", errors="replace")
    sents, cur = [], []
    for line in text.splitlines():
        if line.startswith("-DOCSTART-"):
            continue
        parts = line.split()
        if len(parts) >= 2:
            cur.append([parts[0], parts[-1]])
        elif cur:
            sents.append(cur); cur = []
    if cur:
        sents.append(cur)
    return {"doc_id": doc, "sentences": sents}


@app.get("/api/jobs/{name}/conll/file")
def job_conll_file(name: str):
    p = _job_conll(name)
    return FileResponse(p, filename=p.name, media_type="text/plain")


@app.get("/api/jobs/{name}/training")
def training_report(name: str):
    """a training job: eval scores per evaluation, train loss, train_meta.json, eval_report.md (per label), the model"""
    import json as _json
    from deidflow import progress as PG
    from stages.training.train_bert import progress as TP   # Train ModernBERT's log lines
    c = cfg()
    try:
        job = JI.job_dir(c, name)
    except FileNotFoundError as e:
        bad(e, 404)
    P = J.info(job).get("params") or {}
    out = C.place(c, "bert", str(P.get("output") or ""), make=False)
    evals, loss, train = [], [], {}
    log = job / "log.txt"
    for line in (PG.log_lines(log.read_text(errors="replace")) if log.exists() else []):
        m = TP.TRAIN_LOG.match(line)
        if not m:
            continue
        kv = dict(x.split("=", 1) for x in m.group(3).split() if "=" in x)
        num = lambda k: float(kv[k]) if k in kv else None   # noqa: E731
        step = int(m.group(1))
        if "eval_tok_f1" in kv:
            evals.append({"step": step, "epoch": num("epoch"), "loss": num("eval_loss"), "p": num("eval_tok_p"),
                          "r": num("eval_tok_r"), "f1": num("eval_tok_f1")})
        elif "train_runtime" in kv:
            train = {"runtime_s": num("train_runtime"), "train_loss": num("train_loss"), "steps": step}
        elif "loss" in kv:
            loss.append([step, num("loss")])
    # New jobs have their own snapshots. Legacy jobs only have the model folder.
    results = job if "save_best" in P or "final_eval" in P or (job / "train_meta.json").exists() else out
    metadata = results / "train_meta.json"
    meta = _json.loads(metadata.read_text()) if metadata.exists() else None

    def read_report(path):
        rows = []
        if path.exists():
            for line in path.read_text().splitlines():
                cells = [x.strip().strip("*") for x in line.strip().strip("|").split("|")]
                if len(cells) == 6 and cells[0] not in ("label", "---"):
                    rows.append(dict(zip(["label", "support", "found", "r", "p", "f1"], cells)))
        return rows

    model = out / "model"
    lastd = C.place(c, "bert", f"{P.get('output')}_last", make=False)
    last = None
    if meta and meta.get("last_model") and P.get("save_last", True):
        last = {"name": lastd.name, "path": str(lastd / "model"), "ready": (lastd / "model" / "config.json").exists(),
                "epoch": meta.get("last_epoch"), "dev_f1": meta.get("last_dev_tok_f1")}
    ents = sorted({l[2:] for l in (meta or {}).get("labels", []) if l != "O"})
    lm = _json.loads((job / "data" / "label_map.json").read_text()) if (job / "data" / "label_map.json").exists() else None
    return {"output": P.get("output"), "dir": str(out), "evals": evals, "loss": loss, "train": train, "meta": meta,
            "report": read_report(results / "eval_report.md"), "last_report": read_report(results / "eval_report_last.md"),
            "eval_files": [x["name"] if isinstance(x, dict) else x for x in P.get("eval") or []],
            "label_map": lm, "last": last,
            "model": {"path": str(model), "ready": (model / "config.json").exists(),
                      "size_mb": round(sum(f.stat().st_size for f in model.glob("*") if f.is_file()) / 2**20) if model.exists() else 0,
                      "entities": ents, "new_labels": sorted({l[2:] for l in (meta or {}).get("new_labels", []) if l != "O"})}}


@app.get("/api/preannotation/{name}")
def preannotation(name: str, offset: int = 0, limit: int = Query(100, le=1000)):
    import pandas as pd
    import pyarrow.parquet as pq
    c = cfg()
    p = S.app_path(c, "preannotation", name)
    if not F.NAME_RE.match(name) or not p.exists():
        bad(FileNotFoundError(name), 404)
    files = sorted(p.glob("batch_*.parquet"))
    if not files:
        return {"batches": 0, "notes": 0, "rows": []}
    cols = [x for x in ("doc_id", "batch", "length", "ner_chunk", "masked") if x in pq.ParquetFile(files[0]).schema.names]
    df = pd.read_parquet(p, columns=cols)
    rows = []
    for r in df.iloc[offset:offset + limit].itertuples():
        rows.append({"doc_id": str(getattr(r, "doc_id", "")), "batch": int(getattr(r, "batch", 0)),
                     "length": int(getattr(r, "length", 0) or 0), "chunks": len(r.ner_chunk) if "ner_chunk" in cols else None,
                     "masked": " ".join(a["result"] for a in r.masked)[:400] if "masked" in cols else ""})
    return {"batches": len(files), "notes": len(df), "rows": rows}


@app.get("/api/preannotation/{name}/doc/{doc_id}")
def preannotation_doc(name: str, doc_id: str):
    import pandas as pd
    c = cfg()
    p = S.app_path(c, "preannotation", name)
    if not F.NAME_RE.match(name) or not p.exists():
        bad(FileNotFoundError(name), 404)
    df = pd.read_parquet(p)
    hit = df[df.doc_id.astype(str) == doc_id]
    if hit.empty:
        bad(FileNotFoundError(doc_id), 404)
    r = hit.iloc[0]
    return {"doc_id": doc_id, "masked": "\n".join(a["result"] for a in r.masked) if "masked" in df else "",
            "chunks": [{"begin": int(a["begin"]), "end": int(a["end"]), "chunk": a["result"],
                        "entity": dict(a["metadata"]).get("entity"), "confidence": dict(a["metadata"]).get("confidence")}
                       for a in r.ner_chunk]}


# ---------------------------------------------------------------- labels of CoNLL files, label maps

def _artifact_path(kind: str, ref: str, source: str) -> Path:
    c = cfg()
    a = S.artifact(c, kind, ref, source)
    if not a.get("path") or not Path(a["path"]).exists():
        bad(FileNotFoundError(f"{kind} {ref}: no file (yet)"), 404)
    p = Path(a["path"])
    if source == "app" and not any(r in p.resolve().parents for r in C.layout_roots(c)):
        bad(PermissionError(f"{kind} {ref}: outside the app home's models/ and data/"), 403)   # never read elsewhere
    return p


@app.get("/api/labels")
def labels_of(ref: str, source: str = "config", kind: str = "conll"):
    """entity counts per label of a CoNLL, or chunks per label of a pre-annotation (computed once, kept until the file
    changes)"""
    if kind == "preannotation":
        return LBL.preannotation_stats(cfg(), _artifact_path(kind, ref, source))
    if kind != "conll":
        bad(ValueError("labels: CoNLL files and pre-annotations only"))
    return LBL.stats(_artifact_path(kind, ref, source))


@app.get("/api/pipeline-labels")
def pipeline_labels(ref: str, source: str = "config", kind: str = "pipeline"):
    """the labels a pipeline predicts: its NER models' classes + ModernBERT labels, and what it predicted here before"""
    if kind not in ("pipeline", "base_pipeline"):
        bad(ValueError("pipeline-labels: a pipeline or a JSL pipeline"))
    c = cfg()
    return {"ref": ref, **LBL.pipeline_labels(c, S.artifact(c, kind, ref, source))}


@app.get("/api/model-labels")
def model_labels(ref: str, source: str = "config"):
    """the entity labels a ModernBERT model predicts"""
    return {"ref": ref, "labels": LBL.model_labels(_artifact_path("bert", ref, source))}


@app.post("/api/labels/write")
def labels_write(body: dict = Body(...)):
    """{ref, source, label_map, output}: write a mapped copy as the app's CoNLL data/conll/<output>.conll"""
    c = cfg()
    out = str(body.get("output") or "").strip()
    if not F.NAME_RE.match(out):
        bad(ValueError("output name: letters, digits, _ . - only"))
    try:
        m = LBL.clean_map(body.get("label_map"))
    except ValueError as e:
        bad(e)
    if not m:
        bad(ValueError("no label is mapped"))
    src = _artifact_path("conll", str(body.get("ref") or ""), str(body.get("source") or "config"))
    if not S.OUT_NAME_RE.match(out):
        bad(ValueError(f"{out!r}: not a valid name (letters, digits, space _ . -)"))
    dst = C.place(c, "conll", f"{out}.conll")
    if dst.exists() and not body.get("overwrite"):
        bad(ValueError(f"data/conll/{out}.conll exists: pick another name"), 409)
    r = LBL.apply_map(src, dst, m)
    return {**r, "stats": LBL.stats(dst)}


# ---------------------------------------------------------------- rule sets (Build Pipeline's rule stages)

@app.get("/api/rules")
def rules_list():
    u = RU.uses(cfg())
    return {"rules": [{**r, "uses": u.get(r["name"]) or {"flows": [], "pipelines": []}} for r in RU.listing()], "home": str(RU.rules_dir()),
            "options": {t: {k: v[2] for k, v in o.items()} for t, o in RU.OPTIONS.items()}, "example": RU.EXAMPLE}


@app.put("/api/rules/{name}/example")
def rules_example(name: str, body: dict = Body(...)):
    """the model's own example text"""
    try:
        RU.save_example(name, str(body.get("text") or ""))
        return {"example": RU.example(name)}
    except FileNotFoundError as e:
        bad(e, 404)


def _rule_share(name: str) -> Path:
    from . import rulenb
    try:
        return rulenb.make(cfg(), name)
    except ValueError as e:
        bad(e)


@app.get("/api/rules/{name}/notebook")
def rules_notebook(name: str):
    """the model's example notebook, with its results (made and run when something changed)"""
    import json as _json
    return _json.loads((_rule_share(name) / f"{name}.ipynb").read_text(encoding="utf-8"))


@app.get("/api/rules/{name}/download/{what}")
def rules_download(name: str, what: str):
    """what = model (the built Spark model, zipped) | notebook (.ipynb) | zip (the notebook, the saved model, its rule files, example text)"""
    if what not in ("model", "notebook", "zip"):
        bad(ValueError("model, notebook or zip"), 404)
    if what == "model":
        from fastapi.responses import Response
        try:
            return Response(RU.model_zip(name), media_type="application/zip", headers={"Content-Disposition": f'attachment; filename="{name}_model.zip"'})
        except ValueError as e:
            bad(e)
    f = _rule_share(name) / (f"{name}.ipynb" if what == "notebook" else f"{name}.zip")
    return FileResponse(f, filename=f.name, media_type="application/x-ipynb+json" if what == "notebook" else "application/zip")


@app.post("/api/rules/convert")
def rules_convert(body: dict = Body(...)):
    """the editor: {type, content, format, label, options, description, dictionary} -> its YAML, a preview and what is wrong;
    {yaml, to}: a definition in another format of the editor"""
    try:
        if body.get("to"):
            return RU.editable(str(body.get("yaml") or ""), str(body["to"]))
        return RU.convert(body.get("type"), str(body.get("content") or "")[:5_000_000], str(body.get("format") or "auto"), str(body.get("label") or ""),
                          body.get("options"), str(body.get("description") or ""), body.get("dictionary"))
    except ValueError as e:
        bad(e)


@app.get("/api/rules/{name}")
def rules_get(name: str):
    try:
        return RU.get(name)
    except FileNotFoundError as e:
        bad(e, 404)


@app.put("/api/rules/{name}")
def rules_put(name: str, body: dict = Body(...)):
    try:
        to = str(body.get("rename") or "").strip()
        if to and to != name and not body.get("new"):        # saved and renamed, in the flows that use it too
            from . import rename as RN
            if not RU.NAME_RE.match(to):
                raise ValueError("name: letters, digits, _ . - only (up to 64)")
            RN.rename(cfg(), "rule_based", name, "app", to, dry=True)        # checked before anything changes
            RU.save(name, str(body.get("yaml") or ""))
            RN.rename(cfg(), "rule_based", name, "app", to)
        else:
            to = name
            RU.save(name, str(body.get("yaml") or ""), bool(body.get("new")))
        if body.get("example") is not None:
            RU.save_example(to, body["example"])
        return RU.get(to)
    except ValueError as e:
        bad(e)


@app.delete("/api/rules/{name}")
def rules_delete(name: str):
    try:
        return {"deleted": RU.delete(name)}
    except FileNotFoundError as e:
        bad(e, 404)


@app.post("/api/rules/test")
def rules_test(body: dict = Body(...)):
    """{yaml | name, text}: a rule-based model on a text, with the real Spark annotator (server/ruletest.py)"""
    from . import ruletest as RT
    try:
        return RT.test(cfg(), RU.test_job(str(body.get("yaml") or "") or None, body.get("name")), str(body.get("text") or "")[:100000])
    except ValueError as e:
        bad(e)


# ---------------------------------------------------------------- custom pipelines (the Custom Pipeline page)

@app.get("/api/pipelines")
def pipelines_list():
    return {"pipelines": PL.listing(cfg()), "home": str(PL.home())}


@app.get("/api/pipeline-templates")
def pipeline_templates():
    return {"templates": PL.templates()}


@app.post("/api/pipeline-templates")
def pipeline_template_save(body: dict = Body(...)):
    """{label, description, example, stages, replace}, or {label, description, from: a saved pipeline}"""
    c = cfg()
    try:
        if body.get("from"):
            d = PL.get(c, str(body["from"]))
            body = {**body, "stages": d["stages"], "example": d["example"]}
        return PL.save_template(c, body)
    except FileNotFoundError as e:
        bad(e, 404)
    except ValueError as e:
        bad(e)


@app.delete("/api/pipeline-templates/{key}")
def pipeline_template_delete(key: str):
    try:
        PL.delete_template(key)
        return {"deleted": key}
    except FileNotFoundError as e:
        bad(e, 404)


@app.post("/api/pipelines/build")
def pipelines_build(body: dict = Body(...)):
    """{names}: one -> its build job; several -> one job that builds them one after another"""
    c, names = cfg(), [str(n) for n in body.get("names") or []]
    if not names:
        bad(ValueError("no pipeline chosen"))
    try:
        return JI.summary(c, PL.start(c, names[0]) if len(names) == 1 else PL.start_many(c, names))
    except FileNotFoundError as e:
        bad(e, 404)
    except (ValueError, KeyError) as e:
        bad(e)


@app.get("/api/pipelines/{name}")
def pipelines_get(name: str):
    try:
        return PL.get(cfg(), name)
    except FileNotFoundError as e:
        bad(e, 404)
    except ValueError as e:
        bad(e)


@app.put("/api/pipelines/{name}")
def pipelines_save(name: str, body: dict = Body(...)):
    """{stages, example, description, was}: was = the pipeline it is an edit of (null: a new one)"""
    try:
        return PL.save(cfg(), name, body, str(body["was"]) if body.get("was") else None)
    except (ValueError, FileNotFoundError, OSError) as e:
        bad(e)


@app.delete("/api/pipelines/{name}")
def pipelines_delete(name: str):
    try:
        return PL.delete(cfg(), name)
    except FileNotFoundError as e:
        bad(e, 404)
    except ValueError as e:
        bad(e)


@app.post("/api/pipelines/{name}/test")
def pipelines_test(name: str, body: dict = Body(...)):
    """{text}: the built pipeline on a text -> a job; its example.json is the result"""
    c = cfg()
    try:
        return JI.summary(c, PL.test(c, name, str(body.get("text") or "")))
    except FileNotFoundError as e:
        bad(e, 404)
    except ValueError as e:
        bad(e)


@app.post("/api/pipelines/{name}/notebook")
def pipelines_notebook(name: str, body: dict = Body(default={})):
    """{kind: use | build}: that notebook of the pipeline with its results: {notebook}, or {job} that is making it (ask again
    when it is done). use: load the built pipeline and run it; build: the saved stages as code"""
    import json as _json
    from . import pipenb as NB
    c, kind = cfg(), "build" if body.get("kind") == "build" else "use"
    try:
        f = NB.ready(c, name, kind)
        return {"notebook": _json.loads(f.read_text(encoding="utf-8"))} if f else {"job": NB.start(c, name, kind).name}
    except FileNotFoundError as e:
        bad(e, 404)
    except (ValueError, KeyError) as e:
        bad(e)


@app.get("/api/pipelines/{name}/parts")
def pipelines_parts(name: str):
    """every stage of the saved list: annotator, inputs, output, settings, its rules as a file, its model's size here"""
    from . import pipebuild as PB
    try:
        return {"parts": PB.table(cfg(), name)}
    except FileNotFoundError as e:
        bad(e, 404)
    except (ValueError, KeyError) as e:
        bad(e)


def _zip(top: str, entries: list, filename: str):
    from fastapi.responses import StreamingResponse
    from . import pipenb as NB
    return StreamingResponse(NB.stream(top, entries), media_type="application/zip", headers={"Content-Disposition": f'attachment; filename="{filename}"'})


@app.get("/api/pipelines/{name}/parts/{n}/{what}")
def pipelines_part(name: str, n: int, what: str):
    """stage n of the saved list: config (a rule-based model's rules, as its annotator's file) | model (its model folder, zipped)"""
    from fastapi.responses import Response
    from . import pipebuild as PB
    c = cfg()
    try:
        p = PB.params(c, name)
        s = p["stages"][n - 1] if 0 < n <= len(p["stages"]) else {}
        m, own = PB.model_of(p, s), (s.get("args") or {}).get("model")      # own: an annotator by its Models Hub name
        if not (m or (own and what == "model")) or what not in ("config", "model"):
            raise FileNotFoundError("no such file")
        ref = s["model"]["ref"] if m else own
        if what == "config":
            f = PB.config_file(m["rules"]) if m.get("rules") else None
            if not f:
                raise FileNotFoundError(f"{ref} has no rule file")
            return Response(f[1], media_type="text/plain; charset=utf-8", headers={"Content-Disposition": f'attachment; filename="{ref}_{f[0]}"'})
        d = PB.model_folder(c, s, m) if m else PB.hub_folder(c, own)
        if not d:
            raise FileNotFoundError(f"the model of {ref} is not on this machine yet: build the pipeline first")
        return _zip(f"{ref}_model", [(str(f.relative_to(d)), f) for f in sorted(d.rglob("*")) if f.is_file()], f"{ref}_model.zip")
    except FileNotFoundError as e:
        bad(e, 404)
    except (ValueError, KeyError) as e:
        bad(e)


@app.get("/api/pipelines/{name}/download/{what}")
def pipelines_download(name: str, what: str):
    """pipeline (the saved Spark pipeline, with its ModernBERT model if it has one) | notebook (how to use it) | zip (both) |
    build_notebook (how it is built) | build_zip (+ the rule files and the models the Models Hub does not have)"""
    from . import pipebuild as PB
    from . import pipenb as NB
    c = cfg()
    if what not in ("pipeline", "notebook", "zip", "build_notebook", "build_zip"):
        bad(ValueError("pipeline, notebook, zip, build_notebook or build_zip"), 404)
    try:
        build = what.startswith("build_")
        nb = None if what == "pipeline" else NB.ready(c, name, "build" if build else "use")
        if what != "pipeline" and not nb:
            raise ValueError(f"the notebook of {name} is not made yet: open it once (Notebook)")
        if what.endswith("notebook"):
            return FileResponse(nb, filename=nb.name, media_type="application/x-ipynb+json")
        if build:
            p = PB.params(c, name)
            return _zip(f"{name}_build", [(nb.name, nb), *PB.model_files(c, p), ("example.txt", p["text"])], f"{name}_build.zip")
        x = NB.facts(c, name)
        top = f"{name}_pipeline" if what == "pipeline" else name
        return _zip(top if x["bert"] or what == "zip" else "", NB.files(x, nb), f"{top}.zip")
    except FileNotFoundError as e:
        bad(e, 404)
    except (ValueError, KeyError) as e:
        bad(e)


@app.get("/api/columns")
def data_columns(kind: str, ref: str, source: str = "config"):
    """the plain columns of notes / a pre-annotation, with their distinct values (the Data splitter's stratify picker)"""
    a = S.artifact(cfg(), kind, ref, source)
    if not a.get("path") or not Path(a["path"]).exists():
        bad(FileNotFoundError(f"{kind} {ref}: no file"), 404)
    try:
        return {"columns": DV.columns(kind, Path(a["path"]))}
    except (ValueError, OSError) as e:
        bad(e)


@app.get("/api/view")
def view_list(kind: str, ref: str, source: str = "config", offset: int = 0, limit: int = Query(100, le=1000),
              q: str = "", label: str = ""):
    """the data viewer: a notes file's / CoNLL's / pre-annotation's notes, page by page (q = a note id or text, label =
    only notes with that label)"""
    if kind not in DV.KINDS:
        bad(ValueError("the data viewer shows notes, CoNLL files and pre-annotations"))
    p = _artifact_path(kind, ref, source)
    try:
        return {"ref": ref, "source": source, **DV.listing(kind, p, offset, limit, q.strip(), label)}
    except (ValueError, OSError) as e:
        bad(e)


@app.get("/api/view/doc")
def view_doc(kind: str, ref: str, i: int, source: str = "config"):
    """the data viewer: one note's text, its labelled spans and its other columns"""
    if kind not in DV.KINDS:
        bad(ValueError("the data viewer shows notes, CoNLL files and pre-annotations"))
    p = _artifact_path(kind, ref, source)
    try:
        return DV.note(kind, p, i)
    except IndexError as e:
        bad(e, 404)
    except (ValueError, OSError) as e:
        bad(e)


@app.get("/api/info")
def data_info(kind: str, ref: str, source: str = "config"):
    """what the app knows about a data file / model (computed once, kept until it changes)"""
    c = cfg()
    a = S.artifact(c, kind, ref, source)
    try:
        return DI.info(c, kind, a["detail"] if kind in C.BY_NAME else a.get("path"), ref=ref)
    except Exception as e:                                  # noqa: BLE001
        return {"kind": kind, "path": a.get("path"), "facts": [["⚠ cannot read it", str(e)[:300]]], "table": None}


# ---------------------------------------------------------------- flows

def _flow_view(c, name):
    flow = F.load(name)
    derived = F.derive(c, flow, F.load_state(name))
    return {"flow": flow, "derived": derived, "plan": F.plan(flow, derived), "runner": F.runner(c, name)}


@app.get("/api/flows")
def list_flows():
    c = cfg()
    if not F.names():                                    # first start: a starter flow from config.yaml
        F.create(c, "main", True)
    out = []
    for n in F.names():
        f = F.load(n)
        out.append({"name": n, "stages": sum(1 for x in f["nodes"] if x["type"] == "stage"), "saved": f["saved"]})
    return out


@app.post("/api/flows")
def create_flow(body: dict = Body(...)):
    c = cfg()
    try:
        F.create(c, str(body.get("name") or ""), bool(body.get("template", True)))
        return _flow_view(c, body["name"])
    except ValueError as e:
        bad(e)


@app.get("/api/flows/{name}")
def get_flow(name: str):
    c = cfg()
    try:
        return _flow_view(c, name)
    except FileNotFoundError as e:
        bad(e, 404)
    except ValueError as e:
        bad(e)


@app.get("/api/flows/{name}/status")
def flow_status(name: str):
    v = get_flow(name)
    return {k: v[k] for k in ("derived", "plan", "runner")}


@app.put("/api/flows/{name}")
def save_flow(name: str, body: dict = Body(...)):
    c = cfg()
    try:
        F.save(name, body)
        return _flow_view(c, name)
    except ValueError as e:
        bad(e)


@app.get("/api/flows/{name}/yaml", response_class=PlainTextResponse)
def flow_yaml(name: str):
    try:
        return F._path(name).read_text()
    except (ValueError, FileNotFoundError) as e:
        bad(e, 404)


@app.post("/api/flows/{name}/nodes/{nid}/run")
def run_node(name: str, nid: str, existing: str | None = None):
    """existing (Prediction): its outputs hold saved batches -> continue them (default) | replace them"""
    c = cfg()
    if F.runner(c, name):
        bad(ValueError("the whole flow is running: stop it first, or wait"), 409)
    if existing not in (None, "continue", "replace"):
        bad(ValueError("existing: continue or replace"))
    try:
        job = F.run_stage(c, name, nid, existing)
    except (ValueError, FileNotFoundError, KeyError) as e:
        bad(e)
    return JI.summary(c, job)


@app.post("/api/flows/{name}/run")
def run_flow(name: str):
    c = cfg()
    try:
        F.load(name)
    except (ValueError, FileNotFoundError) as e:
        bad(e, 404)
    if F.runner(c, name):
        bad(ValueError("this flow is already running"), 409)
    job = J.start(c, "flow_run", {"flow": name}, f"run flow {name}")
    return JI.summary(c, job)


# ---------------------------------------------------------------- notebooks of a flow (server/notebook.py)

def _nb_job(name: str) -> str | None:
    """the running notebook job of this notebook, if any"""
    for job in J.all_jobs(cfg(), "notebook")[:50]:
        try:
            if J.info(job)["params"].get("file") == name and J.status(job) == "running":
                return job.name
        except Exception:                                    # noqa: BLE001
            pass
    return None


@app.post("/api/flows/{name}/notebook")
def make_notebook(name: str, body: dict = Body(default={})):
    """{suffix}: added to every output name ('' = the flow's own names)"""
    try:
        return NBK.generate(cfg(), name, str(body.get("suffix", "_nb")))
    except FileNotFoundError as e:
        bad(e, 404)
    except (ValueError, KeyError) as e:
        bad(e)


@app.get("/api/jupyter")
def jupyter():
    """JupyterLab next to the app (Docker): is it up, its host port and token (for the app's links to it)"""
    tok = C.HOME / "secrets" / "jupyter_token"
    up = False
    try:
        with socket.create_connection(("127.0.0.1", 8888), timeout=0.3):
            up = True
    except OSError:
        pass
    return {"up": up and tok.exists(), "port": int(os.environ.get("JUPYTER_PUBLIC_PORT") or 8888),
            "token": tok.read_text().strip() if up and tok.exists() else None, "root": str(C.HOME)}


@app.get("/api/notebooks")
def notebooks(flow: str | None = None):
    return [{**x, "job": _nb_job(x["name"])} for x in NBK.listing(flow)]


@app.get("/api/notebooks/{name}")
def notebook(name: str):
    try:
        return {"summary": {**NBK.summary(NBK.path_of(name)), "job": _nb_job(name)}, "notebook": NBK.read(name)}
    except FileNotFoundError as e:
        bad(e, 404)
    except ValueError as e:
        bad(e)


@app.get("/api/notebooks/{name}/file")
def notebook_file(name: str):
    try:
        p = NBK.path_of(name)
    except FileNotFoundError as e:
        bad(e, 404)
    except ValueError as e:
        bad(e)
    return FileResponse(p, filename=p.name, media_type="application/x-ipynb+json")


@app.post("/api/notebooks/{name}/run")
def run_notebook(name: str):
    try:
        NBK.path_of(name)
    except FileNotFoundError as e:
        bad(e, 404)
    except ValueError as e:
        bad(e)
    if _nb_job(name):
        bad(ValueError(f"{name} is running already ({_nb_job(name)})"), 409)
    job = J.start(cfg(), "notebook", {"file": name}, f"notebook {name}")
    return JI.summary(cfg(), job)


@app.delete("/api/notebooks/{name}")
def delete_notebook(name: str):
    if _nb_job(name):
        bad(ValueError(f"{name} is running ({_nb_job(name)}): stop it first"), 409)
    try:
        NBK.delete(name)
    except FileNotFoundError as e:
        bad(e, 404)
    except ValueError as e:
        bad(e)
    return {"ok": True}


# ---------------------------------------------------------------- edit config.yaml

def _cfg_path() -> Path:
    return Path(cfg()["_path"])


@app.get("/api/config/edit")
def config_edit():
    return CE.state(_cfg_path())


@app.put("/api/config/edit")
def config_apply(body: dict = Body(...)):
    """{changes: [{path: [...], value} | {path, delete: true} | {path, rename}], mtime}"""
    try:
        return CE.apply_changes(_cfg_path(), body.get("changes") or [], body.get("mtime"))
    except ValueError as e:
        bad(e, 409 if "changed on disk" in str(e) else 400)


@app.put("/api/config/raw")
def config_raw(body: dict = Body(...)):
    try:
        return CE.save_text(_cfg_path(), str(body.get("text") or ""), body.get("mtime"))
    except ValueError as e:
        bad(e, 409 if "changed on disk" in str(e) else 400)


@app.post("/api/config/restore")
def config_restore(body: dict = Body(...)):
    try:
        return CE.restore(_cfg_path(), str(body.get("name") or ""))
    except ValueError as e:
        bad(e)


@app.post("/api/config/check-paths")
def config_check_paths(body: dict = Body(...)):
    """{paths: [...]} -> where each one points (relative = under work_dir) and whether it exists"""
    c = cfg()
    out = []
    for p in (body.get("paths") or [])[:500]:
        try:
            r = C.resolve(c, str(p)) if str(p).strip() else None
            out.append({"path": p, "resolved": str(r) if r else None, "exists": bool(r and r.exists())})
        except Exception:                                   # noqa: BLE001
            out.append({"path": p, "resolved": None, "exists": False})
    return out


# ---------------------------------------------------------------- library: bring data and models in

@app.get("/api/library")
def library():
    c = cfg()
    its = []
    for i in LB.items():
        p = None if i["kind"] in C.BY_NAME else (C.HOME / i["path"] if not os.path.isabs(i["path"]) else Path(i["path"]))
        its.append({**i, "exists": True if p is None else p.exists(), "abs_path": str(p) if p else None})
    return {"home": str(C.HOME), "kinds": LB.KINDS, "items": its}


@app.put("/api/library/upload/{token}")
async def library_upload(token: str, request: Request, path: str = Query(...)):
    """the browser sends each file as the raw request body (streamed to disk, any size)"""
    if not LB.TOKEN_RE.match(token):
        bad(ValueError("bad upload token"))
    LB.prune_uploads()                                   # uploads no import ever picked up (> 1 day old)
    rel = Path(path)
    if rel.is_absolute() or ".." in rel.parts or not rel.parts:
        bad(ValueError(f"bad file path {path!r}"))
    base = (LB.UPLOADS / token).resolve()
    out = (base / rel).resolve()
    if base not in out.parents:
        bad(ValueError(f"bad file path {path!r}"))
    out.parent.mkdir(parents=True, exist_ok=True)
    n, buf = 0, bytearray()
    with open(out, "wb") as f:
        async for chunk in request.stream():
            buf += chunk
            if len(buf) >= 8 << 20:
                await run_in_threadpool(f.write, bytes(buf)); n += len(buf); buf.clear()
        if buf:
            await run_in_threadpool(f.write, bytes(buf)); n += len(buf)
    return {"path": str(rel), "bytes": n}


@app.get("/api/library/upload/{token}")
def library_upload_status(token: str):
    """what has arrived of an upload: {files: {path: bytes on disk}} (the browser checks this when a proxy drops the
    reply to its PUT)"""
    if not LB.TOKEN_RE.match(token):
        bad(ValueError("bad upload token"))
    base = LB.UPLOADS / token
    return {"files": {str(p.relative_to(base)): p.stat().st_size for p in base.rglob("*") if p.is_file()} if base.is_dir() else {}}


@app.get("/api/downloads")
def downloads_list():
    """downloads.yaml: models and data this repo links to, to import with one click"""
    return LB.downloads(cfg())


@app.post("/api/library/import")
def library_import(body: dict = Body(...)):
    """{kind, name, source: {type: upload|url|s3|hf|path|jsl, ...}, relink_bert}: a fetch job, or (jsl) a name"""
    import re as _re
    c = cfg()
    kind, name, src = body.get("kind"), str(body.get("name") or "").strip(), dict(body.get("source") or {})
    try:
        if kind not in LB.KINDS:
            raise ValueError(f"unknown kind {kind!r}")
        LB.check_new(c, kind, name)
        t = src.get("type")
        if kind == "base_pipeline":
            ref = str(src.get("ref") or "").strip()
            if not _re.match(r"^[A-Za-z0-9_.-]{3,200}$", ref):
                raise ValueError("JSL pretrained pipeline name, e.g. clinical_deidentification_docwise_benchmark_optimized_v2")
            return {"registered": LB.register(kind, name, None, {"type": "jsl"}, ref=ref)}
        if kind == "pretrained":
            from deidflow import pretrained as PT
            return {"registered": LB.register(kind, name, None, {"type": "jsl"}, ref=PT.check(str(src.get("ref") or "").strip()))}
        if t == "url":
            src["urls"] = [u.strip() for u in (src.get("urls") or []) if u.strip()]
            if not src["urls"] or not all(u.startswith(("https://", "http://")) for u in src["urls"]):
                raise ValueError("one or more http(s) URLs, one per line")
        elif t == "s3":
            if not str(src.get("uri") or "").startswith("s3://"):
                raise ValueError("an s3://bucket/prefix URI")
        elif t == "hf":
            if not _re.match(r"^[\w.-]+/[\w.-]+$", str(src.get("repo") or "")):
                raise ValueError("a Hugging Face repo id: organisation/name")
        elif t == "path":
            if not src.get("path"):
                raise ValueError("a path on this machine")
            src["mode"] = "link" if src.get("mode") == "link" and kind not in ("rule_based", "ner") else "copy"
        elif t == "upload":
            if not LB.TOKEN_RE.match(str(src.get("token") or "")) or not (LB.UPLOADS / src["token"]).is_dir():
                raise ValueError("no uploaded files: upload them first")
        else:
            raise ValueError(f"unknown source type {t!r}")
    except ValueError as e:
        bad(e)
    params = {"kind": kind, "name": name, "source": src, "relink_bert": body.get("relink_bert") or None}
    if kind == "rule_based" and body.get("rule_type") in RU.TYPES:
        params["rule_type"] = body["rule_type"]
    job = J.start(c, "fetch", params, f"import {LB.KINDS[kind]['label']} {name} ({src['type']})")
    return JI.summary(c, job)


@app.delete("/api/library/{kind}/{name}")
def library_remove(kind: str, name: str):
    try:
        return LB.remove(kind, name)
    except FileNotFoundError as e:
        bad(e, 404)


@app.post("/api/data/delete")
def data_delete(body: dict = Body(...)):
    """{kind, ref, check}: delete a data file or model the app made (models/, data/); check: only tell what it would do"""
    from . import datadel
    kind, ref = str(body.get("kind") or ""), str(body.get("ref") or "")
    try:
        return datadel.check(cfg(), kind, ref) if body.get("check") else datadel.delete(cfg(), kind, ref)
    except FileNotFoundError as e:
        bad(e, 404)
    except (ValueError, OSError) as e:
        bad(e)


@app.get("/api/library/pipeline/{name}/bert")
def pipeline_bert(name: str):
    c = cfg()
    p = C.named(c, "models", "pipelines").get(name) or C.app_outputs(c, "pipeline").get(name)
    if not p or not p.exists():
        bad(FileNotFoundError(name), 404)
    return {"pipeline": str(p), "stages": LB.bert_stage_paths(p)}


@app.post("/api/library/rename")
def library_rename(body: dict = Body(...)):
    """{kind, ref, source, new, dry}: rename a data file / model, its library entry and the flow boxes that use it
    (server/rename.py); dry = the plan only"""
    try:
        return RN.rename(cfg(), str(body.get("kind") or ""), str(body.get("ref") or ""), str(body.get("source") or "config"),
                         str(body.get("new") or ""), bool(body.get("dry")))
    except (ValueError, FileNotFoundError, OSError) as e:
        bad(e)


@app.post("/api/library/pipeline/{name}/relink")
def pipeline_relink(name: str, body: dict = Body(...)):
    """point the ModernBERT stage of a pipeline in models/pipelines (imported, built, or copied in by hand) at a
    ModernBERT model the app knows, and at this app's vendor/predict_phi.py"""
    c = cfg()
    it = LB.get("pipeline", name)
    p = (C.HOME / it["path"] if not os.path.isabs(it["path"]) else Path(it["path"])) if it else C.app_outputs(c, "pipeline").get(name)
    if not p:
        bad(ValueError(f"no pipeline named {name!r} in models/pipelines"))
    if not any(r in p.resolve().parents for r in C.layout_roots(c)):
        bad(ValueError("a linked pipeline is not the app's copy: import it as a copy first"))
    bert = str(body.get("bert") or "")
    model = C.named(c, "models", "bert").get(bert) or C.trained_models(c).get(bert)
    if not model or not model.exists():
        bad(ValueError(f"no ModernBERT model named {bert!r}"))
    n = LB.relink_pipeline(p, model)
    its = LB.items()
    for x in its:
        if x["kind"] == "pipeline" and x["name"] == name:
            x.pop("note", None)
            x["relinked"] = {"bert": bert, "at": time.strftime("%Y-%m-%d %H:%M:%S")}
    LB._save(its)
    return {"stages": n, "model": str(model), "check": LB.bert_stage_paths(p)}


# ---------------------------------------------------------------- credentials (stored on this machine, never sent back)

@app.get("/api/settings")
def get_settings():
    return LB.settings(cfg())


@app.put("/api/settings/license")
def put_license(body: dict = Body(...)):
    import json as _json
    try:
        return LB.save_license(cfg(), _json.dumps(body))
    except ValueError as e:
        bad(e)


@app.post("/api/settings/update-libs")
def update_libs():
    """install the libraries of the licence's version (steps/update_libs.py); not while a job runs: it may be using them"""
    c = cfg()
    run = [j.name for j in J.all_jobs(c) if J.status(j) == "running"]
    if run:
        bad(ValueError(f"a job is running ({', '.join(run[:3])}): wait for it or stop it first"))
    if not LB.license_status(c)["present"]:
        bad(ValueError("upload the licence first"))
    from . import ruletest as RT
    RT.stop()                                            # the rule editor's test session uses them too
    return JI.summary(c, J.start(c, "update_libs", {}, "update the Spark NLP libraries"))


@app.put("/api/settings/aws")
def put_aws(body: dict = Body(...)):
    try:
        LB.save_aws(body)
    except ValueError as e:
        bad(e)
    return LB.settings(cfg())


@app.put("/api/settings/hf")
def put_hf(body: dict = Body(...)):
    try:
        LB.save_hf(str(body.get("token") or ""))
    except ValueError as e:
        bad(e)
    return LB.settings(cfg())


@app.delete("/api/settings/{which}")
def drop_setting(which: str):
    if which not in ("aws", "hf"):
        bad(ValueError("aws or hf"), 404)
    LB.drop_secret(which)
    return LB.settings(cfg())


# ---------------------------------------------------------------- the web app

@app.get("/api/version")
def version():
    """the web build the server serves now (its index-<hash>.js): a page loaded from an older build offers a reload"""
    import re as _re
    try:
        m = _re.search(r"assets/(index-[^\"']+\.js)", (WEB / "index.html").read_text())
    except OSError:
        m = None
    return {"build": m.group(1) if m else None}


@app.get("/api/{rest:path}")
def api_404(rest: str):
    return JSONResponse({"detail": f"no API /api/{rest}"}, status_code=404)


if (WEB / "assets").exists():
    app.mount("/assets", StaticFiles(directory=WEB / "assets"), name="assets")


@app.get("/{rest:path}")
def spa(rest: str):
    f = (WEB / rest).resolve()
    if rest and WEB in f.parents and f.is_file():
        return FileResponse(f)
    if (WEB / "index.html").exists():                     # always asked again (it names the build's js / css)
        return FileResponse(WEB / "index.html", headers={"Cache-Control": "no-cache"})
    return PlainTextResponse("web app not built: cd web && bun install && bun run build", status_code=503)
