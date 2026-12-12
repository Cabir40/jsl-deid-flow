"""The De-identification page: environments (steps/deid_env.py builds them), Snowflake connections (secrets/snowflake/, never sent
back), mappings ({TABLE: {COLUMN: action}} of one database.schema: "" keeps a column, "free_text" sends it through an NLP pipeline,
any other action is a StructuredDeidentification entity) and the runs (steps/deid_run.py, in an environment's Python)."""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import time
from pathlib import Path

from deidflow import config as C
from deidflow import jobs as J

NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$")
# StructuredDeidentification's entities (spark-nlp-jsl 6.4: its documentation), + "" (keep) and "free_text" (the NLP pipeline)
ENTITIES = ["location", "location-other", "street", "hospital", "city", "state", "zip", "country", "contact", "username", "phone", "fax",
            "url", "email", "profession", "name", "doctor", "patient", "first_name", "last_name", "id", "bioid", "age", "organization",
            "healthplan", "medicalrecord", "device", "date", "timestamp", "timestamp_with_timezone", "ssn", "ip", "passport", "dln", "npi",
            "c_card", "iban", "dea"]
ACTIONS = ["", "free_text", *ENTITIES]


def _name(n: str, what: str) -> str:
    n = str(n or "").strip()
    if not NAME.match(n):
        raise ValueError(f"{what} name: letters, digits, _ . - (up to 64), starting with a letter or digit")
    return n


def _write(p: Path, obj, secret: bool = False) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    if secret:
        os.chmod(p.parent, 0o700)
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=1))
    if secret:
        os.chmod(tmp, 0o600)
    tmp.replace(p)


# ---------------------------------------------------------------- environments

def env_root() -> Path:
    return C.HOME / "envs"


def envs() -> list[dict]:
    out = []
    root = env_root()
    for f in sorted(root.glob("*.json")) if root.exists() else []:
        try:
            m = json.loads(f.read_text())
        except ValueError:
            continue
        m["exists"] = Path(m.get("python", "")).exists()
        m["size_gb"] = None
        out.append({k: v for k, v in m.items() if k != "env"})
    return out


def env(name: str) -> dict:
    f = env_root() / f"{_name(name, 'environment')}.json"
    if not f.exists():
        raise FileNotFoundError(f"no environment {name}: build it first")
    m = json.loads(f.read_text())
    if not Path(m["python"]).exists():
        raise FileNotFoundError(f"the environment {name} is gone from {Path(m['python']).parent.parent}: build it again")
    return m


def env_vars(m: dict) -> dict:
    """the variables a job in this environment needs: its Java, its PATH, the CA settings it was built with"""
    return {**m.get("env", {}), "JAVA_HOME": m["java_home"], "PATH": ":".join([*m.get("path_prefix", []), os.environ.get("PATH", "")]),
            "PYTHONNOUSERSITE": "1", "DEIDFLOW_ENV": m["name"], "PYSPARK_PYTHON": m["python"]}      # Spark's workers: the same Python


def build_env(cfg: dict, body: dict) -> Path:
    name = _name(body.get("name"), "environment")
    if any(J.status(j) == "running" and J.info(j)["params"].get("name") == name for j in J.all_jobs(cfg, "deid_env")[:50]):
        raise ValueError(f"the environment {name} is being built")
    if (env_root() / name).exists() and not body.get("rebuild"):
        raise ValueError(f"the environment {name} exists: tick 'build it again' to replace it")
    py, jv = str(body.get("python") or "3.10"), str(body.get("java") or "11")
    if py not in ("3.10", "3.11", "3.12") or jv not in ("8", "11", "17"):
        raise ValueError("Python 3.10, 3.11 or 3.12; Java 8, 11 or 17")
    p = {"name": name, "method": body.get("method") or "auto", "python": py, "java": jv, "ca_bundle": str(body.get("ca_bundle") or "").strip(),
         "truststore": str(body.get("truststore") or "").strip(), "rebuild": bool(body.get("rebuild"))}
    return J.start(cfg, "deid_env", p, f"build environment {name}" + (" (again)" if p["rebuild"] else ""))


def delete_env(cfg: dict, name: str) -> dict:
    name = _name(name, "environment")
    busy = [j.name for j in J.all_jobs(cfg)[:200] if J.status(j) == "running" and j.name.split("_", 1)[-1] in ("deid_env", "deid_run")
            and J.info(j)["params"].get("env" if j.name.endswith("deid_run") else "name") == name]
    if busy:
        raise ValueError(f"job {busy[0]} uses it: wait for it, or stop it")
    d = env_root() / name
    if d.exists() and not (d / ".deidflow_env").exists():
        raise ValueError(f"{d} is not an environment the app built: nothing was deleted")
    shutil.rmtree(d, ignore_errors=True)
    (env_root() / f"{name}.json").unlink(missing_ok=True)
    return {"deleted": name}


def ca_default() -> dict:
    """the machine's CA files, offered on the build form (they hold a company's own CA once IT has added it)"""
    pem = next((p for p in ("/etc/pki/tls/certs/ca-bundle.crt", "/etc/ssl/certs/ca-certificates.crt") if Path(p).exists()), "")
    jks = next((p for p in ("/etc/pki/ca-trust/extracted/java/cacerts", "/etc/ssl/certs/java/cacerts") if Path(p).exists()), "")
    return {"ca_bundle": pem, "truststore": jks}


# ---------------------------------------------------------------- connections: Snowflake (a secret) or a local folder

def _conn_dir() -> Path:
    return C.SECRETS / "snowflake"                           # one JSON per connection (0600): Snowflake's has the token


CONN_KEYS = ("account", "user", "role", "warehouse")


def connections() -> list[dict]:
    d = _conn_dir()
    out = []
    for f in sorted(d.glob("*.json")) if d.exists() else []:
        c = json.loads(f.read_text())
        t = c.get("type") or "snowflake"
        out.append({"name": f.stem, "type": t, **({k: c.get(k, "") for k in CONN_KEYS} if t == "snowflake" else {"path": c.get("path", "")}),
                    "has_token": bool(c.get("password")), "saved": f.stat().st_mtime})
    return out


def save_connection(body: dict) -> dict:
    """{name, type: snowflake | local, account, user, token, role, warehouse | path}"""
    name = _name(body.get("name"), "connection")
    f = _conn_dir() / f"{name}.json"
    old = json.loads(f.read_text()) if f.exists() else {}
    t = body.get("type") or "snowflake"
    if t == "local":
        p = Path(str(body.get("path") or "").strip()).expanduser()
        if not p.is_dir():
            raise ValueError(f"{p}: no such folder on this machine")
        _write(f, {"type": "local", "path": str(p.resolve())}, secret=True)
        return {"name": name, "type": "local", "path": str(p.resolve())}
    if t != "snowflake":
        raise ValueError("type: snowflake or local (S3 / Blob / GCS come later)")
    c = {"type": "snowflake", **{k: str(body.get(k) or "").strip() for k in CONN_KEYS}}
    if not c["account"] or not c["user"]:
        raise ValueError("account and user are needed")
    c["password"] = str(body.get("token") or "").strip() or old.get("password", "")          # empty: keep the saved one
    if not c["password"]:
        raise ValueError("the token (or password) is needed")
    _write(f, c, secret=True)
    return {"name": name, "type": "snowflake", **{k: c[k] for k in CONN_KEYS}, "has_token": True}


def delete_connection(name: str) -> dict:
    (_conn_dir() / f"{_name(name, 'connection')}.json").unlink(missing_ok=True)
    return {"deleted": name}


def connection(name: str) -> dict:
    """a connection with its secret (only for jobs and checks: never to the browser)"""
    f = _conn_dir() / f"{_name(name, 'connection')}.json"
    if not f.exists():
        raise FileNotFoundError(f"no connection {name}")
    return {"type": "snowflake", **json.loads(f.read_text()), "_file": str(f)}


def connection_params(name: str) -> dict:
    c = connection(name)
    return {k: v for k, v in c.items() if v and k not in ("type", "_file")}


ASK = r'''
import json, sys
import snowflake.connector
c = json.load(open(sys.argv[1])); c.pop("type", None); what = sys.argv[2]; a = json.loads(sys.argv[3])
with snowflake.connector.connect(**{k: v for k, v in c.items() if v}, login_timeout=40) as conn, conn.cursor() as cur:
    if what == "test":
        u = cur.execute("SELECT CURRENT_USER(), CURRENT_ROLE(), CURRENT_WAREHOUSE(), CURRENT_VERSION()").fetchone()
        dbs = [r[1] for r in cur.execute("SHOW DATABASES").fetchall()]
        print(json.dumps({"user": u[0], "role": u[1], "warehouse": u[2], "version": u[3], "databases": dbs}))
    elif what == "columns":
        cur.execute(f'SELECT TABLE_NAME, COLUMN_NAME, DATA_TYPE FROM "{a["db"]}".INFORMATION_SCHEMA.COLUMNS WHERE TABLE_SCHEMA = %s '
                    'ORDER BY TABLE_NAME, ORDINAL_POSITION', (a["schema"],))
        out = {}
        for t, col, dt in cur.fetchall():
            out.setdefault(t, []).append([col, dt])
        print(json.dumps(out))
'''


def ask(conn: str, env_name: str, what: str, args: dict | None = None, timeout: int = 120) -> dict:
    """a question to Snowflake, asked by the environment's Python (it has the connector); the token stays in its file"""
    m = env(env_name)
    c = connection(conn)
    if c["type"] == "local":
        p = Path(c["path"])
        if what == "test":
            tabs = sorted(d.name for d in p.iterdir() if d.is_dir() and any(d.glob("*.parquet"))) if p.is_dir() else []
            return {"user": "-", "role": "-", "warehouse": "-", "version": "local folder", "databases": [], "tables": tabs,
                    "ok": p.is_dir()}
        raise ValueError("a local folder has no Snowflake columns to check against")
    f = Path(c["_file"])
    r = subprocess.run([m["python"], "-c", ASK, str(f), what, json.dumps(args or {})], capture_output=True, text=True, timeout=timeout,
                       env={**os.environ, **env_vars(m)})
    if r.returncode:
        msg = (r.stderr or r.stdout).strip().splitlines()
        err = next((x for x in reversed(msg) if "Error" in x or "error" in x), msg[-1] if msg else "failed")
        raise ValueError(f"Snowflake: {err[:400]}")
    return json.loads(r.stdout.strip().splitlines()[-1])


# ---------------------------------------------------------------- mappings

def _map_dir() -> Path:
    return C.HOME / "deid" / "mappings"


def _check_tables(tables) -> dict:
    if not isinstance(tables, dict) or not tables or not all(isinstance(v, dict) for v in tables.values()):
        raise ValueError('a mapping is {"TABLE": {"COLUMN": "action", ...}, ...}')
    for t, cols in tables.items():
        for c, v in cols.items():
            if not isinstance(v, str):
                raise ValueError(f"{t}.{c}: the action must be a text (\"\", \"id\", \"free_text\" …), not {v!r}")
    return tables


def summary(m: dict) -> dict:
    acts: dict[str, int] = {}
    unknown: dict[str, list] = {}
    for t, cols in m["tables"].items():
        for c, v in cols.items():
            acts[v] = acts.get(v, 0) + 1
            if v not in ACTIONS:
                unknown.setdefault(v, []).append(f"{t}.{c}")
    return {"tables": len(m["tables"]), "columns": sum(len(c) for c in m["tables"].values()), "actions": acts,
            "free_text_tables": sorted(t for t, cols in m["tables"].items() if "free_text" in cols.values()),
            "unknown": {k: v[:20] for k, v in unknown.items()}}


def mappings() -> list[dict]:
    d = _map_dir()
    out = []
    for f in sorted(d.glob("*.json")) if d.exists() else []:
        m = json.loads(f.read_text())
        out.append({"name": f.stem, "database": m["database"], "schema": m["schema"], "source": m.get("source"), "saved": m.get("saved"), **summary(m)})
    return out


def get_mapping(name: str) -> dict:
    f = _map_dir() / f"{_name(name, 'mapping')}.json"
    if not f.exists():
        raise FileNotFoundError(f"no mapping {name}")
    m = json.loads(f.read_text())
    return {"name": name, **m, "summary": summary(m)}


def save_mapping(body: dict) -> dict:
    """{name, database, schema, tables | text (the JSON) | path (a file on this machine) | url (a download link)}"""
    name = _name(body.get("name"), "mapping")
    db, sc = str(body.get("database") or "").strip().upper(), str(body.get("schema") or "").strip().upper()
    for what, v in (("database", db), ("schema", sc)):
        if not v:
            raise ValueError(f"{what} is empty: type the Snowflake {what} these tables are in (the grey text is only an example)")
        if not re.fullmatch(r"[A-Z0-9_$]+", v):
            raise ValueError(f"{what} {v!r}: a Snowflake name (letters, digits, _ $)")
    src = None
    if body.get("tables") is not None:
        tables = body["tables"]
    elif body.get("url"):
        import urllib.request
        u = str(body["url"]).strip()
        if not u.startswith(("http://", "https://")):
            raise ValueError("a link: http:// or https://")
        with urllib.request.urlopen(u, timeout=60) as r:
            raw = r.read(50 * 2**20 + 1)
        if len(raw) > 50 * 2**20:
            raise ValueError("the mapping is over 50 MB")
        try:
            tables, src = json.loads(raw.decode("utf-8-sig")), u
        except ValueError as e:
            raise ValueError(f"the link gives no JSON mapping: {e}")
    elif body.get("path"):
        p = Path(str(body["path"])).expanduser()
        if not p.is_file():
            raise ValueError(f"{p}: no such file")
        tables, src = json.loads(p.read_text()), str(p)
    else:
        try:
            tables = json.loads(body.get("text") or "")
        except ValueError as e:
            raise ValueError(f"not valid JSON: {e}")
    m = {"database": db, "schema": sc, "tables": _check_tables(tables), "source": src or body.get("source"), "saved": time.time()}
    _write(_map_dir() / f"{name}.json", m)
    return get_mapping(name)


def delete_mapping(name: str) -> dict:
    (_map_dir() / f"{_name(name, 'mapping')}.json").unlink(missing_ok=True)
    return {"deleted": name}


def table_info(name: str, conn: str, env_name: str) -> dict:
    mapping = get_mapping(name)
    source = connection(conn)
    runtime = env(env_name)
    script = C.APP_DIR / "steps" / "deidtools" / "table_info.py"
    args = {"database": mapping["database"], "schema": mapping["schema"], "tables": list(mapping["tables"])}
    try:
        proc = subprocess.run([runtime["python"], str(script), source["_file"]], input=json.dumps(args),
                              capture_output=True, text=True, timeout=120, env={**os.environ, **env_vars(runtime)})
    except subprocess.TimeoutExpired:
        raise ValueError("Table info timed out after 120 seconds. Check the source and retry.") from None
    if proc.returncode:
        raise ValueError("Unable to read table info. Test the connection and check metadata access in the selected environment.")
    tables = json.loads(proc.stdout.strip().splitlines()[-1])
    for table, stats in tables.items():
        names = stats.pop("names", None)
        if names is None:
            continue
        mapped = set(mapping["tables"][table])
        actual = set(names)
        stats.update(columns=len(names), source_only=sorted(actual - mapped), mapping_only=sorted(mapped - actual))
    return {"tables": tables, "updated": time.time()}


def check_mapping(name: str, conn: str, env_name: str) -> dict:
    """the mapping against Snowflake's INFORMATION_SCHEMA: tables and columns missing on either side (a column only in
    Snowflake stops a run of its table)"""
    m = get_mapping(name)
    sf = ask(conn, env_name, "columns", {"db": m["database"], "schema": m["schema"]})
    out = []
    for t, cols in m["tables"].items():
        have = [c for c, _dt in sf.get(t, [])]
        out.append({"table": t, "in_snowflake": t in sf, "unmapped": [c for c in have if c not in cols],
                    "not_in_snowflake": [c for c in cols if t in sf and c not in have], "columns": len(have)})
    return {"tables": out, "only_in_snowflake": sorted(t for t in sf if t not in m["tables"])}


# ---------------------------------------------------------------- runs, tries and bundles: one config.json for deid_job.py

def pipeline_dir(cfg: dict, name: str) -> Path:
    d = {**C.named(cfg, "models", "pipelines"), **C.app_outputs(cfg, "pipeline")}.get(name)
    if not d or not Path(d).exists():
        raise FileNotFoundError(f"no pipeline {name}")
    return Path(d)


def run_params(cfg: dict, body: dict) -> dict:
    """the form -> a run's checked settings (the same for a run, a try and a bundle)"""
    mp = get_mapping(str(body.get("mapping") or ""))
    tables = [t for t in (body.get("tables") or []) if t]
    bad = [t for t in tables if t not in mp["tables"]]
    if bad:
        raise ValueError(f"not in the mapping: {', '.join(bad)}")
    src = connection(str(body.get("source") or ""))
    extract = body.get("extract") or "keep"
    if src["type"] == "local":
        extract = "skip"
    elif extract not in ("skip", "keep", "fresh"):
        raise ValueError("extract: skip, keep or fresh")
    picked = tables or list(mp["tables"])
    free = [t for t in picked if "free_text" in mp["tables"][t].values()]
    pipe = str(body.get("pipeline") or "")
    if free and body.get("deidentify", True) and not pipe:
        raise ValueError(f"{len(free)} table(s) have free_text columns ({', '.join(free[:3])}{' …' if len(free) > 3 else ''}): choose a pipeline for them")
    if pipe:
        pipeline_dir(cfg, pipe)
    text_col = body.get("text_col") or "both"
    if text_col not in ("both", "obfuscated", "masked"):
        raise ValueError("free text output: both, obfuscated or masked")
    num = lambda k, d: int(body[k]) if str(body.get(k, "")).strip() not in ("", "None") else d   # noqa: E731
    target = str(body.get("target") or "").strip() or str(Path(cfg["data_dir"]) / "deid" / mp["database"] / mp["schema"])
    return {"source": str(body.get("source")), "source_type": src["type"], "mapping": mp["name"], "tables": tables, "extract": extract,
            "extract_method": body.get("extract_method") or "unload", "target": target, "deidentify": bool(body.get("deidentify", True)),
            "files_per_batch": num("files_per_batch", 0), "seed": num("seed", 10), "days": num("days", 14), "seconds": num("seconds", 1209600),
            "ref_source": body.get("ref_source") or "faker", "unnormalized_date_mode": body.get("unnormalized_date_mode") or "mask",
            "pipeline": pipe, "text_col": text_col, "blob_to_text": bool(body.get("blob_to_text", True))}


def job_config(cfg: dict, p: dict, here: Path, bundle: bool = False) -> tuple[dict, dict]:
    """a run's settings -> (config.json for deid_job.py, {path in the bundle: file or folder on this machine} to copy);
    in the app (bundle False) every path is this machine's, the token comes from the connection's secret file"""
    mp = get_mapping(p["mapping"])
    files = {}
    src = connection(p["source"])
    conf = {"database": mp["database"], "schema": mp["schema"], "tables": p["tables"], "extract": p["extract"],
            "extract_method": p["extract_method"], "deidentify": p["deidentify"], "files_per_batch": p["files_per_batch"],
            "deid": {k: p[k] for k in ("seed", "days", "seconds", "ref_source", "unnormalized_date_mode")},
            "blob_to_text": p["blob_to_text"], "spark": {"driver_memory": str((cfg.get("spark") or {}).get("driver_memory") or "auto")}}
    lic = Path(cfg["license"])
    (here / "mapping.json").write_text(json.dumps(mp["tables"], indent=1))
    if bundle:
        conf.update({"license": "license.json", "mapping": "mapping.json", "target": "output/deid", "extract_dir": "output/extracted"})
        files["license.json"] = lic
        if src["type"] == "snowflake":
            conf["snowflake"] = {**{k: src.get(k, "") for k in CONN_KEYS}, "secrets_file": "snowflake_secret.json", "token_env": "SNOWFLAKE_TOKEN"}
        else:
            conf["extract_dir"], conf["extract"] = "input", "skip"
    else:
        conf.update({"license": str(lic), "mapping": str(here / "mapping.json"), "target": p["target"],
                     "extract_dir": src["path"] if src["type"] == "local" else str(Path(cfg["data_dir"]) / "snowflake" / mp["database"] / mp["schema"])})
        conf["spark"]["params"] = {k: str(v) for k, v in ((cfg.get("spark") or {}).get("params") or {}).items()}
        if src["type"] == "snowflake":
            conf["snowflake"] = {**{k: src.get(k, "") for k in CONN_KEYS}, "secrets_file": src["_file"]}
    if p["pipeline"]:
        from . import library as LB
        pdir = pipeline_dir(cfg, p["pipeline"])
        bert = [x for x in LB.bert_stage_paths(pdir) if x.get("model_dir")]
        if bundle:
            conf["pipeline"] = {"path": "pipeline", "text_col": p["text_col"]}
            files["pipeline"] = pdir
            if bert:
                conf["pipeline"].update({"bert_model": "bert_model", "bert_utils": "vendor"})
                files["bert_model"], files["vendor/predict_phi.py"] = Path(bert[0]["model_dir"]), C.APP_DIR / "vendor" / "predict_phi.py"
        else:
            conf["pipeline"] = {"path": str(pdir), "text_col": p["text_col"]}
    return conf, files


def _label(p: dict, what: str) -> str:
    mp = get_mapping(p["mapping"])
    n = len(p["tables"]) or len(mp["tables"])
    return f"{what} {mp['database']}.{mp['schema']} · {', '.join(p['tables'][:3]) + (' …' if len(p['tables']) > 3 else '') if p['tables'] else f'all {n} tables'} · {p['source']}"


def start_run(cfg: dict, body: dict) -> Path:
    m = env(str(body.get("env") or ""))
    p = {**run_params(cfg, body), "env": m["name"]}
    what = "extract + de-identify" if p["deidentify"] and p["extract"] != "skip" else "de-identify" if p["deidentify"] else "extract"
    return J.start(cfg, "deid_run", p, _label(p, what), python=m["python"], env=env_vars(m))


def start_try(cfg: dict, body: dict) -> Path:
    """a few rows of one table, before / after (nothing is written but the job's preview.json)"""
    m = env(str(body.get("env") or ""))
    p = {**run_params(cfg, {**body, "tables": [body.get("table")]}), "env": m["name"], "preview": max(1, min(int(body.get("rows") or 10), 500))}
    return J.start(cfg, "deid_run", p, f"try {p['tables'][0]} · {p['preview']} rows · {p['source']}", python=m["python"], env=env_vars(m))


def start_bundle(cfg: dict, body: dict) -> Path:
    """what: script (everything but the pipeline) | pipeline (pipeline/ + bert_model/, to unzip next to the script)"""
    p = {**run_params(cfg, body), "what": "pipeline" if body.get("what") == "pipeline" else "script"}
    if p["what"] == "pipeline" and not p["pipeline"]:
        raise ValueError("choose a pipeline first")
    return J.start(cfg, "deid_bundle", p, f"pipeline zip {p['pipeline']}" if p["what"] == "pipeline" else _label(p, "script bundle"))
