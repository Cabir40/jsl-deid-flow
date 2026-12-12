"""Load config.yaml, resolve its paths, and check which of them exist.

Everything the app keeps lives in one folder, the app home: DEIDFLOW_HOME (default: the app folder itself; /data in
Docker). It holds config.yaml (written from config.default.yaml on the first start), models/ and data/ (one folder per
kind, see LAYOUT: what the app makes, what it imports, and what you copy in by hand), runs/, flows/, secrets/, cache/.
Imports are registered in library.yaml (where they came from); they are merged into the config's data / models
sections, so every step finds them by name like any config.yaml entry. Anything else found in the layout folders is
listed as the app's own (source "app").
"""
from __future__ import annotations

import os
import shutil
import sys
from pathlib import Path

import yaml

from . import pretrained

APP_DIR = Path(__file__).resolve().parents[1]
HOME = Path(os.environ.get("DEIDFLOW_HOME") or APP_DIR).expanduser().resolve()
os.environ["DEIDFLOW_HOME"] = str(HOME)                       # ${DEIDFLOW_HOME} in config values, and for the jobs
DEFAULT_CONFIG = Path(os.environ.get("DEIDFLOW_CONFIG") or HOME / "config.yaml")
TEMPLATE = APP_DIR / "config.default.yaml"
REGISTRY = HOME / "library.yaml"
UPLOADS_ROOT = HOME / "cache" / "uploads"
SECRETS = HOME / "secrets"

# where each kind lives, under models_dir / data_dir of the app home (imports, the app's outputs, folders copied in)
LAYOUT = {"base_pipeline": ("models", "base_pipelines"), "pipeline": ("models", "pipelines"), "bert": ("models", "bert"),
          "ner": ("models", "ner"), "rule_based": ("models", "rule_based"), "guard": ("models", "decision"),
          "phi_guard": ("models", "phi_guard"),
          "notes": ("data", "notes"), "conll": ("data", "conll"), "preannotation": ("data", "preannotation"),
          "alab": ("data", "alab")}

# library kind -> where its entries go in the config
KIND_SECTION = {"notes": ("data", "notes"), "conll": ("data", "conll"), "preannotation": ("data", "preannotation"), "alab": ("data", "alab"),
                "pipeline": ("models", "pipelines"), "bert": ("models", "bert"), "base_pipeline": ("models", "base_pipelines"),
                "guard": ("models", "guards"), "pretrained": ("models", "pretrained"),
                "ner": ("models", "ner"), "phi_guard": ("models", "phi_guards")}
BY_NAME = ("base_pipeline", "pretrained")          # JSL Models Hub names: no file of their own, downloaded on first use


def _expand(v):
    if isinstance(v, str):
        return os.path.expandvars(v)
    if isinstance(v, dict):
        return {k: _expand(x) for k, x in v.items()}
    if isinstance(v, list):
        return [_expand(x) for x in v]
    return v


def _home_path(v, default: str) -> str:
    p = Path(os.path.expanduser(str(v or default)))
    return str(p if p.is_absolute() else HOME / p)


def library_items() -> list[dict]:
    if not REGISTRY.exists():
        return []
    return (yaml.safe_load(REGISTRY.read_text()) or {}).get("items") or []


def load(path: str | Path = DEFAULT_CONFIG) -> dict:
    path = Path(path)
    if not path.exists() and TEMPLATE.exists() and path == DEFAULT_CONFIG:
        path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(TEMPLATE, path)                                # first start on a new machine
    cfg = _expand(yaml.safe_load(path.read_text()) or {})
    cfg["_path"] = str(path.resolve())
    cfg["_home"] = str(HOME)
    cfg["work_dir"] = _home_path(cfg.get("work_dir"), ".")
    cfg["models_dir"] = _home_path(cfg.get("models_dir"), "models")
    cfg["data_dir"] = _home_path(cfg.get("data_dir"), "data")
    cfg["runs_dir"] = _home_path(cfg.get("runs_dir"), "runs")
    cfg["license"] = _home_path(cfg.get("license"), "secrets/license.json")
    cfg["python"] = str(cfg.get("python") or sys.executable)
    cfg.setdefault("spark", {})
    data, models = cfg.setdefault("data", {}) or {}, cfg.setdefault("models", {}) or {}
    cfg["data"], cfg["models"] = data, models
    for sec, sub in KIND_SECTION.values():
        cfg[sec][sub] = dict(cfg[sec].get(sub) or {})
    models["pretrained"] = {**pretrained.BUILT_IN, **models["pretrained"]}
    # the library: imported data and models, by name (a config.yaml entry with the same name wins)
    for it in library_items():
        sec, sub = KIND_SECTION[it["kind"]]
        if it["name"] in cfg[sec][sub]:
            continue
        cfg[sec][sub][it["name"]] = it["ref"] if it["kind"] in BY_NAME else _home_path(it["path"], "")
    if not models.get("guard") and models["guards"]:              # no guard in config.yaml: the newest imported one
        models["guard"] = list(models["guards"].values())[-1]
    if not models.get("guard"):                                    # else the newest folder in models/decision
        found = sorted((p for p in place(cfg, "guard", make=False).glob("*") if p.is_dir() and not p.name.startswith((".", "_"))),
                       key=lambda p: p.stat().st_mtime)
        if found:
            models["guard"] = str(found[-1])
    return cfg


def place(cfg: dict, kind: str, *parts: str, make: bool = True) -> Path:
    """the folder of a kind in the app home (LAYOUT), e.g. place(cfg, "pipeline", name) = models/pipelines/<name>"""
    root, sub = LAYOUT[kind]
    d = Path(cfg[f"{root}_dir"]) / sub
    if make:
        d.mkdir(parents=True, exist_ok=True)
    return d.joinpath(*parts)


def ensure_layout(cfg: dict) -> None:
    """every layout folder exists; the repo's built-in rule sets (presets/rule_based/) are copied in when a model of that
    name is not there yet (one the user made or changed is never replaced)"""
    for kind in LAYOUT:
        place(cfg, kind)
    presets = APP_DIR / "presets" / "rule_based"
    for d in sorted(presets.iterdir()) if presets.is_dir() else []:
        dst = place(cfg, "rule_based", d.name, make=False)
        if d.is_dir() and (d / "rules.yaml").exists() and not dst.exists():
            dst.mkdir(parents=True)
            for f in ("rules.yaml", "example.txt"):
                if (d / f).exists():
                    shutil.copy2(d / f, dst / f)


def resolve(cfg: dict, p: str | Path) -> Path:
    """a path from the config: absolute as is, else relative to work_dir"""
    p = Path(os.path.expanduser(str(p)))
    return p if p.is_absolute() else Path(cfg["work_dir"]) / p


def layout_roots(cfg: dict) -> list[Path]:
    """the folders the app writes to and lists from (a path outside them is never read as an app output)"""
    return [Path(cfg["models_dir"]).resolve(), Path(cfg["data_dir"]).resolve()]


THREAD_DEFAULTS = {"onnx": "auto", "spark_python_workers": 1, "audit": 0, "audit_workers": 0, "train": 0}


def threads(cfg: dict, key: str):
    """a setting of the config's `threads:` section (see config.yaml); missing = its default"""
    t = cfg.get("threads") or {}
    if key == "onnx" and "onnx" not in t:                      # older configs: spark.onnx_threads
        return cfg.get("spark", {}).get("onnx_threads", "auto")
    return t.get(key, THREAD_DEFAULTS[key])


def onnx_threads(cfg: dict) -> str:
    v = str(threads(cfg, "onnx"))
    return str(max(1, (os.cpu_count() or 2) // 2)) if v == "auto" else v


def batch_size(cfg: dict) -> int:
    """notes per Prediction batch (config defaults.preannotation.batch_size): auto = 2 x CPUs, so one batch keeps every CPU busy
    (a batch is cut into at most that many Spark partitions, one note at least each); 0 = no batches: every note at once"""
    v = (cfg.get("defaults") or {}).get("preannotation", {}) or {}
    v = str(v.get("batch_size") if v.get("batch_size") is not None else "auto").strip()
    return int(v) if v.isdigit() else 2 * (os.cpu_count() or 2)


def repartition(cfg: dict) -> int:
    v = str(cfg.get("spark", {}).get("repartition", "auto"))
    return 2 * (os.cpu_count() or 2) if v in ("auto", "0", "None", "") else int(v)


def ram_gb() -> float:
    """the RAM this app may use: the machine's, or a container's memory limit when lower"""
    import psutil
    total = psutil.virtual_memory().total
    for f in ("/sys/fs/cgroup/memory.max", "/sys/fs/cgroup/memory/memory.limit_in_bytes"):
        try:
            v = Path(f).read_text().strip()
            if v.isdigit() and 0 < int(v) < total:
                total = int(v)
            break
        except OSError:
            continue
    return total / 2**30


def driver_memory(cfg: dict) -> str:
    """spark.driver_memory: auto (half of the RAM: the rest is for Spark's Python workers, e.g. ModernBERT, and the machine),
    a share of the RAM (80%), or a size (200G)"""
    v = str((cfg.get("spark") or {}).get("driver_memory") or "auto").strip()
    try:
        share = 50.0 if v.lower() == "auto" else float(v[:-1]) if v.endswith("%") else None
    except ValueError:                                       # "abc%": auto
        share = 50.0
    return f"{max(2, int(ram_gb() * share / 100))}G" if share is not None else v


def spark_params(cfg: dict) -> dict:
    """everything passed to sparknlp_jsl.start: driver memory, master, ONNX threads, then spark.params (wins)"""
    sp = cfg.get("spark", {})
    return {"spark.driver.memory": driver_memory(cfg),
            "spark.master": str(sp.get("master", "local[*]")),
            "spark.jsl.settings.onnx.intraOpNumThreads": onnx_threads(cfg),
            **{k: str(v) for k, v in (sp.get("params") or {}).items()}}


def named(cfg: dict, section: str, sub: str) -> dict[str, Path]:
    """{name: resolved path} of cfg[section][sub], e.g. named(cfg, "data", "conll")"""
    return {k: resolve(cfg, v) for k, v in (cfg.get(section, {}).get(sub) or {}).items()}


SUFFIX = {"notes": (".csv", ".parquet"), "conll": (".conll",), "preannotation": (".parquet",), "alab": (".json",)}


def app_outputs(cfg: dict, kind: str) -> dict[str, Path]:
    """what is in a kind's layout folder, by name: the app's outputs and folders / files copied in by hand
    (imports are listed from library.yaml instead). notes / conll: files (<name>.csv, <name>.conll); pre-annotations:
    <name>.parquet (folder of batch files, or one file) or a folder of parquet files; models: one folder each"""
    d = place(cfg, kind, make=False)
    if not d.exists():
        return {}
    out = {}
    for p in sorted(d.iterdir()):
        if p.name.startswith(("_", ".")) or p.name.endswith(".tmp") or p.name.lower() == "readme.md":
            continue
        if kind in ("notes", "conll", "alab"):
            if p.is_file() and p.suffix.lower() in SUFFIX[kind]:
                out[p.stem] = p
        elif kind == "preannotation":
            if p.suffix == ".parquet" or (p.is_dir() and any(p.glob("*.parquet"))):
                out[p.name.removesuffix(".parquet")] = p
        elif p.is_dir():
            out[p.name] = p
    return out


def trained_models(cfg: dict) -> dict[str, Path]:
    """ModernBERT models in models/bert: <name>/model/config.json (trained by the app: finetune_phi.py saves the model
    there) or <name>/config.json (a Hugging Face folder copied in)"""
    out = {}
    for name, p in app_outputs(cfg, "bert").items():
        if (p / "model" / "config.json").exists():
            out[name] = p / "model"
        elif (p / "config.json").exists():
            out[name] = p
    return out


def check(cfg: dict) -> list[dict]:
    """every path in the config with its status, for the Config page"""
    rows = []

    def add(group, name, value, path=True):
        p = resolve(cfg, value) if path else None
        rows.append({"group": group, "name": name, "value": str(p or value), "exists": (p.exists() if p else None)})

    for k in ("work_dir", "python", "license"):
        add("paths", k, cfg[k])
    for section, sub in (("data", "notes"), ("data", "conll"), ("data", "preannotation"),
                         ("models", "pipelines"), ("models", "bert")):
        for name, v in (cfg.get(section, {}).get(sub) or {}).items():
            add(f"{section}.{sub}", name, v)
    for name, v in (cfg["models"].get("base_pipelines") or {}).items():
        add("models.base_pipelines", name, v, path=False)       # JSL pretrained name, downloaded on first use
    for name, v in (cfg["models"].get("pretrained") or {}).items():
        add("models.pretrained", name, v, path=False)
    if cfg["models"].get("guard"):
        add("models", "guard", cfg["models"]["guard"])
    else:
        rows.append({"group": "models", "name": "guard", "value": "none yet: add a guard model in Data & models", "exists": False})
    return rows
