"""The library: data and models imported into the app home (models/<kind>/<name>/ or data/<kind>/<name>/, see
config.LAYOUT), listed in library.yaml, and the
credentials used to fetch them (secrets/: JSL licence, AWS keys, Hugging Face token; never sent back to the browser).

Imports (upload, URL, s3://, Hugging Face, a path on this machine) run as `fetch` jobs (steps/fetch.py), which end with
`register()`. A Spark pipeline with a ModernBERT stage built on another machine has that machine's paths inside its
pickled function: `relink_pipeline()` points it at a library model and at this app's vendor/predict_phi.py.
"""
from __future__ import annotations

import base64
import json
import os
import re
import shutil
import tarfile
import time
import types
import zipfile
from pathlib import Path

import yaml

from deidflow import config as C

NAME_RE = re.compile(r"^[A-Za-z0-9_.-]{1,80}$")
TOKEN_RE = re.compile(r"^[A-Za-z0-9_-]{6,64}$")
KINDS = {
    "notes": {"label": "notes file", "hint": "CSV or parquet with a text column"},
    "conll": {"label": "CoNLL file", "hint": ".conll (gold format, or token + label)"},
    "alab": {"label": "Annotation Lab JSON", "hint": ".json export with completed text annotations"},
    "preannotation": {"label": "pre-annotation", "hint": "parquet file or folder with ner_chunk and masked columns"},
    "bert": {"label": "ModernBERT model", "hint": "folder with config.json, tokenizer files and weights"},
    "pipeline": {"label": "Spark NLP pipeline", "hint": "saved PipelineModel folder (metadata/ + stages/), zipped or as a folder"},
    "phi_guard": {"label": "PHI Guard model", "hint": "a phi-guard-…-onnx folder: model.onnx, score.py, config.json, note.json, tokenizer.json"},
    "guard": {"label": "nano guard model", "hint": "folder with questions.json, code/inference.py, encoder/, tokenizer/, model.safetensors"},
    "base_pipeline": {"label": "JSL pretrained pipeline", "hint": "a JSL model name, downloaded with the licence on first use"},
    "ner": {"label": "Spark NER model", "hint": "a saved MedicalNerModel / MedicalBertForTokenClassifier folder, or a models/ner folder of the app"},
    "rule_based": {"label": "rule set", "hint": "rules.yaml, a saved rule model, a ContextualParser .json, or regex~LABEL / phrase#LABEL lines"},
    "pretrained": {"label": "pretrained model", "hint": "a JSL Models Hub NER model name, downloaded with the licence on first use"},
}
ARCHIVES = (".zip", ".tar", ".tar.gz", ".tgz")
UPLOADS = C.HOME / "cache" / "uploads"           # files sent by the browser, before their import job
INCOMING = C.HOME / "cache" / "incoming"         # an import job's download, before it moves into models/ or data/


# ---------------------------------------------------------------- registry

def items() -> list[dict]:
    return C.library_items()


def _save(its: list[dict]) -> None:
    C.REGISTRY.parent.mkdir(parents=True, exist_ok=True)
    tmp = C.REGISTRY.with_suffix(".tmp")
    tmp.write_text("# the app's library: data and models brought in with Data & models -> + Add\n"
                   + yaml.safe_dump({"items": its}, sort_keys=False, allow_unicode=True, width=140))
    tmp.replace(C.REGISTRY)


def get(kind: str, name: str) -> dict | None:
    return next((i for i in items() if i["kind"] == kind and i["name"] == name), None)


def prune_uploads(max_age_s: float = 86400) -> int:
    """delete uploads that no import job picked up (an import moves its files away) and that are older than a day"""
    import time
    n = 0
    for d in (UPLOADS.iterdir() if UPLOADS.is_dir() else []):
        try:
            newest = max([p.stat().st_mtime for p in d.rglob("*")] + [d.stat().st_mtime])
            if d.is_dir() and time.time() - newest > max_age_s:
                shutil.rmtree(d, ignore_errors=True)
                n += 1
        except OSError:
            continue
    return n


def check_new(cfg: dict, kind: str, name: str) -> None:
    if kind not in KINDS:
        raise ValueError(f"unknown kind {kind!r}")
    if not NAME_RE.match(name or ""):
        raise ValueError("name: letters, digits, _ . - only (up to 80)")
    what = KINDS[kind]["label"]
    sec, sub = C.KIND_SECTION.get(kind, (None, None))
    if (sec and name in (cfg[sec].get(sub) or {})) or get(kind, name):
        raise ValueError(f"there is already a {what} named {name}")
    if kind in C.LAYOUT and kind not in C.BY_NAME:
        found = C.trained_models(cfg) if kind == "bert" else C.app_outputs(cfg, kind)
        if name in found or C.place(cfg, kind, name, make=False).exists():
            raise ValueError(f"there is already a {what} named {name} in {C.place(cfg, kind, make=False)}")


def size_of(p: Path) -> int:
    if p.is_file():
        return p.stat().st_size
    return sum(f.stat().st_size for f in p.rglob("*") if f.is_file()) if p.exists() else 0


def register(kind: str, name: str, path: Path | None, source: dict, ref: str | None = None, note: str = "") -> dict:
    its = [i for i in items() if not (i["kind"] == kind and i["name"] == name)]
    entry = {"kind": kind, "name": name}
    if kind in C.BY_NAME:
        entry["ref"] = ref
    else:
        p = Path(path).resolve()
        entry["path"] = str(p.relative_to(C.HOME)) if C.HOME in p.parents else str(p)
        entry["size"] = size_of(p)
    entry["source"] = {k: v for k, v in source.items() if k not in ("token", "secret", "key")}
    entry["added"] = time.strftime("%Y-%m-%d %H:%M:%S")
    if note:
        entry["note"] = note
    its.append(entry)
    _save(its)
    return entry


def remove(kind: str, name: str) -> dict:
    it = get(kind, name)
    if not it:
        raise FileNotFoundError(f"{kind} {name}")
    _save([i for i in items() if i is not it and not (i["kind"] == kind and i["name"] == name)])
    deleted = False
    if it.get("path"):
        p = (C.HOME / it["path"]).resolve() if not Path(it["path"]).is_absolute() else Path(it["path"])
        own = C.place(C.load(), kind, name, make=False)
        if p == own or own in p.parents:                      # only what the library itself holds; linked paths stay
            shutil.rmtree(own, ignore_errors=True)
            deleted = True
    return {**it, "files_deleted": deleted}


# ---------------------------------------------------------------- files

def safe_extract(archive: Path, dest: Path) -> None:
    """zip / tar into dest; refuses absolute paths, '..' and links"""
    dest = dest.resolve()

    def ok(name: str) -> Path:
        t = (dest / name).resolve()
        if dest != t and dest not in t.parents:
            raise ValueError(f"{archive.name}: unsafe path in archive: {name}")
        return t
    if archive.name.endswith(".zip"):
        with zipfile.ZipFile(archive) as z:
            for m in z.infolist():
                ok(m.filename)
            z.extractall(dest)
    else:
        with tarfile.open(archive) as t:
            members = []
            for m in t.getmembers():
                if m.issym() or m.islnk() or m.isdev():
                    continue
                ok(m.name)
                members.append(m)
            t.extractall(dest, members=members)


def extract_all(folder: Path, log=print) -> None:
    """unpack every archive under folder (in place), then drop the archives and macOS / Windows debris"""
    for _ in range(3):                                       # archives inside archives
        found = [p for p in folder.rglob("*") if p.is_file() and p.name.lower().endswith(ARCHIVES)]
        if not found:
            break
        for a in found:
            log(f"[fetch] unpacking {a.name}")
            safe_extract(a, a.parent)
            a.unlink()
    for junk in list(folder.rglob("__MACOSX")) + list(folder.rglob(".DS_Store")) + list(folder.rglob("Thumbs.db")):
        shutil.rmtree(junk, ignore_errors=True) if junk.is_dir() else junk.unlink(missing_ok=True)


def _shallowest(paths: list[Path]) -> Path | None:
    return min(paths, key=lambda p: (len(p.parts), str(p))) if paths else None


def find_root(kind: str, folder: Path) -> Path:
    """the file or folder of `kind` inside a downloaded / unpacked folder"""
    files = [p for p in folder.rglob("*") if p.is_file()]
    if kind in ("notes", "conll", "alab"):
        ext = {"notes": (".csv", ".tsv", ".parquet"), "conll": (".conll", ".txt", ".conllu", ".iob"), "alab": (".json",)}[kind]
        hits = [p for p in files if p.suffix.lower() in ext]
        if kind == "notes" and not hits:
            pq = [p for p in folder.rglob("*") if p.is_dir() and any(p.glob("*.parquet"))]
            if pq:
                return _shallowest(pq)
        if len(hits) == 1:
            return hits[0]
        if not hits:
            raise ValueError(f"no {', '.join(ext)} file found")
        raise ValueError(f"{len(hits)} {kind} files found ({', '.join(h.name for h in hits[:5])}…): import them one by one")
    if kind == "preannotation":
        dirs = [p for p in [folder, *folder.rglob("*")] if p.is_dir() and any(p.glob("*.parquet"))]
        if dirs:
            return _shallowest(dirs)
        raise ValueError("no parquet file found")
    if kind == "bert":
        dirs = [p.parent for p in files if p.name == "config.json"
                and any((p.parent / w).exists() for w in ("model.safetensors", "pytorch_model.bin", "model.safetensors.index.json"))]
        if dirs:
            return _shallowest(dirs)
        raise ValueError("no model folder (config.json + model.safetensors / pytorch_model.bin) found")
    if kind == "pipeline":
        dirs = [p for p in [folder, *folder.rglob("*")] if p.is_dir() and (p / "metadata").is_dir() and (p / "stages").is_dir()]
        if dirs:
            return _shallowest(dirs)
        raise ValueError("no Spark pipeline folder (metadata/ + stages/) found")
    if kind == "phi_guard":
        dirs = [p.parent for p in files if p.name == "model.onnx" and (p.parent / "score.py").exists()]
        if len(dirs) > 1:
            raise ValueError(f"{len(dirs)} PHI Guard folders found ({', '.join(sorted(d.name for d in dirs))}): upload them one by one")
        if dirs:
            return dirs[0]
        raise ValueError("no PHI Guard folder (model.onnx + score.py) found")
    if kind == "guard":
        dirs = [p.parent for p in files if p.name == "questions.json" and (p.parent / "code" / "inference.py").exists()]
        if dirs:
            return _shallowest(dirs)
        raise ValueError("no guard model folder (questions.json + code/inference.py) found")
    if kind == "ner":
        dirs = [p.parent for p in files if p.name == "meta.json" and (p.parent / "model" / "metadata").is_dir()]
        if dirs:
            return _shallowest(dirs)
        raise ValueError("no NER model folder (meta.json + model/) found")
    raise ValueError(f"unknown kind {kind}")


def guard_kind(folder: Path, kind: str) -> str:
    """which of the two leak check models an unpacked upload is: phi_guard (model.onnx + score.py) or guard (nano:
    questions.json + code/inference.py); neither: kind as asked (find_root then says what is missing)"""
    if any((p.parent / "score.py").exists() for p in folder.rglob("model.onnx")):
        return "phi_guard"
    if any((p.parent / "code" / "inference.py").exists() for p in folder.rglob("questions.json")):
        return "guard"
    return kind


NER_CLASSES = {"MedicalNerModel": "ner", "MedicalBertForTokenClassifier": "bert_ner"}


def wrap_ner(folder: Path, name: str) -> None:
    """an uploaded saved Spark NER stage (model.write().save(...) in a notebook) -> the app's layout: <x>/meta.json + <x>/model/
    (steps/nermodel.py adds its embeddings and converter when a pipeline is built). An app NER model stays as it is"""
    from server.rules import spark_class
    if any((p.parent / "model" / "metadata").is_dir() for p in folder.rglob("meta.json")):
        return
    hits = [d.parent for d in sorted(folder.rglob("metadata")) if d.is_dir() and spark_class(d.parent) in NER_CLASSES]
    if len(hits) != 1:
        raise ValueError(f"{len(hits)} saved NER models found: upload one (MedicalNerModel or MedicalBertForTokenClassifier; from a trained "
                         "pipeline save its NER stage, e.g. ner_model.stages[-1])")
    from steps.nermodel import prefix
    cls, box = spark_class(hits[0]), folder / "_ner_model"
    box.mkdir()
    (box / "model").mkdir()
    for f in [p for p in hits[0].iterdir() if p != box]:
        shutil.move(str(f), box / "model" / f.name)
    (box / "meta.json").write_text(json.dumps({"type": "spark_stage", "class": cls, "kind": NER_CLASSES[cls], "title": f"uploaded {cls}",
                                               "labels": [], "reads": ["splitter", "token"], "chunk_col": f"{prefix(name)}_chunk"}, indent=1))


# ---------------------------------------------------------------- ModernBERT stage of saved pipelines

def _converter_files(pipeline: Path) -> list[Path]:
    return sorted(pipeline.glob("stages/*AnnotationConverter*/metadata/part-*"))


def bert_stage_paths(pipeline: Path) -> list[dict]:
    """the ModernBERT stage(s) of a saved pipeline and the paths inside them"""
    import cloudpickle
    out = []
    for f in _converter_files(pipeline):
        m = json.loads(f.read_text().splitlines()[0])
        fs = (m.get("paramMap") or {}).get("functionStr")
        if not fs:
            continue
        try:
            fn = cloudpickle.loads(base64.b64decode(fs))
            cells = dict(zip(fn.__code__.co_freevars, [c.cell_contents for c in (fn.__closure__ or ())]))
        except Exception as e:                                  # noqa: BLE001
            out.append({"stage": f.parts[-3], "error": f"cannot read the stage's function: {e}"})
            continue
        out.append({"stage": f.parts[-3], "model_dir": cells.get("model_dir"), "utils_dir": cells.get("utils_dir"),
                    "settings": {k: v for k, v in cells.items() if k not in ("model_dir", "utils_dir")},
                    "ok": bool(cells.get("model_dir") and Path(str(cells["model_dir"])).exists()
                               and cells.get("utils_dir") and (Path(str(cells["utils_dir"])) / "predict_phi.py").exists())})
    return out


def relink_pipeline(pipeline: Path, model_dir: Path, utils_dir: Path = C.APP_DIR / "vendor") -> int:
    """point every ModernBERT stage of a saved pipeline at model_dir and utils_dir (keeps its other settings)"""
    import cloudpickle
    n = 0
    for f in _converter_files(pipeline):
        lines = f.read_text().splitlines()
        m = json.loads(lines[0])
        pm = m.get("paramMap") or {}
        if not pm.get("functionStr"):
            continue
        fn = cloudpickle.loads(base64.b64decode(pm["functionStr"]))
        names = fn.__code__.co_freevars
        if "model_dir" not in names:
            continue
        cells = dict(zip(names, [c.cell_contents for c in fn.__closure__]))
        cells["model_dir"], cells["utils_dir"] = str(model_dir), str(utils_dir)
        fn2 = types.FunctionType(fn.__code__, fn.__globals__, fn.__name__, fn.__defaults__,
                                 tuple(types.CellType(cells[k]) for k in names))
        pm["functionStr"] = base64.b64encode(cloudpickle.dumps(fn2)).decode()
        f.write_text("\n".join([json.dumps(m, separators=(",", ":")), *lines[1:]]) + "\n")
        crc = f.parent / f".{f.name}.crc"                       # Spark / Hadoop checksum of the old content
        crc.unlink(missing_ok=True)
        n += 1
    return n


# ---------------------------------------------------------------- credentials

def _secret(name: str) -> Path:
    C.SECRETS.mkdir(parents=True, exist_ok=True)
    os.chmod(C.SECRETS, 0o700)
    return C.SECRETS / name


def _write_secret(name: str, text: str) -> None:
    p = _secret(name)
    p.write_text(text)
    os.chmod(p, 0o600)


def license_status(cfg: dict) -> dict:
    """present = a licence file with its values filled in (an unfilled copy of license.example.json counts as none)"""
    p = Path(cfg["license"])
    st = {"path": str(p), "present": False, "managed": C.SECRETS in p.resolve().parents}
    if p.exists():
        try:
            k = json.loads(p.read_text())
            ok = all(k.get(x) for x in ("SECRET", "SPARK_NLP_LICENSE"))
            st.update(present=ok, ok=ok, empty=not ok, jsl_version=k.get("JSL_VERSION"), public_version=k.get("PUBLIC_VERSION"),
                      aws=bool(k.get("AWS_ACCESS_KEY_ID")))
        except Exception as e:                                  # noqa: BLE001
            st.update(ok=False, error=f"unreadable: {e}")
    from deidflow import jsllibs
    st["libs"] = jsllibs.status(cfg)                             # the versions the jobs use, and whether they fit the licence
    return st


def save_license(cfg: dict, text: str) -> dict:
    p = Path(cfg["license"])
    if C.SECRETS not in p.resolve().parents:
        raise ValueError(f"config.yaml sets license: {p}; replace that file, or remove the line to keep it in secrets/")
    k = json.loads(text)
    missing = [x for x in ("SECRET", "SPARK_NLP_LICENSE", "JSL_VERSION") if not k.get(x)]
    if missing:
        raise ValueError(f"not a Spark NLP for Healthcare licence JSON (missing {', '.join(missing)})")
    _write_secret(p.name, json.dumps(k, indent=1))
    return license_status(cfg)


def aws_creds() -> dict | None:
    p = C.SECRETS / "aws.json"
    return json.loads(p.read_text()) if p.exists() else None


def save_aws(d: dict) -> None:
    if not d.get("access_key_id") or not d.get("secret_access_key"):
        raise ValueError("access key id and secret access key are needed")
    _write_secret("aws.json", json.dumps({k: d[k] for k in ("access_key_id", "secret_access_key", "session_token", "region")
                                          if d.get(k)}))


def hf_token() -> str | None:
    p = C.SECRETS / "hf_token"
    return p.read_text().strip() if p.exists() else None


def save_hf(token: str) -> None:
    if not (token or "").strip():
        raise ValueError("empty token")
    _write_secret("hf_token", token.strip())


def drop_secret(name: str) -> None:
    (C.SECRETS / {"aws": "aws.json", "hf": "hf_token"}[name]).unlink(missing_ok=True)


def settings(cfg: dict) -> dict:
    a = aws_creds()
    return {"home": str(C.HOME), "license": license_status(cfg),
            "aws": {"present": bool(a), "key": ("…" + a["access_key_id"][-4:]) if a else None, "region": (a or {}).get("region"),
                    "session": bool((a or {}).get("session_token"))},
            "hf": {"present": bool(hf_token())}}


# ---------------------------------------------------------------- downloads.yaml (one-click imports listed in the repo)

def downloads(cfg: dict) -> dict:
    """the entries of <app>/downloads.yaml, checked, each with `added` (already in the library / config.yaml)"""
    import yaml
    f = C.APP_DIR / "downloads.yaml"
    if not f.exists():
        return {"items": [], "file": str(f)}
    try:
        items = (yaml.safe_load(f.read_text()) or {}).get("downloads") or []
    except yaml.YAMLError as e:
        return {"items": [], "file": str(f), "error": f"downloads.yaml is not valid YAML: {str(e)[:200]}"}
    out = []
    for it in items:
        it = dict(it or {})
        kind, name, src = it.get("kind"), str(it.get("name") or ""), dict(it.get("source") or {})
        err = None
        if kind not in KINDS:
            err = f"unknown kind {kind!r}"
        elif not NAME_RE.match(name):
            err = "name: letters, digits, _ . - only"
        elif src.get("type") not in ("url", "hf", "s3", "jsl") or (src.get("type") == "jsl") != (kind in C.BY_NAME):
            err = "source: {type: url | hf | s3} (or jsl for a base_pipeline / pretrained)"
        sec, sub = C.KIND_SECTION.get(kind, ("", "")) if kind in KINDS else ("", "")
        added = bool(kind in KINDS and (name in ((cfg.get(sec) or {}).get(sub) or {}) or get(kind, name)))
        out.append({"name": name, "kind": kind, "source": src, "description": str(it.get("description") or ""),
                    "relink_bert": it.get("relink_bert"), "added": added, "error": err})
    return {"items": out, "file": str(f)}
