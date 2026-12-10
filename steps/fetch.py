"""Import job: bring a data file or model into the app home (models/... or data/..., config.LAYOUT) and register it
in library.yaml.

params: rule_type (rule sets: only this type), kind, name, source {type: upload | url | s3 | hf | path, ...}, relink_bert (pipelines: library / config name
        of the ModernBERT model their ModernBERT stage should use)

  upload  files already sent to cache/uploads/<token>/ by the browser
  url     urls: [https://...]; several files keep their folder layout under the URLs' common prefix; archives unpack
  s3      uri: s3://bucket/prefix (credentials: secrets/aws.json, else the machine's AWS profile / environment)
  hf      repo: org/name, revision (optional); token: secrets/hf_token
  path    path on this machine, mode: copy (into the library) | link (use it where it is)
"""
from __future__ import annotations

import os
import shutil
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

from steps.common import C, load_job

job, P, cfg = load_job()
from server import library as L  # noqa: E402

kind, name, src = P["kind"], P["name"], P["source"]
dest = C.place(cfg, kind, name)                       # models/<kind>/<name>/ or data/<kind>/<name>/ (config.LAYOUT)
tmp = L.INCOMING / job.name
tmp.mkdir(parents=True, exist_ok=True)


def gb(n: float) -> str:
    return f"{n / 2**30:.2f} GB" if n >= 2**28 else f"{n / 2**20:.1f} MB"


class Meter:
    """prints `[fetch] done/total` at most every 3 s (the app's progress bar reads it)"""
    def __init__(self, total: int, files: int):
        self.total, self.files, self.done, self.t = total, files, 0, 0.0

    def add(self, n: int, label: str = "", i: int = 0):
        self.done += n
        if time.time() - self.t > 3 or (self.total and self.done >= self.total):
            self.t = time.time()
            tot = f" / {gb(self.total)}" if self.total else ""
            print(f"[fetch] {gb(self.done)}{tot} | file {i}/{self.files} {label}", flush=True)


def download_urls(urls: list[str]) -> None:
    urls = [u.strip() for u in urls if u.strip()]
    if not urls:
        raise ValueError("no URL")
    paths = [urllib.parse.urlparse(u).path for u in urls]
    prefix = os.path.commonpath([os.path.dirname(p) for p in paths]) if len(paths) > 1 else os.path.dirname(paths[0])
    sizes = []
    for u in urls:                                         # sizes first, for the progress bar
        try:
            with urllib.request.urlopen(urllib.request.Request(u, method="HEAD"), timeout=30) as r:
                sizes.append(int(r.headers.get("Content-Length") or 0))
        except Exception:                                      # noqa: BLE001  (HEAD not allowed: size unknown)
            sizes.append(0)
    m = Meter(sum(sizes), len(urls))
    for i, (u, p) in enumerate(zip(urls, paths), 1):
        rel = urllib.parse.unquote(os.path.relpath(p, prefix) if prefix else os.path.basename(p)) or "download"
        out = (tmp / rel).resolve()
        if tmp.resolve() not in out.parents:
            raise ValueError(f"bad path from URL: {u}")
        out.parent.mkdir(parents=True, exist_ok=True)
        print(f"[fetch] {i}/{len(urls)} {rel}", flush=True)
        with urllib.request.urlopen(u, timeout=60) as r, open(out, "wb") as f:
            while chunk := r.read(1 << 20):
                f.write(chunk); m.add(len(chunk), rel, i)


def download_s3(uri: str) -> None:
    import boto3
    u = urllib.parse.urlparse(uri)
    if u.scheme != "s3" or not u.netloc:
        raise ValueError("expected s3://bucket/prefix")
    bucket, prefix = u.netloc, u.path.lstrip("/")
    creds = L.aws_creds()
    sess = boto3.Session(aws_access_key_id=creds["access_key_id"], aws_secret_access_key=creds["secret_access_key"],
                         aws_session_token=creds.get("session_token"), region_name=creds.get("region")) if creds else boto3.Session()
    s3 = sess.client("s3")
    objs = [o for page in s3.get_paginator("list_objects_v2").paginate(Bucket=bucket, Prefix=prefix) for o in page.get("Contents", [])
            if not o["Key"].endswith("/")]
    if not objs:
        raise ValueError(f"nothing under {uri} (or no permission to list it)")
    base = prefix if prefix.endswith("/") or len(objs) > 1 else os.path.dirname(prefix)
    m = Meter(sum(o["Size"] for o in objs), len(objs))
    for i, o in enumerate(objs, 1):
        rel = os.path.relpath(o["Key"], base) if base else o["Key"]
        out = tmp / rel
        out.parent.mkdir(parents=True, exist_ok=True)
        print(f"[fetch] {i}/{len(objs)} {rel}", flush=True)
        s3.download_file(bucket, o["Key"], str(out), Callback=lambda n, rel=rel, i=i: m.add(n, rel, i))


def download_hf(repo: str, revision: str | None) -> None:
    from huggingface_hub import snapshot_download
    print(f"[fetch] Hugging Face {repo}" + (f" @ {revision}" if revision else ""), flush=True)
    snapshot_download(repo_id=repo, revision=revision or None, local_dir=str(tmp), token=L.hf_token())


try:
    t = src["type"]
    print(f"import {kind} '{name}' from {t}", flush=True)
    if t == "upload":
        up = L.UPLOADS / src["token"]
        if not up.is_dir():
            raise ValueError("the uploaded files are gone; upload again")
        for f in up.iterdir():
            shutil.move(str(f), tmp / f.name)
        shutil.rmtree(up, ignore_errors=True)
    elif t == "url":
        download_urls(src["urls"])
    elif t == "s3":
        download_s3(src["uri"])
    elif t == "hf":
        download_hf(src["repo"], src.get("revision"))
    elif t == "path":
        p = Path(os.path.expanduser(src["path"])).resolve()
        if not p.exists():
            raise ValueError(f"not found on this machine: {p}")
        if src.get("mode") == "link":
            root = L.find_root(kind, p) if p.is_dir() else p
            shutil.rmtree(tmp, ignore_errors=True)
            note = ""
            if kind == "pipeline":
                st = L.bert_stage_paths(root)
                if st and not all(s.get("ok") for s in st):
                    note = "has a ModernBERT stage with paths of another machine: import it as a copy to relink it"
                    print("[fetch] WARNING:", note, flush=True)
            e = L.register(kind, name, root, src, note=note)
            print(f"[fetch] linked {root} ({gb(e['size'])})\n\nDONE", flush=True)
            sys.exit(0)
        print(f"[fetch] copying {p}", flush=True)
        (shutil.copytree(p, tmp / p.name) if p.is_dir() else shutil.copy2(p, tmp / p.name))
    else:
        raise ValueError(f"unknown source type {t}")

    L.extract_all(tmp)
    if kind == "rule_based":                               # rule sets live in models/rule_based, not in the library list
        from server import rules as RU
        made = RU.from_files(tmp, name, P.get("rule_type"))
        shutil.rmtree(tmp, ignore_errors=True)
        print(f"[fetch] rule_based '{name}' -> {', '.join(made)} in {RU.rules_dir()}\n\nDONE", flush=True)
        sys.exit(0)
    if kind in ("guard", "phi_guard"):                     # uploaded on the other leak check's page: filed where it belongs
        real = L.guard_kind(tmp, kind)
        if real != kind:
            L.check_new(cfg, real, name)
            print(f"[fetch] this is a {L.KINDS[real]['label']}", flush=True)
            kind, dest = real, C.place(cfg, real, name)
    if kind == "ner":
        L.wrap_ner(tmp, name)
    root = L.find_root(kind, tmp)
    if dest.exists():
        shutil.rmtree(dest)
    dest.mkdir(parents=True)
    final = dest / root.name if root.is_file() or root != tmp else dest
    if root == tmp:
        for f in tmp.iterdir():
            shutil.move(str(f), dest / f.name)
    else:
        shutil.move(str(root), final)
    shutil.rmtree(tmp, ignore_errors=True)

    note = ""
    if kind == "pipeline":
        stages = L.bert_stage_paths(final)
        if stages:
            print(f"[fetch] ModernBERT stage: built with model {stages[0].get('model_dir')}", flush=True)
            bert = P.get("relink_bert")
            if bert:
                model = C.named(cfg, "models", "bert").get(bert) or C.trained_models(cfg).get(bert)
                if not model:
                    raise ValueError(f"relink: no ModernBERT model named {bert} in the library")
                n = L.relink_pipeline(final, model)
                print(f"[fetch] relinked {n} ModernBERT stage(s) -> {model} (+ {C.APP_DIR / 'vendor'}/predict_phi.py)", flush=True)
            elif not all(s.get("ok") for s in stages):
                note = "its ModernBERT stage points to another machine's model: relink it to a library ModernBERT model"
                print("[fetch] WARNING:", note, flush=True)
    e = L.register(kind, name, final, src, note=note)
    if kind == "conll":
        from server import labels as LBL
        st = LBL.stats(final)                            # its labels, kept for the app
        print(f"[fetch] labels: " + ", ".join(f"{k} {v}" for k, v in list(st["labels"].items())[:12]), flush=True)
    try:                                                     # keep what the app knows about it (info panels)
        from server import datainfo as _DI
        _DI.info(cfg, kind, final)
    except Exception as _e:                                   # noqa: BLE001
        print("info:", _e, flush=True)
    print(f"[fetch] {kind} '{name}' -> {final} ({gb(e['size'])})\n\nDONE", flush=True)
except Exception as e:                                         # noqa: BLE001
    shutil.rmtree(tmp, ignore_errors=True)
    print(f"[fetch] failed: {type(e).__name__}: {e}", flush=True)
    raise
