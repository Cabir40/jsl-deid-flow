"""Update the app from git (a local install: a git checkout run with run.sh): fetch, show the new commits, pull them
(fast-forward only), rebuild the web app and restart the server. Never while a job runs (it is reading the code), never
over local changes to tracked files. In Docker the app is no git checkout: rebuild the image there."""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

from deidflow import config as C
from deidflow import jobs as J

APP = C.APP_DIR
_lock = threading.Lock()
_fetched = {"t": 0.0, "error": None}
FETCH_EVERY = 600                                            # s: a check fetches at most this often (unless asked)


def _git(*args: str, timeout: int = 60) -> str:
    r = subprocess.run(["git", "-C", str(APP), *args], capture_output=True, text=True, timeout=timeout,
                       env={**os.environ, "GIT_TERMINAL_PROMPT": "0"})   # never waits for a password
    if r.returncode:
        raise RuntimeError((r.stderr or r.stdout).strip().splitlines()[-1] if (r.stderr or r.stdout).strip() else f"git {args[0]} failed")
    return r.stdout.strip()


def _commits(rng: str, n: int = 50) -> list[dict]:
    out = _git("log", "--format=%h%x09%ct%x09%an%x09%s", "-n", str(n), rng)
    return [dict(zip(("hash", "time", "author", "subject"), (h, int(t), a, s))) for h, t, a, s in (x.split("\t", 3) for x in out.splitlines() if x)]


def status(fetch: bool = False) -> dict:
    """{git, docker, branch, head, upstream, behind, ahead, new (commits), dirty (tracked files changed here), running, fetched, error}"""
    if not (APP / ".git").exists() or not shutil.which("git"):
        return {"git": False, "docker": Path("/.dockerenv").exists(), "why": "this app is not a git checkout" + (" (Docker)" if Path("/.dockerenv").exists() else "")}
    with _lock:
        if fetch or time.time() - _fetched["t"] > FETCH_EVERY:
            try:
                _git("fetch", "--quiet", timeout=90)
                _fetched["error"] = None
            except (RuntimeError, subprocess.TimeoutExpired) as e:
                _fetched["error"] = f"could not reach the remote: {e}"
            _fetched["t"] = time.time()
    d = {"git": True, "docker": False, "fetched": _fetched["t"], "error": _fetched["error"]}
    try:
        d["branch"] = _git("rev-parse", "--abbrev-ref", "HEAD")
        d["head"] = _commits("HEAD", 1)[0]
        try:
            d["upstream"] = _git("rev-parse", "--abbrev-ref", "--symbolic-full-name", "@{u}")
        except RuntimeError:
            d["upstream"] = None
        if d["upstream"]:
            behind, ahead = _git("rev-list", "--left-right", "--count", "@{u}...HEAD").split()
            d["behind"], d["ahead"] = int(behind), int(ahead)
            d["new"] = _commits("HEAD..@{u}")
            d["files"] = [x for x in _git("diff", "--name-only", "HEAD", "@{u}").splitlines() if x][:200]
        d["dirty"] = [x for x in _git("diff", "--name-only", "HEAD").splitlines() if x]     # tracked files changed here (staged or not)
    except RuntimeError as e:
        d["error"] = str(e)
    d["running"] = [j.name for j in J.all_jobs(C.load())[:200] if J.status(j) == "running"]
    return d


def _bun() -> str | None:
    b = os.environ.get("BUN") or shutil.which("bun") or str(Path.home() / ".bun" / "bin" / "bun")
    return b if Path(b).exists() else None


def update() -> dict:
    """pull (fast-forward only), rebuild the web app if it changed; -> {pulled, from, to, web, notes}. The caller restarts."""
    d = status(fetch=True)
    if not d["git"]:
        raise ValueError(d["why"] + ": rebuild the image instead (git pull, then docker compose up -d --build)")
    if d.get("error"):
        raise ValueError(d["error"])
    if d["running"]:
        raise ValueError(f"{len(d['running'])} job(s) running ({', '.join(d['running'][:3])}): they read the app's code. Update when they are done")
    if not d.get("upstream"):
        raise ValueError(f"the branch {d['branch']} follows no remote branch")
    if d["dirty"]:
        raise ValueError("files of the app were changed on this machine: " + ", ".join(d["dirty"][:8])
                         + ". Commit or undo them (git stash) first; nothing was changed")
    if d["ahead"]:
        raise ValueError(f"this machine has {d['ahead']} commit(s) the remote does not have: push or reset them first")
    if not d["behind"]:
        return {"pulled": 0, "to": d["head"]["hash"], "web": False, "notes": []}
    before = _git("rev-parse", "HEAD")
    _git("merge", "--ff-only", "--quiet", "@{u}", timeout=120)
    changed = _git("diff", "--name-only", before, "HEAD").splitlines()
    notes, web = [], any(f.startswith("web/") for f in changed)
    if web:
        bun = _bun()
        if not bun:
            notes.append("the web app changed but bun is not installed: run BUILD=1 ./run.sh")
        else:
            for cmd in ([bun, "install"] if any(f.startswith(("web/package.json", "web/bun.lock")) for f in changed) else []), [bun, "run", "build"]:
                if not cmd:
                    continue
                r = subprocess.run(cmd, cwd=APP / "web", capture_output=True, text=True, timeout=600)
                if r.returncode:
                    notes.append(f"web build failed ({' '.join(cmd[1:])}): {(r.stderr or r.stdout).strip()[-300:]}; run BUILD=1 ./run.sh")
                    break
    if any(f in ("docker/requirements.txt", "requirements.txt") for f in changed):
        notes.append("the Python packages changed (docker/requirements.txt): install them in this environment")
    return {"pulled": d["behind"], "from": before[:7], "to": _git("rev-parse", "--short", "HEAD"), "web": web, "notes": notes}


def restart(delay: float = 1.0) -> None:
    """the server starts again in the same process, with the same command (the new code); running jobs are not touched"""
    def go():
        time.sleep(delay)
        sys.stdout.flush()
        os.execv(sys.executable, [sys.executable, *sys.orig_argv[1:]])
    threading.Thread(target=go, daemon=True).start()
