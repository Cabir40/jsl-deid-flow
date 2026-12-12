"""Background jobs: each step runs as `python -m <its module> --job <dir>` (a stage's run.py, stages/; or steps/<step>.py)
in its own process group, so it keeps running
when the browser closes, and can be stopped from the UI.

A job folder `runs/<time>_<step>/` holds job.json (step, params, config, pid), log.txt, and exit_code when it ends.
"""
from __future__ import annotations

import json
import os
import re
import shlex
import signal
import subprocess
import time
from pathlib import Path

from .config import APP_DIR

NOISE = re.compile(r"^\[progress\]|\d+%\||it/s\]|s/it\]|^\s*(\x1b)?\[A\s*$|^Loading weights|^Writing model shards|"
                   r"^\s*\{'(eval_|loss|train_|grad_norm|learning_rate)|\[Stage|^\s*\[ [/|\\—-] \]|^\s*[|:-]{2}|^\t|^:: |^\s*\||WARN|Ivy Default|confs: |artifacts copied|"
                   r"^Setting default log level|^To adjust logging level|^\s*-{5,}")

# never hidden, even when they look like noise: why Spark could not start (its jar download, Java)
KEEP = re.compile(r"UNRESOLVED|unresolved dependency|Server access error|PKIX|SSLHandshake|certificat|Connection (refused|timed out)|"
                  r"UnknownHost|JAVA_HOME|java: (command )?not found|Exception in thread|^\tbatch \S+: |^\talready done:", re.I)


def start(cfg: dict, step: str, params: dict, label: str = "", python: str | None = None, env: dict | None = None) -> Path:
    """python: another Python than the app's (a De-identification environment); env: environment variables for the job"""
    runs = Path(cfg["runs_dir"]); runs.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    for i in range(1, 27):                                   # two jobs in the same second: ..._step, ...b_step, ...
        job = runs / (f"{stamp}_{step}" if i == 1 else f"{stamp}{chr(96 + i)}_{step}")
        try:
            job.mkdir()
            break
        except FileExistsError:
            continue
    else:
        raise RuntimeError(f"too many {step} jobs started in one second")
    info = {"step": step, "label": label, "params": params, "config": cfg["_path"], "started": time.time(), **({"python": python} if python else {})}
    (job / "job.json").write_text(json.dumps(info, indent=1, default=str))
    q = shlex.quote
    import stages as REG                                     # a stage's job: stages/<category>/<stage>/run.py
    envs = "".join(f"export {k}={q(str(v))}; " for k, v in (env or {}).items() if k.replace("_", "").isalnum())
    inner = (f"echo $$ > {q(str(job / 'pid'))}; {envs}{q(python or cfg['python'])} -u -m {REG.step_module(step)} --job {q(str(job))} "
             f"> {q(str(job / 'log.txt'))} 2>&1; echo $? > {q(str(job / 'exit_code'))}")
    # fully detached: a helper shell starts the job in its own session and exits at once, so the job is no child of
    # this server (stopping or restarting the server, however it is done, never takes a running job with it)
    subprocess.Popen(["bash", "-c", f"setsid bash -c {q(inner)} </dev/null >/dev/null 2>&1 &"], cwd=APP_DIR,
                     start_new_session=True, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                     stderr=subprocess.DEVNULL).wait()
    pid = None
    for _ in range(200):                                     # the job's own shell writes its pid (up to ~10 s)
        t = (job / "pid").read_text().strip() if (job / "pid").exists() else ""
        if t.isdigit():
            pid = int(t)
            break
        time.sleep(0.05)
    info["pid"] = pid if pid is not None else -1
    tmp = job / "job.json.tmp"                               # swapped in whole: the job is reading job.json right now
    tmp.write_text(json.dumps(info, indent=1, default=str))
    tmp.replace(job / "job.json")
    return job


def info(job: Path) -> dict:
    return json.loads((job / "job.json").read_text())


def _pid(job: Path) -> int:
    """the job's own shell (its session leader): job.json, else the pid file it writes"""
    pid = int(info(job).get("pid") or -1)
    if pid <= 0 and (job / "pid").exists():
        t = (job / "pid").read_text().strip()
        pid = int(t) if t.isdigit() else -1
    return pid


def _alive(pid: int) -> bool:
    try:
        state = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0]
        return state != "Z"
    except (FileNotFoundError, IndexError):
        return False


def status(job: Path) -> str:
    """running / done / failed / stopped"""
    if (job / "exit_code").exists():
        code = (job / "exit_code").read_text().strip()
        return "done" if code == "0" else "failed"
    if (job / "stopped").exists():
        return "stopped"
    return "running" if _alive(_pid(job)) else "stopped"


def stop(job: Path) -> None:
    pid = _pid(job)
    if pid > 0 and _alive(pid):
        import psutil
        try:                                                 # everything the job started: Spark, and Spark's Python
            kids = psutil.Process(pid).children(recursive=True)   # workers, which leave the job's process group
        except psutil.Error:
            kids = []
        try:
            os.killpg(pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
        for k in kids:
            try:
                k.terminate()
            except psutil.Error:
                pass
    (job / "stopped").write_text(time.strftime("%Y-%m-%d %H:%M:%S"))


def tail(job: Path, n: int = 60) -> str:
    log = job / "log.txt"
    if not log.exists():
        return ""
    lines = [l for l in log.read_text(errors="replace").replace("\r", "\n").splitlines()
             if l.strip() and (not NOISE.search(l) or KEEP.search(l))]               # Spark progress bars, dependency tables, JVM warnings
    return "\n".join(lines[-n:])


def duration(job: Path) -> float:
    i = info(job)
    end = (job / "exit_code").stat().st_mtime if (job / "exit_code").exists() else \
        (job / "stopped").stat().st_mtime if (job / "stopped").exists() else time.time()
    return end - i["started"]


def all_jobs(cfg: dict, step: str | None = None) -> list[Path]:
    runs = Path(cfg["runs_dir"])
    if not runs.exists():
        return []
    jobs = [d for d in runs.iterdir() if not d.name.startswith(".") and (d / "job.json").exists()]
    if step:
        jobs = [d for d in jobs if d.name.endswith("_" + step)]
    return sorted(jobs, reverse=True)
