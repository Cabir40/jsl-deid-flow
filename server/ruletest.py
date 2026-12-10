"""▶ Test of a rule-based model on a text, with the real Spark annotator: starts steps/rule_tester.py when it is not running (about
half a minute), then asks it. One test at a time."""
from __future__ import annotations

import json
import subprocess
import threading
import time
from multiprocessing.connection import Client

from deidflow import config as C
from deidflow import jsllibs

_LOCK = threading.Lock()
_PROC: subprocess.Popen | None = None
WAIT = 180


def _address() -> str:
    return str(C.HOME / "cache" / "rule_tester.sock")


def _ask(q: dict, timeout: float = 120) -> dict | None:
    """None: no tester is listening"""
    try:
        with Client(_address(), "AF_UNIX") as con:
            con.send_bytes(json.dumps(q).encode())
            if q.get("quit"):
                return {}
            if not con.poll(timeout):
                raise ValueError("the test takes too long (over 2 minutes): a regex that backtracks a lot?")
            return json.loads(con.recv_bytes())
    except (FileNotFoundError, ConnectionError, EOFError):
        return None


def stop() -> None:
    """end a running tester (other libraries, or they are being installed again)"""
    global _PROC
    _ask({"quit": True})
    if _PROC is not None:
        try:
            _PROC.wait(20)
        except subprocess.TimeoutExpired:
            _PROC.kill()                                     # only the tester this server started
        _PROC = None


def _start(cfg: dict) -> None:
    global _PROC
    log = C.HOME / "cache" / "rule_tester.log"
    if _PROC is None or _PROC.poll() is not None:
        with open(log, "w") as f:
            _PROC = subprocess.Popen([cfg["python"], "-u", "-m", "steps.rule_tester", _address()], cwd=C.APP_DIR, stdin=subprocess.DEVNULL,
                                     stdout=f, stderr=subprocess.STDOUT, start_new_session=True)
    t0 = time.time()
    while time.time() - t0 < WAIT:
        if _ask({"ping": True}, 60) is not None:
            return
        if _PROC.poll() is not None:
            lines = [x for x in log.read_text(errors="replace").splitlines() if "rror" in x]
            raise ValueError("Spark did not start: " + (lines[-1].strip().removeprefix("Error: ")[:300] if lines else f"see {log}"))
        time.sleep(0.5)
    raise ValueError(f"Spark did not start in {WAIT} s: see {log}")


def _run(cfg: dict, q: dict) -> dict:
    """one request, with a running tester; ValueError says what went wrong"""
    with _LOCK:
        pong = _ask({"ping": True}, 30)
        want = jsllibs.status(cfg)["installed"]
        if pong is not None and list(pong.get("libs") or []) != list(want or []):
            stop()                                           # the libraries were updated since it started
            pong = None
        if pong is None:
            _start(cfg)
        t0 = time.time()
        r = _ask(q)
        if r is None:
            raise ValueError("the test session ended: try again")
        if r.get("error"):
            raise ValueError(r["error"])
        return {**r, "seconds": round(time.time() - t0, 1)}


def test(cfg: dict, rule_set: dict, text: str) -> dict:
    """{spans [{start, end, text, label, source}], seconds}"""
    if not text.strip():
        raise ValueError("type an example text first")
    r = _run(cfg, {"rule_set": rule_set, "text": text})
    return {"spans": r["spans"], "seconds": r["seconds"]}


def run_cells(cfg: dict, codes: list[str], folder) -> list[str]:
    """an example notebook's code cells, run in `folder` -> what each printed"""
    return _run(cfg, {"cells": codes, "folder": str(folder)})["cells"]
