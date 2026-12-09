"""Start the deidflow app: `python -m server [--port 8501] [--host ::]`.

Binds one dual-stack socket (IPv6 + IPv4), so http://localhost:8501 works whichever address the browser or the
VS Code port forward picks. `--host 127.0.0.1` keeps it to this machine.
"""
from __future__ import annotations

import argparse
import socket

import uvicorn

ap = argparse.ArgumentParser()
ap.add_argument("--host", default="::", help=":: = every address, IPv6 and IPv4 (default); 127.0.0.1 = this machine only")
ap.add_argument("--port", type=int, default=8501)
a = ap.parse_args()

if ":" in a.host:
    sock = socket.socket(socket.AF_INET6, socket.SOCK_STREAM)
    sock.setsockopt(socket.IPPROTO_IPV6, socket.IPV6_V6ONLY, 0)
else:
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
sock.bind((a.host, a.port))
print(f"deidflow on http://localhost:{a.port}  (bound to {a.host})", flush=True)
uvicorn.run("server.main:app", fd=sock.fileno(), log_level="warning")
