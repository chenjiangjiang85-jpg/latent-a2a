"""A2A discovery directory (registry).

Peers register their agent card + reachable URL; anyone can list live peers.
Same shape as the local a2abridge directory (GET /agents -> [{url,lastSeen}])
but with cards attached, and it binds to 0.0.0.0 so a remote peer (e.g. the
boss in Zhejiang) can register over LAN/VPN/tunnel using IP:port only.

  POST /register   {"url": "...", "card": {...}}
  GET  /agents     [{"url","lastSeen","card"}]
  GET  /health
"""

from __future__ import annotations

import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Dict


class Directory:
    def __init__(self, ttl_seconds: float = 120.0):
        self.peers: Dict[str, Dict[str, Any]] = {}
        self.ttl = ttl_seconds
        self.lock = threading.Lock()

    def register(self, url: str, card: Dict[str, Any]) -> None:
        with self.lock:
            self.peers[url] = {"url": url, "card": card, "lastSeen": time.time()}

    def list(self) -> list:
        now = time.time()
        with self.lock:
            dead = [u for u, p in self.peers.items() if now - p["lastSeen"] > self.ttl]
            for u in dead:
                del self.peers[u]
            return [
                {"url": p["url"], "card": p["card"],
                 "lastSeen": time.strftime("%Y-%m-%dT%H:%M:%S%z", time.localtime(p["lastSeen"]))}
                for p in self.peers.values()
            ]


def make_directory_server(host: str = "127.0.0.1", port: int = 0, ttl: float = 120.0):
    directory = Directory(ttl_seconds=ttl)

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt, *args):
            pass

        def _send(self, code: int, obj: Any) -> None:
            body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path.startswith("/agents"):
                self._send(200, directory.list())
            elif self.path == "/health":
                self._send(200, {"ok": True, "peers": len(directory.list())})
            else:
                self._send(404, {"error": "not found"})

        def do_POST(self):
            if self.path != "/register":
                self._send(404, {"error": "not found"})
                return
            try:
                n = int(self.headers.get("Content-Length", "0"))
                req = json.loads(self.rfile.read(n).decode("utf-8"))
                url = req["url"]
                directory.register(url, req.get("card") or {})
                self._send(200, {"ok": True})
            except Exception as e:  # noqa: BLE001
                self._send(400, {"error": f"{type(e).__name__}: {e}"})

    srv = ThreadingHTTPServer((host, port), Handler)
    srv.directory = directory  # type: ignore[attr-defined]
    return srv
