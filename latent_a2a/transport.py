"""A2A HTTP transport: JSON-RPC 2.0 over HTTP, A2A-1.0-shaped.

Endpoints
  GET  /.well-known/agent-card.json   — discovery card incl. latentChannel
  GET  /health                        — liveness
  POST /tasks                         — JSON-RPC method "tasks/send"

Task message parts may be {"type":"text","text":...} and/or
{"type":"latent","bridgeId":...,"shape":[K,d],"dtype":"float16",
 "data":<base64>,"sha256":...}. The sender endpoint ("role":"sender")
answers a text-only question with parts = [text draft, latent payload].
"""

from __future__ import annotations

import json
import threading
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Dict, Optional

from .agent import LatentAgent

MAX_BODY = 64 * 1024 * 1024  # latent payloads are MB-scale

# HF model forward passes mutate per-call state (past_key_values, caches) and
# are NOT thread-safe. ThreadingHTTPServer hands each request its own thread,
# so without this lock two concurrent tasks corrupt each other's KV cache and
# silently return empty/garbled replies. One inference at a time per agent.
INFER_LOCK = threading.Lock()


def make_agent_server(agent: LatentAgent, host: str = "127.0.0.1", port: int = 0):
    lock = INFER_LOCK
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt, *args):  # quiet
            pass

        def _send(self, code: int, obj: Any) -> None:
            body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path.startswith("/.well-known/agent-card.json"):
                self._send(200, {"protocolVersions": ["a2a/1.0"], **agent.card(),
                                 "urlHint": f"http://{host}:{self.server.server_address[1]}"})
            elif self.path == "/health":
                self._send(200, {"ok": True, "name": agent.name})
            else:
                self._send(404, {"error": "not found"})

        def do_POST(self):
            if self.path != "/tasks":
                self._send(404, {"error": "not found"})
                return
            req: Dict[str, Any] = {}
            try:
                n = int(self.headers.get("Content-Length", "0"))
                if n > MAX_BODY:
                    self._send(413, {"error": "body too large"})
                    return
                req = json.loads(self.rfile.read(n).decode("utf-8"))
                resp = self._handle_task(req)
                self._send(200, resp)
            except Exception as e:  # noqa: BLE001 — surface to caller
                self._send(200, {
                    "jsonrpc": "2.0",
                    "id": req.get("id"),
                    "error": {"code": -32000, "message": f"{type(e).__name__}: {e}"},
                })

        def _handle_task(self, req: Dict[str, Any]) -> Dict[str, Any]:
            rid = req.get("id")
            method = req.get("method")
            if method != "tasks/send":
                return {"jsonrpc": "2.0", "id": rid,
                        "error": {"code": -32601, "message": f"method {method!r} not found"}}
            params = req.get("params") or {}
            msg = params.get("message") or {}
            parts = msg.get("parts") or []
            question = msg.get("question", "")

            if agent.role in ("sender", "both") and not any(
                p.get("type") in ("latent", "dist", "mid") for p in parts
            ):
                # sender endpoint: produce draft + latent + dist payloads
                with lock:
                    out = agent.draft_reply(
                        question or "\n".join(p.get("text", "") for p in parts),
                        include_latent=True, include_dist=True,
                        include_mid=(agent.sender_layer is None
                                     or agent.sender_layer not in (0,)),
                    )
                result = {
                    "status": "completed",
                    "taskId": uuid.uuid4().hex[:12],
                    "artifacts": [{"parts": out["parts"]}],
                    "stats": {"hiddenShape": out["hidden_shape"],
                              "distShape": out["dist_shape"],
                              "latentB64Bytes": out["latent_b64_bytes"],
                              "seconds": out["seconds"]},
                }
            else:
                with lock:
                    out = agent.respond(parts, question=question)
                result = {
                    "status": "completed",
                    "taskId": uuid.uuid4().hex[:12],
                    "artifacts": [{"parts": [{"type": "text", "text": out["reply"]}]}],
                    "stats": {"mode": out["mode"], "seconds": out["seconds"]},
                }
            return {"jsonrpc": "2.0", "id": rid, "result": result}

    srv = ThreadingHTTPServer((host, port), Handler)
    srv.agent = agent  # type: ignore[attr-defined]
    return srv


def serve_in_thread(srv) -> threading.Thread:
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    return t
