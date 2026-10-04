"""Minimal JSON-RPC client for latent-a2a endpoints (also used by remote peers)."""

from __future__ import annotations

import json
import time
import urllib.request
from typing import Any, Dict, List, Optional, Sequence


def _post(url: str, obj: Dict[str, Any], timeout: float = 300.0) -> Dict[str, Any]:
    data = json.dumps(obj, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(
        url, data=data, headers={"Content-Type": "application/json"}, method="POST"
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def get_card(base_url: str, timeout: float = 10.0) -> Dict[str, Any]:
    with urllib.request.urlopen(
        base_url.rstrip("/") + "/.well-known/agent-card.json", timeout=timeout
    ) as r:
        return json.loads(r.read().decode("utf-8"))


def send_task(
    base_url: str,
    *,
    parts: Sequence[Dict[str, Any]] = (),
    question: str = "",
    timeout: float = 300.0,
    _id: int = 1,
) -> Dict[str, Any]:
    resp = _post(
        base_url.rstrip("/") + "/tasks",
        {
            "jsonrpc": "2.0",
            "id": _id,
            "method": "tasks/send",
            "params": {"message": {"parts": list(parts), "question": question}},
        },
        timeout=timeout,
    )
    if "error" in resp and resp["error"]:
        raise RuntimeError(f"task error: {resp['error']}")
    return resp["result"]


def reply_text(result: Dict[str, Any]) -> str:
    for art in result.get("artifacts", []):
        for p in art.get("parts", []):
            if p.get("type") == "text":
                return p.get("text", "")
    return ""


def reply_parts(result: Dict[str, Any]) -> List[Dict[str, Any]]:
    parts: List[Dict[str, Any]] = []
    for art in result.get("artifacts", []):
        parts.extend(art.get("parts", []))
    return parts


def register(base_url: str, card: Dict[str, Any], url: str) -> None:
    _post(base_url.rstrip("/") + "/register", {"url": url, "card": card}, timeout=10.0)
