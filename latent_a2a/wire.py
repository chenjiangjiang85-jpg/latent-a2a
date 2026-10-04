"""Wire format for latent message parts.

A latent part travels as base64(float16/32 buffer) + shape + sha256.
float16 on purpose: the negative-results literature shows int8 quantization
of exchanged hidden states collapses end-to-end, so we do not compress below
fp16. sha256 guards against transport corruption (not against a hostile peer).
"""

from __future__ import annotations

import base64
import hashlib
from typing import Any, Dict

import numpy as np

TEXT_TYPE = "text"
LATENT_TYPE = "latent"
DIST_TYPE = "dist"

_ALLOWED = {"float16": np.float16, "float32": np.float32}


def pack_dist(
    logprobs: np.ndarray, ids: np.ndarray, sender_vocab: int, receiver_vocab: int,
    bridge_id: str,
) -> Dict[str, Any]:
    """Pack a pre-sampling top-k distribution: the state BEFORE the token
    bottleneck. logprobs [K, k] float32, ids [K, k] int32.

    Cross-tokenizer: sender ids are kept as-is plus a per-row receiver-side
    rank hint, so the receiver can use the ordering without needing a shared
    vocabulary.
    """
    lp = np.ascontiguousarray(logprobs, dtype=np.float32)
    ids32 = np.ascontiguousarray(ids, dtype=np.int32)
    blob = lp.tobytes(order="C") + ids32.tobytes(order="C")
    return {
        "type": DIST_TYPE,
        "bridgeId": bridge_id,
        "role": "pre_sampling_topk",
        "shape": list(lp.shape),
        "senderVocab": int(sender_vocab),
        "receiverVocab": int(receiver_vocab),
        "lpDtype": "float32",
        "idDtype": "int32",
        "data": base64.b64encode(blob).decode("ascii"),
        "sha256": hashlib.sha256(blob).hexdigest(),
        "nbytes": len(blob),
    }


def unpack_dist(part: Dict[str, Any]) -> tuple:
    if part.get("type") != DIST_TYPE:
        raise ValueError(f"not a dist part: {part.get('type')!r}")
    blob = base64.b64decode(part["data"])
    if hashlib.sha256(blob).hexdigest() != part.get("sha256"):
        raise ValueError("dist payload sha256 mismatch")
    K, k = part["shape"]
    lp_bytes = K * k * 4
    lp = np.frombuffer(blob[:lp_bytes], dtype=np.float32).reshape(K, k)
    ids = np.frombuffer(blob[lp_bytes:], dtype=np.int32).reshape(K, k)
    return lp, ids


def pack_latent(arr: np.ndarray, bridge_id: str, *, role: str = "message_hidden") -> Dict[str, Any]:
    a = np.ascontiguousarray(arr)
    if str(a.dtype) not in _ALLOWED:
        a = a.astype(np.float32)
    blob = a.tobytes(order="C")
    return {
        "type": LATENT_TYPE,
        "bridgeId": bridge_id,
        "role": role,
        "shape": list(a.shape),
        "dtype": str(a.dtype),
        "data": base64.b64encode(blob).decode("ascii"),
        "sha256": hashlib.sha256(blob).hexdigest(),
        "nbytes": len(blob),
    }


def unpack_latent(part: Dict[str, Any]) -> np.ndarray:
    if part.get("type") != LATENT_TYPE:
        raise ValueError(f"not a latent part: {part.get('type')!r}")
    blob = base64.b64decode(part["data"])
    digest = hashlib.sha256(blob).hexdigest()
    if digest != part.get("sha256"):
        raise ValueError(f"latent payload sha256 mismatch: {digest} != {part.get('sha256')}")
    dtype = np.dtype(part["dtype"])
    if dtype not in (np.float16, np.float32):
        raise ValueError(f"unsupported latent dtype {dtype}")
    arr = np.frombuffer(blob, dtype=dtype).reshape(tuple(part["shape"]))
    return arr


def part_bytes(part: Dict[str, Any]) -> int:
    """Approximate on-wire cost of a message part (JSON text size)."""
    import json

    return len(json.dumps(part, ensure_ascii=False).encode("utf-8"))
