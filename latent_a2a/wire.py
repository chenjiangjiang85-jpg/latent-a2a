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

_ALLOWED = {"float16": np.float16, "float32": np.float32}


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
