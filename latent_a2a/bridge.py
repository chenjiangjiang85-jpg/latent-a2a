"""Cross-model bridge: translate sender hidden states into the receiver's
input-embedding space, with both models frozen.

Pipeline (StateBridge-style, but persistent + cross-tokenizer):

1. Fit (offline, calibration corpus):
   - sender hidden states S (last layer, input tokens)  [N, d_s]
   - receiver input embeddings R for the SAME text, aligned by character
     offsets (different tokenizers)                    [N, d_r]
   - W = orthogonal Procrustes (geometry-preserving) or ridge
2. Apply (runtime, per message):
   - X = S @ W                       (space translation)
   - norm calibration: scale X so its RMS matches receiver embedding RMS
   - optional vocabulary anchoring toward receiver-side reference embeddings
     (only available when the receiver-side text is known; skipped on the
     latent-only channel)
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

BRIDGE_FORMAT = 1


# ---------------------------------------------------------------- fitting ---
def fit_orthogonal(S: np.ndarray, R: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Rectangular orthogonal Procrustes (mean-centered).

    minimize ||(S - mu_s) W - (R - mu_r)||_F  ->  W = U V^T of (S-mu_s)^T (R-mu_r).
    Preserves pairwise geometry of the sender states (StateBridge's design
    goal) and handles d_s != d_r. Returns (W [d_s,d_r], src_mean [d_s], tgt_mean [d_r]).
    """
    mu_s = S.mean(axis=0)
    mu_r = R.mean(axis=0)
    M = (S - mu_s).T @ (R - mu_r)       # [d_s, d_r]
    U, _, Vt = np.linalg.svd(M, full_matrices=False)
    return (U @ Vt).astype(np.float32), mu_s.astype(np.float32), mu_r.astype(np.float32)


def fit_ridge(S: np.ndarray, R: np.ndarray, lam: float = 1e-4) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Mean-centered ridge regression (Ventriloquist-style affine without bias).

    Returns (W [d_s,d_r], src_mean [d_s], tgt_mean [d_r])."""
    mu_s = S.mean(axis=0)
    mu_r = R.mean(axis=0)
    Sc = (S - mu_s).astype(np.float64)
    Rc = (R - mu_r).astype(np.float64)
    d_s = Sc.shape[1]
    A = Sc.T @ Sc + lam * np.eye(d_s)
    W = np.linalg.solve(A, Sc.T @ Rc)
    return W.astype(np.float32), mu_s.astype(np.float32), mu_r.astype(np.float32)


def align_pairs(
    sender_spans: Sequence[Tuple[int, int]],
    sender_hidden: np.ndarray,
    recv_spans: Sequence[Tuple[int, int]],
    recv_embeds: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Character-offset alignment across different tokenizers.

    For each sender token span, target = mean of receiver embeddings whose
    span overlaps it. Returns (S_rows, R_rows, keep_mask) — rows where at
    least one receiver token overlapped (rare chars dropped otherwise).
    """
    assert len(sender_spans) == sender_hidden.shape[0]
    assert len(recv_spans) == recv_embeds.shape[0]
    S_rows: List[np.ndarray] = []
    R_rows: List[np.ndarray] = []
    keep: List[bool] = []
    j = 0
    for i, (a, b) in enumerate(sender_spans):
        # advance receiver cursor past spans ending before a
        while j < len(recv_spans) and recv_spans[j][1] <= a:
            j += 1
        hits = []
        k = j
        while k < len(recv_spans) and recv_spans[k][0] < b:
            ra, rb = recv_spans[k]
            if rb > a and ra < b:  # overlap
                hits.append(k)
            k += 1
        S_rows.append(sender_hidden[i])
        if hits:
            R_rows.append(recv_embeds[hits].mean(axis=0))
            keep.append(True)
        else:
            R_rows.append(np.zeros(recv_embeds.shape[1], dtype=recv_embeds.dtype))
            keep.append(False)
    return (
        np.asarray(S_rows, dtype=np.float32),
        np.asarray(R_rows, dtype=np.float32),
        np.asarray(keep, dtype=bool),
    )


# ----------------------------------------------------------------- bridge ---
@dataclass
class Bridge:
    W: np.ndarray                      # [d_s, d_r]
    src_dim: int
    tgt_dim: int
    tgt_rms: float                     # receiver embedding-table RMS
    method: str                        # "orthogonal" | "ridge"
    bridge_id: str
    sender_model: str = ""
    receiver_model: str = ""
    src_mean: Optional[np.ndarray] = None   # [d_s] fit-time sender mean
    tgt_mean: Optional[np.ndarray] = None   # [d_r] fit-time receiver mean
    meta: Dict[str, Any] = field(default_factory=dict)

    # -- transform ----------------------------------------------------------
    def apply(self, S: np.ndarray, *, anchor: Optional[np.ndarray] = None,
              alpha: float = 0.0) -> np.ndarray:
        """S [K, d_s] float -> aligned prefix [K, d_r] float32.

        DO NOT select a bridge by `fit_report` cosine. Measured on this machine
        (Qwen2.5-0.5B -> SmolLM2-360M, 28 questions): a bridge fitted on the
        sender's EMBEDDING layer scores held-out cosine 0.8416 but only 10.7%
        end-to-end, while a bridge fitted on the LAST layer scores cosine
        0.5519 and 28.6%. Geometry and task quality point in opposite
        directions. Always pick by downstream task output.
        """
        X = np.asarray(S, dtype=np.float32)
        if self.src_mean is not None:
            X = X - self.src_mean
        X = X @ self.W
        if self.tgt_mean is not None:
            X = X + self.tgt_mean           # land back in the real embedding
        rms = float(np.sqrt((X ** 2).mean())) or 1e-8
        X *= (self.tgt_rms / rms)                     # norm calibration
        if anchor is not None and alpha > 0:
            # vocabulary anchoring toward receiver-side reference embeddings
            A = np.asarray(anchor, dtype=np.float32)
            X = (1.0 - alpha) * X + alpha * A
        return X.astype(np.float32)

    def fit_report(self, S: np.ndarray, R: np.ndarray) -> Dict[str, float]:
        """Held-out diagnostics on aligned pairs (NOT a task metric)."""
        X = self.apply(S)
        num = (X * R).sum(axis=1)
        den = np.linalg.norm(X, axis=1) * np.linalg.norm(R, axis=1) + 1e-8
        cos = num / den
        return {
            "pairs": int(len(cos)),
            "cosine_mean": float(cos.mean()),
            "cosine_median": float(np.median(cos)),
        }

    # -- persistence --------------------------------------------------------
    def save(self, path: str) -> None:
        os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
        np.savez_compressed(
            path,
            W=self.W.astype(np.float16),
            src_mean=(self.src_mean if self.src_mean is not None
                      else np.zeros(self.src_dim, np.float32)).astype(np.float16),
            tgt_mean=(self.tgt_mean if self.tgt_mean is not None
                      else np.zeros(self.tgt_dim, np.float32)).astype(np.float16),
            src_dim=self.src_dim,
            tgt_dim=self.tgt_dim,
            tgt_rms=self.tgt_rms,
            bridge_format=BRIDGE_FORMAT,
            meta=np.uint8(0),
        )
        meta = {
            "bridge_format": BRIDGE_FORMAT,
            "bridge_id": self.bridge_id,
            "method": self.method,
            "sender_model": self.sender_model,
            "receiver_model": self.receiver_model,
            "src_dim": self.src_dim,
            "tgt_dim": self.tgt_dim,
            "tgt_rms": self.tgt_rms,
            **self.meta,
        }
        with open(path + ".meta.json", "w", encoding="utf-8") as f:
            json.dump(meta, f, ensure_ascii=False, indent=2)

    @classmethod
    def load(cls, path: str) -> "Bridge":
        z = np.load(path)
        with open(path + ".meta.json", encoding="utf-8") as f:
            meta = json.load(f)
        return cls(
            W=z["W"].astype(np.float32),          # fp16 storage, fp32 runtime
            src_dim=int(z["src_dim"]),
            tgt_dim=int(z["tgt_dim"]),
            tgt_rms=float(z["tgt_rms"]),
            method=meta.get("method", "orthogonal"),
            bridge_id=meta.get("bridge_id", os.path.basename(path)),
            sender_model=meta.get("sender_model", ""),
            receiver_model=meta.get("receiver_model", ""),
            src_mean=(z["src_mean"].astype(np.float32)
                      if "src_mean" in z else None),
            tgt_mean=(z["tgt_mean"].astype(np.float32)
                      if "tgt_mean" in z else None),
            meta={k: v for k, v in meta.items()
                  if k not in {"bridge_format", "bridge_id", "method",
                               "sender_model", "receiver_model",
                               "src_dim", "tgt_dim", "tgt_rms"}},
        )
