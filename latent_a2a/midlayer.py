"""Mid-layer cross-attention bridge (XBridge-style, trained).

Why this exists: the linear embedding-prefix bridge was measured to be AT its
ceiling — cross-model held-out cosine 0.5519 vs the same-model upper bound
0.5643 (see README 诊断 section). The bottleneck is not the map, it is WHERE
the signal is injected: a last-layer decoder hidden does not carry per-token
surface information linearly, and prefixing the embedding layer makes the
receiver treat those vectors as token embeddings it has never seen.

The literature's answer (Cache-to-Cache, LatentMAS, XBridge) is mid-layer
fusion with a learned cross-attention adapter. This module implements that:

  sender hidden states  H_s [K, d_s]   (captured at sender layer --sender-layer)
        |
        | W_k, W_v   (d_s -> d_r)
        v
  receiver layers 6/13/20/27 of 32: gated cross-attention where the receiver's
  own hidden state h_r (which already encodes the question and its own tokens)
  queries the sender states. Output is added back, gated by a learned scalar.

Both models stay frozen; only these adapters train. Insertion density follows
Flamingo (XBridge found 4 modules optimal; fewer underfit, more overfit).
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class GatedCrossAttention(nn.Module):
    """One receiver-side adapter: query = receiver state, kv = sender states."""

    def __init__(self, d_r: int, d_s: int, n_heads: int = 8):
        super().__init__()
        self.n_heads = n_heads
        self.dim_r = d_r
        self.d_head = d_r // n_heads
        self.Wq = nn.Linear(d_r, d_r, bias=False)
        self.Wk = nn.Linear(d_s, d_r, bias=False)
        self.Wv = nn.Linear(d_s, d_r, bias=False)
        self.Wo = nn.Linear(d_r, d_r, bias=False)
        self.ln_r = nn.LayerNorm(d_r)
        self.ln_s = nn.LayerNorm(d_s)
        # zero-init gate: the adapter starts as a no-op, so inserting it cannot
        # degrade the frozen receiver before training moves the gate.
        self.gate = nn.Parameter(torch.zeros(1))

    def forward(self, h_r: torch.Tensor, H_s: torch.Tensor,
                key_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        # h_r [B, L, d_r]; H_s [B, K, d_s]
        dev, dt = h_r.device, h_r.dtype
        Wq, Wk, Wv, Wo = self.Wq.to(dev, dt), self.Wk.to(dev, dt), \
            self.Wv.to(dev, dt), self.Wo.to(dev, dt)
        ln_r, ln_s = self.ln_r.to(dev, dt), self.ln_s.to(dev, dt)
        gate = self.gate.to(dev, dt)
        B, L, _ = h_r.shape
        K = H_s.shape[1]
        q = Wq(ln_r(h_r)).view(B, L, self.n_heads, self.d_head).transpose(1, 2)
        k = Wk(ln_s(H_s)).view(B, K, self.n_heads, self.d_head).transpose(1, 2)
        v = Wv(ln_s(H_s)).view(B, K, self.n_heads, self.d_head).transpose(1, 2)
        attn_mask = None
        if key_mask is not None:
            attn_mask = key_mask[:, None, None, :].to(torch.bool)
        ctx = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
        ctx = ctx.transpose(1, 2).reshape(B, L, self.dim_r)
        return h_r + gate * Wo(ctx)


class MidLayerBridge(nn.Module):
    """Adapters inserted at several receiver layers; sender states shared."""

    def __init__(self, d_r: int, d_s: int, insert_layers: Sequence[int],
                 n_heads: int = 8):
        super().__init__()
        self.d_r = d_r
        self.d_s = d_s
        self.insert_layers = sorted(insert_layers)
        self.blocks = nn.ModuleDict({
            str(l): GatedCrossAttention(d_r, d_s, n_heads) for l in self.insert_layers
        })

    def n_params(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def forward(self, receiver: nn.Module, sender_states: Optional[torch.Tensor],
                sender_mask: Optional[torch.Tensor] = None,
                cache: Optional[Dict[int, torch.Tensor]] = None) -> None:
        """Run the receiver while injecting at the registered layers.

        `cache` maps layer index -> hidden state produced so far, needed by
        causal-LM implementations that do not expose per-layer hooks
        (we instead patch forward here via hooks; see install_hooks).
        """
        raise NotImplementedError("use install_hooks()")


def install_hooks(receiver: nn.Module, bridge: MidLayerBridge):
    """Register forward hooks on the receiver's decoder layers.

    Each hook fires after the layer returns; we run the adapter on the layer
    OUTPUT (post-layer hidden) and return the modified tensor, which the next
    layer consumes. Works with HF decoder layer modules.
    """
    layers = _decoder_layers(receiver)
    handles = []
    for idx, layer in enumerate(layers):
        if idx not in bridge.insert_layers:
            continue
        block = bridge.blocks[str(idx)]

        def make_hook(block=block):
            def hook(module, args, output):
                h = output[0] if isinstance(output, tuple) else output
                st = STATE.get("sender_states")
                if st is None:
                    return output
                upd = block(h, st, STATE.get("sender_mask"))
                if isinstance(output, tuple):
                    return (upd,) + tuple(output[1:])
                return upd
            return hook

        handles.append(layer.register_forward_hook(make_hook()))
    return handles


STATE: Dict[str, Optional[torch.Tensor]] = {
    "sender_states": None,
    "sender_mask": None,
}


def _decoder_layers(receiver: nn.Module) -> List[nn.Module]:
    m = receiver.model if hasattr(receiver, "model") else receiver
    for path in ("layers", "model.layers", "transformer.h", "model.decoder.layers"):
        obj = m
        try:
            for attr in path.split("."):
                obj = getattr(obj, attr)
            if isinstance(obj, (nn.ModuleList, list)):
                return list(obj)
        except AttributeError:
            continue
    raise RuntimeError("could not locate decoder layers on receiver")


@torch.no_grad()
def capture_sender_hidden(sender, input_ids, attention_mask, layer: int) -> torch.Tensor:
    """Capture sender hidden states at a chosen layer for injection."""
    out = sender(input_ids=input_ids, attention_mask=attention_mask,
                 output_hidden_states=True, use_cache=False)
    return out.hidden_states[layer]


# ------------------------------------------------------------ persistence ---
def save_bridge(bridge: MidLayerBridge, path: str, meta: Dict[str, Any]) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
    torch.save({"state_dict": bridge.state_dict(), "insert_layers": bridge.insert_layers,
                "d_r": bridge.d_r, "d_s": bridge.d_s, "meta": meta}, path)


def load_bridge(path: str, receiver: nn.Module = None) -> MidLayerBridge:
    ck = torch.load(path, map_location="cpu", weights_only=False)
    b = MidLayerBridge(ck["d_r"], ck["d_s"], ck["insert_layers"])
    b.load_state_dict(ck["state_dict"])
    b.eval()
    return b
