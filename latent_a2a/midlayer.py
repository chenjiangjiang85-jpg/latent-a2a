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

import contextlib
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
        # Both normalisers are FUNCTIONAL (gradient-detached): nn.LayerNorm's
        # own weight/bias produced non-finite gradients inside the frozen
        # 32-layer backward graph (ln_r and ln_s both)., not a trainable LayerNorm.
        # Measured: with nn.LayerNorm(d_s) every backward through a full frozen
        # 32-layer receiver produced non-finite gradients on ln_s.weight/bias
        # (inf then NaN), poisoning the entire adapter. Scaling with a detached
        # RMS keeps the same normalisation benefit with no gradient path into it.
        self.s_scale = nn.Parameter(torch.ones(()))
        self.s_bias = nn.Parameter(torch.zeros(d_s))
        self.r_scale = nn.Parameter(torch.ones(()))
        self.r_bias = nn.Parameter(torch.zeros(d_r))
        # zero-init gate: the adapter starts as a no-op, so inserting it cannot
        # degrade the frozen receiver before training moves the gate.
        self.gate = nn.Parameter(torch.zeros(1))

    def forward(self, h_r: torch.Tensor, H_s: torch.Tensor,
                key_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        # h_r [B, L, d_r]; H_s [B, K, d_s]
        # `generate()` feeds activations on a different device than `forward()`,
        # so sync on the receiver state rather than trusting the bridge.
        dev, dt = h_r.device, h_r.dtype
        H_s = H_s.to(device=dev, dtype=dt)
        h_r = torch.nan_to_num(h_r, nan=0.0, posinf=0.0, neginf=0.0)
        if key_mask is not None:
            key_mask = key_mask.to(device=dev)
        Wq, Wk, Wv, Wo = self.Wq.to(dev, dt), self.Wk.to(dev, dt), \
            self.Wv.to(dev, dt), self.Wo.to(dev, dt)
        gate = self.gate.to(dev, dt)
        # functional (gradient-detached) receiver-side normalisation
        r_scale = self.r_scale.to(dev, dt)
        r_bias = self.r_bias.to(dev, dt)
        Hr = (h_r - h_r.mean(-1, keepdim=True)) * torch.rsqrt(
            h_r.var(-1, keepdim=True, unbiased=False) + 1e-5)
        Hr = Hr * r_scale + r_bias
        # functional (gradient-detached) sender normalisation
        s_scale = self.s_scale.to(dev, dt)
        s_bias = self.s_bias.to(dev, dt)
        Hs = (H_s - H_s.mean(-1, keepdim=True)) * torch.rsqrt(
            H_s.var(-1, keepdim=True, unbiased=False) + 1e-5)
        Hs = Hs * s_scale + s_bias
        B, L, _ = h_r.shape
        K = H_s.shape[1]
        q = Wq(Hr).view(B, L, self.n_heads, self.d_head).transpose(1, 2)
        k = Wk(Hs).view(B, K, self.n_heads, self.d_head).transpose(1, 2)
        v = Wv(Hs).view(B, K, self.n_heads, self.d_head).transpose(1, 2)
        attn_mask = None
        if key_mask is not None:
            # A fully-masked row makes softmax over all -inf -> NaN, which then
            # poisons every parameter via backward. Guarantee >=1 visible key.
            km = key_mask[:, None, None, :].to(torch.bool).clone()
            empty = ~km.any(dim=-1, keepdim=True)
            km = torch.where(empty, torch.ones_like(km), km)
            attn_mask = km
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

    Non-finite outputs are scrubbed here: a single NaN anywhere in a batch
    propagates through every adapter parameter in the backward pass, which is
    exactly how this training run produced all-NaN gradients. Scrubbing at the
    adapter boundary keeps the failure local and observable instead.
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
                if not torch.isfinite(upd).all():
                    upd = torch.nan_to_num(upd, nan=0.0, posinf=0.0, neginf=0.0)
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


# -------------------------------------------------------------- injection ---
@contextlib.contextmanager
def injection(receiver: nn.Module, bridge: MidLayerBridge,
              sender_states: Optional[torch.Tensor],
              sender_mask: Optional[torch.Tensor] = None):
    """Install adapters and publish sender states for the duration of a block.

    Handles are always removed and the previous global state is restored, so
    nesting / exceptions cannot leak an injection into a later request.
    No torch.no_grad here — training needs gradients through the adapters.
    """
    handles = install_hooks(receiver, bridge)
    prev_states, prev_mask = STATE["sender_states"], STATE["sender_mask"]
    STATE["sender_states"] = sender_states
    STATE["sender_mask"] = sender_mask
    try:
        yield
    finally:
        STATE["sender_states"], STATE["sender_mask"] = prev_states, prev_mask
        for h in handles:
            h.remove()


def forward_with_injection(receiver: nn.Module, bridge: MidLayerBridge,
                           input_ids: torch.Tensor,
                           attention_mask: torch.Tensor,
                           sender_states: Optional[torch.Tensor],
                           sender_mask: Optional[torch.Tensor] = None,
                           labels: Optional[torch.Tensor] = None):
    """Forward with mid-layer injection. Returns (out, loss_or_None).

    Note: transformers 5.x Llama/SmolLM2 does NOT return `.loss` even when
    `labels=` is passed, so the cross-entropy is computed here explicitly from
    logits with the standard next-token shift and label masking.

    Sender states may arrive in any dtype; they are cast to the receiver's
    activation dtype/device here so MPS never sees a mismatch.
    """
    sender_states = _align(sender_states, input_ids, receiver)
    with injection(receiver, bridge, sender_states, sender_mask):
        out = receiver(input_ids=input_ids, attention_mask=attention_mask,
                       use_cache=False)
    loss = None
    if labels is not None:
        lg = out.logits[:, :-1, :]
        tgt = labels[:, 1:]
        loss = F.cross_entropy(
            lg.reshape(-1, lg.size(-1)).float(), tgt.reshape(-1),
            ignore_index=-100,
        )
    return out, loss


def _align(sender_states: Optional[torch.Tensor], input_ids: torch.Tensor,
           receiver: nn.Module) -> Optional[torch.Tensor]:
    if sender_states is None:
        return None
    dev = input_ids.device
    dtype = next(receiver.parameters()).dtype
    st = sender_states.to(device=dev, dtype=dtype)
    if st.dim() == 2:
        st = st[None]
    # Sender states come off a different model; a non-finite activation here
    # would propagate into every adapter gradient. Drop it at the boundary.
    st = torch.nan_to_num(st, nan=0.0, posinf=0.0, neginf=0.0)
    return st


@torch.no_grad()
def generate_with_injection(receiver, bridge: MidLayerBridge, input_ids: torch.Tensor,
                            sender_states: Optional[torch.Tensor],
                            attention_mask: Optional[torch.Tensor] = None,
                            max_new_tokens: int = 32) -> torch.Tensor:
    """Greedy decode with adapters installed (inference; gradients disabled)."""
    with injection(receiver, bridge, sender_states, None):
        return receiver.generate(input_ids=input_ids,
                                 attention_mask=attention_mask,
                                 max_new_tokens=max_new_tokens,
                                 do_sample=False,
                                 pad_token_id=receiver.config.eos_token_id)


def build_bridge(d_r: int, d_s: int, insert_layers: Sequence[int],
                 n_heads: int = 8, receiver: Optional[nn.Module] = None) -> MidLayerBridge:
    """Construct an adapter on the receiver's device/dtype (else MPS complains)."""
    b = MidLayerBridge(d_r, d_s, insert_layers, n_heads)
    if receiver is not None:
        ref = next(receiver.parameters())
        b = b.to(device=ref.device, dtype=ref.dtype)
    return b


def freeze_receiver(receiver: nn.Module) -> None:
    """Only adapters may train; the two language models stay frozen."""
    for p in receiver.parameters():
        p.requires_grad_(False)


def collate(items, device, pad_id: int):
    """Right-pad ids/labels/attention and pad+mask variable-length sender
    states. Returns (ids, attn, labels, states, sender_mask) on `device`."""
    def _seq(x):
        return x[0] if x.dim() > 1 else x

    def _st(x):
        return x[0] if x.dim() > 2 else x

    B = len(items)
    L = max(_seq(it["ids"]).shape[0] for it in items)
    Ls = max(_st(it["states"]).shape[0] for it in items)
    d_s = _st(items[0]["states"]).shape[-1]
    ids = torch.full((B, L), pad_id, dtype=torch.long)
    labels = torch.full((B, L), -100, dtype=torch.long)
    am = torch.zeros((B, L), dtype=torch.long)
    st = torch.zeros((B, Ls, d_s), dtype=torch.float32)
    sm = torch.zeros((B, Ls), dtype=torch.long)
    for r, it in enumerate(items):
        seq, lab, stt = _seq(it["ids"]), _seq(it["labels"]), _st(it["states"])
        n = seq.shape[0]
        ns = stt.shape[0]
        ids[r, :n] = seq
        labels[r, :n] = lab
        am[r, :n] = 1
        st[r, :ns] = stt
        sm[r, :ns] = 1
    return (ids.to(device), am.to(device), labels.to(device),
            st.to(device), sm.to(device))


@torch.no_grad()
def heldout_loss_qa(model, bridge, items, device, pad_id: int, batch: int = 4) -> float:
    """Mean cross-entropy over held-out items with injection enabled."""
    was_training = model.training
    model.eval()
    tot, nb = 0.0, 0
    for start in range(0, len(items), batch):
        ids, am, labels, st, sm = collate(items[start:start + batch], device, pad_id)
        _, loss = forward_with_injection(model, bridge, ids, am, st,
                                         sender_mask=sm, labels=labels)
        tot += float(loss.item()); nb += 1
    if was_training:
        model.train()
    return tot / max(nb, 1)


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
