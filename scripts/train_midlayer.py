#!/usr/bin/env python3
"""Train the mid-layer cross-attention bridge (both models frozen).

  python3 scripts/train_midlayer.py --epochs 3 --steps 200

Objective: teach the receiver to continue the SENDER's own distribution when
given only the sender's mid-layer states (no sender text). Training data is
(a) sender hidden states for a prompt, (b) the receiver's tokenization of the
sender's ANSWER as targets. The adapter must learn the mapping; the receiver
provides the decoder.

Why this can beat the linear embedding-prefix bridge: injection happens at
layers 6/13/20/27 where the receiver is already reasoning, instead of at the
embedding layer where it would mistake foreign vectors for token embeddings.

Reports held-out loss every epoch and always keeps the best checkpoint.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from latent_a2a.agent import LatentAgent  # noqa: E402
from latent_a2a.midlayer import (  # noqa: E402
    build_bridge, forward_with_injection, freeze_receiver, save_bridge,
)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SENDER_MODEL = os.path.join(ROOT, "models", "Qwen2.5-0.5B-Instruct")
RECEIVER_MODEL = os.path.join(ROOT, "models", "SmolLM2-360M-Instruct")


def build_qa_dataset(sender, receiver, items, sender_layer, max_len, verbose=True):
    """(sender_states, receiver_ids, labels) for QA items."""
    data = []
    for i, it in enumerate(items):
        q, a = it["q"], it["a"]
        s_prompt = f"Question: {q}\nAnswer:"
        sk = sender.tok(s_prompt, return_tensors="pt").input_ids.to(sender.device)
        with torch.no_grad():
            out = sender.model(input_ids=sk, output_hidden_states=True, use_cache=False)
        states = out.hidden_states[sender_layer][0].float()
        r_ids = receiver.tok(s_prompt + " " + a, return_tensors="pt").input_ids.to(receiver.device)
        if r_ids.shape[1] > max_len:
            r_ids = r_ids[:, :max_len]
        labels = r_ids.clone()
        labels[:, : sk.shape[1]] = -100
        data.append({"states": states.cpu(), "ids": r_ids.cpu(), "labels": labels.cpu()})
        if verbose and (i + 1) % 50 == 0:
            print(f"  qa data {i+1}/{len(items)}", flush=True)
    return data


def build_continuation_dataset(sender, receiver, items, sender_layer, max_len, verbose=True):
    """Continuation tasks: the receiver must reproduce real text it was never
    given, driven ONLY by the sender's mid-layer states.

    This is the honest training signal for latent handoff — the supervision is
    real English, not a 0.5B model's self-generated (often wrong) answers.
    """
    data = []
    for i, it in enumerate(items):
        prompt, target = it["prompt"], it["target"]
        sk = sender.tok(prompt, return_tensors="pt").input_ids.to(sender.device)
        with torch.no_grad():
            out = sender.model(input_ids=sk, output_hidden_states=True, use_cache=False)
        states = out.hidden_states[sender_layer][0].float()
        r_ids = receiver.tok(prompt + " " + target, return_tensors="pt").input_ids.to(receiver.device)
        if r_ids.shape[1] > max_len:
            r_ids = r_ids[:, :max_len]
        labels = r_ids.clone()
        labels[:, : sk.shape[1]] = -100
        if (labels != -100).sum() < 2:      # target vanished after truncation
            continue
        data.append({"states": states.cpu(), "ids": r_ids.cpu(), "labels": labels.cpu()})
        if verbose and (i + 1) % 100 == 0:
            print(f"  cont data {i+1}/{len(items)}", flush=True)
    return data


def collate(idx, data, device, pad_id):
    """Right-pad a batch. Sender sequences also vary in length, so they get
    their own key mask; padded key positions are masked out of attention."""
    B = len(idx)
    L = max(data[i]["ids"].shape[1] for i in idx)
    Ls = max(data[i]["states"].shape[0] for i in idx)
    ids = torch.full((B, L), pad_id, dtype=torch.long)
    labels = torch.full((B, L), -100, dtype=torch.long)
    am = torch.zeros((B, L), dtype=torch.long)
    st = torch.zeros((B, Ls, data[idx[0]]["states"].shape[1]), dtype=torch.float32)
    sm = torch.zeros((B, Ls), dtype=torch.long)
    for r, i in enumerate(idx):
        n = data[i]["ids"].shape[1]
        ns = data[i]["states"].shape[0]
        ids[r, :n] = data[i]["ids"][0]
        labels[r, :n] = data[i]["labels"][0]
        am[r, :n] = 1
        st[r, :ns] = data[i]["states"]
        sm[r, :ns] = 1
    return (ids.to(device), am.to(device), labels.to(device),
            st.to(device), sm.to(device))


def run_epoch(model, bridge, data, opt, device, batch, pad_id,
              grad_clip=0.25, log_every=10, max_batches=0):
    model.train()
    order = list(range(len(data)))
    random.shuffle(order)
    tot, nb = 0.0, 0
    for start in range(0, len(order), batch):
        idx = order[start:start + batch]
        if len(idx) < batch:   # drop last partial batch for stability
            break
        ids, am, labels, st, sm = collate(idx, data, device, pad_id)
        _, loss = forward_with_injection(model, bridge, ids, am, st,
                                         sender_mask=sm, labels=labels)
        if not torch.isfinite(loss):          # skip poisoned batches, keep training
            print(f"    batch {nb}: non-finite loss, skipped", flush=True)
            opt.zero_grad(set_to_none=True)
            continue
        opt.zero_grad(set_to_none=True)
        loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(bridge.parameters(), grad_clip)
        if not torch.isfinite(gn):            # gradient blew up -> drop it
            print(f"    batch {nb}: non-finite grad (norm={gn}), skipped", flush=True)
            opt.zero_grad(set_to_none=True)
            continue
        opt.step()
        with torch.no_grad():                 # hard clamp: a diverged gate ruins every later batch
            for blk in bridge.blocks.values():
                blk.gate.clamp_(-2.0, 2.0)
        tot += loss.item(); nb += 1
        if nb % log_every == 0:
            print(f"    batch {nb}: loss={loss.item():.4f} (mean {tot/nb:.4f})", flush=True)
        if max_batches and nb >= max_batches:
            break
    return tot / max(nb, 1), nb


@torch.no_grad()
def heldout_loss(model, bridge, data, device, pad_id, batch=4):
    model.eval()
    tot, nb = 0.0, 0
    for start in range(0, len(data), batch):
        idx = list(range(start, min(start + batch, len(data))))
        ids, am, labels, st, sm = collate(idx, data, device, pad_id)
        _, loss = forward_with_injection(model, bridge, ids, am, st,
                                         sender_mask=sm, labels=labels)
        tot += loss.item(); nb += 1
    return tot / max(nb, 1)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--qa", default=os.path.join(ROOT, "data", "qa.json"))
    ap.add_argument("--continuation",
                    default=os.path.join(ROOT, "data", "continuation.json"))
    ap.add_argument("--cont-train", type=int, default=600,
                    help="continuation items to use (real-text supervision)")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--steps", type=int, default=0, help="cap total batches (0 = full epoch)")
    ap.add_argument("--batch", type=int, default=2)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--sender-layer", type=int, default=16,
                    help="sender mid-layer to inject (24 layers; 16 ~ 2/3 depth)")
    ap.add_argument("--insert", default="6,13,20,27", help="receiver layers")
    ap.add_argument("--heads", type=int, default=8)
    ap.add_argument("--max-len", type=int, default=128)
    ap.add_argument("--heldout", type=int, default=6)
    ap.add_argument("--out", default=os.path.join(ROOT, "bridges", "midlayer.pt"))
    args = ap.parse_args()

    random.seed(0); torch.manual_seed(0)
    device = "mps" if torch.backends.mps.is_available() else "cpu"

    with open(args.qa, encoding="utf-8") as f:
        qa_items = json.load(f)
    qa_train, qa_held = qa_items[:-args.heldout], qa_items[-args.heldout:]
    cont_items = []
    if args.continuation and os.path.exists(args.continuation):
        with open(args.continuation, encoding="utf-8") as f:
            cont_items = json.load(f)
        # hold out the tail of the continuation set too
        cont_items = cont_items[:args.cont_train]
    print(f"device={device} qa_train={len(qa_train)} qa_held={len(qa_held)} "
          f"cont={len(cont_items)} sender_layer={args.sender_layer} insert={args.insert}",
          flush=True)

    sender = LatentAgent("sender", SENDER_MODEL, role="sender", max_new_tokens=8)
    receiver = LatentAgent("receiver", RECEIVER_MODEL, role="receiver", max_new_tokens=8)
    freeze_receiver(receiver.model)
    receiver.model.to(device)

    print("building dataset...", flush=True)
    tr_data = build_qa_dataset(sender, receiver, qa_train, args.sender_layer, args.max_len)
    ho_data = build_qa_dataset(sender, receiver, qa_held, args.sender_layer, args.max_len,
                               verbose=False)
    if cont_items:
        cont_data = build_continuation_dataset(sender, receiver, cont_items,
                                                args.sender_layer, args.max_len)
        tr_data = tr_data + cont_data
        random.shuffle(tr_data)
        print(f"  total train items: {len(tr_data)} (qa {len(qa_train)} + "
              f"continuation {len(cont_data)})", flush=True)

    bridge = build_bridge(receiver.hidden_dim, sender.hidden_dim,
                          [int(x) for x in args.insert.split(",")],
                          n_heads=args.heads, receiver=receiver.model)
    n_par = sum(p.numel() for p in bridge.parameters())
    print(f"adapter params={n_par:,} ({n_par/sum(p.numel() for p in receiver.model.parameters())*100:.2f}% of receiver)", flush=True)

    # baseline: no-injection held-out loss
    pad_id = receiver.tok.pad_token_id or receiver.tok.eos_token_id
    base = heldout_loss(receiver.model, bridge, ho_data, device, pad_id)
    print(f"held-out loss @ init (gate=0, == no injection): {base:.4f}", flush=True)

    opt = torch.optim.AdamW(bridge.parameters(), lr=args.lr, weight_decay=0.01)
    best = base
    best_state = {k: v.clone() for k, v in bridge.state_dict().items()}
    global_batch = 0
    for ep in range(args.epochs):
        t0 = time.time()
        cap = max(1, args.steps - global_batch) if args.steps else 0
        train_loss, nb = run_epoch(receiver.model, bridge, tr_data, opt, device,
                                     args.batch, pad_id, max_batches=cap)
        hl = heldout_loss(receiver.model, bridge, ho_data, device, pad_id)
        marker = ""
        if hl < best:
            best = hl
            best_state = {k: v.clone() for k, v in bridge.state_dict().items()}
            marker = "  <-- best"
        print(f"epoch {ep+1}: train={train_loss:.4f} heldout={hl:.4f} "
              f"(best {best:.4f}, init {base:.4f}, {time.time()-t0:.0f}s){marker}", flush=True)
        global_batch += nb
        if args.steps and global_batch >= args.steps:
            print("step cap reached", flush=True)
            break

    bridge.load_state_dict(best_state)
    save_bridge(bridge, args.out, {
        "sender_model": SENDER_MODEL, "receiver_model": RECEIVER_MODEL,
        "sender_layer": args.sender_layer, "insert_layers": [int(x) for x in args.insert.split(",")],
        "heldout_loss_init": base, "heldout_loss_best": best,
        "params": n_par, "epochs": args.epochs, "lr": args.lr,
    })
    print(f"saved -> {args.out}  (heldout {base:.4f} -> {best:.4f})")


if __name__ == "__main__":
    main()