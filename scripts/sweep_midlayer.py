#!/usr/bin/env python3
"""Which SENDER layer should the mid channel ship?

  python3 scripts/sweep_midlayer.py --layers 8,12,16,20 --steps 30

This is not a geometry sweep. The linear-bridge sweep earlier showed that held-
out cosine is ANTI-correlated with task accuracy (layer 0: cos 0.84 -> 10.7%;
last layer: cos 0.55 -> 28.6%). So every candidate here is scored by the actual
metric: how much held-out QA cross-entropy the adapter reduces versus injecting
nothing. Winner by loss reduction, full eval follows.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from latent_a2a.agent import LatentAgent  # noqa: E402
from latent_a2a.midlayer import (  # noqa: E402
    build_bridge, forward_with_injection, freeze_receiver, heldout_loss_qa,
)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SENDER_MODEL = os.path.join(ROOT, "models", "Qwen2.5-0.5B-Instruct")
RECEIVER_MODEL = os.path.join(ROOT, "models", "SmolLM2-360M-Instruct")


def build_states(sender, texts, layer):
    """Sender hidden states at `layer` for each prompt (precomputed once)."""
    out = []
    for t in texts:
        ids = sender.tok(t, return_tensors="pt").input_ids.to(sender.device)
        with torch.no_grad():
            o = sender.model(input_ids=ids, output_hidden_states=True, use_cache=False)
        out.append(o.hidden_states[layer][0].float().cpu())
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--layers", default="8,12,16,20")
    ap.add_argument("--insert", default="6,13,20,27")
    ap.add_argument("--steps", type=int, default=40)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--cont", default=os.path.join(ROOT, "data", "continuation.json"))
    ap.add_argument("--n-cont", type=int, default=200)
    ap.add_argument("--out", default=os.path.join(ROOT, "data", "midlayer_sweep.json"))
    args = ap.parse_args()

    random.seed(0); torch.manual_seed(0)
    device = "mps" if torch.backends.mps.is_available() else "cpu"

    with open(os.path.join(ROOT, "data", "qa.json"), encoding="utf-8") as f:
        qa = json.load(f)
    qa_train, qa_held = qa[:-6], qa[-6:]
    cont = []
    if os.path.exists(args.cont):
        with open(args.cont, encoding="utf-8") as f:
            cont = json.load(f)[: args.n_cont]

    sender = LatentAgent("s", SENDER_MODEL, role="sender", max_new_tokens=8)
    receiver = LatentAgent("r", RECEIVER_MODEL, role="receiver", max_new_tokens=8)
    freeze_receiver(receiver.model)
    receiver.model.to(device)
    pad_id = receiver.tok.pad_token_id or receiver.tok.eos_token_id

    qa_prompts = [f"Question: {it['q']}\nAnswer:" for it in qa]
    qa_full = [f"Question: {it['q']}\nAnswer: {it['a']}" for it in qa]
    cont_prompts = [c["prompt"] for c in cont]
    cont_full = [f"{c['prompt']} {c['target']}" for c in cont]

    # receiver-side tokenisation + label masks (layer-independent, done once)
    def prep(prompts, fulls):
        items = []
        for p, f in zip(prompts, fulls):
            pid = sender.tok(p, return_tensors="pt").input_ids.shape[1]
            rid = receiver.tok(f, return_tensors="pt").input_ids
            if rid.shape[1] > 128:
                rid = rid[:, :128]
            lab = rid.clone(); lab[:, :pid] = -100
            if (lab != -100).sum() < 2:
                continue
            items.append((rid[0], lab[0]))
        return items

    tr_items = prep(qa_prompts[:-6] + cont_prompts, qa_full[:-6] + cont_full)
    ho_items = prep(qa_prompts[-6:], qa_full[-6:])
    # held-out slice must line up with the tail of the TRAIN prompt list
    _ho_prompts = qa_prompts[:-6]
    n_ho = len(ho_items)
    print(f"train items={len(tr_items)} heldout={len(ho_items)} device={device}", flush=True)

    results = []
    for layer in [int(x) for x in args.layers.split(",")]:
        t0 = time.time()
        states = build_states(sender, qa_prompts + cont_prompts, layer)
        # held-out states are the last n_ho entries of the TRAIN state list
        ho_states = states[len(qa_prompts) - 6 - n_ho:] if n_ho else states[:0]
        tr_states = states

        data = [{"ids": i, "labels": l, "states": s}
                for (i, l), s in zip(tr_items, tr_states)]
        # tr_states ends with the held-out slice (prep dropped at most 1-2 items)
        ho = [{"ids": i, "labels": l, "states": s}
              for (i, l), s in zip(ho_items, tr_states[-n_ho:])]

        bridge = build_bridge(receiver.hidden_dim, sender.hidden_dim,
                              [int(x) for x in args.insert.split(",")],
                              receiver=receiver.model)
        base = heldout_loss_qa(receiver.model, bridge, ho, device, pad_id)
        opt = torch.optim.AdamW(bridge.parameters(), lr=args.lr, weight_decay=0.01)

        nb = 0
        for _ in range(args.steps):
            idx = random.sample(range(len(data)), min(args.batch, len(data)))
            L = max(data[i]["ids"].shape[0] for i in idx)
            Ls = max(data[i]["states"].shape[0] for i in idx)
            ids = torch.full((len(idx), L), pad_id, dtype=torch.long)
            labels = torch.full((len(idx), L), -100, dtype=torch.long)
            am = torch.zeros((len(idx), L), dtype=torch.long)
            st = torch.zeros((len(idx), Ls, sender.hidden_dim))
            sm = torch.zeros((len(idx), Ls), dtype=torch.long)
            for r, i in enumerate(idx):
                n = data[i]["ids"].shape[0]; ns = data[i]["states"].shape[0]
                ids[r, :n] = data[i]["ids"]; labels[r, :n] = data[i]["labels"]; am[r, :n] = 1
                st[r, :ns] = data[i]["states"]; sm[r, :ns] = 1
            _, loss = forward_with_injection(receiver.model, bridge, ids.to(device),
                                             am.to(device), st.to(device),
                                             sender_mask=sm.to(device),
                                             labels=labels.to(device))
            if not torch.isfinite(loss):
                continue
            opt.zero_grad(set_to_none=True); loss.backward()
            gn = torch.nn.utils.clip_grad_norm_(bridge.parameters(), 0.25)
            if torch.isfinite(gn):
                opt.step(); nb += 1

        final = heldout_loss_qa(receiver.model, bridge, ho, device, pad_id)
        gates = [round(float(bridge.blocks[k].gate.item()), 4) for k in bridge.blocks]
        results.append({"layer": layer, "base": base, "final": final,
                        "gain": base - final, "steps": nb,
                        "gates": gates, "sec": round(time.time() - t0, 1)})
        print(f"layer {layer:>2}: heldout {base:.4f} -> {final:.4f} "
              f"(gain {base-final:+.4f}, {nb} steps, gates {gates})", flush=True)

    best = max(results, key=lambda r: r["gain"])
    print(f"\nBEST sender layer: {best['layer']} (gain {best['gain']:+.4f})")
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump({"results": results, "best_layer": best["layer"]}, f, indent=2)
    print(f"saved -> {args.out}")


if __name__ == "__main__":
    main()