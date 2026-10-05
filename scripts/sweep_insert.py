#!/usr/bin/env python3
"""Which RECEIVER layers should carry the adapters?

  python3 scripts/sweep_insert.py --configs 3,8,14,20,27 --steps 120

Same discipline as sweep_midlayer.py: scored by held-out cross-entropy, never by
a geometry proxy. Insertion density follows Flamingo/XBridge practice — too few
adapters underfit the mapping, too many overfit — so density is swept alongside
position.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from latent_a2a.agent import LatentAgent  # noqa: E402
from latent_a2a.midlayer import (  # noqa: E402
    build_bridge, collate, forward_with_injection, freeze_receiver,
    heldout_loss_qa,
)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SENDER_MODEL = os.path.join(ROOT, "models", "Qwen2.5-0.5B-Instruct")
RECEIVER_MODEL = os.path.join(ROOT, "models", "SmolLM2-360M-Instruct")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--configs", default="6,13,20,27|3,8,14,20,27|10,21|6,13,20",
                    help="pipe-separated receiver layer sets")
    ap.add_argument("--sender-layer", type=int, default=16)
    ap.add_argument("--steps", type=int, default=120)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--n-cont", type=int, default=400)
    ap.add_argument("--out", default=os.path.join(ROOT, "data", "insert_sweep.json"))
    args = ap.parse_args()

    random.seed(0); torch.manual_seed(0)
    device = "mps" if torch.backends.mps.is_available() else "cpu"

    with open(os.path.join(ROOT, "data", "qa.json"), encoding="utf-8") as f:
        qa = json.load(f)
    with open(os.path.join(ROOT, "data", "continuation.json"), encoding="utf-8") as f:
        cont = json.load(f)[: args.n_cont]

    sender = LatentAgent("s", SENDER_MODEL, role="sender", max_new_tokens=8)
    receiver = LatentAgent("r", RECEIVER_MODEL, role="receiver", max_new_tokens=8)
    freeze_receiver(receiver.model)
    receiver.model.to(device)
    pad_id = receiver.tok.pad_token_id or receiver.tok.eos_token_id

    qa_tr, qa_ho = qa[:-6], qa[-6:]
    prompts = ([f"Question: {it['q']}\nAnswer:" for it in qa_tr]
               + [c["prompt"] for c in cont])
    fulls = ([f"Question: {it['q']}\nAnswer: {it['a']}" for it in qa_tr]
             + [f"{c['prompt']} {c['target']}" for c in cont])

    def states_for(texts, layer):
        out = []
        for t in texts:
            ids = sender.tok(t, return_tensors="pt").input_ids.to(sender.device)
            with torch.no_grad():
                o = sender.model(input_ids=ids, output_hidden_states=True,
                                 use_cache=False)
            out.append(o.hidden_states[layer][0].float().cpu())
        return out

    st_tr = states_for(prompts, args.sender_layer)
    ho_prompts = [f"Question: {it['q']}\nAnswer:" for it in qa_ho]
    ho_fulls = [f"Question: {it['q']}\nAnswer: {it['a']}" for it in qa_ho]
    st_ho = states_for(ho_prompts, args.sender_layer)

    def prep(ps, fs, sts):
        items = []
        for p, f, s in zip(ps, fs, sts):
            pid = sender.tok(p, return_tensors="pt").input_ids.shape[1]
            rid = receiver.tok(f, return_tensors="pt").input_ids
            if rid.shape[1] > 128:
                rid = rid[:, :128]
            lab = rid.clone(); lab[:, :pid] = -100
            if (lab != -100).sum() < 2:
                continue
            items.append({"ids": rid[0].cpu(), "labels": lab[0].cpu(),
                          "states": s})
        return items

    tr = prep(prompts, fulls, st_tr)
    ho = prep(ho_prompts, ho_fulls, st_ho)
    print(f"train={len(tr)} heldout={len(ho)} device={device}", flush=True)

    results = []
    for cfg in args.configs.split("|"):
        layers = [int(x) for x in cfg.split(",")]
        t0 = time.time()
        bridge = build_bridge(receiver.hidden_dim, sender.hidden_dim, layers,
                              receiver=receiver.model)
        base = heldout_loss_qa(receiver.model, bridge, ho, device, pad_id)
        opt = torch.optim.AdamW(bridge.parameters(), lr=args.lr, weight_decay=0.01)
        nb = 0
        for _ in range(args.steps):
            idx = random.sample(range(len(tr)), min(args.batch, len(tr)))
            ids, am, labels, st, sm = collate([tr[i] for i in idx], device, pad_id)
            _, loss = forward_with_injection(receiver.model, bridge, ids, am, st,
                                             sender_mask=sm, labels=labels)
            if not torch.isfinite(loss):
                continue
            opt.zero_grad(set_to_none=True); loss.backward()
            gn = torch.nn.utils.clip_grad_norm_(bridge.parameters(), 0.25)
            if torch.isfinite(gn):
                opt.step(); nb += 1
        final = heldout_loss_qa(receiver.model, bridge, ho, device, pad_id)
        n_par = sum(p.numel() for p in bridge.parameters())
        results.append({"layers": layers, "base": base, "final": final,
                        "gain": base - final, "params": n_par,
                        "steps": nb, "sec": round(time.time() - t0, 1)})
        print(f"insert {str(layers):18s} {base:.4f} -> {final:.4f} "
              f"(gain {base-final:+.4f}, {n_par/1e6:.1f}M params, {nb} steps)", flush=True)

    best = max(results, key=lambda r: r["gain"])
    print(f"\nBEST insertion: {best['layers']} (gain {best['gain']:+.4f})")
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump({"results": results, "best": best["layers"]}, f, indent=2)
    print(f"saved -> {args.out}")


if __name__ == "__main__":
    main()