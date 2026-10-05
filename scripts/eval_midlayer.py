#!/usr/bin/env python3
"""Evaluate the trained mid-layer bridge against every channel.

  python3 scripts/eval_midlayer.py --bridge bridges/midlayer.pt --limit 28

Arms (all on the SAME hand-written data/qa.json so numbers stay comparable
with the README table):
  alone  - receiver alone, no handoff
  text   - sender's text draft in the prompt
  latent - linear bridge, embedding-prefix injection (pre-training baseline)
  mid    - trained cross-attention adapters at receiver layers 6/13/20/27
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from latent_a2a.agent import LatentAgent  # noqa: E402
from latent_a2a.bridge import Bridge  # noqa: E402
from latent_a2a.midlayer import (  # noqa: E402
    build_bridge, forward_with_injection, freeze_receiver, generate_with_injection,
    load_bridge,
)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SENDER_MODEL = os.path.join(ROOT, "models", "Qwen2.5-0.5B-Instruct")
RECEIVER_MODEL = os.path.join(ROOT, "models", "SmolLM2-360M-Instruct")


def norm(s: str) -> str:
    s = re.sub(r"[^a-z0-9 ]+", " ", s.lower())
    return re.sub(r"\s+", " ", s).strip()


def hit(reply: str, gold: str) -> bool:
    return norm(gold) in norm(reply)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bridge", default=os.path.join(ROOT, "bridges", "midlayer.pt"))
    ap.add_argument("--linear", default=os.path.join(ROOT, "bridges", "qwen05b_smolm2.npz"))
    ap.add_argument("--sender-layer", type=int, default=16)
    ap.add_argument("--draft-tokens", type=int, default=40)
    ap.add_argument("--answer-tokens", type=int, default=24)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", default=os.path.join(ROOT, "data", "eval_midlayer.json"))
    args = ap.parse_args()

    with open(os.path.join(ROOT, "data", "qa.json"), encoding="utf-8") as f:
        qa = json.load(f)
    if args.limit:
        qa = qa[: args.limit]

    sender = LatentAgent("sender", SENDER_MODEL, role="sender", max_new_tokens=args.draft_tokens)
    receiver = LatentAgent("receiver", RECEIVER_MODEL, role="receiver",
                           max_new_tokens=args.answer_tokens)
    freeze_receiver(receiver.model)
    device = receiver.device

    lin = Bridge.load(args.linear)
    mid = load_bridge(args.bridge)
    mid = mid.to(device=device, dtype=next(receiver.model.parameters()).dtype)
    gate_vals = [round(float(mid.blocks[k].gate.item()), 3) for k in mid.blocks]
    print(f"mid-layer adapters at receiver layers {mid.insert_layers}; "
          f"gate values {gate_vals}")

    arms = ["alone", "text", "latent", "mid"]
    agg = {a: {"hit": 0, "sec": 0.0} for a in arms}
    rows = []

    for i, it in enumerate(qa, 1):
        q, gold = it["q"], it["a"]

        t0 = time.time()
        a_alone = receiver.generate_text(q + "\nAnswer:", args.answer_tokens)
        agg["alone"]["hit"] += hit(a_alone, gold); agg["alone"]["sec"] += time.time() - t0

        text, S, _ = sender.draft(q, args.draft_tokens)

        t0 = time.time()
        a_text = receiver.generate_text(
            f"Question: {q}\n\nA stronger model drafted this answer:\n{text}\n\n"
            f"Answer the question concisely.\nAnswer:", args.answer_tokens)
        agg["text"]["hit"] += hit(a_text, gold); agg["text"]["sec"] += time.time() - t0

        X = lin.apply(S)
        ids_q = receiver.tok(q, return_tensors="pt").input_ids.to(device)
        emb_q = receiver.model.get_input_embeddings()(ids_q).float()[0].cpu().numpy()
        t0 = time.time()
        a_lat = receiver.generate_from_embeds(np.vstack([emb_q, X]), args.answer_tokens)
        agg["latent"]["hit"] += hit(a_lat, gold); agg["latent"]["sec"] += time.time() - t0

        # mid-layer: receiver sees ONLY its own question tokens; the sender's
        # states arrive through the adapters at layers 6/13/20/27.
        s_prompt = f"Question: {q}\nAnswer:"
        sk = sender.tok(s_prompt, return_tensors="pt").input_ids.to(sender.device)
        with torch.no_grad():
            so = sender.model(input_ids=sk, output_hidden_states=True, use_cache=False)
        st = so.hidden_states[args.sender_layer][0].float()[None].to(device)
        r_ids = receiver.tok(s_prompt, return_tensors="pt").input_ids.to(device)
        r_am = torch.ones_like(r_ids)
        t0 = time.time()
        gids = generate_with_injection(receiver.model, mid, r_ids, st, r_am,
                                       max_new_tokens=args.answer_tokens)
        a_mid = receiver.tok.decode(gids[0], skip_special_tokens=True)
        agg["mid"]["hit"] += hit(a_mid, gold); agg["mid"]["sec"] += time.time() - t0

        row = {"q": q, "gold": gold, "alone": a_alone, "text": a_text,
               "latent": a_lat, "mid": a_mid,
               "hits": {a: hit(v, gold) for a, v in
                        (("alone", a_alone), ("text", a_text),
                         ("latent", a_lat), ("mid", a_mid))}}
        rows.append(row)
        print(f"[{i}/{len(qa)}] {q[:40]:42s} " +
              " ".join(f"{a}={int(row['hits'][a])}" for a in arms), flush=True)

    n = len(qa)
    print("\n" + "=" * 66)
    print(f"{'arm':10s} {'accuracy':>10s} {'s/case':>9s}")
    for a in arms:
        print(f"{a:10s} {agg[a]['hit']/n*100:9.1f}% {agg[a]['sec']/n:9.3f}")
    print("=" * 66)

    with open(args.out, "w", encoding="utf-8") as f:
        json.dump({"n": n, "sender_layer": args.sender_layer,
                   "insert_layers": mid.insert_layers,
                   "aggregate": {a: {**v, "accuracy": v["hit"] / n}
                                 for a, v in agg.items()}, "rows": rows},
                  f, ensure_ascii=False, indent=2)
    print(f"saved -> {args.out}")


if __name__ == "__main__":
    main()