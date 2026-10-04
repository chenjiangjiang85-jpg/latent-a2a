#!/usr/bin/env python3
"""Four-arm evaluation: alone / text / latent / dist(pre-sampling).

  python3 scripts/run_eval_dist.py [--limit N]

`dist` ships the sender's top-k logprobs BEFORE the token sample and blends
them into the receiver's own distribution at each step — the channel that
actually crosses the 17-bit token bottleneck.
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
from latent_a2a import Bridge  # noqa: E402
from latent_a2a.agent import LatentAgent  # noqa: E402
from latent_a2a.wire import LATENT_TYPE, TEXT_TYPE, pack_dist, pack_latent, part_bytes  # noqa: E402

torch.set_grad_enabled(False)
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SENDER_MODEL = os.path.join(ROOT, "models", "Qwen2.5-0.5B-Instruct")
RECEIVER_MODEL = os.path.join(ROOT, "models", "SmolLM2-360M-Instruct")


def norm(s: str) -> str:
    s = re.sub(r"[^a-z0-9 ]+", " ", s.lower())
    return re.sub(r"\s+", " ", s).strip()


def hit(reply: str, gold: str) -> bool:
    return norm(gold) in norm(reply)


def find_bridge() -> str:
    for cand in ("qwen05b_smolm2.npz", "sender_to_receiver.npz"):
        p = os.path.join(ROOT, "bridges", cand)
        if os.path.exists(p):
            return p
    raise SystemExit("no bridge — run scripts/fit_bridge.py")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--top-k", type=int, default=32)
    ap.add_argument("--draft-tokens", type=int, default=40)
    ap.add_argument("--answer-tokens", type=int, default=24)
    ap.add_argument("--weights", default="1.0,0.7,0.4",
                    help="comma-separated dist blend weights to sweep")
    args = ap.parse_args()

    with open(os.path.join(ROOT, "data", "qa.json"), encoding="utf-8") as f:
        qa = json.load(f)
    if args.limit:
        qa = qa[: args.limit]
    weights = [float(w) for w in args.weights.split(",")]

    bridge = Bridge.load(find_bridge())
    sender = LatentAgent("sender", SENDER_MODEL, role="sender", bridge=bridge,
                         max_new_tokens=args.draft_tokens)
    recv = LatentAgent("receiver", RECEIVER_MODEL, role="receiver", bridge=bridge,
                       sender_tokenizer=SENDER_MODEL,
                       max_new_tokens=args.answer_tokens)

    arms = ["alone", "text", "latent"] + [f"dist@{w}" for w in weights]
    agg = {a: {"hit": 0, "sec": 0.0, "wire": 0} for a in arms}
    rows = []

    for i, item in enumerate(qa, 1):
        q, gold = item["q"], item["a"]

        t0 = time.time()
        a_alone = recv.generate_text(q + "\nAnswer:", args.answer_tokens)
        agg["alone"]["hit"] += hit(a_alone, gold)
        agg["alone"]["sec"] += time.time() - t0

        text, S, lp, sid, dt_s = sender.draft_topk(q, args.draft_tokens,
                                                    top_k=args.top_k)

        t0 = time.time()
        a_text = recv.generate_text(
            f"Draft:\n{text}\nQuestion: {q}\nAnswer:", args.answer_tokens)
        agg["text"]["hit"] += hit(a_text, gold)
        agg["text"]["sec"] += time.time() - t0
        agg["text"]["wire"] += len(text.encode())

        # latent arm (post-sampling hidden + bridge, injected after question)
        X = bridge.apply(S)
        ids_q = recv.tok(q, return_tensors="pt").input_ids.to(recv.device)
        emb_q = recv.model.get_input_embeddings()(ids_q).float()[0].cpu().numpy()
        t0 = time.time()
        a_lat = recv.generate_from_embeds(np.vstack([emb_q, X]),
                                          args.answer_tokens)
        agg["latent"]["hit"] += hit(a_lat, gold)
        agg["latent"]["sec"] += time.time() - t0
        agg["latent"]["wire"] += part_bytes(
            pack_latent(S.astype(np.float16), bridge.bridge_id))

        dist_outputs = {}
        for w in weights:
            t0 = time.time()
            a_dis = recv.generate_with_dist_prefix(q, lp, sid,
                                                   args.answer_tokens, weight=w)
            arm = f"dist@{w}"
            agg[arm]["hit"] += hit(a_dis, gold)
            agg[arm]["sec"] += time.time() - t0
            agg[arm]["wire"] += part_bytes(
                pack_dist(lp, sid, sender.vocab_size, recv.vocab_size,
                          bridge.bridge_id))
            dist_outputs[str(w)] = a_dis

        row = {"q": q, "gold": gold, "alone": a_alone, "text": a_text,
               "latent": a_lat, "dist": dist_outputs,
               "hits": {"alone": hit(a_alone, gold), "text": hit(a_text, gold),
                        "latent": hit(a_lat, gold)}}
        for w in weights:
            row["hits"][f"dist@{w}"] = hit(dist_outputs[str(w)], gold)
        rows.append(row)
        print(f"[{i}/{len(qa)}] {q[:42]:44s} gold={gold!r:12s} "
              + " ".join(f"{a}={int(row['hits'][a])}" for a in arms), flush=True)

    n = len(qa)
    print("\n" + "=" * 82)
    print(f"{'arm':12s} {'accuracy':>10s} {'s/case':>9s} {'wire B/case':>13s}")
    for a in arms:
        acc = agg[a]["hit"] / n
        wire = f"{agg[a]['wire']/n:,.0f}" if a != "alone" else "-"
        print(f"{a:12s} {acc*100:9.1f}% {agg[a]['sec']/n:9.3f} {wire:>13s}")
    print("=" * 82)

    out = os.path.join(ROOT, "data", "eval_results_dist.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump({"bridge": bridge.bridge_id, "n": n, "top_k": args.top_k,
                   "aggregate": {a: {**v, "accuracy": v["hit"] / n}
                                 for a, v in agg.items()},
                   "rows": rows}, f, ensure_ascii=False, indent=2)
    print(f"saved -> {out}")


if __name__ == "__main__":
    main()
