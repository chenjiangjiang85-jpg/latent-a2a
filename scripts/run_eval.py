#!/usr/bin/env python3
"""Evaluate: receiver-alone vs text handoff vs latent handoff on data/qa.json.

Scoring = normalized substring match of the gold answer in the reply.
Reports accuracy, receiver latency, and on-wire handoff bytes per channel.

  python3 scripts/run_eval.py [--limit N]
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from latent_a2a import Bridge  # noqa: E402
from latent_a2a.agent import LatentAgent  # noqa: E402
from latent_a2a.transport import make_agent_server, serve_in_thread  # noqa: E402
from latent_a2a.client import send_task, reply_text, reply_parts  # noqa: E402
from latent_a2a.wire import TEXT_TYPE, LATENT_TYPE, part_bytes  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SENDER_MODEL = os.path.join(ROOT, "models", "Qwen2.5-0.5B-Instruct")
RECEIVER_MODEL = os.path.join(ROOT, "models", "SmolLM2-360M-Instruct")


def norm(s: str) -> str:
    s = s.lower()
    s = re.sub(r"[^a-z0-9 ]+", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def hit(reply: str, gold: str) -> bool:
    return norm(gold) in norm(reply)


def find_bridge() -> str:
    for cand in ("qwen05b_smolm2.npz", "sender_to_receiver.npz"):
        p = os.path.join(ROOT, "bridges", cand)
        if os.path.exists(p):
            return p
    raise SystemExit("no bridge found — run scripts/fit_bridge.py first")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--port-receiver", type=int, default=18202)
    ap.add_argument("--port-sender", type=int, default=18201)
    args = ap.parse_args()

    with open(os.path.join(ROOT, "data", "qa.json"), encoding="utf-8") as f:
        qa = json.load(f)
    if args.limit:
        qa = qa[: args.limit]

    bridge = Bridge.load(find_bridge())
    sender = LatentAgent("sender", SENDER_MODEL, role="sender", bridge=bridge,
                         max_new_tokens=40)
    receiver = LatentAgent("receiver", RECEIVER_MODEL, role="receiver", bridge=bridge,
                           max_new_tokens=24)
    serve_in_thread(make_agent_server(sender, "127.0.0.1", args.port_sender))
    serve_in_thread(make_agent_server(receiver, "127.0.0.1", args.port_receiver))
    S_URL = f"http://127.0.0.1:{args.port_sender}"
    R_URL = f"http://127.0.0.1:{args.port_receiver}"

    rows = []
    agg = {
        "alone":   {"hit": 0, "sec": 0.0, "wire": 0},
        "text":    {"hit": 0, "sec": 0.0, "wire": 0},
        "latent":  {"hit": 0, "sec": 0.0, "wire": 0},
    }

    for i, item in enumerate(qa, 1):
        q, gold = item["q"], item["a"]

        # 1) receiver alone
        r0 = send_task(R_URL, question=q)
        a0 = reply_text(r0)
        ok0 = hit(a0, gold)
        agg["alone"]["hit"] += ok0
        agg["alone"]["sec"] += r0["stats"]["seconds"]

        # 2) sender draft once (shared by both handoff channels)
        src = send_task(S_URL, question=q)
        parts = reply_parts(src)
        draft = next(p["text"] for p in parts if p["type"] == TEXT_TYPE)
        latent = next(p for p in parts if p["type"] == LATENT_TYPE)

        # text handoff
        r1 = send_task(R_URL, question=q, parts=[
            {"type": TEXT_TYPE,
             "text": "A stronger model produced this draft:\n" + draft}])
        a1 = reply_text(r1)
        ok1 = hit(a1, gold)
        agg["text"]["hit"] += ok1
        agg["text"]["sec"] += r1["stats"]["seconds"]
        agg["text"]["wire"] += len(("A stronger model produced this draft:\n" + draft).encode())

        # latent handoff
        r2 = send_task(R_URL, question=q, parts=[latent])
        a2 = reply_text(r2)
        ok2 = hit(a2, gold)
        agg["latent"]["hit"] += ok2
        agg["latent"]["sec"] += r2["stats"]["seconds"]
        agg["latent"]["wire"] += part_bytes(latent)

        rows.append({"q": q, "gold": gold, "alone": a0, "ok_alone": ok0,
                     "text": a1, "ok_text": ok1, "latent": a2, "ok_latent": ok2})
        print(f"[{i}/{len(qa)}] {q[:48]:50s} gold={gold!r} "
              f"alone={int(ok0)} text={int(ok1)} latent={int(ok2)}", flush=True)

    n = len(qa)
    print("\n" + "=" * 74)
    print(f"{'channel':10s} {'accuracy':>10s} {'recv s/case':>12s} {'wire B/case':>13s}")
    for k in ("alone", "text", "latent"):
        acc = agg[k]["hit"] / n
        sec = agg[k]["sec"] / n
        wire = agg[k]["wire"] / n
        wire_s = f"{wire:,.0f}" if k != "alone" else "-"
        print(f"{k:10s} {acc*100:9.1f}% {sec:12.3f} {wire_s:>13s}")
    print("=" * 74)

    out = os.path.join(ROOT, "data", "eval_results.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump({"bridge": bridge.bridge_id, "n": n,
                   "aggregate": {k: {**v, "accuracy": v["hit"] / n}
                                 for k, v in agg.items()},
                   "rows": rows}, f, ensure_ascii=False, indent=2)
    print(f"saved -> {out}")


if __name__ == "__main__":
    main()
