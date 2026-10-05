#!/usr/bin/env python3
"""latent-a2a CLI — the client 老板 runs to connect.

  # discover peers
  python3 scripts/a2a_cli.py --directory http://192.168.x.x:18100 list

  # ask via the latent channel (default): sender drafts, hidden states +
  # bridge cross the wire, receiver answers from the continuous prefix
  python3 scripts/a2a_cli.py --directory http://192.168.x.x:18100 ask "问题"

  # force the plain-text handoff for comparison
  python3 scripts/a2a_cli.py --directory ... ask "问题" --channel text

  # show an agent card
  python3 scripts/a2a_cli.py --directory ... card sender-qwen
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from latent_a2a.client import (  # noqa: E402
    get_card, reply_parts, reply_text, send_task,
)
from latent_a2a.wire import (  # noqa: E402
    DIST_TYPE, LATENT_TYPE, MID_TYPE, TEXT_TYPE, part_bytes,
)


def fetch(url: str):
    with urllib.request.urlopen(url, timeout=15) as r:
        return json.loads(r.read().decode("utf-8"))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--directory", required=True, help="http://IP:PORT of the directory")
    ap.add_argument("action", choices=["list", "card", "ask"])
    ap.add_argument("arg", nargs="?", help="question (ask) or agent name (card)")
    ap.add_argument("--channel", choices=["mid", "dist", "latent", "text"],
                    default="mid",
                    help="mid = trained cross-attention adapters at receiver "
                         "layers 6/13/20/27 (92.9%% measured, no text on wire); "
                         "dist = pre-sampling top-k; latent = linear bridge, "
                         "embedding prefix; text = plain draft")
    ap.add_argument("--dist-weight", type=float, default=1.0)
    ap.add_argument("--draft-tokens", type=int, default=48)
    ap.add_argument("--answer-tokens", type=int, default=32)
    args = ap.parse_args()

    peers = fetch(args.directory.rstrip("/") + "/agents")

    if args.action == "list":
        for p in peers:
            c = p.get("card", {})
            caps = []
            if c.get("canReceiveMid"):
                caps.append("mid")
            if c.get("canReceiveDist"):
                caps.append("dist")
            if c.get("canReceiveLatent"):
                caps.append("latent")
            if not caps:
                caps.append("text-only")
            ch = c.get("latentChannel")
            chs = f" sendsHidden={ch['hiddenDim']}d" if ch else ""
            print(f"{p['url']:40s} {c.get('name','?'):20s} role={c.get('role','?'):9s} "
                  f"recv={'+'.join(caps)}{chs}")
        return

    if args.action == "card":
        target = None
        for p in peers:
            if p.get("card", {}).get("name") == (args.arg or ""):
                target = p["url"]
        if not target:
            print(f"agent {args.arg!r} not found; try `list`", file=sys.stderr)
            sys.exit(1)
        print(json.dumps(get_card(target), ensure_ascii=False, indent=2))
        return

    # ---- ask ---------------------------------------------------------------
    if not args.arg:
        ap.error("ask requires a question")
    by_role = {}
    for p in peers:
        role = p.get("card", {}).get("role")
        if role:
            by_role.setdefault(role, p["url"])
    if "sender" not in by_role or "receiver" not in by_role:
        print(f"need both sender and receiver in directory; found roles: "
              f"{sorted(by_role)}", file=sys.stderr)
        sys.exit(1)

    q = args.arg
    t0 = time.time()
    src = send_task(by_role["sender"], question=q)
    parts = reply_parts(src)
    draft = next((p["text"] for p in parts if p["type"] == TEXT_TYPE), "")
    latent = next((p for p in parts if p["type"] == LATENT_TYPE), None)
    dist = next((p for p in parts if p["type"] == DIST_TYPE), None)
    mid = next((p for p in parts if p["type"] == MID_TYPE), None)
    print(f"[sender ] {src['stats']['seconds']:.2f}s  draft: {draft!r}")

    recv_card = get_card(by_role["receiver"])
    sent_parts = []
    if args.channel == "mid" and mid is not None and recv_card.get("canReceiveMid"):
        sent_parts.append(mid)
        print(f"[wire   ] mid {mid['shape']} fp16 @sender-layer"
              f"{mid.get('bridgeId','')[-3:]} = {part_bytes(mid):,} B  (no text on the wire)")
    elif args.channel == "dist" and dist is not None and recv_card.get("canReceiveDist"):
        sent_parts.append(dist)
        print(f"[wire   ] dist top-{dist['shape'][1]} pre-sampling = "
              f"{part_bytes(dist):,} B  (no text on the wire)")
    elif args.channel == "latent" and latent is not None:
        sent_parts.append(latent)
        print(f"[wire   ] latent {latent['shape']} fp16 = {part_bytes(latent):,} B")
    else:
        sent_parts.append({"type": TEXT_TYPE,
                           "text": "A stronger model drafted:\n" + draft})
        print(f"[wire   ] text draft = {len(draft.encode()):,} B")

    t1 = time.time()
    res = send_task(by_role["receiver"], question=q, parts=sent_parts)
    ans = reply_text(res)
    if res["stats"].get("mode") == "mid":
        # the adapters were trained on a "Question: ...\nAnswer: ..." template,
        # so the receiver emits that frame back; keep only the answer span.
        import re as _re
        m = _re.search(r"Answer:\s*(.+?)(?:\n|$)", ans)
        if m:
            ans = m.group(1).strip()
    print(f"[receiver] {res['stats']['seconds']:.2f}s ({res['stats']['mode']})")
    print(f"[answer ] {ans}")
    print(f"[total  ] {time.time()-t0:.2f}s  channel={res['stats']['mode']}")


if __name__ == "__main__":
    main()
