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
from latent_a2a.wire import LATENT_TYPE, TEXT_TYPE, part_bytes  # noqa: E402


def fetch(url: str):
    with urllib.request.urlopen(url, timeout=15) as r:
        return json.loads(r.read().decode("utf-8"))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--directory", required=True, help="http://IP:PORT of the directory")
    ap.add_argument("action", choices=["list", "card", "ask"])
    ap.add_argument("arg", nargs="?", help="question (ask) or agent name (card)")
    ap.add_argument("--channel", choices=["latent", "text"], default="latent")
    ap.add_argument("--draft-tokens", type=int, default=48)
    ap.add_argument("--answer-tokens", type=int, default=32)
    args = ap.parse_args()

    peers = fetch(args.directory.rstrip("/") + "/agents")

    if args.action == "list":
        for p in peers:
            c = p.get("card", {})
            lat = "latent" if c.get("canReceiveLatent") else "text-only"
            ch = c.get("latentChannel")
            chs = f" sendsHidden={ch['hiddenDim']}d" if ch else ""
            print(f"{p['url']:40s} {c.get('name','?'):20s} role={c.get('role','?'):9s} {lat}{chs}")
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
    print(f"[sender ] {src['stats']['seconds']:.2f}s  draft: {draft!r}")

    if args.channel == "latent" and latent is not None:
        t1 = time.time()
        res = send_task(by_role["receiver"], question=q, parts=[latent])
        print(f"[wire   ] latent {latent['shape']} fp16 = {part_bytes(latent):,} B on the wire")
    else:
        t1 = time.time()
        res = send_task(by_role["receiver"], question=q, parts=[
            {"type": TEXT_TYPE, "text": "A stronger model drafted:\n" + draft}])
        print(f"[wire   ] text draft = {len(draft.encode()):,} B on the wire")

    ans = reply_text(res)
    print(f"[receiver] {res['stats']['seconds']:.2f}s ({res['stats']['mode']})")
    print(f"[answer ] {ans}")
    print(f"[total  ] {time.time()-t0:.2f}s  channel={res['stats']['mode']}")


if __name__ == "__main__":
    main()
