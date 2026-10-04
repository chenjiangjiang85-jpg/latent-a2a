#!/usr/bin/env python3
"""End-to-end demo: sender -> (text | latent+bridge) -> receiver.

Starts a directory + sender agent + receiver agent on localhost, then runs
one question through both channels and prints outputs + on-wire byte costs.

  python3 scripts/run_demo.py
"""

from __future__ import annotations

import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from latent_a2a import Bridge  # noqa: E402
from latent_a2a.agent import LatentAgent  # noqa: E402
from latent_a2a.transport import make_agent_server, serve_in_thread  # noqa: E402
from latent_a2a.directory import make_directory_server  # noqa: E402
from latent_a2a.client import send_task, reply_text, reply_parts, register, get_card  # noqa: E402
from latent_a2a.wire import TEXT_TYPE, LATENT_TYPE, part_bytes  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SENDER_MODEL = os.path.join(ROOT, "models", "Qwen2.5-0.5B-Instruct")
RECEIVER_MODEL = os.path.join(ROOT, "models", "SmolLM2-360M-Instruct")
BRIDGE_PATH = None
for cand in (
    os.path.join(ROOT, "bridges", "qwen05b_smolm2.npz"),
    os.path.join(ROOT, "bridges", "sender_to_receiver.npz"),
):
    if os.path.exists(cand):
        BRIDGE_PATH = cand
        break

QUESTION = "Explain in one sentence why KV-cache reuse across models reduces prefill cost."


def main() -> None:
    assert BRIDGE_PATH, f"no bridge found under {ROOT}/bridges — run scripts/fit_bridge.py first"
    bridge = Bridge.load(BRIDGE_PATH)
    print(f"bridge_id={bridge.bridge_id} method={bridge.method} "
          f"d_s={bridge.src_dim}->d_r={bridge.tgt_dim}")

    ddir = make_directory_server("127.0.0.1", 18100)
    sender_srv = make_agent_server(
        LatentAgent("sender-qwen", SENDER_MODEL, role="sender", bridge=bridge,
                    max_new_tokens=48),
        "127.0.0.1", 18101,
    )
    receiver_srv = make_agent_server(
        LatentAgent("receiver-smolm", RECEIVER_MODEL, role="receiver", bridge=bridge,
                    max_new_tokens=48),
        "127.0.0.1", 18102,
    )
    for s in (ddir, sender_srv, receiver_srv):
        serve_in_thread(s)

    SENDER_URL, RECEIVER_URL = "http://127.0.0.1:18101", "http://127.0.0.1:18102"
    register("http://127.0.0.1:18100", get_card(SENDER_URL), SENDER_URL)
    register("http://127.0.0.1:18100", get_card(RECEIVER_URL), RECEIVER_URL)
    import json, urllib.request
    peers = json.load(urllib.request.urlopen("http://127.0.0.1:18100/agents"))
    print(f"directory: {len(peers)} peers -> "
          + ", ".join(p["card"].get("name", "?") for p in peers))

    print(f"\nQUESTION: {QUESTION}\n")

    # -- sender produces draft + latent -------------------------------------
    t0 = time.time()
    src = send_task(SENDER_URL, question=QUESTION)
    parts = reply_parts(src)
    draft = next(p["text"] for p in parts if p["type"] == TEXT_TYPE)
    latent = next(p for p in parts if p["type"] == LATENT_TYPE)
    print(f"[sender]  draft: {draft!r}")
    print(f"[sender]  hidden {latent['shape']} fp16 -> {latent['nbytes']} raw bytes, "
          f"{part_bytes(latent)} b64-on-wire bytes, {src['stats']['seconds']:.2f}s")

    # -- channel 1: text handoff -------------------------------------------
    t_text0 = time.time()
    r_text = send_task(
        RECEIVER_URL, question=QUESTION,
        parts=[{"type": TEXT_TYPE, "text": "Another model drafted an answer:\n" + draft}],
    )
    text_reply = reply_text(r_text)
    text_wire = part_bytes({"type": TEXT_TYPE, "text": draft})
    t_text = time.time() - t_text0

    # -- channel 2: latent handoff (bridge) --------------------------------
    t_lat0 = time.time()
    r_lat = send_task(RECEIVER_URL, question=QUESTION, parts=[latent])
    lat_reply = reply_text(r_lat)
    t_lat = time.time() - t_lat0

    print(f"\n--- TEXT channel {'-'*46}")
    print(f"wire: {text_wire} bytes   recv: {r_text['stats']['seconds']:.2f}s (total {t_text:.2f}s)")
    print(f"reply: {text_reply!r}")

    print(f"\n--- LATENT channel (bridge {bridge.bridge_id}) {'-'*24}")
    print(f"wire: {part_bytes(latent)} bytes   recv: {r_lat['stats']['seconds']:.2f}s (total {t_lat:.2f}s)")
    print(f"reply: {lat_reply!r}")

    ratio = part_bytes(latent) / max(text_wire, 1)
    print(f"\nwire-size latent/text = {ratio:.1f}x "
          f"(fp16 dense {latent['shape']} vs {text_wire}B utf-8 draft)")
    print("honest note: latent payloads are BIGGER on the wire than a short draft;")
    print("the saving is receiver-side: no re-reading/re-reasoning over text, and")
    print("continuous information the token bottleneck would have destroyed.")
    print("done.")


if __name__ == "__main__":
    main()
