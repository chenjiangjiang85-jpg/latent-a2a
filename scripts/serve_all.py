#!/usr/bin/env python3
"""Start the full latent-a2a stack: directory + sender + receiver, bound to
0.0.0.0 so a remote peer (老板) can connect over IP:port.

  python3 scripts/serve_all.py                 # defaults
  python3 scripts/serve_all.py --host 0.0.0.0 --dir-port 18100 \
      --sender-port 18101 --receiver-port 18102

Prints every reachable endpoint (LAN IP:port). Ctrl-C to stop.
"""

from __future__ import annotations

import argparse
import os
import socket
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from latent_a2a import Bridge  # noqa: E402
from latent_a2a.agent import LatentAgent  # noqa: E402
from latent_a2a.transport import make_agent_server, serve_in_thread  # noqa: E402
from latent_a2a.directory import make_directory_server  # noqa: E402
from latent_a2a.client import register, get_card  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SENDER_MODEL = os.path.join(ROOT, "models", "Qwen2.5-0.5B-Instruct")
RECEIVER_MODEL = os.path.join(ROOT, "models", "SmolLM2-360M-Instruct")


def lan_ips():
    ips = set()
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("10.255.255.255", 1))
        ips.add(s.getsockname()[0])
        s.close()
    except Exception:
        pass
    try:
        for info in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET):
            ip = info[4][0]
            if not ip.startswith("127."):
                ips.add(ip)
    except Exception:
        pass
    return sorted(ips)


def find_bridge() -> str:
    for cand in ("qwen05b_smolm2.npz", "sender_to_receiver.npz"):
        p = os.path.join(ROOT, "bridges", cand)
        if os.path.exists(p):
            return p
    raise SystemExit("no bridge found — run scripts/fit_bridge.py first")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--dir-port", type=int, default=18100)
    ap.add_argument("--sender-port", type=int, default=18101)
    ap.add_argument("--receiver-port", type=int, default=18102)
    ap.add_argument("--mid-layer", type=int, default=16,
                    help="sender layer shipped on the mid channel (16 = trained default)")
    ap.add_argument("--no-mid", action="store_true",
                    help="disable the trained mid-layer channel")
    args = ap.parse_args()

    bridge = Bridge.load(find_bridge())
    print(f"bridge: {bridge.bridge_id} ({bridge.method}) "
          f"{bridge.src_dim}d -> {bridge.tgt_dim}d", flush=True)

    # Trained mid-layer adapters (bridges/midlayer.pt). Optional: the linear
    # bridge and the text/dist channels keep working without it.
    mid = None
    mid_path = os.path.join(ROOT, "bridges", "midlayer.pt")
    if os.path.exists(mid_path) and not args.no_mid:
        from latent_a2a.midlayer import load_bridge
        mid = load_bridge(mid_path)   # CPU; moved to the receiver's device below

    sender = LatentAgent("sender-qwen", SENDER_MODEL, role="sender",
                         bridge=bridge, max_new_tokens=48,
                         mid_layer=args.mid_layer)
    receiver = LatentAgent("receiver-smolm", RECEIVER_MODEL, role="receiver",
                           bridge=bridge, sender_tokenizer=SENDER_MODEL,
                           midlayer_bridge=mid, max_new_tokens=32)
    if receiver.midlayer_bridge is not None:
        receiver.midlayer_bridge = receiver.midlayer_bridge.to(
            device=receiver.device,
            dtype=next(receiver.model.parameters()).dtype)
        print(f"mid-layer bridge loaded: layers "
              f"{receiver.midlayer_bridge.insert_layers}, gates "
              f"{[round(float(receiver.midlayer_bridge.blocks[k].gate.item()), 3) for k in receiver.midlayer_bridge.blocks]}")
    print("models loaded (frozen).", flush=True)

    ddir = make_directory_server(args.host, args.dir_port)
    s_srv = make_agent_server(sender, args.host, args.sender_port)
    r_srv = make_agent_server(receiver, args.host, args.receiver_port)
    for s in (ddir, s_srv, r_srv):
        serve_in_thread(s)

    dir_url = f"http://{args.host}:{args.dir_port}"
    # self-register so /agents shows what's live (URL as seen by peers)
    for ip in lan_ips() or ["127.0.0.1"]:
        try:
            register(dir_url, get_card(f"http://127.0.0.1:{args.sender_port}"),
                     f"http://{ip}:{args.sender_port}")
            register(dir_url, get_card(f"http://127.0.0.1:{args.receiver_port}"),
                     f"http://{ip}:{args.receiver_port}")
        except Exception as e:  # noqa: BLE001
            print(f"register warn: {e}", flush=True)

    print("\n=== latent-a2a is UP ===", flush=True)
    print(f"directory   {dir_url}/agents", flush=True)
    print(f"sender      http://<HOST>:{args.sender_port}/.well-known/agent-card.json", flush=True)
    print(f"receiver    http://<HOST>:{args.receiver_port}/.well-known/agent-card.json", flush=True)
    for ip in lan_ips():
        print(f"  reachable http://{ip}:{args.dir_port}  (IP:port direct)", flush=True)
    print("\nremote peer (老板) connects with:", flush=True)
    print(f"  python3 scripts/a2a_cli.py --directory http://<THIS_IP>:{args.dir_port} ask \"<问题>\"", flush=True)
    print("Ctrl-C to stop.", flush=True)

    try:
        while True:
            time.sleep(3600)
    except KeyboardInterrupt:
        print("\nbye.")


if __name__ == "__main__":
    main()
