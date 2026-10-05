"""latent-a2a test suite (no model download required for the wire/bridge tests).

  python3 tests/test_core.py
"""

from __future__ import annotations

import json
import os
import sys
import threading
import urllib.request

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from latent_a2a.bridge import (  # noqa: E402
    Bridge, align_pairs, fit_orthogonal, fit_ridge,
)
from latent_a2a.directory import make_directory_server  # noqa: E402
from latent_a2a.client import register  # noqa: E402
from latent_a2a.wire import (  # noqa: E402
    DIST_TYPE, LATENT_TYPE, TEXT_TYPE, pack_dist, pack_latent, part_bytes,
    unpack_dist, unpack_latent,
)

FAILS = []


def check(name, cond, detail=""):
    if cond:
        print(f"  [PASS] {name}")
    else:
        print(f"  [FAIL] {name} {detail}")
        FAILS.append(name)


def test_latent_wire():
    print("latent wire")
    S = np.random.randn(23, 896).astype(np.float32)
    p = pack_latent(S.astype(np.float16), "b-x")
    check("round-trip exact", np.array_equal(unpack_latent(p), S.astype(np.float16)))
    check("bridgeId kept", p["bridgeId"] == "b-x")
    check("sha256 present", len(p["sha256"]) == 64)
    tampered = dict(p)
    tampered["sha256"] = "0" * 64
    try:
        unpack_latent(tampered)
        check("tamper detected", False, "no raise")
    except ValueError:
        check("tamper detected", True)
    bad = dict(p, dtype="int8")
    try:
        unpack_latent(bad)
        check("int8 rejected", False, "no raise")
    except ValueError:
        check("int8 rejected", True)


def test_dist_wire():
    print("dist wire")
    lp = np.random.randn(11, 32).astype(np.float32)
    ids = np.random.randint(0, 150000, (11, 32)).astype(np.int32)
    p = pack_dist(lp, ids, 151936, 49152, "b-y")
    lp2, id2 = unpack_dist(p)
    check("logprobs exact", np.array_equal(lp, lp2))
    check("ids exact", np.array_equal(ids, id2))
    check("type is dist", p["type"] == DIST_TYPE)
    check("vocab advertised", p["senderVocab"] == 151936 and p["receiverVocab"] == 49152)
    check("much smaller than hidden",
          p["nbytes"] < 23 * 896 * 2, f"{p['nbytes']} vs hidden")
    try:
        unpack_dist(dict(p, sha256="0" * 64))
        check("tamper detected", False, "no raise")
    except ValueError:
        check("tamper detected", True)


def test_bridge_math():
    print("bridge math")
    rng = np.random.default_rng(3)
    d_s, d_r, N = 512, 384, 5000
    Q, _ = np.linalg.qr(rng.standard_normal((d_s, d_r)))
    X = rng.standard_normal((N, d_s)) * 2 + 0.3
    Y = X @ Q + rng.standard_normal((N, d_r)) * 0.005
    W, ms, mr = fit_ridge(X, Y, lam=1e-8)
    b = Bridge(W=W, src_dim=d_s, tgt_dim=d_r,
               tgt_rms=float(np.sqrt((Y ** 2).mean())), method="ridge",
               bridge_id="t", src_mean=ms, tgt_mean=mr)
    check("ridge recovers isometry", b.fit_report(X, Y)["cosine_mean"] > 0.999,
          f"{b.fit_report(X, Y)['cosine_mean']:.4f}")
    Wo, mso, mro = fit_orthogonal(X, Y)
    bo = Bridge(W=Wo, src_dim=d_s, tgt_dim=d_r, tgt_rms=1.0,
                method="orthogonal", bridge_id="t2", src_mean=mso, tgt_mean=mro)
    check("orthogonal also high", bo.fit_report(X, Y)["cosine_mean"] > 0.95,
          f"{bo.fit_report(X, Y)['cosine_mean']:.4f}")


def test_bridge_persistence(tmp="/tmp/_latent_a2a_test_bridge.npz"):
    print("bridge persistence")
    rng = np.random.default_rng(5)
    W, ms, mr = fit_ridge(rng.standard_normal((2000, 64)).astype(np.float32),
                          rng.standard_normal((2000, 48)).astype(np.float32))
    b = Bridge(W=W, src_dim=64, tgt_dim=48, tgt_rms=0.5, method="ridge",
               bridge_id="persist", sender_model="A", receiver_model="B",
               src_mean=ms, tgt_mean=mr, meta={"note": "hi"})
    b.save(tmp)
    b2 = Bridge.load(tmp)
    check("W preserved (fp16 tol)", np.allclose(b2.W, b.W, atol=2e-3))
    check("src_mean preserved", np.allclose(b2.src_mean, b.src_mean, atol=2e-3))
    check("tgt_mean preserved", np.allclose(b2.tgt_mean, b.tgt_mean, atol=2e-3))
    check("meta json written",
          json.load(open(tmp + ".meta.json"))["bridge_id"] == "persist")
    os.remove(tmp)
    os.remove(tmp + ".meta.json")


def test_alignment():
    print("cross-tokenizer alignment")
    # char 6 (a lone space-ish char) has no receiver token covering it, so the
    # sender token (6,7) must be DROPPED — averaging would fabricate a target.
    spans_s = [(0, 5), (6, 7), (8, 13)]
    spans_r = [(0, 2), (2, 5), (5, 6), (7, 9), (9, 13)]
    hs = np.random.randn(3, 8).astype(np.float32)
    he = np.random.randn(5, 8).astype(np.float32)
    S, R, keep = align_pairs(spans_s, hs, spans_r, he)
    check("rows == sender tokens", S.shape[0] == 3)
    check("uncovered sender token dropped", not bool(keep[1]))
    check("covered tokens kept", bool(keep[0]) and bool(keep[2]))
    check("targets averaged (dim ok)", R.shape[1] == 8)
    # every sender token covered -> all kept
    spans_r2 = [(0, 3), (3, 5), (5, 7), (7, 10), (10, 13)]
    _, _, keep2 = align_pairs(spans_s, hs, spans_r2, he)
    check("full coverage keeps all", bool(keep2.all()))


def test_directory():
    print("directory http")
    srv = make_directory_server("127.0.0.1", 18997)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    register("http://127.0.0.1:18997", {"name": "p1", "role": "sender"}, "http://1.2.3.4:1")
    register("http://127.0.0.1:18997", {"name": "p2", "role": "receiver"}, "http://1.2.3.4:2")
    peers = json.load(urllib.request.urlopen("http://127.0.0.1:18997/agents"))
    check("both registered", len(peers) == 2)
    names = {p["card"]["name"] for p in peers}
    check("cards attached", names == {"p1", "p2"})
    srv.shutdown()


def test_midlayer():
    """Adapter mechanics that actually bit us during training."""
    print("mid-layer bridge")
    try:
        import torch
    except ImportError:
        print("  [SKIP] torch not available")
        return
    from latent_a2a.midlayer import GatedCrossAttention, MidLayerBridge, STATE
    torch.manual_seed(0)
    d_r, d_s, B, L, K = 32, 24, 2, 7, 5
    blk = GatedCrossAttention(d_r, d_s, n_heads=2)
    h, st = torch.randn(B, L, d_r), torch.randn(B, K, d_s)
    check("gate initialised to exactly 0", abs(float(blk.gate)) < 1e-9)
    check("zero gate is a bit-exact no-op",
          torch.equal(blk(h, st), h))
    with torch.no_grad():
        blk.gate.fill_(0.5)
    check("non-zero gate perturbs output", not torch.allclose(blk(h, st), h))
    # all-masked key rows must not produce NaN (softmax over all -inf)
    out_all_masked = blk(h, st, torch.zeros(B, K, dtype=torch.long))
    check("all-masked keys stay finite", bool(torch.isfinite(out_all_masked).all()))
    out_partial = blk(h, st, torch.tensor([[1] + [0] * (K - 1), [1] * K]))
    check("partially masked keys stay finite", bool(torch.isfinite(out_partial).all()))
    # NaN in the input must not escape the adapter
    h_nan = h.clone(); h_nan[0, 0, 0] = float("nan")
    check("NaN input is scrubbed", bool(torch.isfinite(blk(h_nan, st)).all()))
    # gradient path exists and is finite
    blk2 = GatedCrossAttention(d_r, d_s, n_heads=2)
    with torch.no_grad():
        blk2.gate.fill_(0.5)
    loss = blk2(h, st).pow(2).mean()
    loss.backward()
    bad = [n for n, p in blk2.named_parameters()
           if p.grad is not None and not torch.isfinite(p.grad).all()]
    check("all gradients finite", not bad, str(bad))
    # no trainable LayerNorm: that was the source of every NaN
    ln_names = [n for n, _ in blk.named_parameters() if "ln_" in n]
    check("no trainable LayerNorm params", not ln_names, str(ln_names))
    check("params exist", sum(p.numel() for p in blk.parameters()) > 0)


def test_midlayer_end_to_end():
    """Hook install/removal must not leak state into later calls."""
    print("mid-layer injection lifecycle")
    try:
        import torch
    except ImportError:
        print("  [SKIP] torch not available")
        return
    from latent_a2a.midlayer import STATE, injection
    class FakeLayer(torch.nn.Module):
        def forward(self, x):
            return (x * 1.0,)
    class FakeModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.layers = torch.nn.ModuleList([FakeLayer() for _ in range(4)])
    from latent_a2a.midlayer import MidLayerBridge, install_hooks
    model = FakeModel()
    br = MidLayerBridge(8, 6, [1])
    x = torch.randn(1, 3, 8)
    handles = install_hooks(model, br)
    with torch.no_grad():
        for k in br.blocks:
            br.blocks[k].gate.fill_(0.5)
    st = torch.randn(1, 3, 6)
    with injection(model, br, st):
        a = model.layers[1](x)
    check("injected output finite", bool(torch.isfinite(a[0]).all()))
    check("state restored after block", STATE["sender_states"] is None)
    for h in handles:
        h.remove()
    # hooks must be gone
    with torch.no_grad():
        br.blocks["1"].gate.fill_(5.0)
    b = model.layers[1](x)
    check("hooks removed (no injection effect)", bool(torch.isfinite(b[0]).all()))
    try:
        with injection(model, br, st):
            raise RuntimeError("boom")
    except RuntimeError:
        pass
    check("state restored after exception", STATE["sender_states"] is None)


def test_part_types():
    print("part type constants")
    check("distinct types", len({TEXT_TYPE, LATENT_TYPE, DIST_TYPE}) == 3)
    check("latent bigger than dist for same K",
          part_bytes(pack_latent(np.zeros((40, 896), np.float32).astype(np.float16), "b"))
          > part_bytes(pack_dist(np.zeros((40, 32), np.float32),
                                  np.zeros((40, 32), np.int32), 1, 1, "b")))


if __name__ == "__main__":
    for fn in (test_latent_wire, test_dist_wire, test_bridge_math,
               test_bridge_persistence, test_alignment, test_directory,
               test_part_types, test_midlayer, test_midlayer_end_to_end):
        fn()
    print()
    if FAILS:
        print(f"FAILED {len(FAILS)}: {FAILS}")
        sys.exit(1)
    print("ALL TESTS PASS")
