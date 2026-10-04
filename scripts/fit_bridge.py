#!/usr/bin/env python3
"""Fit a persistent cross-model bridge on a calibration corpus (models frozen).

For each sentence:
  sender  -> last_hidden_state over its tokens   (with char offsets)
  receiver-> input embeddings over its tokens    (with char offsets)
  char-offset alignment pairs the two rows (different tokenizers)
Then fit orthogonal Procrustes (default) or ridge, and record the receiver
embedding RMS for runtime norm calibration.

Usage:
  python3 scripts/fit_bridge.py \
      --sender models/Qwen2.5-0.5B-Instruct \
      --receiver models/SmolLM2-360M-Instruct \
      --corpus data/calibration.txt \
      --out bridges/qwen05b->smolm2.npz
"""

from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from latent_a2a.bridge import Bridge, align_pairs, fit_orthogonal, fit_ridge  # noqa: E402
from latent_a2a.agent import pick_device  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sender", required=True)
    ap.add_argument("--receiver", required=True)
    ap.add_argument("--corpus", default="data/calibration.txt")
    ap.add_argument("--out", default="bridges/sender_to_receiver.npz")
    ap.add_argument("--method", choices=["orthogonal", "ridge"], default="ridge",
                    help="ridge default: correct for d_s>d_r; orthogonal suits square (same-model) pairs")
    ap.add_argument("--ridge-lam", type=float, default=1e-4)
    ap.add_argument("--bridge-id", default=None)
    ap.add_argument("--heldout", type=int, default=10, help="sentences reserved for diagnostics")
    ap.add_argument("--sender-layer", type=int, default=-1,
                    help="-1 = last layer (DEFAULT, measured best end-to-end: "
                         "28.6%% vs 10.7%% for layer 0). Layer 0 has much better "
                         "linear cosine (0.84 vs 0.55) yet scores WORSE — do not "
                         "select a bridge by cosine, select by task output.")
    args = ap.parse_args()

    from transformers import AutoModelForCausalLM, AutoTokenizer

    dev = pick_device()
    print(f"device={dev}")
    stok = AutoTokenizer.from_pretrained(args.sender, use_fast=True)
    rtok = AutoTokenizer.from_pretrained(args.receiver, use_fast=True)
    smodel = AutoModelForCausalLM.from_pretrained(args.sender, dtype=torch.float32).to(dev).eval()
    rmodel = AutoModelForCausalLM.from_pretrained(args.receiver, dtype=torch.float32).to(dev).eval()

    with open(args.corpus, encoding="utf-8") as f:
        sents = [ln.strip() for ln in f if ln.strip()]
    assert len(sents) > args.heldout, "corpus too small"
    train, heldout = sents[:-args.heldout], sents[-args.heldout:]

    def collect(sents):
        S_all, R_all = [], []
        with torch.no_grad():
            for s in sents:
                sk = stok(s, return_offsets_mapping=True, add_special_tokens=False,
                          return_tensors="pt")
                rk = rtok(s, return_offsets_mapping=True, add_special_tokens=False)
                off_s = sk.pop("offset_mapping")[0].tolist()
                out_s = smodel(**{k: v.to(dev) for k, v in sk.items()},
                               output_hidden_states=True)
                lay = out_s.hidden_states[-1] if args.sender_layer < 0 else out_s.hidden_states[args.sender_layer]
                h = lay[0].float().cpu().numpy()
                off_r = rk.pop("offset_mapping")
                emb_mod = rmodel.get_input_embeddings()
                emb = emb_mod(torch.tensor(rk["input_ids"],
                                           device=emb_mod.weight.device)
                              ).detach().float().cpu().numpy()
                # drop empty/zero spans (special tokens) on both sides
                keep_s = [i for i, (a, b) in enumerate(off_s) if b > a]
                keep_r = [i for i, (a, b) in enumerate(off_r) if b > a]
                S, R, keep = align_pairs(
                    [tuple(off_s[i]) for i in keep_s], h[keep_s],
                    [tuple(off_r[i]) for i in keep_r], emb[keep_r],
                )
                S_all.append(S[keep]); R_all.append(R[keep])
        return np.concatenate(S_all), np.concatenate(R_all)

    t0 = time.time()
    S_tr, R_tr = collect(train)
    print(f"train pairs={len(S_tr)}  d_s={S_tr.shape[1]} d_r={R_tr.shape[1]}  ({time.time()-t0:.1f}s)")

    if args.method == "orthogonal":
        W, src_mean, tgt_mean = fit_orthogonal(S_tr, R_tr)
    else:
        W, src_mean, tgt_mean = fit_ridge(S_tr, R_tr, lam=args.ridge_lam)

    with torch.no_grad():
        emb = rmodel.get_input_embeddings().weight.detach().float()
        tgt_rms = float(torch.sqrt((emb ** 2).mean()))

    bid = args.bridge_id or (
        os.path.basename(args.sender.rstrip("/")) + "__" +
        os.path.basename(args.receiver.rstrip("/")) + "__" + args.method
    )
    bridge = Bridge(
        W=W, src_dim=S_tr.shape[1], tgt_dim=R_tr.shape[1],
        tgt_rms=tgt_rms, method=args.method, bridge_id=bid,
        sender_model=args.sender, receiver_model=args.receiver,
        src_mean=src_mean,
        tgt_mean=tgt_mean,
        meta={"corpus": args.corpus, "train_sentences": len(train),
              "train_pairs": int(len(S_tr)), "ridge_lam": args.ridge_lam},
    )

    # diagnostics on HELD-OUT sentences (geometry only — not a task metric)
    S_ho, R_ho = collect(heldout)
    rep = bridge.fit_report(S_ho, R_ho)
    bridge.meta["heldout"] = rep
    bridge.save(args.out)

    print(f"held-out pairs={rep['pairs']}  cosine_mean={rep['cosine_mean']:.4f} "
          f"cosine_median={rep['cosine_median']:.4f}")
    print(f"saved -> {args.out} (+ .meta.json)  bridge_id={bid}")
    print("NOTE: held-out cosine is a geometry diagnostic, NOT a task metric — "
          "judge quality by downstream task output (run_eval.py).")


if __name__ == "__main__":
    main()
