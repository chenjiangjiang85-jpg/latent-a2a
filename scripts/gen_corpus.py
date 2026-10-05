#!/usr/bin/env python3
"""Generate a larger, more diverse sentence corpus for adapter training.

  python3 scripts/gen_corpus.py --n 3000 --out data/corpus2.txt

The hand-written calibration.txt only yields ~635 usable continuation items —
too few for a 14M-parameter adapter. This samples diverse prose from the sender
model at temperature, then extracts clean standalone sentences. The supervision
stays REAL text (the receiver must reproduce it), unlike self-generated QA,
which a 0.5B model fills with "Explanation:" noise and wrong facts.
"""

from __future__ import annotations

import argparse
import os
import re
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from latent_a2a.agent import LatentAgent  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SENDER_MODEL = os.path.join(ROOT, "models", "Qwen2.5-0.5B-Instruct")

GENRES = [
    "a nature documentary", "a cooking recipe", "a travel guide entry",
    "a physics textbook", "a history lecture", "a novel excerpt",
    "a technical manual", "a biology textbook", "a sports commentary",
    "a software tutorial", "a geography lesson", "a music review",
    "an astronomy article", "a gardening guide", "a news report",
    "a psychology overview", "an engineering logbook", "a mystery novel",
    "a children's story", "a business case study",
]


def extract_sentences(text: str) -> list[str]:
    """Keep clean standalone sentences: 7-28 words, no code, no bullets."""
    out = []
    for chunk in re.split(r"(?<=[.!?])\s+", text.replace("\n", " ")):
        s = chunk.strip()
        if not (40 <= len(s) <= 190):
            continue
        w = s.split()
        if not (7 <= len(w) <= 28):
            continue
        if re.search(r"[{}|<>*#]|https?://|^\s*[-•]|^\s*\d+[.)]", s):
            continue
        if not re.match(r"^[A-Z\"']", s):
            continue
        if not s.endswith((".", "!", "?")):
            continue
        # reject degenerate repetition
        if len(set(w)) < max(3, len(w) // 3):
            continue
        out.append(s)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=3000, help="target sentences")
    ap.add_argument("--batch", type=int, default=24)
    ap.add_argument("--max-new", type=int, default=220)
    ap.add_argument("--temperature", type=float, default=0.9)
    ap.add_argument("--out", default=os.path.join(ROOT, "data", "corpus2.txt"))
    ap.add_argument("--seed", type=int, default=11)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    agent = LatentAgent("writer", SENDER_MODEL, role="sender", max_new_tokens=args.max_new)

    seen, sentences = set(), []
    rounds = 0
    while len(sentences) < args.n and rounds < args.n:
        rounds += 1
        prompts = []
        for i in range(args.batch):
            g = GENRES[(rounds * args.batch + i) % len(GENRES)]
            seed_word = ["forest", "engine", "harbour", "protein", "telescope",
                         "clay", "signal", "harvest", "orbit", "riverbed"][
                             (rounds + i) % 10]
            prompts.append(
                f"Write a short passage in the style of {g}, mentioning {seed_word}. "
                f"Plain prose only, no lists, no headings."
            )
        outs = agent.generate_text_batch(prompts, args.max_new,
                                         temperature=args.temperature)
        for o in outs:
            for s in extract_sentences(o):
                k = s.lower()
                if k in seen:
                    continue
                seen.add(k)
                sentences.append(s)
        if rounds % 5 == 0:
            print(f"  {len(sentences)}/{args.n} sentences "
                  f"(round {rounds})", flush=True)

    with open(args.out, "w", encoding="utf-8") as f:
        f.write("\n".join(sentences) + "\n")
    print(f"saved {len(sentences)} sentences -> {args.out}")
    for s in sentences[:5]:
        print("  ", s)


if __name__ == "__main__":
    main()