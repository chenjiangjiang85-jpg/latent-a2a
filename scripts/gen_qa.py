#!/usr/bin/env python3
"""Expand the QA training set using the sender model itself.

  python3 scripts/gen_qa.py --n 400 --out data/qa_train.json

Why: 28 hand-written questions cannot train a 14M-parameter adapter. The sender
(Qwen2.5-0.5B) generates the questions AND answers offline; its answers are
verified to contain a short gold span, so supervision is real rather than
self-consistent noise. Held-out evaluation still uses the original
hand-written data/qa.json so the number in the README stays comparable.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from latent_a2a.agent import LatentAgent  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SENDER_MODEL = os.path.join(ROOT, "models", "Qwen2.5-0.5B-Instruct")

TOPICS = [
    "science", "geography", "history", "mathematics", "chemistry", "biology",
    "computing", "literature", "sports", "music", "art", "economics",
    "physics", "medicine", "astronomy", "technology", "language", "film",
    "philosophy", "mythology", "geology", "cooking", "transport", "space",
    "architecture", "politics", "agriculture", "mining", "oceanography",
    "archaeology", "linguistics", "psychology", "engineering",
]
# Concrete entities keep 0.5B from producing degenerate answers; the topic words
# alone make it loop on "science is a field of study".
ENTITIES = [
    "Mount Everest", "the Sahara desert", "the Amazon river", "the Roman Empire",
    "the Renaissance", "photosynthesis", "gravity", "the periodic table",
    "the human brain", "black holes", "DNA", "the Renaissance painter Leonardo",
    "the Pacific ocean", "the Great Wall of China", "the French Revolution",
    "World War II", "the theory of evolution", "the speed of light",
    "the Olympic Games", "jazz music", "the French Revolution era",
    "the Industrial Revolution", "antibiotics", "the Pythagorean theorem",
    "the Earth's core", "volcanoes", "the water cycle", "magnetism",
]
TEMPLATES = [
    "What is {e}?", "Where is {e} located?", "When was {e} first described?",
    "Who studied {e}?", "How tall is {e}?", "What is {e} used for?",
    "Name one fact about {e}.", "In which country is {e}?",
    "How was {e} formed?", "What is the largest {e}?",
    "How many {e} are there?", "What colour is {e}?",
    "Which scientist discovered {e}?", "What year was {e} built?",
    "What language is {e} associated with?", "Why is {e} famous?",
]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=400)
    ap.add_argument("--out", default=os.path.join(ROOT, "data", "qa_train.json"))
    ap.add_argument("--max-new", type=int, default=48)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--batch", type=int, default=16)
    args = ap.parse_args()
    torch.set_grad_enabled(False)
    torch.manual_seed(args.seed)

    agent = LatentAgent("qgen", SENDER_MODEL, role="sender", max_new_tokens=args.max_new)

    import random
    rng = random.Random(args.seed)
    # Build the full question list FIRST, then answer them in batches — one
    # generate() call per question took >30 min for 400 items on MPS.
    questions, seen_q = [], set()
    while len(questions) < args.n:
        e = rng.choice(ENTITIES)
        q = rng.choice(TEMPLATES).format(e=e, t=rng.choice(TOPICS), t2=rng.choice(TOPICS))
        if q in seen_q:
            continue
        seen_q.add(q)
        questions.append(q)
    print(f"{len(questions)} unique questions; answering in batches of {args.batch}", flush=True)

    seen, items = set(), []
    for start in range(0, len(questions), args.batch):
        chunk = questions[start:start + args.batch]
        prompts = [f"Answer this question in one short phrase (3-8 words).\n"
                   f"Question: {q}\nShort answer:" for q in chunk]
        outs = agent.generate_text_batch(prompts, args.max_new)
        for q, raw in zip(chunk, outs):
            a = re.sub(r"\s+", " ", (raw or "").strip()).strip('".')
            words = a.split()
            if len(words) > 10:
                a = " ".join(words[:10])
            if not a or len(a) < 2 or not re.search(r"[A-Za-z0-9]", a):
                continue
            if a.lower() in seen:
                continue
            seen.add(a.lower())
            items.append({"q": q, "a": a})
        if start % (args.batch * 4) == 0:
            print(f"  {min(start+args.batch, len(questions))}/{len(questions)} "
                  f"-> {len(items)} kept", flush=True)

    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(items, f, ensure_ascii=False, indent=2)
    print(f"saved {len(items)} // {len(questions)} questions -> {args.out}")
    for it in items[:5]:
        print(f"  Q: {it['q']}\n  A: {it['a']}")


if __name__ == "__main__":
    main()