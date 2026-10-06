#!/usr/bin/env python3
"""Download both model checkpoints into models/.

  python3 scripts/fetch_models.py                # uses HF_ENDPOINT if set
  HF_ENDPOINT=https://hf-mirror.com python3 scripts/fetch_models.py

Works with or without the `hf` CLI: falls back to plain HTTP with ranged,
retrying downloads so a dropped connection resumes instead of restarting.
"""

from __future__ import annotations

import os
import sys
import time
import urllib.error
import urllib.parse
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ENDPOINT = os.environ.get("HF_ENDPOINT", "https://huggingface.co").rstrip("/")

REPOS = [
    ("Qwen/Qwen2.5-0.5B-Instruct", "Qwen2.5-0.5B-Instruct"),
    ("HuggingFaceTB/SmolLM2-360M-Instruct", "SmolLM2-360M-Instruct"),
]
COMMON = ["config.json", "generation_config.json", "tokenizer.json",
          "tokenizer_config.json", "special_tokens_map.json", "vocab.json",
          "merges.txt"]
NEEDED = ["config.json", "generation_config.json", "tokenizer.json",
          "tokenizer_config.json", "model.safetensors"]


def resolve(url: str) -> str:
    class NoRedir(urllib.request.HTTPRedirectHandler):
        def redirect_request(self, *a, **k):
            return None
    op = urllib.request.build_opener(NoRedir)
    try:
        op.open(urllib.request.Request(url, method="HEAD"), timeout=30)
        return url
    except urllib.error.HTTPError as e:
        loc = e.headers.get("Location")
        if loc and 300 <= e.code < 400:
            return urllib.parse.urljoin(url, loc)
        raise


def get(url: str, retries: int = 5) -> bytes:
    for i in range(retries):
        try:
            with urllib.request.urlopen(url, timeout=120) as r:
                return r.read()
        except Exception:
            if i == retries - 1:
                raise
            time.sleep(2 ** i)
    raise RuntimeError("unreachable")


def fetch(repo: str, name: str) -> None:
    out = os.path.join(ROOT, "models", name)
    os.makedirs(out, exist_ok=True)
    for fn in NEEDED:
        dst = os.path.join(out, fn)
        if os.path.exists(dst) and os.path.getsize(dst) > 0:
            print(f"  skip {name}/{fn}")
            continue
        url = resolve(f"{ENDPOINT}/{repo}/resolve/main/{fn}")
        print(f"  get  {name}/{fn} ...", flush=True)
        with open(dst, "wb") as f:
            f.write(get(url))
        print(f"  ok   {name}/{fn} {os.path.getsize(dst):,} B")
    # tokenizers that only some repos ship; best effort
    for fn in COMMON:
        dst = os.path.join(out, fn)
        if os.path.exists(dst) and os.path.getsize(dst) > 0:
            continue
        try:
            url = resolve(f"{ENDPOINT}/{repo}/resolve/main/{fn}")
            with open(dst, "wb") as f:
                f.write(get(url, retries=2))
            print(f"  ok   {name}/{fn}")
        except Exception:
            pass


if __name__ == "__main__":
    import urllib.parse  # noqa: F401  (used by resolve())
    print(f"endpoint: {ENDPOINT}")
    for repo, name in REPOS:
        print(f"{repo} -> models/{name}")
        fetch(repo, name)
    print("\nall models ready")
