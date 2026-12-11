#!/usr/bin/env python3
"""Download + prepare a balanced English dataset for WAMler v1.

Sources:
  * TinyStories      -> 1.9GB of simple, clean English prose (stories).
  * ProsocialDialog  -> ~85MB of everyday human dialogues (conversations).

The blend gives "middle ground" writing: not just fairy tales, not just
theatre plays — normal spoken English too.
"""
import os
import sys
import json
import time
import urllib.request
from pathlib import Path

CACHE = Path("data")


def download(url, dest, chunk=1 << 20):
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        print(f"[data] cached: {dest.name}")
        return dest
    print(f"[data] downloading {url}")
    ti = time.time()
    req = urllib.request.Request(url, headers={"User-Agent": "wamler-builder/1.0"})
    tmp = dest.with_suffix(".part")
    with urllib.request.urlopen(req, timeout=300) as r, open(tmp, "wb") as f:
        total = int(r.headers.get("Content-Length", 0))
        got = 0
        while True:
            b = r.read(chunk)
            if not b:
                break
            f.write(b)
            got += len(b)
            if total:
                pct = got / max(total, 1) * 100
                print(f"  {got/1e6:.0f}/{total/1e6:.0f} MB ({pct:.0f}%)", end="\r")
    tmp.rename(dest)
    print(f"\n[data] done in {time.time()-ti:.0f}s -> {dest.name}")
    return dest


def main():
    CACHE.mkdir(exist_ok=True)
    download(
        "https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/TinyStories-train.txt",
        CACHE / "TinyStories-train.txt",
    )
    download(
        "https://huggingface.co/datasets/allenai/prosocial-dialog/resolve/main/train.json",
        CACHE / "prosocial-train.json",
    )
    print("\n[data] all downloads complete.")


if __name__ == "__main__":
    main()
