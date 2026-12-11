#!/usr/bin/env python3
"""Download a diverse pretraining mix for WAMler v2 (0.5B).

Sources (all public, no gating):
  * WikiText-103        -> encyclopedic prose (Wikipedia)
  * Cosmopedia-v2       -> synthetic textbooks across science/math/code/humanities
  * Python-Edu          -> educational Python code
  * FineWeb-Edu         -> curated educational web text

Files are saved into data/raw/ as .parquet and skipped if already present.
Run:  python download_data.py
"""
import os
import shutil
import sys
from pathlib import Path

from huggingface_hub import hf_hub_download

BASE = Path(__file__).resolve().parent
DEST = BASE / "data" / "raw"
DEST.mkdir(parents=True, exist_ok=True)

WIKITEXT = "Salesforce/wikitext"
SMOLLM = "HuggingFaceTB/smollm-corpus"

FILES = [
    # Wikipedia
    (WIKITEXT, "wikitext-103-raw-v1/train-00000-of-00002.parquet", "wiki_0.parquet"),
    (WIKITEXT, "wikitext-103-raw-v1/train-00001-of-00002.parquet", "wiki_1.parquet"),
    # Textbooks / educational prose (very clean, great for small models)
    (SMOLLM, "cosmopedia-v2/train-00000-of-00104.parquet", "cosmo_0.parquet"),
    (SMOLLM, "cosmopedia-v2/train-00001-of-00104.parquet", "cosmo_1.parquet"),
    (SMOLLM, "cosmopedia-v2/train-00002-of-00104.parquet", "cosmo_2.parquet"),
    (SMOLLM, "cosmopedia-v2/train-00003-of-00104.parquet", "cosmo_3.parquet"),
    # Code
    (SMOLLM, "python-edu/train-00000-of-00002.parquet", "py_0.parquet"),
    (SMOLLM, "python-edu/train-00001-of-00002.parquet", "py_1.parquet"),
    # General educational web
    (SMOLLM, "fineweb-edu-dedup/train-00000-of-00234.parquet", "web_0.parquet"),
]


def main():
    only = sys.argv[1] if len(sys.argv) > 1 else None
    for repo, filename, out in FILES:
        if only and only not in out:
            continue
        dst = DEST / out
        if dst.exists() and dst.stat().st_size > 0:
            print(f"[skip] {out} already exists", flush=True)
            continue
        print(f"[get ] {repo} :: {filename}", flush=True)
        p = hf_hub_download(repo_id=repo, filename=filename, repo_type="dataset")
        tmp = dst.with_suffix(".part")
        shutil.copyfile(p, tmp)
        tmp.rename(dst)
        print(f"[ok  ] {out}  {dst.stat().st_size/1e9:.2f} GB", flush=True)
    print("[done] all requested files ready", flush=True)


if __name__ == "__main__":
    main()
