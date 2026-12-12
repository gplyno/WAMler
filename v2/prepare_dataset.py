#!/usr/bin/env python3
"""Tokenize the mixed corpus into a uint16 training stream for WAMler v2.

Two modes:

  # tokenize one source family into data/parts/<family>.npy
  python prepare_dataset.py --family cosmo --tokens 450000000

  # mix all families (round-robin chunks) and write train/val .npy
  python prepare_dataset.py --merge

The mix is interleaved in ~2M-token chunks, so every part of the stream
contains all sources.  Identity/chat examples are injected every few
million tokens so the model keeps its self-knowledge.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

from data_utils import iter_texts
from identity_data import chat_texts

BASE = Path(__file__).resolve().parent
RAW = BASE / "data" / "raw"
PARTS = BASE / "data" / "parts"
EOT = "<|endoftext|>"

FAMILIES = {"wiki": 0.15, "cosmo": 0.45, "web": 0.25, "py": 0.15}


def chunk_text(text, max_chars=4000):
    """Split very long documents into newline-aligned chunks."""
    if len(text) <= max_chars:
        yield text
        return
    start = 0
    while start < len(text):
        end = min(start + max_chars, len(text))
        if end < len(text):
            nl = text.rfind("\n", start, end)
            if nl > start + max_chars // 2:
                end = nl
        yield text[start:end]
        start = end


def encode_family(fam, tok, max_tokens, out_path, files=None):
    if files is None:
        files = sorted(RAW.glob(f"{fam}_*.parquet"))
    if not files:
        raise SystemExit(f"no files for family {fam} in {RAW}")
    eot = tok.token_to_id(EOT)
    assert eot is not None and eot < 65536

    chunks = []
    n = 0
    buf = []
    t0 = time.time()
    last_log = 0

    def flush():
        nonlocal n
        if not buf:
            return
        encs = tok.encode_batch(buf, add_special_tokens=False)
        for e in encs:
            ids = np.asarray(e.ids, dtype=np.uint16)
            chunks.append(ids)
            chunks.append(np.array([eot], dtype=np.uint16))
            n += len(ids) + 1
        buf.clear()

    stop = False
    for f in files:
        if stop:
            break
        print(f"[prep:{fam}] reading {f.name}", flush=True)
        for text in iter_texts(f):
            for piece in chunk_text(text):
                buf.append(piece)
                if len(buf) >= 1000:
                    flush()
                    if n - last_log >= 20_000_000:
                        last_log = n
                        dt = time.time() - t0
                        print(f"[prep:{fam}] {n/1e6:.1f}M tokens "
                              f"({n/dt/1e3:.0f}k tok/s)", flush=True)
                    if n >= max_tokens:
                        stop = True
                        break
            if stop:
                break
    flush()

    data = np.concatenate(chunks) if chunks else np.empty(0, dtype=np.uint16)
    data = data[:max_tokens]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(out_path, data)
    print(f"[prep:{fam}] saved {len(data):,} tokens -> {out_path} "
          f"in {time.time()-t0:.0f}s", flush=True)
    return len(data)


def encode_identity(tok):
    eot = tok.token_to_id(EOT)
    blocks = []
    for text in chat_texts():
        ids = tok.encode(text, add_special_tokens=False).ids
        blocks.append(np.asarray(ids, dtype=np.uint16))
        blocks.append(np.array([eot], dtype=np.uint16))
    return np.concatenate(blocks)


def merge(args):
    tok = Tokenizer.from_file(args.tokenizer)
    identity_ids = encode_identity(tok)
    print(f"[merge] identity block = {len(identity_ids):,} tokens", flush=True)

    parts = {}
    for fam in FAMILIES:
        arrs = [np.load(p, mmap_mode="r") for p in
                sorted(PARTS.glob(f"{fam}.npy")) + sorted(PARTS.glob(f"{fam}_*.npy"))
                if p.exists()]
        if arrs:
            parts[fam] = arrs
            print(f"[merge] {fam}: {sum(len(a) for a in arrs):,} tokens in {len(arrs)} part(s)", flush=True)
    if not parts:
        raise SystemExit("no parts found; tokenize families first")

    # Round-robin chunks keeps the mix uniform through the whole stream.
    chunk = 2_000_000
    order = []
    streams = [(fam, arr) for fam, arrs in parts.items() for arr in arrs]
    cursors = [(fam, 0) for fam, _ in streams]
    active = True
    while active:
        active = False
        for i, (fam, arr) in enumerate(streams):
            c = cursors[i][1]
            if c < len(arr):
                order.append((fam, arr, c, min(c + chunk, len(arr))))
                cursors[i] = (fam, c + chunk)
                active = True

    total = sum(e - s for _, _, s, e in order)
    n_ident = max(1, total // args.identity_every)
    out_len = total + n_ident * len(identity_ids)
    print(f"[merge] total={total:,} identity inserts={n_ident} -> {out_len:,}", flush=True)

    stream = np.empty(out_len, dtype=np.uint16)
    pos = 0
    since_ident = 0
    for fam, arr, s, e in order:
        seg = np.asarray(arr[s:e])
        stream[pos:pos + len(seg)] = seg
        pos += len(seg)
        since_ident += len(seg)
        while since_ident >= args.identity_every:
            stream[pos:pos + len(identity_ids)] = identity_ids
            pos += len(identity_ids)
            since_ident -= args.identity_every
    if pos < out_len:
        stream[pos:pos + len(identity_ids)] = identity_ids
        pos += len(identity_ids)
    stream = stream[:pos]

    n_val = min(args.val_tokens, len(stream) // 50)
    train = stream[:-n_val]
    val = stream[-n_val:]
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    np.save(out_dir / "train_ids.npy", train)
    np.save(out_dir / "val_ids.npy", val)
    meta = {
        "train_tokens": int(len(train)),
        "val_tokens": int(len(val)),
        "families": {f: int(len(a)) for f, a in parts.items()},
        "identity_block_tokens": int(len(identity_ids)),
        "tokenizer": str(args.tokenizer),
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2))
    print(f"[merge] DONE train={len(train):,} val={len(val):,} -> {out_dir}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--family", choices=list(FAMILIES))
    ap.add_argument("--tokens", type=int, default=200_000_000)
    ap.add_argument("--file", default="", help="single raw parquet filename to tokenize")
    ap.add_argument("--out-name", default="", help="part filename (default <family>.npy)")
    ap.add_argument("--merge", action="store_true")
    ap.add_argument("--tokenizer", default=str(BASE / "tokenizer" / "tokenizer.json"))
    ap.add_argument("--out-dir", default=str(BASE / "data"))
    ap.add_argument("--val-tokens", type=int, default=10_000_000)
    ap.add_argument("--identity-every", type=int, default=4_000_000)
    args = ap.parse_args()

    if args.merge:
        merge(args)
        return
    if not args.family:
        raise SystemExit("pass --family <name> or --merge")
    tok = Tokenizer.from_file(args.tokenizer)
    vocab = tok.get_vocab_size()
    print(f"[prep] tokenizer vocab={vocab}", flush=True)
    out_name = args.out_name or args.family
    if args.file:
        # single-file mode
        global RAW_FILES_OVERRIDE
        encode_family(args.family, tok, args.tokens, PARTS / f"{out_name}.npy", files=[RAW / args.file])
    else:
        encode_family(args.family, tok, args.tokens, PARTS / f"{out_name}.npy")


if __name__ == "__main__":
    main()
