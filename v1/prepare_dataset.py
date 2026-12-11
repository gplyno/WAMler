#!/usr/bin/env python3
"""Streaming tokenization of large corpora into uint16 token streams.
Low memory footprint to prevent OOM / server crashes.
"""
import os
import json
import time
import random
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

DATA = Path("data")
TOKENIZER = os.environ.get("WAMLER_TOKENIZER_DIR", "tokenizer") + "/tokenizer.json"
EOT = "<|endoftext|>"
MAX_TOKENS = int(os.environ.get("WAMLER_MAX_TOKENS", 100_000_000))  # 100M tokens is plenty for v1


def stream_encode(tok, filepath, max_tokens, out_arr, start_pos=0):
    print(f"[prep] streaming encode from {filepath} ...")
    pos = start_pos
    chunk_size = 5000  # number of sentences/lines per batch
    buf = []
    
    with open(filepath, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            buf.append(line)
            if len(buf) >= chunk_size:
                encs = tok.encode_batch(buf, add_special_tokens=False)
                for e in encs:
                    ids = e.ids
                    n = len(ids)
                    if pos + n + 1 >= max_tokens:
                        return pos
                    out_arr[pos:pos+n] = ids
                    pos += n
                    out_arr[pos] = tok.token_to_id(EOT)
                    pos += 1
                buf = []
                print(f"  stream tokens: {pos:,}", end="\r")
        
        if buf:
            encs = tok.encode_batch(buf, add_special_tokens=False)
            for e in encs:
                ids = e.ids
                n = len(ids)
                if pos + n + 1 >= max_tokens:
                    return pos
                out_arr[pos:pos+n] = ids
                pos += n
                out_arr[pos] = tok.token_to_id(EOT)
                pos += 1
    return pos


def main():
    tok = Tokenizer.from_file(TOKENIZER)
    print(f"[prep] tokenizer loaded, vocab={tok.get_vocab_size()}")

    out = np.empty(MAX_TOKENS, dtype=np.uint16)
    
    # 1) Stream TinyStories
    pos = stream_encode(tok, DATA / "TinyStories-train.txt", MAX_TOKENS, out, start_pos=0)
    print(f"\n[prep] after stories: {pos:,} tokens")

    # 2) Stream Dialogues
    dlg_path = DATA / "prosocial-train.json"
    if dlg_path.exists() and pos < MAX_TOKENS:
        print(f"[prep] loading dialogues...")
        with open(dlg_path, "r", encoding="utf-8", errors="ignore") as f:
            try:
                obj = json.load(f)
                records = obj if isinstance(obj, list) else obj.get("data", [])
            except Exception:
                records = []
                for line in f:
                    try:
                        records.append(json.loads(line.strip().rstrip(",")))
                    except Exception:
                        pass
        
        dlg_texts = []
        for r in records:
            if isinstance(r, dict):
                ctx = r.get("context") or r.get("conversation") or ""
                resp = r.get("response") or r.get("reply") or ""
                t = (str(ctx) + " " + str(resp)).strip()
                if t:
                    dlg_texts.append(t)
        
        # encode dialogues in chunks
        for i in range(0, len(dlg_texts), 5000):
            batch = dlg_texts[i:i+5000]
            encs = tok.encode_batch(batch, add_special_tokens=False)
            for e in encs:
                ids = e.ids
                n = len(ids)
                if pos + n + 1 >= MAX_TOKENS:
                    break
                out[pos:pos+n] = ids
                pos += n
                out[pos] = tok.token_to_id(EOT)
                pos += 1
            if pos >= MAX_TOKENS:
                break

    out = out[:pos]
    n_val = int(len(out) * 0.01)
    train_ids = out[:-n_val]
    val_ids = out[-n_val:]
    
    np.save(DATA / "train_ids.npy", train_ids)
    np.save(DATA / "val_ids.npy", val_ids)
    print(f"[prep] DONE! train={len(train_ids):,} tokens, val={len(val_ids):,} tokens")
    print(f"[prep] saved to {DATA}")


if __name__ == "__main__":
    main()
