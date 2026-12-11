#!/usr/bin/env python3
"""Generate text with a trained WAMler checkpoint."""
import os
import argparse
import torch
from model import WAMler, WamlConfig
from tokenizers import Tokenizer

def load_model(ckpt_path, device="cpu"):
    ck = torch.load(ckpt_path, map_location=device)
    cfg = WamlConfig(**ck["config"])
    model = WAMler(cfg)
    model.load_state_dict(ck["model"])
    model.to(device).eval()
    return model, cfg

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", type=str, default="checkpoints/wamler_final.pt")
    ap.add_argument("--prompt", type=str, default="Once upon a time")
    ap.add_argument("--max-new-tokens", type=int, default=200)
    ap.add_argument("--device", type=str, default="")
    args = ap.parse_args()

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    model, cfg = load_model(args.checkpoint, device)
    tok = Tokenizer.from_file("tokenizer/tokenizer.json")

    ids = tok.encode(args.prompt).ids
    gen_ids = model.generate(ids, args.max_new_tokens, eos_stop=True)
    print(tok.decode(gen_ids))

if __name__ == "__main__":
    main()
