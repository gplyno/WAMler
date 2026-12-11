#!/usr/bin/env python3
"""Interactive chat with WAMler v2 (PyTorch checkpoint).

Usage:
    python chat.py --checkpoint checkpoints/best.pt
    python chat.py --checkpoint checkpoints/final.pt --prompt "Who are you?"
"""
import argparse
import sys

import torch
from tokenizers import Tokenizer

from model import WAMler, WamlConfig

EOT = "<|endoftext|>"
USER = "<|user|>"
ASSISTANT = "<|assistant|>"


def load_model(path, device):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    cfg = WamlConfig(**ck["config"])
    model = WAMler(cfg)
    model.load_state_dict(ck["model"])
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    model.to(device=device, dtype=dtype).eval()
    return model, cfg


@torch.no_grad()
def stream_reply(model, tok, history, device, max_new_tokens, temperature, top_k, top_p, rep):
    prompt = history + ASSISTANT
    ids = tok.encode(prompt, add_special_tokens=False).ids
    stop = {tok.token_to_id(EOT), tok.token_to_id(USER)}
    generated = []
    for _ in range(max_new_tokens):
        ctx = torch.tensor(ids[-model.cfg.max_seq_len:], dtype=torch.long, device=device)[None, :]
        logits, _ = model(ctx)
        logits = logits[0, -1].float()

        if rep != 1.0:
            for t in set(ids[-256:]):
                logits[t] = logits[t] / rep if logits[t] > 0 else logits[t] * rep

        logits = logits / max(temperature, 1e-5)
        if top_k > 0:
            v, _ = torch.topk(logits, min(top_k, logits.numel()))
            logits[logits < v[-1]] = -float("inf")
        probs = torch.softmax(logits, dim=-1)
        if top_p < 1.0:
            sorted_probs, sorted_idx = torch.sort(probs, descending=True)
            cum = torch.cumsum(sorted_probs, dim=-1)
            keep = cum - sorted_probs <= top_p
            sorted_probs[~keep] = 0.0
            sorted_probs /= sorted_probs.sum()
            nxt = sorted_idx[torch.multinomial(sorted_probs, 1)].item()
        else:
            nxt = torch.multinomial(probs, 1).item()

        if nxt in stop:
            break
        ids.append(nxt)
        generated.append(nxt)
        piece = tok.decode([nxt])
        sys.stdout.write(piece)
        sys.stdout.flush()
    print()
    return tok.decode(generated)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default="checkpoints/best.pt")
    ap.add_argument("--tokenizer", default="tokenizer/tokenizer.json")
    ap.add_argument("--prompt", default="")
    ap.add_argument("--max-new-tokens", type=int, default=300)
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--top-k", type=int, default=50)
    ap.add_argument("--top-p", type=float, default=0.9)
    ap.add_argument("--repetition-penalty", type=float, default=1.1)
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = Tokenizer.from_file(args.tokenizer)
    model, cfg = load_model(args.checkpoint, device)
    n = sum(p.numel() for p in model.parameters())
    print(f"[chat] WAMler v2 ({n/1e9:.2f}B params, {cfg.n_layer} layers) on {device}")
    print("[chat] /reset to clear the dialog, /exit to quit\n")

    history = ""
    if args.prompt:
        history += f"{USER}{args.prompt}"
        sys.stdout.write(ASSISTANT)
        sys.stdout.flush()
        stream_reply(model, tok, history, device, args.max_new_tokens,
                     args.temperature, args.top_k, args.top_p, args.repetition_penalty)
        return

    while True:
        try:
            user = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not user:
            continue
        if user in ("/exit", "/quit"):
            break
        if user == "/reset":
            history = ""
            print("[chat] history cleared")
            continue

        history += f"{USER}{user}"
        sys.stdout.write(f"{ASSISTANT}")
        sys.stdout.flush()
        reply = stream_reply(model, tok, history, device, args.max_new_tokens,
                             args.temperature, args.top_k, args.top_p, args.repetition_penalty)
        history += reply + EOT


if __name__ == "__main__":
    main()
