#!/usr/bin/env python3
"""Interactive chat with feedback capture (for SFT / RLHF data).

Usage (run in the host terminal so CUDA is visible):
    python chat_eval.py
    python chat_eval.py --checkpoint checkpoints/chat_latest.pt
    python chat_eval.py --cpu                  # if the GPU is busy

After every answer you can rate it 0-5 and write what should be better;
replies are appended to feedback.jsonl and later used for fine-tuning.
"""
import argparse
import json
import sys
import time

import torch
from tokenizers import Tokenizer

from chat import load_model, stream_reply

USER = "<|user|>"
ASSISTANT = "<|assistant|>"
EOT = "<|endoftext|>"


def checkpoint_info(path):
    try:
        ck = torch.load(path, map_location="cpu", mmap=True, weights_only=False)
        return int(ck.get("step", 0)), ck.get("val_loss")
    except Exception:
        return 0, None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default="checkpoints/chat_latest.pt")
    ap.add_argument("--tokenizer", default="tokenizer/tokenizer.json")
    ap.add_argument("--cpu", action="store_true")
    ap.add_argument("--max-new-tokens", type=int, default=250)
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--top-k", type=int, default=50)
    ap.add_argument("--top-p", type=float, default=0.9)
    ap.add_argument("--repetition-penalty", type=float, default=1.1)
    ap.add_argument("--feedback", default="feedback.jsonl")
    args = ap.parse_args()

    device = "cpu" if (args.cpu or not torch.cuda.is_available()) else "cuda"
    step, val = checkpoint_info(args.checkpoint)
    tok = Tokenizer.from_file(args.tokenizer)

    print(f"[chat] загружаю {args.checkpoint} (step {step}, val {val}) ...", flush=True)
    model, cfg = load_model(args.checkpoint, device)
    n = sum(p.numel() for p in model.parameters())
    print(f"[chat] готово: {n/1e9:.2f}B параметров, {cfg.n_layer} слоёв, device={device}")
    print("[chat] команды: /reset — новый диалог, /exit — выход.")
    print("[chat] после ответа: оценка 0-5 (Enter — пропустить, s — выход).\n")

    history = ""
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
            print("[chat] история очищена")
            continue

        history += f"{USER}{user}"
        sys.stdout.write("AI: " + ASSISTANT)
        sys.stdout.flush()
        reply = stream_reply(model, tok, history, device, args.max_new_tokens,
                             args.temperature, args.top_k, args.top_p,
                             args.repetition_penalty)
        history += reply + EOT

        try:
            rating = input("Оценка 0-5 (Enter — пропустить, s — выход): ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if rating.lower() in ("s", "stop", "/exit", "/quit"):
            break
        if rating:
            comment = input("Что улучшить / как правильно: ").strip()
            record = {
                "ts": time.strftime("%Y-%m-%dT%H:%M:%S"),
                "checkpoint": args.checkpoint,
                "step": step,
                "history": history[-4000:],
                "prompt": user,
                "response": reply,
                "rating": rating,
                "comment": comment,
            }
            with open(args.feedback, "a", encoding="utf-8") as f:
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
            print(f"[chat] записано в {args.feedback}")


if __name__ == "__main__":
    main()
