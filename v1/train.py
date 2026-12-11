#!/usr/bin/env python3
"""Train WAMler v1 (LLaMA-style ~180M) with mixed precision on CUDA/CPU.

Examples:
  python train.py --steps 3000  --batch-size 32 --grad-accum 2   # ~1h quick run
  python train.py --steps 30000 --batch-size 32 --grad-accum 2   # balanced run
"""
import os
import sys
import time
import math
import json
import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from model import WAMler, build_default_config, wamler_dump_config

EOT_ID = 0


def get_lr(step, warmup, total, base_lr, min_lr):
    if step < warmup:
        return base_lr * (step + 1) / warmup
    if step > total:
        return min_lr
    ratio = (step - warmup) / max(1, total - warmup)
    coeff = 0.5 * (1.0 + math.cos(math.pi * ratio))
    return min_lr + coeff * (base_lr - min_lr)


def sample_batch(data, batch_size, seq_len, device, rng):
    n = len(data)
    ix = rng.integers(0, n - seq_len - 1, size=batch_size)
    x = np.stack([data[i:i + seq_len] for i in ix]).astype(np.int64)
    y = np.stack([data[i + 1:i + 1 + seq_len] for i in ix]).astype(np.int64)
    return (torch.from_numpy(x).to(device, non_blocking=True),
            torch.from_numpy(y).to(device, non_blocking=True))


@torch.no_grad()
def estimate_val(model, val_data, seq_len, device, iters=50, batch_size=16, rng=None):
    model.eval()
    rng = rng or np.random.default_rng(123)
    losses = []
    for _ in range(iters):
        x, y = sample_batch(val_data, batch_size, seq_len, device, rng)
        _, loss = model(x, y)
        losses.append(loss.item())
    model.train()
    return float(np.mean(losses))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--seq-len", type=int, default=512)
    ap.add_argument("--lr", type=float, default=6e-4)
    ap.add_argument("--min-lr", type=float, default=6e-5)
    ap.add_argument("--warmup", type=int, default=200)
    ap.add_argument("--weight-decay", type=float, default=0.1)
    ap.add_argument("--grad-clip", type=float, default=1.0)
    ap.add_argument("--log-every", type=int, default=20)
    ap.add_argument("--val-every", type=int, default=500)
    ap.add_argument("--save-every", type=int, default=1000)
    ap.add_argument("--out-dir", type=str, default="checkpoints")
    ap.add_argument("--resume", type=str, default="")
    ap.add_argument("--data-dir", type=str, default="data")
    ap.add_argument("--tokenizer-dir", type=str, default="tokenizer")
    ap.add_argument("--compile", action="store_true")
    args = ap.parse_args()

    Path(args.out_dir).mkdir(parents=True, exist_ok=True)
    torch.manual_seed(1337)
    rng = np.random.default_rng(1337)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[train] device={device}")
    if device == "cuda":
        print(f"[train] gpu={torch.cuda.get_device_name(0)} "
              f"mem={torch.cuda.get_device_properties(0).total_memory/1e9:.1f}GB")

    # data
    train_ids = np.load(os.path.join(args.data_dir, "train_ids.npy"))
    val_ids = np.load(os.path.join(args.data_dir, "val_ids.npy"))
    print(f"[train] train tokens={len(train_ids):,} val tokens={len(val_ids):,}")

    # tokenizer vocab
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(os.path.join(args.tokenizer_dir, "tokenizer.json"))
    vocab_size = tok.get_vocab_size()

    cfg = build_default_config(vocab_size)
    cfg.max_seq_len = 1024  # rope table size; we train at args.seq_len <= this
    model = WAMler(cfg).to(device)
    nparams = sum(p.numel() for p in model.parameters())
    print(f"[train] model params={nparams:,}  vocab={vocab_size}")
    wamler_dump_config(cfg, os.path.join(args.out_dir, "config.json"))

    # optimizer: no weight decay for norms/bias/embeddings
    decay, no_decay = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if p.ndim >= 2:
            decay.append(p)
        else:
            no_decay.append(p)
    optimizer = torch.optim.AdamW([
        {"params": decay, "weight_decay": args.weight_decay},
        {"params": no_decay, "weight_decay": 0.0},
    ], lr=args.lr, betas=(0.9, 0.95), eps=1e-8)

    # mixed precision
    use_amp = device == "cuda"
    if use_amp:
        amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        scaler = torch.amp.GradScaler("cuda", enabled=(amp_dtype == torch.float16))
        print(f"[train] amp dtype={amp_dtype} gradscaler={amp_dtype==torch.float16}")
    else:
        amp_dtype = torch.float32
        scaler = None

    if args.compile:
        try:
            model = torch.compile(model)
            print("[train] torch.compile enabled")
        except Exception as e:
            print(f"[train] compile skipped: {e}")

    start_step = 0
    best_val = float("inf")
    if args.resume and os.path.exists(args.resume):
        ck = torch.load(args.resume, map_location=device)
        model.load_state_dict(ck["model"])
        start_step = ck.get("step", 0)
        best_val = ck.get("val_loss", float("inf"))
        print(f"[train] resumed from {args.resume} @ step {start_step}")

    model.train()

    def save_ckpt(tag, step, val_loss):
        path = os.path.join(args.out_dir, f"wamler_{tag}.pt")
        torch.save({
            "model": (model._orig_mod if hasattr(model, "_orig_mod") else model).state_dict(),
            "config": vars(cfg),
            "step": step,
            "val_loss": val_loss,
        }, path)
        return path

    t0 = time.time()
    tokens_per_step = args.batch_size * args.grad_accum * args.seq_len
    print(f"[train] starting at step {start_step}, {tokens_per_step:,} tokens/step, total {args.steps} steps")

    for step in range(start_step, args.steps):
        lr = get_lr(step, args.warmup, args.steps, args.lr, args.min_lr)
        for g in optimizer.param_groups:
            g["lr"] = lr

        optimizer.zero_grad(set_to_none=True)
        accum_loss = 0.0
        for micro in range(args.grad_accum):
            x, y = sample_batch(train_ids, args.batch_size, args.seq_len, device, rng)
            if use_amp:
                with torch.amp.autocast("cuda", dtype=amp_dtype):
                    _, loss = model(x, y)
                    loss = loss / args.grad_accum
                scaler.scale(loss).backward()
            else:
                _, loss = model(x, y)
                (loss / args.grad_accum).backward()
            accum_loss += loss.item()

        if use_amp:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            scaler.step(optimizer)
            scaler.update()
        else:
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            optimizer.step()

        if step % args.log_every == 0:
            dt = time.time() - t0
            tok_s = tokens_per_step * (step - start_step + 1) / max(dt, 1e-9)
            print(f"step {step:6d} | loss {accum_loss:.4f} | lr {lr:.2e} | {tok_s/1e3:.1f}k tok/s | {dt:.0f}s")

        if step > 0 and step % args.val_every == 0:
            vl = estimate_val(model, val_ids, args.seq_len, device, rng=rng)
            print(f"step {step:6d} | VAL loss {vl:.4f} | ppl {math.exp(vl):.1f}")
            if vl < best_val:
                best_val = vl
                save_ckpt("best", step, vl)
                print(f"  saved best (val={vl:.4f})")

        if step > 0 and step % args.save_every == 0:
            save_ckpt(f"step{step}", step, best_val)

    # final
    vl = estimate_val(model, val_ids, args.seq_len, device, rng=rng)
    save_ckpt("final", args.steps, vl)
    if vl < best_val:
        save_ckpt("best", args.steps, vl)
        best_val = vl
    print(f"[train] DONE. final val={vl:.4f} ppl={math.exp(vl):.1f} best={best_val:.4f}")

    # quick sample
    prompt = "Once upon a time"
    ids = tok.encode(prompt).ids
    out = model.generate(ids, max_new_tokens=120)
    print("[train] sample:\n" + tok.decode(out))


if __name__ == "__main__":
    main()
