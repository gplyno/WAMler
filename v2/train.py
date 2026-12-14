#!/usr/bin/env python3
"""Train WAMler v2 (0.5B) on the mixed corpus.

Features:
  * native bf16 training (4 GB weights+states) or fp32
  * resumable checkpoints (model + optimizer + RNG)
  * cosine LR schedule, grad accumulation, grad clipping
  * validation loss and chat samples during training
  * time budget (--stop-after-minutes) for overnight runs

Examples:
  python train.py --steps 20000 --batch-size 8 --grad-accum 4 --seq-len 1024
  python train.py --resume auto --compile
"""
import argparse
import json
import math
import os
import signal
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from model import WAMler, WamlConfig, build_default_config, dump_config, param_count

EOT_ID = 0
USER_ID = 1
ASSISTANT_ID = 2


def get_lr(step, warmup, total, base_lr, min_lr):
    if step < warmup:
        return base_lr * (step + 1) / max(1, warmup)
    if step >= total:
        return min_lr
    ratio = (step - warmup) / max(1, total - warmup)
    coeff = 0.5 * (1.0 + math.cos(math.pi * ratio))
    return min_lr + coeff * (base_lr - min_lr)


def sample_batch(data, batch_size, seq_len, device, rng):
    n = len(data)
    ix = rng.integers(0, n - seq_len - 1, size=batch_size)
    x = np.stack([np.asarray(data[i:i + seq_len]) for i in ix]).astype(np.int64)
    y = np.stack([np.asarray(data[i + 1:i + 1 + seq_len]) for i in ix]).astype(np.int64)
    return (torch.from_numpy(x).to(device), torch.from_numpy(y).to(device))


@torch.no_grad()
def estimate_val(model, val_data, seq_len, device, iters=25, batch_size=8, rng=None):
    model.eval()
    rng = rng or np.random.default_rng(123)
    losses = []
    for _ in range(iters):
        x, y = sample_batch(val_data, batch_size, seq_len, device, rng)
        _, loss = model(x, y)
        losses.append(loss.item())
    model.train()
    return float(np.mean(losses))


def atomic_save(obj, path):
    tmp = str(path) + ".tmp"
    torch.save(obj, tmp)
    os.replace(tmp, path)


def main():
    # Background jobs in non-interactive shells inherit SIG_IGN; override it so
    # Ctrl+C / `kill -TERM` always reach the loop and trigger the save in
    # `finally` (model + optimizer + RNG).
    signal.signal(signal.SIGINT, signal.default_int_handler)

    def _graceful(signum, frame):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, _graceful)

    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--seq-len", type=int, default=1024)
    ap.add_argument("--lr", type=float, default=4e-4)
    ap.add_argument("--min-lr", type=float, default=4e-5)
    ap.add_argument("--warmup", type=int, default=500)
    ap.add_argument("--weight-decay", type=float, default=0.1)
    ap.add_argument("--grad-clip", type=float, default=1.0)
    ap.add_argument("--log-every", type=int, default=10)
    ap.add_argument("--val-every", type=int, default=500)
    ap.add_argument("--save-every", type=int, default=300)
    ap.add_argument("--full-save-every", type=int, default=1500)
    ap.add_argument("--stop-after-minutes", type=float, default=0)
    ap.add_argument("--out-dir", type=str, default="checkpoints")
    ap.add_argument("--resume", type=str, default="")
    ap.add_argument("--data-dir", type=str, default="data")
    ap.add_argument("--tokenizer", type=str, default="tokenizer/tokenizer.json")
    ap.add_argument("--dtype", choices=["bf16", "fp32"], default="bf16")
    ap.add_argument("--compile", action="store_true")
    ap.add_argument("--grad-checkpoint", action="store_true")
    ap.add_argument("--skip-final-save", action="store_true")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(1337)
    rng = np.random.default_rng(1337)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.set_float32_matmul_precision("high")
        print(f"[train] gpu={torch.cuda.get_device_name(0)} "
              f"mem={torch.cuda.get_device_properties(0).total_memory/1e9:.1f}GB", flush=True)
    else:
        print("[train] GPU not available, training on CPU will be extremely slow", flush=True)

    train_ids = np.load(os.path.join(args.data_dir, "train_ids.npy"), mmap_mode="r")
    val_ids = np.load(os.path.join(args.data_dir, "val_ids.npy"), mmap_mode="r")
    print(f"[train] train tokens={len(train_ids):,} val tokens={len(val_ids):,}", flush=True)

    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(args.tokenizer)
    vocab_size = tok.get_vocab_size()

    cfg = build_default_config(vocab_size)
    cfg.max_seq_len = max(cfg.max_seq_len, args.seq_len)
    dtype = torch.bfloat16 if (args.dtype == "bf16" and device == "cuda") else torch.float32

    start_step = 0
    best_val = float("inf")
    opt_state = None
    scaler_state = None

    resume_path = args.resume
    if resume_path == "auto":
        resume_path = ""
        best_step = -1
        for name in ("final.pt", "latest.pt", "latest_model.pt", "best.pt"):
            cand = out_dir / name
            if not cand.exists():
                continue
            try:
                try:
                    meta = torch.load(cand, map_location="cpu", mmap=True, weights_only=False)
                except TypeError:
                    meta = torch.load(cand, map_location="cpu", weights_only=False)
                s = int(meta.get("step", 0))
                del meta
            except Exception:
                s = -1
            if s > best_step:
                best_step, resume_path = s, str(cand)
        print(f"[train] auto-resume picked {resume_path or '(none)'} (step={best_step})", flush=True)

    model = None
    if resume_path:
        if not os.path.exists(resume_path):
            print(f"[train] WARNING: resume checkpoint not found: {resume_path}", flush=True)
        else:
            ck = torch.load(resume_path, map_location="cpu", weights_only=False)
            cfg = WamlConfig(**ck["config"])
            cfg.max_seq_len = max(cfg.max_seq_len, args.seq_len)
            model = WAMler(cfg)
            missing, unexpected = model.load_state_dict(ck["model"], strict=False)
            if missing or unexpected:
                print(f"[train] WARNING: missing={len(missing)} unexpected={len(unexpected)}", flush=True)
            start_step = int(ck.get("step", 0))
            best_val = float(ck.get("val_loss", best_val))
            opt_state = ck.get("optimizer")
            scaler_state = ck.get("scaler")
            if "rng" in ck:
                try:
                    rng.bit_generator.state = ck["rng"]
                except Exception:
                    pass
            print(f"[train] resumed {resume_path} @ step {start_step} val={best_val:.4f} "
                  f"optimizer={'yes' if opt_state else 'no'}", flush=True)
    if model is None:
        model = WAMler(cfg)
        print("[train] starting from scratch", flush=True)

    model = model.to(device=device, dtype=dtype)
    if args.grad_checkpoint:
        model.grad_checkpointing = True
        print("[train] gradient checkpointing enabled", flush=True)
    nparams = param_count(model)
    print(f"[train] params={nparams:,} ({nparams/1e9:.3f}B) dtype={dtype} vocab={vocab_size}", flush=True)
    dump_config(cfg, str(out_dir / "config.json"))

    decay, no_decay = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if p.ndim >= 2:
            decay.append(p)
        else:
            no_decay.append(p)
    optimizer = torch.optim.AdamW(
        [{"params": decay, "weight_decay": args.weight_decay},
         {"params": no_decay, "weight_decay": 0.0}],
        lr=args.lr, betas=(0.9, 0.95), eps=1e-8,
        fused=(device == "cuda"),
    )
    if opt_state:
        optimizer.load_state_dict(opt_state)
        print("[train] optimizer state restored", flush=True)

    use_amp = device == "cuda" and dtype == torch.float32
    scaler = torch.amp.GradScaler("cuda", enabled=False)
    if use_amp:
        scaler = torch.amp.GradScaler("cuda", enabled=True)
    if scaler_state:
        try:
            scaler.load_state_dict(scaler_state)
        except Exception:
            pass

    if args.compile:
        import shutil
        if not any(shutil.which(c) for c in ("cc", "gcc", "clang")):
            print("[train] torch.compile skipped: no C compiler found (Triton needs one)", flush=True)
        else:
            try:
                model = torch.compile(model)
                print("[train] torch.compile enabled", flush=True)
            except Exception as e:
                print(f"[train] compile skipped: {e}", flush=True)

    def raw_model():
        return getattr(model, "_orig_mod", model)

    def save_model(path, step, val_loss, full=False):
        payload = {
            "model": raw_model().state_dict(),
            "config": vars(cfg),
            "step": step,
            "val_loss": val_loss,
            "nparams": nparams,
        }
        if full:
            payload["optimizer"] = optimizer.state_dict()
            payload["scaler"] = scaler.state_dict()
            payload["rng"] = rng.bit_generator.state
        atomic_save(payload, path)

    model.train()
    t0 = time.time()
    tokens_per_step = args.batch_size * args.grad_accum * args.seq_len
    print(f"[train] start step={start_step} steps={args.steps} "
          f"tokens/step={tokens_per_step:,} total_tokens={args.steps*tokens_per_step:,}", flush=True)

    deadline = t0 + args.stop_after_minutes * 60 if args.stop_after_minutes > 0 else None
    micro = 0
    step = start_step
    last_val = best_val
    stop_reason = "steps"

    try:
        while step < args.steps:
            if deadline is not None and time.time() > deadline:
                stop_reason = "time budget"
                break

            lr = get_lr(step, args.warmup, args.steps, args.lr, args.min_lr)
            for g in optimizer.param_groups:
                g["lr"] = lr

            optimizer.zero_grad(set_to_none=True)
            accum = 0.0
            for _ in range(args.grad_accum):
                x, y = sample_batch(train_ids, args.batch_size, args.seq_len, device, rng)
                if use_amp:
                    with torch.amp.autocast("cuda", dtype=torch.float16):
                        _, loss = model(x, y)
                        loss = loss / args.grad_accum
                    scaler.scale(loss).backward()
                else:
                    _, loss = model(x, y)
                    (loss / args.grad_accum).backward()
                accum += loss.item() / args.grad_accum
                micro += 1

            if use_amp:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
                scaler.step(optimizer)
                scaler.update()
            else:
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
                optimizer.step()

            step += 1

            if step % args.log_every == 0:
                dt = time.time() - t0
                done_steps = step - start_step
                tok_s = micro * args.batch_size * args.seq_len / max(dt, 1e-9)
                eta_h = (args.steps - step) * tokens_per_step / max(tok_s, 1) / 3600 if tok_s > 0 else 0
                if deadline is not None:
                    eta_h = min(eta_h, max(0.0, (deadline - time.time()) / 3600))
                print(f"step {step:6d} | loss {accum:.4f} | lr {lr:.2e} | "
                      f"{tok_s/1e3:.1f}k tok/s | {dt/3600:.2f}h | eta {eta_h:.1f}h", flush=True)

            if step % args.val_every == 0:
                vl = estimate_val(model, val_ids, args.seq_len, device, rng=np.random.default_rng(123))
                last_val = vl
                print(f"step {step:6d} | VAL {vl:.4f} | ppl {math.exp(min(vl, 20)):.1f}", flush=True)
                if vl < best_val:
                    best_val = vl
                    save_model(out_dir / "best.pt", step, vl)
                    print(f"  saved best (val={vl:.4f})", flush=True)

                # quick qualitative sample
                prompt = f"<|user|>Who are you?<|assistant|>"
                ids = tok.encode(prompt, add_special_tokens=False).ids
                out = raw_model().generate(ids, max_new_tokens=60, stop_ids=(EOT_ID,),
                                           temperature=0.7, top_k=50, top_p=0.9,
                                           repetition_penalty=1.05)
                print("[sample] " + tok.decode(out).replace("\n", " ")[:400], flush=True)

            if step % args.save_every == 0:
                save_model(out_dir / "latest_model.pt", step, last_val)
            if step % args.full_save_every == 0:
                save_model(out_dir / "latest.pt", step, last_val, full=True)
                print(f"  checkpoint saved @ {step}", flush=True)

    except KeyboardInterrupt:
        stop_reason = "interrupted"
        print("[train] interrupted, saving...", flush=True)
    finally:
        if args.skip_final_save:
            print(f"[train] DONE ({stop_reason}) step={step} (no final save)", flush=True)
        else:
            vl = estimate_val(model, val_ids, args.seq_len, device, rng=np.random.default_rng(123))
            save_model(out_dir / "final.pt", step, vl, full=True)
            if vl < best_val:
                best_val = vl
                save_model(out_dir / "best.pt", step, vl)
            print(f"[train] DONE ({stop_reason}) step={step} val={vl:.4f} "
                  f"ppl={math.exp(min(vl, 20)):.1f} best={best_val:.4f}", flush=True)


if __name__ == "__main__":
    main()
