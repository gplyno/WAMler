#!/usr/bin/env python3
"""Export a WAMler v2 checkpoint to GGUF for LM Studio / llama.cpp.

Pipeline:
  1. convert .pt -> HuggingFace Llama format (export_hf.py)
  2. run llama.cpp's official convert_hf_to_gguf.py  (correct tokenizer + metadata)
  3. optionally quantize with llama-quantize if a build is available

Why the official converter: a hand-written GGUF with a wrong tokenizer model
(this is what broke v1 in LM Studio) cannot be loaded or produces garbage.
The converter writes proper BPE merges, token types and chat metadata.

Usage:
    python export_gguf.py --checkpoint checkpoints/best.pt --name wamler-0.5b
    python export_gguf.py --checkpoint checkpoints/best.pt --quant q4_k_m
"""
import argparse
import subprocess
import sys
from pathlib import Path

BASE = Path(__file__).resolve().parent
LLAMACPP = BASE.parent / "llama.cpp"


def find_quantize():
    for p in [
        LLAMACPP / "build" / "bin" / "llama-quantize",
        LLAMACPP / "build" / "bin" / "quantize",
        LLAMACPP / "llama-quantize",
    ]:
        if p.exists():
            return p
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--name", default="wamler-0.5b")
    ap.add_argument("--hf-dir", default=str(BASE / "hf_format"))
    ap.add_argument("--out-dir", default=str(BASE / "exports"))
    ap.add_argument("--outtype", default="f16", choices=["f16", "bf16", "f32"])
    ap.add_argument("--quant", default="", help="e.g. q4_k_m (needs llama-quantize)")
    ap.add_argument("--skip-hf", action="store_true")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if not args.skip_hf:
        subprocess.run([
            sys.executable, str(BASE / "export_hf.py"),
            "--checkpoint", args.checkpoint,
            "--out", args.hf_dir,
        ], check=True)

    convert = LLAMACPP / "convert_hf_to_gguf.py"
    if not convert.exists():
        raise SystemExit(f"llama.cpp converter not found: {convert}")

    f16 = out_dir / f"{args.name}-{args.outtype}.gguf"
    subprocess.run([
        sys.executable, str(convert), args.hf_dir,
        "--outfile", str(f16),
        "--outtype", args.outtype,
    ], check=True)
    print(f"[gguf] wrote {f16} ({f16.stat().st_size/1e9:.2f} GB)")

    if args.quant:
        q = find_quantize()
        if not q:
            print("[gguf] llama-quantize not built; leaving f16. "
                  "Build llama.cpp (cmake -B build && cmake --build build -j) "
                  "or download a prebuilt release to quantize.", file=sys.stderr)
            return
        qout = out_dir / f"{args.name}-{args.quant}.gguf"
        subprocess.run([str(q), str(f16), str(qout), args.quant.upper()], check=True)
        print(f"[gguf] quantized {qout} ({qout.stat().st_size/1e9:.2f} GB)")


if __name__ == "__main__":
    main()
