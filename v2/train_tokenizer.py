#!/usr/bin/env python3
"""Train a byte-level BPE tokenizer for WAMler v2 on the new mixed corpus.

Special tokens (fixed ids):
    0  <|endoftext|>
    1  <|user|>
    2  <|assistant|>

Usage:
    python train_tokenizer.py --vocab-size 16384 --sample-mb 250
"""
import argparse
import random
from pathlib import Path

from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

from data_utils import iter_texts

BASE = Path(__file__).resolve().parent
RAW = BASE / "data" / "raw"
OUT = BASE / "tokenizer"

EOT = "<|endoftext|>"
USER = "<|user|>"
ASSISTANT = "<|assistant|>"


def build_source_iter(paths, char_budget):
    """Round-robin over files, yielding text until the char budget is spent."""
    iters = [iter_texts(p, batch_size=1000) for p in paths]
    random.shuffle(iters)
    spent = 0
    while iters and spent < char_budget:
        nxt = []
        for it in iters:
            try:
                text = next(it)
            except StopIteration:
                continue
            nxt.append(it)
            spent += len(text)
            yield text
            if spent >= char_budget:
                break
        iters = nxt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--vocab-size", type=int, default=16384)
    ap.add_argument("--sample-mb", type=int, default=250,
                    help="megabytes of text sampled for tokenizer training")
    ap.add_argument("--out", type=str, default=str(OUT / "tokenizer.json"))
    args = ap.parse_args()

    files = sorted(RAW.glob("*.parquet"))
    if not files:
        raise SystemExit(f"no parquet files in {RAW}; run download_data.py first")

    # Prefer diversity: one file per source family first.
    def fam(p):
        name = p.name
        return name.split("_")[0]

    by_fam = {}
    for p in files:
        by_fam.setdefault(fam(p), []).append(p)
    ordered = []
    while any(by_fam.values()):
        for k in list(by_fam.keys()):
            if by_fam[k]:
                ordered.append(by_fam[k].pop(0))
    print(f"[tok] training on {len(ordered)} files, budget {args.sample_mb} MB", flush=True)

    tok = Tokenizer(models.BPE(unk_token=None))
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=args.vocab_size,
        min_frequency=2,
        special_tokens=[EOT],
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        show_progress=True,
    )
    tok.train_from_iterator(
        build_source_iter(ordered, args.sample_mb * 1024 * 1024),
        trainer=trainer,
    )
    tok.add_special_tokens([USER, ASSISTANT])
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    tok.save(args.out)
    print(f"[tok] vocab={tok.get_vocab_size()} -> {args.out}", flush=True)
    print(f"[tok] eot={tok.token_to_id(EOT)} user={tok.token_to_id(USER)} "
          f"assistant={tok.token_to_id(ASSISTANT)}", flush=True)


if __name__ == "__main__":
    main()
