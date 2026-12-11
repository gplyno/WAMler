#!/usr/bin/env python3
"""Train a byte-level BPE tokenizer for WAMler v1 (English, ~8k vocab)."""
import os
import sys
from tokenizers import Tokenizer, models, pre_tokenizers, decoders, trainers, processors

DATA_FILE = os.environ.get("WAMLER_DATA", "data/TinyStories-train.txt")
VOCAB_SIZE = int(os.environ.get("WAMLER_VOCAB", 8192))
OUT_DIR = os.environ.get("WAMLER_TOKENIZER_DIR", "tokenizer")


def main():
    if not os.path.exists(DATA_FILE):
        sys.exit(f"[tok] missing data file: {DATA_FILE} (download first)")

    tk = Tokenizer(models.BPE())
    # byte-level = full ASCII + UTF-8, matches llama.cpp byte-level BPE
    tk.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=True)
    tk.decoder = decoders.ByteLevel()
    tk.post_processor = processors.ByteLevel(trim_offsets=False)

    trainer = trainers.BpeTrainer(
        vocab_size=VOCAB_SIZE,
        min_frequency=2,
        special_tokens=["<|endoftext|>", "<|pad|>", "<|unk|>", "<|s|>", "<|/s|>"],
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        show_progress=True,
    )
    # sample max 1.0 GB to keep tokenizer training fast
    tk.train(files=[DATA_FILE], trainer=trainer)

    os.makedirs(OUT_DIR, exist_ok=True)
    tk.save(f"{OUT_DIR}/tokenizer.json")
    print(f"[tok] vocab={tk.get_vocab_size()} saved to {OUT_DIR}/tokenizer.json")


if __name__ == "__main__":
    main()
