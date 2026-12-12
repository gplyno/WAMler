#!/usr/bin/env python3
"""Prepare the downloaded chat corpora in WAMler dataset format (v3).

Sources (read-only, from --src-dir):
  * dataset.json                  - question/answer pairs
  * english_conversation_data.json - multi-turn role/content dialogues
  * friends_cleaned.csv           - single lines with emotion labels

Output (--out-dir, default data_v3/):
  parts/qa.npy        tokenized Q&A pairs
  parts/dialog.npy    tokenized dialogues
  parts/friends.npy   tokenized plain-text lines
  train_ids.npy       merged uint16 stream (all sources, round-robin)
  val_ids.npy         tail of the stream
  meta.json           counts and settings
  text/preview.txt    human-readable preview

The stream uses the same special tokens and layout as v2:
    <|user|>...<|assistant|>...<|endoftext|>

Nothing here touches data/ used by the current training run.
"""
import argparse
import csv
import json
import re
import time
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

BASE = Path(__file__).resolve().parent
USER = "<|user|>"
ASSISTANT = "<|assistant|>"
EOT = "<|endoftext|>"
MAX_TOKEN_ID = 65535

IDENTITY = [
    (re.compile(r"Blue\s+Strike\s+AI", re.I), "the starlelab studio"),
    (re.compile(r"Strike-?1", re.I), "WAMler-0.5b"),
]
ASSISTANT_NAMES = re.compile(
    r"\b(Strike-?1|Blue\s+Strike(\s+AI)?|ChatGPT|GPT-4|Siri|Alexa|Copilot)\b", re.I)

KEEP_PUNCT = re.compile(r"[^\w\s.,!?'\"():;—\-/]")


def sanitize(text):
    """Remove competing assistant identities and control characters."""
    for rx, repl in IDENTITY:
        text = rx.sub(repl, text)
    text = "".join(ch for ch in text if ch == "\n" or ord(ch) >= 32)
    return text.strip()


def fix_mojibake(text):
    """friends_cleaned.csv stores cp1252 punctuation as raw control chars."""
    if any(0x80 <= ord(ch) <= 0x9F for ch in text):
        try:
            text = text.encode("latin-1").decode("cp1252")
        except UnicodeError:
            pass
    return text


def clean_line(text):
    text = fix_mojibake(text)
    text = re.sub(r"[ \t]+", " ", text)
    return sanitize(text)


def build_qa(path, stats):
    data = json.loads(path.read_text(encoding="utf-8"))
    seen = set()
    texts = []
    for item in data:
        q = clean_line(str(item.get("question", "")))
        a = clean_line(str(item.get("answer", "")))
        if len(q) < 2 or len(a) < 2:
            stats["skipped_short"] += 1
            continue
        key = (q.lower(), a.lower())
        if key in seen:
            stats["skipped_dup"] += 1
            continue
        seen.add(key)
        texts.append(f"{USER}{q}{ASSISTANT}{a}{EOT}")
    stats["items"] = len(texts)
    return texts


def build_dialog(path, stats):
    data = json.loads(path.read_text(encoding="utf-8"))
    texts = []
    for conv in data:
        turns = conv.get("conversation") or []
        pieces = []
        last_role = None
        for turn in turns:
            role = (turn.get("role") or "").strip().lower()
            content = clean_line(str(turn.get("content", "")))
            if role not in ("user", "assistant") or not content:
                stats["skipped_turns"] += 1
                continue
            if role == last_role:
                # merge consecutive same-role turns to keep strict alternation
                pieces[-1] += " " + content
                continue
            pieces.append((USER if role == "user" else ASSISTANT) + content)
            last_role = role
        if not pieces or not any(p.startswith(USER) for p in pieces):
            stats["skipped_empty"] += 1
            continue
        if not any(p.startswith(ASSISTANT) for p in pieces):
            stats["skipped_empty"] += 1
            continue
        texts.append("".join(pieces) + EOT)
    stats["items"] = len(texts)
    return texts


def build_friends(path, stats):
    rows = list(csv.reader(path.open(encoding="utf-8", newline="")))
    if rows and [c.lower() for c in rows[0]] == ["text", "label"]:
        rows = rows[1:]
    seen = set()
    texts = []
    for row in rows:
        if not row:
            continue
        text = clean_line(row[0])
        if len(text) < 8:
            stats["skipped_short"] += 1
            continue
        if ASSISTANT_NAMES.search(text):
            stats["skipped_identity"] += 1
            continue
        key = text.lower()
        if key in seen:
            stats["skipped_dup"] += 1
            continue
        seen.add(key)
        texts.append(text + EOT)
    stats["items"] = len(texts)
    return texts


def tokenize(texts, tok, stats, max_tokens):
    eot = tok.token_to_id(EOT)
    assert eot is not None
    chunks = []
    n = 0
    t0 = time.time()
    batch = 256
    for i in range(0, len(texts), batch):
        encs = tok.encode_batch(texts[i:i + batch], add_special_tokens=False)
        for enc in encs:
            ids = np.asarray(enc.ids, dtype=np.uint16)
            chunks.append(ids)
            chunks.append(np.array([eot], dtype=np.uint16))
            n += len(ids) + 1
        if n >= max_tokens:
            break
    arr = np.concatenate(chunks) if chunks else np.empty(0, dtype=np.uint16)
    arr = arr[:max_tokens]
    stats["tokens"] = int(len(arr))
    stats["seconds"] = round(time.time() - t0, 1)
    if len(arr) and int(arr.max()) > MAX_TOKEN_ID:
        raise SystemExit("token id does not fit in uint16")
    return arr


def inject_identity(stream, identity_ids, every):
    if every <= 0 or identity_ids.size == 0:
        return stream
    n_ident = max(1, len(stream) // every)
    out = np.empty(len(stream) + n_ident * identity_ids.size, dtype=np.uint16)
    pos = 0
    since = 0
    for chunk in np.array_split(stream, max(1, len(stream) // every)):
        out[pos:pos + len(chunk)] = chunk
        pos += len(chunk)
        since += len(chunk)
        while since >= every:
            out[pos:pos + identity_ids.size] = identity_ids
            pos += identity_ids.size
            since -= every
    return out[:pos]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src-dir", default=str(BASE / "dowlands dataset"))
    ap.add_argument("--out-dir", default=str(BASE / "data_v3"))
    ap.add_argument("--tokenizer", default=str(BASE / "tokenizer" / "tokenizer.json"))
    ap.add_argument("--val-tokens", type=int, default=1_000_000)
    ap.add_argument("--identity-every", type=int, default=1_000_000)
    ap.add_argument("--no-identity", action="store_true")
    ap.add_argument("--max-tokens", type=int, default=0, help="cap per source (0 = no cap)")
    ap.add_argument("--preview", type=int, default=200, help="examples per source in preview.txt")
    ap.add_argument("--exclude", default="", help="comma-separated sources to skip (qa,dialog,friends)")
    args = ap.parse_args()

    excluded = {s.strip() for s in args.exclude.split(",") if s.strip()}

    src = Path(args.src_dir)
    out = Path(args.out_dir)
    parts_dir = out / "parts"
    text_dir = out / "text"
    parts_dir.mkdir(parents=True, exist_ok=True)
    text_dir.mkdir(parents=True, exist_ok=True)

    tok = Tokenizer.from_file(args.tokenizer)
    cap = args.max_tokens if args.max_tokens > 0 else 1 << 62

    sources = [
        ("qa", src / "dataset.json", build_qa),
        ("dialog", src / "english_conversation_data.json", build_dialog),
        ("friends", src / "friends_cleaned.csv", build_friends),
    ]

    meta = {"tokenizer": args.tokenizer, "sources": {}, "settings": {
        "val_tokens": args.val_tokens,
        "identity_every": 0 if args.no_identity else args.identity_every,
        "max_tokens_per_source": args.max_tokens,
    }}
    arrays = {}
    preview_lines = []
    for name, path, builder in sources:
        if name in excluded:
            print(f"[prep] SKIP {name}: excluded", flush=True)
            continue
        if not path.exists():
            print(f"[prep] SKIP {name}: {path} not found", flush=True)
            continue
        stats = {"skipped_short": 0, "skipped_dup": 0, "skipped_turns": 0,
                 "skipped_empty": 0, "skipped_identity": 0}
        print(f"[prep] {name}: reading {path.name}", flush=True)
        texts = builder(path, stats)
        arr = tokenize(texts, tok, stats, cap)
        np.save(parts_dir / f"{name}.npy", arr)
        arrays[name] = arr
        stats["file"] = path.name
        stats["examples"] = len(texts)
        meta["sources"][name] = stats
        print(f"[prep] {name}: {len(texts):,} examples -> {len(arr):,} tokens "
              f"({stats['seconds']}s) skipped={stats}", flush=True)
        for line in texts[:args.preview]:
            preview_lines.append(f"### {name}\n{line}\n")

    if not arrays:
        raise SystemExit("no sources found")

    # Round-robin merge so every chunk of the stream contains all sources.
    order = []
    chunk = 1_000_000
    cursors = {name: 0 for name in arrays}
    while any(cursors[name] < len(arrays[name]) for name in arrays):
        for name in arrays:
            c = cursors[name]
            end = min(c + chunk, len(arrays[name]))
            if c < end:
                order.append((name, c, end))
            cursors[name] = end

    total = sum(e - s for _, s, e in order)
    stream = np.empty(total, dtype=np.uint16)
    pos = 0
    for name, s, e in order:
        seg = arrays[name][s:e]
        stream[pos:pos + len(seg)] = seg
        pos += len(seg)

    if not args.no_identity:
        identity_ids = []
        from identity_data import chat_texts
        eot = tok.token_to_id(EOT)
        for text in chat_texts():
            identity_ids.append(np.asarray(tok.encode(text, add_special_tokens=False).ids,
                                           dtype=np.uint16))
            identity_ids.append(np.array([eot], dtype=np.uint16))
        identity_ids = np.concatenate(identity_ids)
        stream = inject_identity(stream, identity_ids, args.identity_every)
        meta["identity_block_tokens"] = int(len(identity_ids))

    n_val = min(args.val_tokens, max(1, len(stream) // 50))
    train, val = stream[:-n_val], stream[-n_val:]
    np.save(out / "train_ids.npy", train)
    np.save(out / "val_ids.npy", val)

    meta["train_tokens"] = int(len(train))
    meta["val_tokens"] = int(len(val))
    meta["total_tokens"] = int(len(stream))
    (out / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    (text_dir / "preview.txt").write_text("\n".join(preview_lines), encoding="utf-8")

    print(f"[prep] DONE total={len(stream):,} train={len(train):,} val={len(val):,} -> {out}", flush=True)
    for name, st in meta["sources"].items():
        print(f"  {name:8s} {st['tokens']:>10,} tokens  {st['examples']:>6,} examples", flush=True)


if __name__ == "__main__":
    main()
