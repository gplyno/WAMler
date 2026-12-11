#!/usr/bin/env python3
"""WAMler v1 — a small causal LLaMA-style transformer (~180M params).

Hyperparameters are tuned for GPU training on a single RTX 3060 with
mixed precision. The model is (a) traintable in pure PyTorch, and
(b) convertible to GGUF via cpu-only llama.cpp convert script for LM Studio.
"""
import math
import os
import argparse
import time
import json

import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Model config
# ---------------------------------------------------------------------------
class WamlConfig:
    def __init__(self, vocab_size=8192, n_layer=12, n_head=12, n_embd=768,
                 n_intermediate=None, max_seq_len=1024, rope_theta=10000.0,
                 dropout=0.0, tie_weights=False):
        self.vocab_size = vocab_size
        self.n_layer = n_layer
        self.n_head = n_head
        self.n_embd = n_embd
        self.n_intermediate = n_intermediate or 4 * n_embd
        self.max_seq_len = max_seq_len
        self.rope_theta = rope_theta
        self.dropout = dropout
        self.tie_weights = tie_weights


def param_count(m):
    return sum(p.numel() for p in m.parameters())


# ---------------------------------------------------------------------------
# RoPE
# ---------------------------------------------------------------------------
def precompute_rope(dim, max_seq_len, theta=10000.0, device="cpu", dtype=torch.float32):
    inv_freq = 1.0 / (theta ** (torch.arange(0, dim, 2, dtype=dtype, device=device) / dim))
    t = torch.arange(max_seq_len, dtype=dtype, device=device)
    freqs = torch.outer(t, inv_freq)  # (T, dim/2)
    cos = torch.cos(freqs)
    sin = torch.sin(freqs)
    return cos, sin   # (T, dim/2)


def apply_rope(x, cos, sin):
    """x: (B, T, H, head_dim). Returns rotated x."""
    B, T, H, D = x.shape
    cos = cos[:T]   # (T, D/2)
    sin = sin[:T]
    x1 = x[..., 0::2]
    x2 = x[..., 1::2]
    cos = cos.unsqueeze(0).unsqueeze(2)  # (1,T,1,D/2)
    sin = sin.unsqueeze(0).unsqueeze(2)
    out1 = x1 * cos - x2 * sin
    out2 = x1 * sin + x2 * cos
    out = torch.stack([out1, out2], dim=-1).flatten(-2)
    return out.view(B, T, H, D)


# ---------------------------------------------------------------------------
# RMSNorm
# ---------------------------------------------------------------------------
class RMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-5):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x):
        rms = x.pow(2).mean(-1, keepdim=True).sqrt() + self.eps
        return x / rms * self.weight


# ---------------------------------------------------------------------------
# Feed-forward with SwiGLU
# ---------------------------------------------------------------------------
class MLP(nn.Module):
    def __init__(self, cfg: WamlConfig):
        super().__init__()
        self.gate_proj = nn.Linear(cfg.n_embd, cfg.n_intermediate, bias=False)
        self.up_proj = nn.Linear(cfg.n_embd, cfg.n_intermediate, bias=False)
        self.down_proj = nn.Linear(cfg.n_intermediate, cfg.n_embd, bias=False)

    def forward(self, x):
        gate = F.silu(self.gate_proj(x))
        up = self.up_proj(x)
        return self.down_proj(gate * up)


# ---------------------------------------------------------------------------
# Attention (GQA-ready but use full MHA for simplicity at this size)
# ---------------------------------------------------------------------------
class CausalSelfAttention(nn.Module):
    def __init__(self, cfg: WamlConfig):
        super().__init__()
        self.cfg = cfg
        self.n_head = cfg.n_head
        self.head_dim = cfg.n_embd // cfg.n_head
        self.qkv = nn.Linear(cfg.n_embd, 3 * cfg.n_embd, bias=False)
        self.proj = nn.Linear(cfg.n_embd, cfg.n_embd, bias=False)

    def forward(self, x, cos, sin):
        B, T, C = x.shape
        qkv = self.qkv(x)
        q, k, v = qkv.chunk(3, dim=-1)
        q = q.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)
        # flash/mem-efficient SDPA: never materializes the T×T attention matrix
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        return self.proj(y)


# ---------------------------------------------------------------------------
# Transformer block
# ---------------------------------------------------------------------------
class Block(nn.Module):
    def __init__(self, cfg: WamlConfig):
        super().__init__()
        self.norm1 = RMSNorm(cfg.n_embd)
        self.attn = CausalSelfAttention(cfg)
        self.norm2 = RMSNorm(cfg.n_embd)
        self.mlp = MLP(cfg)

    def forward(self, x, cos, sin):
        x = x + self.attn(self.norm1(x), cos, sin)
        x = x + self.mlp(self.norm2(x))
        return x


# ---------------------------------------------------------------------------
# WAMler model
# ---------------------------------------------------------------------------
class WAMler(nn.Module):
    def __init__(self, cfg: WamlConfig):
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.n_embd)
        self.blocks = nn.ModuleList([Block(cfg) for _ in range(cfg.n_layer)])
        self.norm = RMSNorm(cfg.n_embd)
        self.lm_head = nn.Linear(cfg.n_embd, cfg.vocab_size, bias=False)
        if cfg.tie_weights:
            self.lm_head.weight = self.tok_emb.weight
        cos, sin = precompute_rope(cfg.n_embd // cfg.n_head, cfg.max_seq_len, cfg.rope_theta)
        self.register_buffer("cos", cos, persistent=False)
        self.register_buffer("sin", sin, persistent=False)
        self.apply(self._init_weights)

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            std = 0.02
            if hasattr(module, "config_std"):
                std = module.config_std
            nn.init.normal_(module.weight, mean=0.0, std=std)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, idx, targets=None):
        B, T = idx.shape
        x = self.tok_emb(idx)
        for block in self.blocks:
            x = block(x, self.cos, self.sin)
        x = self.norm(x)
        logits = self.lm_head(x)
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1), ignore_index=-1)
        return logits, loss

    @torch.no_grad()
    def generate(self, token_ids, max_new_tokens, eos_stop=False):
        self.eval()
        ids = list(token_ids)
        for _ in range(max_new_tokens):
            ctx = torch.tensor(ids[-self.cfg.max_seq_len:], dtype=torch.long,
                               device=next(self.parameters()).device)[None, ...]
            logits, _ = self(ctx)
            next_logit = logits[0, -1, :]
            probs = F.softmax(next_logit, dim=-1)
            nx = torch.multinomial(probs, num_samples=1).item()
            ids.append(nx)
            if eos_stop and nx == 0:  # <|endoftext|>
                break
        self.train()
        return ids


def wamler_dump_config(cfg: WamlConfig, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(vars(cfg), f, indent=2)


def wamler_load_config(path) -> WamlConfig:
    with open(path) as f:
        c = json.load(f)
    return WamlConfig(**c)


def build_default_config(vocab_size: int) -> WamlConfig:
    """~180M-parameter config, tuned for a 3060."""
    return WamlConfig(
        vocab_size=vocab_size,
        n_layer=12,
        n_head=12,
        n_embd=768,       # 12*64 = 768 → head_dim=64
        n_intermediate=2048,  # SwiGLU: ~2.67×embd
        max_seq_len=1024,
        rope_theta=10000.0,
        tie_weights=False,
    )


if __name__ == "__main__":
    cfg = build_default_config(8192)
    m = WAMler(cfg)
    n = param_count(m)
    print(f"[wamler] total params = {n:,}")
    print(f"[wamler] config: layers={cfg.n_layer} heads={cfg.n_head} embd={cfg.n_embd} seq={cfg.max_seq_len}")
