#!/usr/bin/env python3
"""WAMler v2 model — a small LLaMA-style causal transformer (~0.5B params).

The architecture is deliberately identical in *semantics* to HuggingFace
LlamaForCausalLM (RMSNorm, RoPE applied with rotate_half, SwiGLU MLP,
no biases, pre-norm residual blocks).  That makes the model directly
exportable to GGUF through llama.cpp's ``convert_hf_to_gguf.py`` and
loadable in LM Studio / llama.cpp.

Pure PyTorch, no external model dependencies.
"""
import json
import math
import os

import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Model config
# ---------------------------------------------------------------------------
class WamlConfig:
    def __init__(self, vocab_size=16386, n_layer=28, n_head=16, n_embd=1024,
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

    @property
    def head_dim(self):
        return self.n_embd // self.n_head


def build_default_config(vocab_size: int) -> WamlConfig:
    """~0.5B parameters, tuned for a single RTX 3060 (12 GB)."""
    return WamlConfig(
        vocab_size=vocab_size,
        n_layer=28,
        n_head=16,
        n_embd=1024,          # head_dim = 64
        n_intermediate=4096,
        max_seq_len=1024,
        rope_theta=10000.0,
        tie_weights=False,
    )


def param_count(m):
    return sum(p.numel() for p in m.parameters())


# ---------------------------------------------------------------------------
# RoPE (HuggingFace Llama convention: rotate_half)
# ---------------------------------------------------------------------------
def precompute_rope(dim, max_seq_len, theta=10000.0, device="cpu", dtype=torch.float32):
    inv_freq = 1.0 / (theta ** (torch.arange(0, dim, 2, device=device, dtype=torch.float32) / dim))
    t = torch.arange(max_seq_len, device=device, dtype=torch.float32)
    freqs = torch.outer(t, inv_freq)          # (T, dim/2)
    emb = torch.cat((freqs, freqs), dim=-1)   # (T, dim)
    return emb.cos().to(dtype), emb.sin().to(dtype)


def rotate_half(x):
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2:]
    return torch.cat((-x2, x1), dim=-1)


def apply_rope(q, k, cos, sin):
    """q, k: (B, H, T, D); cos, sin: (T, D)."""
    T = q.shape[-2]
    cos = cos[:T].unsqueeze(0).unsqueeze(0)
    sin = sin[:T].unsqueeze(0).unsqueeze(0)
    q_out = (q * cos) + (rotate_half(q) * sin)
    k_out = (k * cos) + (rotate_half(k) * sin)
    return q_out, k_out


# ---------------------------------------------------------------------------
# RMSNorm
# ---------------------------------------------------------------------------
class RMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-5):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x):
        rms = x.to(torch.float32).pow(2).mean(-1, keepdim=True).sqrt() + self.eps
        return (x / rms.to(x.dtype)) * self.weight


# ---------------------------------------------------------------------------
# SwiGLU feed-forward
# ---------------------------------------------------------------------------
class MLP(nn.Module):
    def __init__(self, cfg: WamlConfig):
        super().__init__()
        self.gate_proj = nn.Linear(cfg.n_embd, cfg.n_intermediate, bias=False)
        self.up_proj = nn.Linear(cfg.n_embd, cfg.n_intermediate, bias=False)
        self.down_proj = nn.Linear(cfg.n_intermediate, cfg.n_embd, bias=False)

    def forward(self, x):
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


# ---------------------------------------------------------------------------
# Causal self-attention (full MHA; GGUF-compatible)
# ---------------------------------------------------------------------------
class CausalSelfAttention(nn.Module):
    def __init__(self, cfg: WamlConfig):
        super().__init__()
        self.n_head = cfg.n_head
        self.head_dim = cfg.head_dim
        self.q_proj = nn.Linear(cfg.n_embd, cfg.n_head * self.head_dim, bias=False)
        self.k_proj = nn.Linear(cfg.n_embd, cfg.n_head * self.head_dim, bias=False)
        self.v_proj = nn.Linear(cfg.n_embd, cfg.n_head * self.head_dim, bias=False)
        self.o_proj = nn.Linear(cfg.n_head * self.head_dim, cfg.n_embd, bias=False)

    def forward(self, x, cos, sin):
        B, T, C = x.shape
        q = self.q_proj(x).view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        q, k = apply_rope(q, k, cos, sin)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        return self.o_proj(y)


# ---------------------------------------------------------------------------
# Transformer block
# ---------------------------------------------------------------------------
class Block(nn.Module):
    def __init__(self, cfg: WamlConfig):
        super().__init__()
        self.input_layernorm = RMSNorm(cfg.n_embd)
        self.self_attn = CausalSelfAttention(cfg)
        self.post_attention_layernorm = RMSNorm(cfg.n_embd)
        self.mlp = MLP(cfg)

    def forward(self, x, cos, sin):
        x = x + self.self_attn(self.input_layernorm(x), cos, sin)
        x = x + self.mlp(self.post_attention_layernorm(x))
        return x


# ---------------------------------------------------------------------------
# WAMler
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

        cos, sin = precompute_rope(cfg.head_dim, cfg.max_seq_len, cfg.rope_theta)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)
        self.grad_checkpointing = False
        self.apply(self._init_weights)

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, idx, targets=None):
        B, T = idx.shape
        x = self.tok_emb(idx)
        ckpt = self.grad_checkpointing and self.training and torch.is_grad_enabled()
        for block in self.blocks:
            if ckpt:
                x = torch.utils.checkpoint.checkpoint(
                    block, x, self.rope_cos, self.rope_sin, use_reentrant=False
                )
            else:
                x = block(x, self.rope_cos, self.rope_sin)
        x = self.norm(x)
        logits = self.lm_head(x)
        loss = None
        if targets is not None:
            loss = F.cross_entropy(
                logits.view(-1, logits.size(-1)), targets.view(-1), ignore_index=-1
            )
        return logits, loss

    @torch.no_grad()
    def generate(self, token_ids, max_new_tokens, stop_ids=(), temperature=0.8,
                 top_k=50, top_p=0.95, repetition_penalty=1.1):
        """Simple sampling loop (used for quick eval samples)."""
        device = next(self.parameters()).device
        ids = torch.tensor(list(token_ids), dtype=torch.long, device=device)[None, ...]
        eos = set(stop_ids)
        for _ in range(max_new_tokens):
            ctx = ids[:, -self.cfg.max_seq_len:]
            logits, _ = self(ctx)
            logits = logits[0, -1, :].float()

            if repetition_penalty != 1.0:
                for t in set(ids[0].tolist()):
                    if logits[t] > 0:
                        logits[t] /= repetition_penalty
                    else:
                        logits[t] *= repetition_penalty

            logits = logits / max(temperature, 1e-5)
            if top_k > 0:
                v, _ = torch.topk(logits, min(top_k, logits.numel()))
                logits[logits < v[-1]] = -float("inf")
            if top_p < 1.0:
                sorted_logits, sorted_idx = torch.sort(logits, descending=True)
                probs = torch.softmax(sorted_logits, dim=-1)
                cum = torch.cumsum(probs, dim=-1)
                mask = cum - probs > top_p
                sorted_logits[mask] = -float("inf")
                logits = torch.full_like(logits, -float("inf")).scatter(0, sorted_idx, sorted_logits)

            probs = torch.softmax(logits, dim=-1)
            nxt = torch.multinomial(probs, num_samples=1)
            ids = torch.cat([ids, nxt[None, :]], dim=1)
            if int(nxt) in eos:
                break
        return ids[0].tolist()


# ---------------------------------------------------------------------------
# Config helpers
# ---------------------------------------------------------------------------
def dump_config(cfg: WamlConfig, path):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w") as f:
        json.dump(vars(cfg), f, indent=2)


def load_config(path) -> WamlConfig:
    with open(path) as f:
        c = json.load(f)
    return WamlConfig(**c)


if __name__ == "__main__":
    cfg = build_default_config(16386)
    m = WAMler(cfg)
    print(f"[wamler-v2] total params = {param_count(m):,} ({param_count(m)/1e9:.3f}B)")
    print(f"[wamler-v2] layers={cfg.n_layer} heads={cfg.n_head} embd={cfg.n_embd} "
          f"ffn={cfg.n_intermediate} seq={cfg.max_seq_len}")
