"""Small decoder-only transformer with an optional activation cache.

Kept deliberately minimal (no dropout, optional LayerNorm) so it matches the
standard grokking setups (Nanda et al. 2023; Liu et al. 2022) and so that
indicator code can read attention patterns and the final residual directly.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import RunConfig


class Block(nn.Module):
    def __init__(self, d: int, h: int, d_mlp: int, ln: bool):
        super().__init__()
        self.h = h
        self.ln1 = nn.LayerNorm(d) if ln else nn.Identity()
        self.ln2 = nn.LayerNorm(d) if ln else nn.Identity()
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.o = nn.Linear(d, d, bias=False)
        self.mlp_in = nn.Linear(d, d_mlp)
        self.mlp_out = nn.Linear(d_mlp, d)

    def forward(self, x, cache: dict | None = None, i: int = 0):
        B, T, D = x.shape
        dh = D // self.h
        q, k, v = self.qkv(self.ln1(x)).split(D, dim=-1)
        q, k, v = (t.view(B, T, self.h, dh).transpose(1, 2) for t in (q, k, v))
        scores = (q @ k.transpose(-1, -2)) / math.sqrt(dh)
        mask = torch.ones(T, T, dtype=torch.bool, device=x.device).tril()
        att = scores.masked_fill(~mask, float("-inf")).softmax(-1)
        if cache is not None:
            cache[f"attn{i}"] = att  # [B, H, T, T]
        x = x + self.o((att @ v).transpose(1, 2).reshape(B, T, D))
        x = x + self.mlp_out(F.relu(self.mlp_in(self.ln2(x))))
        return x


class Transformer(nn.Module):
    def __init__(self, cfg: RunConfig):
        super().__init__()
        vocab = cfg.p + 1  # residues + '='
        self.embed = nn.Embedding(vocab, cfg.d_model)
        self.pos = nn.Parameter(torch.zeros(3, cfg.d_model))
        self.blocks = nn.ModuleList(
            Block(cfg.d_model, cfg.n_heads, cfg.d_mlp, cfg.layernorm) for _ in range(cfg.n_layers)
        )
        self.ln_f = nn.LayerNorm(cfg.d_model) if cfg.layernorm else nn.Identity()
        self.unembed = nn.Linear(cfg.d_model, cfg.p, bias=False)
        self._init(cfg.init_scale, cfg.d_model)

    @torch.no_grad()
    def _init(self, scale: float, d: int):
        for name, p in self.named_parameters():
            if "ln" in name:
                continue  # leave LayerNorm at (1, 0)
            if p.dim() >= 2 or name == "pos":
                fan_in = d if (name.startswith("embed") or name == "pos") else p.shape[-1]
                p.normal_(0.0, scale / math.sqrt(fan_in))
            else:
                p.zero_()

    def forward(self, x, cache: dict | None = None):
        h = self.embed(x) + self.pos[: x.shape[1]]
        for i, blk in enumerate(self.blocks):
            h = blk(h, cache, i)
        h = self.ln_f(h)
        if cache is not None:
            cache["resid_final"] = h[:, -1]  # penultimate representation at '='
        return self.unembed(h[:, -1])  # logits at the '=' position, [B, p]
