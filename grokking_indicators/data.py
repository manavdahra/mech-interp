"""Modular-arithmetic datasets. Input tokens: [a, b, '='], target: (a op b) mod p."""

from __future__ import annotations

import torch

TASKS = ("add", "sub", "mul", "div")


def make_dataset(task: str, p: int, frac_train: float, seed: int):
    if task not in TASKS:
        raise ValueError(f"unknown task {task!r}; choose from {TASKS}")
    a, b = torch.meshgrid(torch.arange(p), torch.arange(p), indexing="ij")
    a, b = a.flatten(), b.flatten()
    if task == "add":
        c = (a + b) % p
    elif task == "sub":
        c = (a - b) % p
    elif task == "mul":
        c = (a * b) % p
    else:  # div: a * b^{-1}, b != 0 (p must be prime)
        keep = b != 0
        a, b = a[keep], b[keep]
        inv = torch.tensor([pow(int(x), -1, p) for x in b])
        c = (a * inv) % p

    eq = torch.full_like(a, p)  # '=' token id is p
    x = torch.stack([a, b, eq], dim=1)

    g = torch.Generator().manual_seed(seed)
    perm = torch.randperm(len(x), generator=g)
    n_train = int(frac_train * len(x))
    tr, te = perm[:n_train], perm[n_train:]
    return (x[tr], c[tr]), (x[te], c[te])
