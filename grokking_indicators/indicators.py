"""Early-warning indicators, behind a common interface.

Each indicator is `fn(ctx) -> dict[str, float]`. Indicators must NOT mutate the
model or consume the training RNG (they use `ctx.gen`, a dedicated CPU
generator), so turning indicators on/off never changes the training trajectory.

FAITHFULNESS (checked 2026-12-13 against each paper and, where released, its code;
remaining deviations are listed in each docstring and in README.md):

| name              | source (reference code)                                  | expected direction |
|-------------------|----------------------------------------------------------|--------------------|
| weight_norm       | Liu et al. 2022 (Omnigrok); Nanda et al. 2023            | falls              |
| effective_rank    | Yunis et al. 2024, arXiv 2408.11804, Eq. 1               | falls              |
| ildr              | Golwala 2026, arXiv 2604.20923 (github.com/shreelg/ILDR) | rises              |
| head_similarity   | Verma 2026, arXiv 2605.20441 (lucky-verma/grokking-diagnostics) | regime-dependent |
| commutator_defect | Xu 2026, arXiv 2602.16967 (skydancerosel/dyck_scan)      | rises              |
| llc               | Lau et al. 2024, arXiv 2308.12108, Eqs. 12-13            | falls              |
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Callable

import torch
import torch.nn.functional as F
from torch.func import functional_call

from .config import RunConfig


@dataclass
class Ctx:
    model: torch.nn.Module
    cfg: RunConfig
    x_train: torch.Tensor
    y_train: torch.Tensor
    x_test: torch.Tensor
    y_test: torch.Tensor
    gen: torch.Generator  # CPU generator reserved for indicators


# ---------------------------------------------------------------- helpers

def _params(model) -> dict[str, torch.Tensor]:
    return {k: v.detach().clone() for k, v in model.named_parameters()}


def _loss(model, params, x, y):
    return F.cross_entropy(functional_call(model, params, (x,)), y)


def _grad(model, params, x, y):
    p = {k: v.detach().requires_grad_(True) for k, v in params.items()}
    loss = _loss(model, p, x, y)
    g = torch.autograd.grad(loss, list(p.values()))
    return dict(zip(p.keys(), g)), loss.item()


def _norm(d: dict[str, torch.Tensor]) -> float:
    return math.sqrt(sum(float((v.float() ** 2).sum()) for v in d.values()))


def _randidx(n: int, k: int, gen: torch.Generator, device) -> torch.Tensor:
    return torch.randperm(n, generator=gen)[: min(k, n)].to(device)


# ---------------------------------------------------------------- indicators

@torch.no_grad()
def weight_norm(ctx: Ctx) -> dict[str, float]:
    return {"weight_norm": _norm(dict(ctx.model.named_parameters()))}


BLOCK_WEIGHTS = ("qkv", "o.weight", "mlp_in", "mlp_out")  # matrices Yunis et al. analyse


@torch.no_grad()
def effective_rank(ctx: Ctx) -> dict[str, float]:
    """Effective rank of each 2-D weight from s_i / sum_j s_j (L1-normalised singular values).

    Yunis et al. (Eq. 1) define EffRank as the ENTROPY H = -sum p log p, reported per
    matrix (with QKV kept as one matrix, as here). We log both H (`erank_H/*`, paper) and
    Roy & Vetterli's exp(H) (`erank/*`). Aggregates average over the attention and MLP
    matrices only: the paper doesn't specify embeddings, and it reports per-matrix values
    with no aggregate, so treat `erank_*mean` as our addition.
    """
    out, H_block, e_block = {}, [], []
    for name, w in ctx.model.named_parameters():
        if w.dim() != 2:
            continue
        s = torch.linalg.svdvals(w.detach().float().cpu())
        pr = s / s.sum().clamp_min(1e-12)
        H = float(-(pr * pr.clamp_min(1e-12).log()).sum())
        out[f"erank_H/{name}"] = H
        out[f"erank/{name}"] = math.exp(H)
        if any(k in name for k in BLOCK_WEIGHTS):
            H_block.append(H)
            e_block.append(math.exp(H))
    out["erank_H_mean"] = sum(H_block) / len(H_block)
    out["erank_mean"] = sum(e_block) / len(e_block)
    return out


@torch.no_grad()
def ildr(ctx: Ctx) -> dict[str, float]:
    """ILDR as in the reference code (shreelg/ILDR, compute_ildr_full):

    - representation: final-layer output at the '=' position (pre-unembed)
    - data: HELD-OUT set, random subsample of <= 1500 rows per call
    - classes: true output labels; classes with < 2 sampled rows are skipped
    - intra = class-UNweighted mean over classes of mean squared distance to the centroid
    - inter = mean over unordered centroid pairs of squared distance
    - ILDR  = inter / (intra + 1e-8)
    The paper's detector (rises > 2.5x its value at step 3000) is in analysis.py.
    """
    idx = _randidx(len(ctx.x_test), 1500, ctx.gen, ctx.x_test.device)
    cache: dict = {}
    ctx.model(ctx.x_test[idx], cache)
    h, y = cache["resid_final"].float(), ctx.y_test[idx]
    mus, intra = [], []
    for c in torch.unique(y):
        hc = h[y == c]
        if len(hc) < 2:
            continue
        mu = hc.mean(0)
        mus.append(mu)
        intra.append(((hc - mu) ** 2).sum(-1).mean())
    if len(mus) < 2:
        return {"ildr": 1.0}
    M = torch.stack(mus)
    d2 = torch.cdist(M, M).pow(2)
    k = len(mus)
    inter = float(d2.sum() / (k * (k - 1)))  # mean over unordered pairs (symmetric, zero diag)
    return {"ildr": inter / (float(torch.stack(intra).mean()) + 1e-8)}


@torch.no_grad()
def head_similarity(ctx: Ctx) -> dict[str, float]:
    """As in the reference code (grokking_diag/metrics.py), per layer:

    - s̄: flatten each head's attention over (batch, ALL query rows, keys), giving a
      B*T*T vector; take the cosine between heads; average the off-diagonal entries
    - σ_H: entropy per (example, head, query row) in nats, averaged over batch and rows,
      then the POPULATION std across heads
    Both are then averaged over layers. Deviation: the paper doesn't say which batch it
    uses; we use a random 1024-row subsample of the training set.
    """
    cache: dict = {}
    idx = _randidx(len(ctx.x_train), 1024, ctx.gen, ctx.x_train.device)
    ctx.model(ctx.x_train[idx], cache)
    sims, ent_stds = [], []
    for i in range(ctx.cfg.n_layers):
        att = cache[f"attn{i}"]  # [B, H, T, T]
        H = att.shape[1]
        flat = F.normalize(att.transpose(0, 1).reshape(H, -1), dim=-1)
        cos = flat @ flat.T
        sims.append(float((cos.sum() - cos.diagonal().sum()) / (H * (H - 1))) if H > 1 else 1.0)
        ent = -(att * (att + 1e-12).log()).sum(-1).mean(dim=(0, 2))  # [H]
        ent_stds.append(float(ent.std(unbiased=False)))
    return {
        "head_cos_sim": sum(sims) / len(sims),
        "head_entropy_std": sum(ent_stds) / len(ent_stds),
    }


def _one_defect(ctx: Ctx) -> float:
    m, cfg, x, y = ctx.model, ctx.cfg, ctx.x_train, ctx.y_train
    bs = min(cfg.commutator_batch, len(x))
    ia = torch.randint(len(x), (bs,), generator=ctx.gen).to(x.device)  # with replacement,
    ib = torch.randint(len(x), (bs,), generator=ctx.gen).to(x.device)  # as in reference code
    A, B = (x[ia], y[ia]), (x[ib], y[ib])

    theta = _params(m)
    gA, _ = _grad(m, theta, *A)
    gB, _ = _grad(m, theta, *B)
    nA, nB = _norm(gA), _norm(gB)
    eta = cfg.commutator_lr
    if nA > 0 and nB > 0 and min(eta * nA, eta * nB) < 1e-6:  # reference adaptive-eta rule
        eta = min(1e-6 / min(nA, nB), 1.0)
    thA = {n: theta[n] - eta * gA[n] for n in theta}
    thB = {n: theta[n] - eta * gB[n] for n in theta}
    gB_A, _ = _grad(m, thA, *B)
    gA_B, _ = _grad(m, thB, *A)
    # theta_AB - theta_BA = eta * [(gB - gB_A) + (gA_B - gA)], computed from the gradients
    # directly. This is algebraically identical to the reference, but subtracting the two
    # parameter vectors in float32 cancels catastrophically (we saw exact zeros).
    diff = eta * _norm({n: (gB[n] - gB_A[n]) + (gA_B[n] - gA[n]) for n in theta})
    return diff / ((eta * nA) * (eta * nB) + 1e-12)


def commutator_defect(ctx: Ctx) -> dict[str, float]:
    """Scale-normalised commutator defect, Xu 2026 (Def. 2, Eqs. 2-4; skydancerosel/dyck_scan):

        theta_AB = theta - eta g_A(theta) - eta g_B(theta - eta g_A(theta))   (BA symmetric)
        D = ||theta_AB - theta_BA|| / (||eta g_A|| * ||eta g_B||)

    Matches the reference: plain SGD probe steps, eta = 1e-3, all parameters, A and B
    sampled with replacement, adaptive eta when the step is < 1e-6, and the median over K
    independent (A, B) pairs (K = 5 in the paper, 9 in the code). The paper's onset rule
    (median > 10x the median of the first 3 measurements AND > 20) is in analysis.py.
    Deviation: the reference uses the training batch size for A and B (50 to 256); we use
    `commutator_batch` because our default training is full-batch.
    """
    vals = sorted(_one_defect(ctx) for _ in range(ctx.cfg.commutator_k))
    q = lambda f: vals[min(int(f * len(vals)), len(vals) - 1)]
    return {"commutator_defect": q(0.5), "commutator_q25": q(0.25), "commutator_q75": q(0.75)}


def llc(ctx: Ctx) -> dict[str, float]:
    """Local learning coefficient via localised SGLD (Lau et al. 2024):

        llc = n*beta * (E_{w ~ posterior near w*}[L_n(w)] - L_n(w*)),  beta = 1/log n

    SGLD step: w <- w - eps/2 * (n*beta * grad L_batch(w) + gamma * (w - w*)) + N(0, eps)

    Matches Lau et al. (Eqs. 12-13): beta* = 1/log n, L_n(w*) on the FULL training set,
    E[L_n] estimated from SGLD minibatch losses with burn-in discarded, mean (not sum)
    loss. Note devinterp v2 differs in two ways: its init loss averages 32 minibatches,
    and its mean includes burn-in.

    CALIBRATE before trusting values (llc_calibrate.py): want no NaN, a flat loss trace
    after burn-in (`llc_drift` near 0), chains that agree (small `llc_chain_std`), and
    values roughly stable across eps.
    """
    m, cfg, x, y = ctx.model, ctx.cfg, ctx.x_train, ctx.y_train
    n = len(x)
    nbeta = cfg.llc_nbeta or n / math.log(n)
    w_star = _params(m)
    with torch.no_grad():
        init_loss = _loss(m, w_star, x, y).item()

    chain_means, drifts = [], []
    for _ in range(cfg.llc_chains):
        w = {k: v.clone() for k, v in w_star.items()}
        draws = []
        for t in range(cfg.llc_burnin + cfg.llc_draws):
            idx = _randidx(n, cfg.llc_batch, ctx.gen, x.device)
            g, loss = _grad(m, w, x[idx], y[idx])
            if not math.isfinite(loss):
                return {"llc": float("nan"), "llc_diverged": 1.0}
            with torch.no_grad():
                for k in w:
                    noise = torch.randn(w[k].shape, generator=ctx.gen).to(w[k].device)
                    w[k] = (
                        w[k]
                        - 0.5 * cfg.llc_eps * (nbeta * g[k] + cfg.llc_gamma * (w[k] - w_star[k]))
                        + math.sqrt(cfg.llc_eps) * noise
                    )
            if t >= cfg.llc_burnin:
                draws.append(loss)
        chain_means.append(sum(draws) / len(draws))
        h = len(draws) // 2
        # trace still rising after burn-in -> not equilibrated (raise steps/eps or gamma)
        drifts.append(nbeta * (sum(draws[h:]) / (len(draws) - h) - sum(draws[:h]) / max(h, 1)))

    vals = [nbeta * (cm - init_loss) for cm in chain_means]
    mean = sum(vals) / len(vals)
    std = math.sqrt(sum((v - mean) ** 2 for v in vals) / max(len(vals) - 1, 1))
    return {"llc": mean, "llc_chain_std": std, "llc_drift": sum(drifts) / len(drifts), "llc_diverged": 0.0}


# ---------------------------------------------------------------- registry

REGISTRY: dict[str, Callable[[Ctx], dict[str, float]]] = {
    "weight_norm": weight_norm,
    "effective_rank": effective_rank,
    "ildr": ildr,
    "head_similarity": head_similarity,
    "commutator_defect": commutator_defect,
    "llc": llc,
}


def compute(names: list[str], ctx: Ctx) -> dict[str, float]:
    """Run the named indicators; also records wall-clock cost (cheapness is part of the comparison)."""
    out: dict[str, float] = {}
    for name in names:
        t0 = time.perf_counter()
        out.update(REGISTRY[name](ctx))
        out[f"_time/{name}"] = time.perf_counter() - t0
    return out
