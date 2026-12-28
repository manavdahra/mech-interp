"""LLC hyperparameter calibration (Lau et al. 2024, App. H; Timaeus sampling guide).

Trains the default config up to each of a few steps (or loads checkpoints), then runs the
LLC estimator over a grid of eps x gamma x nbeta. Pick the setting where, at every checkpoint:
  - no divergence (llc_diverged == 0, no NaN)
  - flat trace after burn-in: |llc_drift| small relative to llc
  - chains agree: llc_chain_std small relative to llc
  - llc roughly stable when eps changes by 3x (too small eps under-estimates, too large over-estimates)
  - llc clearly differs from an nbeta-near-0 control
Then freeze those values in RunConfig.

    uv run python -m grokking_indicators.llc_calibrate --steps 1000 5000 9000
"""

from __future__ import annotations

import argparse
import itertools
import math
from dataclasses import replace

import torch
import torch.nn.functional as F

from . import indicators as ind
from .config import RunConfig
from .data import make_dataset
from .model import Transformer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, nargs="+", default=[1000, 5000, 9000],
                    help="checkpoints to calibrate at (memorised, mid-plateau, post-grok for the default config)")
    ap.add_argument("--eps", type=float, nargs="+", default=[1e-5, 3e-5, 1e-4])
    ap.add_argument("--gamma", type=float, nargs="+", default=[10, 100, 1000])
    ap.add_argument("--nbeta_scale", type=float, nargs="+", default=[0.1, 1.0],
                    help="multiples of the default n/log n")
    a = ap.parse_args()

    cfg = RunConfig()
    dev = torch.device(cfg.device)
    torch.manual_seed(cfg.seed)
    (xtr, ytr), (xte, yte) = make_dataset(cfg.task, cfg.p, cfg.frac_train, cfg.seed)
    xtr, ytr, xte, yte = (t.to(dev) for t in (xtr, ytr, xte, yte))
    model = Transformer(cfg).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay, betas=cfg.betas)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / max(cfg.warmup_steps, 1)))
    n = len(xtr)
    default_nbeta = n / math.log(n)

    step = 0
    print(f"{'step':>6} {'eps':>8} {'gamma':>7} {'nbeta':>8} {'llc':>10} {'chain_std':>10} {'drift':>10} {'div':>4}")
    for target in sorted(a.steps):
        while step < target:
            loss = F.cross_entropy(model(xtr), ytr)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            step += 1
        for eps, gamma, nbs in itertools.product(a.eps, a.gamma, a.nbeta_scale):
            c = replace(cfg, llc_eps=eps, llc_gamma=gamma, llc_nbeta=default_nbeta * nbs)
            ctx = ind.Ctx(model, c, xtr, ytr, xte, yte, torch.Generator().manual_seed(0))
            r = ind.llc(ctx)
            print(f"{step:>6} {eps:>8.0e} {gamma:>7g} {c.llc_nbeta:>8.1f} {r['llc']:>10.2f} "
                  f"{r.get('llc_chain_std', float('nan')):>10.2f} {r.get('llc_drift', float('nan')):>10.2f} "
                  f"{int(r['llc_diverged']):>4}", flush=True)


if __name__ == "__main__":
    main()
