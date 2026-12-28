"""Smoke test: a tiny run with every indicator on every log. Checks values are finite,
prints per-indicator cost, and compares CPU vs MPS step time.

    uv run python -m grokking_indicators.smoke
"""

from __future__ import annotations

import json
import math
import shutil
import tempfile
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from .config import RunConfig
from .data import make_dataset
from .model import Transformer
from .train import train


def _bench(device: str, steps=200) -> float:
    cfg = RunConfig(device=device)
    (x, y), _ = make_dataset(cfg.task, cfg.p, cfg.frac_train, 0)
    x, y = x.to(device), y.to(device)
    m = Transformer(cfg).to(device)
    opt = torch.optim.AdamW(m.parameters(), lr=1e-3, weight_decay=1.0)
    for i in range(steps + 10):
        if i == 10:
            if device == "mps":
                torch.mps.synchronize()
            t0 = time.perf_counter()
        loss = F.cross_entropy(m(x), y)
        opt.zero_grad()
        loss.backward()
        opt.step()
    if device == "mps":
        torch.mps.synchronize()
    return (time.perf_counter() - t0) / steps * 1e3


def main():
    tmp = Path(tempfile.mkdtemp())
    try:
        cfg = RunConfig(
            p=23, steps=300, log_every=50, indicator_every={},
            llc_burnin=10, llc_draws=20, stop_after_grok_steps=None,
        )
        run_dir = train(cfg, tmp)
        recs = [json.loads(l) for l in (run_dir / "metrics.jsonl").read_text().splitlines()]
        bad = [
            (r["step"], k) for r in recs for k, v in r.items()
            if isinstance(v, float) and not math.isfinite(v)
        ]
        print(f"{len(recs)} logs, keys: {sorted(k for k in recs[-1] if not k.startswith(('erank/', '_time')))}")
        print("non-finite values:", bad or "none")
        last = recs[-1]
        print("indicator cost per call (s):")
        for k, v in sorted(last.items()):
            if k.startswith("_time/"):
                print(f"  {k[6:]:<18} {v:.3f}")
        print("final:", {k: round(last[k], 4) for k in ("train_acc", "test_acc", "weight_norm", "erank_mean", "erank_H_mean",
                                                         "ildr", "head_cos_sim", "commutator_defect", "llc")})
    finally:
        shutil.rmtree(tmp)

    print("\nstep time, default p=113 model, full batch:")
    print(f"  cpu: {_bench('cpu'):.2f} ms/step")
    if torch.backends.mps.is_available():
        print(f"  mps: {_bench('mps'):.2f} ms/step")


if __name__ == "__main__":
    main()
