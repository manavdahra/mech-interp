"""Grid sweep over the phase-diagram axes. Resumable: finished runs (DONE marker) are skipped.

Example (small first pass):
    uv run python -m grokking_indicators.sweep \
        --weight_decay 0.1 0.3 1.0 3.0 --init_scale 0.5 1 2 4 --frac_train 0.2 0.3 0.5 \
        --seeds 3 --workers 2
"""

from __future__ import annotations

import argparse
import itertools
from dataclasses import replace
from multiprocessing import Pool
from pathlib import Path

import torch

from .config import RunConfig
from .train import train


def _init_worker():
    torch.set_num_threads(1)  # many small single-threaded runs beat few multi-threaded ones


def _run(args):
    cfg, out = args
    try:
        train(cfg, out)
        return cfg.run_id, None
    except Exception as e:  # keep the sweep going; report at the end
        return cfg.run_id, repr(e)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="grokking_indicators/runs")
    ap.add_argument("--task", default="add")
    ap.add_argument("--weight_decay", type=float, nargs="+", default=[1.0])
    ap.add_argument("--init_scale", type=float, nargs="+", default=[1.0])
    ap.add_argument("--frac_train", type=float, nargs="+", default=[0.3])
    ap.add_argument("--lr", type=float, nargs="+", default=[1e-3])
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--steps", type=int, default=20_000)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--device", default="mps")
    ap.add_argument("--dry_run", action="store_true")
    a = ap.parse_args()

    out = Path(a.out)
    base = RunConfig(task=a.task, steps=a.steps, device=a.device)
    cfgs = [
        replace(base, weight_decay=wd, init_scale=is_, frac_train=fr, lr=lr, seed=s)
        for wd, is_, fr, lr, s in itertools.product(
            a.weight_decay, a.init_scale, a.frac_train, a.lr, range(a.seeds)
        )
    ]
    todo = [c for c in cfgs if not (out / c.run_id / "DONE").exists()]
    print(f"{len(cfgs)} runs in grid, {len(todo)} to do -> {out}")
    if a.dry_run or not todo:
        return

    workers = a.workers  # MPS processes share the GPU; 2-3 is usually the sweet spot
    failures = []
    with Pool(workers, initializer=_init_worker) as pool:
        for i, (rid, err) in enumerate(pool.imap_unordered(_run, [(c, out) for c in todo]), 1):
            print(f"[{i}/{len(todo)}] {rid}" + (f"  FAILED: {err}" if err else ""), flush=True)
            if err:
                failures.append((rid, err))
    if failures:
        print(f"\n{len(failures)} failed runs:")
        for rid, err in failures:
            print(" ", rid, err)


if __name__ == "__main__":
    main()
