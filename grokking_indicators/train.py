"""Train one run and log metrics + indicators to <out>/<run_id>/metrics.jsonl."""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import fields
from pathlib import Path

import torch
import torch.nn.functional as F

from . import indicators as ind
from .config import RunConfig
from .data import make_dataset
from .model import Transformer


@torch.no_grad()
def _eval(model, x, y):
    logits = model(x)
    return F.cross_entropy(logits, y).item(), (logits.argmax(-1) == y).float().mean().item()


def train(cfg: RunConfig, out_root: Path) -> Path:
    run_dir = out_root / cfg.run_id
    if (run_dir / "DONE").exists():
        return run_dir
    run_dir.mkdir(parents=True, exist_ok=True)
    cfg.to_json(run_dir / "config.json")

    dev = torch.device(cfg.device)
    torch.manual_seed(cfg.seed)
    (xtr, ytr), (xte, yte) = make_dataset(
        cfg.task, cfg.p, cfg.frac_train, cfg.data_seed if cfg.data_seed is not None else cfg.seed
    )
    xtr, ytr, xte, yte = (t.to(dev) for t in (xtr, ytr, xte, yte))

    model = Transformer(cfg).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay, betas=cfg.betas)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / max(cfg.warmup_steps, 1)))

    batch_gen = torch.Generator().manual_seed(cfg.seed + 20_000)  # training minibatches only
    ctx = ind.Ctx(model, cfg, xtr, ytr, xte, yte, torch.Generator().manual_seed(cfg.seed + 10_000))

    grok_at = None
    t_start = time.perf_counter()
    with open(run_dir / "metrics.jsonl", "w") as f:
        for step in range(cfg.steps + 1):
            if step % cfg.log_every == 0:
                log_i = step // cfg.log_every
                tr_loss, tr_acc = _eval(model, xtr, ytr)
                te_loss, te_acc = _eval(model, xte, yte)
                rec = dict(step=step, train_loss=tr_loss, train_acc=tr_acc, test_loss=te_loss, test_acc=te_acc)
                due = [n for n in cfg.indicators if log_i % cfg.indicator_every.get(n, 1) == 0]
                rec.update(ind.compute(due, ctx))
                f.write(json.dumps(rec) + "\n")
                f.flush()

                if grok_at is None and te_acc >= 0.99:
                    grok_at = step
                if (
                    cfg.stop_after_grok_steps is not None
                    and grok_at is not None
                    and step - grok_at >= cfg.stop_after_grok_steps
                ):
                    break

            if cfg.ckpt_every and step % cfg.ckpt_every == 0:
                (run_dir / "ckpt").mkdir(exist_ok=True)
                torch.save(model.state_dict(), run_dir / "ckpt" / f"{step:07d}.pt")

            if step == cfg.steps:
                break

            if cfg.batch_size is None:
                xb, yb = xtr, ytr
            else:
                idx = torch.randint(len(xtr), (cfg.batch_size,), generator=batch_gen).to(dev)
                xb, yb = xtr[idx], ytr[idx]
            loss = F.cross_entropy(model(xb), yb)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()

    (run_dir / "DONE").write_text(
        json.dumps({"last_step": step, "grok_at_99": grok_at, "wall_s": time.perf_counter() - t_start})
    )
    return run_dir


def _cli():
    ap = argparse.ArgumentParser(description="Train a single run. Any RunConfig field can be set: --weight_decay 0.5")
    ap.add_argument("--out", default="grokking_indicators/runs")
    simple = {f.name: f for f in fields(RunConfig) if f.type in ("int", "float", "str", "bool", "int | None", "float | None")}
    for name, fl in simple.items():
        ap.add_argument(f"--{name}", type=str, default=None)
    args = ap.parse_args()

    cfg = RunConfig()
    for name, fl in simple.items():
        v = getattr(args, name)
        if v is None:
            continue
        if v.lower() == "none":
            setattr(cfg, name, None)
        elif "bool" in fl.type:
            setattr(cfg, name, v.lower() in ("1", "true", "yes"))
        elif "int" in fl.type:
            setattr(cfg, name, int(v))
        elif "float" in fl.type:
            setattr(cfg, name, float(v))
        else:
            setattr(cfg, name, v)
    print(train(cfg, Path(args.out)))


if __name__ == "__main__":
    _cli()
