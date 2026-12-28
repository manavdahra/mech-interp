"""Plot accuracy + indicator traces for one run.

    uv run python -m grokking_indicators.plots grokking_indicators/runs/<run_id>
"""

from __future__ import annotations

import argparse
from pathlib import Path

from .analysis import DIRECTIONS, load_runs


def plot_run(run_dir: Path, keys=tuple(DIRECTIONS)):
    import matplotlib.pyplot as plt

    run = next(r for r in load_runs(run_dir.parent) if r.run_id == run_dir.name)
    keys = [k for k in keys if run.series(k)]
    fig, axes = plt.subplots(len(keys) + 1, 1, figsize=(8, 2 * (len(keys) + 1)), sharex=True)
    ax = axes[0]
    for k in ("train_acc", "test_acc"):
        s, v = zip(*run.series(k))
        ax.plot(s, v, label=k)
    ax.set_ylabel("acc")
    ax.legend(loc="lower right")
    for ax, k in zip(axes[1:], keys):
        s, v = zip(*run.series(k))
        ax.plot(s, v)
        ax.set_ylabel(k, fontsize=8)
    for ax in axes:
        for step, style in ((run.memo_step, ":"), (run.grok_step, "--")):
            if step is not None:
                ax.axvline(step, color="grey", ls=style, lw=1)
    axes[-1].set_xlabel("step  (dotted = memorised, dashed = grokked)")
    fig.suptitle(run.run_id, fontsize=9)
    fig.tight_layout()
    out = run_dir / "indicators.png"
    fig.savefig(out, dpi=120)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir", type=Path)
    print(plot_run(ap.parse_args().run_dir))
