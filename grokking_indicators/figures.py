"""Intuition figures for docs/indicators.tex.

Needs one run trained with checkpoints, e.g.

    uv run python -m grokking_indicators.train --out <root> --ckpt_every 200
    uv run python -m grokking_indicators.figures <root>/<run_id>

Writes PDFs to grokking_indicators/docs/figures/ (override with --out).

Figures from metrics.jsonl: overview, indicator grid, onset rule.
Figures from checkpoints (three snapshots: memorised / mid-plateau / grokked):
Fourier spectrum of the embedding, singular-value spectra, residual-stream
geometry (ILDR), head similarity. Plus two analytic schematics (LLC basins,
z-score rules) that need no run.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch

from .analysis import DEFAULT_RULES, DIRECTIONS, load_runs, onset, onset_commutator_paper, zscores
from .config import RunConfig
from .data import make_dataset
from .model import Transformer

# ---- style (reference palette, light mode; one hue per series, fixed order)
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, INK2, GRID = "#191919", "#666666", "#e3e3e3"
PHASE_FILL = {"memorise": "#f2f2f2", "plateau": "#ffffff", "generalise": "#eaf2fc"}
SNAP_COLORS = (ORANGE, INK2, BLUE)  # memorised, plateau, grokked

LABELS = {
    "weight_norm": r"weight norm $\|\theta\|_2$",
    "erank_H_mean": r"effective rank $H(\tilde\sigma)$ (nats)",
    "ildr": "ILDR (inter / intra)",
    "head_cos_sim": "head cosine similarity",
    "head_entropy_std": "std of head entropies (nats)",
    "commutator_defect": "commutator defect",
    "llc": r"LLC $\hat\lambda$ (provisional)",
}
LOG_Y = {"weight_norm": False, "ildr": True, "commutator_defect": True, "llc": True}


def _style():
    import matplotlib as mpl

    mpl.rcParams.update({
        "font.family": "serif",
        "mathtext.fontset": "cm",
        "font.size": 9,
        "axes.titlesize": 9,
        "axes.labelsize": 9,
        "axes.edgecolor": INK2,
        "axes.labelcolor": INK,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.6,
        "xtick.color": INK2,
        "ytick.color": INK2,
        "lines.linewidth": 1.6,
        "legend.frameon": False,
        "savefig.bbox": "tight",
    })


def _phases(ax, run, label=False):
    """Shade memorisation / plateau / generalisation and mark memo + grok steps."""
    lo, hi = run.recs[0]["step"], run.recs[-1]["step"]
    m, g = run.memo_step or lo, run.grok_step or hi
    for (a, b), name in (((lo, m), "memorise"), ((m, g), "plateau"), ((g, hi), "generalise")):
        ax.axvspan(a, b, color=PHASE_FILL[name], zorder=0, lw=0)
        if label:
            ax.text((a + b) / 2, 1.02, name, transform=ax.get_xaxis_transform(),
                    ha="center", va="bottom", fontsize=8, color=INK2)
    for s, ls in ((m, ":"), (g, "--")):
        ax.axvline(s, color=INK2, ls=ls, lw=0.9, zorder=1)


# ------------------------------------------------------------ metrics figures

def fig_overview(run, out):
    import matplotlib.pyplot as plt

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.0, 2.4))
    for ax in (a1, a2):
        _phases(ax, run, label=True)
    for key, c, name in (("train_acc", ORANGE, "train"), ("test_acc", BLUE, "test")):
        s, v = zip(*run.series(key))
        a1.plot(s, v, color=c)
        a1.text(s[-1], v[-1] - (0.08 if name == "train" else 0.16), name, color=INK, ha="right", fontsize=8)
    a1.set_ylabel("accuracy")
    for key, c, name in (("train_loss", ORANGE, "train"), ("test_loss", BLUE, "test")):
        s, v = zip(*run.series(key))
        a2.plot(s, v, color=c, label=name)
    a2.set_yscale("log")
    a2.set_ylabel("cross-entropy loss")
    a2.legend(loc="lower left", fontsize=8)
    for ax in (a1, a2):
        ax.set_xlabel("training step")
    fig.tight_layout()
    fig.savefig(out / "overview.pdf")
    plt.close(fig)


def fig_indicator_grid(run, out):
    import matplotlib.pyplot as plt

    keys = [k for k in LABELS if run.series(k)]
    ncol = 2
    nrow = math.ceil(len(keys) / ncol)
    fig, axes = plt.subplots(nrow, ncol, figsize=(7.0, 1.75 * nrow), sharex=True)
    axes = axes.ravel()
    for ax, k in zip(axes, keys):
        _phases(ax, run)
        s, v = zip(*run.series(k))
        ax.plot(s, v, color=BLUE, marker="o" if k == "llc" else None, ms=3)
        if LOG_Y.get(k):
            ax.set_yscale("log")
        arrow = {1: r"$\uparrow$ expected", -1: r"$\downarrow$ expected", 0: "either way"}[DIRECTIONS[k]]
        ax.set_title(f"{LABELS[k]}   [{arrow}]", loc="left", fontsize=8.5, color=INK)
    for ax in axes[len(keys):]:
        ax.axis("off")
    for ax in axes[-ncol:]:
        ax.set_xlabel("training step")
    fig.tight_layout()
    fig.savefig(out / "indicator_grid.pdf")
    plt.close(fig)


def fig_onset(run, out, key="commutator_defect"):
    import matplotlib.pyplot as plt

    rules = DEFAULT_RULES
    fig, axes = plt.subplots(3, 1, figsize=(7.0, 5.4), sharex=True,
                             gridspec_kw={"height_ratios": [1.3, 1, 1]})
    for ax in axes:
        _phases(ax, run)
    s, v = zip(*run.series(key))
    a0 = axes[0]
    a0.plot(s, v, color=BLUE)
    a0.set_yscale("log")
    a0.set_ylabel("defect (log)")
    settle = run.memo_step + rules["plateau"].settle_steps
    a0.axvspan(run.recs[0]["step"], settle, color="#000000", alpha=0.06, lw=0, zorder=0)
    a0.text((run.recs[0]["step"] + settle) / 2, 0.97, "settle\n(ignored)", transform=a0.get_xaxis_transform(),
            ha="center", va="top", fontsize=7, color=INK2)
    # plateau baseline band: median and +/- 3 robust scales in log space
    pts = [(si, math.log(vi)) for si, vi in zip(s, v) if si >= settle]
    base = [lv for _, lv in pts[: rules["plateau"].window]]
    med = float(np.median(base))
    sc = max(1.4826 * float(np.median(np.abs(np.array(base) - med))), rules["plateau"].min_scale)
    s_base = [si for si, _ in pts[: rules["plateau"].window]]
    a0.fill_between([s_base[0], s[-1]], math.exp(med - 3 * sc), math.exp(med + 3 * sc),
                    color=ORANGE, alpha=0.15, lw=0)
    a0.plot([s_base[0], s_base[-1]], [math.exp(med)] * 2, color=ORANGE, lw=2.4)
    a0.text(s_base[-1], math.exp(med + 3 * sc) * 1.15, "plateau baseline: median $\\pm$ 3 robust sd",
            fontsize=7.5, color=INK2)
    p_on = onset_commutator_paper(run)
    if p_on is not None:
        a0.annotate(f"paper rule fires @ {p_on}", xy=(p_on, dict(zip(s, v))[p_on]),
                    xytext=(p_on + 900, max(v) * 0.6), fontsize=7.5, color=INK,
                    arrowprops=dict(arrowstyle="->", color=INK2, lw=0.8))

    for ax, mode in zip(axes[1:], ("plateau", "rolling")):
        rule = rules[mode]
        on, zs = onset(run, key, DIRECTIONS[key], rule)
        zs_s, zs_v = zip(*zs)
        ax.plot(zs_s, zs_v, color=BLUE, marker="o", ms=2.5, lw=1.2)
        ax.axhline(rule.z, color=ORANGE, lw=1.2)
        ax.text(zs_s[0], rule.z + 0.4, f"threshold z = {rule.z:g}", fontsize=7.5, color=INK2)
        if on is not None:
            ax.axvline(on, color=ORANGE, lw=1.2, ls="-")
            ax.text(on, 0.92, f" fires @ {on}\n lead {run.grok_step - on}", fontsize=7.5,
                    color=INK, transform=ax.get_xaxis_transform(), va="top", ha="right")
        ax.set_ylabel(f"{mode} z")
        ax.set_ylim(min(-4, min(zs_v)), min(max(zs_v) * 1.1, 60))
    axes[-1].set_xlabel("training step")
    fig.tight_layout()
    fig.savefig(out / "onset_rule.pdf")
    plt.close(fig)


# ------------------------------------------------------------ checkpoint figures

def _snapshots(run_dir: Path, run):
    """Pick memorised / mid-plateau / grokked checkpoints; return [(label, step, model)]."""
    cfg = RunConfig.from_json(run_dir / "config.json")
    ckpts = {int(p.stem): p for p in (run_dir / "ckpt").glob("*.pt")}
    if not ckpts:
        raise SystemExit(f"no checkpoints in {run_dir}/ckpt; retrain with --ckpt_every 200")
    m, g = run.memo_step, run.grok_step
    wanted = (("memorised", m + 500), ("plateau", (m + g) // 2), ("grokked", g + 1500))
    out = []
    for label, target in wanted:
        step = min(ckpts, key=lambda s: abs(s - target))
        model = Transformer(cfg)
        model.load_state_dict(torch.load(ckpts[step], map_location="cpu"))
        model.eval()
        out.append((label, step, model))
    return cfg, out


def fourier_power(W: np.ndarray, p: int) -> np.ndarray:
    """Power of each frequency k=1..(p-1)/2 in the rows of W ([p, d]), normalised to sum 1."""
    x = np.arange(p)
    pw = []
    for k in range(1, (p - 1) // 2 + 1):
        c = np.cos(2 * np.pi * k * x / p)
        s = np.sin(2 * np.pi * k * x / p)
        c, s = c / np.linalg.norm(c), s / np.linalg.norm(s)
        pw.append(np.sum((c @ W) ** 2) + np.sum((s @ W) ** 2))
    pw = np.array(pw)
    return pw / pw.sum()


def fig_fourier(cfg, snaps, out):
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.0), sharey=True)
    for ax, (label, step, model), c in zip(axes, snaps, SNAP_COLORS):
        W = model.embed.weight.detach().numpy()[: cfg.p]
        pw = fourier_power(W, cfg.p)
        k = np.arange(1, len(pw) + 1)
        ax.bar(k, pw, width=0.8, color=c)
        top = np.argsort(pw)[-5:]
        ax.set_title(f"{label} (step {step})\ntop-5 freqs hold {pw[top].sum():.0%}", fontsize=8.5)
        ax.set_xlabel("frequency $k$")
    axes[0].set_ylabel("share of embedding power")
    fig.tight_layout()
    fig.savefig(out / "fourier.pdf")
    plt.close(fig)


def _erank_H(W):
    s = torch.linalg.svdvals(W.float())
    q = s / s.sum()
    return float(-(q * torch.log(q.clamp_min(1e-30))).sum()), s.numpy()


def fig_spectra(snaps, out, names=("blocks.0.qkv.weight", "blocks.0.mlp_in.weight")):
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, len(names), figsize=(7.0, 2.3))
    for ax, name in zip(axes, names):
        for (label, step, model), c in zip(snaps, SNAP_COLORS):
            W = dict(model.named_parameters())[name].detach()
            H, s = _erank_H(W)
            ax.plot(np.arange(1, len(s) + 1), s / s.sum(), color=c,
                    label=f"{label}: $H$={H:.2f}, $e^H$={math.exp(H):.0f}")
        ax.set_yscale("log")
        ax.set_xscale("log")
        ax.set_title(name.replace("blocks.0.", "").replace(".weight", ""), loc="left", fontsize=8.5)
        ax.set_xlabel("singular value index $i$")
        ax.legend(fontsize=7, loc="lower left")
    axes[0].set_ylabel(r"$\tilde\sigma_i = \sigma_i / \sum_j \sigma_j$")
    fig.tight_layout()
    fig.savefig(out / "spectra.pdf")
    plt.close(fig)


@torch.no_grad()
def _resid(model, x):
    cache = {}
    model(x, cache)
    return cache["resid_final"].numpy(), cache


def fig_ildr(cfg, snaps, out, show_classes=(0, 1, 2)):
    """Test-set final residuals projected on the top-2 PCs; three classes highlighted."""
    import matplotlib.pyplot as plt

    _, (xte, yte) = make_dataset(cfg.task, cfg.p, cfg.frac_train, cfg.data_seed if cfg.data_seed is not None else cfg.seed)
    y = yte.numpy()
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.5))
    for ax, (label, step, model) in zip(axes, snaps):
        R, _ = _resid(model, xte)
        Rc = R - R.mean(0)
        # PCs of the class centroids: the plane where classes are most spread out
        cents = np.stack([Rc[y == k].mean(0) for k in np.unique(y)])
        _, _, Vt = np.linalg.svd(cents - cents.mean(0), full_matrices=False)
        P = Rc @ Vt[:2].T
        ax.scatter(P[:, 0], P[:, 1], s=2, color="#c8c8c8", lw=0, rasterized=True)
        for k, c in zip(show_classes, (BLUE, ORANGE, AQUA)):
            sel = y == k
            ax.scatter(P[sel, 0], P[sel, 1], s=10, color=c, lw=0.4, edgecolor="white", label=f"class {k}")
        # ILDR as computed by the indicator (same definition, full test set)
        ks = [k for k in np.unique(y) if (y == k).sum() >= 2]
        M = np.stack([R[y == k].mean(0) for k in ks])
        intra = np.mean([np.mean(np.sum((R[y == k] - M[i]) ** 2, 1)) for i, k in enumerate(ks)])
        D = np.sum((M[:, None] - M[None]) ** 2, -1)
        inter = D.sum() / (len(ks) * (len(ks) - 1))
        ax.set_title(f"{label} (step {step})\nILDR = {inter / intra:.2f}", fontsize=8.5)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.grid(False)
    axes[0].legend(fontsize=7, loc="best", handletextpad=0.1)
    fig.text(0.5, -0.02, "projection onto the top-2 principal directions of the class centroids "
             "(grey: all test points)", ha="center", fontsize=7.5, color=INK2)
    fig.tight_layout()
    fig.savefig(out / "ildr_geometry.pdf")
    plt.close(fig)


def fig_heads(cfg, snaps, out, n=1024):
    import matplotlib.pyplot as plt

    (xtr, _), _ = make_dataset(cfg.task, cfg.p, cfg.frac_train, cfg.data_seed if cfg.data_seed is not None else cfg.seed)
    g = torch.Generator().manual_seed(0)
    x = xtr[torch.randperm(len(xtr), generator=g)[:n]]
    H = cfg.n_heads
    fig, axes = plt.subplots(2, 3, figsize=(7.0, 4.0), gridspec_kw={"height_ratios": [1.15, 1]})
    for j, (label, step, model) in enumerate(snaps):
        _, cache = _resid(model, x)
        A = cache["attn0"]  # [B, H, T, T]
        flat = A.permute(1, 0, 2, 3).reshape(H, -1)
        flat = flat / flat.norm(dim=1, keepdim=True)
        C = (flat @ flat.T).numpy()
        off = C[~np.eye(H, dtype=bool)].mean()
        ent = -(A * torch.log(A.clamp_min(1e-12))).sum(-1)  # [B, H, T]
        ent_h = ent.mean((0, 2)).numpy()
        ax = axes[0, j]
        im = ax.imshow(C, vmin=0, vmax=1, cmap="Blues")
        for a in range(H):
            for b in range(H):
                ax.text(b, a, f"{C[a, b]:.2f}", ha="center", va="center", fontsize=7,
                        color="white" if C[a, b] > 0.6 else INK)
        ax.set_xticks(range(H), [f"h{i}" for i in range(H)])
        ax.set_yticks(range(H), [f"h{i}" for i in range(H)])
        ax.grid(False)
        ax.set_title(f"{label} (step {step})\nmean off-diag = {off:.2f}", fontsize=8.5)
        # where does the '=' token look? mean attention from position 2 to (a, b, '=')
        att_eq = A[:, :, 2, :].mean(0).numpy()  # [H, 3]
        ax = axes[1, j]
        left = np.zeros(H)
        for t, (tok, c) in enumerate(zip(("a", "b", "="), (BLUE, ORANGE, AQUA))):
            ax.barh(range(H), att_eq[:, t], left=left, color=c, edgecolor="white", lw=1,
                    label=tok if j == 0 else None)
            left += att_eq[:, t]
        for h in range(H):
            ax.text(1.02, h, f"H={ent_h[h]:.2f}", va="center", fontsize=7, color=INK2)
        ax.set_yticks(range(H), [f"h{i}" for i in range(H)])
        ax.set_xlim(0, 1.25)
        ax.set_xticks([0, 0.5, 1])
        ax.invert_yaxis()
        ax.set_xlabel("attention from '=' to token")
        ax.grid(False)
    axes[1, 0].legend(fontsize=7, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.35))
    fig.tight_layout()
    fig.savefig(out / "heads.pdf")
    plt.close(fig)


# ------------------------------------------------------------ analytic schematics

def fig_llc_basins(out):
    """Two minima with equal loss: a regular one (L = w^2, lambda = 1/2) and a degenerate one
    (L = w^4, lambda = 1/4). The tempered posterior exp(-n beta L) spreads further in the
    degenerate one, so the expected loss gap n beta E[L] is smaller."""
    import matplotlib.pyplot as plt

    w = np.linspace(-1.2, 1.2, 600)
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.3))
    a = axes[0]
    for L, c, name in ((w**2, ORANGE, r"$L=w^2$  ($\lambda=1/2$)"), (w**4, BLUE, r"$L=w^4$  ($\lambda=1/4$)")):
        a.plot(w, L, color=c, label=name)
        post = np.exp(-50 * L)
        a.fill_between(w, 0, 0.6 * post / post.max(), color=c, alpha=0.18, lw=0)
    a.set_ylim(0, 1.2)
    a.set_xlabel("parameter $w$")
    a.set_ylabel("loss")
    a.legend(fontsize=7.5, loc="upper center")
    a.set_title(r"shaded: posterior $\propto e^{-n\beta L(w)}$, $n\beta=50$", loc="left", fontsize=8.5)
    # volume scaling: V(eps) = vol{ w : L(w) < eps } ~ eps^lambda
    b = axes[1]
    eps = np.logspace(-4, 0, 50)
    for lam, c, name in ((0.5, ORANGE, r"$w^2$: slope $1/2$"), (0.25, BLUE, r"$w^4$: slope $1/4$")):
        b.plot(eps, 2 * eps**lam, color=c, label=name)
    b.set_xscale("log")
    b.set_yscale("log")
    b.set_xlabel(r"loss tolerance $\epsilon$")
    b.set_ylabel(r"$V(\epsilon)=\mathrm{vol}\{w: L(w)<\epsilon\}$")
    b.legend(fontsize=7.5, loc="lower right")
    b.set_title(r"$V(\epsilon)\propto\epsilon^{\lambda}$: smaller $\lambda$ = more room near the minimum",
                loc="left", fontsize=8.5)
    fig.tight_layout()
    fig.savefig(out / "llc_basins.pdf")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir", type=Path, help="a run trained with --ckpt_every")
    ap.add_argument("--out", type=Path, default=Path(__file__).parent / "docs" / "figures")
    a = ap.parse_args()
    _style()
    a.out.mkdir(parents=True, exist_ok=True)
    run = next(r for r in load_runs(a.run_dir.parent) if r.run_id == a.run_dir.name)
    if run.memo_step is None or run.grok_step is None:
        raise SystemExit("run must memorise and grok")
    fig_overview(run, a.out)
    fig_indicator_grid(run, a.out)
    fig_onset(run, a.out)
    fig_llc_basins(a.out)
    cfg, snaps = _snapshots(a.run_dir, run)
    fig_fourier(cfg, snaps, a.out)
    fig_spectra(snaps, a.out)
    fig_ildr(cfg, snaps, a.out)
    fig_heads(cfg, snaps, a.out)
    meta = {"run": run.run_id, "memo_step": run.memo_step, "grok_step": run.grok_step,
            "snapshots": [(l, s) for l, s, _ in snaps]}
    (a.out / "figures_meta.json").write_text(json.dumps(meta, indent=1))
    print(json.dumps(meta))


if __name__ == "__main__":
    main()
