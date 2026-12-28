"""Score indicators on lead time, false positives and separability.

Definitions (report all of these in the write-up):
  memo_step  first log with train_acc >= 0.99
  grok_step  first log after which test_acc stays >= GROK_ACC for the rest of the run
  grokked    run has a grok_step; "non-grokking control" = memorised but never grokked
             (caveat: right-censored, it might grok with more steps)
  onset      see OnsetRule. Only points at or after memo_step + settle_steps are used, so the
             noisy memorisation transient never sets the baseline. Values are log-transformed
             (positive indicators) and scored with a robust z = (x - median) / (1.4826 * MAD)
             against either
               plateau: a fixed baseline, the first `window` logs after settling, or
               rolling: a trailing window of `window` logs ending `gap` logs before each
                        point. Steady drift then scores ~0; a change in rate scores high.
             It fires on the first of `m` consecutive points with signed z >= `z`.
  lead       grok_step - onset  (positive = early warning)
  FP         onset fires in a non-grokking control run

HOLD-OUT PROTOCOL: tune OnsetRule on the tuning seeds only (default: seed 0), then freeze it
and report results on the remaining seeds:
    uv run python -m grokking_indicators.analysis grokking_indicators/runs --seeds 0        # tune
    uv run python -m grokking_indicators.analysis grokking_indicators/runs --exclude_seeds 0  # report
"""

from __future__ import annotations

import argparse
import json
import math
import statistics as st
from dataclasses import dataclass, replace
from pathlib import Path

GROK_ACC = 0.95
MEMO_ACC = 0.99

# indicator key -> expected direction: +1 rises, -1 falls, 0 either
DIRECTIONS = {
    "weight_norm": -1,
    "erank_mean": -1,
    "erank_H_mean": -1,
    "ildr": +1,
    "head_cos_sim": 0,
    "head_entropy_std": 0,
    "commutator_defect": +1,
    "llc": -1,
}
# multiplicative / heavy-tailed quantities: score in log space (only if the series is all > 0)
LOG_KEYS = {"weight_norm", "erank_mean", "ildr", "commutator_defect", "llc"}
# already in log units (an entropy): no transform, but the scale floor is absolute like LOG_KEYS
LOG_UNIT_KEYS = {"erank_H_mean"}


@dataclass(frozen=True)
class OnsetRule:
    mode: str = "rolling"  # rolling | plateau
    z: float = 3.0
    m: int = 2  # consecutive points required
    settle_steps: int = 1000  # skip this long after memo_step (memorisation transient)
    window: int = 10  # logs in the baseline window
    gap: int = 0  # rolling only: logs between the window's end and the scored point
    min_scale: float = 0.05  # floor on the robust scale (log units = ~5% change)
    log: bool = True


DEFAULT_RULES = {
    "rolling": OnsetRule(mode="rolling"),
    "plateau": OnsetRule(mode="plateau"),
}


@dataclass
class Run:
    run_id: str
    config: dict
    recs: list[dict]

    def series(self, key):
        pts = [(r["step"], r[key]) for r in self.recs if key in r and r[key] is not None]
        return [p for p in pts if isinstance(p[1], (int, float)) and math.isfinite(p[1])]

    @property
    def seed(self):
        return self.config.get("seed")

    @property
    def memo_step(self):
        return next((r["step"] for r in self.recs if r["train_acc"] >= MEMO_ACC), None)

    @property
    def grok_step(self):
        acc = [(r["step"], r["test_acc"]) for r in self.recs]
        last_bad = max((i for i, (_, a) in enumerate(acc) if a < GROK_ACC), default=-1)
        return acc[last_bad + 1][0] if last_bad + 1 < len(acc) else None


def load_runs(root: Path) -> list[Run]:
    runs = []
    for d in sorted(root.iterdir()):
        mf = d / "metrics.jsonl"
        if not mf.exists():
            continue
        recs = [json.loads(line) for line in mf.read_text().splitlines() if line.strip()]
        if recs:
            runs.append(Run(d.name, json.loads((d / "config.json").read_text()), recs))
    return runs


def _robust(vals):
    med = st.median(vals)
    mad = st.median(abs(v - med) for v in vals)
    return med, 1.4826 * mad


def zscores(run: Run, key: str, rule: OnsetRule) -> list[tuple[int, float]]:
    """(step, robust z) for every scorable point of one run, unsigned."""
    memo = run.memo_step
    if memo is None:
        return []
    pts = [(s, v) for s, v in run.series(key) if s >= memo + rule.settle_steps]
    if not pts:
        return []
    steps = [s for s, _ in pts]
    vals = [v for _, v in pts]
    in_log = rule.log and key in LOG_KEYS and all(v > 0 for v in vals)
    if in_log:
        vals = [math.log(v) for v in vals]

    log_units = in_log or (rule.log and key in LOG_UNIT_KEYS)

    def scale_floor(med):
        # log units: min_scale is a relative change; linear: make it relative to |median|
        return rule.min_scale if log_units else max(rule.min_scale * abs(med), 1e-12)

    out = []
    if rule.mode == "plateau":
        if len(vals) <= rule.window:
            return []
        med, sc = _robust(vals[: rule.window])
        sc = max(sc, scale_floor(med))
        out = [(steps[i], (vals[i] - med) / sc) for i in range(rule.window, len(vals))]
    elif rule.mode == "rolling":
        start = rule.window + rule.gap
        for i in range(start, len(vals)):
            base = vals[i - rule.gap - rule.window : i - rule.gap]
            med, sc = _robust(base)
            sc = max(sc, scale_floor(med))
            out.append((steps[i], (vals[i] - med) / sc))
    else:
        raise ValueError(f"unknown mode {rule.mode!r}")
    return out


def _signed(z: float, direction: int) -> float:
    return abs(z) if direction == 0 else direction * z


def onset(run: Run, key: str, direction: int, rule: OnsetRule = DEFAULT_RULES["rolling"]):
    """Return (onset_step | None, z-score series) for one run."""
    zs = zscores(run, key, rule)
    streak = 0
    for i, (s, zv) in enumerate(zs):
        streak = streak + 1 if _signed(zv, direction) >= rule.z else 0
        if streak >= rule.m:
            return zs[i - rule.m + 1][0], zs
    return None, zs


# ---- the source papers' own onset rules, for faithful replication alongside ours

def onset_ildr_paper(run: Run, baseline_step: int = 3000, factor: float = 2.5):
    """Golwala 2026 reference code: first log after `baseline_step` with
    ildr > factor * ildr(baseline_step)."""
    pts = run.series("ildr")
    base = next((v for s, v in pts if s >= baseline_step), None)
    if base is None:
        return None
    return next((s for s, v in pts if s > baseline_step and v > base * factor), None)


def onset_commutator_paper(run: Run, factor: float = 10.0, floor: float = 20.0):
    """Xu 2026, Sec. 4.3: first step where the median defect exceeds both factor x the
    baseline (median of the first 3 measurements) and an absolute floor."""
    pts = run.series("commutator_defect")
    if len(pts) < 4:
        return None
    base = st.median(v for _, v in pts[:3])
    return next((s for s, v in pts[3:] if v > factor * base and v > floor), None)


PAPER_RULES = {"ildr": onset_ildr_paper, "commutator_defect": onset_commutator_paper}


def auroc(pos: list[float], neg: list[float]) -> float:
    """Probability a random positive scores above a random negative (ties = 0.5)."""
    if not pos or not neg:
        return float("nan")
    wins = sum((p > n) + 0.5 * (p == n) for p in pos for n in neg)
    return wins / (len(pos) * len(neg))


def _split(runs):
    grokked = [r for r in runs if r.memo_step is not None and r.grok_step is not None and r.grok_step > r.memo_step]
    controls = [r for r in runs if r.memo_step is not None and r.grok_step is None]
    return grokked, controls


def _summary(name, grokked, controls, onsets_g, onsets_c):
    leads = [r.grok_step - on for r, on in zip(grokked, onsets_g) if on is not None]
    fracs = [
        (r.grok_step - on) / max(r.grok_step - r.memo_step, 1)
        for r, on in zip(grokked, onsets_g) if on is not None
    ]
    return {
        "indicator": name,
        "n_grok": len(grokked),
        "n_ctrl": len(controls),
        "early": sum(l > 0 for l in leads),
        "late": sum(l <= 0 for l in leads),
        "missed": sum(on is None for on in onsets_g),
        "median_lead": st.median(leads) if leads else float("nan"),
        "median_lead_frac": st.median(fracs) if fracs else float("nan"),
        "fp_rate": sum(on is not None for on in onsets_c) / len(controls) if controls else float("nan"),
    }


def score(runs: list[Run], key: str, direction: int, rule: OnsetRule, auroc_offset: int = 2_000):
    grokked, controls = _split(runs)
    row = _summary(
        key, grokked, controls,
        [onset(r, key, direction, rule)[0] for r in grokked],
        [onset(r, key, direction, rule)[0] for r in controls],
    )

    # threshold-free separability: max signed z up to memo + auroc_offset steps
    def z_at(r):
        target = r.memo_step + auroc_offset
        cand = [_signed(zv, direction) for s, zv in zscores(r, key, rule) if s <= target]
        return max(cand) if cand else None

    pos = [v for v in map(z_at, grokked) if v is not None]
    neg = [v for v in map(z_at, controls) if v is not None]
    row[f"auroc@memo+{auroc_offset}"] = auroc(pos, neg)
    return row


def score_paper_rule(runs: list[Run], key: str):
    rule = PAPER_RULES[key]
    grokked, controls = _split(runs)
    return _summary(f"{key} [paper]", grokked, controls, [rule(r) for r in grokked], [rule(r) for r in controls])


def _print_table(rows):
    cols = list(rows[0].keys())
    print("  ".join(f"{c:>17}" for c in cols))
    for r in rows:
        print("  ".join(f"{v:>17.3f}" if isinstance(v, float) else f"{v!s:>17}" for v in r.values()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root", type=Path)
    ap.add_argument("--mode", choices=["rolling", "plateau", "both"], default="both")
    ap.add_argument("--seeds", type=int, nargs="*", help="only these seeds (e.g. the tuning seed)")
    ap.add_argument("--exclude_seeds", type=int, nargs="*", help="drop these seeds (e.g. the tuning seed)")
    ap.add_argument("--auroc_offset", type=int, default=2_000)
    for f in ("z", "settle_steps", "window", "gap", "m", "min_scale"):
        ap.add_argument(f"--{f}", type=float, default=None, help="override OnsetRule field")
    a = ap.parse_args()

    runs = load_runs(a.root)
    if a.seeds is not None:
        runs = [r for r in runs if r.seed in a.seeds]
    if a.exclude_seeds:
        runs = [r for r in runs if r.seed not in a.exclude_seeds]
    print(f"{len(runs)} runs loaded")

    overrides = {
        f: (int(getattr(a, f)) if f in ("settle_steps", "window", "gap", "m") else getattr(a, f))
        for f in ("z", "settle_steps", "window", "gap", "m", "min_scale")
        if getattr(a, f) is not None
    }
    modes = ["rolling", "plateau"] if a.mode == "both" else [a.mode]
    for mode in modes:
        rule = replace(DEFAULT_RULES[mode], **overrides)
        print(f"\n== {rule}")
        _print_table([score(runs, k, d, rule, a.auroc_offset) for k, d in DIRECTIONS.items()])
    print("\n== source papers' own onset rules")
    _print_table([score_paper_rule(runs, k) for k in PAPER_RULES])


if __name__ == "__main__":
    main()
