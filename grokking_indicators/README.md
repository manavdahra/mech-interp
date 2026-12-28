# Grokking early-warning indicators: a head-to-head comparison

**Question.** Several 2025–26 papers each propose *one* cheap signal that warns of grokking
before test accuracy jumps (commutator defect, ILDR, attention-head similarity, effective
rank, LLC, …). Each is tested on its own setup. Nobody has compared them **on the same
runs** for:

1. **Lead time.** How many steps before grokking does the indicator fire?
2. **False positives.** Does it also fire in matched runs that memorise but never grok?
3. **Coverage.** In which regions of the phase diagram (weight decay × init scale × data fraction) does it work?
4. **Cost.** Wall-clock overhead per call.

**AISI Alignment Project mapping (Learning Theory).**
- §1.4 phase diagram: (1) which variables separate the phases, (3) cheap monitoring. → core
- §2.4 do complexity measures such as LLC predict phase transitions? → core
- §1 new question 1 (coarse-grained coordinates and their dynamics) → extension (see "Next steps")

## Layout
| file | purpose |
|---|---|
| `config.py` | `RunConfig`: one config per run; `run_id` names the run directory |
| `data.py` | modular arithmetic (add / sub / mul / div mod p) |
| `model.py` | minimal transformer with activation cache (attention patterns, final residual) |
| `indicators.py` | the indicators behind a registry; each is `fn(ctx) -> dict` |
| `train.py` | trains one run, logs metrics + indicators to `metrics.jsonl` |
| `sweep.py` | resumable grid sweep over phase-diagram axes |
| `analysis.py` | onset detection, lead time, false-positive rate, AUROC table |
| `plots.py` | per-run trace plot |
| `figures.py` | intuition figures for `docs/` from one run trained with `--ckpt_every 200` |
| `docs/indicators.tex` | background, maths and figures for every indicator, plus the onset rule (build with LaTeX Workshop or `latexmk -pdf`) |
| `smoke.py` | finite-value check, indicator cost, CPU vs MPS timing |

## Quickstart
```bash
uv run python -m grokking_indicators.smoke                      # sanity check (~1 min)
uv run python -m grokking_indicators.train --steps 20000        # one canonical run
uv run python -m grokking_indicators.sweep --dry_run \
    --weight_decay 0.1 0.3 1 3 --init_scale 0.5 1 2 4 --frac_train 0.2 0.3 0.5 --seeds 3
uv run python -m grokking_indicators.sweep  ...same args...     # run it (resumable)
uv run python -m grokking_indicators.analysis grokking_indicators/runs
```
The default model (1 layer, d=128, p=113, full batch) runs at about 12 ms/step on M4 MPS and 34 ms/step on CPU.

## Indicators
Checked on 2026-12-13 against each paper and, where one exists, its released code.

| key | source | expected direction | faithfulness |
|---|---|---|---|
| `weight_norm` | Liu et al. 2022; Nanda et al. 2023 | ↓ | standard |
| `erank_H/*`, `erank_H_mean` | Yunis et al. 2024, Eq. 1 | ↓ | per matrix matches (entropy of L1-normalised singular values, QKV kept as one matrix). The `_mean` over attention and MLP matrices is **ours**, since the paper reports per-matrix values only. `erank*` without `_H` is Roy & Vetterli's exp(H) |
| `ildr` | Golwala 2026; `shreelg/ILDR` | ↑ | matches the reference code: held-out set, ≤1500-row subsample, mean pairwise squared centroid distance ÷ unweighted mean within-class squared distance |
| `head_cos_sim`, `head_entropy_std` | Verma 2026; `lucky-verma/grokking-diagnostics` | regime-dependent | matches the reference code: batch-flattened over all query rows, per-row entropy, population std, mean over layers. **Unspecified:** which batch (we use 1024 training rows) |
| `commutator_defect` (+ `_q25`, `_q75`) | Xu 2026; `skydancerosel/dyck_scan` | ↑ | matches: SGD probe, η = 1e-3, adaptive η, all parameters, median over K = 5 pairs (the code uses 9). **Deviation:** A and B use `commutator_batch` = 512, where the reference uses its training batch size. The difference is computed from gradients (algebraically identical) to avoid float32 cancellation |
| `llc` (+ `_chain_std`, `_drift`) | Lau et al. 2024, Eqs. 12–13 | ↓ | matches the paper: full-data L_n(w*), burn-in discarded, β = 1/log n. devinterp v2 differs on both counts. **Calibrate first** with `llc_calibrate.py` |

**Setup differences from the source papers.** These matter when comparing numbers, not when checking the implementations:
- Verma: 4 layers, 8 heads, pre-LN, p = 97, 50% train, minibatch 512, metrics every 10 steps.
- ILDR: 1 layer, modular *multiplication*, p = 97, 30% train, minibatch 512.
- Xu: SCAN and Dyck, not modular arithmetic.
- Our default: Nanda et al. setup (1 layer, no LN, p = 113, 30% train, full batch).

To replicate a paper's own result before comparing, add a config preset matching it.

The analysis also scores each paper's **own onset rule**: ILDR > 2.5× its value at step 3000; commutator median > 10× the median of its first 3 values, and > 20.

Indicators use a dedicated RNG and never modify the model, so switching them on or off doesn't change the training run.

## Protocol decisions (report all of these; vary them as robustness checks)
- `memo_step`: first log with train acc ≥ 0.99. `grok_step`: first log after which test acc stays ≥ 0.95.
- **Controls:** runs that memorise but never grok within the step budget. These are *right-censored*: report the budget, and check a subset with 3× more steps.
- **Onset (`OnsetRule` in `analysis.py`):**
  - Ignore everything before `memo_step + settle_steps` (default 1000), so the noisy memorisation transient never sets the baseline. In the first runs, the commutator defect spiked to 80–360 during memorisation, then sat at ≈ 9 on the plateau.
  - Use the log of positive, heavy-tailed indicators, and a robust z = (x − median) / (1.4826 · MAD), with a floor on the scale (`min_scale`, about a 5% change).
  - Two baseline modes, both reported:
    - **plateau:** a fixed baseline, the first 10 logs after settling. This catches level changes, but it also fires on steady drift, so it relies on the controls to expose false positives.
    - **rolling:** a trailing 10-log window. Steady drift scores ≈ 0, so it only fires when the *rate* changes.
  - The rule fires on the first of 2 consecutive points with signed z ≥ 3.
- **Mode choice changes the ranking.** On the tuning run (seed 0), slowly trending indicators such as effective rank and ILDR fire early in plateau mode and never in rolling mode. The commutator defect fires in both (800 and 1300 steps early). Only the controls can say which mode's early firings are real, which is why `fp_rate` is the key column.
- **Threshold-free metric:** AUROC of the maximum signed z up to memo + 2000 steps, comparing runs that grok against controls.
- **Hold-out protocol:** these are hyperparameters of the evaluation. Tune them on seed 0 only (`--seeds 0`), freeze them, and report on the rest (`--exclude_seeds 0`). The two source-paper rules are reported unchanged for comparison. The commutator paper rule fires during memorisation in our setup (step 400), so its large "lead" is spurious here.

## Before trusting results
1. **Reproduce grokking** with the default config (wd = 1, frac = 0.3): test acc should jump long after train acc reaches 100%.
2. **Calibrate LLC (TODO, deferred):** see the TODO section below and `docs/indicators.tex` §10. Until then, ignore `llc` values. run `uv run python -m grokking_indicators.llc_calibrate`. It sweeps eps × gamma × nbeta at 3 checkpoints. Choose settings with no divergence, `llc_drift` ≈ 0, small `llc_chain_std`, and values stable across eps. Then freeze them in `RunConfig`. Cross-check against `devinterp` if it installs on Python 3.13.
3. ~~Check faithfulness~~ Done (see the table above). Remaining open items: Verma's evaluation batch, and the reference's A/B batch size.

## TODO: LLC calibration (deferred)
Current settings (eps = 3e-5, gamma = 1000, nβ = n/log n) are **provisional**. Before using `llc` in any comparison:
- [ ] Finer grid: gamma ∈ {300, 1000, 3000}, eps ∈ {1e-5, 3e-5}, longer chains (500 burn-in, 1000 draws, 4 chains).
- [ ] Acceptance: no divergence; |`llc_drift`| ≪ llc; small `llc_chain_std`; llc within ~10% when eps halves.
- [ ] Localisation control: nβ → 0 should give llc → 0 (checks gamma isn't dominating).
- [ ] Known-answer check: a regular model (linear regression, λ = d/2) or a deep linear network with known λ.
- [ ] Cross-check against `devinterp` if it installs on Python 3.13.
- [ ] Resolve the trend: at nβ = 0.1·n/log n llc fell on the plateau and rose after grokking (33 → 11 → 23), against the literature.
- [ ] Freeze the settings in `RunConfig` and note them here.

## Known issue: onset-rule scale floor
On a rerun of seed 0 (MPS isn't bit-reproducible; grokked at 7800, not 7200) the rolling rule fired on a commutator spike at step 4600, a false alarm, where the earlier run caught the genuine climb. `min_scale = 0.05` is too small for spiky indicators (a 25% wiggle scores z ≈ 5). Candidate fixes: a per-indicator floor from plateau noise, larger `m`, or a rolling median before scoring. Decide on more than one seed. Details in `docs/indicators.tex` §9.

## Suggested phases
1. Reproduce, calibrate and check faithfulness (above).
2. First grid: 4 wd × 4 init × 3 frac × 3 seeds = 144 runs. Run analysis and look for regions where each indicator fails.
3. Densify the grid near phase boundaries, add tasks (`mul`, `div`), then a 2-layer model.
4. Extensions (below).

## Next steps / extensions
- **Gradient–data alignment indicator** (named in AISI §1 new question 1): add it to `indicators.REGISTRY`.
- **Perturbation and recovery:** set `ckpt_every`, perturb a checkpoint (re-initialise a layer, spike the LR), then test whether the best indicators' fitted dynamics predict recovery or divergence. This is AISI §1 new question 1.
- **Transfer:** train a 2-layer attention-only language model with dense checkpoints, test which indicators flag induction-head formation, then sanity-check on Pythia.
