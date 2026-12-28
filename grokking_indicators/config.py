"""Run configuration. One RunConfig == one training run == one directory under runs/."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path


@dataclass
class RunConfig:
    # --- task / data ---
    task: str = "add"  # add | sub | mul | div  (all mod p)
    p: int = 113
    frac_train: float = 0.3
    data_seed: int | None = None  # None -> use `seed`

    # --- model ---
    n_layers: int = 1
    d_model: int = 128
    n_heads: int = 4
    d_mlp: int = 512
    layernorm: bool = False
    init_scale: float = 1.0  # multiplies the default init std of every weight

    # --- optimisation ---
    lr: float = 1e-3
    weight_decay: float = 1.0
    betas: tuple[float, float] = (0.9, 0.98)
    warmup_steps: int = 10
    batch_size: int | None = None  # None -> full batch
    steps: int = 20_000
    seed: int = 0

    # --- logging ---
    log_every: int = 100
    ckpt_every: int = 0  # 0 -> no checkpoints (turn on for perturbation experiments)
    stop_after_grok_steps: int | None = 2_000  # stop this many steps after test_acc >= 0.99; None -> never
    device: str = "mps"  # M4: ~12 ms/step on MPS vs ~34 ms/step on CPU for the default model (smoke.py)

    # --- indicators ---
    indicators: list[str] = field(
        default_factory=lambda: [
            "weight_norm",
            "effective_rank",
            "ildr",
            "head_similarity",
            "commutator_defect",
            "llc",
        ]
    )
    # compute indicator every N *logs* (not steps); unspecified -> every log
    indicator_every: dict[str, int] = field(default_factory=lambda: {"llc": 10})

    # commutator defect probe (Xu 2026: eta = 1e-3, K = 5 in the paper / 9 in the code)
    commutator_lr: float = 1e-3
    commutator_batch: int = 512
    commutator_k: int = 5

    # LLC (SGLD) estimator. PROVISIONAL calibration (llc_calibrate.py, 2026-12-13, default config):
    # with gamma <= 100 the chains never equilibrate (drift comparable to llc, strongly eps-dependent);
    # gamma = 1000 with eps = 3e-5 gives drift ~0 and small chain std at steps 1000/5000/9000.
    # Still to do: finer grid around these values, longer chains, an nbeta -> 0 control.
    llc_eps: float = 3e-5
    llc_gamma: float = 1000.0
    llc_nbeta: float | None = None  # None -> n / log(n)
    llc_chains: int = 2
    llc_burnin: int = 50
    llc_draws: int = 100
    llc_batch: int = 512

    @property
    def run_id(self) -> str:
        return (
            f"{self.task}_p{self.p}_f{self.frac_train:g}_wd{self.weight_decay:g}"
            f"_is{self.init_scale:g}_lr{self.lr:g}_L{self.n_layers}d{self.d_model}_s{self.seed}"
        )

    def to_json(self, path: Path) -> None:
        path.write_text(json.dumps(asdict(self), indent=2))

    @classmethod
    def from_json(cls, path: Path) -> "RunConfig":
        d = json.loads(path.read_text())
        d["betas"] = tuple(d["betas"])
        return cls(**d)
