"""Calibration hyperparameter grid and selection rules."""

from __future__ import annotations

import itertools
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace

from config.default_config import SureQuantConfig

GRID_FIELDS = (
    "calibration_steps",
    "calibration_lr",
    "clip_ratio",
    "lambda_rec",
    "lambda_dk",
    "lambda_bal",
    "lambda_range",
)
POSITIVE_FIELDS = ("calibration_steps", "calibration_lr", "clip_ratio")
NON_NEGATIVE_FIELDS = ("lambda_rec", "lambda_dk", "lambda_bal", "lambda_range")


@dataclass(frozen=True)
class Trial:
    index: int
    calibration_steps: int
    calibration_lr: float
    clip_ratio: float
    lambda_rec: float
    lambda_dk: float
    lambda_bal: float
    lambda_range: float

    @property
    def label(self) -> str:
        return (
            f"t{self.index:02d}_steps{self.calibration_steps}_lr{self.calibration_lr:g}"
            f"_clip{self.clip_ratio:g}_rec{self.lambda_rec:g}_dk{self.lambda_dk:g}"
            f"_bal{self.lambda_bal:g}_rng{self.lambda_range:g}"
        )

    def apply(self, base: SureQuantConfig) -> SureQuantConfig:
        return replace(
            base,
            calibration_steps=self.calibration_steps,
            calibration_lr=self.calibration_lr,
            clip_ratio=self.clip_ratio,
            lambda_rec=self.lambda_rec,
            lambda_dk=self.lambda_dk,
            lambda_bal=self.lambda_bal,
            lambda_range=self.lambda_range,
        )


def expand_grid(grid: Mapping[str, Sequence[float | int]]) -> list[Trial]:
    unknown = set(grid) - set(GRID_FIELDS)
    if unknown:
        raise ValueError(f"Unsupported grid keys: {sorted(unknown)}")
    for key in GRID_FIELDS:
        values = grid.get(key)
        if not values:
            raise ValueError(f"Grid for {key} cannot be empty")
        if key in POSITIVE_FIELDS and any(value <= 0 for value in values):
            raise ValueError(f"Grid for {key} must be positive")
        if key in NON_NEGATIVE_FIELDS and any(value < 0 for value in values):
            raise ValueError(f"Grid for {key} must be non-negative")
    if any(value > 1 for value in grid["clip_ratio"]):
        raise ValueError("clip_ratio must be <= 1")
    combos = itertools.product(*(grid[key] for key in GRID_FIELDS))
    return [
        Trial(index, int(steps), float(lr), float(clip), float(rec), float(dk), float(bal), float(rng))
        for index, (steps, lr, clip, rec, dk, bal, rng) in enumerate(combos)
    ]


def select_per_layer(mse_by_trial: Sequence[float]) -> int:
    return min(range(len(mse_by_trial)), key=mse_by_trial.__getitem__)


def select_global(mse_by_layer_trial: Mapping[str, Sequence[float]]) -> int:
    """One trial shared by all layers: minimise the mean over layers of per-layer MSE."""
    rows = list(mse_by_layer_trial.values())
    trial_count = len(rows[0])
    means = [sum(row[t] for row in rows) / len(rows) for t in range(trial_count)]
    return min(range(trial_count), key=means.__getitem__)
