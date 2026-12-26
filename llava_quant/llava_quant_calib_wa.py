"""Compatibility facade and CLI for modular LLaVA SureQuant calibration."""

from __future__ import annotations

import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from llava_quant.llava_wa.calibration import (  # noqa: E402
    calibrate_all_quantizers,
)
from llava_quant.llava_wa.config import build_parser, loss_grid  # noqa: E402
from llava_quant.llava_wa.data import generate_assistant_outputs  # noqa: E402
from llava_quant.llava_wa.persistence import load_quantized_model  # noqa: E402
from llava_quant.llava_wa.search import (  # noqa: E402
    BEST_TRIAL_FALLBACK,
    build_cfg_and_scope_from_best_trial,
    load_best_trial_config,
    run_best_trial_calibration,
)

__all__ = [
    "BEST_TRIAL_FALLBACK",
    "DEFAULT_BEST_TRIAL_CONFIG",
    "build_cfg_and_scope_from_best_trial",
    "build_parser",
    "calibrate_all_quantizers",
    "calibrate_with_the_best_trial",
    "generate_assistant_outputs",
    "load_best_trial_config",
    "load_quantized_model",
    "loss_grid",
    "main",
    "run_best_trial_calibration",
]

DEFAULT_BEST_TRIAL_CONFIG = REPO_ROOT / "runs" / "best_quantized_model" / "surequant_config.json"


def calibrate_with_the_best_trial() -> None:
    args = build_parser().parse_args()

    if args.best_trial_config is None and DEFAULT_BEST_TRIAL_CONFIG.is_file():
        args.best_trial_config = str(DEFAULT_BEST_TRIAL_CONFIG)
    start = time.time()
    summary = run_best_trial_calibration(args)
    print(
        f"Best-trial validation MSE: {summary['best_score']:.8g}; "
        f"model: {summary['best_quantized_model_dir']}; "
        f"elapsed: {time.time() - start:.2f}s"
    )


def main() -> None:
    calibrate_with_the_best_trial()


if __name__ == "__main__":
    main()
