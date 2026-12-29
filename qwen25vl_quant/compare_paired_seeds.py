"""Validate the paired CircularEval runs and estimate between-seed variability."""

import argparse
import json
import math
import statistics
from itertools import combinations
from pathlib import Path

from .compare_7b_mmbench import PROTOCOL_KEYS
from .mmbench import read_questions, score
from .w4a4_protocol import COUNTS_7B, P_REFINEMENTS

METHODS = ("P", "P-AdaptiveLS")


def summarize(pairs, selected):
    if len(pairs) != 3 or len(selected) != 3:
        raise ValueError("Expected three pairs")
    values = {m: [100 * p[m]["accuracy"] for p in pairs] for m in METHODS}
    delta = [a - b for a, b in zip(values[METHODS[1]], values[METHODS[0]], strict=True)]
    mean, sd = statistics.mean(delta), statistics.stdev(delta)
    half = 4.30265273 * sd / math.sqrt(3)  # two-sided Student t, df=2
    return {
        "accuracy_pct": {
            m: {"mean": statistics.mean(v), "sd": statistics.stdev(v)} for m, v in values.items()
        },
        "delta_pp": delta,
        "mean_delta_pp": mean,
        "sd_delta_pp": sd,
        "paired_t_ci95_pp": [mean - half, mean + half],
        "wins": sum(x > 0 for x in delta),
        "jaccard": {
            f"{i}-{j}": len(a & b) / len(a | b) if a | b else 1.0
            for (i, a), (j, b) in combinations(enumerate(selected), 2)
        },
    }


def validate(item, method, seed, smoke, sha):
    cfg = P_REFINEMENTS.get(method)
    if (
        item["method"] != method
        or item["seed"] != seed
        or item["smoke"] is not smoke
        or item.get("sign_seed", 42 if seed == 0 else None) != 42
        or item["question_sha256"] != sha
        or item["circular_eval"] is not True
        or item["counts"] != COUNTS_7B
        or item["benchmark"] != "MMBench-dev"
        or item.get("refinement") != cfg
        or not item["calibration_sha256"]
        or (item["steps"], item["cal_images"], item["capacity"]) != ((1, 1, 16) if smoke else (25, 128, 128))
    ):
        raise ValueError(f"Unexpected protocol for {method} seed {seed}")
    return {k: item[k] for k in PROTOCOL_KEYS if k not in ("seed", "calibration_sha256")}


def paired_digest(digests, previous):
    if len(digests) != 1 or digests.intersection(previous):
        raise ValueError("Unpaired or repeated calibration fingerprint")
    return next(iter(digests))


def expected_selection(trace):
    """Reconstruct the budgeted selection from the two recorded calibration errors."""
    cfg = P_REFINEMENTS["P-AdaptiveLS"]
    ranked = []
    for name, row in trace.items():
        base, grid = row["p_error"], row["grid_error"]
        if not (math.isfinite(base) and math.isfinite(grid)) or min(base, grid) < 0:
            raise ValueError("Invalid calibration error")
        if grid < base * (1 - cfg["min_gain"]):
            ranked.append(((base - grid) / max(base, 1e-30), name))
    limit = int(len(trace) * cfg["max_fraction"])
    return {name for _, name in sorted(ranked, reverse=True)[:limit]}


def compare(args):
    questions, sha = read_questions(args.question_file, args.smoke)
    suffix = "smoke/circular" if args.smoke else "circular"
    common = None
    pairs, selected, hashes = [], [], []
    layer_names = None
    for seed in range(1 if args.zero_only else 3):
        pair = {"seed": seed}
        digests = set()
        for method, zero in zip(METHODS, (args.p_zero, args.adaptive_zero), strict=True):
            root = args.root / f"{method}_{args.date}" / f"seed_{seed}" if seed else zero
            folder = root / suffix
            item = json.loads((folder / f"{method}.json").read_text())
            protocol = validate(item, method, seed, args.smoke, sha)
            if common is not None and protocol != common:
                raise ValueError(f"Protocol mismatch for {method} seed {seed}")
            common = protocol
            digests.add(item["calibration_sha256"])
            raw = folder / f"{method}.jsonl"
            result = score(questions, raw, True)
            if result != item["mmbench"]:
                raise ValueError(f"Prediction mismatch in {raw}")
            with raw.open() as stream:
                first = sum(r["correct"] for r in map(json.loads, stream) if r["round"] == 0)
            pair[method] = {k: v for k, v in result.items() if not k.startswith("per_")}
            pair[method].update(first_correct=first, lost_on_rotation=first - result["num_correct"])
            if method == METHODS[1]:
                trace = json.loads((folder / f"{method}.calibration.json").read_text())
                layers = {n for n, v in trace.items() if v["selected"] == "grid_ls"}
                if layer_names is not None and layer_names != set(trace):
                    raise ValueError("Layer names differ between seeds")
                layer_names = set(trace)
                if len(trace) != sum(COUNTS_7B.values()) or any(
                    v["selected"] not in ("absmax", "grid_ls") for v in trace.values()
                ):
                    raise ValueError("Invalid selection trace")
                if layers != expected_selection(trace):
                    raise ValueError("Selection disagrees with calibration errors")
                selected.append(layers)
                pair["grid_ls_count"] = len(layers)
        pair["calibration_sha256"] = paired_digest(digests, hashes)
        hashes.append(pair["calibration_sha256"])
        pairs.append(pair)
        print("Verified seed", seed, hashes[-1], [pair[m]["num_correct"] for m in METHODS])
    if args.zero_only:
        return
    report = dict(
        protocol=common,
        sign_seed=42,
        smoke=args.smoke,
        pairs=pairs,
        zero_sources=[str(args.p_zero), str(args.adaptive_zero)],
    )
    if not args.smoke:
        report["statistics"] = summarize(pairs, selected)
        print(json.dumps(report["statistics"], indent=2))
    out = args.root / f"P-AdaptiveLS_{args.date}" / "paired" / suffix
    out.mkdir(parents=True, exist_ok=True)
    (out / ("smoke_check.json" if args.smoke else "comparison.json")).write_text(
        json.dumps(report, indent=2, allow_nan=False)
    )
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "p-zero", "adaptive-zero", "question-file"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--date", required=True)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--zero-only", action="store_true")
    compare(parser.parse_args())
