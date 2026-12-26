#!/usr/bin/env python3
"""Grid search of the regulariser hyper-parameters of ``explore_learn/calibrate.py``.

Every job calls ``calibrate.optimize_linear`` directly, so the search exercises exactly the code
path used by the real calibration (chunked gradients, STE objective, optional regulariser).

Search space (``--stage search``):
  * ``reg_type``   in {``lse_crest``, ``renyi2_incoh``}
  * ``reg_lambda`` in ``--lambdas`` (large values make the smooth regulariser dominate the STE term)
  * ``reg_beta``   in ``--betas``  (LogSumExp sharpness; only used by ``lse_crest``)
  * ``lr``         in ``--lrs``    (Adam learning rate)
  plus the unregularised objective (``reg_type = none``) at every learning rate, so that a gain
  coming from the learning rate alone is not credited to the regulariser.

Protocol (fixed before running):
  1. ``search``  : every configuration on the search seeds. The reference is ``none`` at the
                   explore_learn default learning rate (1e-2). Selection score of a configuration =
                   mean over regimes of ``0.5 * (d_agg% + d_bal%)`` against the reference (paired by
                   seed); ``bal`` = 0.5 * rec_vis + 0.5 * rec_txt. The arg-max is the selected config.
  2. ``confirm`` : the selected config, the best config of the other regulariser type, the best
                   ``none`` learning rate and the earlier hand-picked settings are re-run on fresh
                   seeds. Paired t-tests against the reference, Holm-corrected per (regime, metric).
                   This removes the optimism of picking the best of many configurations.
                   Each regularised config is also tested against ``none`` at the same learning rate.

Usage::

    python -m explore_learn.grid_search_calibrate_reg --stage search
    python -m explore_learn.grid_search_calibrate_reg --stage confirm
"""

from __future__ import annotations

import argparse
import concurrent.futures
import itertools
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
EXPLORE_DIR = REPO_ROOT / "explore_learn"
if str(EXPLORE_DIR) not in sys.path:
    sys.path.insert(0, str(EXPLORE_DIR))

import calibrate  # noqa: E402

DEFAULT_OUT = REPO_ROOT / "output" / "dkoleo_exp" / "grid_search_reg_v1"
REF_KEY = "none|lam=0.0|beta=4.0|lr=0.01"  # explore_learn default: no regulariser, lr 1e-2
METRICS = ("agg", "bal", "rec_vis", "rec_txt")
# Hand-picked settings from earlier rounds, re-checked in the confirmation stage for reference.
EARLIER = {
    "earlier default (lse 0.02)": {"reg_type": "lse_crest", "reg_lambda": 0.02, "reg_beta": 4.0, "lr": 1e-2},
    "earlier advice (lse 1.0)": {"reg_type": "lse_crest", "reg_lambda": 1.0, "reg_beta": 4.0, "lr": 1e-2},
}


def cfg_key(c: dict[str, Any]) -> str:
    """Stable string key of one hyper-parameter configuration.

    @param c Dict with ``reg_type``, ``reg_lambda``, ``reg_beta`` and ``lr``.
    @returns Key such as ``"lse_crest|lam=0.3|beta=4.0|lr=0.01"``.
    """
    return f"{c['reg_type']}|lam={float(c['reg_lambda'])}|beta={float(c['reg_beta'])}|lr={float(c['lr'])}"


def pretty(c: dict[str, Any]) -> str:
    """Human-readable description of a configuration, safe inside a Markdown table cell.

    @param c Configuration dict.
    @returns Text such as ``"lse_crest, lambda=0.3, beta=4, lr=0.01"``.
    """
    if c["reg_type"] == "none":
        return f"none, lr={c['lr']:g}"
    beta = f", beta={c['reg_beta']:g}" if c["reg_type"] == "lse_crest" else ""
    return f"{c['reg_type']}, lambda={c['reg_lambda']:g}{beta}, lr={c['lr']:g}"


def build_grid(lambdas: list[float], betas: list[float], lrs: list[float]) -> list[dict[str, Any]]:
    """Enumerate the search grid.

    ``reg_beta`` is only varied for ``lse_crest``; ``renyi2_incoh`` and ``none`` ignore it.

    @param lambdas Candidate regulariser weights.
    @param betas Candidate LogSumExp sharpness values.
    @param lrs Candidate Adam learning rates.
    @returns List of configuration dicts (the ``none`` baselines come first).
    """
    grid = [{"reg_type": "none", "reg_lambda": 0.0, "reg_beta": 4.0, "lr": lr} for lr in lrs]
    grid += [{"reg_type": "lse_crest", "reg_lambda": lam, "reg_beta": b, "lr": lr}
             for lam, b, lr in itertools.product(lambdas, betas, lrs)]
    grid += [{"reg_type": "renyi2_incoh", "reg_lambda": lam, "reg_beta": 4.0, "lr": lr}
             for lam, lr in itertools.product(lambdas, lrs)]
    return grid


def run_job(job: tuple[str, dict[str, Any], int, int, int, int]) -> dict[str, Any]:
    """Calibrate one (regime, config, seed) through ``calibrate.optimize_linear``.

    @param job ``(regime, config, seed, d_in, d_out, steps)``.
    @returns Row with held-out ``agg``, ``rec_vis``, ``rec_txt``, ``bal`` and the in-sample ``cal_bal``.
    """
    regime, c, seed, d_in, d_out, steps = job
    torch.set_num_threads(1)
    from scripts.validate_koleo_alternatives import make_regime

    W, X_cal, lab_cal, X_hold, lab_hold = make_regime(regime, d_in, d_out, seed)
    cfg = {
        "objective": "V2", "mu": calibrate.MU, "w": [calibrate.LAM, 1.0 - calibrate.LAM],
        "n_vis": int((lab_cal == 0).sum()), "n_txt": int((lab_cal == 1).sum()),
        "reg_type": c["reg_type"], "reg_lambda": c["reg_lambda"], "reg_beta": c["reg_beta"],
    }
    _, info = calibrate.optimize_linear(W, X_cal, lab_cal, X_hold, lab_hold, cfg, "cpu", steps=steps, lr=c["lr"])
    hold, cal = info["hold_after"], info["cal_after"]
    return {
        "regime": regime, "key": cfg_key(c), "seed": seed,
        "agg": hold["agg"], "rec_vis": hold["rec_vis"], "rec_txt": hold["rec_txt"],
        "bal": 0.5 * hold["rec_vis"] + 0.5 * hold["rec_txt"],
        "cal_bal": 0.5 * cal["rec_vis"] + 0.5 * cal["rec_txt"],
    }


def run_all(
    configs: list[dict[str, Any]],
    args: argparse.Namespace,
    done: frozenset[tuple[str, str, int]] = frozenset(),
) -> list[dict[str, Any]]:
    """Run every (regime, config, seed) job in a process pool.

    @param configs Configurations to evaluate.
    @param args Parsed CLI arguments (regimes, seeds, sizes, steps, workers).
    @param done ``(regime, key, seed)`` triples that already have a result and are skipped.
    @returns List of newly computed result rows.
    """
    jobs = [(reg, c, s, args.d_in, args.d_out, args.steps)
            for reg in args.regimes for c in configs for s in args.seeds
            if (reg, cfg_key(c), s) not in done]
    print(f"Running {len(jobs)} jobs ({len(configs)} configs, {len(done)} results reused) "
          f"across {args.workers} workers...", flush=True)
    if not jobs:
        return []
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as ex:
        return list(ex.map(run_job, jobs, chunksize=4))


def load_cached_rows(path: Path, meta: dict[str, int], wanted: set[tuple[str, str, int]]) -> list[dict[str, Any]]:
    """Load reusable rows of an earlier search so that extending the grid only runs the new cells.

    Rows are reused only if the earlier search used the same ``steps`` / ``d_in`` / ``d_out``;
    every job is deterministic given (regime, config, seed), so reuse does not change any number.

    @param path Path of an existing ``search.json`` (may not exist).
    @param meta Settings of the current search (``steps``, ``d_in``, ``d_out``).
    @param wanted ``(regime, key, seed)`` triples required by the current grid.
    @returns Cached rows that belong to the current grid (empty list if nothing is reusable).
    """
    if not path.exists():
        return []
    old = json.loads(path.read_text(encoding="utf-8"))
    if old.get("meta") != meta:
        print("existing search.json was produced with different settings; not reusing it", flush=True)
        return []
    return [r for r in old["rows"] if (r["regime"], r["key"], r["seed"]) in wanted]


def rel_gain(rows: list[dict], regime: str, ref: str, key: str, metric: str, seeds: list[int]) -> np.ndarray:
    """Per-seed relative reduction (%) of ``metric`` for ``key`` against ``ref`` (positive = better)."""
    idx = {(r["key"], r["seed"]): r[metric] for r in rows if r["regime"] == regime}
    a = np.array([idx[(ref, s)] for s in seeds])
    b = np.array([idx[(key, s)] for s in seeds])
    return (a - b) / a * 100.0


def score(rows: list[dict], key: str, regimes: list[str], seeds: list[int]) -> float:
    """Selection score: mean over regimes of ``0.5 * (d_agg% + d_bal%)`` against the reference."""
    return float(np.mean([
        0.5 * (rel_gain(rows, reg, REF_KEY, key, "agg", seeds).mean()
               + rel_gain(rows, reg, REF_KEY, key, "bal", seeds).mean())
        for reg in regimes
    ]))


def stage_search(args: argparse.Namespace, out_dir: Path) -> None:
    """Run the full grid on the search seeds, rank configurations and store the selection."""
    grid = build_grid(args.lambdas, args.betas, args.lrs)
    by_key = {cfg_key(c): c for c in grid}
    if REF_KEY not in by_key:
        raise SystemExit("--lrs must contain 0.01 (the explore_learn default used as reference)")
    meta = {"steps": args.steps, "d_in": args.d_in, "d_out": args.d_out}
    wanted = {(reg, k, s) for reg in args.regimes for k in by_key for s in args.seeds}
    rows = [] if args.no_reuse else load_cached_rows(out_dir / "search.json", meta, wanted)
    rows += run_all(grid, args, frozenset((r["regime"], r["key"], r["seed"]) for r in rows))
    scores = {k: score(rows, k, args.regimes, args.seeds) for k in by_key}
    ranked = sorted(scores, key=scores.get, reverse=True)
    best_of = lambda t: next(k for k in ranked if by_key[k]["reg_type"] == t)  # noqa: E731
    selected = {"best": ranked[0], "best_lse_crest": best_of("lse_crest"),
                "best_renyi2_incoh": best_of("renyi2_incoh"), "best_none": best_of("none")}

    lines = [
        "# Grid search: regulariser hyper-parameters of explore_learn/calibrate.py",
        "",
        f"search seeds={args.seeds}, steps={args.steps}, d_in={args.d_in}, regimes={args.regimes}.",
        "score = mean over regimes of 0.5*(d_agg% + d_bal%) vs `none` at lr=0.01 (higher is better).",
        "",
        f"Selected: {pretty(by_key[selected['best']])} (score {scores[selected['best']]:+.2f}).",
        "",
        "## Top 15 configurations",
        "",
        "| rank | reg_type | lambda | beta | lr | score | " + " | ".join(f"{r} agg/bal" for r in args.regimes) + " |",
        "|---:|---|---:|---:|---:|---:|" + "---:|" * len(args.regimes),
    ]
    for i, k in enumerate(ranked[:15], 1):
        c = by_key[k]
        per = [f"{rel_gain(rows, r, REF_KEY, k, 'agg', args.seeds).mean():+.1f} / "
               f"{rel_gain(rows, r, REF_KEY, k, 'bal', args.seeds).mean():+.1f}" for r in args.regimes]
        beta = f"{c['reg_beta']:g}" if c["reg_type"] == "lse_crest" else "—"
        lines.append(f"| {i} | {c['reg_type']} | {c['reg_lambda']:g} | {beta} | {c['lr']:g} | "
                     f"{scores[k]:+.2f} | " + " | ".join(per) + " |")

    lines += ["", "## `none` (no regulariser) by learning rate", "", "| lr | score |", "|---:|---:|"]
    lines += [f"| {c['lr']:g} | {scores[k]:+.2f} |" for k, c in by_key.items() if c["reg_type"] == "none"]

    # Marginal sensitivity: mean score over the other hyper-parameters.
    def marginal(reg_type: str, field: str, values: list[float]) -> list[str]:
        out = []
        for v in values:
            sc = [scores[k] for k, c in by_key.items() if c["reg_type"] == reg_type and c[field] == v]
            out.append(f"{np.mean(sc):+.2f}" if sc else "—")
        return out

    for field, values in (("reg_lambda", args.lambdas), ("lr", args.lrs), ("reg_beta", args.betas)):
        lines += ["", f"## Mean score by `{field}` (averaged over the other hyper-parameters)", "",
                  "| reg_type | " + " | ".join(f"{v:g}" for v in values) + " |", "|---|" + "---:|" * len(values)]
        for t in ("lse_crest", "renyi2_incoh"):
            if field == "reg_beta" and t != "lse_crest":
                continue
            lines.append(f"| {t} | " + " | ".join(marginal(t, field, values)) + " |")

    (out_dir / "search.json").write_text(json.dumps(
        {"meta": meta, "rows": rows, "scores": scores, "selected": selected, "configs": by_key}, indent=1),
        encoding="utf-8")
    (out_dir / "SEARCH.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


def stage_confirm(args: argparse.Namespace, out_dir: Path) -> None:
    from scripts.validate_blindspot_fixes import _holm, _pp

    """Re-run the selected and reference configurations on fresh seeds with corrected paired tests."""
    search = json.loads((Path(args.search_dir or args.out_dir) / "search.json").read_text(encoding="utf-8"))
    sel, by_key = search["selected"], search["configs"]
    candidates: dict[str, dict[str, Any]] = {
        "reference (none, lr 0.01)": by_key[REF_KEY],
        "none, best lr": by_key[sel["best_none"]],
        "selected (grid arg-max)": by_key[sel["best"]],
        "best lse_crest": by_key[sel["best_lse_crest"]],
        "best renyi2_incoh": by_key[sel["best_renyi2_incoh"]],
        **EARLIER,
    }
    # Unregularised twin of every regularised candidate (same lr): isolates the regulariser's
    # contribution from the learning-rate effect.
    for c in list(candidates.values()):
        twin = {"reg_type": "none", "reg_lambda": 0.0, "reg_beta": 4.0, "lr": c["lr"]}
        if cfg_key(twin) not in {cfg_key(v) for v in candidates.values()}:
            candidates[f"none, lr {c['lr']:g}"] = twin
    # Merge labels that point at the same configuration, so each one is run and tested exactly once.
    merged: dict[str, list[str]] = {}
    for lab, c in candidates.items():
        merged.setdefault(cfg_key(c), []).append(lab)
    labelled = {" = ".join(labs): candidates[labs[0]] for labs in merged.values()}
    rows = run_all(list(labelled.values()), args)

    lines = [
        "# Grid search confirmation on fresh seeds",
        "",
        f"seeds={args.seeds[0]}..{args.seeds[-1]} ({len(args.seeds)}), steps={args.steps}, d_in={args.d_in}.",
        "d% = paired relative reduction vs the reference (positive = better); "
        "p = Holm-corrected paired t-test; wins = seeds where the config beats the reference.",
        "The reference row shows raw metric values. gap % = (held-out bal - in-sample bal) / in-sample bal.",
        "",
    ]
    for reg in args.regimes:
        idx = {(r["key"], r["seed"]): r for r in rows if r["regime"] == reg}
        same_lr = ("agg", "bal")  # metrics also tested against the unregularised twin at the same lr
        lines += [f"## Regime: `{reg}`", "",
                  "| config | hyper-parameters | " + " | ".join(f"{m} d% (p)" for m in METRICS)
                  + " | wins agg | " + " | ".join(f"{m} vs none@same-lr d% (p)" for m in same_lr) + " | gap % |",
                  "|---|---|" + "---:|" * (len(METRICS) + len(same_lr) + 2)]
        others = {lab: cfg_key(c) for lab, c in labelled.items() if cfg_key(c) != REF_KEY}
        gains = {m: {lab: rel_gain(rows, reg, REF_KEY, k, m, args.seeds) for lab, k in others.items()}
                 for m in METRICS}
        holm = {m: _holm({lab: _pp(v) for lab, v in gains[m].items()}) for m in METRICS}
        twin_key = lambda c: cfg_key({"reg_type": "none", "reg_lambda": 0.0, "reg_beta": 4.0, "lr": c["lr"]})  # noqa: E731
        regd = {lab: c for lab, c in labelled.items() if c["reg_type"] != "none"}
        tw_gain = {m: {lab: rel_gain(rows, reg, twin_key(c), cfg_key(c), m, args.seeds) for lab, c in regd.items()}
                   for m in same_lr}
        tw_holm = {m: _holm({lab: _pp(v) for lab, v in tw_gain[m].items()}) for m in same_lr}
        for lab, c in labelled.items():
            k = cfg_key(c)
            cal = np.mean([idx[(k, s)]["cal_bal"] for s in args.seeds])
            hold = np.mean([idx[(k, s)]["bal"] for s in args.seeds])
            gap = f"{(hold - cal) / cal * 100:+.1f}"
            tw = [f"{tw_gain[m][lab].mean():+.2f} ({tw_holm[m][lab]:.4f})" if lab in regd else "—" for m in same_lr]
            if k == REF_KEY:
                cells = [f"{np.mean([idx[(k, s)][m] for s in args.seeds]):.5f}" for m in METRICS]
                lines.append(f"| {lab} | {pretty(c)} | " + " | ".join(cells) + " | — | " + " | ".join(tw) + f" | {gap} |")
                continue
            cells = [f"{gains[m][lab].mean():+.2f} ({holm[m][lab]:.4f})" for m in METRICS]
            wins = f"{int((gains['agg'][lab] > 0).sum())}/{len(args.seeds)}"
            lines.append(f"| {lab} | {pretty(c)} | " + " | ".join(cells) + f" | {wins} | " + " | ".join(tw)
                         + f" | {gap} |")
        lines.append("")

    (out_dir / "confirm.json").write_text(json.dumps({"rows": rows, "selected": sel}, indent=1), encoding="utf-8")
    (out_dir / "CONFIRM.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


def main() -> None:
    """Parse arguments and run the requested stage."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", choices=("search", "confirm"), required=True)
    ap.add_argument("--lambdas", type=float, nargs="+", default=[0.02, 0.1, 0.3, 1.0, 3.0, 10.0])
    ap.add_argument("--betas", type=float, nargs="+", default=[2.0, 4.0, 8.0, 16.0])
    # Final grid after three rounds: lr 5e-3 is far too slow for 100 steps (round 1), and the optimum
    # sat on the upper edge at 2e-2 (round 1) and 1.6e-1 (round 2); 3.2e-1 / 6.4e-1 bracket it.
    ap.add_argument("--lrs", type=float, nargs="+", default=[1e-2, 2e-2, 4e-2, 8e-2, 1.6e-1, 3.2e-1, 6.4e-1])
    ap.add_argument("--regimes", nargs="+",
                    default=["multimodal_imbalanced", "corr_outlier_w4a4", "fewshot_imbalanced"])
    ap.add_argument("--seeds", type=int, nargs="+", default=None,
                    help="default: 500..503 for search, 600..615 for confirm")
    ap.add_argument("--d-in", type=int, default=256)
    ap.add_argument("--d-out", type=int, default=256)
    ap.add_argument("--steps", type=int, default=calibrate.STEPS)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out-dir", type=str, default=str(DEFAULT_OUT))
    ap.add_argument("--search-dir", type=str, default=None,
                    help="confirm stage: directory holding search.json (default: --out-dir)")
    ap.add_argument("--no-reuse", action="store_true",
                    help="search stage: recompute everything instead of reusing rows of an existing search.json")
    args = ap.parse_args()
    if args.seeds is None:
        args.seeds = list(range(500, 504)) if args.stage == "search" else list(range(600, 616))

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (stage_search if args.stage == "search" else stage_confirm)(args, out_dir)
    print(f"\nwrote results under {out_dir}")


if __name__ == "__main__":
    main()
