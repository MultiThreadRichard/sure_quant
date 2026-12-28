"""Verify and compare all six Qwen2.5-VL-7B W4A4 runs against a labelled MMBench TSV."""

import argparse
import json
from pathlib import Path

from .mmbench import read_questions, score
from .w4a4_protocol import COUNTS_7B, METHODS_7B

PROTOCOL_KEYS = (
    "model",
    "steps",
    "cal_images",
    "capacity",
    "flickr_dir",
    "calibration_sha256",
    "learning_rate",
    "rows",
    "seed",
    "device",
    "max_pixels",
    "question_sha256",
    "circular_eval",
    "generation",
)


def summarize(folder: Path, question_file: Path, *, smoke=False):
    questions, fingerprint = read_questions(question_file, smoke)
    protocol = None
    scores = {}
    for method in METHODS_7B:
        item = json.loads((folder / f"{method}.json").read_text(encoding="utf-8"))
        if (
            item.get("method") != method
            or item.get("benchmark") != "MMBench-dev"
            or item.get("counts") != COUNTS_7B
            or item.get("smoke") is not smoke
        ):
            raise ValueError(f"Unexpected model coverage, benchmark or run mode: {method}")
        if any(item.get(key) is None for key in PROTOCOL_KEYS):
            raise ValueError(f"Incomplete protocol: {method}")
        if not item["calibration_sha256"] or item["question_sha256"] != fingerprint:
            raise ValueError(f"Missing calibration fingerprint or wrong MMBench TSV: {method}")
        current = {key: item[key] for key in PROTOCOL_KEYS}
        if protocol is not None and protocol != current:
            changed = [k for k in PROTOCOL_KEYS if protocol[k] != current[k]]
            raise ValueError(f"Protocol mismatch for {method}: {changed}")
        protocol = current
        metrics = score(questions, folder / f"{method}.jsonl", item["circular_eval"])
        if metrics != item.get("mmbench"):
            raise ValueError(f"Summary disagrees with raw predictions: {method}")
        scores[method] = metrics

    if smoke:
        # A single question is only a pipeline check, never a benchmark score.
        report = dict(
            smoke=True,
            protocol=protocol,
            counts=COUNTS_7B,
            methods=list(scores),
            num_rounds=scores["legacy"]["num_rounds"],
        )
        name = "smoke_check.json"
    else:
        baseline = scores["legacy"]["accuracy"]
        for row in scores.values():
            row["delta_vs_legacy_pp"] = 100 * (row["accuracy"] - baseline)
        gain = 100 * (scores["P+grid_crest"]["accuracy"] - scores["P"]["accuracy"])
        report = dict(
            smoke=False, protocol=protocol, counts=COUNTS_7B, methods=scores, p_grid_crest_vs_p_pp=gain
        )
        name = "comparison.json"
    (folder / name).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, help="Folder containing six method JSON and JSONL files")
    parser.add_argument("--question-file", type=Path, required=True)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    report = summarize(args.folder, args.question_file, smoke=args.smoke)
    if args.smoke:
        print(f"Checked {len(report['methods'])} smoke runs, {report['num_rounds']} rounds each")
        return
    print("method\taccuracy\tdelta_vs_legacy_pp\tunparsed")
    for method, row in report["methods"].items():
        print(
            f"{method}\t{row['accuracy']:.2%}\t{row['delta_vs_legacy_pp']:+.2f}\t{row['num_unparsed_outputs']}"
        )
    print(f"P+grid_crest vs P: {report['p_grid_crest_vs_p_pp']:+.2f} pp")


if __name__ == "__main__":
    main()
