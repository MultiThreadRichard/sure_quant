"""Qwen2.5-VL-7B W4A4 on labelled MMBench dev (Linux CUDA only)."""

import argparse
import json
from pathlib import Path

from bench_eval.mmbench_common import load_image_from_base64

from . import eval_7b_w4a4 as runner
from .eval_w4a4 import predict_batch
from .mmbench import grade, prompts, read_questions, score
from .w4a4_protocol import MMBENCH_ALL


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    runner.add_calibration_args(parser, MMBENCH_ALL)
    parser.add_argument("--row-seed", type=int, default=0, help="Flickr30k row sampling only")
    parser.add_argument("--question-file", required=True, type=Path, help="Labelled MMBench dev TSV")
    parser.add_argument(
        "--all-rounds",
        "--circular-eval",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Require correct answers under every cyclic option rotation",
    )
    args = runner.parse_calibration_args(parser, argv)
    if args.row_seed < 0:
        parser.error("--row-seed must be nonnegative")
    args.output /= "circular" if args.all_rounds else "single"
    return args


def run(args):
    runner.require_cuda(args)
    runner.check_calibration_inputs(args)
    questions, fingerprint = read_questions(args.question_file, args.smoke)
    model, processor, metadata = runner.prepare_w4a4(args)
    predictions = args.output / f"{args.method}.jsonl"
    summary = args.output / f"{args.method}.json"
    with predictions.open("w", encoding="utf-8") as stream:
        for i, item in enumerate(questions, 1):
            specs = list(prompts(item, args.all_rounds))
            with load_image_from_base64(item.image) as image:
                texts = predict_batch(
                    model,
                    processor,
                    [image] * len(specs),
                    [s["prompt"] for s in specs],
                    metadata["max_pixels"],
                )
            for spec, text in zip(specs, texts, strict=True):
                print(json.dumps(grade(item, spec, text), ensure_ascii=False), file=stream)
            stream.flush()
            if i % 50 == 0 or i == len(questions):
                print(f"MMBench {args.method} {i}/{len(questions)}", flush=True)

    metrics = score(questions, predictions, args.all_rounds)
    if args.smoke and metrics["num_unparsed_outputs"] == metrics["num_rounds"]:
        raise ValueError("No parseable MMBench smoke predictions")
    result = dict(
        **metadata,
        question_file=str(args.question_file.resolve()),
        question_sha256=fingerprint,
        circular_eval=args.all_rounds,
        benchmark="MMBench-dev",
        generation=dict(
            max_new_tokens=8,
            do_sample=False,
            num_beams=1,
            min_pixels=4 * 28**2,
            batch="one_question",
            single_pred_prompt=True,
        ),
        mmbench=metrics,
    )
    summary.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False), flush=True)
    return result


if __name__ == "__main__":
    run(parse_args())
