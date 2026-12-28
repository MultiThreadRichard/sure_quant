"""MMBench protocol and CLI tests with synthetic TSVs and mocked model calls only."""

import base64
import csv
import io
import json
import os
import subprocess
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from PIL import Image

from qwen25vl_quant import compare_7b_mmbench as compare
from qwen25vl_quant import eval_mmbench as entry
from qwen25vl_quant import mmbench
from qwen25vl_quant.w4a4_protocol import COUNTS_7B, METHODS_7B

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "qwen25vl_quant/run_7b_mmbench.sh"


def image_data():
    image = io.BytesIO()
    Image.new("RGB", (4, 4), "blue").save(image, "PNG")
    return base64.b64encode(image.getvalue()).decode()


def write_tsv(root, *rows):
    path = root / "mmbench dev.tsv"
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames="index image hint question A B C D answer category l2-category".split(),
            delimiter="\t",
        )
        writer.writeheader()
        writer.writerows(rows)
    return path


@pytest.fixture
def questions(tmp_path):
    return write_tsv(
        tmp_path,
        dict(
            index=7,
            image=image_data(),
            hint="Hint",
            question="What color?",
            A="red",
            B="blue",
            C="green",
            D="gray",
            answer="B",
            category="color",
            **{"l2-category": "perception"},
        ),
        dict(
            index=9,
            image="7",
            question="Is it blue?",
            A="yes",
            B="no",
            C="NaN",
            answer="A",
            category="yes/no",
            **{"l2-category": "perception"},
        ),
    )


def args_for(path, method, *extra):
    return entry.parse_args(
        [method, "--question-file", str(path), "--output", str(path.parent / "out"), *extra]
    )


def test_cli_defaults_and_isolation(questions):
    single = args_for(questions, "legacy")
    circular = args_for(questions, "P", "--all-rounds")
    smoke = args_for(questions, "P+grid_crest", "--smoke", "--circular-eval")
    assert (single.steps, single.cal_images, single.capacity) == (25, 128, 128)
    assert not single.all_rounds and single.output.name == "single"
    assert circular.all_rounds and circular.output.name == "circular"
    assert (smoke.steps, smoke.cal_images, smoke.capacity) == (1, 1, 16)
    assert smoke.all_rounds and smoke.output == questions.parent / "out/smoke/circular"
    with pytest.raises(SystemExit):
        args_for(questions, "B", "--cal-images", "129")


def test_refuse_mac_even_for_smoke(questions, monkeypatch):
    monkeypatch.setattr(entry.runner.sys, "platform", "darwin")
    prepare = Mock()
    monkeypatch.setattr(entry.runner, "prepare_w4a4", prepare)
    with pytest.raises(RuntimeError, match="Linux CUDA"):
        entry.run(args_for(questions, "legacy", "--smoke"))
    prepare.assert_not_called()


def test_cyclic_prompts_and_image_reference(questions):
    items, digest = mmbench.read_questions(questions)
    assert len(digest) == 64 and len(items) == 2 and items[0].image == items[1].image
    four = list(mmbench.prompts(items[0], True))
    assert [spec["expected"] for spec in four] == ["B", "A", "D", "C"]
    assert four[1]["prompt"].startswith("Hint\nWhat color?\nA. blue\nB. green\nC. gray\nD. red\n")
    two = list(mmbench.prompts(items[1], True))
    assert [spec["expected"] for spec in two] == ["A", "B"]
    assert two[0]["prompt"].startswith("Is it blue?\nA. yes\nB. no\n")
    assert list(mmbench.prompts(items[0], False)) == four[:1]


def test_already_rotated_rows_used_once(tmp_path):
    original = dict(index=8, image=image_data(), question="Q", A="x", B="y", C="z", answer="C")
    rotated = dict(original, index=1000008, image="8", A="y", B="z", C="x", answer="B")
    items, _ = mmbench.read_questions(write_tsv(tmp_path, original, rotated))
    assert len(items) == 1
    assert [s["expected"] for s in mmbench.prompts(items[0], True)] == ["C", "B", "A"]
    with pytest.raises(ValueError, match="Inconsistent"):
        mmbench.read_questions(write_tsv(tmp_path, original, dict(rotated, answer="C")))


@pytest.mark.parametrize(
    "overrides", [{"C": "", "D": "gap"}, {"answer": ""}, {"answer": "D"}, {"image": "404"}, {"question": ""}]
)
def test_invalid_dev_rows_rejected(tmp_path, overrides):
    row = dict(index=1, question="Q", image=image_data(), A="x", B="y", answer="A")
    with pytest.raises(ValueError):
        mmbench.read_questions(write_tsv(tmp_path, dict(row, **overrides)))
    with pytest.raises(ValueError, match="Duplicate"):
        mmbench.read_questions(write_tsv(tmp_path, row, row))


def test_grade_all_rounds_or_none(questions, tmp_path):
    items, _ = mmbench.read_questions(questions)
    replies = iter(["B", "A.", "(D)", "unknown", "The answer is A", "B"])
    records = [mmbench.grade(q, spec, next(replies)) for q in items for spec in mmbench.prompts(q, True)]
    path = tmp_path / "answers.jsonl"

    def score(rows):
        path.write_text("".join(json.dumps(row) + "\n" for row in rows))
        return mmbench.score(items, path, True)

    scores = score(records)
    assert scores["num_questions"] == 2 and scores["num_rounds"] == 6
    assert scores["accuracy"] == 0.5 and scores["num_unparsed_outputs"] == 1
    assert scores["per_category"] == {"color": 0, "yes/no": 1}
    assert scores["per_l2_category"] == {"perception": 0.5}
    with pytest.raises(ValueError, match="Missing"):
        score(records[:-1])
    with pytest.raises(ValueError, match="extra"):
        score(records + records[:1])
    with pytest.raises(ValueError, match="Inconsistent"):
        score([dict(records[0], text="C"), *records[1:]])


def test_generation_decodes_only_new_tokens():
    processor = Mock()
    inputs = SimpleNamespace(input_ids=torch.tensor([[1, 2, 3]]))

    class Batch(dict):
        input_ids = inputs.input_ids

    processor.return_value.to.return_value = Batch(input_ids=inputs.input_ids)
    model = Mock(device="cuda:0")
    model.generate.return_value = torch.tensor([[1, 2, 3, 42]])
    processor.batch_decode.return_value = ["B"]
    assert entry.predict_batch(model, processor, ["image"], ["question"], 448**2) == ["B"]
    opts = model.generate.call_args.kwargs
    assert not opts["do_sample"] and opts["num_beams"] == 1 and opts["max_new_tokens"] == 8
    assert processor.batch_decode.call_args.args[0].tolist() == [[42]]
    assert processor.call_args.kwargs["max_pixels"] == 448**2
    assert processor.apply_chat_template.call_args.args[0][0]["content"][1]["text"] == "question"


def mock_runner(monkeypatch):
    monkeypatch.setattr(entry.runner, "require_cuda", Mock())
    monkeypatch.setattr(entry.runner, "check_calibration_inputs", Mock())

    def prepare(args):
        args.output.mkdir(parents=True, exist_ok=True)
        metadata = dict(
            method=args.method,
            model="qwen7b",
            steps=args.steps,
            cal_images=args.cal_images,
            capacity=args.capacity,
            flickr_dir="same",
            smoke=args.smoke,
            calibration_sha256="same",
            learning_rate=0.005,
            rows={"language": [8, 8], "vision": [16, 0], "merger": [16, 0]},
            counts=COUNTS_7B,
            seed=0,
            device=args.device,
            max_pixels=448**2,
        )
        return args.method, None, metadata

    def predict(method, processor, images, prompts, pixels):
        assert len(images) == len(prompts) and images[0].mode == "RGB"
        assert pixels == 448**2
        if method == "P":
            return ["A"] * len(prompts)
        return [("BADC" if "What color?" in p else "AB")[i] for i, p in enumerate(prompts)]

    monkeypatch.setattr(entry.runner, "prepare_w4a4", prepare)
    monkeypatch.setattr(entry, "predict_batch", predict)


@pytest.mark.parametrize("flags", [(), ("--all-rounds",), ("--smoke", "--all-rounds")])
def test_six_method_comparison_from_raw_predictions(questions, monkeypatch, flags):
    mock_runner(monkeypatch)
    for method in METHODS_7B:
        args = args_for(questions, method, *flags)
        entry.run(args)
    output = args.output
    report = compare.summarize(output, questions, smoke=args.smoke)
    assert list(report["methods"]) == list(METHODS_7B)
    if args.smoke:
        assert report["num_rounds"] == 4 and not (output / "comparison.json").exists()
        with pytest.raises(ValueError, match="mode"):
            compare.summarize(output, questions)
        return
    assert report["methods"]["P"]["num_rounds"] == (6 if args.all_rounds else 2)
    assert report["methods"]["legacy"]["accuracy"] == 1
    assert report["p_grid_crest_vs_p_pp"] == (100 if args.all_rounds else 50)
    path = output / "B.json"
    data = json.loads(path.read_text())
    for key, value in [
        ("calibration_sha256", "changed"),
        ("steps", 9),
        ("counts", {}),
        ("generation", {}),
        ("question_sha256", "different"),
        ("circular_eval", not args.all_rounds),
        ("mmbench", {}),
        ("rows", {}),
    ]:
        path.write_text(json.dumps(dict(data, **{key: value})))
        with pytest.raises(ValueError):
            compare.summarize(output, questions)


@pytest.mark.parametrize("mode,circular", [("full", "0"), ("smoke", "1")])
def test_launcher_only_forwards_to_stubs(tmp_path, mode, circular):
    # No real Python interpreter or CUDA invocation is made by this shell test.
    uname = tmp_path / "uname"
    uname.write_text("#!/bin/sh\necho Linux\n")
    stub = tmp_path / "stub"
    stub.write_text('#!/bin/sh\nprintf "%s|" "$@" >> "$CALLS"\necho >> "$CALLS"\n')
    for file in (uname, stub):
        file.chmod(0o755)
    calls = tmp_path / "calls"
    env = dict(
        os.environ,
        PY=str(stub),
        CALLS=str(calls),
        PATH=f"{tmp_path}:{os.environ['PATH']}",
        MMBENCH_TSV="mmbench dev.tsv",
        DEVICE="cuda:3",
        CIRCULAR_EVAL=circular,
        OUTPUT=str(tmp_path / "result dir"),
        MODEL_DIR="model dir",
        FLICKR_DIR="calibration dir",
    )
    subprocess.run(["bash", SCRIPT, mode], cwd=tmp_path, env=env, check=True)
    lines = [line.split("|") for line in calls.read_text().splitlines()]
    assert len(lines) == 7 and [line[3] for line in lines[:6]] == list(METHODS_7B)
    for line in lines[:6]:
        assert line[2] == "qwen25vl_quant.eval_mmbench"
        assert ("--all-rounds" in line) == (circular == "1")
        assert ("--smoke" in line) == (mode == "smoke")
        assert line[line.index("--question-file") + 1] == "mmbench dev.tsv"
        assert line[line.index("--device") + 1] == "cuda:3"
    assert lines[-1][1] == "qwen25vl_quant.compare_7b_mmbench"
    assert ("--smoke" in lines[-1]) == (mode == "smoke")
    assert lines[-1][2].endswith("/smoke/circular" if mode == "smoke" else "/single")
