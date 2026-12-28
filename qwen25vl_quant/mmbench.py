"""MMBench dev TSV, cyclic option rotation and question-level scoring."""

from __future__ import annotations

import csv
import hashlib
import json
from collections import defaultdict
from dataclasses import dataclass, replace
from pathlib import Path

from bench_eval.mmbench_common import ALL_OPTIONS, build_question, extract_choice, load_image_from_base64

LETTERS = "".join(ALL_OPTIONS)


@dataclass(frozen=True)
class Question:
    index: int
    image: str
    question: str
    hint: str | None
    options: tuple[str, ...]
    answer: str
    category: str
    l2_category: str


def _parse(row: dict) -> Question:
    def field(key):
        value = (row.get(key) or "").strip()
        return "" if value.lower() == "nan" else value

    index = int(field("index"))
    if index < 0:
        raise ValueError("Question index must be nonnegative")
    options = [field(k) for k in ALL_OPTIONS]
    while options and not options[-1]:
        options.pop()
    if len(options) < 2 or not all(options) or field("E"):
        raise ValueError(f"Question {index}: expected 2–4 consecutive options starting at A")
    answer = field("answer").upper()
    if len(answer) != 1 or answer not in LETTERS[: len(options)]:
        raise ValueError(f"Question {index}: invalid or missing dev answer")
    if not field("question") or not field("image"):
        raise ValueError(f"Question {index}: missing question or image")
    return Question(
        index,
        field("image"),
        field("question"),
        field("hint") or None,
        tuple(options),
        answer,
        field("category") or "unknown",
        field("l2-category") or "unknown",
    )


def read_questions(path: Path, smoke=False) -> tuple[list[Question], str]:
    """Use original questions once, even for TSVs with million-offset rotated copies."""
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(2**20), b""):
            digest.update(chunk)
    rows = {}
    old_limit = csv.field_size_limit(128 * 2**20)  # inline images can exceed csv's 128 KiB default
    try:
        with path.open(encoding="utf-8-sig", newline="") as stream:
            reader = csv.DictReader(stream, delimiter="\t")
            if not {"index", "question", "image", "A", "B", "answer"} <= set(reader.fieldnames or []):
                raise ValueError(
                    "Expected a labelled MMBench dev TSV with index, image, question, A, B, answer"
                )
            for row in reader:
                item = _parse(row)
                if item.index in rows:
                    raise ValueError(f"Duplicate question index {item.index}")
                rows[item.index] = item
                if smoke and len(rows) == 1 and item.index < 1_000_000 and not item.image.isdecimal():
                    break
    finally:
        csv.field_size_limit(old_limit)
    if not rows:
        raise ValueError("Empty MMBench dev TSV")

    questions = []
    for item in rows.values():
        base = rows.get(item.index % 1_000_000)
        if item.index >= 1_000_000 and base is not None:
            # The input can already encode rotated rounds. Reconstruct all rounds from the original.
            valid = any(
                opts == item.options and expected == item.answer
                for _, opts, expected in rotations(base, True)
            )
            if not valid or item.question != base.question or item.image not in (base.image, str(base.index)):
                raise ValueError(f"Inconsistent pre-rotated question {item.index}")
            continue
        if item.image.isdecimal():
            source = rows.get(int(item.image))
            if source is None or source.image.isdecimal():
                raise ValueError(f"Question {item.index}: unresolved image reference")
            item = replace(item, image=source.image)
        # Fail before expensive calibration on corrupt inputs.
        with load_image_from_base64(item.image):
            pass
        questions.append(item)
        if smoke:
            break
    return questions, digest.hexdigest()


def rotations(item: Question, circular: bool):
    n = len(item.options)
    answer = LETTERS.index(item.answer)
    for offset in range(n if circular else 1):
        yield offset, item.options[offset:] + item.options[:offset], LETTERS[(answer - offset) % n]


def prompts(item: Question, circular: bool):
    for offset, options, expected in rotations(item, circular):
        prompt = build_question({"hint": item.hint, "question": item.question}, list(options), True)
        yield dict(
            question_id=item.index,
            round=offset,
            prompt=prompt,
            expected=expected,
            category=item.category,
            l2_category=item.l2_category,
        )


def grade(item: Question, spec: dict, text: str) -> dict:
    choice = extract_choice(text, LETTERS[: len(item.options)])
    return dict(spec, text=text, choice=choice, correct=choice == spec["expected"])


def score(questions: list[Question], predictions: Path, circular: bool) -> dict:
    """Rebuild every prompt and grade from raw text. Refuse partial or misaligned runs."""
    per_category = defaultdict(list)
    per_l2 = defaultdict(list)
    correct = unparsed = rounds = 0
    with predictions.open(encoding="utf-8") as stream:
        for item in questions:
            passed = True
            for spec in prompts(item, circular):
                line = next(stream, None)
                if not line:
                    raise ValueError(f"Missing prediction for question {item.index}, round {spec['round']}")
                record = json.loads(line)
                if record != grade(item, spec, record["text"]):
                    raise ValueError(
                        f"Inconsistent prediction for question {item.index}, round {spec['round']}"
                    )
                rounds += 1
                unparsed += record["choice"] is None
                passed = passed and record["correct"]
            per_category[item.category].append(passed)
            per_l2[item.l2_category].append(passed)
            correct += passed
        if next(stream, None) is not None:
            raise ValueError("Unexpected extra MMBench predictions")
    return dict(
        num_questions=len(questions),
        num_rounds=rounds,
        num_correct=correct,
        num_unparsed_outputs=unparsed,
        accuracy=correct / len(questions),
        per_category={k: sum(v) / len(v) for k, v in sorted(per_category.items())},
        per_l2_category={k: sum(v) / len(v) for k, v in sorted(per_l2.items())},
    )
