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
ROUND_STRIDE = 1_000_000
Round = tuple[tuple[str, ...], str]  # displayed options, displayed answer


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
    supplied_rounds: tuple[Round, ...] = ()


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
    finally:
        csv.field_size_limit(old_limit)
    if not rows:
        raise ValueError("Empty MMBench dev TSV")

    groups = defaultdict(list)
    for item in rows.values():
        base = rows.get(item.index % ROUND_STRIDE, item)
        if item.index != base.index:
            if (
                item.question != base.question
                or item.hint != base.hint
                or item.image not in (base.image, str(base.index))
            ):
                raise ValueError(f"Inconsistent pre-rotated question {item.index}: question, hint or image")
        groups[base.index].append(item)

    questions = []
    for index, group in groups.items():
        item = rows[index]
        if len(group) > 1:
            item = replace(item, supplied_rounds=_validated_rounds(item, group))
        if item.image.isdecimal():
            source = rows.get(int(item.image))
            if source is None or source.image.isdecimal():
                raise ValueError(f"Question {item.index}: unresolved image reference")
            item = replace(item, image=source.image)
        # Validate the entire TSV even in smoke mode, before loading the model.
        with load_image_from_base64(item.image):
            pass
        questions.append(item)
    return questions[:1] if smoke else questions, digest.hexdigest()


def _cycle(item: Question, width: int) -> list[Round]:
    """Rotate a prefix of the options, leaving the suffix and its answer positions fixed."""
    moving, fixed = item.options[:width], item.options[width:]
    answer = LETTERS.index(item.answer)
    return [
        (moving[i:] + moving[:i] + fixed, LETTERS[(answer - i) % width] if answer < width else item.answer)
        for i in range(width)
    ]


def _validated_rounds(base: Question, group: list[Question]) -> tuple[Round, ...]:
    # MMBench dev includes ABCD -> CABD -> BCAD as well as full four-way cycles.
    # Use the actual TSV order. Only fill missing rotations for partially expanded inputs.
    group.sort(key=lambda row: row.index)
    supplied = [(row.options, row.answer) for row in group]
    n = len(base.options)
    for width in [4, 3] if n == 4 else [n]:
        remaining = _cycle(base, width)
        for pair in supplied:
            if pair not in remaining:
                break
            remaining.remove(pair)
        else:
            return tuple(supplied + remaining)
    raise ValueError(
        f"Inconsistent pre-rotated question group {[row.index for row in group]}: options or answer"
    )


def rotations(item: Question, circular: bool):
    rounds = item.supplied_rounds or _cycle(item, len(item.options))
    for offset, (options, answer) in enumerate(rounds if circular else rounds[:1]):
        yield offset, options, answer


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
