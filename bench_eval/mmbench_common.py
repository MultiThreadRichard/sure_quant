"""Model-independent MMBench prompt construction, image decoding and local letter scoring."""

import base64
import io
import math
import re
from typing import Any

from PIL import Image

ALL_OPTIONS = ("A", "B", "C", "D")
SINGLE_PRED_SUFFIX = "Answer with the option's letter from the given choices directly."

# Ordered most-specific first. Applied to the uppercased output.
_CHOICE_PATTERNS = (
    re.compile(r"^\s*\(?([A-D])\)?\s*[.:,\-]?\s*$"),  # a bare "B" / "B." / "(B)"
    re.compile(r"ANSWER\s*(?:IS|:|\s)\s*\(?([A-D])\b"),  # "the answer is B"
    re.compile(r"^\s*\(?([A-D])\)?\s*[.:)]"),  # "B. because ..." / "(B) ..."
    re.compile(r"\bOPTION\s*\(?([A-D])\b"),  # "option B is correct"
)


def is_none(value: Any) -> bool:
    """Mirror ShareGPT4V's blank/NaN option test."""
    if value is None:
        return True
    if isinstance(value, float) and math.isnan(value):
        return True
    if isinstance(value, str) and value.lower() in {"nan", "none"}:
        return True
    return False


def get_options(row: Any) -> list[str]:
    """Collect consecutive non-blank A/B/C/D values (some rows have only 2-3)."""
    options = []
    for option in ALL_OPTIONS:
        value = row[option]
        if is_none(value):
            break
        options.append(value)
    return options


def load_image_from_base64(encoded: str) -> Image.Image:
    """Decode the TSV's inline base64 JPEG into an RGB PIL image."""
    payload = encoded.strip()
    if payload.startswith("data:"):  # tolerate a data-URI prefix
        payload = payload.split(",", 1)[1]
    with Image.open(io.BytesIO(base64.b64decode(payload))) as image:
        return image.convert("RGB")


def build_question(row: Any, options: list[str], single_pred_prompt: bool) -> str:
    """Assemble the question text exactly as the reference eval does.

    The image placeholder is *not* included here: the model inserts it via
    the chat template, so adding it would emit two image tokens for one image.
    """
    question = row["question"]
    hint = row["hint"]
    if not is_none(hint):
        question = f"{hint}\n{question}"
    for letter, option in zip(ALL_OPTIONS, options):
        question = f"{question}\n{letter}. {option}"
    if single_pred_prompt:
        question = f"{question}\n{SINGLE_PRED_SUFFIX}"
    return question


def extract_choice(text: str, valid_letters: str) -> str | None:
    """Best-effort extraction of the chosen letter from a generated answer."""
    stripped = text.strip()
    if not stripped:
        return None
    upper = stripped.upper()
    if len(upper) == 1 and upper in valid_letters:
        return upper
    for pattern in _CHOICE_PATTERNS:
        match = pattern.search(upper)
        if match and match.group(1) in valid_letters:
            return match.group(1)
    # Final fallback, restricted to short outputs: there a standalone letter is
    # almost certainly the answer, while in a long rambling answer it is usually
    # an article and guessing would silently corrupt the score.
    if len(stripped) <= 32:
        match = re.search(r"\b([A-D])\b", upper)
        if match and match.group(1) in valid_letters:
            return match.group(1)
    return None
