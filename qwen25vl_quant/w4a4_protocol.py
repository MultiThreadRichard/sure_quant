"""Shared method names, dataset preparation and result schema for W4A4 runs."""

from pathlib import Path

# Evaluation order matters: the baseline is reported first.
INDEPENDENT = ("legacy", "grid_crest", "grid_crest_ls")
JOINT = ("B", "P", "P+grid_crest")
METHODS_7B = (*INDEPENDENT, *JOINT)
# MMBench-only extensions. Existing six-method MME/PPL comparisons stay unchanged.
P_REFINEMENTS = {
    "P-AdaptiveLS": {"base": "P", "criterion": "balanced_relative_mse", "min_gain": 0.01, "max_fraction": 0.5},
}
MMBENCH_ALL = (*METHODS_7B, *P_REFINEMENTS)
COUNTS_7B = {"language": 196, "vision": 160, "merger": 2}


def wiki_tokens(processor, path: Path):
    import pyarrow.parquet as pq

    rows = pq.read_table(path, columns=["text"])["text"].to_pylist()
    ids = processor.tokenizer("\n\n".join(rows), add_special_tokens=False, return_tensors="pt").input_ids[0]
    if ids.numel() < 2:
        raise ValueError("WikiText contains fewer than two tokens")
    return ids


def comparison_row(result: dict, baseline: dict | None) -> dict:
    """Report absolute scores and signed changes from the legacy run."""
    row = {"ppl": result["ppl"], **{key: result["mme"][key] for key in ("perception", "cognition", "total")}}
    if result["method"] == "legacy":
        baseline = row
    if baseline is None:
        raise ValueError("Expected legacy results before comparing another method")
    for key in ("ppl", "total"):
        row[f"{key}_delta_vs_legacy"] = row[key] - baseline[key]
    return row
