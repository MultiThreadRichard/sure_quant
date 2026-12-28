#!/usr/bin/env bash
# Six isolated Qwen2.5-VL-7B W4A4 processes on the same MMBench dev TSV.
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ "$(uname -s)" != Linux ]]; then
    echo "7B MMBench requires Linux CUDA" >&2
    exit 2
fi

usage() {
    echo "Usage: $0 [full|smoke] [--all-rounds|--no-all-rounds]" >&2
    exit 2
}

mode=full
case "${1:-}" in
    full|smoke) mode=$1; shift ;;
esac
if (( $# > 1 )); then usage; fi
circular=${CIRCULAR_EVAL:-0}
case "${1:-}" in
    --all-rounds|--circular-eval) circular=1 ;;
    --no-all-rounds|--no-circular-eval) circular=0 ;;
    "") ;;
    *) usage ;;
esac
: "${MMBENCH_TSV:?Set MMBENCH_TSV to a labelled MMBench dev TSV}"
PY=${PY:-python3}
out=${OUTPUT:-output/qwen7b_mmbench}
folder="$out"
args=(--question-file "$MMBENCH_TSV" --output "$out" --device "${DEVICE:-cuda:0}")
compare=(--question-file "$MMBENCH_TSV")
if [[ -n "${MODEL_DIR:-}" ]]; then args+=(--model-dir "$MODEL_DIR"); fi
if [[ -n "${FLICKR_DIR:-}" ]]; then args+=(--flickr-dir "$FLICKR_DIR"); fi
if [[ "$mode" == smoke ]]; then
    args+=(--smoke)
    compare+=(--smoke)
    folder="$folder/smoke"
fi
case "$circular" in
    0) folder="$folder/single" ;;
    1) folder="$folder/circular"; args+=(--all-rounds) ;;
    *) echo "CIRCULAR_EVAL must be 0 or 1" >&2; exit 2 ;;
esac
mkdir -p "$folder"
for method in legacy grid_crest grid_crest_ls B P P+grid_crest; do
    "$PY" -u -m qwen25vl_quant.eval_mmbench "$method" "${args[@]}" 2>&1 | tee "$folder/$method.log"
done
"$PY" -m qwen25vl_quant.compare_7b_mmbench "$folder" "${compare[@]}"
