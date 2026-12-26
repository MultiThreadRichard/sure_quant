#!/usr/bin/env bash
# Linux CUDA only. Paths passed to this script are relative to the repo root.
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ "$(uname -s)" != Linux ]]; then
    echo "7B W4A4 requires Linux CUDA" >&2
    exit 2
fi
PY=${PY:-python3}
mode="${1:-full}"
case "$mode" in
    smoke|full) ;;
    *) echo "Usage: $0 [smoke|full]" >&2; exit 2 ;;
esac
: "${WIKI:?Set WIKI to WikiText-2 raw test parquet}"
: "${MME_DIR:?Set MME_DIR to the MME parquet directory}"
out="${OUTPUT:-output/qwen7b_w4a4}"
args=(--wiki "$WIKI" --mme-dir "$MME_DIR" --device "${DEVICE:-cuda:0}" --output "$out")
if [[ -n "${MODEL_DIR:-}" ]]; then args+=(--model-dir "$MODEL_DIR"); fi
if [[ -n "${FLICKR_DIR:-}" ]]; then args+=(--flickr-dir "$FLICKR_DIR"); fi
if [[ "$mode" == smoke ]]; then
    args+=(--smoke)
    logs="$out/smoke"
else
    logs="$out"
fi
mkdir -p "$logs"
for method in legacy grid_crest grid_crest_ls B P P+grid_crest; do
    "$PY" -u -m qwen25vl_quant.eval_7b_w4a4 "$method" "${args[@]}" 2>&1 | tee "$logs/$method.log"
done
if [[ "$mode" == full ]]; then
    "$PY" -m qwen25vl_quant.compare_7b_w4a4 "$out"
fi
