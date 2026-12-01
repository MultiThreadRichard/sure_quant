#!/usr/bin/env bash
# One W8A8 item of design-bittype 8.17 for a given format: full calibration (scope all) then MMBench.
# Usage: ./run_bittype_single.sh <fmt>   (fmt: fp8 | bfp8 | int8 | mxfp8 | mxfp4 | nvfp4)
# GPU is set by the caller (CUDA_VISIBLE_DEVICES). Finished steps are skipped on re-run.
set -uo pipefail
PIPELINE="$(cd "$(dirname "$0")" && pwd)"
cd "$PIPELINE" || exit 1
PY=/opt/conda/envs/vlm_lab/bin/python
CKPT=/home/ecnu01/workspace/models/llava-1.5-7b-hf
STATUS="$PIPELINE/runs/bittype_test/status.txt"
fmt="${1:?usage: $0 <fmt>}"
name="llava_all_wa_${fmt}"
ckpt_dir="runs/checkpoint/$name"
out_dir="runs/bittype_test/$name"
mkdir -p "$out_dir"
echo "[$(date '+%F %T')] start $name (W8A8, scope all, GPU ${CUDA_VISIBLE_DEVICES:-?})" >> "$STATUS"

if [ ! -f "$ckpt_dir/k128_lowbit.pt" ]; then
    if "$PY" stage1_lowbit.py --arch llava --checkpoint "$CKPT" --fmt "$fmt" --scope all --quantize-activation \
            --device cuda --output-dir "$ckpt_dir" > "$out_dir/stage1.log" 2>&1; then
        echo "[$(date '+%F %T')] calibration ok $name" >> "$STATUS"
    else
        echo "[$(date '+%F %T')] calibration FAILED $name (see $out_dir/stage1.log)" >> "$STATUS"
        exit 1
    fi
else
    echo "[$(date '+%F %T')] calibration skipped (exists) $name" >> "$STATUS"
fi

if [ ! -f "$out_dir/metrics_$name.json" ]; then
    if "$PY" bench/mmbench_eval.py --model-type quantized --model-path "$ckpt_dir" --tag "$name" \
            --output-dir "$out_dir" --all-rounds --device-map cuda > "$out_dir/mmbench.log" 2>&1; then
        echo "[$(date '+%F %T')] mmbench ok $name" >> "$STATUS"
    else
        echo "[$(date '+%F %T')] mmbench FAILED $name (see $out_dir/mmbench.log)" >> "$STATUS"
        exit 1
    fi
else
    echo "[$(date '+%F %T')] mmbench skipped (exists) $name" >> "$STATUS"
fi
echo "[$(date '+%F %T')] done $name" >> "$STATUS"
