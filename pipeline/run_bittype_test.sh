#!/usr/bin/env bash
# LLaVA full calibration (scope all, W*A* = W8A8 / W4A4) and MMBench, in the order of design-bittype 8.17.2.
# GPU: physical device 2 only (CUDA_VISIBLE_DEVICES=2, so "cuda" inside the process is that device).
# Failures are logged and the next item runs. Finished steps are skipped on re-run.
set -uo pipefail

PIPELINE="$(cd "$(dirname "$0")" && pwd)"
cd "$PIPELINE" || exit 1
PY=/opt/conda/envs/vlm_lab/bin/python
export CUDA_VISIBLE_DEVICES=2
CKPT=/home/ecnu01/workspace/models/llava-1.5-7b-hf
ROOT="$PIPELINE/runs/bittype_test"
STATUS="$ROOT/status.txt"
mkdir -p "$ROOT"

run_one() {
    local index="$1" fmt="$2"
    local name="llava_all_wa_${fmt}"
    local ckpt_dir="runs/checkpoint/$name"
    local out_dir="runs/bittype_test/$name"
    mkdir -p "$out_dir"
    echo "[$(date '+%F %T')] start #$index $name" >> "$STATUS"

    if [ ! -f "$ckpt_dir/k128_lowbit.pt" ]; then
        if "$PY" stage1_lowbit.py --arch llava --checkpoint "$CKPT" --fmt "$fmt" --scope all --quantize-activation \
                --device cuda --output-dir "$ckpt_dir" > "$out_dir/stage1.log" 2>&1; then
            echo "[$(date '+%F %T')] calibration ok #$index $name" >> "$STATUS"
        else
            echo "[$(date '+%F %T')] calibration FAILED #$index $name (see $out_dir/stage1.log)" >> "$STATUS"
            return 1
        fi
    else
        echo "[$(date '+%F %T')] calibration skipped (exists) #$index $name" >> "$STATUS"
    fi

    if [ ! -f "$out_dir/metrics_$name.json" ]; then
        if "$PY" bench/mmbench_eval.py --model-type quantized --model-path "$ckpt_dir" --tag "$name" \
                --output-dir "$out_dir" --all-rounds --device-map cuda > "$out_dir/mmbench.log" 2>&1; then
            echo "[$(date '+%F %T')] mmbench ok #$index $name" >> "$STATUS"
        else
            echo "[$(date '+%F %T')] mmbench FAILED #$index $name (see $out_dir/mmbench.log)" >> "$STATUS"
            return 1
        fi
    else
        echo "[$(date '+%F %T')] mmbench skipped (exists) #$index $name" >> "$STATUS"
    fi
    echo "[$(date '+%F %T')] done #$index $name" >> "$STATUS"
}

run_one 1 int8 || true
run_one 2 mxfp8 || true
run_one 3 mxfp4 || true
run_one 4 nvfp4 || true
echo "[$(date '+%F %T')] sequence finished" >> "$STATUS"
