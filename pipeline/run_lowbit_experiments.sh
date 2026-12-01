#!/usr/bin/env bash
# Low-bit experiments (design-bittype.md 8.9 order): calibrate + quantize, then MMBench, one config at a time.
# GPU: physical device 1 only (CUDA_VISIBLE_DEVICES=1, so "cuda" inside the process is that device).
# Everything is written under pipeline/. Finished steps are skipped on re-run.
set -uo pipefail

PIPELINE="$(cd "$(dirname "$0")" && pwd)"
cd "$PIPELINE" || exit 1

PY=/opt/conda/envs/vlm_lab/bin/python
export CUDA_VISIBLE_DEVICES=1

LOG_DIR="$PIPELINE/runs/dev/lowbit/logs"
STATUS="$LOG_DIR/status.txt"
mkdir -p "$LOG_DIR"

LLAVA_CKPT=/home/ecnu01/workspace/models/llava-1.5-7b-hf
QWEN_CKPT=/home/ecnu01/workspace/models/Qwen2.5-VL-7B-Instruct

run_one() {
    local arch="$1" ckpt="$2" fmt="$3" scope="$4"
    local name="${arch}_${fmt}_${scope}"
    local ckpt_dir="runs/checkpoint/$name"
    local eval_dir="runs/dev/lowbit/$name"

    echo "[$(date '+%F %T')] start $name" >> "$STATUS"

    if [ ! -f "$ckpt_dir/lowbit.pt" ]; then
        if "$PY" stage1_lowbit.py --arch "$arch" --checkpoint "$ckpt" --fmt "$fmt" --scope "$scope" \
                --device cuda --output-dir "$ckpt_dir" > "$LOG_DIR/stage1_$name.log" 2>&1; then
            echo "[$(date '+%F %T')] stage1 ok $name" >> "$STATUS"
        else
            echo "[$(date '+%F %T')] stage1 FAILED $name (see $LOG_DIR/stage1_$name.log)" >> "$STATUS"
            return 1
        fi
    else
        echo "[$(date '+%F %T')] stage1 skipped (exists) $name" >> "$STATUS"
    fi

    if [ ! -f "$eval_dir/metrics_lowbit.json" ]; then
        if "$PY" bench/mmbench_eval.py --model-type quantized --model-path "$ckpt_dir" --tag lowbit \
                --output-dir "$eval_dir" --all-rounds --device-map cuda > "$LOG_DIR/mmbench_$name.log" 2>&1; then
            echo "[$(date '+%F %T')] mmbench ok $name" >> "$STATUS"
        else
            echo "[$(date '+%F %T')] mmbench FAILED $name (see $LOG_DIR/mmbench_$name.log)" >> "$STATUS"
            return 1
        fi
    else
        echo "[$(date '+%F %T')] mmbench skipped (exists) $name" >> "$STATUS"
    fi
    echo "[$(date '+%F %T')] done $name" >> "$STATUS"
}

# 8.9 table order: LLaVA first, then Qwen; within each model int8, mxfp8, mxfp4; language before all.
for config in \
    "llava $LLAVA_CKPT int8 language" \
    "llava $LLAVA_CKPT int8 all" \
    "llava $LLAVA_CKPT mxfp8 language" \
    "llava $LLAVA_CKPT mxfp8 all" \
    "llava $LLAVA_CKPT mxfp4 language" \
    "llava $LLAVA_CKPT mxfp4 all" \
    "qwen25vl $QWEN_CKPT int8 language" \
    "qwen25vl $QWEN_CKPT int8 all" \
    "qwen25vl $QWEN_CKPT mxfp8 language" \
    "qwen25vl $QWEN_CKPT mxfp8 all" \
    "qwen25vl $QWEN_CKPT mxfp4 language" \
    "qwen25vl $QWEN_CKPT mxfp4 all"; do
    # shellcheck disable=SC2086
    run_one $config || true
done

echo "[$(date '+%F %T')] sequence finished" >> "$STATUS"
