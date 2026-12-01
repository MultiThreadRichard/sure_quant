#!/usr/bin/env bash
# Stage-2 inference (stage2_lowbit.py, default images) for every W8A8 / W4A4 LLaVA checkpoint, one after another.
# Models: runs/checkpoint/llava_all_wa_<fmt>. Logs and answers: runs/bittype_test/llava-stage2-all/.
set -uo pipefail
PIPELINE="$(cd "$(dirname "$0")" && pwd)"
cd "$PIPELINE" || exit 1
PY=/opt/conda/envs/vlm_lab/bin/python
export CUDA_VISIBLE_DEVICES=2
OUT="$PIPELINE/runs/bittype_test/llava-stage2-all"
STATUS="$OUT/status.txt"
mkdir -p "$OUT"
for fmt in int8 mxfp8 mxfp4 nvfp4 fp8 bfp8; do
    name="llava_all_wa_${fmt}"
    echo "[$(date '+%F %T')] start $name" >> "$STATUS"
    if "$PY" stage2_lowbit.py --model-dir "runs/checkpoint/$name" --device cuda \
            --max-new-tokens 128 --output-json "$OUT/answers_${name}.json" > "$OUT/stage2_${name}.log" 2>&1; then
        echo "[$(date '+%F %T')] ok $name" >> "$STATUS"
    else
        echo "[$(date '+%F %T')] FAILED $name (see $OUT/stage2_${name}.log)" >> "$STATUS"
    fi
done
echo "[$(date '+%F %T')] all finished" >> "$STATUS"
