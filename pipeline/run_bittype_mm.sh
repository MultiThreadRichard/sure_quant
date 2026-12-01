#!/usr/bin/env bash
# Usage: ./run_bittype_mm.sh <mmniah|mmlb>
# Runs bench/mmniah_eval.py or bench/mmlb_eval.py (default settings, baseline included) for each W8A8 / W4A4
# checkpoint in runs/checkpoint, one after another. Logs and result JSON: runs/bittype_test/llava-bittype-mm/.
set -uo pipefail
bench="${1:?usage: $0 <mmniah|mmlb>}"
PIPELINE="$(cd "$(dirname "$0")" && pwd)"
cd "$PIPELINE" || exit 1
PY=/opt/conda/envs/vlm_lab/bin/python
export CUDA_VISIBLE_DEVICES=2
OUT="$PIPELINE/runs/bittype_test/llava-bittype-mm"
STATUS="$OUT/status_${bench}.txt"
mkdir -p "$OUT"
for fmt in int8 mxfp8 mxfp4 nvfp4 fp8 bfp8; do
    name="llava_all_wa_${fmt}"
    echo "[$(date '+%F %T')] start $name" >> "$STATUS"
    if "$PY" "bench/${bench}_eval.py" --model-path "runs/checkpoint/$name" \
            --output "$OUT/${bench}_${name}.json" > "$OUT/${bench}_${name}.log" 2>&1; then
        echo "[$(date '+%F %T')] ok $name" >> "$STATUS"
    else
        echo "[$(date '+%F %T')] FAILED $name (see $OUT/${bench}_${name}.log)" >> "$STATUS"
    fi
done
echo "[$(date '+%F %T')] all finished" >> "$STATUS"
