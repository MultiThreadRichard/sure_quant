#!/usr/bin/env bash
# X1 and X2 run concurrently on GPU 1 and GPU 3; X3 starts on GPU 1 after X1 finishes.
set -u

PIPELINE="$(cd "$(dirname "$0")/../.." && pwd)"
LOG_DIR="$PIPELINE/runs/dev/w4a4_v2/calib_data"
STAMP="$(date +%Y%m%d_%H%M%S)"
mkdir -p "$LOG_DIR"
cd "$PIPELINE" || exit 1

run_variant() {
    local gpu="$1" variant="$2"
    CUDA_VISIBLE_DEVICES="$gpu" python -u tests/exp-calib-data/run_calib_mix.py --variant "$variant" \
        > "$LOG_DIR/calibrate_llava_w4a4_v2_asym_${variant}_${STAMP}.log" 2>&1 < /dev/null
    echo "$variant gpu=$gpu exit=$?"
}

( run_variant 1 X1; run_variant 1 X3 ) &
run_variant 3 X2 &
wait
echo "all variants finished"
