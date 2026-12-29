#!/usr/bin/env bash
# Keep both methods of each pair on the same physical card. Optionally reuse a complete seed-zero pair.
set -euo pipefail
cd "$(dirname "$0")/.."
[[ $(uname -s) == Linux ]] || exit 2
(( $# <= 2 )) || exit 2
mode=${1:-full}
action=${2:-run}
[[ $mode == full || $mode == smoke ]] && [[ $action == run || $action == compare ]] || exit 2
: "${MMBENCH_TSV:?Set the labelled MMBench dev TSV}"
if [[ $action == run ]]; then
    : "${MODEL_DIR:?}" "${FLICKR_DIR:?}"
fi
root=${LOG_ROOT:-logs}
day=${RUN_DATE:-$(date +%F)}
py=${PY:-python3}
[[ $day =~ ^[0-9]{4}-[0-9]{2}-[0-9]{2}$ ]] || exit 2
reuse=0
if [[ -n "${P_ZERO:-}" || -n "${ADAPTIVE_ZERO:-}" ]]; then
    : "${P_ZERO:?Set both seed-zero directories}" "${ADAPTIVE_ZERO:?Set both seed-zero directories}"
    reuse=1
else
    P_ZERO="$root/P_$day/seed_0"
    ADAPTIVE_ZERO="$root/P-AdaptiveLS_$day/seed_0"
fi
opts=()
suffix=circular
if [[ $mode == smoke ]]; then opts+=(--smoke); suffix=smoke/circular; fi
report="$root/P-AdaptiveLS_$day/paired/$suffix"
mkdir -p "$report"
compare() {
    "$py" -m qwen25vl_quant.compare_paired_seeds --root "$root" --date "$day" \
        --p-zero "$P_ZERO" --adaptive-zero "$ADAPTIVE_ZERO" --question-file "$MMBENCH_TSV" \
        "${opts[@]}" "$@" 2>&1 | tee -a "$report/compare.log"
}
run_pair() {
    local seed=$1 method out dir
    for method in P P-AdaptiveLS; do
        out="$root/${method}_$day/seed_$seed"
        dir="$out/$suffix"
        mkdir -p "$dir"
        echo "start=$(date -Is) method=$method seed=$seed GPU=$CUDA_VISIBLE_DEVICES" | tee -a "$dir/$method.log"
        "$py" -u -m qwen25vl_quant.eval_mmbench "$method" --row-seed "$seed" --all-rounds \
            --model-dir "$MODEL_DIR" --flickr-dir "$FLICKR_DIR" --question-file "$MMBENCH_TSV" \
            --device cuda:0 --output "$out" "${opts[@]}" 2>&1 | tee -a "$dir/$method.log"
        echo "finished=$(date -Is) method=$method seed=$seed" | tee -a "$dir/$method.log"
    done
}
if [[ $action == run ]]; then
    ids=${GPU_IDS:-0}
    [[ $ids =~ ^[0-9]+(,[0-9]+)?$ ]] || exit 2
    IFS=, read -ra devices <<< "$ids"
    if (( ! reuse )); then
        CUDA_VISIBLE_DEVICES="${devices[0]}" run_pair 0
    fi
    compare --zero-only
    if (( ${#devices[@]} == 1 )); then
        export CUDA_VISIBLE_DEVICES="$ids"
        run_pair 1
        run_pair 2
    else
        [[ ${devices[0]} != "${devices[1]}" ]] || exit 2
        (export CUDA_VISIBLE_DEVICES="${devices[0]}"; run_pair 1) & a=$!
        (export CUDA_VISIBLE_DEVICES="${devices[1]}"; run_pair 2) & b=$!
        rc=0
        wait "$a" || rc=$?
        wait "$b" || rc=$?
        (( rc == 0 )) || exit "$rc"
    fi
fi
compare
