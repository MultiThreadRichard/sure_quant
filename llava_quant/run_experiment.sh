#!/usr/bin/env bash
# Shared LLaVA launcher. Legacy wrappers retain the background default.
set -euo pipefail
cd "$(dirname "$0")/.."
mode=${1:?Usage: run_experiment.sh best|grid-all|grid-llm [CLI options]}
shift
module=llava_quant.grid_search.llava_quant_calib_wa_grid_search
args=(-m "$module")
case "$mode" in
    best)
        args=(-m llava_quant.llava_quant_calib_wa)
        log=llava_quant/log.out
        if [[ -n "${OUTPUT:-}" ]]; then args+=(--output-dir "$OUTPUT"); fi
        ;;
    grid-all|grid-llm)
        if [[ "$mode" == grid-all ]]; then
            scope=all
            out=runs/all_w4a16
            args+=(--quantize-vision --quantize-mm-proj)
        else
            scope=llm
            out=runs/w4a16_language_only
            args+=(--no-quantize-vision --no-quantize-mm-proj)
        fi
        log="llava_quant/grid_search/grid_search_${scope}_w4a16.log"
        args+=(--mode grid --quantize-language --quantize-weight --no-quantize-activation
               --output-dir "${OUTPUT:-$PWD/$out}")
        ;;
    *) echo "Unknown LLaVA mode: $mode" >&2; exit 2 ;;
esac
cmd=("${PY:-python3}" "${args[@]}" "$@")
if [[ "${BACKGROUND:-0}" == 1 ]]; then
    log=${LOG:-$log}
    mkdir -p "$(dirname "$log")"
    nohup "${cmd[@]}" >"$log" 2>&1 &
    echo "Started $mode pid=$! log=$log"
else
    exec "${cmd[@]}"
fi
