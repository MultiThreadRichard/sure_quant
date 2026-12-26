#!/usr/bin/env bash
# lmms-eval (five benchmarks, scope=all, 358 fake-quant linears) for runs/<NAME>/rot.pt.
# Usage: [DEV=cuda:1] [PY=python] run_eval.sh <NAME> [LIMIT]
#   run_eval.sh B_all                # full evaluation -> results/lmms/B_all
#   run_eval.sh P_all                # full evaluation -> results/lmms/P_all
#   run_eval.sh smoke_P 20           # smoke: first 20 samples per task -> results/lmms/smoke_P_limit20
# Benchmarks: SEEDBench, ScienceQA-IMG, TextVQA (val), DocVQA (val), OCRBench.
set -euo pipefail
cd "$(dirname "$0")"
NAME=${1:?usage: run_eval.sh <NAME> [LIMIT]}
LIMIT=${2:-}
DEV=${DEVICE:-${DEV:-cuda:1}}
if [[ -z "${PY:-}" && -x /opt/conda/envs/vlm_lab/bin/python ]]; then
    PY=/opt/conda/envs/vlm_lab/bin/python
fi
PY=${PY:-python3}
ROOT=$(cd ../.. && pwd)
TASKS=seedbench,scienceqa_img,textvqa_val,docvqa_val,ocrbench
export HF_HOME="${HF_HOME:-$ROOT/data/hf_cache}" HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"
export PYTHONDONTWRITEBYTECODE=1 ALLOW_SHARED_GPU=1
TAG=${NAME}${LIMIT:+_limit$LIMIT}
OUT=results/lmms/$TAG
mkdir -p "$OUT" logs
LOG=logs/lmms_${TAG}.log
[ -f "runs/$NAME/rot.pt" ] || { echo "missing runs/$NAME/rot.pt" >&2; exit 2; }
echo "== $(date '+%F %T') lmms $NAME scope=all limit=${LIMIT:-all} device=$DEV"
extra=(--log_samples)
if [[ -n "$LIMIT" ]]; then extra+=(--limit "$LIMIT"); fi
RC=0
"$PY" run_lmms.py eval --model qwen_bc_fakeq \
  --model_args "rot=$PWD/runs/$NAME/rot.pt,device=$DEV,scope=all" \
  --tasks "$TASKS" --batch_size 1 --seed 42 "${extra[@]}" \
  --output_path "$OUT" > "$LOG" 2>&1 || RC=$?
# lmms-eval can log an error and still exit 0; treat such runs as failed
if grep -Eq "Error during evaluation|Traceback" "$LOG"; then RC=1; fi
echo "   lmms $TAG rc=$RC  (log: $LOG, output: $OUT)"
exit $RC
