#!/usr/bin/env bash
# Calibrate one Qwen2.5-VL-7B variant (B_all or P_all) into runs/<NAME>/rot.pt.
# Usage: [DEV=cuda:1] [PY=python] run_calib.sh <B|P> [NAME] [extra calibrate.py args]
#   run_calib.sh B                       # full B_all  -> runs/B_all
#   run_calib.sh P                       # full P_all  -> runs/P_all
#   run_calib.sh P smoke_P --cal-images 4 --val-images 2 --device cuda:1   # smoke (explicit args override DEV)
set -euo pipefail
cd "$(dirname "$0")"
VARIANT=${1:?usage: run_calib.sh <B|P> [NAME] [extra args]}
NAME=${VARIANT}_all
shift
if [[ $# -gt 0 && "$1" != -* ]]; then
    NAME=$1
    shift
fi
DEV=${DEVICE:-${DEV:-cuda:1}}
if [[ -z "${PY:-}" && -x /opt/conda/envs/vlm_lab/bin/python ]]; then
    PY=/opt/conda/envs/vlm_lab/bin/python
fi
PY=${PY:-python3}
export PYTHONDONTWRITEBYTECODE=1 ALLOW_SHARED_GPU=1
mkdir -p logs
LOG=logs/calib_${NAME}.log
echo "== $(date '+%F %T') calibrate variant=$VARIANT name=$NAME device=$DEV args=$*"
RC=0
"$PY" calibrate.py --variant "$VARIANT" --name "$NAME" --device "$DEV" "$@" > "$LOG" 2>&1 || RC=$?
echo "   calibrate $NAME rc=$RC  (log: $LOG)"
exit $RC
