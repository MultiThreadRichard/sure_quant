#!/usr/bin/env bash
set -euo pipefail
export BACKGROUND=${BACKGROUND:-1} PY=${PY:-python3}
exec bash "$(dirname "$0")/run_experiment.sh" best "$@"
