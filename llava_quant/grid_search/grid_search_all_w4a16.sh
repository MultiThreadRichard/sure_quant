#!/usr/bin/env bash
set -euo pipefail
export BACKGROUND=${BACKGROUND:-1} PY=${PY:-python}
exec bash "$(dirname "$0")/../run_experiment.sh" grid-all "$@"
