#!/usr/bin/env bash
set -euo pipefail

baseline_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
gennas_root="${GENNAS_ROOT:-/home/caipira/GENNAS+MANGUE/Mangue_gENNAS_Backup}"

if [[ "${BASELINE_IN_GENNAS_SHELL:-0}" != 1 ]]; then
  export XDG_CACHE_HOME="${BASELINE_NIX_CACHE:-/tmp/baseline-gennas-nix-cache}"
  export BASELINE_IN_GENNAS_SHELL=1
  exec nix develop --offline --no-write-lock-file "path:$gennas_root" \
    --command bash "$baseline_root/scripts/reexecute_gru_no_dropout.sh" "$@"
fi

export TF_USE_LEGACY_KERAS=1
export CUDA_VISIBLE_DEVICES=0
export TF_FORCE_GPU_ALLOW_GROWTH=true
export TF_CPP_MIN_LOG_LEVEL=3
export OMP_NUM_THREADS=1
export TF_NUM_INTRAOP_THREADS=1
export TF_NUM_INTEROP_THREADS=1
export TF_ENABLE_ONEDNN_OPTS=0
export PYTHONDONTWRITEBYTECODE=1
export KERAS_HOME=/tmp/baseline-gennas-keras
export MPLCONFIGDIR=/tmp/baseline-gennas-mpl
cd -- "$baseline_root"
exec "$gennas_root/.venv/bin/python" -u scripts/15_gru_no_dropout.py \
  --gennas-root "$gennas_root" "$@"
