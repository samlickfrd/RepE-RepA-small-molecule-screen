#!/usr/bin/env bash
set -eo pipefail
set +u
action="${1:?Stage required}"
source "$HOME/miniforge3-security-26.9.4-1/etc/profile.d/conda.sh"
conda activate "$HOME/.conda/envs/repe"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1
export TMPDIR="${SLURM_TMPDIR:-/tmp}"
if [[ "$action" == work ]]; then
  module load gcc/14.2.0 cuda/12.8
fi
exec python "$HOME/boltz_affinity_tail_tool/recover.py" "$action"
