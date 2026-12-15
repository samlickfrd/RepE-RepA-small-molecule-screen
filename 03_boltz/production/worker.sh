#!/usr/bin/env bash
set -eo pipefail
set +u
action="${1:?Stage required}"
shift
source "$HOME/miniforge3-security-26.9.4-1/etc/profile.d/conda.sh"
conda activate "$HOME/.conda/envs/repe"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1
export TMPDIR="${SLURM_TMPDIR:-/tmp}"
if [[ "$action" == gpu || "$action" == gpu-offset ]]; then
  module load gcc/14.2.0 cuda/12.8
fi
# Slurm copies this file into its spool. Resolve the installed program through
# its absolute home path, never through the copied script's directory.
exec python "$HOME/screen_boltz_name_repair_tool/boltz_stage.py" "$action" "$@"
