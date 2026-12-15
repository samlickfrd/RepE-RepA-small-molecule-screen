#!/usr/bin/env bash
# Resources are supplied by screen_o2.py, using the same model as Snakefile.
set -euo pipefail
run_dir="${1:?Run directory required}"
phase="${2:?Phase required}"
target="${3:--}"
set +u
module load conda/miniforge3/24.11.3-0
module load gcc/14.2.0 cuda/12.8
# Plan creation validates the environment name; read it without executing shell text.
env_name=$(python -c 'import json,sys; print(json.load(open(sys.argv[1]))["environment"])' "$run_dir/plan.json")
if [[ "$phase" == ensemble && -f "$HOME/pmemd26/amber.sh" ]]; then
    source "$HOME/pmemd26/amber.sh"
fi
conda activate "$env_name"
set -u
export PATH="$CONDA_PREFIX/bin:$HOME/pmemd26/bin:$HOME/.conda/envs/repe/bin:$HOME:$PATH"
export AMBERHOME="$CONDA_PREFIX"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export PYTHONUNBUFFERED=1
# Keep temporary ligand/pose files on node-local storage and remove them at exit.
export TMPDIR="${SLURM_TMPDIR:-/tmp}"
cd "$run_dir/code"
args=(--run-dir "$run_dir" --stage "$phase")
if [[ "$target" != '-' ]]; then args+=(--target "$target"); fi
if [[ -n "${SLURM_ARRAY_TASK_ID:-}" ]]; then args+=(--index "$SLURM_ARRAY_TASK_ID"); fi
if [[ "$phase" == gnina || "$phase" == preflight || "$phase" == ensemble ]]; then nvidia-smi; fi
python scripts/screen_o2.py worker "${args[@]}"
