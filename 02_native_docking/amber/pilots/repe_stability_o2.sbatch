#!/usr/bin/env bash
#SBATCH --job-name=repe_stability
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1,vram:32G
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=repe_stability_%j.log
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the repository root}"
set +u
module load conda/miniforge3/24.11.3-0
module load gcc/14.2.0 cuda/12.8
if [[ -f "$HOME/pmemd26/amber.sh" ]]; then source "$HOME/pmemd26/amber.sh"; fi
conda activate "${AMBER_PILOT_ENV:-ambertools}"
set -u
export PATH="$CONDA_PREFIX/bin:$HOME/pmemd26/bin:$PATH"
export AMBERHOME="$CONDA_PREFIX"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
export OPENBLAS_NUM_THREADS="$OMP_NUM_THREADS"
export PYTHONUNBUFFERED=1
for program in pmemd.cuda cpptraj; do command -v "$program"; done
python -c 'import numpy, scipy, yaml, parmed, matplotlib'
parent="${1:?Pass the completed minimization directory}"
form="${2:-monomer}"
export MPLCONFIGDIR="${TMPDIR:-/tmp}/repe_stability_mpl_${SLURM_JOB_ID}"
python scripts/check_repe_stability.py --minimization "$parent" --form "$form" \
    --out "results/repe_stability_checks/${form}_${SLURM_JOB_ID}"
