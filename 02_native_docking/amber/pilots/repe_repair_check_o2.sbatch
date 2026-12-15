#!/usr/bin/env bash
#SBATCH --job-name=repe_repair_check
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1,vram:32G
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=repe_repair_check_%j.log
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
for program in pmemd.cuda pdb4amber tleap; do command -v "$program"; done
python -c 'import numpy, scipy, yaml, parmed'
form="${1:-monomer}"
python scripts/check_repe_amber.py --form "$form" \
    --out "results/repe_repair_checks/${form}_${SLURM_JOB_ID}"
