#!/usr/bin/env bash
#SBATCH --job-name=repa-models
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=08:00:00
#SBATCH --gres=gpu:1,vram:32G
#SBATCH --output=repa_models_%j.log

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit this script from the extracted repa_o2_run directory.}"

# Activate the Boltz environment BEFORE sbatch; the submitted job inherits it.
BOLTZ_BIN="${BOLTZ_BIN:-boltz}"
command -v "$BOLTZ_BIN" >/dev/null || { echo 'Activate the Boltz-2 environment before submitting.' >&2; exit 1; }
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
export OPENBLAS_NUM_THREADS="$OMP_NUM_THREADS"
export MKL_NUM_THREADS="$OMP_NUM_THREADS"
export NUMBA_CACHE_DIR="$PWD/.cache/numba"
export MPLCONFIGDIR="$PWD/.cache/matplotlib"
export PYTHONUNBUFFERED=1
mkdir -p "$NUMBA_CACHE_DIR" "$MPLCONFIGDIR"

python verify_inputs.py
python - <<'PY'
import importlib.metadata
import torch
print('Boltz version:', importlib.metadata.version('boltz'), flush=True)
print('PyTorch version:', torch.__version__, 'CUDA build:', torch.version.cuda, flush=True)
if not torch.cuda.is_available():
    raise SystemExit('No CUDA GPU is visible. Run this through sbatch on an O2 GPU partition with a CUDA-enabled Boltz environment.')
print('GPU:', torch.cuda.get_device_name(0), flush=True)
print('VRAM (GiB):', round(torch.cuda.get_device_properties(0).total_memory/1024**3, 1), flush=True)
PY

for state in single_chain two_chain; do
    "$BOLTZ_BIN" predict "inputs/repa_${state}.yaml" \
        --out_dir predictions \
        --model boltz2 --accelerator gpu --devices 1 \
        --recycling_steps 3 --sampling_steps 200 \
        --diffusion_samples 3 --max_parallel_samples 1 \
        --num_workers 2 --preprocessing-threads 1 \
        --seed 20261018 --write_full_pae --no_kernels
done

python - <<'PY'
from pathlib import Path
import json
for state in ['single_chain', 'two_chain']:
    folder=Path('predictions')/f'boltz_results_repa_{state}'/'predictions'/f'repa_{state}'
    models=list(folder.glob('*_model_*.cif'))
    if len(models)<3:
        raise SystemExit(f'{state}: expected three models, found {len(models)}; inspect the job log.')
    print(f'{state}: {len(models)} completed structure samples', flush=True)
Path('prediction_complete.json').write_text(json.dumps({'status':'complete','states':['single_chain','two_chain'],'samples_per_state':3},indent=2)+'\n')
PY
