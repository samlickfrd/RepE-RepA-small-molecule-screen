"""One configurable memory model shared by Snakemake and O2 job submission."""
import math

DEFAULTS = {
    'prepare': {'base_mb': 2048, 'per_compound_mb': 0.01},
    'receptor': {'base_mb': 4096, 'per_compound_mb': 0},
    'vina': {'base_mb': 2048, 'per_compound_mb': 0.01},
    'gnina': {'base_mb': 8192, 'per_compound_mb': 0.01},
    'aggregate': {'base_mb': 2048, 'per_compound_mb': 0.01},
    'controller': {'base_mb': 4096, 'per_compound_mb': 0.03},
}


def memory_mb(count, stage, config=None):
    """Requested host RAM, not GPU VRAM; scale to the batch handled by each job."""
    if isinstance(count, bool) or not isinstance(count, int) or count < 0:
        raise ValueError('Compound count must be a nonnegative integer')
    if stage not in DEFAULTS:
        raise ValueError(f'Unknown resource stage: {stage}')
    options = dict(DEFAULTS[stage])
    options.update((config or {}).get('screen_resources', {}).get(stage, {}))
    base, rate = float(options['base_mb']), float(options['per_compound_mb'])
    if not math.isfinite(base) or not math.isfinite(rate) or base <= 0 or rate < 0:
        raise ValueError('Memory base must be positive and rate nonnegative, both finite')
    return int(math.ceil((base + rate * count) / 256) * 256)
