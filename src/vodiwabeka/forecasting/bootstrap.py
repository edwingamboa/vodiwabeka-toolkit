# Ported unchanged from the research code of "Reading the Signals of Aeration"
# (pdm_aeration_wwtps/block_bootstrap.py, commit c84de0c).
"""Paired moving-block bootstrap of sums/counts on whole forecast origins."""
import numpy as np


def moving_block_indices(n_folds, block_folds, n_replicates, rng):
    if not 1 <= block_folds <= n_folds:
        raise ValueError('Block size must fit available origins')
    blocks = int(np.ceil(n_folds / block_folds))
    starts = rng.integers(0, n_folds - block_folds + 1, size=(n_replicates, blocks))
    return (starts[..., None] + np.arange(block_folds)).reshape(n_replicates, -1)[:, :n_folds]


def paired_intervals(error_sums, counts, *, comparisons, block_folds, replicates=5000, seed=15926):
    """Arrays: (origin, population, model), (origin, population).

    A population may be one unit, pooled units, or one pooled lead. All use
    identical origin draws. Whole-origin sums retain all units/trajectory steps;
    counts, including a partial last fold, are resampled in the same way.
    """
    errors, counts = np.asarray(error_sums, float), np.asarray(counts, float)
    if errors.ndim != 3 or errors.shape[:2] != counts.shape:
        raise ValueError('Incompatible sum/count shapes')
    if not np.isfinite(errors).all() or not np.isfinite(counts).all() or (counts < 0).any():
        raise ValueError('Invalid sum/count values')
    rng = np.random.default_rng(seed)
    observed = errors.sum(axis=0) / counts.sum(axis=0)[:, None]
    draws = {name: [] for name in comparisons}
    ratios = {name: [] for name in comparisons}
    for start in range(0, replicates, 100):
        idx = moving_block_indices(len(errors), block_folds, min(100, replicates - start), rng)
        denominator = counts[idx].sum(axis=1)
        if (denominator <= 0).any():
            raise ValueError('Bootstrap population has no observations')
        mae = errors[idx].sum(axis=1) / denominator[..., None]
        for name, (candidate, baseline) in comparisons.items():
            draws[name].append(mae[..., baseline] - mae[..., candidate])
            ratios[name].append(1 - mae[..., candidate] / mae[..., baseline])
    result = {}
    for name, (candidate, baseline) in comparisons.items():
        difference = np.concatenate(draws[name])
        relative = np.concatenate(ratios[name])
        result[name] = {
            'mae_difference': observed[:, baseline] - observed[:, candidate],
            'mae_difference_low': np.quantile(difference, .025, axis=0),
            'mae_difference_high': np.quantile(difference, .975, axis=0),
            'relative_reduction_pct': 100 * (1 - observed[:, candidate] / observed[:, baseline]),
            'relative_reduction_low_pct': 100 * np.quantile(relative, .025, axis=0),
            'relative_reduction_high_pct': 100 * np.quantile(relative, .975, axis=0),
        }
    return result
