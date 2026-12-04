import pytest
pytest.importorskip("skforecast")
import unittest
import numpy as np
from vodiwabeka.forecasting.bootstrap import moving_block_indices, paired_intervals


class BlockBootstrapTests(unittest.TestCase):
    def test_draws_preserve_contiguous_whole_origin_blocks(self):
        idx = moving_block_indices(23, 6, 50, np.random.default_rng(1))
        self.assertEqual(idx.shape, (50, 23))
        self.assertTrue(((idx >= 0) & (idx < 23)).all())
        for start in [0, 6, 12, 18]:
            self.assertTrue((np.diff(idx[:, start:min(start + 6, 23)], axis=1) == 1).all())

    def test_identical_models_and_populations_stay_paired(self):
        shock = np.arange(1., 31.)[:, None, None]
        sums = np.tile(shock, (1, 6, 2))
        result = paired_intervals(sums, np.ones((30, 6)), comparisons={'same': (0, 1)},
                                  block_folds=6, replicates=200)['same']
        for values in result.values():
            np.testing.assert_array_equal(values, np.zeros(6))

    def test_partial_fold_counts_and_ratio_are_resampled_together(self):
        counts = np.array([[8.], [8.], [8.], [3.]])
        sums = np.stack([counts * 2, counts * 4], axis=-1)
        result = paired_intervals(sums, counts, comparisons={'half': (0, 1)},
                                  block_folds=2, replicates=200)['half']
        for key in ['mae_difference', 'mae_difference_low', 'mae_difference_high']:
            np.testing.assert_allclose(result[key], 2)
        for key in ['relative_reduction_pct', 'relative_reduction_low_pct', 'relative_reduction_high_pct']:
            np.testing.assert_allclose(result[key], 50)
