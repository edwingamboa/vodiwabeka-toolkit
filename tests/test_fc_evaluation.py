import pytest
pytest.importorskip("skforecast")
import unittest

import numpy as np
import pandas as pd

from vodiwabeka.forecasting.evaluation import build_evaluation_frame, oracle_table, transition_mask, metrics, classification_table


class EvaluationTests(unittest.TestCase):
    def setUp(self):
        self.index = pd.date_range('2025-01-01', periods=120, freq='15min')
        self.col = 'compressor_1_power_proxy'
        self.state = 'compressor_1_is_on'
        self.data = pd.DataFrame({self.col: np.arange(120, dtype=float) + 1,
                                  self.state: 1}, index=self.index)
        self.timestamps = self.index[100:]
        folds = np.arange(20) // 8
        self.reg = pd.DataFrame({'level': self.col, 'fold': folds, 'pred_power': 1.}, index=self.timestamps)
        self.prob = pd.DataFrame({'level': self.state, 'fold': folds, 'pred_on_prob': .8}, index=self.timestamps)

    def frame(self):
        return build_evaluation_frame(self.data, self.reg, self.prob,
                                      test_after=self.index[99], threshold=.6)

    def test_persistence_is_fixed_at_origin_and_final_fold_is_partial(self):
        frame = self.frame()
        np.testing.assert_array_equal(frame.pred_persistence.iloc[:8], [100.] * 8)
        np.testing.assert_array_equal(frame.pred_persistence.iloc[8:16], [108.] * 8)
        np.testing.assert_array_equal(frame.horizon, list(range(1, 9)) * 2 + list(range(1, 5)))
        self.assertTrue((frame.origin < frame.timestamp).all())
        self.data.loc[self.index[103], self.col] = 9999.
        changed = self.frame()
        # A future observation inside the first trajectory cannot change its forecasts.
        np.testing.assert_array_equal(frame.pred_persistence.iloc[:8], changed.pred_persistence.iloc[:8])

    def test_missing_duplicate_extra_and_wrong_fold_predictions_fail(self):
        original = self.reg.copy()
        cases = [original.iloc[:-1], pd.concat([original, original.iloc[:1]]),
                 pd.concat([original, original.iloc[:1].assign(level='unexpected')]),
                 original.assign(fold=0)]
        for case in cases:
            with self.subTest(rows=len(case)):
                self.reg = case
                with self.assertRaises(ValueError):
                    self.frame()
        self.reg = original
        self.prob.iloc[0, self.prob.columns.get_loc('pred_on_prob')] = np.nan
        with self.assertRaisesRegex(ValueError, 'Nonfinite'):
            self.frame()

    def test_transition_uses_switch_before_test_boundary_and_excludes_first_observation(self):
        self.data.loc[self.index[:99], self.state] = 0
        self.data.loc[self.index[:99], self.col] = 0
        frame = self.frame()
        self.assertEqual(frame.regime_4.iloc[0], 'transition')
        self.assertEqual(frame.regime_4.iloc[4], 'steady_on')
        mask = transition_mask(pd.Series([1] * 20), radius=4)
        self.assertFalse(mask.any())

    def test_false_negative_oracle_difference_can_be_negative(self):
        self.data[self.col] = 1.
        self.reg['pred_power'] = 5.
        self.prob['pred_on_prob'] = .1
        frame = self.frame()
        self.assertTrue((frame.oracle_error_difference == -3).all())
        result = oracle_table(frame)
        fn = result[(result.compressor == 'pooled') & (result.event == 'false_negative')].iloc[0]
        self.assertEqual(fn.mean_absolute_pipeline_error, 1.)
        self.assertEqual(fn.mean_increment_vs_oracle, -3.)
        self.assertEqual(fn.negative_increment_count, 20)

    def test_unobserved_labels_are_not_scored_but_keep_fold_positions(self):
        target = pd.DataFrame(True, index=self.index, columns=[self.col])
        state = pd.DataFrame(True, index=self.index, columns=[self.state])
        target.loc[self.index[103], self.col] = False
        state.loc[self.index[104], self.state] = False
        frame = build_evaluation_frame(self.data, self.reg, self.prob,
            test_after=self.index[99], threshold=.6, observed_targets=target, observed_states=state)
        self.assertEqual(len(frame), 20)
        self.assertEqual(frame.horizon.iloc[4], 5)
        result = metrics(frame, 'pred_tuned')
        self.assertEqual(result['n'], 19)
        self.assertAlmostEqual(result['mae'], frame.loc[frame.target_observed, 'target'].sub(1).mean())
        clf = classification_table(frame).iloc[0]
        self.assertEqual(clf.true_positives, 19)
        with self.assertRaisesRegex(ValueError, 'Incomplete observation mask'):
            build_evaluation_frame(self.data, self.reg, self.prob,
                test_after=self.index[99], threshold=.6, observed_targets=target.drop(self.index[103]))


if __name__ == '__main__':
    unittest.main()
