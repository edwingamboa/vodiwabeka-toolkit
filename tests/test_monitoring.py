import pytest
pytest.importorskip("skforecast")
import unittest
import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeRegressor
from vodiwabeka.monitoring.core import ExogenousMagnitude, injection_factors, alarm_threshold


class MonitoringTests(unittest.TestCase):
    def test_exogenous_fit_filters_missing_labels_and_has_no_power_predictors(self):
        idx = pd.date_range('2025-01-01', periods=40, freq='15min')
        series = pd.DataFrame({'b': np.arange(40.), 'a': np.arange(40.) + 1}, index=idx)
        observed = pd.DataFrame(True, index=idx, columns=series.columns)
        observed.loc[idx[20], 'a'] = False
        series.loc[idx[20], 'a'] = 99999.
        exog = pd.DataFrame({'process_lag_8': np.arange(40.), 'unused_power_proxy': series.a}, index=idx)
        model = ExogenousMagnitude(DecisionTreeRegressor(random_state=1), ['process_lag_8'])
        model.fit(series, exog, observed, warmup=2)
        self.assertEqual(model.training_rows_, 75)
        self.assertEqual(list(model.estimator_.feature_names_in_), ['_level_skforecast', 'process_lag_8'])
        self.assertAlmostEqual(model.scaling_['a'][0], series.a.drop(idx[20]).mean())
        before = model.predict('a', exog)
        exog.unused_power_proxy *= 10
        np.testing.assert_array_equal(before, model.predict('a', exog))

    def test_injection_has_no_pre_onset_or_post_duration_effect(self):
        idx = pd.date_range('2025-01-01', periods=24, freq='15min', tz='UTC')
        for profile in ['step', 'drift']:
            factors = injection_factors(idx, idx[4], 2, .1, profile)
            np.testing.assert_array_equal(factors.iloc[:4], 1)
            np.testing.assert_array_equal(factors.iloc[12:], 1)
            self.assertAlmostEqual(factors.iloc[11], 1.1)
            current = pd.Series([0., 10.] * 12, index=idx)
            frequency = pd.Series([0., 40.] * 12, index=idx)
            altered = current * factors * frequency
            np.testing.assert_array_equal(altered[frequency.eq(0)], 0)

    def test_empirical_alarm_rate_is_bounded_with_ties(self):
        for values in [np.arange(100), np.zeros(100), np.repeat(np.arange(10), 10)]:
            threshold = alarm_threshold(values)
            self.assertLessEqual(np.mean(values > threshold), .05)


def test_inject_current_changes_only_measured_on_current():
    from vodiwabeka.data import Dataset
    from vodiwabeka.monitoring import inject_current
    idx = pd.date_range('2025-01-01', periods=16, freq='15min', tz='UTC', name='interval_start')
    signals = pd.DataFrame({'compressor_1_current': 10., 'compressor_1_frequency': [0., 40.] * 8,
                            'oxygen': 2.}, index=idx)
    observed = pd.DataFrame(True, index=idx, columns=signals.columns)
    observed.iloc[7, 0] = False                       # unmeasured current is re-filled causally
    out = inject_current(Dataset(signals, observed, pd.DataFrame(index=signals.columns)),
                         'compressor_1_power_proxy', idx[4], 2, .1, 'step')
    expected = [10.] * 4 + [10., 11., 10., 11., 10., 11., 10., 11.] + [10.] * 4
    expected[7] = expected[6]
    np.testing.assert_allclose(out.signals.compressor_1_current, expected)
    pd.testing.assert_frame_equal(out.observed, observed)
    pd.testing.assert_series_equal(out.signals.oxygen, signals.oxygen)
    pd.testing.assert_series_equal(out.signals.compressor_1_frequency, signals.compressor_1_frequency)
