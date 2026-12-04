import pytest
pytest.importorskip("skforecast")
import unittest
import tempfile
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor, LGBMClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.base import BaseEstimator, RegressorMixin
from skforecast.recursive import ForecasterRecursiveMultiSeries
from vodiwabeka.forecasting.observed import make_observed_forecaster, observed_scalers


class RecordingRegressor(RegressorMixin, BaseEstimator):
    def fit(self, X, y):
        self.X_ = X.copy()
        self.y_ = np.asarray(y).copy()
        return self

    def predict(self, X):
        return np.full(len(X), self.y_.mean())


class ObservedForecasterTests(unittest.TestCase):
    def test_on_only_filters_objectives_but_preserves_off_and_filled_history(self):
        idx = pd.date_range('2025-01-01', periods=40, freq='15min', tz='UTC')
        series = pd.DataFrame({'a': [0., 10., 0., 20.] * 10}, index=idx)
        original = series.copy()
        measured = pd.DataFrame(True, index=idx, columns=['a'])
        measured.loc[idx[9], 'a'] = False  # filled history remains available
        objectives = measured & series.gt(0)
        model = make_observed_forecaster(target_observed=objectives,
            estimator=RecordingRegressor(), lags=2, encoding='ordinal')
        model.fit(series, suppress_warnings=True)
        fitted = model.estimator.estimator_
        self.assertTrue((fitted.y_ > 0).all())
        self.assertNotIn(idx[9], fitted.X_.index)
        self.assertEqual(fitted.X_.loc[idx[3], 'lag_1'], 0.)
        self.assertEqual(fitted.X_.loc[idx[11], 'lag_2'], 10.)
        self.assertEqual(model.estimator.label_audit_['candidate_rows'], 38)
        self.assertEqual(model.estimator.label_audit_['observed_rows'], int(objectives.iloc[2:].sum().iloc[0]))
        pd.testing.assert_frame_equal(series, original)

    def test_classifier_filters_before_pipeline_scaling_and_survives_reload(self):
        idx = pd.date_range('2025-01-01', periods=80, freq='15min', tz='UTC')
        series = pd.DataFrame({'a': np.arange(80) % 2}, index=idx)
        mask = pd.DataFrame(True, index=idx, columns=series.columns)
        mask.iloc[30] = False
        exog = pd.DataFrame({'x': np.arange(80, dtype=float)}, index=idx)
        exog.iloc[30] = 99999.
        estimator = make_pipeline(StandardScaler(), LGBMClassifier(verbose=-1, random_state=1))
        f = make_observed_forecaster(target_observed=mask, estimator=estimator, lags=2, encoding='ordinal')
        f.fit(series, exog=exog, suppress_warnings=True)
        self.assertEqual(f.estimator.label_audit_['excluded_rows'], 1)
        fitted_mean = f.estimator.estimator_.named_steps['standardscaler'].mean_[-1]
        self.assertAlmostEqual(fitted_mean, exog.iloc[2:].drop(idx[30]).x.mean())
        future = pd.DataFrame({'x': [80., 81.]}, index=pd.date_range(idx[-1] + pd.Timedelta('15min'), periods=2, freq='15min'))
        X = f.create_predict_X(steps=2, exog=future).drop(columns='level')
        before = f.estimator.predict_proba(X)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'model.joblib'
            joblib.dump(f, path)
            loaded = joblib.load(path)
            np.testing.assert_array_equal(before, loaded.estimator.predict_proba(X))

    def test_missing_label_is_excluded_without_removing_it_from_future_history(self):
        idx = pd.date_range('2025-01-01', periods=40, freq='15min', tz='UTC')
        series = pd.DataFrame({'a': np.arange(40, dtype=float), 'b': np.arange(40, dtype=float)}, index=idx)
        mask = pd.DataFrame(True, index=idx, columns=series.columns)
        mask.loc[idx[20], 'a'] = False
        f = make_observed_forecaster(target_observed=mask, estimator=LGBMRegressor(verbose=-1), lags=2, encoding='ordinal')
        X, y = f.create_train_X_y(series, suppress_warnings=True)
        self.assertEqual(len(X), 76)
        row = X[(X.index == idx[21]) & (X._level_skforecast == 0)]
        self.assertEqual(row.lag_1.iloc[0], 20.)
        f.fit(series, suppress_warnings=True)
        self.assertEqual(f.estimator.label_audit_['excluded_rows'], 1)
        self.assertTrue(np.isfinite(f.predict(steps=2).pred).all())

    def test_scaling_uses_only_observed_training_values(self):
        idx = pd.date_range('2025-01-01', periods=40, freq='15min', tz='UTC')
        series = pd.DataFrame({'a': np.arange(40, dtype=float)}, index=idx)
        mask = pd.DataFrame(True, index=idx, columns=series.columns)
        mask.iloc[20] = False
        series.iloc[20] = 9999.
        scalers = observed_scalers(series, mask)
        self.assertAlmostEqual(scalers['a'].mean, series.a.drop(idx[20]).mean())
        f = make_observed_forecaster(target_observed=mask, estimator=LGBMRegressor(verbose=-1),
                              lags=2, encoding='ordinal', transformer_series=scalers)
        f.fit(series)
        self.assertEqual(f.estimator.label_audit_['excluded_rows'], 1)
        self.assertTrue(np.isfinite(f.predict(steps=2).pred).all())

    def test_complete_observations_reproduce_standard_forecaster(self):
        idx = pd.date_range('2025-01-01', periods=100, freq='15min', tz='UTC')
        series = pd.DataFrame({'a': np.arange(100, dtype=float)}, index=idx)
        mask = pd.DataFrame(True, index=idx, columns=series.columns)
        baseline = ForecasterRecursiveMultiSeries(estimator=LGBMRegressor(verbose=-1, random_state=1), lags=2,
                                                  encoding='ordinal', transformer_series=StandardScaler())
        corrected = make_observed_forecaster(target_observed=mask, estimator=LGBMRegressor(verbose=-1, random_state=1),
                                       lags=2, encoding='ordinal', transformer_series=observed_scalers(series, mask))
        baseline.fit(series); corrected.fit(series)
        np.testing.assert_allclose(baseline.predict(steps=8).pred, corrected.predict(steps=8).pred, atol=1e-9)
