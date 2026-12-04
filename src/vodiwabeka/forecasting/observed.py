# Ported unchanged from the research code of "Reading the Signals of Aeration"
# (pdm_aeration_wwtps/observed_forecaster.py, commit c84de0c).
"""Forecasters that exclude unmeasured labels while retaining causal history.

The estimator adapter filters target rows after matrix construction,
without subclassing skforecast or removing timestamps from its history. Target scaling is fitted on measured values.
"""
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin, RegressorMixin, ClassifierMixin, clone, is_classifier
from skforecast.recursive import ForecasterRecursiveMultiSeries


class ObservedStandardScaler(TransformerMixin, BaseEstimator):
    """Fixed training-only mean/scale, compatible with skforecast cloning."""
    def __init__(self, mean, scale):
        self.mean = mean
        self.scale = scale

    def fit(self, X, y=None):
        self.n_features_in_ = 1
        return self

    def transform(self, X):
        return (np.asarray(X) - self.mean) / self.scale

    def inverse_transform(self, X):
        return np.asarray(X) * self.scale + self.mean


class _ObservedEstimator(BaseEstimator):
    def __init__(self, estimator, observed):
        self.estimator = estimator
        self.observed = observed

    def fit(self, X, y):
        codes = X['_level_skforecast'].to_numpy()
        if not self.observed.columns.is_unique or not np.isin(codes, np.arange(len(self.observed.columns))).all():
            raise ValueError('Unexpected ordinal series encoding or duplicate mask columns.')
        keep = np.zeros(len(X), dtype=bool)
        for code, level in enumerate(sorted(self.observed.columns)):
            positions = np.flatnonzero(X['_level_skforecast'].to_numpy() == code)
            flags = self.observed[level].reindex(X.index[positions])
            if flags.isna().any() or not flags.isin([True, False]).all():
                raise ValueError(f'Incomplete observation mask for {level}.')
            keep[positions] = flags.to_numpy(dtype=bool)
        self.label_audit_ = {'candidate_rows': len(X), 'observed_rows': int(keep.sum()),
                             'excluded_rows': int((~keep).sum())}
        if not keep.any():
            raise ValueError('No observed training labels.')
        self.estimator_ = clone(self.estimator)
        self.estimator_.fit(X.iloc[keep], y.iloc[keep])
        if hasattr(self.estimator_, 'classes_'):
            self.classes_ = self.estimator_.classes_
        return self

    def predict(self, X):
        return self.estimator_.predict(X)


class ObservedRegressor(RegressorMixin, _ObservedEstimator):
    pass


class ObservedClassifier(ClassifierMixin, _ObservedEstimator):
    def predict_proba(self, X):
        return self.estimator_.predict_proba(X)


def make_observed_forecaster(*, target_observed, estimator, **kwargs):
    if kwargs.get('encoding') != 'ordinal':
        raise ValueError('Observation masks require ordinal level encoding.')
    adapter = ObservedClassifier if is_classifier(estimator) else ObservedRegressor
    return ForecasterRecursiveMultiSeries(estimator=adapter(estimator, target_observed), **kwargs)


def observed_scalers(series, observed):
    result = {}
    for col in series:
        flags = observed[col].reindex(series.index)
        if flags.isna().any() or not flags.isin([True, False]).all():
            raise ValueError(f'Incomplete scaling mask for {col}.')
        values = series.loc[flags.astype(bool), col].to_numpy()
        if not len(values) or not np.isfinite(values).all():
            raise ValueError(f'Invalid observed scaling values for {col}.')
        scale = float(np.std(values, ddof=0))
        result[col] = ObservedStandardScaler(float(np.mean(values)), scale if scale > 0 else 1.)
    result['_unknown_level'] = None
    return result
