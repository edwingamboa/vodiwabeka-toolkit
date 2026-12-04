# Ported unchanged from pdm_aeration_wwtps/monitoring.py (commit 8d32a31).
"""Explicit exogenous-only magnitude control and synthetic current deviations."""
import numpy as np
import pandas as pd
from sklearn.base import clone


class ExogenousMagnitude:
    """Pooled regressor: same exogenous columns/ordinal ID, no target history."""
    def __init__(self, estimator, features):
        self.estimator = estimator
        self.features = list(features)

    def fit(self, series, exog, observed, warmup=96):
        self.levels_ = sorted(series.columns)
        self.scaling_ = {}
        matrices, targets = [], []
        for code, level in enumerate(self.levels_):
            flags = observed[level].reindex(series.index)
            if flags.isna().any():
                raise ValueError('Incomplete training observation mask')
            values = series.loc[flags, level]
            mean, scale = float(values.mean()), float(values.std(ddof=0))
            scale = scale if scale > 0 else 1.
            self.scaling_[level] = mean, scale
            index = series.index[warmup:]
            index = index[flags.reindex(index).to_numpy()]
            X = exog.loc[index, self.features].copy()
            # Same column position and ordinal coding as skforecast's matrix.
            X.insert(0, '_level_skforecast', code)
            matrices.append(X)
            targets.append((series.loc[index, level] - mean) / scale)
        self.estimator_ = clone(self.estimator)
        X, y = pd.concat(matrices), pd.concat(targets)
        self.estimator_.fit(X, y)
        self.training_rows_ = len(X)
        return self

    def predict(self, level, exog, clip=True):
        X = exog[self.features].copy()
        X.insert(0, '_level_skforecast', self.levels_.index(level))
        mean, scale = self.scaling_[level]
        values = self.estimator_.predict(X) * scale + mean
        return np.maximum(values, 0) if clip else values


def injection_factors(index, onset, duration_hours, amplitude, profile):
    """Half-open interval; drift reaches amplitude at the last injected sample."""
    if amplitude <= 0 or duration_hours <= 0 or profile not in {'step', 'drift'}:
        raise ValueError('Invalid injection specification')
    onset = pd.Timestamp(onset)
    elapsed = (index - onset).total_seconds() / 3600
    active = (elapsed >= 0) & (elapsed < duration_hours)
    factors = np.ones(len(index))
    increment = np.full(active.sum(), amplitude) if profile == 'step' else (
        amplitude * elapsed[active] / max(duration_hours - .25, .25))
    factors[active] += increment
    return pd.Series(factors, index=index)


def alarm_threshold(scores, reference_rate=.05):
    """Upper empirical quantile; strict exceedance keeps calibration rate <= target."""
    values = np.asarray(scores, dtype=float)
    if not len(values) or not np.isfinite(values).all():
        raise ValueError('Invalid calibration scores')
    return float(np.quantile(values, 1 - reference_rate, method='higher'))
