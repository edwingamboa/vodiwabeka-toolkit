"""Two-stage recursive forecasting of the compressor load proxy.

Stage 1 classifies the operating state (ON/OFF), stage 2 regresses the load proxy
(mean current × mean frequency, A·Hz) for all states; the output is
``max(regression, 0) × [P(ON) >= gate]``. Both stages are recursive multi-series
LightGBM forecasters (skforecast) over all compressors, with own-series lags,
rolling statistics, shared exogenous process lags and calendar features.
Unmeasured labels are excluded from fitting while their filled history stays available.

Reproduces the final pipeline of Gamboa, Gießler & Engelke, "Reading the Signals of
Aeration" (Digital Water, under review).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, Union

import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier, LGBMRegressor
from skforecast.model_selection import TimeSeriesFold, backtesting_forecaster_multiseries
from skforecast.preprocessing import RollingFeatures
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from ..data import local_to_utc_timestamp
from .backtest import backtest_classifier_proba
from .config import ForecastConfig
from .evaluation import (build_evaluation_frame, classification_table, metric_tables, metrics,
                         oracle_table, regime_table)
from .observed import make_observed_forecaster, observed_scalers
from .prepare import ForecastData
from .timing import INTERVAL, add_interval_timing


def _make_stage(stage: str, config: ForecastConfig, train: pd.DataFrame, columns, mask: pd.DataFrame):
    if stage == "regressor":
        estimator = LGBMRegressor(**config.regressor)
        scalers = observed_scalers(train[columns], mask)
    else:
        estimator = Pipeline([("scaler", StandardScaler()), ("classifier", LGBMClassifier(**config.classifier))])
        scalers = None
    return make_observed_forecaster(
        target_observed=mask.loc[train.index], estimator=estimator, lags=config.lags,
        window_features=[RollingFeatures(stats=list(config.rolling_stats), window_sizes=list(config.rolling_windows))],
        encoding="ordinal", transformer_series=scalers)


@dataclass
class PeriodResult:
    frame: pd.DataFrame                    # one row per compressor × target interval
    tables: dict = field(default_factory=dict)
    summary: dict = field(default_factory=dict)


class TwoStageForecaster:
    """Fit on all data before ``start``, then backtest in non-overlapping blocks of ``steps``.

    >>> fc = TwoStageForecaster(config).fit(fd, start)
    >>> result = fc.evaluate(fd, start, stop)
    """

    def __init__(self, config: Optional[ForecastConfig] = None):
        self.config = config or ForecastConfig()
        self.models: dict = {}

    # -- fitting ---------------------------------------------------------------
    def fit(self, fd: ForecastData, start: pd.Timestamp) -> "TwoStageForecaster":
        train = fd.data.loc[fd.data.index < start]
        if len(train) <= self.config.lags:
            raise ValueError("Not enough training history before start.")
        for stage, columns, mask in self._stages(fd):
            model = _make_stage(stage, self.config, train, columns, mask)
            model.fit(series=train[columns], exog=train[fd.features], suppress_warnings=True)
            self.models[stage] = model
        self.train_end_ = train.index[-1]
        return self

    def _stages(self, fd: ForecastData):
        return [("regressor", fd.powers, fd.target_observed), ("classifier", fd.states, fd.state_observed)]

    # -- forecasting -----------------------------------------------------------
    def backtest(self, fd: ForecastData, start: pd.Timestamp, stop: Optional[pd.Timestamp] = None) -> dict:
        """Raw stage predictions for every target interval in ``[start, stop)``."""
        if not self.models:
            raise RuntimeError("Call fit() first.")
        cfg = self.config
        end_data = fd.data if stop is None else fd.data.loc[fd.data.index < stop]
        first = end_data.index.searchsorted(start)
        forecast = end_data.iloc[first - cfg.lags:]
        cv = TimeSeriesFold(steps=cfg.steps, initial_train_size=None, window_size=cfg.lags, refit=False, verbose=False)
        out = {}
        for stage, columns, _ in self._stages(fd):
            model = self.models[stage]
            if stage == "regressor":
                _, pred = backtesting_forecaster_multiseries(
                    forecaster=model, series=forecast[columns], exog=forecast[fd.features], cv=cv,
                    metric="mean_absolute_error", show_progress=False, verbose=False, suppress_warnings=True)
                out[stage] = pred.rename(columns={"pred": "pred_power"})
            else:
                out[stage] = backtest_classifier_proba(model, forecast[columns], forecast[fd.features], cv)
        return out

    def evaluate(self, fd: ForecastData, start: pd.Timestamp, stop: Optional[pd.Timestamp] = None) -> PeriodResult:
        """Backtest and evaluate against the paired baselines (direct regression, persistence, seasonal naive)."""
        cfg = self.config
        end_data = fd.data if stop is None else fd.data.loc[fd.data.index < stop]
        pred = self.backtest(fd, start, stop)
        frame = add_interval_timing(build_evaluation_frame(
            end_data, pred["regressor"], pred["classifier"], test_after=self.train_end_, threshold=cfg.gate,
            steps=cfg.steps, observed_targets=fd.target_observed, observed_states=fd.state_observed))
        unit, macro, lead = metric_tables(frame)
        tables = {"metrics": unit, "macro_metrics": macro, "metrics_by_lead": lead,
                  "classification": classification_table(frame), "regimes": regime_table(frame),
                  "oracle_events": oracle_table(frame)}
        summary = {"prediction_rows": len(frame), "measured_targets": int(frame.target_observed.sum()),
                   "forecast_origins": int(frame.origin.nunique()),
                   "first_issue_time_utc": str(frame.issue_time.min()),
                   "last_target_interval_end_utc": str(frame.target_interval_end.max()),
                   "pipeline": metrics(frame, "pred_tuned"), "direct_regression": metrics(frame, "pred_regressor"),
                   "persistence": metrics(frame, "pred_persistence")}
        return PeriodResult(frame, tables, summary)

    def check_recursion(self, fd: ForecastData, start: pd.Timestamp, stop: Optional[pd.Timestamp] = None) -> int:
        """Verify at first/middle/last full origin that predictions are fed back as lag 1. Returns #checks."""
        cfg = self.config
        end_data = fd.data if stop is None else fd.data.loc[fd.data.index < stop]
        first = end_data.index.searchsorted(start)
        blocks = (len(end_data) - first) // cfg.steps
        checks = 0
        for stage, columns, _ in self._stages(fd):
            model = self.models[stage]
            for block in sorted({0, blocks // 2, blocks - 1}):
                pos = first + block * cfg.steps
                history = end_data[columns].iloc[pos - cfg.lags:pos]
                future = end_data[fd.features].iloc[pos:pos + cfg.steps]
                X = model.create_predict_X(steps=len(future), last_window=history, exog=future, suppress_warnings=True)
                pred = model.predict(steps=len(future), last_window=history, exog=future, suppress_warnings=True)
                for level in columns:
                    output = pred.loc[pred.level.eq(level), "pred"].to_numpy()
                    if stage == "regressor":
                        scaler = model.transformer_series_[level]
                        output = (output - scaler.mean) / scaler.scale
                    np.testing.assert_allclose(X.loc[X.level.eq(level)].lag_1.iloc[1:], output[:-1],
                                               rtol=1e-10, atol=1e-10)
                    checks += len(future) - 1
        return checks

    # -- persistence -----------------------------------------------------------
    def save(self, path: Union[str, Path]) -> None:
        joblib.dump({"config": self.config, "models": self.models, "train_end": self.train_end_}, path)

    @classmethod
    def load(cls, path: Union[str, Path]) -> "TwoStageForecaster":
        state = joblib.load(path)
        obj = cls(state["config"])
        obj.models, obj.train_end_ = state["models"], state["train_end"]
        return obj


def run_experiment(fd: ForecastData, config: Optional[ForecastConfig] = None,
                   model_dir: Optional[Union[str, Path]] = None, verify: bool = True,
                   return_forecasters: bool = False):
    """Paper protocol: validation (fit before ``validation_start``) and test (fit before ``test_start``).

    Returns ``{"val": PeriodResult, "test": PeriodResult}`` (and, with ``return_forecasters``,
    a second dict with the fitted :class:`TwoStageForecaster` per period). With ``model_dir``,
    fitted forecasters are stored/reused as ``<period>.joblib``.
    """
    config = config or ForecastConfig()
    val_start = local_to_utc_timestamp(config.validation_start_local)
    test_start = local_to_utc_timestamp(config.test_start_local)
    results, forecasters = {}, {}
    for period, start, stop in [("val", val_start, test_start), ("test", test_start, fd.data.index[-1] + INTERVAL)]:
        path = Path(model_dir) / f"{period}.joblib" if model_dir else None
        if path is not None and path.exists():
            fc = TwoStageForecaster.load(path)
        else:
            fc = TwoStageForecaster(config).fit(fd, start)
            if path is not None:
                path.parent.mkdir(parents=True, exist_ok=True)
                fc.save(path)
        result = fc.evaluate(fd, start, stop)
        if verify:
            result.summary["recursive_feedback_checks"] = fc.check_recursion(fd, start, stop)
        results[period], forecasters[period] = result, fc
    return (results, forecasters) if return_forecasters else results
