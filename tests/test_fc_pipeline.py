"""End-to-end check of the two-stage pipeline on synthetic data (small and fast)."""
import numpy as np
import pandas as pd
import pytest

pytest.importorskip("skforecast")

from vodiwabeka.data import FREQ, Dataset
from vodiwabeka import registry
from vodiwabeka.forecasting import ForecastConfig, TwoStageForecaster, prepare


def synthetic_dataset(days=12, seed=0):
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2025-03-01", periods=days * 96, freq=FREQ, tz="UTC", name="interval_start")
    names = [v.name for v in registry.select(["airflow", "oxygen", "current", "frequency"])]
    t = np.arange(len(idx))
    daily = 0.5 + 0.5 * np.sin(2 * np.pi * t / 96)
    cols = {}
    for name in names:
        if name.endswith("_frequency"):
            k = int(name.split("_")[1])
            on = (daily + 0.1 * rng.standard_normal(len(t))) > k / 7
            cols[name] = np.where(on, 40 + 5 * daily, 0.0)
        elif name.endswith("_current"):
            cols[name] = 50 + 20 * daily + rng.standard_normal(len(t))
        else:
            cols[name] = daily + 0.1 * rng.standard_normal(len(t))
    signals = pd.DataFrame(cols, index=idx)
    observed = pd.DataFrame(True, index=idx, columns=signals.columns)
    observed.iloc[100:110, 0] = False
    return Dataset(signals, observed, registry.as_frame([registry.BY_NAME[n] for n in names]))


def test_two_stage_fit_evaluate_roundtrip(tmp_path):
    ds = synthetic_dataset()
    fd = prepare(ds, subsystems=["airflow", "oxygen", "current", "frequency"])
    assert fd.data.index.freq is not None
    assert len(fd.powers) == 6 and len(fd.states) == 6
    config = ForecastConfig(lags=24, rolling_windows=(4, 8, 12, 12),
                            regressor={"n_estimators": 20, "random_state": 1, "verbose": -1},
                            classifier={"n_estimators": 20, "class_weight": "balanced", "random_state": 1, "verbose": -1})
    start = fd.data.index[len(fd.data) - 2 * 96]
    fc = TwoStageForecaster(config).fit(fd, start)
    result = fc.evaluate(fd, start)
    assert len(result.frame) == 6 * 2 * 96
    assert np.isfinite(result.summary["pipeline"]["mae"])
    assert (result.frame.pred_tuned >= 0).all()
    assert fc.check_recursion(fd, start) > 0
    fc.save(tmp_path / "m.joblib")
    again = TwoStageForecaster.load(tmp_path / "m.joblib").evaluate(fd, start)
    pd.testing.assert_frame_equal(result.frame, again.frame)
