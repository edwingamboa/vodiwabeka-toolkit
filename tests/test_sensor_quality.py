import numpy as np
import pandas as pd
import pytest

pytest.importorskip("lightgbm")

from vodiwabeka import sensor_quality as sq


def synthetic(n=3000, seed=0):
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2022-06-11", periods=n, freq="2min", tz="UTC", name="date_time")
    a = np.sin(np.arange(n) / 50) + .1 * rng.standard_normal(n)
    b = rng.standard_normal(n)
    bad = (np.abs(np.diff(a, prepend=a[0])) > .15).astype(float)     # flag tied to jumps in A
    rare = np.zeros(n); rare[:5] = 1                                   # below 1 % → not a target
    return pd.DataFrame({"A_value": a, "A_quality": bad, "B_value": b, "B_quality": rare,
                         "BIOLOGY_LINE_3_TANK_1_Q_AIRFLOW_value": b,
                         "BIOLOGY_LINE_3_TANK_1_Q_AIRFLOW_quality": bad}, index=idx)


def test_load_cleans_names_and_fills(tmp_path):
    df = synthetic(50)
    raw = df.rename(columns={"A_value": "A-value"}).reset_index()
    raw.loc[3, "A-value"] = np.nan
    raw.loc[0, "B_value"] = np.nan
    raw.to_csv(tmp_path / "x.csv", sep=";", index=False)
    paper = sq.load_hansen2024(tmp_path / "x.csv")
    assert "A_value" in paper and paper.notna().all().all()
    assert paper.B_value.iloc[0] == pytest.approx(df.B_value.iloc[1])                 # backward fill (paper)
    causal = sq.load_hansen2024(tmp_path / "x.csv", fill="causal")
    assert np.isnan(causal.B_value.iloc[0]) and causal.A_value.iloc[3] == pytest.approx(df.A_value.iloc[2])


def test_split_columns_and_features():
    df = synthetic()
    targets, features, quality = sq.split_columns(df)
    assert targets == ["A_quality"]                                     # rare and calculated excluded
    assert len(quality) == 3 and all(not c.endswith("_quality") for c in features)
    X, y = sq.build_xy(df)
    assert X.shape[1] == len(features) * (1 + 3 + 4) and len(X) == len(df) - 15
    assert X.dtypes.eq(np.float32).all() and list(y.columns) == targets
    np.testing.assert_allclose(X.A_value_lag5.iloc[0], df.A_value.iloc[10], rtol=1e-6)


def test_thresholds_and_recall_at_k():
    y = pd.Series([0, 0, 1, 1])
    assert sq.recall_at_k(y, np.array([.1, .2, .9, .8]), k=.5) == 1.0

    class Fixed:
        def predict_proba(self, X):
            p = np.asarray(X["p"])
            return np.c_[1 - p, p]
    X = pd.DataFrame({"p": [.1, .4, .6, .9]})
    t = sq.optimize_thresholds({"f": Fixed()}, X, pd.DataFrame({"f": [0, 0, 1, 1]}))
    assert .4 < t["f"] <= .6


def test_model_fit_predict_roundtrip(tmp_path):
    X, y = sq.build_xy(synthetic())
    model = sq.SensorQualityModel.fit(X, y, model_type="logreg")
    pred = model.predict(X)
    assert list(pred.columns) == list(y.columns) and set(np.unique(pred)) <= {0, 1}
    res = model.evaluate(X, y)
    assert 0 <= res["macro_f1"] <= 1 and "pr_auc" in res["metrics"]
    model.save(tmp_path / "m.joblib")
    pd.testing.assert_frame_equal(sq.SensorQualityModel.load(tmp_path / "m.joblib").predict(X), pred)


def test_timeseries_cv_runs():
    X, y = sq.build_xy(synthetic())
    r = sq.run_timeseries_cv(X, y, "logreg", n_splits=3)
    assert set(r) == {"metrics", "macro_f1", "micro_f1", "macro_f1_filtered", "micro_f1_filtered"}
