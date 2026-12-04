"""Multi-label sensor-quality classification (one binary classifier per sensor quality flag).

Each sensor's quality flag (1 = bad quality) is predicted from the current values of all
sensors plus their lags and rolling statistics. One classifier per flag is trained with
class reweighting; its decision threshold maximises F1 on a time-ordered validation split.
Evaluation uses an expanding-window time-series cross-validation.

Reproduces the method of Gamboa, Gießler & Engelke, "Keeping Things Flowing: Machine Learning
for Multi-Sensor Quality in Aeration Systems", *Digital Water* 4(1), 2724252 (2026),
doi:10.1080/28375807.2026.2724252, on the public dataset

    L. D. Hansen, A. Rani, D. Ortiz Arroyo, P. Durdevic, "Time Series Dataset for Modeling and
    Forecasting of N2O in Wastewater Treatment", Mendeley Data, V4 (2024),
    doi:10.17632/xmbxhscgpr.4, CC BY 4.0.

The dataset is not redistributed with the toolkit; download it from Mendeley Data. The core
functions (``add_temporal_features`` … ``run_timeseries_cv``) are ported unchanged from the
research notebook ``MultiLabel_AirflowQualityPrediction_Paper.ipynb``.

Requires ``pip install "vodiwabeka[forecasting]"`` (lightgbm, scikit-learn).
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Optional, Union

import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, f1_score, precision_recall_curve,
                             precision_recall_fscore_support, precision_score, recall_score)
from sklearn.model_selection import TimeSeriesSplit

HANSEN2024_DOI = "10.17632/xmbxhscgpr.4"
# tank airflows of line 3 are calculated, not measured: their flags are not modelled
CALCULATED_TARGETS = ("BIOLOGY_LINE_3_TANK_1_Q_AIRFLOW_quality", "BIOLOGY_LINE_3_TANK_2_Q_AIRFLOW_quality")
SENSOR_NAMES = {
    "BIOLOGY_BLOWERSTATION_1_Q_AIRFLOW_quality": "Blower Airflow",
    "BIOLOGY_LINE_3_TANK_1_N2O_quality": "Tank 1 N₂O",
    "BIOLOGY_LINE_3_TANK_1_NH4_quality": "Tank 1 NH₄",
    "BIOLOGY_LINE_3_TANK_1_NO3_quality": "Tank 1 NO₃",
    "BIOLOGY_LINE_3_TANK_1_O2_quality": "Tank 1 O₂",
    "BIOLOGY_LINE_3_TANK_1_SS_quality": "Tank 1 SS",
    "BIOLOGY_LINE_3_TANK_1_TEMPERATURE_quality": "Tank 1 Temp",
    "BIOLOGY_LINE_3_TANK_2_O2_quality": "Tank 2 O₂",
    "BIOLOGY_LINE_3_TANK_2_SS_quality": "Tank 2 SS",
    "BIOLOGY_LINE_3_TANK_2_TEMPERATURE_quality": "Tank 2 Temp",
    "BIOLOGY_LINE_3_TANK_1_PO4_quality": "Tank 1 PO₄",
    "INLET_Q_quality": "Inlet Flow",
}
MODEL_TYPES = ("lgbm", "logreg", "rf")


# ----------------------------------------------------------------------------
# data
# ----------------------------------------------------------------------------
def _clean_column(name: str) -> str:
    return re.sub(r"[^0-9a-zA-Z_]", "_", name)


def load_hansen2024(path: Union[str, Path], fill: str = "paper") -> pd.DataFrame:
    """Read the Hansen et al. (2024) CSV (``date_time`` + ``<sensor>_value`` / ``<sensor>_quality``).

    ``fill="paper"`` reproduces the published preparation (backward then forward fill of gaps);
    ``fill="causal"`` uses past values only (forward fill; leading gaps stay missing);
    ``fill=None`` leaves gaps untouched. Comma- and semicolon-separated versions are accepted.
    """
    path = Path(path)
    with open(path, encoding="utf-8") as fh:
        sep = ";" if fh.readline().count(";") > 0 else ","
    df = pd.read_csv(path, sep=sep)
    df["date_time"] = pd.to_datetime(df["date_time"], errors="coerce", utc=True)
    df = df.set_index("date_time")
    df.columns = [_clean_column(c) for c in df.columns]
    if fill == "paper":
        df = df.bfill().ffill()
    elif fill == "causal":
        df = df.ffill()
    elif fill is not None:
        raise ValueError("fill must be 'paper', 'causal' or None")
    return df


def split_columns(df: pd.DataFrame, min_share: float = 0.01,
                  exclude: Iterable[str] = CALCULATED_TARGETS) -> tuple[list, list, list]:
    """``(target_cols, feature_cols, all_quality_cols)``: flags with more than ``min_share`` bad samples."""
    all_quality_cols = [c for c in df.columns if c.endswith("_quality")]
    exclude = set(exclude)
    minimum = min_share * len(df)
    target_cols = [c for c in all_quality_cols if df[c].sum() > minimum and c not in exclude]
    feature_cols = [c for c in df.columns if c not in all_quality_cols]
    return target_cols, feature_cols, all_quality_cols


def build_xy(df: pd.DataFrame, min_share: float = 0.01, lags=(1, 5, 15), windows=(5, 15)):
    """Paper preparation: targets, temporal features, drop warm-up rows. Returns ``X, y``."""
    target_cols, feature_cols, all_quality_cols = split_columns(df, min_share)
    df = add_temporal_features(df, feature_cols, lags, windows).dropna()
    feature_cols = [c for c in df.columns if c not in all_quality_cols]
    return df[feature_cols].astype(np.float32), df[target_cols].astype(np.int8)


# ----------------------------------------------------------------------------
# ported from MultiLabel_AirflowQualityPrediction_Paper.ipynb (logic unchanged)
# ----------------------------------------------------------------------------
def add_temporal_features(df, feature_cols, lags=(1, 5, 15), windows=(5, 15)):
    new_features = []
    for col in feature_cols:
        for lag in lags:
            new_features.append(df[col].shift(lag).to_frame(name=f"{col}_lag{lag}"))
        for w in windows:
            new_features.append(df[col].rolling(w).mean().to_frame(name=f"{col}_rollmean{w}"))
            new_features.append(df[col].rolling(w).std().to_frame(name=f"{col}_rollstd{w}"))
    return pd.concat([df.copy()] + new_features, axis=1)


def make_classifier(model_type: str = "lgbm", pos: int = 1, neg: int = 1):
    if model_type == "lgbm":
        return LGBMClassifier(n_estimators=1000, learning_rate=0.03, num_leaves=63, min_child_samples=100,
                              force_row_wise=True, subsample=0.8, colsample_bytree=0.8,
                              scale_pos_weight=neg / pos, importance_type="gain", random_state=42,
                              n_jobs=-1, verbosity=-1)
    if model_type == "logreg":
        return LogisticRegression(max_iter=2000, class_weight="balanced")
    if model_type == "rf":
        return RandomForestClassifier(n_estimators=200, class_weight="balanced", random_state=42, n_jobs=-1)
    raise ValueError(f"model_type must be one of {MODEL_TYPES}")


def train_models(X_train, y_train, model_type="lgbm"):
    models = {}
    for col in y_train.columns:
        classes = np.unique(y_train[col])
        if len(classes) < 2:
            models[col] = {"single_class": classes[0]}
            continue
        pos = max((y_train[col] == 1).sum(), 1)
        neg = (y_train[col] == 0).sum()
        model = make_classifier(model_type, pos, neg)
        model.fit(X_train, y_train[col])
        models[col] = model
    return models


def predict_probs(models, X):
    probs = {}
    for col, model in models.items():
        if isinstance(model, dict):
            probs[col] = np.full(len(X), model["single_class"])
        else:
            probs[col] = model.predict_proba(X)[:, 1]
    return probs


def optimize_thresholds(models, X_val, y_val):
    """Per flag, the probability threshold with maximal F1 on the validation split."""
    probs = predict_probs(models, X_val)
    thresholds = {}
    for col, p in probs.items():
        if y_val[col].sum() == 0:
            thresholds[col] = 0.5
            continue
        precisions, recalls, ts = precision_recall_curve(y_val[col], p)
        f1_scores = 2 * (precisions * recalls) / (precisions + recalls + 1e-8)
        best_idx = np.argmax(f1_scores)
        thresholds[col] = ts[best_idx] if best_idx < len(ts) else 0.5
    return thresholds


def recall_at_k(y_true, y_scores, k=0.01):
    n_top = int(len(y_scores) * k)
    idx = np.argsort(y_scores)[::-1][:n_top]
    return y_true.iloc[idx].sum() / max(y_true.sum(), 1)


def evaluate(models, thresholds, X_test, y_test):
    """Per-flag metrics and global macro/micro F1 (all flags and flags with ≥ 1 % bad samples)."""
    probs = predict_probs(models, X_test)
    y_pred = pd.DataFrame(index=y_test.index)
    for col in probs:
        y_pred[col] = (probs[col] > thresholds[col]).astype(int)
    metrics = {}
    for col in y_test.columns:
        precision_array, recall_array, f1_array, support = precision_recall_fscore_support(
            y_test[col], y_pred[col], labels=[0, 1], zero_division=0)
        total = support[0] + support[1]
        scores = pd.Series(probs[col], index=y_test.index)
        metrics[col] = {
            "precision_good_0": precision_array[0], "recall_good_0": recall_array[0],
            "f1_good_0": f1_array[0], "support_good_0": support[0],
            "support_good_0_%": support[0] / total * 100 if total > 0 else 0,
            "precision_bad_1": precision_array[1], "recall_bad_1": recall_array[1],
            "f1_bad_1": f1_array[1], "support_bad_1": support[1],
            "support_bad_1_%": support[1] / total * 100 if total > 0 else 0,
            "precision": precision_score(y_test[col], y_pred[col], zero_division=0),
            "recall": recall_score(y_test[col], y_pred[col], zero_division=0),
            "f1": f1_score(y_test[col], y_pred[col], zero_division=0),
            "count_1_bad": int(y_test[col].sum()),
            "pr_auc": average_precision_score(y_test[col], probs[col]),
            "recall_at_1%": recall_at_k(y_test[col], scores, k=0.01),
            "recall_at_5%": recall_at_k(y_test[col], scores, k=0.05),
        }
    macro_f1 = f1_score(y_test.values.flatten(), y_pred.values.flatten(), average="macro")
    micro_f1 = f1_score(y_test.values.flatten(), y_pred.values.flatten(), average="micro")
    df_metrics = pd.DataFrame(metrics).T
    valid = df_metrics[df_metrics["support_bad_1_%"] >= 1].index
    y_true_f, y_pred_f = y_test[valid].values.flatten(), y_pred[valid].values.flatten()
    return (df_metrics, macro_f1, micro_f1,
            f1_score(y_true_f, y_pred_f, average="macro"), f1_score(y_true_f, y_pred_f, average="micro"))


def run_timeseries_cv(X, y, model_type="lgbm", n_splits=5, validation_fraction=0.2, verbose=False):
    """Expanding-window CV; in each fold the last ``validation_fraction`` of training sets thresholds.

    Returns ``{"metrics", "macro_f1", "micro_f1", "macro_f1_filtered", "micro_f1_filtered"}``
    (fold means; folds without bad samples in the test window are skipped).
    """
    all_metrics, macro, micro, macro_f, micro_f = [], [], [], [], []
    for fold, (train_idx, test_idx) in enumerate(TimeSeriesSplit(n_splits=n_splits).split(X), 1):
        X_train_full, X_test = X.iloc[train_idx], X.iloc[test_idx]
        y_train_full, y_test = y.iloc[train_idx], y.iloc[test_idx]
        if y_test.sum().sum() == 0:
            continue
        split = int(len(X_train_full) * (1 - validation_fraction))
        models = train_models(X_train_full.iloc[:split], y_train_full.iloc[:split], model_type)
        thresholds = optimize_thresholds(models, X_train_full.iloc[split:], y_train_full.iloc[split:])
        m, a, b, c, d = evaluate(models, thresholds, X_test, y_test)
        all_metrics.append(m)
        macro.append(a), micro.append(b), macro_f.append(c), micro_f.append(d)
        if verbose:
            print(f"{model_type} fold {fold}: macro F1 {a:.3f}, micro F1 {b:.3f}", flush=True)
    return {"metrics": pd.concat(all_metrics).groupby(level=0).mean(), "macro_f1": np.mean(macro),
            "micro_f1": np.mean(micro), "macro_f1_filtered": np.mean(macro_f),
            "micro_f1_filtered": np.mean(micro_f)}


# ----------------------------------------------------------------------------
# deployable model
# ----------------------------------------------------------------------------
@dataclass
class SensorQualityModel:
    """Fitted per-flag classifiers with F1-optimal thresholds.

    >>> model = SensorQualityModel.fit(X, y)          # last 20 % of X/y set thresholds
    >>> flags = model.predict(X_new)                   # 0/1 per quality flag
    """
    models: dict
    feature_cols: list
    target_cols: list
    thresholds: dict
    model_type: str = "lgbm"

    @classmethod
    def fit(cls, X: pd.DataFrame, y: pd.DataFrame, model_type: str = "lgbm",
            validation_fraction: float = 0.2) -> "SensorQualityModel":
        split = int(len(X) * (1 - validation_fraction))
        models = train_models(X.iloc[:split], y.iloc[:split], model_type)
        thresholds = optimize_thresholds(models, X.iloc[split:], y.iloc[split:])
        return cls(models, list(X.columns), list(y.columns), thresholds, model_type)

    def predict_proba(self, X: pd.DataFrame) -> pd.DataFrame:
        return pd.DataFrame(predict_probs(self.models, X[self.feature_cols]), index=X.index)

    def predict(self, X: pd.DataFrame) -> pd.DataFrame:
        probs = self.predict_proba(X)
        return pd.DataFrame({c: (probs[c] > self.thresholds[c]).astype(int) for c in self.target_cols},
                            index=X.index)

    def evaluate(self, X: pd.DataFrame, y: pd.DataFrame) -> dict:
        m, a, b, c, d = evaluate(self.models, self.thresholds, X[self.feature_cols], y[self.target_cols])
        return {"metrics": m, "macro_f1": a, "micro_f1": b, "macro_f1_filtered": c, "micro_f1_filtered": d}

    def feature_importance(self) -> pd.DataFrame:
        """Gain importance per flag, normalised to sum 1 per flag (LightGBM only)."""
        imp = pd.DataFrame({c: pd.Series(m.feature_importances_, index=self.feature_cols)
                            for c, m in self.models.items() if not isinstance(m, dict)})
        return imp.div(imp.sum(axis=0), axis=1)

    def save(self, path: Union[str, Path]) -> None:
        """Bundle format of the research code: models, feature_cols, target_cols, thresholds."""
        joblib.dump({"models": self.models, "feature_cols": self.feature_cols,
                     "target_cols": self.target_cols, "thresholds": self.thresholds,
                     "model_type": self.model_type}, path)

    @classmethod
    def load(cls, path: Union[str, Path]) -> "SensorQualityModel":
        b = joblib.load(path)
        return cls(b["models"], b["feature_cols"], b["target_cols"], b["thresholds"], b.get("model_type", "lgbm"))


def feature_group(name: str) -> str:
    """Raw value, lagged value, rolling mean or rolling std (for grouped importance)."""
    if "rollstd" in name:
        return "Rolling Std (Variability)"
    if "rollmean" in name:
        return "Rolling Mean (Trend)"
    if "lag" in name:
        return "Lagged Value"
    return "Raw Value"
