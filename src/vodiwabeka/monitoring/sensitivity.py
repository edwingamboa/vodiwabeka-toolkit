"""Residual-based deviation monitoring and synthetic sensitivity of the two-stage forecaster.

Alarm rule: per blower and model, strict exceedance of the validation 95th percentile of the
normalized signed residual ``(target - forecast) / mean ON load``, scored on measured ON
intervals at lead 8 (one score per 2-h block). Alerts are dated at target-interval completion.

Sensitivity: the measured motor current of one blower is increased (step or drift) at fixed
frequency and process controls; the load proxy and the real history are rebuilt at every
forecast origin. Two models are compared: the autoregressive pipeline (``ar``) and an
exogenous-only magnitude control without load history (``no_power_ar``).

Reproduces ``papers/review/final_monitoring.py`` of the research code for
Gamboa, Gießler & Engelke, "Reading the Signals of Aeration" (Digital Water, under review).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from itertools import product
from typing import Iterable, Optional

import numpy as np
import pandas as pd

from .. import forecasting
from ..data import Dataset, local_to_utc_timestamp
from ..forecasting.evaluation import metrics
from .core import ExogenousMagnitude, alarm_threshold, injection_factors

MODELS = ("ar", "no_power_ar")
LIMITATIONS = (
    "Synthetic sensitivity only, no physical fault labels or verified healthy reference.",
    "Reference alarm rate is calibrated on validation; test rates may differ.",
    "Process/control variables may be affected by real faults; holding them fixed is a scenario assumption.",
    "Detection evaluated on ON lead-8 samples every 2h; gaps/OFF periods limit delay interpretation.",
    "Alarmed score-hours equal alarmed samples times 2h, not confirmed continuous detection duration.",
    "Absorption/capture fractions are signed and need not lie in [0,1].",
    "Model without power history is a control, not selected by test MAE.",
)


@dataclass
class SensitivityConfig:
    reference_rate: float = 0.05
    lead: int = 8
    amplitudes: tuple = (0.05, 0.10)
    profiles: tuple = ("step", "drift")
    durations_hours: tuple = (12, 24)
    onsets_local: tuple = ("2025-12-08 00:00", "2025-12-22 00:00")


@dataclass
class MonitoringResult:
    tables: dict = field(default_factory=dict)   # clean_metrics, training, calibration, scenarios, summary
    thresholds: dict = field(default_factory=dict)


def inject_current(dataset: Dataset, power: str, onset: pd.Timestamp, duration_hours: float,
                   amplitude: float, profile: str) -> Dataset:
    """Copy of ``dataset`` with the measured current of one blower increased while it runs.

    Only measured current on measured ON samples is changed; masks, frequency and all other
    signals stay identical. The causal forward fill is re-applied to the altered measurements.
    """
    current = power.replace("_power_proxy", "_current")
    frequency = power.replace("_power_proxy", "_frequency")
    raw = dataset.signals.where(dataset.observed).astype(float)
    factors = injection_factors(raw.index, onset, duration_hours, amplitude, profile)
    on = raw[frequency].gt(0)
    raw.loc[on, current] *= factors.loc[on]
    return Dataset(raw.ffill(), dataset.observed.copy(), dataset.variables)


def _gate(frame: pd.DataFrame, gate: float) -> pd.DataFrame:
    frame = frame.copy()
    frame["pred_state"] = frame.probability_on.ge(gate).astype(int)
    frame["pred_tuned"] = frame.pred_regressor * frame.pred_state
    frame["pred_default"] = frame.pred_regressor * frame.probability_on.ge(.5)
    frame["pred_oracle"] = frame.pred_regressor * frame.true_state
    frame["false_positive"] = frame.true_state.eq(0) & frame.pred_state.eq(1)
    frame["false_negative"] = frame.true_state.eq(1) & frame.pred_state.eq(0)
    frame["oracle_error_difference"] = ((frame.target - frame.pred_tuned).abs()
                                        - (frame.target - frame.pred_oracle).abs())
    return frame


def run_sensitivity(dataset: Dataset, fd: forecasting.ForecastData, results: dict, forecasters: dict,
                    config: Optional[SensitivityConfig] = None,
                    subsystems: Iterable[str] = forecasting.PROCESS_SUBSYSTEMS,
                    progress: bool = False) -> MonitoringResult:
    """Calibrate alarm thresholds on validation and simulate current deviations in the test period.

    ``results`` and ``forecasters`` come from :func:`vodiwabeka.forecasting.run_experiment` with
    ``return_forecasters=True``; ``dataset`` is the dataset ``fd`` was prepared from.
    """
    config = config or SensitivityConfig()
    data, powers = fd.data, fd.powers
    gate = forecasters["test"].config.gate
    starts = {"val": local_to_utc_timestamp(forecasters["val"].config.validation_start_local),
              "test": local_to_utc_timestamp(forecasters["test"].config.test_start_local)}

    frames, models, clean_metrics, training = {}, {}, [], []
    for period in ("val", "test"):
        reference = results[period].frame
        ar = forecasters[period].models["regressor"]
        features = ar.exog_names_in_
        if any("power_proxy" in c or "_current" in c or "_frequency" in c for c in features):
            raise ValueError("Indirect motor magnitude feature in exogenous-only control")
        train = data.loc[data.index < starts[period]]
        no_ar = ExogenousMagnitude(ar.estimator.estimator, features).fit(
            train[powers], train[features], fd.target_observed.loc[train.index])
        if no_ar.training_rows_ != ar.estimator.label_audit_["observed_rows"]:
            raise ValueError("Training row populations differ")
        training.append({"period": period, "observed_rows": no_ar.training_rows_,
                         "ar_features": len(ar.lags) + 4 + 1 + len(features),
                         "no_power_ar_features": 1 + len(features)})
        for label in MODELS:
            frame = reference.copy()
            if label == "no_power_ar":
                for power in powers:
                    mask = frame.compressor.eq(power)
                    raw_pred = no_ar.predict(power, data.loc[frame.loc[mask, "timestamp"]], clip=False)
                    frame.loc[mask, "pred_regressor_raw"] = raw_pred
                    frame.loc[mask, "pred_regressor"] = np.maximum(raw_pred, 0)
            frame = _gate(frame, gate)
            frames[period, label] = frame
            models[period, label] = ar if label == "ar" else no_ar
            for unit, group in [("pooled", frame), *frame.groupby("compressor")]:
                clean_metrics.append({"period": period, "model": label, "compressor": unit,
                                      **metrics(group, "pred_tuned")})

    # thresholds are fixed on validation before any test deviation is simulated
    thresholds, calibration = {}, []
    train_index = data.index[data.index < starts["val"]]
    for power in powers:
        frequency = power.replace("_power_proxy", "_frequency")
        observed_on = fd.target_observed.loc[train_index, power] & data.loc[train_index, frequency].gt(0)
        scale = float(data.loc[train_index, power].loc[observed_on].mean())
        for model in MODELS:
            v = frames["val", model]
            v = v.loc[v.compressor.eq(power) & v.horizon.eq(config.lead) & v.true_state.eq(1) & v.target_observed]
            scores = (v.target - v.pred_tuned) / scale
            threshold = alarm_threshold(scores, config.reference_rate)
            thresholds[power, model] = scale, threshold
            t = frames["test", model]
            t = t.loc[t.compressor.eq(power) & t.horizon.eq(config.lead) & t.true_state.eq(1) & t.target_observed]
            calibration.append({
                "compressor": power, "model": model, "training_mean_on": scale,
                "threshold_normalized_residual": threshold, "validation_on_n": len(v),
                "validation_exceedance_rate": float((scores > threshold).mean()), "test_on_n": len(t),
                "test_reference_exceedance_rate": float(((t.target - t.pred_tuned) / scale > threshold).mean())})

    scenarios = []
    grid = list(product(powers, config.amplitudes, config.profiles, config.durations_hours, config.onsets_local))
    ar = models["test", "ar"]
    clean = frames["test", "ar"]
    for number, (power, amplitude, profile, hours, onset_local) in enumerate(grid):
        onset = local_to_utc_timestamp(onset_local)
        altered = forecasting.prepare(inject_current(dataset, power, onset, hours, amplitude, profile),
                                      subsystems=subsystems).data
        pd.testing.assert_frame_equal(data[ar.exog_names_in_], altered[ar.exog_names_in_], check_freq=False)
        frequency = power.replace("_power_proxy", "_frequency")
        np.testing.assert_array_equal(data[frequency], altered[frequency])
        affected = clean.loc[clean.compressor.eq(power) & clean.horizon.eq(config.lead)
                             & clean.timestamp.ge(onset)
                             & clean.timestamp.lt(onset + pd.Timedelta(hours=hours))].copy()
        injected = []
        for row in affected.itertuples():
            horizon = data.index[(data.index > row.origin) & (data.index <= row.timestamp)]
            # changed motor values enter the real window at every origin
            last = altered.loc[:row.origin, powers].iloc[-ar.window_size:]
            pred = ar.predict(steps=config.lead, levels=[power], last_window=last,
                              exog=altered.loc[horizon, ar.exog_names_in_], suppress_warnings=True)
            injected.append(max(float(pred.loc[row.timestamp, "pred"]), 0) * (row.probability_on >= gate))
        affected["injected_ar_prediction"] = injected
        affected["injected_target"] = altered.loc[affected.timestamp, power].to_numpy()
        affected = affected.loc[affected.true_state.eq(1) & affected.target_observed]
        for model in MODELS:
            scale, threshold = thresholds[power, model]
            original = frames["test", model].set_index(["compressor", "timestamp"])
            base_pred = original.loc[[(power, ts) for ts in affected.timestamp], "pred_tuned"].to_numpy()
            # exogenous-only predictions are unchanged: all exog and state inputs are identical
            injected_pred = affected.injected_ar_prediction.to_numpy() if model == "ar" else base_pred
            base_residual = affected.target.to_numpy() - base_pred
            injected_residual = affected.injected_target.to_numpy() - injected_pred
            alarm = injected_residual / scale > threshold
            base_alarm = base_residual / scale > threshold
            alarm_times = affected.loc[alarm, "target_interval_end"]
            new_alarm_times = affected.loc[alarm & ~base_alarm, "target_interval_end"]
            increment = affected.injected_target.to_numpy() - affected.target.to_numpy()
            change = injected_pred - base_pred
            scenarios.append({
                "scenario": number, "compressor": power, "model": model, "amplitude": amplitude,
                "profile": profile, "duration_hours": hours, "onset_utc": str(onset), "on_scores": len(affected),
                "reference_alarms": int(base_alarm.sum()), "injected_alarms": int(alarm.sum()),
                "new_alarm_scores": int((alarm & ~base_alarm).sum()),
                "alarm_score_share": float(alarm.mean()) if len(alarm) else None,
                "first_alarm_delay_hours": float((alarm_times.iloc[0] - onset).total_seconds() / 3600) if len(alarm_times) else None,
                "first_new_alarm_delay_hours": float((new_alarm_times.iloc[0] - onset).total_seconds() / 3600) if len(new_alarm_times) else None,
                "alarmed_score_hours": int(alarm.sum()) * 2,
                "new_detection": bool((alarm & ~base_alarm).any()),
                "mean_target_increment": float(increment.mean()) if len(increment) else None,
                "mean_prediction_increment": float(change.mean()) if len(change) else None,
                "residual_increment_sum": float((injected_residual - base_residual).sum()),
                "target_increment_sum": float(increment.sum()),
                "prediction_increment_sum": float(change.sum())})
        if progress and (number + 1) % 24 == 0:
            print(f"{number + 1}/{len(grid)} scenarios", flush=True)

    table = pd.DataFrame(scenarios)
    summary = table.groupby(["model", "amplitude", "profile", "duration_hours"], as_index=False).agg(
        scenarios=("scenario", "size"), evaluable_scenarios=("on_scores", lambda s: int((s > 0).sum())),
        on_scores=("on_scores", "sum"), new_detection_scenarios=("new_detection", "sum"),
        reference_alarms=("reference_alarms", "sum"), injected_alarms=("injected_alarms", "sum"),
        residual_increment_sum=("residual_increment_sum", "sum"),
        target_increment_sum=("target_increment_sum", "sum"),
        prediction_increment_sum=("prediction_increment_sum", "sum"))
    summary["residual_capture_fraction"] = summary.residual_increment_sum / summary.target_increment_sum.replace(0, np.nan)
    summary["prediction_absorption_fraction"] = summary.prediction_increment_sum / summary.target_increment_sum.replace(0, np.nan)
    tables = {"clean_metrics": pd.DataFrame(clean_metrics), "training": pd.DataFrame(training),
              "calibration": pd.DataFrame(calibration), "scenarios": table, "summary": summary}
    return MonitoringResult(tables=tables, thresholds=thresholds)
