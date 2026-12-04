"""Model-input table for the two-stage forecaster, built from a :class:`vodiwabeka.Dataset`.

Equivalent to ``preprocessing.prepare_data`` of the research code and to
``prepare_features.py`` of the Figshare package (151 columns, 95 shared predictors
for the paper configuration).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import pandas as pd

from .. import features
from ..data import FREQ, Dataset

# signals used by the paper (air header pressure and valve opening are excluded)
PROCESS_SUBSYSTEMS = ("airflow", "effluent", "oxygen", "temperature", "denitrification", "nitrification",
                      "ammonium", "current", "frequency", "operating_hours")


@dataclass
class ForecastData:
    data: pd.DataFrame             # signals + targets + lags + calendar (after lag warm-up)
    observed: pd.DataFrame         # measurement mask of the input signals (full grid)
    target_observed: pd.DataFrame  # regression labels measured (current and frequency)
    state_observed: pd.DataFrame   # classification labels measured (frequency)
    source_time: pd.DataFrame      # interval start of the last measured value per signal
    features: list                 # shared exogenous predictors (process lags + cyclic calendar)
    powers: list                   # regression targets, e.g. compressor_1_power_proxy
    states: list                   # classification targets, e.g. compressor_1_is_on
    trimmed_trailing_rows: int


def prepare(dataset: Dataset, subsystems: Iterable[str] = PROCESS_SUBSYSTEMS,
            process_lags: Iterable[int] = (8, 12, 16), trim_trailing: bool = True) -> ForecastData:
    """Targets, process lags and calendar features on the causal, forward-filled signals.

    * load proxy and ON state per compressor (:func:`vodiwabeka.features.add_compressor_targets`),
    * lags of all non-motor signals and of ``num_active_compressors``,
    * cyclic local calendar,
    * the first ``max(process_lags)`` intervals are dropped (lag warm-up),
    * trailing intervals after the last jointly measured motor interval are dropped.
    """
    process_lags = tuple(process_lags)
    ds = dataset.select(subsystems=subsystems)
    filled, observed = ds.signals, ds.observed
    if filled.isna().any().any():
        raise ValueError("Leading missing measurements: choose an explicit start period, never back-fill.")
    ids = features.compressor_ids(filled.columns)
    motor = [f"{c}_frequency" for c in ids] + [f"{c}_current" for c in ids]
    source_time = pd.DataFrame({c: pd.Series(filled.index.where(observed[c]), index=filled.index).ffill()
                                for c in filled}, index=filled.index)
    target_observed, state_observed = features.target_masks(observed)
    last = target_observed.index[target_observed.all(axis=1)].max()
    if pd.isna(last):
        raise ValueError("No jointly observed compressor targets.")
    trimmed = int((filled.index > last).sum()) if trim_trailing else 0

    data = features.add_compressor_targets(filled)
    operational = [c for c in filled if c not in motor] + ["num_active_compressors"]
    data = features.add_calendar(features.add_lags(data, operational, process_lags))
    data = data.iloc[max(process_lags):]
    if trim_trailing:
        data = data.loc[:last]
    if data.isna().any().any():
        raise ValueError("Unexpected missing features after lag warm-up.")
    data = data.asfreq(FREQ)  # skforecast requires an explicit regular frequency
    shared = [c for c in data if "_lag_" in c or c.endswith(("_sin", "_cos"))]
    powers = sorted(target_observed.columns)
    states = [p.replace("_power_proxy", "_is_on") for p in powers]
    return ForecastData(data=data, observed=observed, target_observed=target_observed.reindex(data.index),
                        state_observed=state_observed[states].reindex(data.index), source_time=source_time,
                        features=shared, powers=powers, states=states, trimmed_trailing_rows=trimmed)
