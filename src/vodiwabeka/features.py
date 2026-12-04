"""Shared feature construction (compressor load proxy, operating state, calendar).

Logic is identical to the final preparation of the Digital Water paper
(``prepare_features.py`` in the Figshare package), so results stay comparable.
"""
from __future__ import annotations

from typing import Iterable

import numpy as np
import pandas as pd

from .data import LOCAL_TIMEZONE


def compressor_ids(columns: Iterable[str]) -> list[str]:
    """Compressor prefixes with both current and frequency, e.g. ``['compressor_1', ...]``."""
    cols = set(columns)
    ids = sorted(c[: -len("_frequency")] for c in cols if c.startswith("compressor_") and c.endswith("_frequency"))
    return [i for i in ids if f"{i}_current" in cols]


def add_compressor_targets(signals: pd.DataFrame) -> pd.DataFrame:
    """Add per-compressor load proxy (A·Hz = mean current × mean frequency) and ON state.

    Also adds ``num_active_compressors`` and ``total_system_power_proxy``.
    The proxy is not electrical power or energy.
    """
    data = signals.copy()
    ids = compressor_ids(data.columns)
    for cid in ids:
        f, i = data[f"{cid}_frequency"], data[f"{cid}_current"]
        if (f < 0).any() or (i < 0).any():
            raise ValueError(f"Negative motor current/frequency for {cid} needs explicit review.")
        data[f"{cid}_power_proxy"] = i * f
        data[f"{cid}_is_on"] = f.gt(0).astype(int)
    data["num_active_compressors"] = data[[f"{c}_is_on" for c in ids]].sum(axis=1)
    data["total_system_power_proxy"] = data[[f"{c}_power_proxy" for c in ids]].sum(axis=1)
    return data


def target_masks(observed: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Measured-label masks: regression needs current and frequency, state needs frequency."""
    ids = compressor_ids(observed.columns)
    reg = pd.DataFrame({f"{c}_power_proxy": observed[f"{c}_current"] & observed[f"{c}_frequency"] for c in ids},
                       index=observed.index)
    state = pd.DataFrame({f"{c}_is_on": observed[f"{c}_frequency"] for c in ids}, index=observed.index)
    return reg, state


def add_lags(data: pd.DataFrame, columns: Iterable[str], lags: Iterable[int] = (8, 12, 16)) -> pd.DataFrame:
    """Append ``<col>_lag_<k>`` columns (k intervals of 15 min, elapsed time on the UTC grid)."""
    lagged = {f"{c}_lag_{k}": data[c].shift(k) for c in columns for k in lags}
    return pd.concat([data, pd.DataFrame(lagged, index=data.index)], axis=1)


def add_calendar(data: pd.DataFrame) -> pd.DataFrame:
    """Cyclic calendar features in local civil time (month, ISO week, weekday, hour) + year/minute."""
    local = data.index.tz_convert(LOCAL_TIMEZONE)
    result = data.copy()
    result["year"], result["minute"] = local.year, local.minute
    values = {"month": (local.month, 12), "week": (local.isocalendar().week.to_numpy(), 52),
              "day_of_week": (local.dayofweek, 7), "hour": (local.hour, 24)}
    for name, (value, period) in values.items():
        result[name + "_sin"] = np.sin(2 * np.pi * np.asarray(value) / period)
        result[name + "_cos"] = np.cos(2 * np.pi * np.asarray(value) / period)
    return result
