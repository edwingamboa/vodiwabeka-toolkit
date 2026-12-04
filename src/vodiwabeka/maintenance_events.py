"""Reconstruct diffuser cleaning events from routine aeration data.

The plant cleans its membrane diffusers basin by basin with acetic acid (operator statement:
*beckenweise Säuern mit CH₃COOH*, usually in spring and autumn); the dates are not documented.
During a cleaning the basin is aerated continuously for many hours, so dissolved oxygen
saturates (≈ 5 mg/L, the upper end of the sensor range), while the other basins keep their normal
intermittent aeration. :func:`detect_cleaning` finds such periods; :func:`before_after` compares
aeration indicators of each basin before and after its cleaning.

Without a maintenance log the detected events are reconstructions: they agree with the operator's
description (one basin after another, autumn), but their exact start and end are inferred.
"""
from __future__ import annotations

from typing import Iterable, Optional

import numpy as np
import pandas as pd

from .data import LOCAL_TIMEZONE, Dataset

TANKS = ((1, 1), (1, 2), (2, 1), (2, 2))


def tank_signals(dataset: Dataset, tanks: Iterable[tuple] = TANKS) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Measured air volume (sum of the diffuser fields) and dissolved oxygen per tank; NaN = not measured."""
    sig = dataset.signals.where(dataset.observed)
    air, o2 = {}, {}
    for line, tank in tanks:
        fields = [c for c in sig if c.startswith(f"air_volume_l{line}_t{tank}_")]
        if not fields:
            raise KeyError(f"No air-volume signals for line {line}, tank {tank}")
        name = f"L{line}-T{tank}"
        air[name] = sig[fields].sum(axis=1, min_count=len(fields))
        o2[name] = sig[f"do_concentration_l{line}_t{tank}"]
    return pd.DataFrame(air), pd.DataFrame(o2)


def _runs(mask: np.ndarray):
    """Start/stop positions of consecutive True values."""
    padded = np.r_[False, mask, False].astype(int)
    edges = np.flatnonzero(np.diff(padded))
    return list(zip(edges[::2], edges[1::2]))


def detect_cleaning(dataset: Dataset, tanks: Iterable[tuple] = TANKS, air_on: float = 50.0,
                    min_hours: float = 4.0, o2_saturation: float = 4.9, max_others_aerated: float = 0.8,
                    merge_gap_hours: float = 24.0) -> pd.DataFrame:
    """Periods of continuous aeration in a single basin with saturated oxygen.

    A candidate is a run of at least ``min_hours`` in which the basin's air volume stays above
    ``air_on`` (m³ per 15 min) and its oxygen reaches ``o2_saturation``, while the other basins are
    aerated in at most ``max_others_aerated`` of the intervals (excludes plant-wide high load).
    Candidates of the same basin less than ``merge_gap_hours`` apart are merged into one event.

    Returns one row per event: tank, start/end (UTC and local), hours of continuous aeration,
    median air volume and oxygen, share of the other basins aerated.
    """
    air, o2 = tank_signals(dataset, tanks)
    on = air.gt(air_on)
    step = pd.Timedelta(minutes=15)
    min_len = int(round(min_hours * 4))
    candidates = []
    for tank in air:
        for i, j in _runs(on[tank].to_numpy()):
            if j - i < min_len:
                continue
            seg = slice(i, j)
            others = on.drop(columns=tank).iloc[seg].to_numpy().mean()
            if o2[tank].iloc[seg].max() < o2_saturation or others > max_others_aerated:
                continue
            candidates.append({"tank": tank, "start": air.index[i], "end": air.index[j - 1] + step,
                               "aerated_hours": (j - i) / 4, "i": i, "j": j})
    rows = []
    for tank, group in pd.DataFrame(candidates or [{"tank": None}]).dropna(subset=["tank"]).groupby("tank", sort=False):
        group = group.sort_values("start")
        current = None
        for r in group.to_dict("records"):
            if current and r["start"] - current["end"] <= pd.Timedelta(hours=merge_gap_hours):
                current["end"], current["j"] = r["end"], r["j"]
                current["aerated_hours"] += r["aerated_hours"]
                current["parts"] += 1
            else:
                if current:
                    rows.append(current)
                current = dict(r, parts=1)
        rows.append(current)
    out = []
    for r in rows:
        seg = slice(r["i"], r["j"])
        out.append({
            "tank": r["tank"], "start_utc": r["start"], "end_utc": r["end"],
            "start_local": r["start"].tz_convert(LOCAL_TIMEZONE).strftime("%Y-%m-%d %H:%M"),
            "end_local": r["end"].tz_convert(LOCAL_TIMEZONE).strftime("%Y-%m-%d %H:%M"),
            "aerated_hours": r["aerated_hours"], "parts": r["parts"],
            "air_median": float(air[r["tank"]].iloc[seg][on[r["tank"]].iloc[seg]].median()),
            "o2_median": float(o2[r["tank"]].iloc[seg][on[r["tank"]].iloc[seg]].median()),
            "others_aerated_share": float(on.drop(columns=r["tank"]).iloc[seg].to_numpy().mean()),
        })
    columns = ["tank", "start_utc", "end_utc", "start_local", "end_local", "aerated_hours", "parts",
               "air_median", "o2_median", "others_aerated_share"]
    return pd.DataFrame(out, columns=columns).sort_values("start_utc").reset_index(drop=True)


def before_after(dataset: Dataset, events: pd.DataFrame, window_days: int = 21, settle_days: int = 4,
                 air_on: float = 50.0) -> pd.DataFrame:
    """Aeration indicators of each cleaned basin before and after its cleaning.

    Before: ``window_days`` ending the day before the event. After: ``window_days`` starting
    ``settle_days`` after the event end. Indicators: median air volume and median oxygen while
    aerated, share of aerated intervals, air volume per day.

    The comparison is descriptive: season, load and set-point changes act at the same time.
    """
    air, o2 = tank_signals(dataset)
    rows = []
    for ev in events.itertuples():
        a, o = air[ev.tank], o2[ev.tank]
        windows = {"before": (ev.start_utc - pd.Timedelta(days=window_days + 1), ev.start_utc - pd.Timedelta(days=1)),
                   "after": (ev.end_utc + pd.Timedelta(days=settle_days),
                             ev.end_utc + pd.Timedelta(days=settle_days + window_days))}
        row = {"tank": ev.tank, "event_start_local": ev.start_local}
        for label, (lo, hi) in windows.items():
            seg = pd.DataFrame({"air": a, "o2": o}).loc[lo:hi].dropna()
            aerated = seg.air > air_on
            row[f"air_aerated_{label}"] = float(seg.air[aerated].median())
            row[f"o2_aerated_{label}"] = float(seg.o2[aerated].median())
            row[f"aerated_share_{label}"] = float(aerated.mean())
            row[f"air_per_day_{label}"] = float(seg.air.mean() * 96)
        rows.append(row)
    out = pd.DataFrame(rows)
    if len(out):
        out["air_per_day_change_%"] = (out.air_per_day_after / out.air_per_day_before - 1) * 100
        out["o2_aerated_change"] = out.o2_aerated_after - out.o2_aerated_before
    return out
