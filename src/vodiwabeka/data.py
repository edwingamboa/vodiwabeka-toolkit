"""Data layer: load SCADA exports or the cleaned data package into one canonical form.

A :class:`Dataset` holds three aligned objects on a regular 15-minute UTC grid
(index = interval start):

* ``signals``  – values, causally forward-filled (never back-filled),
* ``observed`` – Boolean mask, ``True`` where the value was actually measured,
* ``variables`` – one row of metadata per signal column.

Two sources produce the same structure:

* :func:`load_exports` – raw Siemens PCS 7 CSV exports (``;`` separated, decimal
  comma, German local time), mapped to canonical names via :mod:`vodiwabeka.registry`.
* :func:`load_package` – the cleaned package format used for the Figshare deposit
  (``cleaned_signals.csv``, ``observation_masks.csv``, ``variables.csv``).

:func:`export_package` writes a :class:`Dataset` back to that package format.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Optional, Tuple, Union

import numpy as np
import pandas as pd

from . import registry

LOCAL_TIMEZONE = "Europe/Berlin"
FREQ = "15min"
INDEX_NAME = "interval_start"
PathLike = Union[str, Path]


@dataclass
class Dataset:
    signals: pd.DataFrame
    observed: pd.DataFrame
    variables: pd.DataFrame

    def __post_init__(self) -> None:
        if not self.signals.index.equals(self.observed.index):
            raise ValueError("signals and observed must share the same index")
        if list(self.signals.columns) != list(self.observed.columns):
            raise ValueError("signals and observed must share the same columns")

    @property
    def columns(self) -> list[str]:
        return list(self.signals.columns)

    def select(self, columns: Optional[Iterable[str]] = None,
               subsystems: Optional[Iterable[str]] = None,
               lines: Optional[Iterable[int]] = None,
               period: Optional[Tuple[str, str]] = None) -> "Dataset":
        """Subset by columns and/or subsystems/lines and/or local-time period ``(start, end)``.

        ``end`` is inclusive by calendar day, e.g. ``("2025-03-01", "2025-03-31")``.
        """
        cols = self.columns if columns is None else [c for c in columns]
        if subsystems is not None or lines is not None:
            wanted = {v.name for v in registry.select(subsystems, lines)}
            cols = [c for c in cols if c in wanted]
        missing = [c for c in cols if c not in self.signals.columns]
        if missing:
            raise KeyError(f"Columns not in dataset: {missing}")
        index = self.signals.index
        if period is not None:
            start = local_to_utc_timestamp(period[0])
            end = local_to_utc_timestamp(pd.Timestamp(period[1]) + pd.Timedelta(days=1))
            index = index[(index >= start) & (index < end)]
        return Dataset(self.signals.loc[index, cols], self.observed.loc[index, cols],
                       self.variables.loc[[c for c in cols if c in self.variables.index]])

    def coverage(self) -> pd.DataFrame:
        """Per signal: first/last measured interval and share of measured intervals."""
        rows = {}
        for c in self.columns:
            obs = self.observed[c]
            idx = obs.index[obs]
            rows[c] = {"first_measured": idx.min() if len(idx) else pd.NaT,
                       "last_measured": idx.max() if len(idx) else pd.NaT,
                       "measured_share": float(obs.mean())}
        return pd.DataFrame.from_dict(rows, orient="index")

    def summary(self, by: Optional[str] = "subsystem") -> pd.DataFrame:
        """Overview table of the signals, statistics on measured values only.

        ``by="subsystem"``: one row per signal group (label, number of signals, unit, lines,
        measured share, first/last measured local date, min/median/max over all signals of the
        group). ``by=None``: one row per signal.
        """
        meta = registry.as_frame().reindex(self.columns)
        if "unit" in self.variables:
            meta["unit"] = meta["unit"].fillna(self.variables["unit"].reindex(self.columns))
        measured = self.signals.where(self.observed)
        cov = self.coverage()
        local = lambda t: t.tz_convert(LOCAL_TIMEZONE).strftime("%Y-%m-%d") if pd.notna(t) else ""
        if by is None:
            out = pd.DataFrame({
                "subsystem": meta["subsystem"], "line": meta["line"].astype("Int64"), "tank": meta["tank"],
                "unit": meta["unit"], "measured_%": (cov.measured_share * 100).round(2),
                "first_measured": cov.first_measured.map(local), "last_measured": cov.last_measured.map(local),
                "min": measured.min(), "median": measured.median(), "max": measured.max()})
            out.index.name = "signal"
            return out
        if by != "subsystem":
            raise ValueError("by must be 'subsystem' or None")
        rows = []
        for group, cols in meta.groupby("subsystem", sort=False).groups.items():
            cols = list(cols)
            values = measured[cols].stack()
            lines = sorted({int(x) for x in meta.loc[cols, "line"].dropna()})
            rows.append({
                "subsystem": group, "description": registry.SUBSYSTEM_LABELS.get(group, group),
                "signals": len(cols), "unit": ", ".join(sorted(set(meta.loc[cols, "unit"].dropna()))),
                "lines": ", ".join(map(str, lines)) if lines else "plant",
                "measured_%": round(float(self.observed[cols].to_numpy().mean() * 100), 2),
                "first_measured": local(cov.loc[cols, "first_measured"].min()),
                "last_measured": local(cov.loc[cols, "last_measured"].max()),
                "min": values.min(), "median": values.median(), "max": values.max()})
        return pd.DataFrame(rows).set_index("subsystem")


# ----------------------------------------------------------------------------
# time handling
# ----------------------------------------------------------------------------
def local_to_utc(index: Iterable) -> pd.DatetimeIndex:
    """Naive German local timestamps (export file order) -> UTC.

    The repeated autumn daylight-saving hour is resolved from the original file
    order (``ambiguous='infer'``); the index must therefore not be sorted before.
    """
    index = pd.DatetimeIndex(index)
    if index.hasnans or index.tz is not None:
        raise ValueError("Expected valid naive local export timestamps.")
    result = index.tz_localize(LOCAL_TIMEZONE, ambiguous="infer", nonexistent="raise").tz_convert("UTC")
    if not result.is_unique or not result.is_monotonic_increasing:
        raise ValueError("Export is not unique and chronological after localization.")
    return result


def local_to_utc_timestamp(value) -> pd.Timestamp:
    ts = pd.Timestamp(value)
    return (ts.tz_localize(LOCAL_TIMEZONE) if ts.tz is None else ts).tz_convert("UTC")


def regularize(raw: pd.DataFrame, variables: pd.DataFrame,
               start: Optional[pd.Timestamp] = None,
               end: Optional[pd.Timestamp] = None) -> Dataset:
    """Place raw UTC measurements on the regular 15-minute grid and forward-fill causally.

    Leading gaps (before a signal's first measurement) stay ``NaN``; nothing is back-filled.
    """
    if raw.index.tz is None or str(raw.index.tz) != "UTC" or not raw.index.is_unique:
        raise ValueError("Input must have a unique UTC index.")
    raw = raw.sort_index()
    if (raw.index != raw.index.floor(FREQ)).any():
        raise ValueError("Off-grid timestamp in source data.")
    grid = pd.date_range(start or raw.index.min(), end or raw.index.max(), freq=FREQ, tz="UTC",
                         name=INDEX_NAME)
    raw = raw.reindex(grid)
    observed = raw.notna()
    signals = raw.ffill()
    values = signals.to_numpy(dtype=float)
    if np.isinf(values).any():
        raise ValueError("Infinite sensor values.")
    return Dataset(signals, observed, variables)


# ----------------------------------------------------------------------------
# sources
# ----------------------------------------------------------------------------
def read_export(path: PathLike, tags: Optional[Iterable[str]] = None) -> pd.DataFrame:
    """One PCS 7 export file -> raw frame with UTC index and raw tag columns."""
    frame = pd.read_csv(path, sep=";", decimal=",")
    stamps = pd.to_datetime(frame["Date"].astype(str) + " " + frame["Time"].astype(str),
                            format="%d.%m.%Y %H:%M:%S", errors="raise")
    frame.index = local_to_utc(stamps)
    frame.index.name = INDEX_NAME
    frame = frame.drop(columns=["Date", "Time"])
    return frame[list(tags)] if tags is not None else frame


def find_export(data_dir: PathLike, name: str) -> Optional[Path]:
    """Export file for a registry file key: ``<name>`` or ``<any plant prefix>_<name>``."""
    data_dir = Path(data_dir)
    if (data_dir / name).exists():
        return data_dir / name
    matches = sorted(p for p in data_dir.glob(f"*_{name}") if p.is_file())
    if len(matches) > 1:
        raise ValueError(f"Ambiguous export files for {name}: {[m.name for m in matches]}")
    return matches[0] if matches else None


def load_exports(data_dir: PathLike,
                 subsystems: Optional[Iterable[str]] = None,
                 lines: Optional[Iterable[int]] = None,
                 skip_missing_files: bool = False) -> Dataset:
    """Load raw PCS 7 exports listed in the registry and return a canonical :class:`Dataset`."""
    data_dir = Path(data_dir)
    selected = registry.select(subsystems, lines)
    by_file: dict[str, list[registry.Variable]] = {}
    for v in selected:
        by_file.setdefault(v.file, []).append(v)
    frames, used = [], []
    for fname, variables in by_file.items():
        path = find_export(data_dir, fname)
        if path is None:
            if skip_missing_files:
                continue
            raise FileNotFoundError(data_dir / fname)
        frame = read_export(path, [v.tag for v in variables])
        frames.append(frame.rename(columns={v.tag: v.name for v in variables}))
        used.extend(variables)
    if not frames:
        raise FileNotFoundError(f"No export files found in {data_dir}")
    raw = pd.concat(frames, axis=1, join="outer").sort_index()
    order = [v.name for v in selected if v in used]
    raw = raw[order]
    return regularize(raw, registry.as_frame([v for v in selected if v in used]))


def load_package(package_dir: PathLike) -> Dataset:
    """Load the cleaned package format (Figshare deposit)."""
    package_dir = Path(package_dir)
    signals = pd.read_csv(package_dir / "cleaned_signals.csv", index_col=INDEX_NAME)
    observed = pd.read_csv(package_dir / "observation_masks.csv", index_col=INDEX_NAME)
    for frame in (signals, observed):
        frame.index = pd.to_datetime(frame.index, utc=True)
        frame.index.name = INDEX_NAME
    observed = observed.astype(bool)
    variables = pd.read_csv(package_dir / "variables.csv").set_index("column")
    variables.index.name = "name"
    return Dataset(signals, observed, variables)


def export_package(dataset: Dataset, out_dir: PathLike, readme: Optional[str] = None) -> Path:
    """Write a :class:`Dataset` in the cleaned package format, with SHA-256 manifest."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    dataset.signals.to_csv(out / "cleaned_signals.csv", index_label=INDEX_NAME)
    dataset.observed.to_csv(out / "observation_masks.csv", index_label=INDEX_NAME)
    meta = dataset.variables.reindex(dataset.columns)
    table = pd.DataFrame({
        "column": dataset.columns,
        "description": meta.get("description", pd.Series(index=meta.index, dtype=object)).to_numpy(),
        "unit": meta.get("unit", pd.Series(index=meta.index, dtype=object)).to_numpy(),
        "aggregation": "15-minute mean",
        "missing_data_rule": "Causal forward fill; original measured status in observation_masks.csv.",
    })
    table.to_csv(out / "variables.csv", index=False)
    if readme:
        (out / "README.md").write_text(readme, encoding="utf-8")
    files = sorted(p for p in out.iterdir() if p.is_file() and p.name != "MANIFEST.json")
    manifest = {"sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in files}}
    (out / "MANIFEST.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return out
