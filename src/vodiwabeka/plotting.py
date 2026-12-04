"""Quick-look plots of a :class:`~vodiwabeka.data.Dataset` that keep measured and filled values apart.

The cleaned signals are causally forward-filled, so a plain line plot draws gaps as flat
segments that look like measurements. :func:`plot_signals` draws measured values as lines and
marks filled intervals separately. It needs matplotlib (``pip install vodiwabeka[plot]``).
"""
from __future__ import annotations

from typing import Iterable, Optional, Tuple

import pandas as pd

from .data import LOCAL_TIMEZONE, Dataset


def _runs(mask: pd.Series):
    """(start, end) timestamps of consecutive True values; end = start of the next interval."""
    if not mask.any():
        return []
    step = mask.index[1] - mask.index[0] if len(mask) > 1 else pd.Timedelta(minutes=15)
    group = (mask != mask.shift()).cumsum()
    return [(g.index[0], g.index[-1] + step) for _, g in mask[mask].groupby(group[mask])]


def plot_signals(dataset: Dataset, columns: Optional[Iterable[str]] = None,
                 subsystems: Optional[Iterable[str]] = None, lines: Optional[Iterable[int]] = None,
                 period: Optional[Tuple[str, str]] = None, by: str = "unit", show_filled: bool = True,
                 local_time: bool = True, height: float = 2.4, width: float = 11.0):
    """Stacked time-series panels, one per unit (``by="unit"``) or per signal (``by="signal"``).

    Selection works as in :meth:`Dataset.select` (columns, subsystems, lines, local-time period).
    Measured values are drawn as lines (unmeasured intervals left blank); with ``show_filled``
    the forward-filled intervals are shaded grey. Returns the matplotlib figure.
    """
    import matplotlib.pyplot as plt

    ds = dataset.select(columns=columns, subsystems=subsystems, lines=lines, period=period)
    if not ds.columns:
        raise ValueError("No signals selected")
    measured = ds.signals.where(ds.observed)
    if local_time:
        measured = measured.tz_convert(LOCAL_TIMEZONE)
    observed = ds.observed.set_axis(measured.index)
    meta = ds.variables.reindex(ds.columns)
    units = meta["unit"].fillna("") if "unit" in meta else pd.Series("", index=ds.columns)
    text_col = next((c for c in ("description", "verbose") if c in meta), None)
    descriptions = meta[text_col] if text_col else pd.Series(index=ds.columns, dtype=object)
    groups = ({u: list(units.index[units == u]) for u in dict.fromkeys(units)} if by == "unit"
              else {c: [c] for c in ds.columns})
    fig, axes = plt.subplots(len(groups), 1, figsize=(width, height * len(groups)), sharex=True,
                             squeeze=False)
    for ax, (key, cols) in zip(axes[:, 0], groups.items()):
        for c in cols:
            ax.plot(measured.index, measured[c], lw=0.8, label=c)
        if show_filled:
            filled = ~observed[cols].all(axis=1)
            for start, end in _runs(filled):
                ax.axvspan(start, end, color="0.85", lw=0, zorder=0)
        label = key if by == "unit" else f"{descriptions.get(key) or key}"
        ax.set_ylabel(label if by == "unit" else units[key])
        if by == "signal":
            ax.set_title(label, loc="left", fontsize=9)
        if len(cols) > 1 or by == "unit":
            ax.legend(fontsize=7, ncol=min(4, len(cols)), loc="upper right")
        ax.grid(alpha=0.3)
    axes[-1, 0].set_xlabel("local time" if local_time else "UTC")
    if show_filled:
        fig.text(0.01, 0.005, "grey = interval not measured (forward-filled value)", fontsize=7, color="0.4")
    fig.tight_layout()
    return fig
