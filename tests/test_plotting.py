import pandas as pd
import pytest

from vodiwabeka import data, registry

plt = pytest.importorskip("matplotlib.pyplot")
from vodiwabeka import plotting  # noqa: E402


def make_dataset():
    idx = pd.date_range("2025-06-01", periods=96, freq="15min", tz="UTC", name="interval_start")
    cols = ["do_concentration_l1_t1", "do_concentration_l1_t2", "air_volume_l1_t1_1"]
    signals = pd.DataFrame({c: range(96) for c in cols}, index=idx, dtype=float)
    observed = pd.DataFrame(True, index=idx, columns=cols)
    observed.iloc[10:20, 0] = False
    return data.Dataset(signals, observed, registry.as_frame([registry.BY_NAME[c] for c in cols]))


def test_plot_groups_by_unit_and_hides_filled_values():
    import matplotlib
    matplotlib.use("Agg")
    fig = plotting.plot_signals(make_dataset())
    axes = fig.axes
    assert len(axes) == 2                                    # mg/L and m³
    line = axes[0].lines[0]
    y = pd.Series(line.get_ydata())
    assert y.iloc[10:20].isna().all() and y.iloc[:10].notna().all()
    assert len(axes[0].patches) == 1                         # one shaded filled run
    plt.close(fig)


def test_plot_by_signal_and_empty_selection():
    import matplotlib
    matplotlib.use("Agg")
    fig = plotting.plot_signals(make_dataset(), subsystems=["oxygen"], by="signal")
    assert len(fig.axes) == 2
    plt.close(fig)
    with pytest.raises(ValueError):
        plotting.plot_signals(make_dataset(), columns=[])
