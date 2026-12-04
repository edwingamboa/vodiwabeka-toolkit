import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from vodiwabeka import data, features, registry


def write_export(path, local_stamps, columns):
    stamps = pd.DatetimeIndex(local_stamps)
    frame = pd.DataFrame({"Date": stamps.strftime("%d.%m.%Y"), "Time": stamps.strftime("%H:%M:%S")})
    for name, values in columns.items():
        frame[name] = [("" if pd.isna(v) else str(v).replace(".", ",")) for v in values]
    frame.to_csv(path, sep=";", index=False)


def test_registry_is_consistent():
    names = [v.name for v in registry.VARIABLES]
    assert len(names) == len(set(names)) == 48
    assert {v.subsystem for v in registry.VARIABLES} == set(registry.SUBSYSTEMS)
    assert all(v.line is None or v.name.split("_l")[-1].startswith(str(v.line)) for v in registry.VARIABLES)


def test_select_filters_lines_and_keeps_plant_level():
    sel = registry.select(subsystems=["oxygen", "effluent"], lines=[1])
    assert {v.name for v in sel} == {"do_concentration_l1_t1", "do_concentration_l1_t2",
                                     "total_effluent_flow", "primary_clarifier_effluent_flow"}
    with pytest.raises(KeyError):
        registry.select(subsystems=["nope"])


def test_autumn_dst_hour_is_resolved_from_file_order():
    # 26.10.2025: 02:00-02:59 local occurs twice
    local = (list(pd.date_range("2025-10-26 01:30", "2025-10-26 02:45", freq="15min"))
             + list(pd.date_range("2025-10-26 02:00", "2025-10-26 03:00", freq="15min")))
    utc = data.local_to_utc(local)
    assert utc.is_unique and utc.is_monotonic_increasing
    assert (utc[1:] - utc[:-1] == pd.Timedelta("15min")).all()


def test_regularize_ffill_masks_and_no_backfill():
    idx = pd.DatetimeIndex(["2025-01-01 00:00", "2025-01-01 00:30", "2025-01-01 00:45"], tz="UTC")
    raw = pd.DataFrame({"a": [1.0, 3.0, np.nan], "b": [np.nan, 5.0, 6.0]}, index=idx)
    ds = data.regularize(raw, pd.DataFrame(index=["a", "b"]))
    assert len(ds.signals) == 4                       # 00:15 inserted
    assert ds.signals["a"].tolist() == [1.0, 1.0, 3.0, 3.0]
    assert ds.observed["a"].tolist() == [True, False, True, False]
    assert np.isnan(ds.signals["b"].iloc[0])          # leading gap is not back-filled
    with pytest.raises(ValueError):
        data.regularize(raw.set_axis(idx + pd.Timedelta("1min")), pd.DataFrame())


def test_load_exports_and_package_roundtrip(tmp_path):
    local = pd.date_range("2025-03-01 00:00", periods=8, freq="15min")
    write_export(tmp_path / "PLANT_BB_O2-Konz_2025.csv", local,
                 {"BB1Q01MWO_ival": [1.5, 1.6, np.nan, 1.8, 1.9, 2.0, 2.1, 2.2],
                  "BB1Q02MWO_ival": [0.5] * 8, "BB2Q01MWO_ival": [0.7] * 8, "BB2Q02MWO_ival": [0.9] * 8})
    ds = data.load_exports(tmp_path, subsystems=["oxygen"])
    assert ds.columns == ["do_concentration_l1_t1", "do_concentration_l1_t2",
                          "do_concentration_l2_t1", "do_concentration_l2_t2"]
    assert str(ds.signals.index.tz) == "UTC" and ds.signals.index[0] == pd.Timestamp("2025-02-28 23:00", tz="UTC")
    assert ds.signals["do_concentration_l1_t1"].iloc[2] == 1.6 and not ds.observed["do_concentration_l1_t1"].iloc[2]

    out = data.export_package(ds, tmp_path / "pkg")
    back = data.load_package(out)
    pd.testing.assert_frame_equal(back.signals, ds.signals, check_freq=False)
    pd.testing.assert_frame_equal(back.observed, ds.observed, check_freq=False)
    assert (out / "MANIFEST.json").exists()

    sub = ds.select(lines=[2], period=("2025-03-01", "2025-03-01"))
    assert sub.columns == ["do_concentration_l2_t1", "do_concentration_l2_t2"] and len(sub.signals) == 8


def test_compressor_targets():
    idx = pd.date_range("2025-01-01", periods=3, freq="15min", tz="UTC")
    sig = pd.DataFrame({"compressor_1_current": [10.0, 0.0, 12.0], "compressor_1_frequency": [40.0, 0.0, 50.0],
                        "compressor_2_current": [0.0, 5.0, 5.0], "compressor_2_frequency": [0.0, 20.0, 30.0]}, index=idx)
    out = features.add_compressor_targets(sig)
    assert out["compressor_1_power_proxy"].tolist() == [400.0, 0.0, 600.0]
    assert out["num_active_compressors"].tolist() == [1, 1, 2]
    assert out["total_system_power_proxy"].tolist() == [400.0, 100.0, 750.0]


# --- optional checks against the real data (skipped unless paths are set) -----
EXPORTS = os.environ.get("VODIWABEKA_EXPORTS")
PACKAGE = os.environ.get("VODIWABEKA_PACKAGE")


@pytest.mark.skipif(not (EXPORTS and PACKAGE), reason="set VODIWABEKA_EXPORTS and VODIWABEKA_PACKAGE")
def test_exports_reproduce_figshare_package():
    ex, pk = data.load_exports(EXPORTS), data.load_package(PACKAGE)
    idx, cols = pk.signals.index, pk.columns
    assert set(cols) <= set(ex.columns)
    assert (ex.signals.loc[idx, cols] - pk.signals[cols]).abs().max().max() == 0
    assert (ex.observed.loc[idx, cols] == pk.observed[cols]).all().all()


def test_summary_groups_and_uses_measured_values_only():
    idx = pd.date_range("2025-01-01", periods=4, freq="15min", tz="UTC", name="interval_start")
    signals = pd.DataFrame({"do_concentration_l1_t1": [1., 2., 2., 9.], "do_concentration_l2_t1": [3., 3., 3., 3.]}, index=idx)
    observed = pd.DataFrame(True, index=idx, columns=signals.columns)
    observed.iloc[3, 0] = False                                   # filled value 9 must not count
    ds = data.Dataset(signals, observed, registry.as_frame([registry.BY_NAME[c] for c in signals]))
    s = ds.summary()
    assert list(s.index) == ["oxygen"] and s.loc["oxygen", "signals"] == 2
    assert s.loc["oxygen", "max"] == 3 and s.loc["oxygen", "lines"] == "1, 2"
    assert s.loc["oxygen", "measured_%"] == 87.5
    per = ds.summary(by=None)
    assert per.loc["do_concentration_l1_t1", "max"] == 2 and per.loc["do_concentration_l1_t1", "line"] == 1
