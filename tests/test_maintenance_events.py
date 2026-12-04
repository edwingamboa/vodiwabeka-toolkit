import numpy as np
import pandas as pd

from vodiwabeka import registry
from vodiwabeka.data import Dataset
from vodiwabeka import maintenance_events as me


def plant(days=60, cleaning=None, plant_wide=None):
    """Four basins with intermittent aeration (1 h on / 1 h off); optional continuous runs."""
    idx = pd.date_range("2025-08-01", periods=days * 96, freq="15min", tz="UTC", name="interval_start")
    k = np.arange(len(idx))
    cols = {}
    for line, tank in me.TANKS:
        shift = (line * 2 + tank) % 4
        on = ((k + shift) // 4) % 2 == 0
        air = np.where(on, 150., 0.)
        o2 = np.where(on, 2.0, 0.5)
        for name, (start, hours) in (cleaning or {}).items():
            if name == f"L{line}-T{tank}":
                s = idx.get_loc(pd.Timestamp(start, tz="UTC")); air[s:s + hours * 4] = 300.; o2[s:s + hours * 4] = 5.0
        if plant_wide:
            s = idx.get_loc(pd.Timestamp(plant_wide[0], tz="UTC")); air[s:s + plant_wide[1] * 4] = 300.; o2[s:s + plant_wide[1] * 4] = 5.0
        cols[f"air_volume_l{line}_t{tank}_1"] = air / 2
        cols[f"air_volume_l{line}_t{tank}_2"] = air / 2
        cols[f"do_concentration_l{line}_t{tank}"] = o2
    signals = pd.DataFrame(cols, index=idx)
    observed = pd.DataFrame(True, index=idx, columns=signals.columns)
    return Dataset(signals, observed, registry.as_frame([registry.BY_NAME[c] for c in signals]))


def test_detects_one_event_per_cleaned_basin_and_merges_parts():
    ds = plant(cleaning={"L1-T1": ("2025-09-04 08:00", 10), "L2-T2": ("2025-09-10 06:00", 20)})
    ev = me.detect_cleaning(ds)
    assert list(ev.tank) == ["L1-T1", "L2-T2"]
    # the adjoining normal aeration phase belongs to the same continuous run (up to +1 h)
    assert [10 <= ev.aerated_hours.iloc[0] <= 11, 20 <= ev.aerated_hours.iloc[1] <= 21] == [True, True]
    start = pd.Timestamp(ev.start_local.iloc[0])                        # local time (CEST = UTC+2)
    assert pd.Timestamp("2025-09-04 09:00") <= start <= pd.Timestamp("2025-09-04 10:00")
    # two parts of the same basin within 24 h are merged
    ds2 = plant(cleaning={"L1-T1": ("2025-09-04 08:00", 6)})
    ds2.signals.loc["2025-09-04 20:00":"2025-09-05 02:00", ["air_volume_l1_t1_1", "air_volume_l1_t1_2"]] = 150.
    ds2.signals.loc["2025-09-04 20:00":"2025-09-05 02:00", "do_concentration_l1_t1"] = 5.0
    ev2 = me.detect_cleaning(ds2)
    assert len(ev2) == 1 and ev2.parts.iloc[0] == 2


def test_ignores_plant_wide_high_load_and_short_runs():
    assert me.detect_cleaning(plant(plant_wide=("2025-09-04 08:00", 10))).empty
    assert me.detect_cleaning(plant(cleaning={"L1-T1": ("2025-09-04 08:00", 3)})).empty


def test_before_after_reports_change():
    ds = plant(cleaning={"L1-T1": ("2025-09-04 08:00", 10)})
    after = ds.signals.index > pd.Timestamp("2025-09-08", tz="UTC")
    ds.signals.loc[after, ["air_volume_l1_t1_1", "air_volume_l1_t1_2"]] *= 1.5
    ba = me.before_after(ds, me.detect_cleaning(ds))
    assert round(ba["air_per_day_change_%"].iloc[0]) == 50
    assert ba.o2_aerated_change.iloc[0] == 0
