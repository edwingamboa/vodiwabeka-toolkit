# VODIWABEKA toolkit

Data-driven condition monitoring and predictive maintenance (PdM) for aeration systems in
wastewater treatment plants (WWTPs): data preparation, sensor-quality monitoring, compressor-load
forecasting, deviation monitoring and reconstruction of diffuser-cleaning events from routine
SCADA signals.

> **Status:** version 1.0.0. All tools listed below are implemented, tested and checked against the
> published results.

## Project and funding

Developed in the project **VODIWABEKA** – *Vorausschauende digitale Wartung der Belüftung auf
Kläranlagen* (predictive digital maintenance of aeration in WWTPs), Ernst-Abbe-Hochschule Jena,
Department of Industrial Engineering.
Project lead: Prof. Dr.-Ing. Paul Engelke.
Funded by the Carl-Zeiss-Stiftung (CZS Forschungsstart).

## Installation

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest
```

Optional extras: `forecasting` (LightGBM, scikit-learn, skforecast; also used by `sensor_quality`)
and `plot` (matplotlib, for `vodiwabeka.plotting` and the notebooks), e.g.
`pip install -e ".[forecasting,plot]"`.

## Data

The data come from a municipal WWTP in Germany serving approximately 130,000 population
equivalents. Six rotary lobe blowers supply air to the aeration tanks and switch on and off
according to air demand. The Siemens PCS 7 exports contain 15-minute means from January 2025 to
January 2026. German local timestamps identify interval starts: 00:00 denotes the mean over
00:00:00–00:14:59, assumed available at completion, 00:15.

All sources are converted to one canonical form, a `Dataset` on a regular 15-minute **UTC** grid
(index = interval start):

| Part | Content |
|---|---|
| `signals` | values, causally forward-filled (never back-filled) |
| `observed` | Boolean mask, `True` where the value was actually measured |
| `variables` | description, unit, subsystem, line/tank per signal |

```python
import vodiwabeka as vw

ds = vw.load_package("path/to/cleaned_dataset")          # cleaned package (Figshare/Zenodo format)
ds = vw.load_exports("path/to/raw_exports")              # or: raw PCS 7 CSV exports
                                                        # (file names may carry a plant prefix, e.g. XY_BB_QLuft_2025.csv)
sub = ds.select(subsystems=["oxygen", "airflow"], lines=[1], period=("2025-03-01", "2025-03-31"))
sub.coverage()                                          # first/last measured interval, measured share
vw.export_package(ds, "out/cleaned_dataset")             # write the package format + SHA-256 manifest
```

Available data:

| Source | Signals | Reference |
|---|---|---|
| Cleaned package for *Reading the Signals of Aeration* | 40 (no air header pressure / valve opening) | Figshare, doi:[10.6084/m9.figshare.34755267](https://doi.org/10.6084/m9.figshare.34755267) |
| Aggregated dataset of this toolkit | 48 (incl. air header pressure and valve opening, 11/2025–01/2026 only) | Zenodo, doi:[10.5281/zenodo.24832738](https://doi.org/10.5281/zenodo.24832738) |

Signal groups (canonical names `<feature>[_l<line>][_t<tank>]`):

| Subsystem | Signals | Unit |
|---|---|---|
| `airflow` – air volume per aeration tank | 8 (2 lines × 4) | m³ |
| `oxygen` – dissolved oxygen | 4 (2 lines × 2) | mg/L |
| `blower` – air header pressure, `air_header_pressure_1…4` | 4 (one common header pressure, r ≥ 0.999) | mbar |
| `valve` – air control valve opening, `valve_opening_1…4` | 4 (tank assignment unconfirmed) | % |
| `nitrification` / `denitrification` – nitrate | 4 + 2 | mg/L |
| `ammonium` – NH₄⁺, aeration tank effluent | 1 | mg/L |
| `temperature` – water, aeration tank effluent | 1 | °C |
| `effluent` – total / primary clarifier effluent | 2 | m³ |
| `current`, `frequency`, `operating_hours` – 6 compressors | 6 + 6 + 6 | A, Hz, h |

The operational data contain **no labelled faults, failures or maintenance events**. Supervised fault
classification and remaining-useful-life (RUL) models are therefore out of scope; the tools model
normal operation and flag deviations from it.

## Notebooks (front end)

The notebooks in [`notebooks/`](notebooks/) are the user-facing front end of the toolkit: each one
loads the published data, runs one tool and shows its tables and figures. They contain no logic of
their own, only calls to the package, so results are the same as from Python code.

| Notebook | Content | Data |
|---|---|---|
| `01_data.ipynb` | loading, coverage, selection, blower signals | Figshare / Zenodo package |
| `02_forecasting.ipynb` | two-stage forecast, paper protocol, own split, model storage | Figshare / Zenodo package |
| `03_monitoring.ipynb` | alarm thresholds, synthetic deviations, limitations | Figshare / Zenodo package |
| `04_sensor_quality.ipynb` | quality-flag classifiers, metrics, feature groups, event timeline | Hansen et al. (2024), public |
| `05_maintenance_events.ipynb` | detected cleaning campaign, before/after comparison | Figshare / Zenodo package |

The notebooks are stored **with their outputs** (run on the published 48-signal dataset), so tables
and figures are visible directly on GitHub. To run them yourself:

```bash
pip install -e ".[forecasting]" jupyter
export VODIWABEKA_PACKAGE=/path/to/cleaned_dataset
jupyter lab notebooks/
```

To refresh the stored outputs after a change: `python scripts/run_notebooks.py` (removes warnings
and execution timestamps before saving).

## Tools (model handbook)

| Tool | Module | Status | Publication |
|---|---|---|---|
| Data layer (registry, exports, package format) | `vodiwabeka.data`, `vodiwabeka.registry` | ✅ | – |
| Shared features (load proxy, ON state, lags, calendar) | `vodiwabeka.features` | ✅ | – |
| Sensor-quality monitoring (multi-label LightGBM) | `vodiwabeka.sensor_quality` | ✅ | Gamboa et al., *Digital Water* 4(1), 2026 |
| Two-stage compressor-load forecasting | `vodiwabeka.forecasting` | ✅ | Gamboa et al., *Digital Water* (under review) |
| Deviation monitoring (alarm score, synthetic injection) | `vodiwabeka.monitoring` | ✅ | idem |
| Diffuser-cleaning events (detection, before/after) | `vodiwabeka.maintenance_events` | ✅ | – |
| Quick-look plots (measured vs. forward-filled values) | `vodiwabeka.plotting` | ✅ | – |

Each tool has a section here (purpose, inputs, outputs, parameters, limitations) and a notebook
in `notebooks/`.

### Sensor-quality classification – `vodiwabeka.sensor_quality`

**Purpose.** Recognise periods of bad measurement quality for several sensors at once (airflow,
N₂O, NH₄, NO₃, O₂, PO₄, suspended solids, temperature, inlet flow), so that faulty values can be
excluded or flagged before they reach control, forecasting or monitoring.

**Method.** One binary classifier per quality flag (LightGBM with `scale_pos_weight`; logistic
regression and random forest as references) on the current values of all sensors plus lags
(1, 5, 15 samples) and rolling mean/std (5, 15 samples). The decision threshold of each flag
maximises F1 on the last 20 % of the training window. Evaluation: expanding-window time-series CV
(5 folds); per-flag precision, recall, F1, PR-AUC, recall at 1 %/5 %, macro/micro F1 (all flags and
flags with ≥ 1 % bad samples).

**Data.** Developed on the public dataset of Hansen et al. (2024), *Time Series Dataset for Modeling
and Forecasting of N2O in Wastewater Treatment*, Mendeley Data V4, doi:10.17632/xmbxhscgpr.4,
CC BY 4.0 (full-scale WWTP, 2-min samples, two years). It is not redistributed here.

```python
from vodiwabeka import sensor_quality as sq

df = sq.load_hansen2024("Hansen2024.csv")      # fill="paper" | "causal" | None
X, y = sq.build_xy(df)                         # 192 features, 12 quality flags
cv = sq.run_timeseries_cv(X, y, "lgbm")        # paper evaluation
model = sq.SensorQualityModel.fit(X, y)        # deployable model with thresholds
flags = model.predict(X_new)
```

**Limitations.** Quality labels come from the dataset operator and differ in definition between
sensors; flags with very few bad samples (N₂O, O₂, temperature) are not learnable at useful precision.
The published preparation fills gaps backward and forward (`fill="paper"`), which is not causal; use
`fill="causal"` for online use. Transfer to another plant needs sensor mapping and, ideally, local
quality labels.

### Diffuser-cleaning events – `vodiwabeka.maintenance_events`

**Purpose.** Reconstruct when the membrane diffusers were cleaned, because the plant keeps no
maintenance log. The operator cleans the basins one by one with acetic acid, usually in spring and
autumn, without documenting the dates.

**Method.** During a cleaning the basin is aerated continuously for many hours and its oxygen
saturates (≈ 5 mg/L), while the other basins keep their intermittent aeration. `detect_cleaning`
finds runs of continuous aeration (air volume > 50 m³ per 15 min for ≥ 4 h) with saturated oxygen
in one basin while the other basins are aerated in at most 80 % of the intervals (this excludes
plant-wide high load); runs of the same basin within 24 h are merged. `before_after` compares air
volume, oxygen and aerated share of each basin three weeks before and after its cleaning.

```python
from vodiwabeka import maintenance_events as me

events = me.detect_cleaning(ds)       # one row per basin and cleaning
me.before_after(ds, events)           # descriptive before/after comparison
```

**Result on the published data.** One campaign, 4–12 September 2025, the four basins one after
another (≈ 20 h of continuous aeration each); identical for minimum run lengths of 3, 4 and 6 h.

**Limitations.** Event dates are reconstructed, not documented. The before/after comparison is
descriptive: season, load and set points change at the same time, and air header pressure (the direct
indicator of diffuser fouling) is only available from November 2025 and is common to all basins.

### Two-stage compressor-load forecasting – `vodiwabeka.forecasting`

**Purpose.** Forecast the load proxy (mean current × mean frequency, A·Hz) of each blower for the
next 2 h (8 × 15 min), as needed for planning and as a reference for deviation monitoring.

**Method.** Stage 1 classifies the operating state (ON/OFF), stage 2 regresses the load proxy;
output = `max(regression, 0) × [P(ON) ≥ gate]`. Both stages are recursive multi-series LightGBM
forecasters (skforecast) over all blowers with 96 own-series lags, rolling statistics
(mean 8, mean 48, min 96, max 96), 95 shared predictors (process signals lagged by 2–4 h, cyclic
calendar). Unmeasured labels are excluded from fitting and from target scaling, while their
causally filled history stays available as input.

**Inputs.** A `Dataset` with the process subsystems (`forecasting.PROCESS_SUBSYSTEMS`);
`forecasting.prepare()` builds targets, lags and calendar features and drops the lag warm-up.

**Outputs.** Per blower and target interval: issue time, lead, ON probability, regression and gated
forecast, paired baselines (direct regression, persistence, seasonal naive); metric tables per
unit, pooled and per lead (MAE, RMSE, R², nMAE, skill vs persistence, classification scores).

```python
from vodiwabeka import forecasting

fd = forecasting.prepare(ds)
results = forecasting.run_experiment(fd)          # validation and test protocol of the paper
results["test"].summary["pipeline"]               # pooled test metrics
fc = forecasting.TwoStageForecaster().fit(fd, start)   # or: own split
fc.evaluate(fd, start, stop).tables["metrics"]
```

**Parameters.** `ForecastConfig` (defaults = frozen paper configuration): horizon `steps=8`,
`lags=96`, `process_lags=(8, 12, 16)`, LightGBM settings, `gate=0.5`, validation start
2025-10-01 and test start 2025-12-01 (local time).

**Reproduction.** `python scripts/reproduce_forecasting_monitoring.py <figshare package> out/` reproduces the
published validation and test tables (and the monitoring tables, see below) exactly (pooled test MAE 316.5 A·Hz, skill vs persistence
0.134; about 30 s on a laptop) with Python 3.13, numpy 2.4.6, pandas 2.3.3, scikit-learn 1.9.0,
lightgbm 4.7.0, skforecast 0.23.0.

**Limitations.** Trained and evaluated on one plant and one year; the load proxy is not electrical
power; intervals are assumed available at their end (timing contract in
`forecasting.timing`); retraining is needed for other plants or changed blower configurations.

### Deviation monitoring – `vodiwabeka.monitoring`

**Purpose.** Turn forecast residuals into alarms for a blower drawing more load than expected
(e.g. rising current at unchanged frequency and process conditions), and quantify how sensitive
such alarms are, given that no fault labels exist.

**Method.** Alarm score = normalized signed residual `(measured − forecast) / mean ON load` of the
training period, scored once per 2-h block (lead 8) on measured ON intervals. The threshold per
blower is the validation 95th percentile (strict exceedance ⇒ reference alarm rate ≤ 5 %).
Sensitivity is tested with synthetic current deviations (`inject_current`: step or linear drift,
+5 %/+10 %, 12 h/24 h, two onsets, all six blowers = 96 scenarios) that rebuild the load proxy and
the real history at every forecast origin. The autoregressive pipeline (`ar`) is compared with an
exogenous-only control without load history (`no_power_ar`, `ExogenousMagnitude`), which shows how
much of a deviation the load history absorbs.

```python
from vodiwabeka import forecasting, monitoring

results, forecasters = forecasting.run_experiment(fd, return_forecasters=True)
m = monitoring.run_sensitivity(ds, fd, results, forecasters)
m.tables["calibration"]     # thresholds and exceedance rates per blower/model
m.tables["summary"]         # detections, alarms, residual capture per scenario setting
```

**Parameters.** `SensitivityConfig`: `reference_rate=0.05`, `lead=8`, amplitudes, profiles,
durations and onsets (defaults = paper).

**Limitations.** Synthetic sensitivity only: no physical fault labels or verified healthy reference.
Process/control variables are held fixed although real faults may change them; test alarm rates may
differ from the validation calibration; OFF periods and gaps limit the interpretation of detection
delays (full list: `monitoring.LIMITATIONS`).

## Related publications

- E. Gamboa, M. Gießler, P. Engelke, "Predictive Maintenance for Aeration in Wastewater Treatment:
  Practices and Opportunities," IC3IT’26, Hammamet, Tunisia, IEEE, 2026, doi:10.1109/IC3IT69043.2026.11567578.
- E. Gamboa, M. Gießler, P. Engelke, "Keeping Things Flowing: Machine Learning for Multi-Sensor
  Quality in Aeration Systems," *Digital Water* 4(1), 2724252, 2026, doi:10.1080/28375807.2026.2724252.
- E. Gamboa, M. Gießler, P. Engelke, "Reading the Signals of Aeration: Two-Stage Forecasting of a
  Compressor Load Proxy in a Wastewater Treatment Plant," *Digital Water* (under review).

## Citation and license

Please cite this software via [CITATION.cff](CITATION.cff) or its Zenodo DOI
[10.5281/zenodo.24833719](https://doi.org/10.5281/zenodo.24833719) (all versions; v1.0.0: [10.5281/zenodo.24833720](https://doi.org/10.5281/zenodo.24833720)).
Code: MIT License, see [LICENSE](LICENSE). Data are distributed separately under their own licenses.
