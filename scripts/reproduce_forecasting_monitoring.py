"""Reproduce the forecasting and deviation-monitoring results of "Reading the Signals of Aeration" (Figshare package).

    pip install -e ".[forecasting]"
    python scripts/reproduce_forecasting_monitoring.py path/to/cleaned_dataset out/

Writes val/test forecasting tables, the deviation-monitoring sensitivity tables (``monitoring_*``) to ``out/`` and stores the fitted models in
``out/models``. With the package versions listed in the README the tables equal the published ones.
"""
import json
import sys
import time
from pathlib import Path

import vodiwabeka as vw
from vodiwabeka import forecasting, monitoring


def main(package_dir: str, out_dir: str) -> None:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    ds = vw.load_package(package_dir)
    fd = forecasting.prepare(ds)
    results, forecasters = forecasting.run_experiment(fd, model_dir=out / "models", return_forecasters=True)
    for period, result in results.items():
        for name, table in result.tables.items():
            table.to_csv(out / f"{period}_{name}.csv", index=False)
        (out / f"{period}_summary.json").write_text(json.dumps(result.summary, indent=1))
        p = result.summary["pipeline"]
        print(f"{period}: pooled MAE {p['mae']:.3f} A·Hz, skill vs persistence {p['skill_vs_persistence']:.4f}")
    sensitivity = monitoring.run_sensitivity(ds, fd, results, forecasters)
    for name, table in sensitivity.tables.items():
        table.to_csv(out / f"monitoring_{name}.csv", index=False)
    s = sensitivity.tables["summary"]
    print("monitoring: new detections per setting (ar / no_power_ar):",
          s.groupby("model").new_detection_scenarios.sum().to_dict())
    print(f"done in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main(*sys.argv[1:3])
