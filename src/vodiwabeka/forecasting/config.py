"""Configuration of the two-stage compressor-load forecaster.

Defaults are the frozen final configuration of the paper
"Reading the Signals of Aeration" (``final_config.json``).
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Union


@dataclass
class ForecastConfig:
    steps: int = 8                                   # forecast horizon in 15-min intervals (2 h)
    lags: int = 96                                   # own-series target lags (24 h)
    rolling_stats: tuple = ("mean", "mean", "min", "max")
    rolling_windows: tuple = (8, 48, 96, 96)
    process_lags: tuple = (8, 12, 16)                # lags of exogenous process signals (2–4 h)
    regressor: dict = field(default_factory=lambda: {"random_state": 8523, "verbose": -1})
    classifier: dict = field(default_factory=lambda: {"class_weight": "balanced", "random_state": 15926, "verbose": -1})
    gate: float = 0.5                                # ON-probability threshold of the output gate
    validation_start_local: str = "2025-10-01 00:00"
    test_start_local: str = "2025-12-01 00:00"

    @classmethod
    def from_json(cls, path: Union[str, Path]) -> "ForecastConfig":
        """Read a config file; unknown keys (documentation fields) are ignored."""
        raw = json.loads(Path(path).read_text())
        known = {k: v for k, v in raw.items() if k in cls.__dataclass_fields__}
        for key in ("rolling_stats", "rolling_windows", "process_lags"):
            if key in known:
                known[key] = tuple(known[key])
        return cls(**known)

    def to_dict(self) -> dict:
        return asdict(self)
