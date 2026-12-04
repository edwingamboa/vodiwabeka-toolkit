"""Residual-based deviation monitoring on top of the two-stage forecaster.

Requires ``pip install "vodiwabeka[forecasting]"``.
"""
from .core import ExogenousMagnitude, alarm_threshold, injection_factors
from .sensitivity import (LIMITATIONS, MODELS, MonitoringResult, SensitivityConfig, inject_current,
                          run_sensitivity)

__all__ = ["ExogenousMagnitude", "alarm_threshold", "injection_factors", "inject_current",
           "run_sensitivity", "SensitivityConfig", "MonitoringResult", "MODELS", "LIMITATIONS"]
