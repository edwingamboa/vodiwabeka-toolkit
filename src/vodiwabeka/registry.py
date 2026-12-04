"""Variable registry: raw SCADA tags (Siemens PCS 7 exports) and canonical names.

Canonical names follow the cleaned data package published with the paper
"Reading the Signals of Aeration" (Figshare, doi:10.6084/m9.figshare.34755267):
``<feature>[_l<line>][_t<tank>]``, e.g. ``air_volume_l1_t1_1``.

Air header pressure and valve opening (exports 11/2025–01/2026) carry unit numbers in the order of
the raw tags instead of line/tank labels: the four pressure signals are one common header pressure
(r ≥ 0.999), and each valve tracks the air volume of a different tank than the tag order suggests
(r 0.92–0.95), so the tank assignment of the valves is unconfirmed.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Iterable, Optional

import pandas as pd


@dataclass(frozen=True)
class Variable:
    name: str            # canonical column name
    tag: str             # raw column in the export file
    file: str            # export file containing the tag
    unit: str
    subsystem: str
    line: Optional[int]  # aeration line (None = plant level)
    tank: Optional[str]  # tank/zone label within the line
    description: str


VARIABLES: tuple[Variable, ...] = (
    Variable('air_volume_l1_t1_1', 'GBSQ11_ival', 'BB_QLuft_2025.csv', 'm³', 'airflow', 1, '1.1', 'Air volume (m³)'),
    Variable('air_volume_l1_t1_2', 'GBSQ12_ival', 'BB_QLuft_2025.csv', 'm³', 'airflow', 1, '1.2', 'Air volume (m³)'),
    Variable('air_volume_l1_t2_1', 'GBSQ13_ival', 'BB_QLuft_2025.csv', 'm³', 'airflow', 1, '2.1', 'Air volume (m³)'),
    Variable('air_volume_l1_t2_2', 'GBSQ14_ival', 'BB_QLuft_2025.csv', 'm³', 'airflow', 1, '2.2', 'Air volume (m³)'),
    Variable('air_volume_l2_t1_1', 'GBSQ15_ival', 'BB_QLuft_2025.csv', 'm³', 'airflow', 2, '1.1', 'Air volume (m³)'),
    Variable('air_volume_l2_t1_2', 'GBSQ16_ival', 'BB_QLuft_2025.csv', 'm³', 'airflow', 2, '1.2', 'Air volume (m³)'),
    Variable('air_volume_l2_t2_1', 'GBSQ17_ival', 'BB_QLuft_2025.csv', 'm³', 'airflow', 2, '2.1', 'Air volume (m³)'),
    Variable('air_volume_l2_t2_2', 'GBSQ18_ival', 'BB_QLuft_2025.csv', 'm³', 'airflow', 2, '2.2', 'Air volume (m³)'),
    Variable('total_effluent_flow', 'MSAQ02ZIP_ival', 'Abl-Vk_Abl-ges_2025.csv', 'm³', 'effluent', None, None, 'Total effluent flow (m³)'),
    Variable('primary_clarifier_effluent_flow', 'VKBQ05ZIP_ival', 'Abl-Vk_Abl-ges_2025.csv', 'm³', 'effluent', None, None, 'Primary clarifier effluent flow (m³)'),
    Variable('do_concentration_l1_t1', 'BB1Q01MWO_ival', 'BB_O2-Konz_2025.csv', 'mg/L', 'oxygen', 1, '1', 'DO concentration (mg/L)'),
    Variable('do_concentration_l1_t2', 'BB1Q02MWO_ival', 'BB_O2-Konz_2025.csv', 'mg/L', 'oxygen', 1, '2', 'DO concentration (mg/L)'),
    Variable('do_concentration_l2_t1', 'BB2Q01MWO_ival', 'BB_O2-Konz_2025.csv', 'mg/L', 'oxygen', 2, '1', 'DO concentration (mg/L)'),
    Variable('do_concentration_l2_t2', 'BB2Q02MWO_ival', 'BB_O2-Konz_2025.csv', 'mg/L', 'oxygen', 2, '2', 'DO concentration (mg/L)'),
    Variable('air_header_pressure_1', 'GBSQ01_ival', 'Gebl_P_11-25_01-26.csv', 'mbar', 'blower', None, None, 'Air header pressure (mbar)'),
    Variable('air_header_pressure_2', 'GBSQ02MW2_ival', 'Gebl_P_11-25_01-26.csv', 'mbar', 'blower', None, None, 'Air header pressure (mbar)'),
    Variable('air_header_pressure_3', 'GBSQ03_ival', 'Gebl_P_11-25_01-26.csv', 'mbar', 'blower', None, None, 'Air header pressure (mbar)'),
    Variable('air_header_pressure_4', 'GBSQ04_ival', 'Gebl_P_11-25_01-26.csv', 'mbar', 'blower', None, None, 'Air header pressure (mbar)'),
    Variable('temperature_aeration_eff', 'BB0Q05MWT_ival', 'N-Parameter+Temp_2025.csv', '°C', 'temperature', None, None, 'Temperature (°C) in the aeration tank effluent'),
    Variable('nitrate_no3_deni_l1_t2', 'BB0Q06MWN_1_ival', 'N-Parameter+Temp_2025.csv', 'mg/L', 'denitrification', 1, '2', 'Nitrate NO₃⁻ (mg/L) - Denitrification'),
    Variable('nitrate_no3_deni_l2_t1', 'BB0Q06MWN_2_ival', 'N-Parameter+Temp_2025.csv', 'mg/L', 'denitrification', 2, '1', 'Nitrate NO₃⁻ (mg/L) - Denitrification'),
    Variable('nitrate_no3_nitri_l2_t2', 'BB0Q07MWN_1_ival', 'N-Parameter+Temp_2025.csv', 'mg/L', 'nitrification', 2, '2', 'Nitrate NO₃⁻ (mg/L)'),
    Variable('nitrate_no3_nitri_l1_t2', 'BB0Q07MWN_2_ival', 'N-Parameter+Temp_2025.csv', 'mg/L', 'nitrification', 1, '2', 'Nitrate NO₃⁻ (mg/L)'),
    Variable('nitrate_no3_nitri_l1_t1', 'BB0Q08MWN_1_ival', 'N-Parameter+Temp_2025.csv', 'mg/L', 'nitrification', 1, '1', 'Nitrate NO₃⁻ (mg/L)'),
    Variable('nitrate_no3_nitri_l2_t1', 'BB0Q08MWN_2_ival', 'N-Parameter+Temp_2025.csv', 'mg/L', 'nitrification', 2, '1', 'Nitrate NO₃⁻ (mg/L)'),
    Variable('ammonium_aeration_eff', 'BB0Q02MWN_ival', 'N-Parameter+Temp_2025.csv', 'mg/L', 'ammonium', None, None, 'Ammonium NH₄⁺ in the aeration tank effluent (mg/L)'),
    Variable('compressor_1_current', 'GBSK10MW1_ival', 'Gebl_I+F_2025.csv', 'A', 'current', None, None, 'Compressor 1 – Current (A)'),
    Variable('compressor_1_frequency', 'GBSK10MW7_ival', 'Gebl_I+F_2025.csv', 'Hz', 'frequency', None, None, 'Compressor 1 – Frequency (Hz)'),
    Variable('compressor_2_current', 'GBSK20MW1_ival', 'Gebl_I+F_2025.csv', 'A', 'current', None, None, 'Compressor 2 – Current (A)'),
    Variable('compressor_2_frequency', 'GBSK20MW7_ival', 'Gebl_I+F_2025.csv', 'Hz', 'frequency', None, None, 'Compressor 2 – Frequency (Hz)'),
    Variable('compressor_3_current', 'GBSK30MW1_ival', 'Gebl_I+F_2025.csv', 'A', 'current', None, None, 'Compressor 3 – Current (A)'),
    Variable('compressor_3_frequency', 'GBSK30MW7_ival', 'Gebl_I+F_2025.csv', 'Hz', 'frequency', None, None, 'Compressor 3 – Frequency (Hz)'),
    Variable('compressor_4_current', 'GBSK40MW1_ival', 'Gebl_I+F_2025.csv', 'A', 'current', None, None, 'Compressor 4 – Current (A)'),
    Variable('compressor_4_frequency', 'GBSK40MW7_ival', 'Gebl_I+F_2025.csv', 'Hz', 'frequency', None, None, 'Compressor 4 – Frequency (Hz)'),
    Variable('compressor_5_current', 'GBSK50MW1_ival', 'Gebl_I+F_2025.csv', 'A', 'current', None, None, 'Compressor 5 – Current (A)'),
    Variable('compressor_5_frequency', 'GBSK50MW7_ival', 'Gebl_I+F_2025.csv', 'Hz', 'frequency', None, None, 'Compressor 5 – Frequency (Hz)'),
    Variable('compressor_6_current', 'GBSK60MW1_ival', 'Gebl_I+F_2025.csv', 'A', 'current', None, None, 'Compressor 6 – Current (A)'),
    Variable('compressor_6_frequency', 'GBSK60MW7_ival', 'Gebl_I+F_2025.csv', 'Hz', 'frequency', None, None, 'Compressor 6 – Frequency (Hz)'),
    Variable('compressor_1_operating_hours', 'GBSK10_ival', 'Gebl_Bh_2025.csv', 'h', 'operating_hours', None, None, 'Compressor 1 – Operating hours (h)'),
    Variable('compressor_2_operating_hours', 'GBSK20_ival', 'Gebl_Bh_2025.csv', 'h', 'operating_hours', None, None, 'Compressor 2 – Operating hours (h)'),
    Variable('compressor_3_operating_hours', 'GBSK30_ival', 'Gebl_Bh_2025.csv', 'h', 'operating_hours', None, None, 'Compressor 3 – Operating hours (h)'),
    Variable('compressor_4_operating_hours', 'GBSK40_ival', 'Gebl_Bh_2025.csv', 'h', 'operating_hours', None, None, 'Compressor 4 – Operating hours (h)'),
    Variable('compressor_5_operating_hours', 'GBSK50_ival', 'Gebl_Bh_2025.csv', 'h', 'operating_hours', None, None, 'Compressor 5 – Operating hours (h)'),
    Variable('compressor_6_operating_hours', 'GBSK60_ival', 'Gebl_Bh_2025.csv', 'h', 'operating_hours', None, None, 'Compressor 6 – Operating hours (h)'),
    Variable('valve_opening_1', 'GBSS01_ival', 'BRS_Oeffgr_11-25_01-26.csv', '%', 'valve', None, None, 'Air control valve opening degree (%)'),
    Variable('valve_opening_2', 'GBSS02_ival', 'BRS_Oeffgr_11-25_01-26.csv', '%', 'valve', None, None, 'Air control valve opening degree (%)'),
    Variable('valve_opening_3', 'GBSS03_ival', 'BRS_Oeffgr_11-25_01-26.csv', '%', 'valve', None, None, 'Air control valve opening degree (%)'),
    Variable('valve_opening_4', 'GBSS04_ival', 'BRS_Oeffgr_11-25_01-26.csv', '%', 'valve', None, None, 'Air control valve opening degree (%)'),
)

BY_NAME = {v.name: v for v in VARIABLES}
SUBSYSTEMS = tuple(sorted({v.subsystem for v in VARIABLES}))
SUBSYSTEM_LABELS = {
    "airflow": "Air volume per aeration tank",
    "effluent": "Effluent flow (total, primary clarifier)",
    "oxygen": "Dissolved oxygen",
    "temperature": "Temperature, aeration effluent",
    "denitrification": "Nitrate, denitrification zone",
    "nitrification": "Nitrate, nitrification zone",
    "ammonium": "Ammonium, aeration effluent",
    "current": "Blower motor current",
    "frequency": "Blower motor frequency",
    "operating_hours": "Blower operating hours",
    "blower": "Air header pressure (common to all tanks)",
    "valve": "Air control valve opening (tank assignment unconfirmed)",
}


def select(subsystems: Optional[Iterable[str]] = None,
           lines: Optional[Iterable[int]] = None) -> list[Variable]:
    """Variables of the given subsystems/lines; plant-level variables always pass the line filter."""
    subsystems = None if subsystems is None else set(subsystems)
    lines = None if lines is None else set(lines)
    unknown = (subsystems or set()) - set(SUBSYSTEMS)
    if unknown:
        raise KeyError(f"Unknown subsystems: {sorted(unknown)}; available: {SUBSYSTEMS}")
    return [v for v in VARIABLES
            if (subsystems is None or v.subsystem in subsystems)
            and (lines is None or v.line is None or v.line in lines)]


def as_frame(variables: Optional[Iterable[Variable]] = None) -> pd.DataFrame:
    """Registry as a table (one row per canonical variable)."""
    return pd.DataFrame([asdict(v) for v in (variables or VARIABLES)]).set_index("name")
