"""Causal, interpretable HP-EGR feature engineering."""
from __future__ import annotations
import numpy as np
import pandas as pd

META_COLUMNS = {"run_id", "timestamp_s", "fault_type", "severity"}


def engineer_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Create features using current and past observations only."""
    x = frame.copy().sort_values(["run_id", "timestamp_s"]).reset_index(drop=True)
    eps = 1e-6
    x["egr_tracking_error_pct"] = x["egr_position_pct"] - x["egr_command_pct"]
    x["boost_intake_delta_kpa"] = x["boost_pressure_kpa"] - x["intake_pressure_kpa"]
    x["thermal_margin_c"] = x["exhaust_temp_c"] - x["coolant_temp_c"]
    x["egr_flow_per_load"] = x["egr_flow_g_s"] / (x["load_pct"] + 5.0)
    x["nox_per_load"] = x["nox_ppm"] / (x["load_pct"] + 5.0)
    x["pm_per_fuel"] = x["pm_mg_m3"] / (x["fuel_rate_g_s"] + eps)
    x["air_pressure_ratio"] = x["intake_pressure_kpa"] / (x["boost_pressure_kpa"] + eps)
    for col in ["exhaust_temp_c", "egr_flow_g_s", "nox_ppm", "boost_pressure_kpa"]:
        grouped = x.groupby("run_id", sort=False)[col]
        x[f"{col}_lag1"] = grouped.shift(1)
        x[f"{col}_rolling_mean_8"] = grouped.transform(lambda s: s.shift(1).rolling(8, min_periods=3).mean())
        x[f"{col}_rolling_std_8"] = grouped.transform(lambda s: s.shift(1).rolling(8, min_periods=3).std())
    x = x.replace([np.inf, -np.inf], np.nan)
    numeric = x.select_dtypes(include=[np.number]).columns
    x[numeric] = x[numeric].fillna(x[numeric].median())
    return x


def feature_columns(frame: pd.DataFrame) -> list[str]:
    return [c for c in frame.select_dtypes(include=[np.number]).columns if c not in META_COLUMNS]
