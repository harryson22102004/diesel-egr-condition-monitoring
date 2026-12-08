"""Synthetic demo telemetry and input-schema validation.

Synthetic signals are intentionally transparent and are not engine calibration data.
"""
from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd

REQUIRED_COLUMNS = [
    "run_id", "timestamp_s", "engine_speed_rpm", "load_pct", "coolant_temp_c",
    "exhaust_temp_c", "boost_pressure_kpa", "intake_pressure_kpa",
    "egr_command_pct", "egr_position_pct", "egr_flow_g_s", "nox_ppm",
    "pm_mg_m3", "fuel_rate_g_s", "ambient_temp_c", "fault_type", "severity",
]
FAULTS = ["normal", "egr_stuck", "egr_cooler_fouling", "intake_leak", "aftertreatment_restriction"]


def validate_frame(frame: pd.DataFrame) -> pd.DataFrame:
    """Validate minimum schema, numeric sensor values and run-time ordering."""
    missing = sorted(set(REQUIRED_COLUMNS) - set(frame.columns))
    if missing:
        raise ValueError(f"Missing required columns: {missing}")
    out = frame[REQUIRED_COLUMNS].copy()
    numeric = [c for c in REQUIRED_COLUMNS if c not in {"run_id", "fault_type"}]
    for col in numeric:
        out[col] = pd.to_numeric(out[col], errors="coerce")
    if out[numeric].isna().any().any():
        raise ValueError("Numeric columns contain missing or non-numeric values")
    if (out["load_pct"].lt(0) | out["load_pct"].gt(100)).any():
        raise ValueError("load_pct must be within [0, 100]")
    if (out["egr_command_pct"].lt(0) | out["egr_command_pct"].gt(100)).any():
        raise ValueError("egr_command_pct must be within [0, 100]")
    if out["run_id"].isna().any() or out["fault_type"].isna().any():
        raise ValueError("run_id and fault_type cannot be missing")
    out = out.sort_values(["run_id", "timestamp_s"]).reset_index(drop=True)
    return out


def load_csv(path: str | Path) -> pd.DataFrame:
    return validate_frame(pd.read_csv(path))


def make_demo_data(n_runs: int = 150, samples_per_run: int = 80, seed: int = 42) -> pd.DataFrame:
    """Create deterministic run-grouped synthetic telemetry with five fault states."""
    if n_runs < len(FAULTS) * 4 or samples_per_run < 20:
        raise ValueError("Use at least 20 runs and 20 samples per run for a useful demo")
    rng = np.random.default_rng(seed)
    rows: list[dict] = []
    for run_idx in range(n_runs):
        fault = FAULTS[run_idx % len(FAULTS)]
        severity = 0 if fault == "normal" else int(1 + (run_idx // len(FAULTS)) % 3)
        t = np.arange(samples_per_run, dtype=float)
        load = np.clip(48 + 24 * np.sin(t / 13 + run_idx) + rng.normal(0, 4, samples_per_run), 8, 96)
        rpm = np.clip(900 + 15.5 * load + rng.normal(0, 35, samples_per_run), 850, 2600)
        ambient = 25 + 5 * np.sin(t / 70) + rng.normal(0, 0.7, samples_per_run)
        coolant = 78 + 0.13 * load + 0.15 * (ambient - 25) + rng.normal(0, 1.1, samples_per_run)
        egr_cmd = np.clip(42 - 0.25 * load + rng.normal(0, 2, samples_per_run), 3, 65)
        egr_pos = np.clip(egr_cmd + rng.normal(0, 1.5, samples_per_run), 0, 100)
        egr_flow = 0.17 * egr_cmd + 0.035 * load + rng.normal(0, 1.1, samples_per_run)
        boost = 92 + 1.25 * load + rng.normal(0, 3, samples_per_run)
        intake = boost - 8 + rng.normal(0, 2, samples_per_run)
        exhaust = 225 + 2.15 * load + 0.55 * rpm / 10 + rng.normal(0, 5, samples_per_run)
        nox = 75 + 2.2 * load - 0.48 * egr_flow + rng.normal(0, 8, samples_per_run)
        pm = 4 + 0.11 * load + 0.04 * (100 - egr_pos) + rng.normal(0, 0.7, samples_per_run)
        fuel = 1.8 + 0.065 * load + rng.normal(0, 0.15, samples_per_run)

        scale = severity / 3
        if fault == "egr_stuck":
            egr_pos = np.clip(egr_pos * (1 - 0.75 * scale) + 2 * scale, 0, 100)
            egr_flow = egr_flow * (1 - 0.65 * scale) + rng.normal(0, 0.7, samples_per_run)
            nox += 30 * scale
        elif fault == "egr_cooler_fouling":
            exhaust += 28 * scale
            coolant += 5 * scale
            egr_flow *= 1 - 0.22 * scale
            nox += 12 * scale
        elif fault == "intake_leak":
            intake *= 1 - 0.18 * scale
            boost *= 1 - 0.16 * scale
            fuel += 0.35 * scale
            exhaust += 14 * scale
        elif fault == "aftertreatment_restriction":
            pm += 2.2 * scale
            exhaust += 19 * scale
            boost += 4 * scale

        for i in range(samples_per_run):
            rows.append({
                "run_id": f"run_{run_idx:04d}", "timestamp_s": float(t[i]),
                "engine_speed_rpm": rpm[i], "load_pct": load[i], "coolant_temp_c": coolant[i],
                "exhaust_temp_c": exhaust[i], "boost_pressure_kpa": boost[i],
                "intake_pressure_kpa": intake[i], "egr_command_pct": egr_cmd[i],
                "egr_position_pct": egr_pos[i], "egr_flow_g_s": egr_flow[i],
                "nox_ppm": nox[i], "pm_mg_m3": pm[i], "fuel_rate_g_s": fuel[i],
                "ambient_temp_c": ambient[i], "fault_type": fault, "severity": severity,
            })
    return validate_frame(pd.DataFrame(rows))
