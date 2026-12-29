"""Feature engineering contract and chronological split helpers for recovery-time ML."""

from __future__ import annotations

from typing import Any

REGION_ENCODING: dict[str, int] = {"HKI": 0, "KLN": 1, "NT": 2}
ROAD_TYPE_ENCODING: dict[str, int] = {"MAJOR_ROAD": 0, "EXPRESSWAY": 1, "TUNNEL": 2}

FEATURE_COLUMNS: tuple[str, ...] = (
    "disruption_ratio",
    "speed_drop_pct",
    "own_disruption_lag_15m",
    "own_disruption_lag_30m",
    "own_disruption_lag_45m",
    "disruption_velocity_15m",
    "upstream_disruption_lag_15m",
    "upstream_disruption_lag_30m",
    "upstream_max_disruption_lag_15m",
    "upstream_speed_drop_pct",
    "citywide_avg_disruption_ratio",
    "rainfall_mm_hr",
    "rainfall_1h_avg_mm_hr",
    "citywide_max_rainfall_mm_hr",
    "weather_severity_tier",
    "thunderstorm_flag",
    "corridor_bus_bunching_rate",
    "corridor_bus_headway_excess_min",
    "hour_sin",
    "hour_cos",
    "is_weekend_int",
    "is_peak_hour_int",
    "is_cross_harbour_int",
    "length_km",
    "free_flow_kmh",
    "rain_sensitivity",
    "region_code",
    "road_type_code",
)

FEATURE_LABELS: dict[str, str] = {
    "disruption_ratio": "Current Disruption Ratio",
    "speed_drop_pct": "Current Speed Drop (%)",
    "own_disruption_lag_15m": "Corridor Disruption (t-15m)",
    "own_disruption_lag_30m": "Corridor Disruption (t-30m)",
    "own_disruption_lag_45m": "Corridor Disruption (t-45m)",
    "disruption_velocity_15m": "15m Congestion Acceleration",
    "upstream_disruption_lag_15m": "Upstream Corridor Lag (t-15m)",
    "upstream_disruption_lag_30m": "Upstream Corridor Lag (t-30m)",
    "upstream_max_disruption_lag_15m": "Peak Upstream Bottleneck (t-15m)",
    "upstream_speed_drop_pct": "Upstream Speed Drop (%)",
    "citywide_avg_disruption_ratio": "Citywide Congestion Index",
    "rainfall_mm_hr": "District Rainfall (mm/hr)",
    "rainfall_1h_avg_mm_hr": "1-Hour Rolling Rainfall (mm/hr)",
    "citywide_max_rainfall_mm_hr": "Citywide Peak Rainfall (mm/hr)",
    "weather_severity_tier": "HKO Warning Severity Tier",
    "thunderstorm_flag": "Thunderstorm Warning Active",
    "corridor_bus_bunching_rate": "Corridor Bus Bunching Rate",
    "corridor_bus_headway_excess_min": "Bus Headway Excess (min)",
    "hour_sin": "Time of Day (sin)",
    "hour_cos": "Time of Day (cos)",
    "is_weekend_int": "Weekend Indicator",
    "is_peak_hour_int": "Peak Rush Hour Indicator",
    "is_cross_harbour_int": "Cross-Harbour Tunnel Indicator",
    "length_km": "Corridor Length (km)",
    "free_flow_kmh": "Free-Flow Speed (km/h)",
    "rain_sensitivity": "Corridor Rain Sensitivity",
    "region_code": "HK Region (HKI/KLN/NT)",
    "road_type_code": "Road Class (Major/Expr/Tunnel)",
}


def prepare_feature_frame(df: Any) -> tuple[Any, Any]:
    """Encode categorical/boolean fields on a pandas DataFrame from `gold_ml_recovery_features`."""
    work = df.copy()
    work["is_weekend_int"] = work["is_weekend"].astype(int)
    work["is_peak_hour_int"] = work["is_peak_hour"].astype(int)
    work["is_cross_harbour_int"] = work["is_cross_harbour"].astype(int)
    work["region_code"] = work["region"].map(REGION_ENCODING).fillna(0).astype(int)
    work["road_type_code"] = work["road_type"].map(ROAD_TYPE_ENCODING).fillna(0).astype(int)

    for col in FEATURE_COLUMNS:
        if col not in work.columns:
            work[col] = 0.0
        work[col] = work[col].astype(float).fillna(0.0)

    X = work[list(FEATURE_COLUMNS)]
    y = work["target_recovery_time_min"].astype(float)
    return X, y


def chronological_train_test_indices(n_rows: int, test_fraction: float = 0.2) -> tuple[int, int]:
    """Return strict chronological split index (no future leakage)."""
    if n_rows < 10:
        raise ValueError(f"Need at least 10 recovery events for chronological split, got {n_rows}")
    split_idx = max(1, min(n_rows - 1, int(n_rows * (1.0 - test_fraction))))
    return split_idx, n_rows - split_idx
