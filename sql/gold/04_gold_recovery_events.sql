-- Layer 4: Gold Bottleneck Recovery Event Detection & ML Feature Store (DuckDB)
-- Target definition:
--   Disruption starts / active when disruption_ratio >= 0.25 OR saturation_level = 'BAD'.
--   Recovery Time (minutes) = elapsed minutes until 2 consecutive 15-minute intervals return < 0.10.

CREATE OR REPLACE TABLE gold_ml_recovery_features AS
WITH state_flags AS (
    SELECT
        *,
        (disruption_ratio >= 0.25 OR saturation_level = 'BAD') AS is_disrupted,
        (
            LEAD(disruption_ratio, 1) OVER (PARTITION BY link_id, service_date ORDER BY time_bucket_15m) < 0.10
            AND LEAD(disruption_ratio, 2) OVER (PARTITION BY link_id, service_date ORDER BY time_bucket_15m) < 0.10
        ) AS is_recovered_anchor
    FROM gold_corridor_resilience_15m
),
recovery_horizon AS (
    SELECT
        *,
        MIN(CASE WHEN is_recovered_anchor THEN time_bucket_15m END) OVER (
            PARTITION BY link_id, service_date
            ORDER BY time_bucket_15m
            ROWS BETWEEN 1 FOLLOWING AND UNBOUNDED FOLLOWING
        ) AS next_recovery_ts
    FROM state_flags
),
enriched AS (
    SELECT
        time_bucket_15m,
        service_date,
        link_id,
        corridor_group,
        corridor_name,
        district_code,
        region,
        road_type,
        is_cross_harbour,
        hour_of_day,
        minute_of_hour,
        day_of_week,
        is_weekend,
        is_peak_hour,
        SIN(2.0 * PI() * (hour_of_day + minute_of_hour / 60.0) / 24.0) AS hour_sin,
        COS(2.0 * PI() * (hour_of_day + minute_of_hour / 60.0) / 24.0) AS hour_cos,
        length_km,
        free_flow_kmh,
        rain_sensitivity,
        speed_kmh,
        baseline_avg_speed_kmh,
        disruption_ratio,
        speed_drop_pct,
        own_disruption_lag_15m,
        own_disruption_lag_30m,
        own_disruption_lag_45m,
        (disruption_ratio - own_disruption_lag_15m) AS disruption_velocity_15m,
        upstream_disruption_lag_15m,
        upstream_disruption_lag_30m,
        upstream_max_disruption_lag_15m,
        upstream_speed_drop_pct,
        primary_upstream_driver,
        citywide_avg_disruption_ratio,
        rainfall_mm_hr,
        rainfall_1h_avg_mm_hr,
        citywide_max_rainfall_mm_hr,
        weather_severity_tier,
        rainstorm_code,
        tc_signal_code,
        CAST(thunderstorm_active AS INTEGER) AS thunderstorm_flag,
        corridor_bus_bunching_rate,
        corridor_bus_headway_excess_min,
        corridor_bus_gap_rate,
        data_source,
        (next_recovery_ts IS NULL) AS is_censored,
        COALESCE(
            DATE_DIFF('minute', time_bucket_15m, next_recovery_ts),
            DATE_DIFF('minute', time_bucket_15m, service_date + INTERVAL '22 hours') + 15
        ) AS recovery_time_min
    FROM recovery_horizon
    WHERE is_disrupted = TRUE
)
SELECT
    *,
    LEAST(240.0, GREATEST(15.0, CAST(recovery_time_min AS DOUBLE))) AS target_recovery_time_min
FROM enriched
ORDER BY time_bucket_15m, link_id;
