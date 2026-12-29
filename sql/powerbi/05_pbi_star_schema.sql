-- Layer 5: Power BI Star Schema Views (DuckDB)
-- Clean Kimball Star Schema ready for direct Power BI Parquet/ODBC import.

CREATE OR REPLACE VIEW pbi_dim_date_time AS
SELECT DISTINCT
    CAST(STRFTIME(time_bucket_15m, '%Y%m%d%H%M') AS BIGINT) AS datetime_key,
    time_bucket_15m AS timestamp_hkt,
    service_date,
    EXTRACT(YEAR FROM time_bucket_15m)::INTEGER AS year,
    EXTRACT(MONTH FROM time_bucket_15m)::INTEGER AS month,
    EXTRACT(DAY FROM time_bucket_15m)::INTEGER AS day,
    hour_of_day,
    minute_of_hour,
    day_of_week,
    CASE day_of_week
        WHEN 1 THEN 'Mon' WHEN 2 THEN 'Tue' WHEN 3 THEN 'Wed'
        WHEN 4 THEN 'Thu' WHEN 5 THEN 'Fri' WHEN 6 THEN 'Sat' ELSE 'Sun'
    END AS day_name,
    is_weekend,
    is_peak_hour,
    CASE
        WHEN hour_of_day BETWEEN 7 AND 9 THEN 'AM Peak'
        WHEN hour_of_day BETWEEN 17 AND 19 THEN 'PM Peak'
        WHEN hour_of_day BETWEEN 10 AND 16 THEN 'Midday'
        ELSE 'Evening'
    END AS service_period
FROM gold_corridor_resilience_15m;

CREATE OR REPLACE VIEW pbi_dim_district AS
SELECT
    district_code,
    district_name_en,
    district_name_tc,
    region,
    lat,
    lon
FROM dim_districts;

CREATE OR REPLACE VIEW pbi_dim_corridor AS
SELECT
    link_id,
    corridor_group,
    corridor_name,
    district_code,
    region,
    road_type,
    direction,
    length_km,
    free_flow_kmh,
    rain_sensitivity,
    is_cross_harbour
FROM dim_corridors;

CREATE OR REPLACE VIEW pbi_dim_bus_route AS
SELECT
    operator || '_' || route AS route_key,
    operator,
    route,
    service_type,
    corridor_link_id,
    district_code,
    description,
    scheduled_peak_headway_min,
    scheduled_offpeak_headway_min
FROM dim_bus_routes;

CREATE OR REPLACE VIEW pbi_dim_weather_signal AS
SELECT * FROM (
    VALUES
        (0, 'Clear / Dry', 'Normal Operations', 0.00),
        (1, 'Light-Moderate Rain / T1', 'Monitor Feeder Corridors', 0.12),
        (2, 'Amber Rainstorm (WRAINA)', 'Add 15-25% ETA Buffer', 0.28),
        (3, 'Red Rainstorm / T3', 'Reroute Away from Tolo & CHT', 0.48),
        (4, 'Black Rainstorm (WRAINB)', 'Suspend Outdoor Couriers / Hold SLA', 0.78),
        (5, 'Typhoon Signal No. 8+', 'Operations Suspended', 1.25)
) AS t(weather_severity_tier, signal_label, logistics_advisory, reference_delay_factor);

CREATE OR REPLACE VIEW pbi_fact_traffic_resilience AS
SELECT
    CAST(STRFTIME(time_bucket_15m, '%Y%m%d%H%M') AS BIGINT) AS datetime_key,
    link_id,
    district_code,
    weather_severity_tier,
    speed_kmh,
    baseline_avg_speed_kmh,
    travel_time_sec,
    baseline_median_travel_time_sec,
    disruption_ratio,
    speed_drop_pct,
    upstream_disruption_lag_15m,
    primary_upstream_driver,
    corridor_resilience_score,
    saturation_level,
    data_source
FROM gold_corridor_resilience_15m;

CREATE OR REPLACE VIEW pbi_fact_bus_headway_health AS
SELECT
    CAST(STRFTIME(time_bucket_15m, '%Y%m%d%H%M') AS BIGINT) AS datetime_key,
    operator || '_' || route AS route_key,
    direction,
    corridor_link_id,
    district_code,
    stops_observed,
    gps_tracked_ratio,
    avg_headway_min,
    scheduled_headway_min,
    headway_excess_min,
    headway_cv,
    bunching_rate,
    service_gap_rate,
    data_source
FROM silver_bus_headways_15m;

CREATE OR REPLACE VIEW pbi_fact_weather_observations AS
SELECT
    CAST(STRFTIME(time_bucket_15m, '%Y%m%d%H%M') AS BIGINT) AS datetime_key,
    district_code,
    weather_severity_tier,
    rainfall_mm_hr,
    rainfall_1h_avg_mm_hr,
    temperature_c,
    humidity_pct,
    rainstorm_code,
    tc_signal_code,
    thunderstorm_active,
    data_source
FROM silver_weather_15m;

CREATE OR REPLACE VIEW pbi_fact_recovery_events AS
SELECT
    CAST(STRFTIME(time_bucket_15m, '%Y%m%d%H%M') AS BIGINT) AS datetime_key,
    link_id,
    district_code,
    weather_severity_tier,
    disruption_ratio,
    upstream_disruption_lag_15m,
    primary_upstream_driver,
    rainfall_mm_hr,
    corridor_bus_bunching_rate,
    target_recovery_time_min,
    is_censored,
    data_source
FROM gold_ml_recovery_features;
