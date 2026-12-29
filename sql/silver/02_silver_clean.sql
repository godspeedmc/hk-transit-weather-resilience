-- Layer 2: Silver Clean & 15-Minute HKT Time-Aligned Tables (DuckDB)
-- Deduplicates overlapping snapshots (preferring 'live' over 'bootstrap') and joins geospatial context.

CREATE OR REPLACE TABLE silver_traffic_15m AS
WITH bucketed AS (
    SELECT
        time_bucket(INTERVAL '15 minutes', (snapshot_ts_hkt AT TIME ZONE 'Asia/Hong_Kong')) AS time_bucket_15m,
        link_id,
        district_code,
        region,
        road_type,
        speed_kmh,
        travel_time_sec,
        saturation_level,
        source_feed,
        data_source,
        ROW_NUMBER() OVER (
            PARTITION BY time_bucket(INTERVAL '15 minutes', (snapshot_ts_hkt AT TIME ZONE 'Asia/Hong_Kong')), link_id
            ORDER BY CASE WHEN data_source = 'live' THEN 0 ELSE 1 END, snapshot_ts_hkt DESC
        ) AS rn
    FROM bronze_traffic_snapshots
    WHERE is_valid = TRUE
      AND speed_kmh BETWEEN 3.0 AND 125.0
      AND travel_time_sec > 0
)
SELECT
    b.time_bucket_15m,
    CAST(b.time_bucket_15m AS DATE) AS service_date,
    EXTRACT(HOUR FROM b.time_bucket_15m)::INTEGER AS hour_of_day,
    EXTRACT(MINUTE FROM b.time_bucket_15m)::INTEGER AS minute_of_hour,
    EXTRACT(ISODOW FROM b.time_bucket_15m)::INTEGER AS day_of_week,
    (EXTRACT(ISODOW FROM b.time_bucket_15m) IN (6, 7)) AS is_weekend,
    (
        EXTRACT(HOUR FROM b.time_bucket_15m) BETWEEN 7 AND 9
        OR EXTRACT(HOUR FROM b.time_bucket_15m) BETWEEN 17 AND 19
    ) AS is_peak_hour,
    b.link_id,
    c.corridor_group,
    c.corridor_name,
    COALESCE(c.district_code, b.district_code) AS district_code,
    COALESCE(c.region, b.region) AS region,
    COALESCE(c.road_type, b.road_type) AS road_type,
    c.direction,
    c.length_km,
    c.free_flow_kmh,
    c.rain_sensitivity,
    COALESCE(c.is_cross_harbour, FALSE) AS is_cross_harbour,
    b.speed_kmh,
    b.travel_time_sec,
    b.saturation_level,
    b.source_feed,
    b.data_source
FROM bucketed b
INNER JOIN dim_corridors c ON b.link_id = c.link_id
WHERE b.rn = 1;

CREATE OR REPLACE TABLE silver_weather_15m AS
WITH bucketed AS (
    SELECT
        time_bucket(INTERVAL '15 minutes', (snapshot_ts_hkt AT TIME ZONE 'Asia/Hong_Kong')) AS time_bucket_15m,
        district_code,
        district_name_en,
        rainfall_mm_hr,
        rainfall_min_mm_hr,
        temperature_c,
        humidity_pct,
        rainstorm_code,
        tc_signal_code,
        thunderstorm_active,
        weather_severity_tier,
        data_source,
        ROW_NUMBER() OVER (
            PARTITION BY time_bucket(INTERVAL '15 minutes', (snapshot_ts_hkt AT TIME ZONE 'Asia/Hong_Kong')), district_code
            ORDER BY CASE WHEN data_source = 'live' THEN 0 ELSE 1 END, snapshot_ts_hkt DESC
        ) AS rn
    FROM bronze_weather_district_snapshots
)
SELECT
    time_bucket_15m,
    CAST(time_bucket_15m AS DATE) AS service_date,
    district_code,
    district_name_en,
    GREATEST(0.0, rainfall_mm_hr) AS rainfall_mm_hr,
    GREATEST(0.0, rainfall_min_mm_hr) AS rainfall_min_mm_hr,
    SUM(GREATEST(0.0, rainfall_mm_hr)) OVER (
        PARTITION BY district_code
        ORDER BY time_bucket_15m
        ROWS BETWEEN 3 PRECEDING AND CURRENT ROW
    ) / 4.0 AS rainfall_1h_avg_mm_hr,
    MAX(GREATEST(0.0, rainfall_mm_hr)) OVER (
        PARTITION BY time_bucket_15m
    ) AS citywide_max_rainfall_mm_hr,
    temperature_c,
    humidity_pct,
    rainstorm_code,
    tc_signal_code,
    thunderstorm_active,
    weather_severity_tier,
    data_source
FROM bucketed
WHERE rn = 1;

CREATE OR REPLACE TABLE silver_bus_headways_15m AS
WITH bucketed AS (
    SELECT
        time_bucket(INTERVAL '15 minutes', (snapshot_ts_hkt AT TIME ZONE 'Asia/Hong_Kong')) AS time_bucket_15m,
        operator,
        route,
        direction,
        corridor_link_id,
        district_code,
        stops_observed,
        gps_tracked_ratio,
        avg_headway_min,
        median_headway_min,
        max_headway_min,
        headway_std_min,
        scheduled_headway_min,
        headway_excess_min,
        bunching_rate,
        service_gap_rate,
        data_source,
        ROW_NUMBER() OVER (
            PARTITION BY time_bucket(INTERVAL '15 minutes', (snapshot_ts_hkt AT TIME ZONE 'Asia/Hong_Kong')), operator, route, direction
            ORDER BY CASE WHEN data_source = 'live' THEN 0 ELSE 1 END, snapshot_ts_hkt DESC
        ) AS rn
    FROM bronze_bus_eta_snapshots
    WHERE avg_headway_min > 0
)
SELECT
    time_bucket_15m,
    CAST(time_bucket_15m AS DATE) AS service_date,
    EXTRACT(HOUR FROM time_bucket_15m)::INTEGER AS hour_of_day,
    (EXTRACT(ISODOW FROM time_bucket_15m) IN (6, 7)) AS is_weekend,
    operator,
    route,
    direction,
    corridor_link_id,
    district_code,
    stops_observed,
    gps_tracked_ratio,
    avg_headway_min,
    median_headway_min,
    max_headway_min,
    headway_std_min,
    ROUND(headway_std_min / NULLIF(avg_headway_min, 0), 4) AS headway_cv,
    scheduled_headway_min,
    headway_excess_min,
    bunching_rate,
    service_gap_rate,
    data_source
FROM bucketed
WHERE rn = 1;
