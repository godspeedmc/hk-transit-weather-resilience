-- Layer 3: Gold Baselines, Resilience Disruption Ratio & Upstream Spillover Lags (DuckDB)
-- Demonstrates SQL Window Functions (MEDIAN/AVG OVER PARTITION BY, LAG) for smart-city operations.

CREATE OR REPLACE TABLE gold_corridor_diurnal_baselines AS
SELECT
    link_id,
    is_weekend,
    hour_of_day,
    COUNT(*) AS sample_count,
    MEDIAN(travel_time_sec) AS baseline_median_travel_time_sec,
    QUANTILE_CONT(travel_time_sec, 0.90) AS p90_travel_time_sec,
    AVG(speed_kmh) AS baseline_avg_speed_kmh,
    MEDIAN(speed_kmh) AS baseline_median_speed_kmh
FROM silver_traffic_15m
GROUP BY link_id, is_weekend, hour_of_day;

CREATE OR REPLACE TABLE gold_bus_route_baselines AS
SELECT
    operator,
    route,
    direction,
    is_weekend,
    hour_of_day,
    COUNT(*) AS sample_count,
    MEDIAN(avg_headway_min) AS baseline_median_headway_min,
    AVG(bunching_rate) AS baseline_avg_bunching_rate
FROM silver_bus_headways_15m
GROUP BY operator, route, direction, is_weekend, hour_of_day;

CREATE OR REPLACE TABLE gold_corridor_resilience_15m AS
WITH base_joined AS (
    SELECT
        t.time_bucket_15m,
        t.service_date,
        t.hour_of_day,
        t.minute_of_hour,
        t.day_of_week,
        t.is_weekend,
        t.is_peak_hour,
        t.link_id,
        t.corridor_group,
        t.corridor_name,
        t.district_code,
        t.region,
        t.road_type,
        t.direction,
        t.length_km,
        t.free_flow_kmh,
        t.rain_sensitivity,
        t.is_cross_harbour,
        t.speed_kmh,
        t.travel_time_sec,
        t.saturation_level,
        b.baseline_median_travel_time_sec,
        b.baseline_avg_speed_kmh,
        -- Core Resilience Disruption Ratio = (Current TT - Historical Median TT) / Historical Median TT
        ROUND(
            (t.travel_time_sec - b.baseline_median_travel_time_sec)
            / NULLIF(b.baseline_median_travel_time_sec, 0),
            4
        ) AS disruption_ratio,
        ROUND(
            (b.baseline_avg_speed_kmh - t.speed_kmh) / NULLIF(b.baseline_avg_speed_kmh, 0),
            4
        ) AS speed_drop_pct,
        COALESCE(w.rainfall_mm_hr, 0.0) AS rainfall_mm_hr,
        COALESCE(w.rainfall_1h_avg_mm_hr, 0.0) AS rainfall_1h_avg_mm_hr,
        COALESCE(w.citywide_max_rainfall_mm_hr, 0.0) AS citywide_max_rainfall_mm_hr,
        COALESCE(w.rainstorm_code, 'NONE') AS rainstorm_code,
        COALESCE(w.tc_signal_code, 'NONE') AS tc_signal_code,
        COALESCE(w.thunderstorm_active, FALSE) AS thunderstorm_active,
        COALESCE(w.weather_severity_tier, 0) AS weather_severity_tier,
        t.data_source
    FROM silver_traffic_15m t
    INNER JOIN gold_corridor_diurnal_baselines b
        ON t.link_id = b.link_id
       AND t.is_weekend = b.is_weekend
       AND t.hour_of_day = b.hour_of_day
    LEFT JOIN silver_weather_15m w
        ON t.time_bucket_15m = w.time_bucket_15m
       AND t.district_code = w.district_code
),
with_own_lags AS (
    SELECT
        *,
        COALESCE(LAG(disruption_ratio, 1) OVER (PARTITION BY link_id ORDER BY time_bucket_15m), 0.0) AS own_disruption_lag_15m,
        COALESCE(LAG(disruption_ratio, 2) OVER (PARTITION BY link_id ORDER BY time_bucket_15m), 0.0) AS own_disruption_lag_30m,
        COALESCE(LAG(disruption_ratio, 3) OVER (PARTITION BY link_id ORDER BY time_bucket_15m), 0.0) AS own_disruption_lag_45m,
        AVG(disruption_ratio) OVER (PARTITION BY time_bucket_15m) AS citywide_avg_disruption_ratio
    FROM base_joined
),
upstream_spillover AS (
    SELECT
        e.downstream_link_id AS link_id,
        u.time_bucket_15m,
        SUM(e.spillover_weight * u.own_disruption_lag_15m) / NULLIF(SUM(e.spillover_weight), 0) AS upstream_disruption_lag_15m,
        SUM(e.spillover_weight * u.own_disruption_lag_30m) / NULLIF(SUM(e.spillover_weight), 0) AS upstream_disruption_lag_30m,
        MAX(u.own_disruption_lag_15m) AS upstream_max_disruption_lag_15m,
        SUM(e.spillover_weight * u.speed_drop_pct) / NULLIF(SUM(e.spillover_weight), 0) AS upstream_speed_drop_pct,
        ARG_MAX(u.link_id, e.spillover_weight * u.own_disruption_lag_15m) AS primary_upstream_driver
    FROM dim_corridor_edges e
    INNER JOIN with_own_lags u
        ON e.upstream_link_id = u.link_id
    GROUP BY e.downstream_link_id, u.time_bucket_15m
),
bus_corridor_agg AS (
    SELECT
        time_bucket_15m,
        corridor_link_id AS link_id,
        AVG(bunching_rate) AS corridor_bus_bunching_rate,
        AVG(headway_excess_min) AS corridor_bus_headway_excess_min,
        AVG(service_gap_rate) AS corridor_bus_gap_rate
    FROM silver_bus_headways_15m
    GROUP BY time_bucket_15m, corridor_link_id
)
SELECT
    l.*,
    COALESCE(up.upstream_disruption_lag_15m, 0.0) AS upstream_disruption_lag_15m,
    COALESCE(up.upstream_disruption_lag_30m, 0.0) AS upstream_disruption_lag_30m,
    COALESCE(up.upstream_max_disruption_lag_15m, 0.0) AS upstream_max_disruption_lag_15m,
    COALESCE(up.upstream_speed_drop_pct, 0.0) AS upstream_speed_drop_pct,
    COALESCE(up.primary_upstream_driver, 'NONE') AS primary_upstream_driver,
    COALESCE(bus.corridor_bus_bunching_rate, 0.05) AS corridor_bus_bunching_rate,
    COALESCE(bus.corridor_bus_headway_excess_min, 0.0) AS corridor_bus_headway_excess_min,
    COALESCE(bus.corridor_bus_gap_rate, 0.02) AS corridor_bus_gap_rate,
    -- Resilience Score (0 = gridlock, 100 = fully resilient)
    ROUND(
        GREATEST(
            0.0,
            LEAST(
                100.0,
                100.0
                - GREATEST(0.0, l.disruption_ratio) * 65.0
                - COALESCE(bus.corridor_bus_bunching_rate, 0.05) * 20.0
                - l.weather_severity_tier * 4.5
            )
        ),
        2
    ) AS corridor_resilience_score
FROM with_own_lags l
LEFT JOIN upstream_spillover up
    ON l.link_id = up.link_id
   AND l.time_bucket_15m = up.time_bucket_15m
LEFT JOIN bus_corridor_agg bus
    ON l.link_id = bus.link_id
   AND l.time_bucket_15m = bus.time_bucket_15m;

-- 18-District Aggregated Resilience Index (powers the HK 18-District Heatmap)
CREATE OR REPLACE TABLE gold_district_resilience_15m AS
WITH district_bus AS (
    SELECT
        time_bucket_15m,
        district_code,
        AVG(bunching_rate) AS avg_bus_bunching_rate,
        AVG(headway_excess_min) AS avg_bus_headway_excess_min
    FROM silver_bus_headways_15m
    GROUP BY time_bucket_15m, district_code
)
SELECT
    c.time_bucket_15m,
    c.service_date,
    c.hour_of_day,
    c.is_weekend,
    d.district_code,
    d.district_name_en,
    d.district_name_tc,
    d.region,
    d.lat,
    d.lon,
    COUNT(c.link_id) AS monitored_links,
    ROUND(AVG(c.speed_kmh), 2) AS avg_speed_kmh,
    ROUND(AVG(c.disruption_ratio), 4) AS avg_disruption_ratio,
    ROUND(MAX(c.disruption_ratio), 4) AS max_disruption_ratio,
    ARG_MAX(c.corridor_name, c.disruption_ratio) AS top_bottleneck_corridor,
    SUM(CASE WHEN c.disruption_ratio >= 0.25 OR c.saturation_level = 'BAD' THEN 1 ELSE 0 END) AS congested_links,
    ROUND(AVG(c.rainfall_mm_hr), 2) AS rainfall_mm_hr,
    MAX(c.weather_severity_tier) AS weather_severity_tier,
    MAX(c.rainstorm_code) AS rainstorm_code,
    MAX(c.tc_signal_code) AS tc_signal_code,
    ROUND(COALESCE(b.avg_bus_bunching_rate, 0.05), 4) AS avg_bus_bunching_rate,
    ROUND(COALESCE(b.avg_bus_headway_excess_min, 0.0), 2) AS avg_bus_headway_excess_min,
    ROUND(
        GREATEST(
            0.0,
            LEAST(
                100.0,
                100.0
                - GREATEST(0.0, AVG(c.disruption_ratio)) * 68.0
                - COALESCE(b.avg_bus_bunching_rate, 0.05) * 18.0
                - MAX(c.weather_severity_tier) * 4.0
            )
        ),
        2
    ) AS district_resilience_index,
    MIN(c.data_source) AS data_source
FROM gold_corridor_resilience_15m c
INNER JOIN dim_districts d ON c.district_code = d.district_code
LEFT JOIN district_bus b
    ON c.time_bucket_15m = b.time_bucket_15m
   AND c.district_code = b.district_code
GROUP BY
    c.time_bucket_15m,
    c.service_date,
    c.hour_of_day,
    c.is_weekend,
    d.district_code,
    d.district_name_en,
    d.district_name_tc,
    d.region,
    d.lat,
    d.lon,
    b.avg_bus_bunching_rate,
    b.avg_bus_headway_excess_min;
