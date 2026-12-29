-- Layer 1: Bronze Raw Tables & Network Dimensions (DuckDB)
-- Every fact table tracks `data_source` ('live' vs 'bootstrap') for seamless dual-mode transition.

CREATE TABLE IF NOT EXISTS dim_districts (
    district_code VARCHAR PRIMARY KEY,
    district_name_en VARCHAR NOT NULL,
    district_name_tc VARCHAR NOT NULL,
    region VARCHAR NOT NULL,
    lat DOUBLE NOT NULL,
    lon DOUBLE NOT NULL
);

CREATE TABLE IF NOT EXISTS dim_corridors (
    link_id VARCHAR PRIMARY KEY,
    corridor_group VARCHAR NOT NULL,
    corridor_name VARCHAR NOT NULL,
    district_code VARCHAR NOT NULL,
    region VARCHAR NOT NULL,
    road_type VARCHAR NOT NULL,
    direction VARCHAR NOT NULL,
    length_km DOUBLE NOT NULL,
    free_flow_kmh DOUBLE NOT NULL,
    rain_sensitivity DOUBLE NOT NULL,
    is_cross_harbour BOOLEAN NOT NULL
);

CREATE TABLE IF NOT EXISTS dim_corridor_edges (
    upstream_link_id VARCHAR NOT NULL,
    downstream_link_id VARCHAR NOT NULL,
    spillover_weight DOUBLE NOT NULL,
    PRIMARY KEY (upstream_link_id, downstream_link_id)
);

CREATE TABLE IF NOT EXISTS dim_bus_routes (
    operator VARCHAR NOT NULL,
    route VARCHAR NOT NULL,
    service_type VARCHAR NOT NULL,
    corridor_link_id VARCHAR NOT NULL,
    district_code VARCHAR NOT NULL,
    description VARCHAR NOT NULL,
    scheduled_peak_headway_min DOUBLE NOT NULL,
    scheduled_offpeak_headway_min DOUBLE NOT NULL,
    PRIMARY KEY (operator, route, service_type)
);

CREATE TABLE IF NOT EXISTS bronze_traffic_snapshots (
    snapshot_ts_hkt TIMESTAMPTZ NOT NULL,
    link_id VARCHAR NOT NULL,
    raw_segment_id VARCHAR,
    district_code VARCHAR NOT NULL,
    region VARCHAR NOT NULL,
    road_type VARCHAR NOT NULL,
    speed_kmh DOUBLE NOT NULL,
    travel_time_sec DOUBLE NOT NULL,
    saturation_level VARCHAR NOT NULL,
    is_valid BOOLEAN NOT NULL,
    source_feed VARCHAR NOT NULL,
    data_source VARCHAR NOT NULL
);

CREATE TABLE IF NOT EXISTS bronze_bus_eta_snapshots (
    snapshot_ts_hkt TIMESTAMPTZ NOT NULL,
    operator VARCHAR NOT NULL,
    route VARCHAR NOT NULL,
    direction VARCHAR NOT NULL,
    corridor_link_id VARCHAR NOT NULL,
    district_code VARCHAR NOT NULL,
    stops_observed INTEGER NOT NULL,
    gps_tracked_ratio DOUBLE NOT NULL,
    avg_headway_min DOUBLE NOT NULL,
    median_headway_min DOUBLE NOT NULL,
    max_headway_min DOUBLE NOT NULL,
    headway_std_min DOUBLE NOT NULL,
    scheduled_headway_min DOUBLE NOT NULL,
    headway_excess_min DOUBLE NOT NULL,
    bunching_rate DOUBLE NOT NULL,
    service_gap_rate DOUBLE NOT NULL,
    data_source VARCHAR NOT NULL
);

CREATE TABLE IF NOT EXISTS bronze_weather_district_snapshots (
    snapshot_ts_hkt TIMESTAMPTZ NOT NULL,
    district_code VARCHAR NOT NULL,
    district_name_en VARCHAR NOT NULL,
    rainfall_mm_hr DOUBLE NOT NULL,
    rainfall_min_mm_hr DOUBLE NOT NULL,
    temperature_c DOUBLE,
    humidity_pct DOUBLE,
    rainstorm_code VARCHAR NOT NULL,
    tc_signal_code VARCHAR NOT NULL,
    thunderstorm_active BOOLEAN NOT NULL,
    weather_severity_tier INTEGER NOT NULL,
    data_source VARCHAR NOT NULL
);

CREATE TABLE IF NOT EXISTS bronze_weather_warnings (
    snapshot_ts_hkt TIMESTAMPTZ NOT NULL,
    rainstorm_code VARCHAR NOT NULL,
    tc_signal_code VARCHAR NOT NULL,
    thunderstorm_active BOOLEAN NOT NULL,
    landslip_active BOOLEAN NOT NULL,
    nt_flooding_active BOOLEAN NOT NULL,
    weather_severity_tier INTEGER NOT NULL,
    active_warning_codes VARCHAR NOT NULL,
    data_source VARCHAR NOT NULL
);

CREATE TABLE IF NOT EXISTS bronze_traffic_incidents (
    snapshot_ts_hkt TIMESTAMPTZ NOT NULL,
    msg_id VARCHAR NOT NULL,
    status VARCHAR NOT NULL,
    message_en VARCHAR NOT NULL,
    reference_date VARCHAR,
    data_source VARCHAR NOT NULL
);
