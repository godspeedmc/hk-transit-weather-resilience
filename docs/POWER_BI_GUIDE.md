# Power BI Star Schema & DAX Implementation Guide

This guide explains how to connect **Power BI Desktop** to the DuckDB Gold Star Schema exported by `hk-resilience export-pbi` (`data/powerbi/*.parquet` or `*.csv`).

## 1. Star Schema Data Model

```mermaid
erDiagram
    pbi_dim_date_time ||--o{ pbi_fact_traffic_resilience : "datetime_key"
    pbi_dim_date_time ||--o{ pbi_fact_bus_headway_health : "datetime_key"
    pbi_dim_date_time ||--o{ pbi_fact_weather_observations : "datetime_key"
    pbi_dim_date_time ||--o{ pbi_fact_recovery_events : "datetime_key"

    pbi_dim_district ||--o{ pbi_fact_traffic_resilience : "district_code"
    pbi_dim_district ||--o{ pbi_fact_bus_headway_health : "district_code"
    pbi_dim_district ||--o{ pbi_fact_weather_observations : "district_code"
    pbi_dim_district ||--o{ pbi_fact_recovery_events : "district_code"

    pbi_dim_corridor ||--o{ pbi_fact_traffic_resilience : "link_id"
    pbi_dim_corridor ||--o{ pbi_fact_recovery_events : "link_id"

    pbi_dim_bus_route ||--o{ pbi_fact_bus_headway_health : "route_key"
    pbi_dim_weather_signal ||--o{ pbi_fact_traffic_resilience : "weather_severity_tier"
    pbi_dim_weather_signal ||--o{ pbi_fact_weather_observations : "weather_severity_tier"
```

## 2. Connecting Power BI Desktop

1. Run the local pipeline to generate fresh star-schema exports:
   ```bash
   hk-resilience bootstrap --days 21
   hk-resilience transform
   hk-resilience export-pbi
   ```
2. In Power BI Desktop: **Home -> Get Data -> Parquet** (or **Folder** pointed at `data/powerbi/`).
3. Load all 5 dimension tables (`pbi_dim_*`) and 4 fact tables (`pbi_fact_*`).
4. Verify single-direction `1:*` relationships matching the ER diagram above.
5. For the Hong Kong 18-District Shape Map, import `data/geo/hk_18_districts.geojson` (converted to TopoJSON via Mapshaper) and bind `district_code`.

## 3. Executive DAX Measures

Create a `_Measures` table in Power BI and add the following DAX measures:

```dax
// 1. Core Resilience Disruption Ratio (%)
Avg Disruption Ratio % =
AVERAGE ( pbi_fact_traffic_resilience[disruption_ratio] )

// 2. Citywide / District Resilience Index (0-100)
Resilience Score =
AVERAGE ( pbi_fact_traffic_resilience[corridor_resilience_score] )

// 3. Congested Corridor Share (% of links >= 25% slower than baseline)
Congested Link Share % =
DIVIDE (
    CALCULATE (
        COUNTROWS ( pbi_fact_traffic_resilience ),
        pbi_fact_traffic_resilience[disruption_ratio] >= 0.25
            || pbi_fact_traffic_resilience[saturation_level] = "BAD"
    ),
    COUNTROWS ( pbi_fact_traffic_resilience )
)

// 4. Rainstorm Impact Delta (Disruption during Amber/Red/Black vs Dry Baseline)
Rainstorm Disruption Delta =
VAR StormDisruption =
    CALCULATE (
        [Avg Disruption Ratio %],
        pbi_dim_weather_signal[weather_severity_tier] >= 2
    )
VAR DryDisruption =
    CALCULATE (
        [Avg Disruption Ratio %],
        pbi_dim_weather_signal[weather_severity_tier] = 0
    )
RETURN
    StormDisruption - DryDisruption

// 5. Public Transit Bus Bunching Rate (%)
Bus Bunching Rate % =
AVERAGE ( pbi_fact_bus_headway_health[bunching_rate] )

// 6. Bottleneck Recovery Time — Median & P90 (Minutes)
Median Recovery Mins =
MEDIAN ( pbi_fact_recovery_events[target_recovery_time_min] )

P90 Recovery Mins =
PERCENTILEX.INC (
    pbi_fact_recovery_events,
    pbi_fact_recovery_events[target_recovery_time_min],
    0.90
)

// 7. Recommended Logistics ETA Buffer % (Safe P85 Cushion)
Recommended ETA Buffer % =
MAX ( 0, [Avg Disruption Ratio %] * 1.15 )
```

## 4. Recommended Report Pages
1. **Citywide Command Center**: 18-District Choropleth Map, Active Weather Signal slicer, Top 10 Bottleneck Corridors table, Live vs Historical Diurnal curve.
2. **Cross-Harbour & Transit Reliability**: CHT / EHC / WHC comparison matrix paired with KMB/LWB & Citybus bunching rates and headway CV.
3. **Rainstorm Recovery Analytics**: Recovery minutes by `weather_severity_tier` and `primary_upstream_driver`, showing cascading spillover from Tolo Highway and Tuen Mun Road.
