# Hong Kong Transit & Weather Resilience Index

An end-to-end **Smart City & Urban Logistics Data Platform** built on live Hong Kong government open data (**DATA.GOV.HK**, **Transport Department**, **KMB/LWB**, **Citybus**, and the **Hong Kong Observatory**). Designed to demonstrate real-time geospatial ingestion, DuckDB analytical SQL window modeling, LightGBM/XGBoost bottleneck recovery forecasting with TreeSHAP corridor spillover attribution, Power BI star-schema modeling, and an interactive Streamlit Operations Simulator tailored to Hong Kong logistics employers (Lalamove, Keeta, SF Express, air cargo, and public transit planners).

---

## Architecture

```mermaid
flowchart LR
    TD["TD Traffic Speeds\n(irnAvgSpeed XML & Special News)"] --> INGEST["Python Live Poller\n(15-min Peak HKT Cron)"]
    KMB["KMB/LWB route-eta\n& Citybus v2 ETA"] --> INGEST
    HKO["HKO rhrread Rainfall\n& warnsum Signals"] --> INGEST
    BOOT["21-Day Calibrated\nBootstrap Seed"] --> BRONZE["DuckDB Bronze\n(data_source='live'|'bootstrap')"]
    INGEST --> BRONZE
    BRONZE --> SILVER["DuckDB Silver\n(15-min HKT Alignment\n& Headway Bunching)"]
    SILVER --> GOLD["DuckDB Gold\n(Window Baselines,\nDisruption Ratio,\nSpillover Lags & Recovery Events)"]
    GOLD --> PBI["Power BI Star Schema\n(Parquet/CSV + DAX Guide)"]
    GOLD --> ML["LightGBM vs XGBoost\nTime-Series CV + TreeSHAP"]
    GOLD --> APP["Streamlit Executive BI\n(18-District Heatmap &\nDual What-If Logistics Simulator)"]
    ML --> APP
```

---

## Key Engineering Highlights

1. **Production-Aware Hong Kong API Ingestion (`src/hk_resilience/ingest/`)**:
   - **Transport Department**: Parses 2nd-Generation Processed Road Network Segment Speeds (`irnAvgSpeed-all.xml`) with automatic fallback to `speedmap.xml` (`jtis_speedmap`) and `traffic-speed-info.json`, plus `specialtrafficnews.xml`.
   - **KMB/LWB & Citybus v2**: Uses KMB's single-call `/v1/transport/kmb/route-eta/{route}/{service_type}` endpoint (avoiding bulk-list WAF blocks) and Citybus screenline anchor stops across 18 curated cross-harbour & trunk routes (`101`, `104`, `118`, `601`, `619`, `960`, `968`, `978`, `74X`, `277X`, `81C`, `42C`, `268C`, `290A`, `A31`, `930`, `A21`, `720`). Computes real-time headway excess, bus bunching rate, and service-gap rate while separating GPS-tracked buses from `"Scheduled Bus"` estimates.
   - **HKO Open Data**: Maps `rhrread` district rainfall and `warnsum` (`WRAINA`/`WRAINR`/`WRAINB`, `TC1`–`TC10`, `WTS`, `WL`, `WFNTSA`) onto a unified `0–5` logistics severity tier across all 18 districts.
   - **Dual-Mode Cold-Start**: Every table carries `data_source` (`'live'` vs `'bootstrap'`). A physically calibrated 21-day bootstrap dataset lets SQL baselines, ML models, and the dashboard work immediately and seamlessly transition to 100% live snapshots as GitHub Actions cron data accumulates.

2. **DuckDB Analytical SQL & Power BI Star Schema (`sql/` & `docs/POWER_BI_GUIDE.md`)**:
   - Pure layered SQL (`bronze -> silver -> gold -> powerbi`) using window functions (`MEDIAN/AVG OVER PARTITION BY`, `LAG`, `LEAD`, forward recovery horizon windows) and a directed 26-edge Hong Kong corridor spillover graph (`Tolo Highway -> Lion Rock / Tate's Cairn -> Kowloon Feeders -> CHT / EHC`).
   - Core **Resilience Disruption Ratio**:
     $$\text{Disruption Ratio} = \frac{\text{Current Travel Time} - \text{Historical Median Travel Time}}{\text{Historical Median Travel Time}}$$
   - Ready-to-import Kimball Star Schema (`data/powerbi/*.parquet`) + documented executive DAX measures.

3. **Predictive Bottleneck Recovery & TreeSHAP Spillovers (`src/hk_resilience/ml/`)**:
   - Defines bottleneck recovery as elapsed minutes from `Disruption Ratio >= 0.25` (or TD `BAD`) until **2 consecutive 15-minute intervals** recover below `0.10`.
   - Benchmarks **Naive Corridor-Hour Median**, **LightGBM**, and **XGBoost** under strict chronological 5-fold `TimeSeriesSplit` CV and holdout evaluation (MAE, RMSE, $R^2$, and **P90 SLA Underestimation Rate**).
   - Uses **TreeSHAP** to quantify how upstream slowdowns (e.g., Tolo Highway, Tuen Mun Road, Kwun Tong Bypass) add recovery minutes to downstream Kowloon & Central corridors.

4. **Interactive Streamlit App & Dual What-If Logistics Simulator (`app/streamlit_app.py`)**:
   - **18-District Resilience Heatmap** with bundled WGS84 GeoJSON (`data/geo/hk_18_districts.geojson`).
   - **Citywide Weather Stress Tester** + **Hub-to-District Delivery Simulator** across 6 major HK logistics hubs (Kwai Tsing Terminals, HKIA Cargo Hub, Sha Tin/Fo Tan, Kwun Tong, Tseung Kwan O Industrial Estate, Central Micro-Hub) with Primary vs. Alternate tunnel routing, recommended ETA buffers, SLA breach probability, and downloadable CSV dispatch schedules.

---

## Quickstart

```bash
# 1. Create virtualenv & install dependencies
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

# 2. Seed 21-day calibrated baseline history (or run live API ingestion directly)
hk-resilience bootstrap --days 21
hk-resilience ingest --source all

# 3. Build DuckDB Bronze -> Silver -> Gold warehouse & run DQ assertions
hk-resilience transform

# 4. Train LightGBM vs XGBoost recovery models & compute TreeSHAP spillovers
hk-resilience train

# 5. Export Power BI Star Schema tables (data/powerbi/*.parquet & *.csv)
hk-resilience export-pbi

# 6. Launch the Streamlit Executive BI & Logistics Simulator
streamlit run app/streamlit_app.py
```

### Run a Quick CLI Logistics Simulation
```bash
hk-resilience simulate --hub kwai_tsing --dest CW --signal WRAINA --hour 17
hk-resilience simulate --hub shatin_fotan --dest WC --signal WRAINR --hour 18 --incident TOLO_ST_SB
```

---

## Data Attribution

Public data is sourced from **DATA.GOV.HK**, the **Transport Department (HKSAR)**, **KMB / Long Win Bus**, **Citybus**, and the **Hong Kong Observatory (HKO)** under the DATA.GOV.HK Terms and Conditions of Use.
