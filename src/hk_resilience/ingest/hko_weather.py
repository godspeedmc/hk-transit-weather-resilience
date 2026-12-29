"""Hong Kong Observatory (HKO) Open Data API parsers for district rainfall and warnings."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta, timezone
from typing import Any

from hk_resilience.config import NetworkTopology
from hk_resilience.ingest.http_client import PoliteHttpClient

HKT = timezone(timedelta(hours=8))

# Ordered severity mapping aligned with HK urban logistics operations
RAIN_SIGNAL_SEVERITY = {
    "NONE": 0,
    "WRAINA": 2,  # Amber Rainstorm (>30 mm/hr)
    "WRAINR": 3,  # Red Rainstorm (>50 mm/hr)
    "WRAINB": 4,  # Black Rainstorm (>70 mm/hr)
}

TC_SIGNAL_SEVERITY = {
    "NONE": 0,
    "TC1": 1,
    "TC3": 3,
    "TC8NE": 5,
    "TC8NW": 5,
    "TC8SE": 5,
    "TC8SW": 5,
    "TC9": 5,
    "TC10": 5,
}


@dataclass(frozen=True)
class WeatherWarningState:
    snapshot_ts_hkt: str
    rainstorm_code: str
    tc_signal_code: str
    thunderstorm_active: bool
    landslip_active: bool
    nt_flooding_active: bool
    weather_severity_tier: int
    active_warning_codes: str
    data_source: str = "live"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class DistrictWeatherRecord:
    snapshot_ts_hkt: str
    district_code: str
    district_name_en: str
    rainfall_mm_hr: float
    rainfall_min_mm_hr: float
    temperature_c: float | None
    humidity_pct: float | None
    rainstorm_code: str
    tc_signal_code: str
    thunderstorm_active: bool
    weather_severity_tier: int
    data_source: str = "live"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def compute_weather_severity_tier(
    rainfall_mm_hr: float,
    rainstorm_code: str,
    tc_signal_code: str,
) -> int:
    """Compute unified 0-5 logistics weather severity tier."""
    rain_sev = RAIN_SIGNAL_SEVERITY.get(rainstorm_code.upper(), 0)
    tc_sev = TC_SIGNAL_SEVERITY.get(tc_signal_code.upper(), 0)
    obs_sev = 0
    if rainfall_mm_hr >= 70.0:
        obs_sev = 4
    elif rainfall_mm_hr >= 50.0:
        obs_sev = 3
    elif rainfall_mm_hr >= 30.0:
        obs_sev = 2
    elif rainfall_mm_hr >= 5.0:
        obs_sev = 1
    return max(rain_sev, tc_sev, obs_sev)


def parse_hko_warnsum_json(
    json_text: str,
    captured_at: datetime | None = None,
) -> WeatherWarningState:
    """Parse HKO `weather.php?dataType=warnsum&lang=en` response."""
    ref_ts = (captured_at or datetime.now(HKT)).astimezone(HKT).isoformat()
    payload = json.loads(json_text) if json_text.strip() else {}
    if not isinstance(payload, dict):
        payload = {}

    rain_code = "NONE"
    tc_code = "NONE"
    active_codes: list[str] = []

    wrain = payload.get("WRAIN")
    if isinstance(wrain, dict) and wrain.get("actionCode") != "CANCEL":
        rain_code = str(wrain.get("code") or "WRAINA").upper()
        active_codes.append(rain_code)

    wtc = payload.get("WTCSGNL")
    if isinstance(wtc, dict) and wtc.get("actionCode") != "CANCEL":
        tc_code = str(wtc.get("code") or "TC1").upper()
        active_codes.append(tc_code)

    wts_active = isinstance(payload.get("WTS"), dict) and payload["WTS"].get("actionCode") != "CANCEL"
    wl_active = isinstance(payload.get("WL"), dict) and payload["WL"].get("actionCode") != "CANCEL"
    wfntsa_active = (
        isinstance(payload.get("WFNTSA"), dict) and payload["WFNTSA"].get("actionCode") != "CANCEL"
    )

    if wts_active:
        active_codes.append("WTS")
    if wl_active:
        active_codes.append("WL")
    if wfntsa_active:
        active_codes.append("WFNTSA")

    tier = compute_weather_severity_tier(0.0, rain_code, tc_code)
    if wts_active and tier == 0:
        tier = 1

    return WeatherWarningState(
        snapshot_ts_hkt=ref_ts,
        rainstorm_code=rain_code,
        tc_signal_code=tc_code,
        thunderstorm_active=wts_active,
        landslip_active=wl_active,
        nt_flooding_active=wfntsa_active,
        weather_severity_tier=tier,
        active_warning_codes=",".join(sorted(set(active_codes))) if active_codes else "NONE",
        data_source="live",
    )


def parse_hko_rhrread_json(
    json_text: str,
    topology: NetworkTopology,
    warning_state: WeatherWarningState | None = None,
    captured_at: datetime | None = None,
) -> list[DistrictWeatherRecord]:
    """Parse HKO `weather.php?dataType=rhrread&lang=en` into 18-district weather rows."""
    payload = json.loads(json_text)
    update_time = payload.get("updateTime")
    if update_time:
        try:
            dt = datetime.fromisoformat(str(update_time).replace("Z", "+00:00"))
            snapshot_ts = (dt if dt.tzinfo else dt.replace(tzinfo=HKT)).astimezone(HKT).isoformat()
        except ValueError:
            snapshot_ts = (captured_at or datetime.now(HKT)).astimezone(HKT).isoformat()
    else:
        snapshot_ts = (captured_at or datetime.now(HKT)).astimezone(HKT).isoformat()

    warn = warning_state or WeatherWarningState(
        snapshot_ts_hkt=snapshot_ts,
        rainstorm_code="NONE",
        tc_signal_code="NONE",
        thunderstorm_active=False,
        landslip_active=False,
        nt_flooding_active=False,
        weather_severity_tier=0,
        active_warning_codes="NONE",
    )

    # Extract observatory reference temperature & humidity
    temp_map: dict[str, float] = {}
    for entry in payload.get("temperature", {}).get("data", []):
        if isinstance(entry, dict) and entry.get("place") and entry.get("value") is not None:
            temp_map[str(entry["place"]).lower()] = float(entry["value"])
    default_temp = temp_map.get("hong kong observatory") or (
        sum(temp_map.values()) / len(temp_map) if temp_map else None
    )

    humidity_list = payload.get("humidity", {}).get("data", [])
    default_humidity = (
        float(humidity_list[0]["value"])
        if humidity_list and isinstance(humidity_list[0], dict) and humidity_list[0].get("value") is not None
        else None
    )

    place_lookup = topology.district_by_hko_place()
    rain_by_district: dict[str, tuple[float, float]] = {}

    for item in payload.get("rainfall", {}).get("data", []):
        if not isinstance(item, dict):
            continue
        place_raw = str(item.get("place") or "").strip().lower()
        district = place_lookup.get(place_raw)
        if district is None:
            continue
        rain_max = float(item.get("max", 0.0) or 0.0)
        rain_min = float(item.get("min", rain_max) if item.get("min") is not None else rain_max)
        rain_by_district[district.code] = (rain_max, rain_min)

    records: list[DistrictWeatherRecord] = []
    for district in topology.districts:
        rain_max, rain_min = rain_by_district.get(district.code, (0.0, 0.0))
        local_temp = temp_map.get(district.name_en.lower(), default_temp)
        tier = compute_weather_severity_tier(rain_max, warn.rainstorm_code, warn.tc_signal_code)
        if warn.thunderstorm_active and tier == 0:
            tier = 1
        records.append(
            DistrictWeatherRecord(
                snapshot_ts_hkt=snapshot_ts,
                district_code=district.code,
                district_name_en=district.name_en,
                rainfall_mm_hr=round(rain_max, 2),
                rainfall_min_mm_hr=round(rain_min, 2),
                temperature_c=round(local_temp, 1) if local_temp is not None else None,
                humidity_pct=round(default_humidity, 1) if default_humidity is not None else None,
                rainstorm_code=warn.rainstorm_code,
                tc_signal_code=warn.tc_signal_code,
                thunderstorm_active=warn.thunderstorm_active,
                weather_severity_tier=tier,
                data_source="live",
            )
        )
    return records


def fetch_hko_weather(
    topology: NetworkTopology,
    client: PoliteHttpClient,
    captured_at: datetime | None = None,
) -> tuple[list[DistrictWeatherRecord], WeatherWarningState]:
    """Fetch live HKO warnings summary and 18-district current weather/rainfall."""
    ts = captured_at or datetime.now(HKT)
    warn_resp = client.get(topology.api_endpoints["hko_warnsum_json"])
    warning_state = parse_hko_warnsum_json(warn_resp.text, ts)

    rhr_resp = client.get(topology.api_endpoints["hko_rhrread_json"])
    district_records = parse_hko_rhrread_json(rhr_resp.text, topology, warning_state, ts)
    return district_records, warning_state
