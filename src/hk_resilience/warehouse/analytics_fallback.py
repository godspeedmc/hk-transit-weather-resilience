"""Pure-Python analytical parity engine for Disruption Ratio & Recovery Event calculations.

Mirrors the exact SQL window definitions in `sql/gold/03_gold_baselines_resilience.sql`
and `sql/gold/04_gold_recovery_events.sql`, enabling fast unit testing and offline preview
verification even when DuckDB is not installed.
"""

from __future__ import annotations

import statistics
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

from hk_resilience.ingest.td_traffic import TrafficSnapshotRecord

HKT = timezone(timedelta(hours=8))


@dataclass(frozen=True)
class RecoveryEventSample:
    snapshot_ts_hkt: str
    link_id: str
    district_code: str
    disruption_ratio: float
    recovery_time_min: float
    is_censored: bool


def compute_disruption_ratio(current_travel_time_sec: float, baseline_median_sec: float) -> float:
    """Exact Resilience Disruption Ratio = (Current TT - Historical Median TT) / Historical Median TT."""
    if baseline_median_sec <= 0:
        raise ValueError("baseline_median_sec must be strictly positive")
    return round((current_travel_time_sec - baseline_median_sec) / baseline_median_sec, 4)


def compute_recovery_events_python(
    records: list[TrafficSnapshotRecord],
    disruption_threshold: float = 0.25,
    recovery_threshold: float = 0.10,
    interval_minutes: int = 15,
) -> list[RecoveryEventSample]:
    """Reference implementation of SQL bottleneck recovery detection for contract testing."""
    parsed: list[tuple[datetime, TrafficSnapshotRecord]] = []
    for rec in records:
        if not rec.is_valid:
            continue
        dt = datetime.fromisoformat(rec.snapshot_ts_hkt).astimezone(HKT)
        parsed.append((dt, rec))

    # 1) Historical diurnal medians per (link_id, is_weekend, hour_of_day)
    buckets: dict[tuple[str, bool, int], list[float]] = defaultdict(list)
    for dt, rec in parsed:
        buckets[(rec.link_id, dt.weekday() >= 5, dt.hour)].append(rec.travel_time_sec)
    medians = {k: statistics.median(v) for k, v in buckets.items()}

    # 2) Group by (link_id, service_date) in chronological order
    series: dict[tuple[str, str], list[tuple[datetime, TrafficSnapshotRecord, float]]] = defaultdict(list)
    for dt, rec in parsed:
        base_med = medians[(rec.link_id, dt.weekday() >= 5, dt.hour)]
        ratio = compute_disruption_ratio(rec.travel_time_sec, base_med)
        series[(rec.link_id, dt.date().isoformat())].append((dt, rec, ratio))

    events: list[RecoveryEventSample] = []
    for (_, _), rows in series.items():
        rows.sort(key=lambda x: x[0])
        n = len(rows)
        recovered_anchor = [False] * n
        for i in range(n - 2):
            if rows[i + 1][2] < recovery_threshold and rows[i + 2][2] < recovery_threshold:
                recovered_anchor[i] = True

        for i, (dt, rec, ratio) in enumerate(rows):
            is_disrupted = ratio >= disruption_threshold or rec.saturation_level == "BAD"
            if not is_disrupted:
                continue
            next_rec_dt: datetime | None = None
            for j in range(i + 1, n):
                if recovered_anchor[j]:
                    next_rec_dt = rows[j][0]
                    break
            if next_rec_dt is not None:
                rec_min = max(float(interval_minutes), (next_rec_dt - dt).total_seconds() / 60.0)
                censored = False
            else:
                end_of_day = dt.replace(hour=22, minute=0, second=0, microsecond=0)
                rec_min = max(float(interval_minutes), (end_of_day - dt).total_seconds() / 60.0 + interval_minutes)
                censored = True
            events.append(
                RecoveryEventSample(
                    snapshot_ts_hkt=rec.snapshot_ts_hkt,
                    link_id=rec.link_id,
                    district_code=rec.district_code,
                    disruption_ratio=ratio,
                    recovery_time_min=min(240.0, round(rec_min, 1)),
                    is_censored=censored,
                )
            )
    return events
