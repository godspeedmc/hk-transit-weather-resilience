"""TreeSHAP explainability and upstream-to-downstream corridor spillover attribution."""

from __future__ import annotations

import json
import pickle
from pathlib import Path
from typing import Any

from hk_resilience.config import DEFAULT_PROJECT_ROOT
from hk_resilience.ml.features import (
    FEATURE_COLUMNS,
    FEATURE_LABELS,
    chronological_train_test_indices,
    prepare_feature_frame,
)


def generate_shap_explanations(
    project_root: Path = DEFAULT_PROJECT_ROOT,
    db_path: Path | None = None,
    models_dir: Path | None = None,
    max_samples: int = 800,
) -> dict[str, Any]:
    """Compute global TreeSHAP importances, corridor spillover matrix, and local waterfall samples."""
    try:
        import duckdb
        import numpy as np
        import pandas as pd
        import shap
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError(
            "SHAP explanation generation requires duckdb, numpy, pandas, and shap. "
            "Install via `pip install -e .`."
        ) from exc

    target_db = db_path or (project_root / "data" / "warehouse" / "hk_resilience.duckdb")
    out_dir = models_dir or (project_root / "models")
    model_path = out_dir / "recovery_model.pkl"
    if not model_path.exists():
        raise FileNotFoundError(f"Trained model not found at {model_path}. Run `hk-resilience train` first.")

    with model_path.open("rb") as handle:
        bundle = pickle.load(handle)
    model = bundle["model"]

    conn = duckdb.connect(str(target_db), read_only=True)
    try:
        df = conn.execute(
            """
            SELECT *
            FROM gold_ml_recovery_features
            WHERE is_censored = FALSE
            ORDER BY time_bucket_15m, link_id
            """
        ).df()
    finally:
        conn.close()

    split_idx, _ = chronological_train_test_indices(len(df), test_fraction=0.20)
    holdout_df = df.iloc[split_idx:].reset_index(drop=True)
    if len(holdout_df) > max_samples:
        holdout_df = holdout_df.iloc[-max_samples:].reset_index(drop=True)

    X_eval, _ = prepare_feature_frame(holdout_df)
    explainer = shap.TreeExplainer(model)
    shap_values = np.asarray(explainer.shap_values(X_eval))
    expected_value = float(np.asarray(explainer.expected_value).reshape(-1)[0])

    # 1) Global feature importance + directional sign
    global_rows: list[dict[str, Any]] = []
    for idx, col in enumerate(FEATURE_COLUMNS):
        vals = shap_values[:, idx]
        feat_vals = X_eval[col].to_numpy()
        corr = float(np.corrcoef(feat_vals, vals)[0, 1]) if np.std(feat_vals) > 1e-9 and np.std(vals) > 1e-9 else 0.0
        global_rows.append(
            {
                "feature": col,
                "label": FEATURE_LABELS.get(col, col),
                "mean_abs_shap_min": round(float(np.mean(np.abs(vals))), 3),
                "mean_shap_min": round(float(np.mean(vals)), 3),
                "direction_corr": round(corr, 3),
            }
        )
    global_rows.sort(key=lambda r: r["mean_abs_shap_min"], reverse=True)
    pd.DataFrame(global_rows).to_parquet(out_dir / "shap_global.parquet", index=False)

    # 2) Corridor Cascading Spillover Matrix: upstream driver -> downstream link added recovery mins
    upstream_indices = [
        FEATURE_COLUMNS.index("upstream_disruption_lag_15m"),
        FEATURE_COLUMNS.index("upstream_disruption_lag_30m"),
        FEATURE_COLUMNS.index("upstream_max_disruption_lag_15m"),
        FEATURE_COLUMNS.index("upstream_speed_drop_pct"),
    ]
    rain_indices = [
        FEATURE_COLUMNS.index("rainfall_mm_hr"),
        FEATURE_COLUMNS.index("rainfall_1h_avg_mm_hr"),
        FEATURE_COLUMNS.index("citywide_max_rainfall_mm_hr"),
        FEATURE_COLUMNS.index("weather_severity_tier"),
    ]

    holdout_df["upstream_shap_min"] = shap_values[:, upstream_indices].sum(axis=1)
    holdout_df["rain_shap_min"] = shap_values[:, rain_indices].sum(axis=1)

    spillover_df = (
        holdout_df[holdout_df["primary_upstream_driver"] != "NONE"]
        .groupby(["primary_upstream_driver", "link_id", "corridor_name", "district_code"], as_index=False)
        .agg(
            event_count=("target_recovery_time_min", "count"),
            avg_recovery_min=("target_recovery_time_min", "mean"),
            avg_upstream_shap_min=("upstream_shap_min", "mean"),
            p90_upstream_shap_min=("upstream_shap_min", lambda s: float(np.percentile(s, 90))),
            avg_rain_shap_min=("rain_shap_min", "mean"),
        )
        .sort_values("avg_upstream_shap_min", ascending=False)
    )
    spillover_df.to_parquet(out_dir / "corridor_spillover_matrix.parquet", index=False)

    # 3) Local SHAP waterfall snapshots for marquee HK corridors
    showcase_links = ["CHT_SB", "EHC_SB", "LION_ROCK_SB", "KWUN_TONG_BYP_EB", "CONNAUGHT_RD_EB", "TOLO_ST_SB"]
    waterfalls: list[dict[str, Any]] = []
    for link in showcase_links:
        sub = holdout_df[holdout_df["link_id"] == link]
        if sub.empty:
            continue
        row_idx = int(sub["target_recovery_time_min"].idxmax())
        row = holdout_df.iloc[row_idx]
        contribs: list[dict[str, Any]] = [
            {
                "feature": col,
                "label": FEATURE_LABELS.get(col, col),
                "feature_value": round(float(X_eval.iloc[row_idx][col]), 3),
                "shap_min": round(float(shap_values[row_idx, i]), 2),
            }
            for i, col in enumerate(FEATURE_COLUMNS)
        ]
        contribs.sort(key=lambda c: abs(float(c["shap_min"])), reverse=True)
        waterfalls.append(
            {
                "link_id": str(row["link_id"]),
                "corridor_name": str(row["corridor_name"]),
                "district_code": str(row["district_code"]),
                "timestamp_hkt": str(row["time_bucket_15m"]),
                "rainstorm_code": str(row["rainstorm_code"]),
                "rainfall_mm_hr": round(float(row["rainfall_mm_hr"]), 1),
                "primary_upstream_driver": str(row["primary_upstream_driver"]),
                "base_value_min": round(expected_value, 2),
                "predicted_recovery_min": round(float(expected_value + shap_values[row_idx].sum()), 1),
                "actual_recovery_min": round(float(row["target_recovery_time_min"]), 1),
                "top_drivers": contribs[:8],
            }
        )

    payload = {
        "model_name": bundle["model_name"],
        "expected_value_min": round(expected_value, 2),
        "global_importance": global_rows,
        "spillover_edges": spillover_df.head(20).to_dict(orient="records"),
        "waterfalls": waterfalls,
    }
    (out_dir / "shap_summary.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload
