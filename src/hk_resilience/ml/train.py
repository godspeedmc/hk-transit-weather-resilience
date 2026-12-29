"""Train & benchmark LightGBM vs XGBoost bottleneck recovery-time regressors with Time-Series CV."""

from __future__ import annotations

import json
import pickle
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from hk_resilience.config import DEFAULT_PROJECT_ROOT
from hk_resilience.ml.features import (
    FEATURE_COLUMNS,
    FEATURE_LABELS,
    chronological_train_test_indices,
    prepare_feature_frame,
)


@dataclass(frozen=True)
class ModelMetrics:
    model_name: str
    cv_mae: float
    cv_rmse: float
    holdout_mae: float
    holdout_rmse: float
    holdout_r2: float
    sla_underestimation_rate: float


def compute_sla_underestimation_rate(y_true: Any, y_pred: Any, tolerance_min: float = 15.0) -> float:
    """Fraction of bottleneck events where predicted recovery underestimates actual by > tolerance_min."""
    errors = [float(actual) - float(pred) for actual, pred in zip(y_true, y_pred, strict=False)]
    if not errors:
        return 0.0
    underestimated = sum(1 for err in errors if err > tolerance_min)
    return round(underestimated / len(errors), 4)


def train_and_benchmark_models(
    project_root: Path = DEFAULT_PROJECT_ROOT,
    db_path: Path | None = None,
    models_dir: Path | None = None,
) -> dict[str, Any]:
    """Load Gold ML features from DuckDB, run 5-fold TimeSeriesSplit CV, and persist winning model."""
    try:
        import duckdb
        import lightgbm as lgb
        import numpy as np
        import xgboost as xgb
        from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
        from sklearn.model_selection import TimeSeriesSplit
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError(
            "ML training requires duckdb, numpy, pandas, scikit-learn, lightgbm, and xgboost. "
            "Install via `pip install -e .`."
        ) from exc

    target_db = db_path or (project_root / "data" / "warehouse" / "hk_resilience.duckdb")
    out_dir = models_dir or (project_root / "models")
    out_dir.mkdir(parents=True, exist_ok=True)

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

    if len(df) < 50:
        raise ValueError(f"Insufficient non-censored bottleneck events ({len(df)}) for model training.")

    X, y = prepare_feature_frame(df)
    split_idx, _ = chronological_train_test_indices(len(df), test_fraction=0.20)
    X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
    y_train, y_test = y.iloc[:split_idx], y.iloc[split_idx:]
    df_train, df_test = df.iloc[:split_idx], df.iloc[split_idx:]

    # 1) Naive Baseline: Corridor x Hour median recovery time from training set
    group_medians = (
        df_train.groupby(["link_id", "hour_of_day"])["target_recovery_time_min"].median().to_dict()
    )
    global_median = float(y_train.median())
    naive_preds = np.array(
        [
            group_medians.get((row.link_id, row.hour_of_day), global_median)
            for row in df_test.itertuples(index=False)
        ]
    )
    naive_metrics = ModelMetrics(
        model_name="naive_corridor_hour_median",
        cv_mae=round(float(mean_absolute_error(y_test, naive_preds)), 3),
        cv_rmse=round(float(root_mean_squared_error(y_test, naive_preds)), 3),
        holdout_mae=round(float(mean_absolute_error(y_test, naive_preds)), 3),
        holdout_rmse=round(float(root_mean_squared_error(y_test, naive_preds)), 3),
        holdout_r2=round(float(r2_score(y_test, naive_preds)), 4),
        sla_underestimation_rate=compute_sla_underestimation_rate(y_test, naive_preds),
    )

    # 2) Candidate GBDT Models
    candidates: dict[str, Any] = {
        "lightgbm": lgb.LGBMRegressor(
            n_estimators=320,
            learning_rate=0.045,
            num_leaves=31,
            subsample_for_bin=50000,
            colsample_bytree=0.85,
            subsample=0.85,
            min_child_samples=15,
            random_state=42,
            verbose=-1,
        ),
        "xgboost": xgb.XGBRegressor(
            n_estimators=320,
            learning_rate=0.045,
            max_depth=6,
            subsample=0.85,
            colsample_bytree=0.85,
            reg_lambda=1.5,
            random_state=42,
            n_jobs=-1,
        ),
    }

    tscv = TimeSeriesSplit(n_splits=5)
    benchmarks: list[ModelMetrics] = [naive_metrics]
    fitted_models: dict[str, Any] = {}

    for name, model in candidates.items():
        fold_maes: list[float] = []
        fold_rmses: list[float] = []
        for tr_idx, va_idx in tscv.split(X_train):
            model.fit(X_train.iloc[tr_idx], y_train.iloc[tr_idx])
            va_pred = np.clip(model.predict(X_train.iloc[va_idx]), 15.0, 240.0)
            fold_maes.append(float(mean_absolute_error(y_train.iloc[va_idx], va_pred)))
            fold_rmses.append(float(root_mean_squared_error(y_train.iloc[va_idx], va_pred)))

        model.fit(X_train, y_train)
        test_pred = np.clip(model.predict(X_test), 15.0, 240.0)
        fitted_models[name] = model
        benchmarks.append(
            ModelMetrics(
                model_name=name,
                cv_mae=round(float(np.mean(fold_maes)), 3),
                cv_rmse=round(float(np.mean(fold_rmses)), 3),
                holdout_mae=round(float(mean_absolute_error(y_test, test_pred)), 3),
                holdout_rmse=round(float(root_mean_squared_error(y_test, test_pred)), 3),
                holdout_r2=round(float(r2_score(y_test, test_pred)), 4),
                sla_underestimation_rate=compute_sla_underestimation_rate(y_test, test_pred),
            )
        )

    gbdt_results = [m for m in benchmarks if m.model_name in fitted_models]
    winner_metrics = min(gbdt_results, key=lambda m: m.holdout_rmse)
    winner_model = fitted_models[winner_metrics.model_name]

    with (out_dir / "recovery_model.pkl").open("wb") as handle:
        pickle.dump(
            {
                "model_name": winner_metrics.model_name,
                "model": winner_model,
                "feature_columns": list(FEATURE_COLUMNS),
                "feature_labels": FEATURE_LABELS,
            },
            handle,
        )

    summary = {
        "winner_model": winner_metrics.model_name,
        "train_rows": int(len(X_train)),
        "holdout_rows": int(len(X_test)),
        "benchmarks": [asdict(m) for m in benchmarks],
    }
    (out_dir / "benchmark_metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary
