"""Chronological walk-forward forecasting comparing Persistence, Ridge, and LightGBM."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier, LGBMRegressor
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from bd_climate_health.features import FEATURE_COLUMNS


@dataclass(frozen=True)
class ModelBenchmarkRow:
    """Out-of-time evaluation summary for one model family across walk-forward folds."""

    model_name: str
    horizon_days: int
    n_test_rows: int
    mae_m3s: float
    rmse_m3s: float
    log_rmse: float
    r2_m3s: float
    nse_m3s: float
    high_flow_roc_auc: float | None
    high_flow_pr_auc: float | None
    high_flow_brier: float | None


def compute_nse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Compute Nash-Sutcliffe Efficiency (hydrological skill vs observed mean)."""
    denom = float(np.sum((y_true - np.mean(y_true)) ** 2))
    if denom < 1e-12:
        return 0.0
    num = float(np.sum((y_true - y_pred) ** 2))
    return 1.0 - (num / denom)


def _chronological_fold_cutoffs(
    dates: pd.Series,
    *,
    n_folds: int,
    min_train_fraction: float = 0.55,
) -> list[tuple[pd.Timestamp, pd.Timestamp]]:
    unique_dates = pd.Series(sorted(pd.to_datetime(dates).unique()))
    n_dates = len(unique_dates)
    if n_dates < 40:
        raise ValueError(
            f"Need at least 40 unique historical days for chronological backtest, got {n_dates}"
        )
    start_idx = max(20, int(n_dates * min_train_fraction))
    remaining = n_dates - start_idx
    step = max(1, remaining // n_folds)

    folds: list[tuple[pd.Timestamp, pd.Timestamp]] = []
    for i in range(n_folds):
        train_end_idx = start_idx + i * step
        test_end_idx = (
            n_dates - 1 if i == n_folds - 1 else min(n_dates - 1, train_end_idx + step - 1)
        )
        if train_end_idx >= n_dates - 1:
            break
        folds.append((unique_dates.iloc[train_end_idx], unique_dates.iloc[test_end_idx]))
    return folds


def _linear_preprocessor() -> ColumnTransformer:
    numeric_cols = [col for col in FEATURE_COLUMNS if col != "station_idx"]
    return ColumnTransformer(
        transformers=[
            (
                "station",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                ["station_idx"],
            ),
            (
                "num",
                make_pipeline(SimpleImputer(strategy="median"), StandardScaler()),
                numeric_cols,
            ),
        ]
    )


def _make_ridge_regressor() -> Pipeline:
    return make_pipeline(_linear_preprocessor(), Ridge(alpha=1.0))


def _make_logistic_classifier() -> Pipeline:
    return make_pipeline(
        _linear_preprocessor(),
        LogisticRegression(max_iter=500, class_weight="balanced"),
    )


def _make_lgbm_regressor(random_state: int = 42) -> LGBMRegressor:
    return LGBMRegressor(
        n_estimators=250,
        learning_rate=0.05,
        num_leaves=31,
        subsample_for_bin=50000,
        colsample_bytree=0.85,
        subsample=0.85,
        random_state=random_state,
        verbosity=-1,
        n_jobs=1,
    )


def _make_lgbm_classifier(random_state: int = 42) -> LGBMClassifier:
    return LGBMClassifier(
        n_estimators=220,
        learning_rate=0.05,
        num_leaves=31,
        class_weight="balanced",
        colsample_bytree=0.85,
        subsample=0.85,
        random_state=random_state,
        verbosity=-1,
        n_jobs=1,
    )


def run_walkforward_backtest(
    feature_df: pd.DataFrame,
    *,
    horizon_days: int = 3,
    n_folds: int = 3,
    high_flow_quantile: float = 0.90,
    random_state: int = 42,
) -> dict[str, Any]:
    """Run leakage-free expanding chronological walk-forward evaluation.

    High-flow thresholds (`Q_{0.90}`) are estimated strictly inside each training fold per
    station so future extreme peaks never leak threshold labels backward in time.
    """
    target_col = f"target_discharge_h{horizon_days}"
    target_log_col = f"target_discharge_log1p_h{horizon_days}"

    labeled = feature_df[
        (~feature_df["is_forecast"]) & feature_df[target_col].notna()
    ].copy()
    if labeled.empty:
        raise ValueError("No labeled historical rows available for training.")

    labeled = labeled.sort_values(["date", "station_id"]).reset_index(drop=True)
    folds = _chronological_fold_cutoffs(labeled["date"], n_folds=n_folds)
    feature_cols = list(FEATURE_COLUMNS)

    oof_predictions: dict[str, list[pd.DataFrame]] = {
        "Persistence Baseline": [],
        "Statistical Ridge / Logistic": [],
        "Microsoft LightGBM": [],
    }
    latest_feature_importances: list[dict[str, float]] = []
    executed_folds = 0

    for train_cutoff, test_end in folds:
        # Leave a strict `horizon_days` embargo gap so `t + horizon` in train precedes test_start.
        embargo_cutoff = train_cutoff - pd.Timedelta(days=horizon_days)
        train_df = labeled[labeled["date"] <= embargo_cutoff].copy()
        test_df = labeled[
            (labeled["date"] > train_cutoff) & (labeled["date"] <= test_end)
        ].copy()
        if train_df.empty or test_df.empty:
            continue
        executed_folds += 1

        # Estimate high-flow thresholds strictly from training data per station.
        q_thresh = (
            train_df.groupby("station_id")["discharge_clean"]
            .quantile(high_flow_quantile)
            .to_dict()
        )
        y_train_high = (
            train_df[target_col] >= train_df["station_id"].map(q_thresh)
        ).astype(int)
        y_test_high = (
            test_df[target_col] >= test_df["station_id"].map(q_thresh)
        ).astype(int)

        X_train = train_df[feature_cols]
        y_train_log = train_df[target_log_col].to_numpy(dtype=float)
        X_test = test_df[feature_cols]
        y_test_m3s = test_df[target_col].to_numpy(dtype=float)
        y_test_log = test_df[target_log_col].to_numpy(dtype=float)

        # 1. Persistence Baseline
        pers_m3s = test_df["discharge_clean"].to_numpy(dtype=float)
        pers_log = test_df["discharge_log1p"].to_numpy(dtype=float)
        pers_prob = (
            pers_m3s >= test_df["station_id"].map(q_thresh).to_numpy(dtype=float)
        ).astype(float)
        oof_predictions["Persistence Baseline"].append(
            pd.DataFrame(
                {
                    "y_true_m3s": y_test_m3s,
                    "y_true_log": y_test_log,
                    "y_true_high": y_test_high.to_numpy(dtype=int),
                    "y_pred_m3s": pers_m3s,
                    "y_pred_log": pers_log,
                    "y_prob_high": pers_prob,
                }
            )
        )

        # 2. Statistical Ridge + Logistic Regression
        ridge = _make_ridge_regressor()
        ridge.fit(X_train, y_train_log)
        ridge_log = ridge.predict(X_test)
        ridge_m3s = np.clip(np.expm1(ridge_log), 0.0, None)
        if y_train_high.nunique() > 1:
            logit = _make_logistic_classifier()
            logit.fit(X_train, y_train_high)
            logit_prob = logit.predict_proba(X_test)[:, 1]
        else:
            logit_prob = np.zeros(len(test_df), dtype=float)
        oof_predictions["Statistical Ridge / Logistic"].append(
            pd.DataFrame(
                {
                    "y_true_m3s": y_test_m3s,
                    "y_true_log": y_test_log,
                    "y_true_high": y_test_high.to_numpy(dtype=int),
                    "y_pred_m3s": ridge_m3s,
                    "y_pred_log": ridge_log,
                    "y_prob_high": logit_prob,
                }
            )
        )

        # 3. Microsoft LightGBM Regressor + Classifier
        lgbm_reg = _make_lgbm_regressor(random_state=random_state)
        lgbm_reg.fit(X_train, y_train_log, categorical_feature=["station_idx"])
        lgbm_log = lgbm_reg.predict(X_test)
        lgbm_m3s = np.clip(np.expm1(lgbm_log), 0.0, None)
        if y_train_high.nunique() > 1:
            lgbm_clf = _make_lgbm_classifier(random_state=random_state)
            lgbm_clf.fit(X_train, y_train_high, categorical_feature=["station_idx"])
            lgbm_prob = lgbm_clf.predict_proba(X_test)[:, 1]
        else:
            lgbm_prob = np.zeros(len(test_df), dtype=float)

        oof_predictions["Microsoft LightGBM"].append(
            pd.DataFrame(
                {
                    "y_true_m3s": y_test_m3s,
                    "y_true_log": y_test_log,
                    "y_true_high": y_test_high.to_numpy(dtype=int),
                    "y_pred_m3s": lgbm_m3s,
                    "y_pred_log": lgbm_log,
                    "y_prob_high": lgbm_prob,
                }
            )
        )
        latest_feature_importances = sorted(
            [
                {"feature": feat, "importance": float(imp)}
                for feat, imp in zip(feature_cols, lgbm_reg.feature_importances_, strict=True)
            ],
            key=lambda x: x["importance"],
            reverse=True,
        )

    benchmarks: list[dict[str, Any]] = []
    for name, parts in oof_predictions.items():
        if not parts:
            continue
        df_oof = pd.concat(parts, ignore_index=True)
        yt = df_oof["y_true_m3s"].to_numpy(dtype=float)
        yp = df_oof["y_pred_m3s"].to_numpy(dtype=float)
        yt_log = df_oof["y_true_log"].to_numpy(dtype=float)
        yp_log = df_oof["y_pred_log"].to_numpy(dtype=float)
        yh = df_oof["y_true_high"].to_numpy(dtype=int)
        yprob = df_oof["y_prob_high"].to_numpy(dtype=float)

        roc_auc: float | None = None
        pr_auc: float | None = None
        brier: float | None = None
        if len(np.unique(yh)) > 1:
            roc_auc = round(float(roc_auc_score(yh, yprob)), 4)
            pr_auc = round(float(average_precision_score(yh, yprob)), 4)
            brier = round(float(brier_score_loss(yh, np.clip(yprob, 0.0, 1.0))), 4)

        row = ModelBenchmarkRow(
            model_name=name,
            horizon_days=horizon_days,
            n_test_rows=len(df_oof),
            mae_m3s=round(float(mean_absolute_error(yt, yp)), 2),
            rmse_m3s=round(float(np.sqrt(mean_squared_error(yt, yp))), 2),
            log_rmse=round(float(np.sqrt(mean_squared_error(yt_log, yp_log))), 4),
            r2_m3s=round(float(r2_score(yt, yp)), 4),
            nse_m3s=round(compute_nse(yt, yp), 4),
            high_flow_roc_auc=roc_auc,
            high_flow_pr_auc=pr_auc,
            high_flow_brier=brier,
        )
        benchmarks.append(asdict(row))

    return {
        "horizon_days": horizon_days,
        "n_folds_executed": executed_folds,
        "n_labeled_rows": len(labeled),
        "high_flow_quantile": high_flow_quantile,
        "benchmarks": benchmarks,
        "top_lightgbm_features": latest_feature_importances[:10],
    }


def predict_horizon_with_lightgbm(
    feature_df: pd.DataFrame,
    *,
    horizon_days: int = 3,
    high_flow_quantile: float = 0.90,
    random_state: int = 42,
) -> pd.DataFrame:
    """Fit Microsoft LightGBM on all observed history and predict `t + horizon_days`."""
    target_col = f"target_discharge_h{horizon_days}"
    target_log_col = f"target_discharge_log1p_h{horizon_days}"
    feature_cols = list(FEATURE_COLUMNS)

    observed = feature_df[
        (~feature_df["is_forecast"]) & feature_df["river_discharge"].notna()
    ].copy()
    train_df = observed[observed[target_col].notna()].copy()
    if train_df.empty:
        raise ValueError("Insufficient historical observations to train forecast model.")

    q_thresh = (
        train_df.groupby("station_id")["discharge_clean"]
        .quantile(high_flow_quantile)
        .to_dict()
    )
    y_train_high = (
        train_df[target_col] >= train_df["station_id"].map(q_thresh)
    ).astype(int)

    reg = _make_lgbm_regressor(random_state=random_state)
    reg.fit(
        train_df[feature_cols],
        train_df[target_log_col].to_numpy(dtype=float),
        categorical_feature=["station_idx"],
    )

    clf = None
    if y_train_high.nunique() > 1:
        clf = _make_lgbm_classifier(random_state=random_state)
        clf.fit(train_df[feature_cols], y_train_high, categorical_feature=["station_idx"])

    latest_rows = observed.sort_values("date").groupby("station_id", as_index=False).tail(1).copy()
    pred_log = reg.predict(latest_rows[feature_cols])
    latest_rows[f"lgbm_pred_discharge_h{horizon_days}_m3s"] = np.round(
        np.clip(np.expm1(pred_log), 0.0, None), 2
    )
    if clf is not None:
        latest_rows[f"lgbm_high_flow_prob_h{horizon_days}"] = np.round(
            clf.predict_proba(latest_rows[feature_cols])[:, 1], 4
        )
    else:
        latest_rows[f"lgbm_high_flow_prob_h{horizon_days}"] = 0.0

    latest_rows["target_date"] = latest_rows["date"] + pd.Timedelta(days=horizon_days)
    cols = [
        "station_id",
        "station_name",
        "date",
        "target_date",
        "river_discharge",
        f"lgbm_pred_discharge_h{horizon_days}_m3s",
        f"lgbm_high_flow_prob_h{horizon_days}",
    ]
    return latest_rows[cols].reset_index(drop=True)
