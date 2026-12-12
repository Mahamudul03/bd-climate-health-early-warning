"""Tests for zero-leakage feature engineering and LightGBM backtesting."""

from __future__ import annotations

import numpy as np
import pandas as pd

from bd_climate_health.features import FEATURE_COLUMNS, build_feature_frame
from bd_climate_health.models import predict_horizon_with_lightgbm, run_walkforward_backtest


def _synthetic_panel(n_days: int = 160) -> pd.DataFrame:
    rng = np.random.default_rng(7)
    dates = pd.date_range("2025-07-01", periods=n_days, freq="D")
    rows: list[dict[str, object]] = []
    for station_id, name, base_q, setting in (
        ("jamuna_bahadurabad", "Jamuna at Bahadurabad", 12000.0, "rural"),
        ("dhaka_buriganga", "Dhaka Metro Corridor", 25.0, "urban"),
    ):
        phase = np.linspace(0, 4 * np.pi, n_days)
        rain = np.clip(18.0 * np.maximum(0.0, np.sin(phase)) + rng.normal(4.0, 5.0, n_days), 0.0, None)
        q = base_q * (1.0 + 0.55 * np.sin(phase - 0.3) + 0.012 * pd.Series(rain).rolling(3, min_periods=1).sum().to_numpy())
        q = np.clip(q + rng.normal(0.0, base_q * 0.04, n_days), 1.0, None)
        for idx, dt in enumerate(dates):
            rows.append(
                {
                    "date": dt,
                    "station_id": station_id,
                    "station_name": name,
                    "division": "Dhaka",
                    "river_basin": "TestBasin",
                    "setting": setting,
                    "latitude": 24.0,
                    "longitude": 90.0,
                    "river_discharge": float(q[idx]),
                    "river_discharge_mean": float(q[idx] * 1.02),
                    "river_discharge_max": float(q[idx] * 1.05),
                    "precipitation_sum": float(rain[idx]),
                    "temperature_2m_max": float(31.0 + 2.0 * np.sin(phase[idx])),
                    "temperature_2m_min": float(24.0 + 1.5 * np.sin(phase[idx])),
                    "apparent_temperature_max": float(35.0 + 2.5 * np.sin(phase[idx])),
                    "relative_humidity_2m_mean": float(78.0 + 8.0 * np.sin(phase[idx])),
                    "pm2_5_mean": 45.0,
                    "is_forecast": idx >= n_days - 7,
                }
            )
    return pd.DataFrame(rows)


def test_build_feature_frame_is_strictly_causal_and_masks_forecast_targets() -> None:
    panel = _synthetic_panel(100)
    base = build_feature_frame(panel, horizon_days=3, include_targets=True)

    # Forecast rows must not become training ground truth targets for observed rows.
    obs_rows = base[~base["is_forecast"]]
    assert obs_rows.tail(3)["target_discharge_h3"].isna().all()

    # Mutating future dates (> day 60) must never change features on day <= 60.
    mutated_panel = panel.copy()
    cutoff = pd.Timestamp("2025-08-30")
    mask = mutated_panel["date"] > cutoff
    mutated_panel.loc[mask, "river_discharge"] *= 50.0
    mutated_panel.loc[mask, "precipitation_sum"] += 500.0
    altered = build_feature_frame(mutated_panel, horizon_days=3, include_targets=True)

    left = base[base["date"] <= cutoff][list(FEATURE_COLUMNS)].reset_index(drop=True)
    right = altered[altered["date"] <= cutoff][list(FEATURE_COLUMNS)].reset_index(drop=True)
    pd.testing.assert_frame_equal(left, right)


def test_walkforward_backtest_and_lightgbm_prediction_end_to_end() -> None:
    panel = _synthetic_panel(160)
    features = build_feature_frame(panel, horizon_days=3, include_targets=True)
    report = run_walkforward_backtest(features, horizon_days=3, n_folds=3)

    assert len(report["benchmarks"]) == 3
    names = {row["model_name"] for row in report["benchmarks"]}
    assert names == {"Persistence Baseline", "Statistical Ridge / Logistic", "Microsoft LightGBM"}
    lgbm_row = next(r for r in report["benchmarks"] if r["model_name"] == "Microsoft LightGBM")
    assert lgbm_row["nse_m3s"] > 0.5
    assert len(report["top_lightgbm_features"]) == 10

    preds = predict_horizon_with_lightgbm(features, horizon_days=3)
    assert len(preds) == 2
    assert (preds["lgbm_pred_discharge_h3_m3s"] > 0).all()
