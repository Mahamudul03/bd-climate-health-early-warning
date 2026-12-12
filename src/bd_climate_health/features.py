"""Leakage-free lagged hydro-meteorological feature engineering."""

from __future__ import annotations

import numpy as np
import pandas as pd

FEATURE_COLUMNS: tuple[str, ...] = (
    "station_idx",
    "latitude",
    "longitude",
    "is_urban",
    "day_of_year_sin",
    "day_of_year_cos",
    "discharge_log1p",
    "discharge_lag1_log1p",
    "discharge_lag3_log1p",
    "discharge_lag7_log1p",
    "discharge_diff1",
    "discharge_diff3",
    "discharge_roll7_mean_log1p",
    "discharge_roll14_mean_log1p",
    "discharge_roll30_mean_log1p",
    "discharge_ratio_roll30",
    "precipitation_sum",
    "precip_roll3",
    "precip_roll7",
    "precip_roll14",
    "precip_roll21",
    "temperature_2m_max",
    "temperature_2m_min",
    "apparent_temperature_max",
    "temp_range",
    "relative_humidity_2m_mean",
    "rh_roll7_mean",
    "rh_roll14_mean",
    "tmax_roll7_mean",
    "tmin_roll7_mean",
    "apparent_tmax_roll3_mean",
)


def build_feature_frame(
    panel: pd.DataFrame,
    *,
    horizon_days: int = 3,
    include_targets: bool = True,
) -> pd.DataFrame:
    """Construct purely causal lagged features sorted chronologically per station.

    Rolling windows and lags use only observations at or before time `t`. Future targets
    (`target_discharge_h{horizon_days}`) are shifted forward per station and strictly
    excluded from `FEATURE_COLUMNS`.
    """
    if panel.empty:
        return panel.copy()

    df = panel.copy()
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values(["station_id", "date"]).reset_index(drop=True)

    station_order = sorted(df["station_id"].unique())
    station_to_idx = {sid: idx for idx, sid in enumerate(station_order)}
    df["station_idx"] = df["station_id"].map(station_to_idx).astype(int)
    df["is_urban"] = (df["setting"] == "urban").astype(float)

    doy = df["date"].dt.day_of_year.astype(float)
    df["day_of_year_sin"] = np.sin(2.0 * np.pi * doy / 365.25)
    df["day_of_year_cos"] = np.cos(2.0 * np.pi * doy / 365.25)

    for col in (
        "river_discharge",
        "precipitation_sum",
        "temperature_2m_max",
        "temperature_2m_min",
        "apparent_temperature_max",
        "relative_humidity_2m_mean",
    ):
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df["discharge_clean"] = df["river_discharge"].clip(lower=0.0)
    df["discharge_log1p"] = np.log1p(df["discharge_clean"])
    df["temp_range"] = df["temperature_2m_max"] - df["temperature_2m_min"]

    grp = df.groupby("station_id", group_keys=False)

    df["discharge_lag1_log1p"] = grp["discharge_log1p"].shift(1)
    df["discharge_lag3_log1p"] = grp["discharge_log1p"].shift(3)
    df["discharge_lag7_log1p"] = grp["discharge_log1p"].shift(7)
    df["discharge_diff1"] = df["discharge_clean"] - grp["discharge_clean"].shift(1)
    df["discharge_diff3"] = df["discharge_clean"] - grp["discharge_clean"].shift(3)

    for window in (7, 14, 30):
        roll_q = grp["discharge_clean"].transform(
            lambda s, w=window: s.rolling(w, min_periods=1).mean()
        )
        df[f"discharge_roll{window}_mean_log1p"] = np.log1p(roll_q)
        if window == 30:
            df["discharge_ratio_roll30"] = df["discharge_clean"] / (roll_q + 1e-6)

    for window in (3, 7, 14, 21):
        df[f"precip_roll{window}"] = grp["precipitation_sum"].transform(
            lambda s, w=window: s.rolling(w, min_periods=1).sum()
        )

    df["rh_roll7_mean"] = grp["relative_humidity_2m_mean"].transform(
        lambda s: s.rolling(7, min_periods=1).mean()
    )
    df["rh_roll14_mean"] = grp["relative_humidity_2m_mean"].transform(
        lambda s: s.rolling(14, min_periods=1).mean()
    )
    df["tmax_roll7_mean"] = grp["temperature_2m_max"].transform(
        lambda s: s.rolling(7, min_periods=1).mean()
    )
    df["tmin_roll7_mean"] = grp["temperature_2m_min"].transform(
        lambda s: s.rolling(7, min_periods=1).mean()
    )
    df["apparent_tmax_roll3_mean"] = grp["apparent_temperature_max"].transform(
        lambda s: s.rolling(3, min_periods=1).mean()
    )

    if include_targets:
        target_col = f"target_discharge_h{horizon_days}"
        target_log_col = f"target_discharge_log1p_h{horizon_days}"
        future_discharge = grp["discharge_clean"].shift(-horizon_days)
        if "is_forecast" in df.columns:
            df["is_forecast"] = df["is_forecast"].astype(bool)
            target_is_forecast = (
                grp["is_forecast"].shift(-horizon_days).astype("boolean").fillna(True).to_numpy(dtype=bool)
            )
            future_discharge = future_discharge.where(~target_is_forecast)
        df[target_col] = future_discharge
        df[target_log_col] = np.log1p(df[target_col])

    return df
