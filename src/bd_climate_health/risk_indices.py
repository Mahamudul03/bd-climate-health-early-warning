"""Statistical anomaly detection and multi-hazard climate-health risk scoring."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import pandas as pd

from bd_climate_health.clients.health_baselines import HealthBaselineSnapshot

WHO_24H_PM25_GUIDELINE = 15.0  # ug/m^3 (WHO 2021 Global Air Quality Guideline)


def assign_risk_tier(score: float) -> str:
    """Map [0, 100] hazard score to an actionable early-warning tier."""
    if score >= 75.0:
        return "CRITICAL"
    if score >= 55.0:
        return "HIGH"
    if score >= 30.0:
        return "MODERATE"
    return "LOW"


def _robust_mad_zscore(value: float, series: pd.Series) -> float:
    clean = pd.to_numeric(series, errors="coerce").dropna().to_numpy(dtype=float)
    if clean.size < 10 or np.isnan(value):
        return 0.0
    median = float(np.median(clean))
    mad = float(np.median(np.abs(clean - median)))
    scale = 1.4826 * mad
    if scale < 1e-6:
        std = float(np.std(clean))
        return 0.0 if std < 1e-6 else (value - float(np.mean(clean))) / std
    return (value - median) / scale


def _empirical_percentile(value: float, series: pd.Series) -> float:
    clean = pd.to_numeric(series, errors="coerce").dropna().to_numpy(dtype=float)
    if clean.size == 0 or np.isnan(value):
        return 50.0
    return float(np.mean(clean <= value) * 100.0)


def compute_flood_hazard_score(
    discharge_val: float,
    discharge_hist: pd.Series,
    discharge_diff3: float = 0.0,
) -> tuple[float, float, float]:
    """Return (flood_score_0_100, historical_percentile_0_100, mad_zscore)."""
    pct = _empirical_percentile(discharge_val, discharge_hist)
    z = _robust_mad_zscore(discharge_val, discharge_hist)
    # Combine percentile exceedance with extreme-tail MAD z-score and rising trend.
    z_component = float(np.clip((z / 4.0) * 100.0, 0.0, 100.0))
    rising_bonus = 10.0 if discharge_diff3 > 0 and pct >= 70.0 else 0.0
    score = float(np.clip(0.55 * pct + 0.45 * z_component + rising_bonus, 0.0, 100.0))
    return round(score, 2), round(pct, 1), round(z, 2)


def compute_dengue_climate_suitability(
    tmax_c: float,
    tmin_c: float,
    rh_pct: float,
    precip_21d_mm: float,
) -> float:
    """Compute a 0..100 climate-suitability proxy for Aedes vector proliferation.

    This is strictly a hydro-meteorological suitability index (warmth + humidity +
    moderated rainfall accumulation), NOT an epidemiological case-count prediction.
    """
    if any(np.isnan(v) for v in (tmax_c, tmin_c, rh_pct, precip_21d_mm)):
        return 0.0
    tmean = 0.5 * (tmax_c + tmin_c)
    # Thermal suitability peaks around 27.5 C and tapers below 16 C or above 37 C.
    thermal = float(np.exp(-0.5 * ((tmean - 27.5) / 5.5) ** 2))
    if tmean < 16.0 or tmean > 38.0:
        thermal *= 0.25

    humidity = float(np.clip((rh_pct - 45.0) / 40.0, 0.0, 1.0))

    # Stagnant breeding peaks with moderate 21-day rainfall; heavy runoff can wash out larvae.
    if precip_21d_mm <= 0.0:
        rain = 0.05
    elif precip_21d_mm <= 160.0:
        rain = 0.05 + 0.95 * (precip_21d_mm / 160.0)
    else:
        rain = max(0.55, 1.0 - (precip_21d_mm - 160.0) / 500.0)

    score = 100.0 * (0.40 * thermal + 0.35 * humidity + 0.25 * rain)
    return round(float(np.clip(score, 0.0, 100.0)), 2)


def compute_waterborne_wash_hazard(
    flood_percentile: float,
    precip_7d_mm: float,
    wash_vulnerability: float,
) -> float:
    """Combine flood/runoff exposure with World Bank/WHO WASH deficit weight."""
    flood_trigger = float(np.clip((flood_percentile - 45.0) / 55.0, 0.0, 1.0))
    runoff_trigger = float(np.clip(precip_7d_mm / 120.0, 0.0, 1.0))
    climate_exposure = 0.60 * flood_trigger + 0.40 * runoff_trigger
    vuln_weight = 0.55 + 0.45 * float(np.clip(wash_vulnerability, 0.0, 1.0))
    return round(float(np.clip(climate_exposure * vuln_weight * 100.0, 0.0, 100.0)), 2)


def compute_heat_air_hazard(
    apparent_tmax_c: float,
    pm25_ug_m3: float,
) -> float:
    """Compute thermal heat-stress and PM2.5 respiratory hazard index (0..100)."""
    heat = 0.0 if np.isnan(apparent_tmax_c) else float(
        np.clip((apparent_tmax_c - 30.0) / 14.0, 0.0, 1.0)
    )
    if np.isnan(pm25_ug_m3):
        air = 0.0
    else:
        # Compare against WHO 24-hour guideline (15 ug/m^3); >120 ug/m^3 reaches max severe risk.
        air = float(np.clip((pm25_ug_m3 - WHO_24H_PM25_GUIDELINE) / 105.0, 0.0, 1.0))
    # Peak hazard dominates when either extreme heat or severe PM2.5 pollution strikes.
    combined = 0.70 * max(heat, air) + 0.30 * 0.5 * (heat + air)
    return round(float(np.clip(combined * 100.0, 0.0, 100.0)), 2)


@dataclass(frozen=True)
class StationAdvisory:
    """7-day early-warning summary for a single Bangladesh monitoring corridor."""

    station_id: str
    station_name: str
    division: str
    river_basin: str
    setting: str
    window_start: str
    window_end: str
    latest_observed_discharge_m3s: float
    forecast_peak_discharge_m3s: float
    historical_p90_discharge_m3s: float
    discharge_percentile: float
    discharge_mad_zscore: float
    forecast_precip_7d_mm: float
    forecast_apparent_tmax_c: float
    forecast_pm25_max_ug_m3: float
    wash_vulnerability_index: float
    flood_score: float
    dengue_suitability_score: float
    waterborne_wash_score: float
    heat_air_score: float
    composite_risk_score: float
    risk_tier: str
    primary_driver: str
    advisory_note: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def assess_station_risks(
    feature_df: pd.DataFrame,
    baselines: HealthBaselineSnapshot,
) -> list[StationAdvisory]:
    """Evaluate 7-day forecast hazards against multi-year empirical station baselines."""
    if feature_df.empty:
        return []

    advisories: list[StationAdvisory] = []
    for station_id, sdf in feature_df.groupby("station_id", sort=False):
        sdf = sdf.sort_values("date")
        hist = sdf[~sdf["is_forecast"]]
        fcst = sdf[sdf["is_forecast"]]
        if fcst.empty:
            fcst = sdf.tail(7)
        if hist.empty:
            hist = sdf

        discharge_hist = pd.to_numeric(hist["river_discharge"], errors="coerce").dropna()
        p90_thresh = float(np.quantile(discharge_hist, 0.90)) if not discharge_hist.empty else 0.0
        latest_obs_q = (
            float(discharge_hist.iloc[-1]) if not discharge_hist.empty else 0.0
        )

        # Compare expected ensemble discharge (`river_discharge_mean` / median) apples-to-apples
        # against the historical `river_discharge` distribution rather than a single-member max.
        fcst_q_series = pd.to_numeric(
            fcst["river_discharge_mean"].fillna(fcst["river_discharge"]),
            errors="coerce",
        ).dropna()
        peak_fcst_q = float(fcst_q_series.max()) if not fcst_q_series.empty else latest_obs_q
        q_diff3 = float(pd.to_numeric(fcst["discharge_diff3"], errors="coerce").fillna(0.0).max())

        flood_score, pct, mad_z = compute_flood_hazard_score(
            peak_fcst_q, discharge_hist, q_diff3
        )

        tmax_fcst = float(pd.to_numeric(fcst["temperature_2m_max"], errors="coerce").mean())
        tmin_fcst = float(pd.to_numeric(fcst["temperature_2m_min"], errors="coerce").mean())
        rh_fcst = float(pd.to_numeric(fcst["rh_roll7_mean"], errors="coerce").mean())
        p21_fcst = float(pd.to_numeric(fcst["precip_roll21"], errors="coerce").max())
        p7_fcst = float(pd.to_numeric(fcst["precipitation_sum"], errors="coerce").fillna(0.0).sum())
        app_tmax_peak = float(
            pd.to_numeric(fcst["apparent_temperature_max"], errors="coerce").max()
        )
        pm25_peak = float(
            pd.to_numeric(fcst.get("pm2_5_mean", pd.Series(dtype=float)), errors="coerce").max()
        )

        setting = str(sdf["setting"].iloc[0])
        wash_vuln = baselines.wash_vulnerability_index(setting)

        dengue_score = compute_dengue_climate_suitability(
            tmax_fcst, tmin_fcst, rh_fcst, p21_fcst
        )
        wash_score = compute_waterborne_wash_hazard(pct, p7_fcst, wash_vuln)
        heat_air_score = compute_heat_air_hazard(app_tmax_peak, pm25_peak)

        weighted = (
            0.35 * flood_score
            + 0.25 * wash_score
            + 0.20 * dengue_score
            + 0.20 * heat_air_score
        )
        peak_sub = max(flood_score, wash_score, dengue_score, heat_air_score)
        composite = round(float(np.clip(0.55 * weighted + 0.45 * peak_sub, 0.0, 100.0)), 2)
        tier = assign_risk_tier(composite)

        drivers = {
            "Riverine Flood Surge": flood_score,
            "WASH Flood & Runoff Exposure": wash_score,
            "Vector Climate Suitability": dengue_score,
            "Heat Stress & PM2.5 Respiratory Hazard": heat_air_score,
        }
        primary_driver = max(drivers, key=lambda k: drivers[k])

        advisory_note = _format_advisory_note(
            primary_driver=primary_driver,
            tier=tier,
            peak_fcst_q=peak_fcst_q,
            p90_thresh=p90_thresh,
            pm25_peak=pm25_peak,
            app_tmax_peak=app_tmax_peak,
            p7_fcst=p7_fcst,
        )

        advisories.append(
            StationAdvisory(
                station_id=str(station_id),
                station_name=str(sdf["station_name"].iloc[0]),
                division=str(sdf["division"].iloc[0]),
                river_basin=str(sdf["river_basin"].iloc[0]),
                setting=setting,
                window_start=str(fcst["date"].min().date()),
                window_end=str(fcst["date"].max().date()),
                latest_observed_discharge_m3s=round(latest_obs_q, 2),
                forecast_peak_discharge_m3s=round(peak_fcst_q, 2),
                historical_p90_discharge_m3s=round(p90_thresh, 2),
                discharge_percentile=pct,
                discharge_mad_zscore=mad_z,
                forecast_precip_7d_mm=round(p7_fcst, 1),
                forecast_apparent_tmax_c=round(app_tmax_peak, 1)
                if not np.isnan(app_tmax_peak)
                else 0.0,
                forecast_pm25_max_ug_m3=round(pm25_peak, 1)
                if not np.isnan(pm25_peak)
                else 0.0,
                wash_vulnerability_index=wash_vuln,
                flood_score=flood_score,
                dengue_suitability_score=dengue_score,
                waterborne_wash_score=wash_score,
                heat_air_score=heat_air_score,
                composite_risk_score=composite,
                risk_tier=tier,
                primary_driver=primary_driver,
                advisory_note=advisory_note,
            )
        )

    advisories.sort(key=lambda a: a.composite_risk_score, reverse=True)
    return advisories


def _format_advisory_note(
    *,
    primary_driver: str,
    tier: str,
    peak_fcst_q: float,
    p90_thresh: float,
    pm25_peak: float,
    app_tmax_peak: float,
    p7_fcst: float,
) -> str:
    if primary_driver == "Riverine Flood Surge":
        return (
            f"{tier} riverine watch: forecast peak {peak_fcst_q:,.1f} m^3/s vs "
            f"historical P90 {p90_thresh:,.1f} m^3/s."
        )
    if primary_driver == "Heat Stress & PM2.5 Respiratory Hazard":
        if not np.isnan(pm25_peak) and pm25_peak >= 35.0:
            ratio = pm25_peak / WHO_24H_PM25_GUIDELINE
            return (
                f"{tier} respiratory air alert: peak daily PM2.5 ~{pm25_peak:.1f} ug/m^3 "
                f"({ratio:.1f}x WHO 24h guideline)."
            )
        return f"{tier} thermal stress watch: apparent peak {app_tmax_peak:.1f} C."
    if primary_driver == "WASH Flood & Runoff Exposure":
        return (
            f"{tier} WASH runoff alert: {p7_fcst:.1f} mm 7-day rain paired with "
            "safe-water/sanitation gaps."
        )
    return f"{tier} climate suitability watch for warm-humid vector conditions."
