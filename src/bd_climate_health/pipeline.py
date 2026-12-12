"""End-to-end orchestration for data fetching, LightGBM training, and reporting."""

from __future__ import annotations

import json
from datetime import date, datetime
from pathlib import Path
from typing import Any

import pandas as pd

from bd_climate_health.clients.health_baselines import HealthBaselineClient, HealthBaselineSnapshot
from bd_climate_health.clients.http import CachedHttpClient
from bd_climate_health.clients.open_meteo import OpenMeteoClient
from bd_climate_health.features import build_feature_frame
from bd_climate_health.models import predict_horizon_with_lightgbm, run_walkforward_backtest
from bd_climate_health.risk_indices import StationAdvisory, assess_station_risks
from bd_climate_health.stations import MonitoringStation, get_stations
from bd_climate_health.visualization import render_early_warning_dashboard


class EarlyWarningPipeline:
    """Coordinates live API ingestion, feature engineering, modeling, and outputs."""

    def __init__(
        self,
        *,
        cache_dir: Path = Path("data/cache"),
        cache_ttl_seconds: int = 3600,
        stations: list[MonitoringStation] | None = None,
    ) -> None:
        self.http = CachedHttpClient(cache_dir=cache_dir, cache_ttl_seconds=cache_ttl_seconds)
        self.open_meteo = OpenMeteoClient(self.http)
        self.health_client = HealthBaselineClient(self.http, country_iso3="BGD")
        self.stations = stations or get_stations()

    def check_apis(self) -> dict[str, str]:
        """Verify live reachability of each upstream open-source endpoint."""
        station = self.stations[:1]
        checks: dict[str, str] = {}

        flood_df = self.open_meteo.fetch_flood(station, past_days=2, forecast_days=2)
        checks["open_meteo_flood"] = f"OK ({len(flood_df)} rows)"

        wx_df = self.open_meteo.fetch_weather_forecast(station, past_days=2, forecast_days=2)
        checks["open_meteo_forecast"] = f"OK ({len(wx_df)} rows)"

        aq_df = self.open_meteo.fetch_air_quality_daily(station, past_days=2, forecast_days=2)
        checks["open_meteo_air_quality"] = f"OK ({len(aq_df)} rows)"

        wb = self.health_client.fetch_world_bank_indicator("safely_managed_water_pct", "SH.H2O.SMDW.ZS")
        checks["world_bank_v2"] = f"OK ({wb.year}={wb.value:.2f}%)" if wb else "NO_DATA"

        who = self.health_client.fetch_who_gho_indicator("who_malaria_confirmed_cases", "MALARIA_CONF_CASES")
        checks["who_gho_odata"] = f"OK ({who[0].year}={who[0].value:.0f})" if who else "NO_DATA"
        return checks

    def fetch_data(
        self,
        *,
        history_years: int = 3,
        forecast_days: int = 7,
        reference_date: date | None = None,
    ) -> tuple[pd.DataFrame, HealthBaselineSnapshot]:
        """Fetch multi-year hydro-meteorological panel and World Bank/WHO baselines."""
        panel = self.open_meteo.fetch_unified_panel(
            self.stations,
            history_years=history_years,
            forecast_days=forecast_days,
            reference_date=reference_date,
        )
        baselines = self.health_client.fetch_snapshot()
        return panel, baselines

    def run_training_benchmark(
        self,
        *,
        history_years: int = 3,
        horizon_days: int = 3,
        n_folds: int = 3,
        output_dir: Path = Path("artifacts"),
    ) -> dict[str, Any]:
        """Train and evaluate Persistence vs Ridge vs LightGBM via expanding CV."""
        panel, baselines = self.fetch_data(history_years=history_years)
        features = build_feature_frame(panel, horizon_days=horizon_days, include_targets=True)
        report = run_walkforward_backtest(
            features, horizon_days=horizon_days, n_folds=n_folds
        )
        report["generated_at"] = datetime.now().isoformat(timespec="seconds")
        report["history_years"] = history_years
        report["n_stations"] = len(self.stations)
        report["health_baselines"] = baselines.to_dict()

        output_dir.mkdir(parents=True, exist_ok=True)
        report_path = output_dir / "training_benchmark.json"
        report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        return report

    def run_monitor(
        self,
        *,
        history_years: int = 3,
        forecast_days: int = 7,
        horizon_days: int = 3,
        n_folds: int = 3,
        output_dir: Path = Path("artifacts"),
        include_ml_benchmark: bool = True,
    ) -> dict[str, Any]:
        """Execute full monitoring, LightGBM forecast, markdown brief, and PNG dashboard."""
        panel, baselines = self.fetch_data(
            history_years=history_years, forecast_days=forecast_days
        )
        features = build_feature_frame(panel, horizon_days=horizon_days, include_targets=True)
        advisories = assess_station_risks(features, baselines)

        backtest_report: dict[str, Any] | None = None
        lgbm_forecasts: list[dict[str, Any]] = []
        if include_ml_benchmark:
            backtest_report = run_walkforward_backtest(
                features, horizon_days=horizon_days, n_folds=n_folds
            )
            fcst_df = predict_horizon_with_lightgbm(features, horizon_days=horizon_days)
            fcst_df["date"] = fcst_df["date"].dt.strftime("%Y-%m-%d")
            fcst_df["target_date"] = fcst_df["target_date"].dt.strftime("%Y-%m-%d")
            lgbm_forecasts = fcst_df.to_dict(orient="records")

        output_dir.mkdir(parents=True, exist_ok=True)
        chart_path = render_early_warning_dashboard(
            advisories,
            features,
            backtest_report,
            output_dir / "bd_early_warning_dashboard.png",
        )

        report_payload: dict[str, Any] = {
            "generated_at": datetime.now().isoformat(timespec="seconds"),
            "disclaimer": (
                "Vector-borne and waterborne scores represent hydro-meteorological and WASH "
                "hazard/suitability indices, not clinical hospital case forecasts."
            ),
            "health_baselines": baselines.to_dict(),
            "station_advisories": [adv.to_dict() for adv in advisories],
            "lightgbm_3day_forecasts": lgbm_forecasts,
            "model_benchmark": backtest_report,
            "chart_path": str(chart_path),
        }

        json_path = output_dir / "early_warning_report.json"
        md_path = output_dir / "early_warning_brief.md"
        json_path.write_text(json.dumps(report_payload, indent=2), encoding="utf-8")
        md_path.write_text(
            _render_markdown_brief(advisories, baselines, backtest_report, lgbm_forecasts),
            encoding="utf-8",
        )
        return report_payload


def _render_markdown_brief(
    advisories: list[StationAdvisory],
    baselines: HealthBaselineSnapshot,
    backtest_report: dict[str, Any] | None,
    lgbm_forecasts: list[dict[str, Any]],
) -> str:
    lines = [
        "# Bangladesh Climate, River-Flood & Public-Health Early-Warning Brief",
        "",
        f"**Generated:** {datetime.now().strftime('%Y-%m-%d %H:%M')}",
        "",
        "> **Methodological Note:** Flood risk tracks real-time GloFAS discharge anomalies; "
        "dengue and waterborne metrics combine climate triggers with World Bank / WHO WASH baselines "
        "as environmental hazard proxies, not confirmed clinical case counts.",
        "",
        "## Station Risk Ranking (7-Day Outlook)",
        "",
        "| Station | Basin | Tier | Score | Flood | WASH | Dengue Clim | Heat/PM2.5 | Primary Driver |",
        "|---|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    for adv in advisories:
        lines.append(
            f"| {adv.station_name} | {adv.river_basin} | **{adv.risk_tier}** | "
            f"{adv.composite_risk_score:.1f} | {adv.flood_score:.1f} | "
            f"{adv.waterborne_wash_score:.1f} | {adv.dengue_suitability_score:.1f} | "
            f"{adv.heat_air_score:.1f} | {adv.primary_driver} |"
        )

    lines.extend(
        [
            "",
            "## National WASH & Health Infrastructure Context (World Bank / WHO GHO)",
            "",
            f"- **Rural WASH Vulnerability Index:** `{baselines.wash_vulnerability_index('rural'):.3f}`",
            f"- **Urban WASH Vulnerability Index:** `{baselines.wash_vulnerability_index('urban'):.3f}`",
        ]
    )
    for key in (
        "wb_safely_managed_water_pct",
        "wb_basic_sanitation_pct",
        "wb_wash_mortality_per_100k",
        "wb_hospital_beds_per_1k",
        "who_malaria_confirmed_cases",
    ):
        obs = baselines.observations.get(key)
        if obs:
            lines.append(f"- **{obs.source} `{obs.indicator_code}` ({obs.year}):** `{obs.value:.2f}` ({obs.label})")

    if backtest_report and backtest_report.get("benchmarks"):
        lines.extend(
            [
                "",
                "## Chronological Walk-Forward Forecast Benchmark (3-Day River Discharge)",
                "",
                "| Model | MAE (m^3/s) | RMSE (m^3/s) | Log-RMSE | NSE | High-Flow ROC-AUC | PR-AUC |",
                "|---|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for row in backtest_report["benchmarks"]:
            lines.append(
                f"| {row['model_name']} | {row['mae_m3s']} | {row['rmse_m3s']} | "
                f"{row['log_rmse']} | {row['nse_m3s']} | "
                f"{row['high_flow_roc_auc']} | {row['high_flow_pr_auc']} |"
            )

    if lgbm_forecasts:
        lines.extend(
            [
                "",
                "## Microsoft LightGBM 3-Day River Flow Forecast",
                "",
                "| Station | Latest Obs Date | Target Date | Observed (m^3/s) | LightGBM Pred (m^3/s) | High-Flow Prob |",
                "|---|---|---|---:|---:|---:|",
            ]
        )
        for fc in lgbm_forecasts:
            pred_key = next(k for k in fc if k.startswith("lgbm_pred_discharge_"))
            prob_key = next(k for k in fc if k.startswith("lgbm_high_flow_prob_"))
            lines.append(
                f"| {fc['station_name']} | {fc['date']} | {fc['target_date']} | "
                f"{fc['river_discharge']:.2f} | {fc[pred_key]:.2f} | {fc[prob_key]:.2%} |"
            )

    lines.extend(
        [
            "",
            "## Station Advisories",
            "",
        ]
    )
    for adv in advisories:
        lines.append(f"- **{adv.station_name} ({adv.division}):** {adv.advisory_note}")

    return "\n".join(lines) + "\n"
