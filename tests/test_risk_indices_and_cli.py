"""Tests for risk indices, PNG chart generation, and CLI orchestration."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from click.testing import CliRunner

from bd_climate_health.clients.health_baselines import HealthBaselineSnapshot, IndicatorObservation
from bd_climate_health.features import build_feature_frame
from bd_climate_health.risk_indices import (
    assess_station_risks,
    compute_dengue_climate_suitability,
    compute_flood_hazard_score,
    compute_heat_air_hazard,
    compute_waterborne_wash_hazard,
)
from bd_climate_health.visualization import render_early_warning_dashboard


def _minimal_panel(n_days: int = 40) -> pd.DataFrame:
    dates = pd.date_range("2026-10-01", periods=n_days, freq="D")
    rows: list[dict[str, object]] = []
    for station_id, name, base_q, setting in (
        ("jamuna_bahadurabad", "Jamuna at Bahadurabad", 5000.0, "rural"),
        ("dhaka_buriganga", "Dhaka Metro Corridor", 20.0, "urban"),
    ):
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
                    "river_discharge": base_q + idx * 10.0,
                    "river_discharge_mean": base_q + idx * 10.0,
                    "river_discharge_max": base_q + idx * 12.0,
                    "precipitation_sum": 8.0,
                    "temperature_2m_max": 31.0,
                    "temperature_2m_min": 24.0,
                    "apparent_temperature_max": 34.0,
                    "relative_humidity_2m_mean": 78.0,
                    "pm2_5_mean": 45.0,
                    "is_forecast": idx >= n_days - 7,
                }
            )
    return pd.DataFrame(rows)


def _sample_snapshot() -> HealthBaselineSnapshot:
    return HealthBaselineSnapshot(
        country="BGD",
        observations={
            "who_safely_managed_water_pct_RUR": IndicatorObservation("WHO GHO", "WSH_WATER_SAFELY_MANAGED", "Water", 2024, 62.5, "RUR"),
            "who_basic_sanitation_pct_RUR": IndicatorObservation("WHO GHO", "WSH_SANITATION_BASIC", "Sanit", 2024, 67.6, "RUR"),
            "who_basic_hygiene_pct_RUR": IndicatorObservation("WHO GHO", "WSH_HYGIENE_BASIC", "Hyg", 2024, 66.0, "RUR"),
            "who_safely_managed_water_pct_URB": IndicatorObservation("WHO GHO", "WSH_WATER_SAFELY_MANAGED", "Water", 2024, 55.0, "URB"),
            "who_basic_sanitation_pct_URB": IndicatorObservation("WHO GHO", "WSH_SANITATION_BASIC", "Sanit", 2024, 67.6, "URB"),
            "who_basic_hygiene_pct_URB": IndicatorObservation("WHO GHO", "WSH_HYGIENE_BASIC", "Hyg", 2024, 80.0, "URB"),
        },
    )


def test_risk_indices_respond_monotonically_to_hazards() -> None:
    import pandas as pd

    hist = pd.Series([100.0 + i for i in range(60)])
    low_flood, low_pct, _ = compute_flood_hazard_score(105.0, hist, 0.0)
    high_flood, high_pct, z = compute_flood_hazard_score(250.0, hist, 20.0)
    assert high_flood > low_flood
    assert high_pct == 100.0
    assert z > 2.0

    cool_dry = compute_dengue_climate_suitability(18.0, 11.0, 50.0, 0.0)
    monsoon_peak = compute_dengue_climate_suitability(32.0, 25.0, 84.0, 140.0)
    assert monsoon_peak > cool_dry

    wash_low = compute_waterborne_wash_hazard(40.0, 5.0, 0.4)
    wash_high = compute_waterborne_wash_hazard(95.0, 100.0, 0.4)
    assert wash_high > wash_low

    clean_air = compute_heat_air_hazard(25.0, 12.0)
    severe_smog = compute_heat_air_hazard(25.0, 140.0)
    assert severe_smog > clean_air


def test_assess_station_risks_and_render_dashboard(tmp_path: Path) -> None:
    panel = _minimal_panel(40)
    features = build_feature_frame(panel, horizon_days=3, include_targets=True)
    advisories = assess_station_risks(features, _sample_snapshot())
    assert len(advisories) == 2

    out_png = tmp_path / "dashboard.png"
    rendered = render_early_warning_dashboard(advisories, features, None, out_png)
    assert rendered.exists()
    assert rendered.stat().st_size > 10_000


def test_cli_check_apis_command_with_monkeypatch(monkeypatch: object) -> None:
    from bd_climate_health import cli as cli_mod

    class StubPipeline:
        def __init__(self, **kwargs: object) -> None:
            pass

        def check_apis(self) -> dict[str, str]:
            return {"open_meteo_flood": "OK", "world_bank_v2": "OK"}

    monkeypatch.setattr(cli_mod, "EarlyWarningPipeline", StubPipeline)
    result = CliRunner().invoke(cli_mod.cli, ["check-apis"])
    assert result.exit_code == 0
    assert "open_meteo_flood" in result.output
