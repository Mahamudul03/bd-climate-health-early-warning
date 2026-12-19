"""Offline unit tests for Open-Meteo, World Bank, WHO GHO, and disk cache clients."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from bd_climate_health.clients.health_baselines import HealthBaselineClient
from bd_climate_health.clients.http import ApiClientError, CachedHttpClient
from bd_climate_health.clients.open_meteo import OpenMeteoClient
from bd_climate_health.stations import get_stations


class FakeHttpClient(CachedHttpClient):
    """Deterministic fake HTTP client serving canned responses by URL substring."""

    def __init__(self, responses: dict[str, Any], cache_dir: Path | None = None) -> None:
        super().__init__(cache_dir=cache_dir)
        self.responses = responses
        self.calls: list[str] = []

    def get_json(
        self,
        url: str,
        params: Any = None,
        *,
        use_cache: bool = True,
    ) -> Any:
        self.calls.append(url)
        for prefix, payload in self.responses.items():
            if prefix in url:
                return payload(url, params) if callable(payload) else payload
        raise AssertionError(f"Unexpected URL in FakeHttpClient: {url}")


def test_open_meteo_handles_single_and_multi_station_payloads(tmp_path: Path) -> None:
    stations = get_stations(["jamuna_bahadurabad", "dhaka_buriganga"])
    responses = {
        "flood-api.open-meteo.com": [
            {
                "daily": {
                    "time": ["2026-12-01", "2026-12-02"],
                    "river_discharge": [4000.0, 4100.0],
                    "river_discharge_mean": [4000.0, 4150.0],
                    "river_discharge_max": [4050.0, 4200.0],
                }
            },
            {
                "daily": {
                    "time": ["2026-12-01", "2026-12-02"],
                    "river_discharge": [18.0, 19.0],
                    "river_discharge_mean": [18.0, 19.5],
                    "river_discharge_max": [19.0, 20.0],
                }
            },
        ],
        "air-quality-api.open-meteo.com": {
            "hourly": {
                "time": ["2026-12-01T00:00", "2026-12-01T12:00"],
                "pm2_5": [90.0, 110.0],
                "pm10": [100.0, 120.0],
            }
        },
    }
    client = OpenMeteoClient(FakeHttpClient(responses, cache_dir=tmp_path))
    flood_df = client.fetch_flood(stations, past_days=1, forecast_days=1)
    assert len(flood_df) == 4
    assert set(flood_df["station_id"]) == {"jamuna_bahadurabad", "dhaka_buriganga"}

    aq_df = client.fetch_air_quality_daily(stations[:1], past_days=1, forecast_days=1)
    assert len(aq_df) == 1
    assert aq_df["pm2_5_mean"].iloc[0] == 100.0
    assert aq_df["pm2_5_max"].iloc[0] == 110.0


def test_health_baseline_client_parses_wb_and_who_urban_rural(tmp_path: Path) -> None:
    def wb_handler(url: str, params: Any) -> Any:
        if "SH.H2O.SMDW.ZS" in url:
            return [{"page": 1}, [{"date": "2024", "value": 59.13, "indicator": {"value": "Water"}}]]
        if "SH.STA.BASS.ZS" in url:
            return [{"page": 1}, [{"date": "2024", "value": 67.62, "indicator": {"value": "Sanitation"}}]]
        return [{"page": 1}, [{"date": "2023", "value": 10.0, "indicator": {"value": "Metric"}}]]

    def who_handler(url: str, params: Any) -> Any:
        if "WSH_WATER_SAFELY_MANAGED" in url:
            return {
                "value": [
                    {"TimeDim": 2024, "Dim1": "RESIDENCEAREATYPE_RUR", "NumericValue": 62.5},
                    {"TimeDim": 2024, "Dim1": "RESIDENCEAREATYPE_URB", "NumericValue": 52.0},
                ]
            }
        if "WSH_HYGIENE_BASIC" in url:
            return {
                "value": [
                    {"TimeDim": 2024, "Dim1": "RESIDENCEAREATYPE_RUR", "NumericValue": 66.0},
                    {"TimeDim": 2024, "Dim1": "RESIDENCEAREATYPE_URB", "NumericValue": 80.0},
                ]
            }
        return {"value": [{"TimeDim": 2025, "Dim1": None, "NumericValue": 10162.0}]}

    http = FakeHttpClient(
        {"api.worldbank.org": wb_handler, "ghoapi.azureedge.net": who_handler},
        cache_dir=tmp_path,
    )
    snapshot = HealthBaselineClient(http, country_iso3="BGD").fetch_snapshot()
    assert snapshot.observations["who_safely_managed_water_pct_RUR"].value == 62.5
    assert snapshot.observations["who_safely_managed_water_pct_URB"].value == 52.0
    assert snapshot.wash_vulnerability_index("urban") != snapshot.wash_vulnerability_index("rural")


def test_health_baseline_snapshot_skips_unavailable_indicators(tmp_path: Path) -> None:
    def wb_handler(url: str, params: Any) -> Any:
        if "SH.H2O.BASW.ZS" in url:
            raise ApiClientError(f"World Bank request failed: {url}")
        return [{"page": 1}, [{"date": "2024", "value": 55.0, "indicator": {"value": "Metric"}}]]

    def who_handler(url: str, params: Any) -> Any:
        if "MALARIA_CONF_CASES" in url:
            raise ApiClientError(f"WHO request failed: {url}")
        return {"value": [{"TimeDim": 2024, "Dim1": None, "NumericValue": 66.0}]}

    http = FakeHttpClient(
        {"api.worldbank.org": wb_handler, "ghoapi.azureedge.net": who_handler},
        cache_dir=tmp_path,
    )
    snapshot = HealthBaselineClient(http, country_iso3="BGD").fetch_snapshot()

    assert "wb_safely_managed_water_pct" in snapshot.observations
    assert "wb_basic_water_pct" not in snapshot.observations
    assert "who_basic_hygiene_pct" in snapshot.observations
    assert "who_malaria_confirmed_cases" not in snapshot.observations


def test_cached_http_client_reuses_valid_disk_cache(tmp_path: Path) -> None:
    client = CachedHttpClient(cache_dir=tmp_path, cache_ttl_seconds=3600)
    url = "https://example.org/api"
    params = {"k": "v"}
    cache_path = client._cache_path(url, params)
    assert cache_path is not None
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(json.dumps({"cached": True}), encoding="utf-8")

    payload = client.get_json(url, params=params, use_cache=True)
    assert payload == {"cached": True}
