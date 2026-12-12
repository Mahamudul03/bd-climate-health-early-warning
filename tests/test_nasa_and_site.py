"""Offline unit tests for NASA clients, satellite image segmentation, and Pages builder."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from bd_climate_health.clients.http import CachedHttpClient
from bd_climate_health.clients.nasa import (
    NasaClient,
    SatelliteLayerFetch,
    compute_valid_pixel_fraction,
)
from bd_climate_health.risk_indices import StationAdvisory
from bd_climate_health.satellite_processing import (
    analyze_and_render_satellite_imagery,
    latlon_to_pixel,
    segment_satellite_masks,
)
from bd_climate_health.site_builder import build_site
from bd_climate_health.stations import get_stations


class FakeNasaHttp(CachedHttpClient):
    """Fake HTTP client serving EONET and POWER JSON payloads."""

    def get_json(self, url: str, params: Any = None, *, use_cache: bool = True) -> Any:
        if "eonet.gsfc.nasa.gov" in url:
            return {
                "events": [
                    {
                        "id": "EONET_BGD_1",
                        "title": "Bay of Bengal Tropical Disturbance",
                        "link": "https://eonet.gsfc.nasa.gov/api/v3/events/EONET_BGD_1",
                        "categories": [{"title": "Severe Storms"}],
                        "geometry": [{"date": "2026-12-12T00:00:00Z", "coordinates": [89.5, 19.8]}],
                    },
                    {
                        "id": "EONET_US_2",
                        "title": "Far Wildfire",
                        "link": "https://eonet.gsfc.nasa.gov/api/v3/events/EONET_US_2",
                        "categories": [{"title": "Wildfires"}],
                        "geometry": [{"date": "2026-12-12T00:00:00Z", "coordinates": [-120.0, 40.0]}],
                    },
                ]
            }
        if "power.larc.nasa.gov" in url:
            return {
                "properties": {
                    "parameter": {
                        "ALLSKY_SFC_SW_DWN": {"20261208": 4.1, "20261209": 4.4},
                        "T2M": {"20261208": 22.1, "20261209": 23.0},
                    }
                }
            }
        raise AssertionError(f"Unexpected URL: {url}")


def test_segment_satellite_masks_separates_water_veg_clouds_and_nodata() -> None:
    h, w = 80, 80
    tc = np.full((h, w, 3), 120, dtype=np.uint8)
    fc = np.full((h, w, 3), [130, 120, 110], dtype=np.uint8)

    # Top-left quadrant: nodata black wedge
    tc[:20, :20] = 0
    fc[:20, :20] = 0
    # Top-right quadrant: bright white cloud
    tc[:20, 40:] = 235
    fc[:20, 40:] = 235
    # Bottom-left quadrant: deep water in Bands M11-I2-I1 / 7-2-1
    tc[40:, :40] = [20, 45, 85]
    fc[40:, :40] = [5, 55, 115]
    # Bottom-right quadrant: dense green vegetation (high NIR/Green, low SWIR/Red)
    tc[40:, 40:] = [45, 110, 40]
    fc[40:, 40:] = [50, 165, 130]

    assert round(compute_valid_pixel_fraction(tc), 2) == 0.94
    masks = segment_satellite_masks(tc, fc)
    assert masks["cloud_haze_mask"][10, 60]
    assert masks["water_mask"][60, 20]
    assert masks["vegetation_mask"][60, 60]
    assert not masks["valid_mask"][10, 10]


def test_analyze_and_render_satellite_imagery_and_site_builder(tmp_path: Path) -> None:
    tc_rgb = np.full((64, 64, 3), [60, 120, 60], dtype=np.uint8)
    fc_rgb = np.full((64, 64, 3), [40, 175, 45], dtype=np.uint8)
    fc_rgb[45:, :] = [15, 35, 110]

    tc_fetch = SatelliteLayerFetch("VIIRS_NOAA20_TC", "2026-12-12", 1.0, (88.0, 20.5, 92.7, 26.7), tc_rgb)
    fc_fetch = SatelliteLayerFetch("VIIRS_NOAA20_FC", "2026-12-12", 1.0, (88.0, 20.5, 92.7, 26.7), fc_rgb)

    stations = get_stations(["dhaka_buriganga", "jamuna_bahadurabad"])
    advisories = [
        StationAdvisory(
            station_id="dhaka_buriganga",
            station_name="Dhaka Metro Corridor",
            division="Dhaka",
            river_basin="Buriganga-Turag",
            setting="urban",
            window_start="2026-12-13",
            window_end="2026-12-18",
            latest_observed_discharge_m3s=11.0,
            forecast_peak_discharge_m3s=19.0,
            historical_p90_discharge_m3s=55.0,
            discharge_percentile=40.0,
            discharge_mad_zscore=0.2,
            forecast_precip_7d_mm=10.0,
            forecast_apparent_tmax_c=25.0,
            forecast_pm25_max_ug_m3=90.0,
            wash_vulnerability_index=0.33,
            flood_score=25.0,
            dengue_suitability_score=38.0,
            waterborne_wash_score=8.0,
            heat_air_score=62.0,
            composite_risk_score=45.0,
            risk_tier="MODERATE",
            primary_driver="Heat Stress & PM2.5 Respiratory Hazard",
            advisory_note="MODERATE air alert",
        )
    ]

    png_out = tmp_path / "artifacts" / "nasa_bangladesh_composite.png"
    analysis = analyze_and_render_satellite_imagery(
        tc_fetch, fc_fetch, stations, advisories, png_out
    )
    assert png_out.exists()
    assert len(analysis.station_samples) == 2
    px, py = latlon_to_pixel(23.825, 90.425, width=64, height=64)
    assert 0 <= px < 64 and 0 <= py < 64

    # Test site bundler
    web_dir = tmp_path / "web"
    web_dir.mkdir(parents=True)
    (web_dir / "index.html").write_text("<html></html>", encoding="utf-8")
    (web_dir / "styles.css").write_text("body {}", encoding="utf-8")
    (web_dir / "app.js").write_text("console.log(1);", encoding="utf-8")
    artifacts_dir = tmp_path / "artifacts"
    (artifacts_dir / "early_warning_report.json").write_text(json.dumps({"ok": True}), encoding="utf-8")
    (artifacts_dir / "bd_early_warning_dashboard.png").write_bytes(b"PNGDATA")

    site_dir = build_site(
        web_dir=web_dir,
        artifacts_dir=artifacts_dir,
        output_dir=artifacts_dir / "site",
    )
    assert (site_dir / "index.html").exists()
    assert (site_dir / ".nojekyll").exists()
    assert (site_dir / "data" / "early_warning_report.json").exists()
    assert (site_dir / "images" / "nasa_bangladesh_composite.png").exists()


def test_nasa_client_filters_eonet_region_and_parses_power() -> None:
    client = NasaClient(FakeNasaHttp())
    events = client.fetch_regional_eonet_events()
    assert len(events) == 1
    assert events[0].event_id == "EONET_BGD_1"

    power = client.fetch_power_solar_summary()
    assert power["latest_date"] == "20261209"
    assert power["latest_solar_kwh_m2_day"] == 4.4
