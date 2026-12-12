"""Free, key-less NASA Earth Observation API clients (GIBS WMS, EONET v3, POWER)."""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass
from datetime import date, timedelta
from io import BytesIO
from typing import Any

import numpy as np
from PIL import Image

from bd_climate_health.clients.http import ApiClientError, CachedHttpClient

GIBS_WMS_URL = "https://gibs.earthdata.nasa.gov/wms/epsg4326/best/wms.cgi"
EONET_EVENTS_URL = "https://eonet.gsfc.nasa.gov/api/v3/events"
POWER_DAILY_URL = "https://power.larc.nasa.gov/api/temporal/daily/point"

# Bangladesh geographic bounding box: (lon_min, lat_min, lon_max, lat_max)
BANGLADESH_BBOX: tuple[float, float, float, float] = (88.0, 20.5, 92.7, 26.7)
# Broader South Asia / Bay of Bengal region for EONET natural hazard filtering
SOUTH_ASIA_BBOX: tuple[float, float, float, float] = (75.0, 5.0, 102.0, 32.0)

TRUE_COLOR_LAYERS: tuple[str, ...] = (
    "VIIRS_NOAA20_CorrectedReflectance_TrueColor",
    "VIIRS_NOAA21_CorrectedReflectance_TrueColor",
    "MODIS_Aqua_CorrectedReflectance_TrueColor",
    "MODIS_Terra_CorrectedReflectance_TrueColor",
)
FALSE_COLOR_LAYERS: tuple[str, ...] = (
    "VIIRS_NOAA20_CorrectedReflectance_BandsM11-I2-I1",
    "VIIRS_NOAA21_CorrectedReflectance_BandsM11-I2-I1",
    "MODIS_Aqua_CorrectedReflectance_Bands721",
    "MODIS_Terra_CorrectedReflectance_Bands721",
)


@dataclass(frozen=True)
class SatelliteLayerFetch:
    """Metadata and RGB image array fetched from NASA GIBS WMS."""

    layer_name: str
    acquisition_date: str
    valid_pixel_fraction: float
    bbox: tuple[float, float, float, float]
    rgb_array: np.ndarray


@dataclass(frozen=True)
class EonetEventSummary:
    """Active natural event near South Asia / Bay of Bengal from NASA EONET v3."""

    event_id: str
    title: str
    category: str
    event_date: str
    latitude: float
    longitude: float
    link: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def compute_valid_pixel_fraction(rgb_array: np.ndarray) -> float:
    """Return fraction of pixels containing valid satellite reflectance (non-black nodata)."""
    if rgb_array.size == 0:
        return 0.0
    valid_mask = np.any(rgb_array > 8, axis=-1)
    return float(np.mean(valid_mask))


class NasaClient:
    """Client for NASA GIBS satellite imagery, EONET natural events, and POWER climate."""

    def __init__(self, http: CachedHttpClient) -> None:
        self.http = http

    def fetch_gibs_default_dates(self, layers: tuple[str, ...]) -> dict[str, str]:
        """Parse GIBS WMS GetCapabilities to find each layer's latest available date."""
        try:
            response = self.http.session.get(
                GIBS_WMS_URL,
                params={"SERVICE": "WMS", "REQUEST": "GetCapabilities"},
                timeout=max(self.http.timeout_seconds, 30.0),
            )
            response.raise_for_status()
            xml_text = response.text
        except Exception:
            return {}

        defaults: dict[str, str] = {}
        for layer in layers:
            pattern = (
                rf"<Name>{re.escape(layer)}</Name>.*?"
                r'<Dimension[^>]*default="([^"]+)"'
            )
            match = re.search(pattern, xml_text, flags=re.DOTALL)
            if match:
                defaults[layer] = match.group(1)[:10]
        return defaults

    def _download_wms_png(
        self,
        layer: str,
        acq_date: str,
        *,
        width: int = 512,
        height: int = 512,
        bbox: tuple[float, float, float, float] = BANGLADESH_BBOX,
    ) -> np.ndarray | None:
        params = {
            "SERVICE": "WMS",
            "REQUEST": "GetMap",
            "VERSION": "1.1.1",
            "LAYERS": layer,
            "STYLES": "",
            "FORMAT": "image/png",
            "TRANSPARENT": "FALSE",
            "HEIGHT": str(height),
            "WIDTH": str(width),
            "SRS": "EPSG:4326",
            "BBOX": f"{bbox[0]},{bbox[1]},{bbox[2]},{bbox[3]}",
            "TIME": acq_date,
        }
        try:
            response = self.http.session.get(
                GIBS_WMS_URL,
                params=params,
                timeout=max(self.http.timeout_seconds, 30.0),
            )
            response.raise_for_status()
            if "image" not in (response.headers.get("Content-Type") or "").lower():
                return None
            with Image.open(BytesIO(response.content)) as img:
                return np.asarray(img.convert("RGB"), dtype=np.uint8)
        except Exception:
            return None

    def fetch_best_bangladesh_imagery(
        self,
        candidate_layers: tuple[str, ...],
        *,
        reference_date: date | None = None,
        lookback_days: int = 4,
        min_valid_fraction: float = 0.75,
        width: int = 512,
        height: int = 512,
    ) -> SatelliteLayerFetch:
        """Select and composite the freshest high-coverage NASA GIBS layer over Bangladesh."""
        defaults = self.fetch_gibs_default_dates(candidate_layers)
        fallback_date = (reference_date or date.today()) - timedelta(days=1)

        best_partial: SatelliteLayerFetch | None = None
        for layer in candidate_layers:
            anchor_str = defaults.get(layer)
            try:
                anchor = date.fromisoformat(anchor_str) if anchor_str else fallback_date
            except ValueError:
                anchor = fallback_date

            for offset in range(lookback_days):
                dt_str = (anchor - timedelta(days=offset)).isoformat()
                rgb = self._download_wms_png(layer, dt_str, width=width, height=height)
                if rgb is None:
                    continue
                valid_frac = compute_valid_pixel_fraction(rgb)
                candidate = SatelliteLayerFetch(
                    layer_name=layer,
                    acquisition_date=dt_str,
                    valid_pixel_fraction=round(valid_frac, 4),
                    bbox=BANGLADESH_BBOX,
                    rgb_array=rgb,
                )
                if valid_frac >= min_valid_fraction:
                    return candidate
                if best_partial is None or valid_frac > best_partial.valid_pixel_fraction:
                    best_partial = candidate

        if best_partial is not None and best_partial.valid_pixel_fraction > 0.05:
            return best_partial
        raise ApiClientError(
            f"Unable to fetch valid NASA GIBS imagery from layers: {', '.join(candidate_layers)}"
        )

    def fetch_regional_eonet_events(
        self,
        *,
        limit: int = 80,
        bbox: tuple[float, float, float, float] = SOUTH_ASIA_BBOX,
    ) -> list[EonetEventSummary]:
        """Fetch open natural hazard events in South Asia / Bay of Bengal from EONET v3."""
        payload = self.http.get_json(
            EONET_EVENTS_URL,
            params={"status": "open", "limit": limit},
        )
        lon_min, lat_min, lon_max, lat_max = bbox
        regional: list[EonetEventSummary] = []

        for event in payload.get("events", []):
            geoms = event.get("geometry") or []
            if not geoms:
                continue
            latest = geoms[-1]
            coords = latest.get("coordinates") or []
            if len(coords) < 2 or not isinstance(coords[0], (int, float)):
                continue
            lon, lat = float(coords[0]), float(coords[1])
            if lon_min <= lon <= lon_max and lat_min <= lat <= lat_max:
                cats = event.get("categories") or []
                cat_title = str(cats[0].get("title", "Natural Event")) if cats else "Natural Event"
                regional.append(
                    EonetEventSummary(
                        event_id=str(event.get("id", "")),
                        title=str(event.get("title", "")),
                        category=cat_title,
                        event_date=str(latest.get("date", ""))[:10],
                        latitude=round(lat, 3),
                        longitude=round(lon, 3),
                        link=str(event.get("link", "")),
                    )
                )
        return regional

    def fetch_power_solar_summary(
        self,
        *,
        latitude: float = 23.825,
        longitude: float = 90.425,
        days: int = 10,
        reference_date: date | None = None,
    ) -> dict[str, Any]:
        """Fetch latest satellite solar irradiance & surface temp from NASA POWER."""
        end_dt = (reference_date or date.today()) - timedelta(days=3)
        start_dt = end_dt - timedelta(days=days)
        payload = self.http.get_json(
            POWER_DAILY_URL,
            params={
                "parameters": "ALLSKY_SFC_SW_DWN,T2M",
                "community": "RE",
                "longitude": longitude,
                "latitude": latitude,
                "start": start_dt.strftime("%Y%m%d"),
                "end": end_dt.strftime("%Y%m%d"),
                "format": "JSON",
            },
        )
        params = payload.get("properties", {}).get("parameter", {})
        solar = {
            k: v
            for k, v in (params.get("ALLSKY_SFC_SW_DWN") or {}).items()
            if isinstance(v, (int, float)) and v > -900
        }
        t2m = {
            k: v
            for k, v in (params.get("T2M") or {}).items()
            if isinstance(v, (int, float)) and v > -900
        }
        latest_date = max(solar.keys()) if solar else None
        return {
            "location": {"latitude": latitude, "longitude": longitude},
            "latest_date": latest_date,
            "latest_solar_kwh_m2_day": round(float(solar[latest_date]), 2)
            if latest_date
            else None,
            "latest_t2m_c": round(float(t2m[latest_date]), 2)
            if latest_date and latest_date in t2m
            else None,
            "mean_solar_kwh_m2_day": round(float(np.mean(list(solar.values()))), 2)
            if solar
            else None,
        }
