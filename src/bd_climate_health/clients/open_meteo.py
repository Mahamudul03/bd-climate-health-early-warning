"""Open-Meteo Flood, Weather Archive, Forecast, and Air Quality API clients."""

from __future__ import annotations

from datetime import date, timedelta
from typing import Any

import pandas as pd

from bd_climate_health.clients.http import CachedHttpClient
from bd_climate_health.stations import MonitoringStation

FLOOD_API_URL = "https://flood-api.open-meteo.com/v1/flood"
ARCHIVE_API_URL = "https://archive-api.open-meteo.com/v1/archive"
FORECAST_API_URL = "https://api.open-meteo.com/v1/forecast"
AIR_QUALITY_API_URL = "https://air-quality-api.open-meteo.com/v1/air-quality"

WEATHER_DAILY_VARS: tuple[str, ...] = (
    "temperature_2m_max",
    "temperature_2m_min",
    "apparent_temperature_max",
    "precipitation_sum",
    "relative_humidity_2m_mean",
)
FLOOD_DAILY_VARS: tuple[str, ...] = (
    "river_discharge",
    "river_discharge_mean",
    "river_discharge_max",
)


def _normalize_batch_payload(payload: Any, expected_count: int) -> list[dict[str, Any]]:
    """Open-Meteo returns a dict for 1 location and a list for 2+ locations."""
    items = payload if isinstance(payload, list) else [payload]
    if len(items) != expected_count:
        raise ValueError(
            f"Expected {expected_count} station payloads from Open-Meteo, got {len(items)}"
        )
    return items


def _daily_payload_to_frame(
    payload_item: dict[str, Any],
    station: MonitoringStation,
    variables: tuple[str, ...],
) -> pd.DataFrame:
    daily = payload_item.get("daily", {})
    times = daily.get("time", [])
    records: dict[str, Any] = {
        "date": pd.to_datetime(times),
        "station_id": station.station_id,
    }
    for var in variables:
        records[var] = daily.get(var, [None] * len(times))
    frame = pd.DataFrame(records)
    return frame


class OpenMeteoClient:
    """Fetches GloFAS discharge, weather archive/forecast, and air quality data."""

    def __init__(self, http: CachedHttpClient) -> None:
        self.http = http

    def fetch_flood(
        self,
        stations: list[MonitoringStation],
        *,
        start_date: date | None = None,
        end_date: date | None = None,
        past_days: int | None = None,
        forecast_days: int = 7,
    ) -> pd.DataFrame:
        params: dict[str, Any] = {
            "latitude": ",".join(str(s.latitude) for s in stations),
            "longitude": ",".join(str(s.longitude) for s in stations),
            "daily": ",".join(FLOOD_DAILY_VARS),
            "forecast_days": forecast_days,
        }
        if start_date is not None and end_date is not None:
            params["start_date"] = start_date.isoformat()
            params["end_date"] = end_date.isoformat()
            params.pop("forecast_days", None)
        elif past_days is not None:
            params["past_days"] = past_days

        payload = self.http.get_json(FLOOD_API_URL, params=params)
        items = _normalize_batch_payload(payload, len(stations))
        frames = [
            _daily_payload_to_frame(item, station, FLOOD_DAILY_VARS)
            for station, item in zip(stations, items, strict=True)
        ]
        return pd.concat(frames, ignore_index=True)

    def fetch_weather_archive(
        self,
        stations: list[MonitoringStation],
        *,
        start_date: date,
        end_date: date,
    ) -> pd.DataFrame:
        params = {
            "latitude": ",".join(str(s.latitude) for s in stations),
            "longitude": ",".join(str(s.longitude) for s in stations),
            "start_date": start_date.isoformat(),
            "end_date": end_date.isoformat(),
            "daily": ",".join(WEATHER_DAILY_VARS),
            "timezone": "Asia/Dhaka",
        }
        payload = self.http.get_json(ARCHIVE_API_URL, params=params)
        items = _normalize_batch_payload(payload, len(stations))
        frames = [
            _daily_payload_to_frame(item, station, WEATHER_DAILY_VARS)
            for station, item in zip(stations, items, strict=True)
        ]
        return pd.concat(frames, ignore_index=True)

    def fetch_weather_forecast(
        self,
        stations: list[MonitoringStation],
        *,
        past_days: int = 14,
        forecast_days: int = 7,
    ) -> pd.DataFrame:
        params = {
            "latitude": ",".join(str(s.latitude) for s in stations),
            "longitude": ",".join(str(s.longitude) for s in stations),
            "daily": ",".join(WEATHER_DAILY_VARS),
            "past_days": past_days,
            "forecast_days": forecast_days,
            "timezone": "Asia/Dhaka",
        }
        payload = self.http.get_json(FORECAST_API_URL, params=params)
        items = _normalize_batch_payload(payload, len(stations))
        frames = [
            _daily_payload_to_frame(item, station, WEATHER_DAILY_VARS)
            for station, item in zip(stations, items, strict=True)
        ]
        return pd.concat(frames, ignore_index=True)

    def fetch_air_quality_daily(
        self,
        stations: list[MonitoringStation],
        *,
        past_days: int = 7,
        forecast_days: int = 7,
    ) -> pd.DataFrame:
        params = {
            "latitude": ",".join(str(s.latitude) for s in stations),
            "longitude": ",".join(str(s.longitude) for s in stations),
            "hourly": "pm2_5,pm10",
            "past_days": past_days,
            "forecast_days": forecast_days,
            "timezone": "Asia/Dhaka",
        }
        payload = self.http.get_json(AIR_QUALITY_API_URL, params=params)
        items = _normalize_batch_payload(payload, len(stations))
        daily_frames: list[pd.DataFrame] = []
        for station, item in zip(stations, items, strict=True):
            hourly = item.get("hourly", {})
            df = pd.DataFrame(
                {
                    "date": pd.to_datetime(hourly.get("time", [])).normalize(),
                    "pm2_5": pd.to_numeric(hourly.get("pm2_5", []), errors="coerce"),
                    "pm10": pd.to_numeric(hourly.get("pm10", []), errors="coerce"),
                }
            )
            if df.empty:
                continue
            agg = (
                df.groupby("date", as_index=False)
                .agg(
                    pm2_5_mean=("pm2_5", "mean"),
                    pm2_5_max=("pm2_5", "max"),
                    pm10_mean=("pm10", "mean"),
                )
            )
            agg["station_id"] = station.station_id
            daily_frames.append(agg)
        if not daily_frames:
            return pd.DataFrame(
                columns=["date", "station_id", "pm2_5_mean", "pm2_5_max", "pm10_mean"]
            )
        return pd.concat(daily_frames, ignore_index=True)

    def fetch_unified_panel(
        self,
        stations: list[MonitoringStation],
        *,
        history_years: int = 3,
        forecast_days: int = 7,
        reference_date: date | None = None,
    ) -> pd.DataFrame:
        """Build a unified daily hydro-meteorological panel merging archive and forecasts."""
        today = reference_date or date.today()
        archive_start = today - timedelta(days=365 * history_years)
        # Open-Meteo archive lags by ~5 days; recent window is covered by forecast past_days=21.
        archive_end = today - timedelta(days=5)

        weather_hist = self.fetch_weather_archive(
            stations, start_date=archive_start, end_date=archive_end
        )
        weather_recent = self.fetch_weather_forecast(
            stations, past_days=21, forecast_days=forecast_days
        )
        weather = (
            pd.concat([weather_hist, weather_recent], ignore_index=True)
            .drop_duplicates(subset=["station_id", "date"], keep="last")
        )

        # Fetch historical flood in <=2-year chunks to keep response payloads snappy, then forecast window.
        flood_hist = self.fetch_flood(
            stations, start_date=archive_start, end_date=today - timedelta(days=1)
        )
        flood_recent = self.fetch_flood(stations, past_days=21, forecast_days=forecast_days)
        flood = (
            pd.concat([flood_hist, flood_recent], ignore_index=True)
            .drop_duplicates(subset=["station_id", "date"], keep="last")
        )

        air_daily = self.fetch_air_quality_daily(
            stations, past_days=21, forecast_days=forecast_days
        )

        panel = weather.merge(flood, on=["station_id", "date"], how="outer")
        panel = panel.merge(air_daily, on=["station_id", "date"], how="left")
        station_meta = pd.DataFrame(
            [
                {
                    "station_id": s.station_id,
                    "station_name": s.name,
                    "division": s.division,
                    "river_basin": s.river_basin,
                    "setting": s.setting,
                    "latitude": s.latitude,
                    "longitude": s.longitude,
                }
                for s in stations
            ]
        )
        panel = panel.merge(station_meta, on="station_id", how="left")
        panel["is_forecast"] = panel["date"] > pd.Timestamp(today)
        panel = panel.sort_values(["station_id", "date"]).reset_index(drop=True)
        return panel
