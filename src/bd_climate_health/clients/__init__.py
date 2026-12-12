"""Open-source API clients for Open-Meteo, World Bank, and WHO GHO."""

from __future__ import annotations

from bd_climate_health.clients.health_baselines import (
    HealthBaselineClient,
    HealthBaselineSnapshot,
    IndicatorObservation,
)
from bd_climate_health.clients.http import ApiClientError, CachedHttpClient
from bd_climate_health.clients.open_meteo import OpenMeteoClient

__all__ = [
    "ApiClientError",
    "CachedHttpClient",
    "HealthBaselineClient",
    "HealthBaselineSnapshot",
    "IndicatorObservation",
    "OpenMeteoClient",
]
