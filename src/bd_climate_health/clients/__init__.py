"""Open-source API clients for Open-Meteo, NASA, World Bank, and WHO GHO."""

from __future__ import annotations

from bd_climate_health.clients.health_baselines import (
    HealthBaselineClient,
    HealthBaselineSnapshot,
    IndicatorObservation,
)
from bd_climate_health.clients.http import ApiClientError, CachedHttpClient
from bd_climate_health.clients.nasa import (
    EonetEventSummary,
    NasaClient,
    SatelliteLayerFetch,
)
from bd_climate_health.clients.open_meteo import OpenMeteoClient

__all__ = [
    "ApiClientError",
    "CachedHttpClient",
    "EonetEventSummary",
    "HealthBaselineClient",
    "HealthBaselineSnapshot",
    "IndicatorObservation",
    "NasaClient",
    "OpenMeteoClient",
    "SatelliteLayerFetch",
]
