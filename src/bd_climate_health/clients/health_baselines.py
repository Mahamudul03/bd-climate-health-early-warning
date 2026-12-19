"""World Bank and WHO Global Health Observatory baseline API clients for Bangladesh."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

from bd_climate_health.clients.http import ApiClientError, CachedHttpClient

WORLD_BANK_URL_TEMPLATE = (
    "https://api.worldbank.org/v2/country/{country}/indicator/{indicator}"
)
WHO_GHO_URL_TEMPLATE = "https://ghoapi.azureedge.net/api/{indicator}"

WORLD_BANK_INDICATORS: dict[str, str] = {
    "wash_mortality_per_100k": "SH.STA.WASH.P5",
    "safely_managed_water_pct": "SH.H2O.SMDW.ZS",
    "basic_water_pct": "SH.H2O.BASW.ZS",
    "basic_sanitation_pct": "SH.STA.BASS.ZS",
    "hospital_beds_per_1k": "SH.MED.BEDS.ZS",
    "under5_mortality_per_1k": "SH.DYN.MORT",
    "annual_pm25_ug_m3": "EN.ATM.PM25.MC.M3",
    "population_total": "SP.POP.TOTL",
}

WHO_GHO_INDICATORS: dict[str, str] = {
    "who_safely_managed_water_pct": "WSH_WATER_SAFELY_MANAGED",
    "who_basic_sanitation_pct": "WSH_SANITATION_BASIC",
    "who_basic_hygiene_pct": "WSH_HYGIENE_BASIC",
    "who_malaria_confirmed_cases": "MALARIA_CONF_CASES",
    "who_pm25_ug_m3": "SDGPM25",
}


@dataclass(frozen=True)
class IndicatorObservation:
    """Single latest non-null indicator record from World Bank or WHO GHO."""

    source: str
    indicator_code: str
    label: str
    year: int
    value: float
    dimension: str = "TOTAL"


@dataclass(frozen=True)
class HealthBaselineSnapshot:
    """Country and urban/rural WASH + health baseline metrics for Bangladesh."""

    country: str
    observations: dict[str, IndicatorObservation]

    def wash_vulnerability_index(self, setting: str = "rural") -> float:
        """Compute normalized [0, 1] WASH vulnerability factor for urban or rural corridors."""
        dim = "URB" if setting.lower() == "urban" else "RUR"
        water_key = f"who_safely_managed_water_pct_{dim}"
        sanit_key = f"who_basic_sanitation_pct_{dim}"
        hyg_key = f"who_basic_hygiene_pct_{dim}"

        water_obs = self.observations.get(water_key) or self.observations.get(
            "wb_safely_managed_water_pct"
        )
        sanit_obs = self.observations.get(sanit_key) or self.observations.get(
            "wb_basic_sanitation_pct"
        )
        hyg_obs = self.observations.get(hyg_key) or self.observations.get(
            "who_basic_hygiene_pct_TOTL"
        )

        deficits: list[float] = []
        if water_obs is not None:
            deficits.append(max(0.0, 100.0 - water_obs.value) / 100.0)
        if sanit_obs is not None:
            deficits.append(max(0.0, 100.0 - sanit_obs.value) / 100.0)
        if hyg_obs is not None:
            deficits.append(max(0.0, 100.0 - hyg_obs.value) / 100.0)
        if not deficits:
            return 0.5
        return round(sum(deficits) / len(deficits), 4)

    def to_dict(self) -> dict[str, Any]:
        return {
            "country": self.country,
            "wash_vulnerability_rural": self.wash_vulnerability_index("rural"),
            "wash_vulnerability_urban": self.wash_vulnerability_index("urban"),
            "observations": {k: asdict(v) for k, v in self.observations.items()},
        }


class HealthBaselineClient:
    """Fetches structural WASH, air-pollution, and disease baselines for BGD."""

    def __init__(self, http: CachedHttpClient, *, country_iso3: str = "BGD") -> None:
        self.http = http
        self.country_iso3 = country_iso3

    def fetch_world_bank_indicator(
        self, alias: str, code: str
    ) -> IndicatorObservation | None:
        url = WORLD_BANK_URL_TEMPLATE.format(country=self.country_iso3, indicator=code)
        payload = self.http.get_json(url, params={"format": "json", "per_page": 25})
        if not isinstance(payload, list) or len(payload) < 2 or not payload[1]:
            return None
        valid_rows = [row for row in payload[1] if row.get("value") is not None]
        if not valid_rows:
            return None
        valid_rows.sort(key=lambda r: int(r["date"]), reverse=True)
        latest = valid_rows[0]
        return IndicatorObservation(
            source="World Bank",
            indicator_code=code,
            label=latest.get("indicator", {}).get("value", alias),
            year=int(latest["date"]),
            value=float(latest["value"]),
            dimension="TOTAL",
        )

    def fetch_who_gho_indicator(
        self, alias: str, code: str
    ) -> list[IndicatorObservation]:
        url = WHO_GHO_URL_TEMPLATE.format(indicator=code)
        payload = self.http.get_json(
            url, params={"$filter": f"SpatialDim eq '{self.country_iso3}'"}
        )
        rows = [
            row
            for row in payload.get("value", [])
            if row.get("NumericValue") is not None and row.get("TimeDim") is not None
        ]
        if not rows:
            return []

        by_dim: dict[str, dict[str, Any]] = {}
        for row in rows:
            dim = str(row.get("Dim1") or "TOTAL")
            suffix = dim.replace("RESIDENCEAREATYPE_", "") if dim else "TOTAL"
            year = int(row["TimeDim"])
            prev = by_dim.get(suffix)
            if prev is None or year > int(prev["TimeDim"]):
                by_dim[suffix] = row

        results: list[IndicatorObservation] = []
        for suffix, row in sorted(by_dim.items()):
            results.append(
                IndicatorObservation(
                    source="WHO GHO",
                    indicator_code=code,
                    label=alias,
                    year=int(row["TimeDim"]),
                    value=float(row["NumericValue"]),
                    dimension=suffix,
                )
            )
        return results

    def fetch_snapshot(self) -> HealthBaselineSnapshot:
        """Fetch all configured World Bank and WHO GHO baseline indicators."""
        observations: dict[str, IndicatorObservation] = {}
        for alias, code in WORLD_BANK_INDICATORS.items():
            try:
                obs = self.fetch_world_bank_indicator(alias, code)
            except ApiClientError:
                continue
            if obs is not None:
                observations[f"wb_{alias}"] = obs

        for alias, code in WHO_GHO_INDICATORS.items():
            try:
                indicator_observations = self.fetch_who_gho_indicator(alias, code)
            except ApiClientError:
                continue
            for obs in indicator_observations:
                key = alias if obs.dimension == "TOTAL" else f"{alias}_{obs.dimension}"
                observations[key] = obs

        return HealthBaselineSnapshot(
            country=self.country_iso3,
            observations=observations,
        )
