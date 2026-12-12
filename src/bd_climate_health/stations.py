"""Calibrated river-corridor monitoring stations across Bangladesh."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class MonitoringStation:
    """Represents a hydrological and meteorological monitoring point in Bangladesh."""

    station_id: str
    name: str
    division: str
    river_basin: str
    latitude: float
    longitude: float
    setting: str  # "urban" or "rural"


DEFAULT_STATIONS: tuple[MonitoringStation, ...] = (
    MonitoringStation(
        station_id="jamuna_bahadurabad",
        name="Jamuna at Bahadurabad",
        division="Rangpur / Mymensingh",
        river_basin="Jamuna-Brahmaputra",
        latitude=25.175,
        longitude=89.675,
        setting="rural",
    ),
    MonitoringStation(
        station_id="teesta_kaunia",
        name="Teesta at Kaunia",
        division="Rangpur",
        river_basin="Teesta",
        latitude=25.775,
        longitude=89.425,
        setting="rural",
    ),
    MonitoringStation(
        station_id="surma_sylhet",
        name="Surma at Sylhet",
        division="Sylhet",
        river_basin="Surma-Meghna",
        latitude=24.975,
        longitude=91.825,
        setting="urban",
    ),
    MonitoringStation(
        station_id="padma_hardinge",
        name="Padma at Hardinge Bridge",
        division="Rajshahi / Khulna",
        river_basin="Ganges-Padma",
        latitude=24.025,
        longitude=88.975,
        setting="rural",
    ),
    MonitoringStation(
        station_id="padma_mawa",
        name="Padma at Mawa",
        division="Dhaka",
        river_basin="Lower Padma",
        latitude=23.425,
        longitude=90.275,
        setting="rural",
    ),
    MonitoringStation(
        station_id="dhaka_buriganga",
        name="Dhaka Metro Corridor",
        division="Dhaka",
        river_basin="Buriganga-Turag",
        latitude=23.825,
        longitude=90.425,
        setting="urban",
    ),
    MonitoringStation(
        station_id="meghna_bhairab",
        name="Meghna at Bhairab Bazar",
        division="Dhaka / Chattogram",
        river_basin="Upper Meghna",
        latitude=24.025,
        longitude=90.925,
        setting="rural",
    ),
    MonitoringStation(
        station_id="karnaphuli_ctg",
        name="Karnaphuli at Chattogram",
        division="Chattogram",
        river_basin="Karnaphuli-SE Hills",
        latitude=22.425,
        longitude=91.875,
        setting="urban",
    ),
    MonitoringStation(
        station_id="rupsha_khulna",
        name="Rupsha at Khulna",
        division="Khulna",
        river_basin="Southwest Delta",
        latitude=22.825,
        longitude=89.525,
        setting="urban",
    ),
)


def get_stations(station_ids: list[str] | None = None) -> list[MonitoringStation]:
    """Return all default stations or a filtered subset preserving order."""
    if not station_ids:
        return list(DEFAULT_STATIONS)
    by_id = {station.station_id: station for station in DEFAULT_STATIONS}
    unknown = [sid for sid in station_ids if sid not in by_id]
    if unknown:
        raise ValueError(f"Unknown station_id(s): {', '.join(unknown)}")
    return [by_id[sid] for sid in station_ids]
