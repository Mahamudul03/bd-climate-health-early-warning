"""Remote-sensing image processing on live NASA GIBS Bangladesh imagery."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import ndimage

from bd_climate_health.clients.nasa import BANGLADESH_BBOX, SatelliteLayerFetch
from bd_climate_health.risk_indices import StationAdvisory
from bd_climate_health.stations import MonitoringStation
from bd_climate_health.visualization import TIER_COLORS


@dataclass(frozen=True)
class StationSatelliteSample:
    """Optical water/vegetation/cloud metrics extracted within ~30 km of a station."""

    station_id: str
    station_name: str
    local_water_pct: float
    local_vegetation_pct: float
    local_cloud_haze_pct: float


@dataclass(frozen=True)
class SatelliteImageAnalysis:
    """Summary of automated optical segmentation on live NASA GIBS imagery."""

    true_color_layer: str
    true_color_date: str
    false_color_layer: str
    false_color_date: str
    bbox: tuple[float, float, float, float]
    image_width: int
    image_height: int
    valid_coverage_pct: float
    cloud_haze_pct: float
    total_surface_water_pct: float
    inland_surface_water_pct: float
    vegetation_cover_pct: float
    water_edge_density_pct: float
    station_samples: list[StationSatelliteSample]
    composite_image_path: str

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["station_samples"] = [asdict(s) for s in self.station_samples]
        return payload


def latlon_to_pixel(
    latitude: float,
    longitude: float,
    *,
    width: int,
    height: int,
    bbox: tuple[float, float, float, float] = BANGLADESH_BBOX,
) -> tuple[int, int]:
    """Convert geographic coordinates to (x, y) pixel indices on an EPSG:4326 raster."""
    lon_min, lat_min, lon_max, lat_max = bbox
    x = int(np.clip((longitude - lon_min) / (lon_max - lon_min) * (width - 1), 0, width - 1))
    # Image y=0 corresponds to northern edge (lat_max).
    y = int(np.clip((lat_max - latitude) / (lat_max - lat_min) * (height - 1), 0, height - 1))
    return x, y


def segment_satellite_masks(
    true_color_rgb: np.ndarray,
    false_color_rgb: np.ndarray,
) -> dict[str, np.ndarray]:
    """Segment valid swath, opaque clouds/fog, surface water, and green vegetation.

    - Cloud / thick fog mask uses high luminance + low chroma on True Color.
    - Surface water mask exploits strong SWIR absorption (low Red channel) and low NIR
      reflectance in NASA VIIRS Bands M11-I2-I1 and MODIS 7-2-1 false-color composites.
    - Vegetation vigor uses NIR-minus-SWIR contrast (`G - R`) across clear land pixels.
    """
    tc = true_color_rgb.astype(np.float32) / 255.0
    fc = false_color_rgb.astype(np.float32) / 255.0

    valid_mask = np.any(true_color_rgb > 8, axis=-1) & np.any(false_color_rgb > 8, axis=-1)

    tc_max = np.max(tc, axis=-1)
    tc_min = np.min(tc, axis=-1)
    tc_mean = np.mean(tc, axis=-1)
    chroma = tc_max - tc_min
    cloud_haze_mask = valid_mask & (tc_mean > 0.70) & (chroma < 0.18)

    # In VIIRS M11-I2-I1 & MODIS 7-2-1, water strongly absorbs SWIR (R) and NIR (G)
    fc_r, fc_g, fc_b = fc[..., 0], fc[..., 1], fc[..., 2]
    clear_mask = valid_mask & (~cloud_haze_mask)
    water_mask = clear_mask & (fc_r < 0.16) & (fc_g < 0.48) & (fc_b >= fc_g * 0.90)

    # Dense green vegetation reflects NIR (G) much higher than SWIR (R)
    nir_swir_diff = fc_g - fc_r
    vegetation_mask = clear_mask & (~water_mask) & (fc_g > 0.40) & (nir_swir_diff > 0.18)

    # Spatial Sobel edge gradient on binary water mask detects river/coastline boundaries
    grad_y = ndimage.sobel(water_mask.astype(np.float32), axis=0)
    grad_x = ndimage.sobel(water_mask.astype(np.float32), axis=1)
    edge_mask = clear_mask & (np.hypot(grad_x, grad_y) > 0.8)

    return {
        "valid_mask": valid_mask,
        "cloud_haze_mask": cloud_haze_mask,
        "water_mask": water_mask,
        "vegetation_mask": vegetation_mask,
        "edge_mask": edge_mask,
    }


def analyze_and_render_satellite_imagery(
    true_color: SatelliteLayerFetch,
    false_color: SatelliteLayerFetch,
    stations: list[MonitoringStation],
    advisories: list[StationAdvisory],
    output_path: Path,
) -> SatelliteImageAnalysis:
    """Process NASA GIBS imagery, sample 9 station corridors, and save 3-panel PNG."""
    tc_rgb = true_color.rgb_array
    fc_rgb = false_color.rgb_array
    height, width, _ = tc_rgb.shape

    masks = segment_satellite_masks(tc_rgb, fc_rgb)
    valid_mask = masks["valid_mask"]
    valid_count = max(int(np.sum(valid_mask)), 1)

    # Split Bay of Bengal coastal waters (southern ~24% of bbox, lat < ~22.0 N) vs inland basins
    lat_min, lat_max = BANGLADESH_BBOX[1], BANGLADESH_BBOX[3]
    inland_row_cutoff = int((lat_max - 22.0) / (lat_max - lat_min) * height)
    inland_mask = valid_mask.copy()
    inland_mask[inland_row_cutoff:, :] = False
    inland_count = max(int(np.sum(inland_mask)), 1)

    # Sample ~15 px radius (~30 km) window around each station
    radius = 15
    station_samples: list[StationSatelliteSample] = []
    for station in stations:
        cx, cy = latlon_to_pixel(
            station.latitude, station.longitude, width=width, height=height
        )
        y0, y1 = max(0, cy - radius), min(height, cy + radius + 1)
        x0, x1 = max(0, cx - radius), min(width, cx + radius + 1)
        patch_valid = max(int(np.sum(valid_mask[y0:y1, x0:x1])), 1)
        station_samples.append(
            StationSatelliteSample(
                station_id=station.station_id,
                station_name=station.name,
                local_water_pct=round(float(np.sum(masks["water_mask"][y0:y1, x0:x1]) / patch_valid * 100.0), 1),
                local_vegetation_pct=round(float(np.sum(masks["vegetation_mask"][y0:y1, x0:x1]) / patch_valid * 100.0), 1),
                local_cloud_haze_pct=round(float(np.sum(masks["cloud_haze_mask"][y0:y1, x0:x1]) / patch_valid * 100.0), 1),
            )
        )

    # Build RGB classification overlay map
    seg_img = (tc_rgb * 0.35).astype(np.uint8)
    seg_img[masks["vegetation_mask"]] = np.array([34, 197, 94], dtype=np.uint8)
    seg_img[masks["water_mask"]] = np.array([14, 116, 224], dtype=np.uint8)
    seg_img[masks["edge_mask"]] = np.array([56, 189, 248], dtype=np.uint8)
    seg_img[masks["cloud_haze_mask"]] = np.array([241, 245, 249], dtype=np.uint8)

    adv_by_id = {adv.station_id: adv for adv in advisories}

    fig, axes = plt.subplots(1, 3, figsize=(15, 5.2), dpi=160)
    fig.patch.set_facecolor("#ffffff")

    panels = [
        (axes[0], tc_rgb, f"NASA True Color\n({true_color.layer_name.split('_')[0]} {true_color.acquisition_date})"),
        (axes[1], fc_rgb, f"False-Color Hydrology (SWIR/NIR)\n({false_color.layer_name.split('_')[0]} {false_color.acquisition_date})"),
        (axes[2], seg_img, "Processed Surface Segmentation\n(Blue=Water, Green=Veg, White=Cloud/Haze)"),
    ]

    for idx, (ax, img, title) in enumerate(panels):
        ax.imshow(img)
        ax.set_title(title, fontsize=10, fontweight="bold")
        ax.set_xticks([])
        ax.set_yticks([])
        if idx in (0, 2):
            for station in stations:
                sx, sy = latlon_to_pixel(
                    station.latitude, station.longitude, width=width, height=height
                )
                adv = adv_by_id.get(station.station_id)
                color = TIER_COLORS.get(adv.risk_tier, "#facc15") if adv else "#facc15"
                ax.scatter([sx], [sy], s=55, c=color, edgecolors="#ffffff", linewidths=1.2, zorder=5)
                if idx == 0:
                    short_tag = (
                        "Padma-H"
                        if station.station_id == "padma_hardinge"
                        else "Padma-M"
                        if station.station_id == "padma_mawa"
                        else station.station_id.split("_")[0].title()
                    )
                    ax.text(
                        sx + 7,
                        sy + 3,
                        short_tag,
                        fontsize=7,
                        color="#ffffff",
                        fontweight="bold",
                        bbox={"boxstyle": "round,pad=0.15", "facecolor": "#0f172a", "alpha": 0.65, "edgecolor": "none"},
                    )

    valid_pct = round(float(np.mean(valid_mask) * 100.0), 1)
    cloud_pct = round(float(np.sum(masks["cloud_haze_mask"]) / valid_count * 100.0), 1)
    total_water_pct = round(float(np.sum(masks["water_mask"]) / valid_count * 100.0), 1)
    inland_water_pct = round(float(np.sum(masks["water_mask"][inland_mask]) / inland_count * 100.0), 1)
    veg_pct = round(float(np.sum(masks["vegetation_mask"]) / valid_count * 100.0), 1)
    edge_pct = round(float(np.sum(masks["edge_mask"]) / valid_count * 100.0), 1)

    fig.suptitle(
        "NASA Earth Observation Satellite Image Processing over Bangladesh (BBOX: 88.0E-92.7E, 20.5N-26.7N)",
        fontsize=12,
        fontweight="bold",
        y=0.98,
    )
    fig.text(
        0.5,
        0.015,
        f"Valid Swath={valid_pct}% | Cloud/Haze={cloud_pct}% | Inland Surface Water={inland_water_pct}% | Vegetation Proxy={veg_pct}%",
        ha="center",
        fontsize=8.5,
        color="#334155",
    )
    plt.tight_layout(rect=[0, 0.04, 1, 0.93])

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=160)
    plt.close(fig)

    return SatelliteImageAnalysis(
        true_color_layer=true_color.layer_name,
        true_color_date=true_color.acquisition_date,
        false_color_layer=false_color.layer_name,
        false_color_date=false_color.acquisition_date,
        bbox=BANGLADESH_BBOX,
        image_width=width,
        image_height=height,
        valid_coverage_pct=valid_pct,
        cloud_haze_pct=cloud_pct,
        total_surface_water_pct=total_water_pct,
        inland_surface_water_pct=inland_water_pct,
        vegetation_cover_pct=veg_pct,
        water_edge_density_pct=edge_pct,
        station_samples=station_samples,
        composite_image_path=str(output_path),
    )
