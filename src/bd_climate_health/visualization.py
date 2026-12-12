"""Publication-grade early-warning and benchmark dashboards using Matplotlib."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from bd_climate_health.risk_indices import WHO_24H_PM25_GUIDELINE, StationAdvisory

TIER_COLORS = {
    "CRITICAL": "#b91c1c",
    "HIGH": "#ea580c",
    "MODERATE": "#d97706",
    "LOW": "#0d9488",
}


def render_early_warning_dashboard(
    advisories: list[StationAdvisory],
    panel: pd.DataFrame,
    backtest_report: dict[str, Any] | None,
    output_path: Path,
) -> Path:
    """Render a 2-panel summary PNG: station hazard scores & LightGBM/air-quality insight."""
    if not advisories:
        raise ValueError("No advisories provided to render dashboard.")

    ordered = sorted(advisories, key=lambda a: a.composite_risk_score)
    labels = [a.station_name for a in ordered]
    scores = [a.composite_risk_score for a in ordered]
    colors = [TIER_COLORS.get(a.risk_tier, "#475569") for a in ordered]

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.8), dpi=160)
    fig.patch.set_facecolor("#ffffff")

    # Panel A: Composite Risk Score across Bangladesh basins
    ax0 = axes[0]
    bars = ax0.barh(labels, scores, color=colors, height=0.62, edgecolor="#1e293b", linewidth=0.5)
    ax0.axvline(30, color="#94a3b8", linestyle="--", linewidth=0.9, label="Moderate (30)")
    ax0.axvline(55, color="#f97316", linestyle="--", linewidth=0.9, label="High (55)")
    ax0.axvline(75, color="#dc2626", linestyle="--", linewidth=0.9, label="Critical (75)")
    ax0.set_xlim(0, 108)
    ax0.set_xlabel("Composite Climate-Health Risk Score (0-100)")
    ax0.set_title("7-Day Multi-Hazard Risk Across Bangladesh Corridors", fontweight="bold")
    ax0.grid(axis="x", alpha=0.25)
    ax0.legend(loc="lower right", fontsize=8, frameon=True)

    for bar, adv in zip(bars, ordered, strict=True):
        ax0.text(
            bar.get_width() + 1.5,
            bar.get_y() + bar.get_height() / 2.0,
            f"{adv.composite_risk_score:.1f} ({adv.risk_tier})",
            va="center",
            fontsize=8.5,
            color="#0f172a",
        )

    # Panel B: Hazard domain decomposition OR PM2.5 + LightGBM summary
    ax1 = axes[1]
    y_pos = np.arange(len(ordered))
    w = 0.20
    ax1.barh(y_pos + 1.5 * w, [a.flood_score for a in ordered], height=w, label="Flood", color="#0284c7")
    ax1.barh(y_pos + 0.5 * w, [a.waterborne_wash_score for a in ordered], height=w, label="WASH Runoff", color="#0d9488")
    ax1.barh(y_pos - 0.5 * w, [a.dengue_suitability_score for a in ordered], height=w, label="Vector Climate", color="#ca8a04")
    ax1.barh(y_pos - 1.5 * w, [a.heat_air_score for a in ordered], height=w, label="Heat / PM2.5", color="#dc2626")
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels([a.station_id for a in ordered], fontsize=8)
    ax1.set_xlim(0, 105)
    ax1.set_xlabel("Domain Hazard Component Score (0-100)")
    ax1.set_title("Hazard Breakdown (WHO PM2.5 Guide = 15 ug/m^3)", fontweight="bold")
    ax1.grid(axis="x", alpha=0.25)
    ax1.legend(loc="lower right", fontsize=8, frameon=True)

    subtitle = "Sources: Open-Meteo GloFAS/Weather/CAMS + World Bank/WHO GHO"
    if backtest_report and backtest_report.get("benchmarks"):
        lgbm = next(
            (b for b in backtest_report["benchmarks"] if "LightGBM" in b["model_name"]),
            None,
        )
        if lgbm:
            subtitle += (
                f" | 3-day LightGBM NSE={lgbm['nse_m3s']:.3f}, "
                f"High-Flow ROC-AUC={lgbm['high_flow_roc_auc']}"
            )
    if not panel.empty and "pm2_5_mean" in panel.columns:
        max_pm = pd.to_numeric(panel[panel["is_forecast"]]["pm2_5_mean"], errors="coerce").max()
        if not np.isnan(max_pm):
            subtitle += f" | Peak forecast PM2.5={max_pm:.1f} ug/m^3 ({max_pm / WHO_24H_PM25_GUIDELINE:.1f}x WHO)"

    fig.suptitle(
        "Bangladesh Climate, River-Flood & Public-Health Early Warning",
        fontsize=13,
        fontweight="bold",
        y=0.98,
    )
    fig.text(0.5, 0.01, subtitle, ha="center", fontsize=8, color="#475569")
    plt.tight_layout(rect=[0, 0.04, 1, 0.94])

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=160)
    plt.close(fig)
    return output_path
