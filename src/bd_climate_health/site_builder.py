"""Assemble static GitHub Pages bundle from web templates and pipeline artifacts."""

from __future__ import annotations

import shutil
from pathlib import Path


def build_site(
    *,
    web_dir: Path,
    artifacts_dir: Path,
    output_dir: Path,
) -> Path:
    """Copy dashboard HTML/CSS/JS alongside generated JSON reports and PNG visuals."""
    if not web_dir.exists():
        raise FileNotFoundError(f"Web template directory not found: {web_dir}")

    output_dir.mkdir(parents=True, exist_ok=True)
    for asset_name in ("index.html", "styles.css", "app.js"):
        src = web_dir / asset_name
        if src.exists():
            shutil.copy2(src, output_dir / asset_name)

    data_dir = output_dir / "data"
    images_dir = output_dir / "images"
    data_dir.mkdir(parents=True, exist_ok=True)
    images_dir.mkdir(parents=True, exist_ok=True)

    report_json = artifacts_dir / "early_warning_report.json"
    if report_json.exists():
        shutil.copy2(report_json, data_dir / "early_warning_report.json")

    for png_name in (
        "bd_early_warning_dashboard.png",
        "nasa_bangladesh_composite.png",
    ):
        png_src = artifacts_dir / png_name
        if png_src.exists():
            shutil.copy2(png_src, images_dir / png_name)

    # Disable Jekyll processing on GitHub Pages so assets serve cleanly.
    (output_dir / ".nojekyll").write_text("", encoding="utf-8")
    return output_dir
