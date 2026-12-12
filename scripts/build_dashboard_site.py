#!/usr/bin/env python3
"""CLI script to assemble static GitHub Pages bundle from web/ and artifacts/."""

from __future__ import annotations

import argparse
from pathlib import Path

from bd_climate_health.site_builder import build_site


def main() -> None:
    parser = argparse.ArgumentParser(description="Build GitHub Pages dashboard bundle.")
    parser.add_argument("--web-dir", type=Path, default=Path("web"))
    parser.add_argument("--artifacts-dir", type=Path, default=Path("artifacts"))
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/site"))
    args = parser.parse_args()
    out = build_site(
        web_dir=args.web_dir,
        artifacts_dir=args.artifacts_dir,
        output_dir=args.output_dir,
    )
    print(f"Built GitHub Pages site bundle -> {out}")


if __name__ == "__main__":
    main()
