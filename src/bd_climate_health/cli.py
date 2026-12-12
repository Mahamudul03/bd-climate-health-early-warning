"""Command-line interface (`bd-ews`) for Bangladesh Climate-Health Early Warning."""

from __future__ import annotations

import json
from pathlib import Path

import click

from bd_climate_health.pipeline import EarlyWarningPipeline
from bd_climate_health.stations import get_stations


@click.group()
def cli() -> None:
    """Bangladesh Climate, Flood & Public-Health Early-Warning CLI."""


@cli.command("check-apis")
@click.option("--cache-dir", type=click.Path(path_type=Path), default=Path("data/cache"))
def check_apis_cmd(cache_dir: Path) -> None:
    """Probe Open-Meteo, World Bank, and WHO GHO APIs without keys."""
    pipeline = EarlyWarningPipeline(cache_dir=cache_dir, cache_ttl_seconds=0)
    status = pipeline.check_apis()
    click.echo(json.dumps(status, indent=2))


@cli.command("fetch")
@click.option("--years", type=int, default=3, show_default=True)
@click.option("--forecast-days", type=int, default=7, show_default=True)
@click.option("--output-dir", type=click.Path(path_type=Path), default=Path("artifacts"))
@click.option("--cache-dir", type=click.Path(path_type=Path), default=Path("data/cache"))
def fetch_cmd(years: int, forecast_days: int, output_dir: Path, cache_dir: Path) -> None:
    """Download and cache historical hydro-climate series and health baselines."""
    pipeline = EarlyWarningPipeline(cache_dir=cache_dir)
    panel, baselines = pipeline.fetch_data(history_years=years, forecast_days=forecast_days)
    output_dir.mkdir(parents=True, exist_ok=True)
    panel_path = output_dir / "hydro_climate_panel.csv"
    baseline_path = output_dir / "health_baselines.json"
    panel.to_csv(panel_path, index=False)
    baseline_path.write_text(json.dumps(baselines.to_dict(), indent=2), encoding="utf-8")
    click.echo(
        f"Saved {len(panel)} station-days across {panel['station_id'].nunique()} stations -> {panel_path}"
    )


@cli.command("train")
@click.option("--years", type=int, default=3, show_default=True)
@click.option("--horizon", type=int, default=3, show_default=True)
@click.option("--folds", type=int, default=3, show_default=True)
@click.option("--output-dir", type=click.Path(path_type=Path), default=Path("artifacts"))
@click.option("--cache-dir", type=click.Path(path_type=Path), default=Path("data/cache"))
def train_cmd(
    years: int, horizon: int, folds: int, output_dir: Path, cache_dir: Path
) -> None:
    """Run chronological walk-forward comparison: Persistence vs Ridge vs LightGBM."""
    pipeline = EarlyWarningPipeline(cache_dir=cache_dir)
    report = pipeline.run_training_benchmark(
        history_years=years, horizon_days=horizon, n_folds=folds, output_dir=output_dir
    )
    click.echo(json.dumps(report["benchmarks"], indent=2))


@cli.command("monitor")
@click.option("--years", type=int, default=3, show_default=True)
@click.option("--horizon", type=int, default=3, show_default=True)
@click.option("--folds", type=int, default=3, show_default=True)
@click.option("--output-dir", type=click.Path(path_type=Path), default=Path("artifacts"))
@click.option("--cache-dir", type=click.Path(path_type=Path), default=Path("data/cache"))
@click.option("--station", "station_ids", multiple=True, help="Optional subset of station_ids")
@click.option("--with-nasa/--no-nasa", default=True, show_default=True)
def monitor_cmd(
    years: int,
    horizon: int,
    folds: int,
    output_dir: Path,
    cache_dir: Path,
    station_ids: tuple[str, ...],
    with_nasa: bool,
) -> None:
    """Generate live 7-day risk advisories, LightGBM forecasts, brief, and PNG chart."""
    stations = get_stations(list(station_ids) if station_ids else None)
    pipeline = EarlyWarningPipeline(cache_dir=cache_dir, stations=stations)
    report = pipeline.run_monitor(
        history_years=years,
        horizon_days=horizon,
        n_folds=folds,
        output_dir=output_dir,
        include_nasa=with_nasa,
    )
    top = report["station_advisories"][0]
    click.echo(
        f"Generated advisory brief & dashboard -> {output_dir}. "
        f"Highest risk corridor: {top['station_name']} ({top['risk_tier']}, score={top['composite_risk_score']})"
    )


if __name__ == "__main__":
    cli()
