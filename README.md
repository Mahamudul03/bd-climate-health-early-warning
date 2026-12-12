# Bangladesh Climate, River-Flood & Public-Health Early-Warning Pipeline (`bd-ews`)

Reproducible Python pipeline integrating key-free open-source hydrological, meteorological, air-quality, and public-health APIs with statistical anomaly scoring and **Microsoft LightGBM** forecasting across 9 calibrated Bangladesh river corridors.

## Real-World Problem

Bangladesh experiences overlapping hydro-climatic health hazards across major river basins and urban corridors:

1. **Riverine Flood Surges** along the Jamuna, Teesta, Padma, Meghna, Surma, Buriganga, Karnaphuli, and Rupsha rivers.
2. **Waterborne & WASH Runoff Exposure** where heavy precipitation and flood exceedance intersect with drinking-water and sanitation deficits.
3. **Vector-Borne (*Aedes* / Dengue) Climate Suitability** driven by temperature, humidity, and lagged 14–21 day rainfall accumulation.
4. **Thermal Heat Stress & Respiratory PM2.5 Hazard** (winter air-quality spikes exceeding WHO 24-hour guidelines of 15 ug/m^3 and pre-monsoon heat stress).

## Verified Open-Source Data Sources (Zero Paid API Keys)

| Source | Endpoint | Cadence / Role |
|---|---|---|
| **Open-Meteo Flood API (GloFAS v4)** | `flood-api.open-meteo.com/v1/flood` | Multi-year historical + 7-day forecast river discharge (`m^3/s`) |
| **Open-Meteo Historical Archive & Forecast** | `archive-api.open-meteo.com`, `api.open-meteo.com` | Daily max/min temperature, apparent temp, humidity, precipitation (`Asia/Dhaka`) |
| **Open-Meteo Air Quality (CAMS)** | `air-quality-api.open-meteo.com/v1/air-quality` | Live & daily `PM2.5` and `PM10` (`ug/m^3`) |
| **NASA GIBS WMS (VIIRS / MODIS)** | `gibs.earthdata.nasa.gov/wms/epsg4326/best/wms.cgi` | Key-free daily True Color & SWIR/NIR false-color imagery (`Bands M11-I2-I1` / `7-2-1`) over Bangladesh for Python image processing |
| **NASA EONET v3 & NASA POWER** | `eonet.gsfc.nasa.gov`, `power.larc.nasa.gov` | Open regional disaster alerts and satellite surface solar irradiance / temperature |
| **World Bank Indicators API v2 (`BGD`)** | `api.worldbank.org/v2/country/BGD/indicator/*` | WASH mortality (`SH.STA.WASH.P5`), safe water (`SH.H2O.SMDW.ZS`), sanitation (`SH.STA.BASS.ZS`), hospital beds (`SH.MED.BEDS.ZS`), annual PM2.5 (`EN.ATM.PM25.MC.M3`), population (`SP.POP.TOTL`) |
| **WHO Global Health Observatory (GHO) OData (`BGD`)** | `ghoapi.azureedge.net/api/*` | Urban vs. rural disaggregated WASH baselines (`WSH_WATER_SAFELY_MANAGED`, `WSH_SANITATION_BASIC`, `WSH_HYGIENE_BASIC`), `MALARIA_CONF_CASES`, `SDGPM25` |

## Live Dashboard, NASA Image Processing & Multi-Account Portability

- **Continuous Updates on GitHub Pages:** [`.github/workflows/update-dashboard.yml`](.github/workflows/update-dashboard.yml) runs hourly (`cron: "0 * * * *"`) on GitHub Actions to refresh LightGBM models, NASA GIBS image segmentation (`valid swath`, `cloud/haze`, `SWIR/NIR water mask`, `Excess Green vegetation`, Sobel river edges), and static site deployment; `web/app.js` also polls CORS-open Open-Meteo feeds directly in the browser every 5 minutes.
- **Multi-Account / Fork Portability:** Zero secrets or hardcoded credentials required. See [CONTRIBUTING.md](CONTRIBUTING.md) and [`.devcontainer/devcontainer.json`](.devcontainer/devcontainer.json) to collaborate from another GitHub account, fork your own live observatory, or develop via GitHub Codespaces.

## Methodology & Leakage Controls

- **Causal Lagged Features:** Strictly backward-looking rolling windows (`3`, `7`, `14`, `21`, `30` days), discharge slopes (`diff1`, `diff3`), and cyclical seasonality (`day_of_year_sin`, `day_of_year_cos`). Forecast rows are masked from training targets so forecasted river flow never leaks into ground-truth labels.
- **Chronological Walk-Forward Evaluation:** Expanding-window folds separated by a strict `horizon_days` embargo gap. High-flow thresholds (`Q_{0.90}`) are estimated inside each training fold per station.
- **Model Comparison:** Benchmarks **Persistence Baseline**, **Statistical Ridge / Logistic Regression** (with one-hot station encoding), and **Microsoft LightGBM (`LGBMRegressor` + `LGBMClassifier`)** using `MAE`, `RMSE`, `Log-RMSE`, `R^2`, hydrological **Nash–Sutcliffe Efficiency (`NSE`)**, `ROC-AUC`, `PR-AUC`, and `Brier Score`.
- **Methodological Transparency:** Dengue and waterborne metrics represent hydro-meteorological and WASH **hazard/suitability proxies**, not clinical hospital case counts.

## Quick Start

```powershell
uv venv .venv --python 3.12
uv pip install --python .\.venv\Scripts\python.exe -e ".[dev]"

# Verify live public API reachability
.\.venv\Scripts\bd-ews check-apis

# Run chronological LightGBM backtest (Persistence vs Ridge vs LightGBM)
.\.venv\Scripts\bd-ews train --years 3 --horizon 3 --folds 3

# Generate 7-day multi-basin advisories, LightGBM 3-day forecasts, brief & PNG dashboard
.\.venv\Scripts\bd-ews monitor --years 3 --horizon 3 --output-dir artifacts
```

## Chronological Walk-Forward Benchmark (Verified 3-Year Run)

Evaluated across `9` Bangladesh stations (`9,837` labeled historical station-days, `4,401` out-of-time test rows across `3` expanding folds with a 3-day embargo gap):

| Model | MAE (m^3/s) | RMSE (m^3/s) | Log-RMSE | NSE | High-Flow ROC-AUC | PR-AUC |
|---|---:|---:|---:|---:|---:|---:|
| Persistence Baseline | 845.21 | 2191.42 | 0.1865 | 0.9842 | 0.9163 | 0.7193 |
| Statistical Ridge / Logistic | 703.61 | 1944.67 | 0.1706 | 0.9876 | 0.9752 | 0.8275 |
| Microsoft LightGBM | 719.13 | 2116.83 | 0.1580 | 0.9853 | 0.9536 | 0.7082 |

## Testing

```powershell
.\.venv\Scripts\python.exe -m pytest -v
.\.venv\Scripts\ruff.exe check src tests
```
