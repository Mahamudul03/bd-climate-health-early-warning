/* Live browser telemetry + server snapshot renderer for Bangladesh Observatory */

const STATIONS = [
  { id: "jamuna_bahadurabad", name: "Jamuna at Bahadurabad", basin: "Jamuna-Brahmaputra", lat: 25.175, lon: 89.675 },
  { id: "teesta_kaunia", name: "Teesta at Kaunia", basin: "Teesta", lat: 25.775, lon: 89.425 },
  { id: "surma_sylhet", name: "Surma at Sylhet", basin: "Surma-Meghna", lat: 24.975, lon: 91.825 },
  { id: "padma_hardinge", name: "Padma at Hardinge Bridge", basin: "Ganges-Padma", lat: 24.025, lon: 88.975 },
  { id: "padma_mawa", name: "Padma at Mawa", basin: "Lower Padma", lat: 23.425, lon: 90.275 },
  { id: "dhaka_buriganga", name: "Dhaka Metro Corridor", basin: "Buriganga-Turag", lat: 23.825, lon: 90.425 },
  { id: "meghna_bhairab", name: "Meghna at Bhairab Bazar", basin: "Upper Meghna", lat: 24.025, lon: 90.925 },
  { id: "karnaphuli_ctg", name: "Karnaphuli at Chattogram", basin: "Karnaphuli-SE Hills", lat: 22.425, lon: 91.875 },
  { id: "rupsha_khulna", name: "Rupsha at Khulna", basin: "Southwest Delta", lat: 22.825, lon: 89.525 },
];

let countdownSeconds = 300;
let refreshIntervalSeconds = 300;
let latestServerReport = null;

function createCell(text, className = "") {
  const td = document.createElement("td");
  td.textContent = text;
  if (className) td.className = className;
  return td;
}

function updateDhakaClock() {
  const el = document.getElementById("dhaka-clock");
  try {
    const now = new Date();
    const dhaka = now.toLocaleString("en-GB", { timeZone: "Asia/Dhaka", hour12: false });
    el.textContent = `Dhaka (GMT+6): ${dhaka}`;
  } catch {
    el.textContent = `UTC: ${new Date().toISOString().slice(0, 19).replace("T", " ")}`;
  }
}

function inferDefaultRepoSlug() {
  const saved = localStorage.getItem("bd_ews_repo_slug");
  if (saved && saved.includes("/")) return saved;
  const host = window.location.hostname || "";
  const parts = (window.location.pathname || "/").split("/").filter(Boolean);
  if (host.endsWith(".github.io") && parts.length > 0) {
    return `${host.split(".")[0]}/${parts[0]}`;
  }
  return "Mahamudul03/bd-climate-health-early-warning";
}

function renderRepoLinks(slug) {
  const container = document.getElementById("repo-links");
  container.replaceChildren();
  const base = `https://github.com/${slug}`;
  const items = [
    ["Repository Home", base],
    ["Run Manual Update (Actions)", `${base}/actions/workflows/update-dashboard.yml`],
    ["Open in Codespaces", `https://github.com/codespaces/new?repo=${encodeURIComponent(slug)}`],
    ["Fork to Another Account", `${base}/fork`],
    ["Collaborator Access Settings", `${base}/settings/access`],
  ];
  for (const [label, href] of items) {
    const a = document.createElement("a");
    a.textContent = label;
    a.href = href;
    a.target = "_blank";
    a.rel = "noopener noreferrer";
    container.appendChild(a);
  }
}

function renderKpis(report) {
  const grid = document.getElementById("kpi-grid");
  grid.replaceChildren();
  const advs = report.station_advisories || [];
  const top = advs[0];
  const sat = report.nasa_earth_observation?.satellite_analysis;
  const eonetCount = (report.nasa_earth_observation?.regional_eonet_events || []).length;
  const lgbm = (report.model_benchmark?.benchmarks || []).find((b) =>
    b.model_name.includes("LightGBM")
  );

  const cards = [
    {
      label: "Top Risk Corridor",
      value: top ? `${top.risk_tier} (${top.composite_risk_score})` : "--",
      sub: top ? `${top.station_name} · ${top.primary_driver}` : "Awaiting data",
    },
    {
      label: "NASA GIBS Inland Water / Veg",
      value: sat ? `${sat.inland_surface_water_pct}% / ${sat.vegetation_cover_pct}%` : "--",
      sub: sat ? `${sat.true_color_date} (${sat.cloud_haze_pct}% cloud)` : "No imagery metadata",
    },
    {
      label: "South Asia NASA EONET Events",
      value: String(eonetCount),
      sub: eonetCount === 0 ? "No active open cyclone/flood event" : "Open hazard(s) detected",
    },
    {
      label: "LightGBM 3-Day Flow Skill",
      value: lgbm ? `NSE ${lgbm.nse_m3s} | LogRMSE ${lgbm.log_rmse}` : "--",
      sub: lgbm ? `High-flow ROC-AUC ${lgbm.high_flow_roc_auc}` : "",
    },
  ];

  for (const c of cards) {
    const div = document.createElement("div");
    div.className = "kpi-card";
    const lbl = document.createElement("div");
    lbl.className = "kpi-label";
    lbl.textContent = c.label;
    const val = document.createElement("div");
    val.className = "kpi-value";
    val.textContent = c.value;
    const sub = document.createElement("div");
    sub.className = "kpi-sub";
    sub.textContent = c.sub;
    div.append(lbl, val, sub);
    grid.appendChild(div);
  }
}

function renderServerSections(report) {
  latestServerReport = report;
  renderKpis(report);

  document.getElementById("model-meta").textContent =
    `Server pipeline refreshed: ${report.generated_at} · World Bank Rural/Urban WASH Vulnerability: ` +
    `${report.health_baselines?.wash_vulnerability_rural} / ${report.health_baselines?.wash_vulnerability_urban}`;
  document.getElementById("disclaimer-text").textContent = report.disclaimer || "";

  // NASA Satellite Metadata + Samples
  const nasa = report.nasa_earth_observation || {};
  const sat = nasa.satellite_analysis;
  const nasaMeta = document.getElementById("nasa-meta");
  if (sat) {
    nasaMeta.textContent =
      `True Color: ${sat.true_color_layer} (${sat.true_color_date}) · False-Color: ${sat.false_color_layer} ` +
      `(${sat.false_color_date}) · Swath Coverage: ${sat.valid_coverage_pct}%`;
    const satBody = document.querySelector("#sat-table tbody");
    satBody.replaceChildren();
    for (const row of sat.station_samples || []) {
      const tr = document.createElement("tr");
      tr.append(
        createCell(row.station_name),
        createCell(`${row.local_water_pct}%`),
        createCell(`${row.local_vegetation_pct}%`),
        createCell(`${row.local_cloud_haze_pct}%`)
      );
      satBody.appendChild(tr);
    }
  } else {
    nasaMeta.textContent = nasa.imagery_error || "NASA GIBS snapshot unavailable.";
  }

  // POWER + EONET
  const power = nasa.power_solar_summary || {};
  document.getElementById("power-summary").textContent = power.latest_date
    ? `NASA POWER Dhaka (${power.latest_date}): Solar Irradiance ${power.latest_solar_kwh_m2_day} kWh/m²/day, Surface T2M ${power.latest_t2m_c}°C`
    : "NASA POWER summary unavailable.";

  const eonetList = document.getElementById("eonet-list");
  eonetList.replaceChildren();
  const events = nasa.regional_eonet_events || [];
  if (events.length === 0) {
    const li = document.createElement("li");
    li.textContent = "No active open NASA EONET disaster alerts inside 5°N–32°N, 75°E–102°E.";
    eonetList.appendChild(li);
  } else {
    for (const ev of events) {
      const li = document.createElement("li");
      li.textContent = `[${ev.category}] ${ev.title} (${ev.event_date}) — ${ev.latitude}, ${ev.longitude}`;
      eonetList.appendChild(li);
    }
  }

  // Model benchmark table
  const benchBody = document.querySelector("#benchmark-table tbody");
  benchBody.replaceChildren();
  for (const row of report.model_benchmark?.benchmarks || []) {
    const tr = document.createElement("tr");
    tr.append(
      createCell(row.model_name),
      createCell(String(row.mae_m3s)),
      createCell(String(row.log_rmse)),
      createCell(String(row.nse_m3s)),
      createCell(String(row.high_flow_roc_auc ?? "--")),
      createCell(String(row.high_flow_pr_auc ?? "--"))
    );
    benchBody.appendChild(tr);
  }

  // 3-Day LightGBM Forecasts
  const fcBody = document.querySelector("#forecast-table tbody");
  fcBody.replaceChildren();
  for (const fc of report.lightgbm_3day_forecasts || []) {
    const predKey = Object.keys(fc).find((k) => k.startsWith("lgbm_pred_discharge_"));
    const probKey = Object.keys(fc).find((k) => k.startsWith("lgbm_high_flow_prob_"));
    const tr = document.createElement("tr");
    tr.append(
      createCell(fc.station_name),
      createCell(Number(fc.river_discharge).toFixed(2)),
      createCell(predKey ? Number(fc[predKey]).toFixed(2) : "--"),
      createCell(probKey ? `${(Number(fc[probKey]) * 100).toFixed(2)}%` : "--")
    );
    fcBody.appendChild(tr);
  }
}

async function fetchLiveTelemetry() {
  const statusEl = document.getElementById("live-status");
  statusEl.textContent = "Pulling live Open-Meteo Weather, Air Quality, and GloFAS Discharge...";
  const lats = STATIONS.map((s) => s.lat).join(",");
  const lons = STATIONS.map((s) => s.lon).join(",");

  const wxUrl =
    `https://api.open-meteo.com/v1/forecast?latitude=${lats}&longitude=${lons}` +
    `&daily=temperature_2m_max,precipitation_sum&forecast_days=1&timezone=Asia%2FDhaka`;
  const aqUrl =
    `https://air-quality-api.open-meteo.com/v1/air-quality?latitude=${lats}&longitude=${lons}` +
    `&current=pm2_5&timezone=Asia%2FDhaka`;
  const floodUrl =
    `https://flood-api.open-meteo.com/v1/flood?latitude=${lats}&longitude=${lons}` +
    `&daily=river_discharge&forecast_days=1`;

  try {
    const [wxRes, aqRes, flRes] = await Promise.all([
      fetch(wxUrl).then((r) => r.json()),
      fetch(aqUrl).then((r) => r.json()),
      fetch(floodUrl).then((r) => r.json()),
    ]);
    const wxList = Array.isArray(wxRes) ? wxRes : [wxRes];
    const aqList = Array.isArray(aqRes) ? aqRes : [aqRes];
    const flList = Array.isArray(flRes) ? flRes : [flRes];

    const pinned = localStorage.getItem("bd_ews_pinned_station") || "";
    const tbody = document.querySelector("#live-table tbody");
    tbody.replaceChildren();

    STATIONS.forEach((st, idx) => {
      const q = flList[idx]?.daily?.river_discharge?.[0];
      const tmax = wxList[idx]?.daily?.temperature_2m_max?.[0];
      const rain = wxList[idx]?.daily?.precipitation_sum?.[0];
      const pm25 = aqList[idx]?.current?.pm2_5;
      const ratio = typeof pm25 === "number" ? (pm25 / 15.0).toFixed(1) + "x" : "--";

      const tr = document.createElement("tr");
      if (st.id === pinned) tr.className = "pinned-row";
      tr.append(
        createCell(st.id === pinned ? `★ ${st.name}` : st.name),
        createCell(st.basin),
        createCell(typeof q === "number" ? q.toFixed(2) : "--"),
        createCell(typeof tmax === "number" ? tmax.toFixed(1) : "--"),
        createCell(typeof rain === "number" ? rain.toFixed(1) : "--"),
        createCell(typeof pm25 === "number" ? pm25.toFixed(1) : "--"),
        createCell(ratio, typeof pm25 === "number" && pm25 >= 75 ? "tier-HIGH" : "")
      );
      tbody.appendChild(tr);
    });

    const ts = new Date().toLocaleTimeString("en-GB", { timeZone: "Asia/Dhaka", hour12: false });
    statusEl.textContent = `Live browser feed synced at ${ts} (Asia/Dhaka) from Open-Meteo.`;
  } catch (err) {
    statusEl.textContent = `Live browser poll paused (${err.message}); showing latest server snapshot.`;
  }
}

async function init() {
  updateDhakaClock();
  setInterval(updateDhakaClock, 1000);

  const pinSelect = document.getElementById("station-pin");
  const noneOpt = document.createElement("option");
  noneOpt.value = "";
  noneOpt.textContent = "None";
  pinSelect.appendChild(noneOpt);
  for (const st of STATIONS) {
    const opt = document.createElement("option");
    opt.value = st.id;
    opt.textContent = st.name;
    pinSelect.appendChild(opt);
  }
  pinSelect.value = localStorage.getItem("bd_ews_pinned_station") || "";
  pinSelect.addEventListener("change", () => {
    localStorage.setItem("bd_ews_pinned_station", pinSelect.value);
    fetchLiveTelemetry();
  });

  const slugInput = document.getElementById("repo-slug-input");
  const defaultSlug = inferDefaultRepoSlug();
  slugInput.value = defaultSlug;
  renderRepoLinks(defaultSlug);

  document.getElementById("save-repo-btn").addEventListener("click", () => {
    const val = slugInput.value.trim();
    if (val.includes("/")) {
      localStorage.setItem("bd_ews_repo_slug", val);
      renderRepoLinks(val);
    }
  });

  const intervalSelect = document.getElementById("refresh-interval");
  const savedInterval = Number(localStorage.getItem("bd_ews_refresh_sec") || "300");
  if ([60, 300, 900].includes(savedInterval)) {
    refreshIntervalSeconds = savedInterval;
    countdownSeconds = savedInterval;
    intervalSelect.value = String(savedInterval);
  }
  intervalSelect.addEventListener("change", () => {
    refreshIntervalSeconds = Number(intervalSelect.value);
    countdownSeconds = refreshIntervalSeconds;
    localStorage.setItem("bd_ews_refresh_sec", String(refreshIntervalSeconds));
  });

  document.getElementById("refresh-now-btn").addEventListener("click", () => {
    countdownSeconds = refreshIntervalSeconds;
    fetchLiveTelemetry();
  });

  setInterval(() => {
    countdownSeconds -= 1;
    if (countdownSeconds <= 0) {
      countdownSeconds = refreshIntervalSeconds;
      fetchLiveTelemetry();
    }
    const mins = String(Math.floor(countdownSeconds / 60)).padStart(2, "0");
    const secs = String(countdownSeconds % 60).padStart(2, "0");
    document.getElementById("refresh-countdown").textContent = `Next live pull: ${mins}:${secs}`;
  }, 1000);

  try {
    const report = await fetch("data/early_warning_report.json", { cache: "no-store" }).then((r) =>
      r.json()
    );
    renderServerSections(report);
  } catch {
    document.getElementById("model-meta").textContent = "Server JSON snapshot not loaded yet.";
  }

  await fetchLiveTelemetry();
}

init();
