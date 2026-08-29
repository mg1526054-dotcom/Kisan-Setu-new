/**
 * KisanSetu — Client Frontend Application Logic
 * Pre-Harvest Crop Price Forecasting & Market Intelligence
 */

const cropSelect = document.getElementById("crop-select");
const marketSelect = document.getElementById("market-select");
const dateInput = document.getElementById("date-select");
const forecastBtn = document.getElementById("forecast-btn");
const btnSpinner = document.getElementById("btn-spinner");
const btnIcon = document.getElementById("btn-icon");
const btnText = document.getElementById("btn-text");

const resultSection = document.getElementById("result-section");
const emptyState = document.getElementById("empty-state");
const errorState = document.getElementById("error-state");
const errorMessage = document.getElementById("error-message");

let priceChart = null;
let currentHistoryData = [];
let currentTimeframeWeeks = 52;

const CROP_ICONS = {
  "Potato": "🥔",
  "Onion": "🧅",
  "Tomato": "🍅",
  "Soybean": "🌱",
  "Cotton": "🌾",
};

/**
 * Calculates a default target date (7 days ahead).
 */
function getDefaultTargetDate(daysAhead = 7) {
  const d = new Date();
  d.setDate(d.getDate() + daysAhead);
  return d.toISOString().slice(0, 10);
}

dateInput.value = getDefaultTargetDate(7);

/**
 * Generic JSON fetcher with error normalization.
 */
async function fetchJSON(url, options = {}) {
  const res = await fetch(url, options);
  if (!res.ok) {
    const body = await res.json().catch(() => ({}));
    throw new Error(body.detail || `Server error: HTTP ${res.status}`);
  }
  return res.json();
}

/**
 * Load crop list from API and populate dropdown.
 */
async function loadCrops() {
  const crops = await fetchJSON("/api/crops");
  cropSelect.innerHTML = crops
    .map(c => {
      const icon = CROP_ICONS[c.name] || "🌿";
      return `<option value="${c.id}" data-name="${c.name}">${icon} ${c.name}</option>`;
    })
    .join("");

  if (crops.length > 0) {
    await loadMarkets(crops[0].name);
  }
}

/**
 * Load markets filtered by selected crop.
 */
async function loadMarkets(cropName) {
  const markets = await fetchJSON(`/api/markets?crop=${encodeURIComponent(cropName)}`);
  marketSelect.innerHTML = markets
    .map(m => `<option value="${m.id}" data-name="${m.name}">📍 ${m.name} (${m.district})</option>`)
    .join("");
}

// Crop selection change updates markets
cropSelect.addEventListener("change", async () => {
  const selectedCropName = cropSelect.selectedOptions[0]?.getAttribute("data-name") || cropSelect.options[cropSelect.selectedIndex].text;
  await loadMarkets(selectedCropName);
  updateActivePreset();
});

marketSelect.addEventListener("change", () => {
  updateActivePreset();
});

/**
 * Quick scenario preset buttons.
 */
document.querySelectorAll(".preset-chip").forEach(chip => {
  chip.addEventListener("click", async () => {
    document.querySelectorAll(".preset-chip").forEach(c => c.classList.remove("active"));
    chip.classList.add("active");

    const targetCrop = chip.getAttribute("data-crop");
    const targetMarket = chip.getAttribute("data-market");

    // Select crop
    for (let opt of cropSelect.options) {
      if (opt.getAttribute("data-name") === targetCrop || opt.text.includes(targetCrop)) {
        cropSelect.value = opt.value;
        break;
      }
    }

    // Refresh markets and select market
    await loadMarkets(targetCrop);
    for (let opt of marketSelect.options) {
      if (opt.getAttribute("data-name") === targetMarket || opt.text.includes(targetMarket)) {
        marketSelect.value = opt.value;
        break;
      }
    }

    // Trigger forecast immediately
    await getForecast();
  });
});

/**
 * Quick date offset chips (+1W, +2W, +1M).
 */
document.querySelectorAll(".date-chip").forEach(chip => {
  chip.addEventListener("click", () => {
    const days = parseInt(chip.getAttribute("data-offset"), 10);
    dateInput.value = getDefaultTargetDate(days);
  });
});

/**
 * Update active preset styling based on dropdown values.
 */
function updateActivePreset() {
  const selectedCrop = cropSelect.selectedOptions[0]?.getAttribute("data-name");
  const selectedMarket = marketSelect.selectedOptions[0]?.getAttribute("data-name");

  document.querySelectorAll(".preset-chip").forEach(chip => {
    const chipCrop = chip.getAttribute("data-crop");
    const chipMarket = chip.getAttribute("data-market");
    if (chipCrop === selectedCrop && (!selectedMarket || chipMarket === selectedMarket)) {
      chip.classList.add("active");
    } else {
      chip.classList.remove("active");
    }
  });
}

/**
 * Display error banner.
 */
function showError(message) {
  errorMessage.textContent = message;
  errorState.classList.remove("hidden");
  resultSection.classList.add("hidden");
  emptyState.classList.add("hidden");
}

/**
 * Render explainable SHAP price driver cards.
 */
function renderDrivers(drivers) {
  const list = document.getElementById("drivers-list");
  if (!drivers || drivers.length === 0) {
    list.innerHTML = `<p class="panel-hint">No significant price drivers detected for this horizon.</p>`;
    return;
  }

  list.innerHTML = drivers
    .map(d => {
      const isUp = d.direction === "upward";
      const icon = isUp ? "📈" : "📉";
      const sign = d.contribution > 0 ? "+" : "-";
      const impactFormatted = `${sign}₹${Math.abs(Math.round(d.contribution))}/q`;

      return `
        <div class="driver-item ${d.direction}">
          <div class="driver-icon-badge">${icon}</div>
          <div class="driver-body">
            <div class="driver-header">
              <span class="driver-title">${d.friendly_name.charAt(0).toUpperCase() + d.friendly_name.slice(1)}</span>
              <span class="driver-impact-pill">${impactFormatted}</span>
            </div>
            <p class="driver-sentence">${d.sentence}</p>
          </div>
        </div>
      `;
    })
    .join("");
}

/**
 * Render walk-forward validation & model health cards.
 */
function renderMetrics(metrics) {
  const grid = document.getElementById("metrics-grid");
  const items = [
    { label: "Model MAE", value: `₹${metrics.model_mae}` },
    { label: "Model MAPE", value: `${metrics.model_mape_pct}%` },
    { label: "80% Coverage", value: `${metrics.range_coverage_pct}%` },
    { label: "Baseline MAE", value: `₹${metrics.baseline_mae}` },
    { label: "Baseline MAPE", value: `${metrics.baseline_mape_pct}%` },
    { label: "Test Horizon", value: `${metrics.n_test} wks` },
  ];

  grid.innerHTML = items
    .map(
      i => `
      <div class="metric-stat-box">
        <div class="metric-stat-val">${i.value}</div>
        <div class="metric-stat-label">${i.label}</div>
      </div>
    `
    )
    .join("");
}

/**
 * Load and render recent logged forecasts from database.
 */
async function loadRecentLogs() {
  const container = document.getElementById("recent-logs-list");
  try {
    const logs = await fetchJSON("/api/recent_forecasts?limit=4");
    if (!logs || logs.length === 0) {
      container.innerHTML = `<p class="panel-hint">No recent inquiries yet.</p>`;
      return;
    }

    container.innerHTML = logs
      .map(l => {
        const icon = CROP_ICONS[l.crop] || "🌾";
        const riskClass = l.risk_level.toLowerCase();
        return `
          <div class="recent-log-row">
            <div class="recent-log-meta">
              <span class="recent-crop-icon">${icon}</span>
              <div>
                <div class="recent-crop-name">${l.crop}</div>
                <div class="recent-market-name">${l.market} · ${l.target_date}</div>
              </div>
            </div>
            <div style="text-align: right;">
              <div class="recent-log-price">₹${Math.round(l.predicted_min)} – ₹${Math.round(l.predicted_max)}</div>
              <span class="risk-badge ${riskClass}" style="font-size: 10px; padding: 1px 6px;">${l.risk_level} Risk</span>
            </div>
          </div>
        `;
      })
      .join("");
  } catch (e) {
    container.innerHTML = `<p class="panel-hint">Recent inquiries log unavailable.</p>`;
  }
}

/**
 * Interactive Dual-Axis Chart with Timeframe Filtering.
 */
async function renderChart(cropId, marketId) {
  currentHistoryData = await fetchJSON(`/api/history?crop_id=${cropId}&market_id=${marketId}`);
  updateChartDisplay();
}

function updateChartDisplay() {
  if (!currentHistoryData || currentHistoryData.length === 0) return;

  const sliceCount = Math.min(currentTimeframeWeeks, currentHistoryData.length);
  const recent = currentHistoryData.slice(-sliceCount);

  const labels = recent.map(h => h.date);
  const modal = recent.map(h => h.modal_price);
  const min = recent.map(h => h.min_price);
  const max = recent.map(h => h.max_price);
  const arrivals = recent.map(h => h.arrivals_qty);

  const ctx = document.getElementById("price-chart").getContext("2d");
  if (priceChart) priceChart.destroy();

  priceChart = new Chart(ctx, {
    type: "line",
    data: {
      labels,
      datasets: [
        {
          label: "Modal Mandi Price",
          data: modal,
          borderColor: "#2D6A4F",
          backgroundColor: "rgba(45, 106, 79, 0.12)",
          fill: true,
          tension: 0.3,
          pointRadius: 1,
          pointHoverRadius: 5,
          borderWidth: 2.5,
          yAxisID: "y",
        },
        {
          label: "Daily High Bound",
          data: max,
          borderColor: "#E5A93C",
          borderDash: [4, 4],
          pointRadius: 0,
          borderWidth: 1.5,
          tension: 0.3,
          yAxisID: "y",
        },
        {
          label: "Daily Low Bound",
          data: min,
          borderColor: "#52B788",
          borderDash: [4, 4],
          pointRadius: 0,
          borderWidth: 1.5,
          tension: 0.3,
          yAxisID: "y",
        },
        {
          type: "bar",
          label: "Mandi Arrivals (q)",
          data: arrivals,
          backgroundColor: "rgba(180, 200, 190, 0.28)",
          hoverBackgroundColor: "rgba(45, 106, 79, 0.4)",
          borderRadius: 2,
          yAxisID: "y1",
        },
      ],
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      interaction: {
        mode: "index",
        intersect: false,
      },
      plugins: {
        legend: {
          position: "bottom",
          labels: {
            boxWidth: 12,
            font: { family: "'Outfit', sans-serif", size: 12 },
            color: "#2D3A30",
          },
        },
        tooltip: {
          backgroundColor: "rgba(10, 31, 18, 0.92)",
          titleFont: { family: "'Outfit', sans-serif", size: 13 },
          bodyFont: { family: "'Outfit', sans-serif", size: 12 },
          padding: 10,
          cornerRadius: 8,
          callbacks: {
            label: function (context) {
              let label = context.dataset.label || "";
              if (label) label += ": ";
              if (context.parsed.y !== null) {
                if (context.dataset.yAxisID === "y1") {
                  label += `${context.parsed.y.toLocaleString()} quintals`;
                } else {
                  label += `₹${context.parsed.y.toLocaleString()}/q`;
                }
              }
              return label;
            },
          },
        },
      },
      scales: {
        x: {
          grid: { color: "rgba(0, 0, 0, 0.04)" },
          ticks: {
            maxTicksLimit: 8,
            font: { family: "'Outfit', sans-serif", size: 11 },
            color: "#57685B",
          },
        },
        y: {
          type: "linear",
          display: true,
          position: "left",
          grid: { color: "rgba(0, 0, 0, 0.05)" },
          ticks: {
            callback: v => `₹${v}`,
            font: { family: "'Outfit', sans-serif", size: 11 },
            color: "#2D6A4F",
          },
        },
        y1: {
          type: "linear",
          display: true,
          position: "right",
          grid: { drawOnChartArea: false },
          ticks: {
            callback: v => `${v >= 1000 ? (v / 1000).toFixed(1) + "k" : v} q`,
            font: { family: "'Outfit', sans-serif", size: 10 },
            color: "#88998C",
          },
        },
      },
    },
  });
}

/**
 * Timeframe switcher listeners.
 */
document.querySelectorAll(".chart-time-filter .filter-chip").forEach(btn => {
  btn.addEventListener("click", () => {
    document.querySelectorAll(".chart-time-filter .filter-chip").forEach(b => b.classList.remove("active"));
    btn.classList.add("active");
    currentTimeframeWeeks = parseInt(btn.getAttribute("data-weeks"), 10);
    updateChartDisplay();
  });
});

/**
 * Main Forecast Generation Workflow.
 */
async function getForecast() {
  errorState.classList.add("hidden");
  emptyState.classList.add("hidden");

  forecastBtn.disabled = true;
  btnSpinner.classList.remove("hidden");
  btnIcon.classList.add("hidden");
  btnText.textContent = "Computing Forecast…";

  try {
    const cropId = parseInt(cropSelect.value, 10);
    const marketId = parseInt(marketSelect.value, 10);
    const targetDate = dateInput.value;

    if (!cropId || !marketId) {
      throw new Error("Please select both a crop and a destination mandi.");
    }

    const forecast = await fetchJSON("/api/forecast", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ crop_id: cropId, market_id: marketId, target_date: targetDate }),
    });

    // Populate Risk & Confidence
    const riskTag = document.getElementById("risk-tag");
    const riskClass = forecast.risk_level.toLowerCase();
    riskTag.className = `risk-badge ${riskClass}`;
    riskTag.textContent = `Risk: ${forecast.risk_level}`;

    const confPct = Math.round(forecast.confidence * 100);
    document.getElementById("confidence-text").textContent = `${confPct}%`;
    document.getElementById("confidence-bar").style.width = `${confPct}%`;

    // Populate Hero Range & Labels
    document.getElementById("forecast-label").textContent =
      `Predicted Mandi Price · ${forecast.crop} @ ${forecast.market} (${forecast.target_date})`;

    const minRounded = Math.round(forecast.predicted_min).toLocaleString();
    const maxRounded = Math.round(forecast.predicted_max).toLocaleString();
    document.getElementById("forecast-range").textContent = `${minRounded} – ${maxRounded}`;

    const medianRounded = Math.round(forecast.predicted_median).toLocaleString();
    document.getElementById("median-price-text").textContent = `₹${medianRounded} / quintal`;

    // Advisory & Disclaimers
    document.getElementById("advisory-text").textContent = forecast.advisory;
    document.getElementById("disclaimer-text").textContent = forecast.disclaimer;

    // Render Sub-components
    renderDrivers(forecast.drivers);
    renderMetrics(forecast.model_metrics);
    await renderChart(cropId, marketId);
    await loadRecentLogs();

    resultSection.classList.remove("hidden");
  } catch (err) {
    showError(err.message || "An error occurred while generating the forecast.");
  } finally {
    forecastBtn.disabled = false;
    btnSpinner.classList.add("hidden");
    btnIcon.classList.remove("hidden");
    btnText.textContent = "Generate Forecast";
  }
}

forecastBtn.addEventListener("click", getForecast);

// Initialize application on load
(async function init() {
  try {
    await loadCrops();
    await loadRecentLogs();
  } catch (err) {
    showError(err.message || "Failed to connect to backend service.");
  }
})();
