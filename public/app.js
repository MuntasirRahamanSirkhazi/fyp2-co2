const MODEL_ORDER = ['linear', 'xgboost', 'randomForest', 'ann', 'lstm', 'svr'];
const MODEL_LABELS = {
  linear: 'Linear Regression',
  randomForest: 'Random Forest',
  svr: 'Support Vector Regression',
  xgboost: 'XGBoost',
  ann: 'Artificial Neural Network',
  lstm: 'LSTM'
};
const COLORS = {
  linear: '#177b70',
  randomForest: '#de7445',
  svr: '#4e7ac7',
  xgboost: '#8a69b8',
  ann: '#c79b36',
  lstm: '#c75d82'
};

let dataset;
const state = { countryIndex: 0, year: 2035 };
const $ = (id) => document.getElementById(id);
const clamp = (value, min, max) => Math.min(max, Math.max(min, value));

function escapeHtml(value) {
  return String(value).replace(/[&<>'"]/g, (char) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', "'": '&#39;', '"': '&quot;' }[char]));
}

function formatNumber(value, digits = 1) {
  if (value === null || value === undefined || !Number.isFinite(value)) return '—';
  return new Intl.NumberFormat('en-US', { maximumFractionDigits: digits, minimumFractionDigits: digits }).format(value);
}

function formatMetric(value, type) {
  if (!Number.isFinite(value)) return '—';
  if (type === 'r2') return value.toFixed(4);
  if (type === 'mape') return `${formatNumber(value, 4)}%`;
  // Keep the error metrics readable while preserving enough precision for comparison.
  return formatNumber(value, 4);
}

function currentCountry() { return dataset.countries[state.countryIndex]; }
function currentSeries() { return dataset.series[currentCountry().code]; }

function setupControls() {
  const countries = dataset.countries;
  $('countryRange').max = String(countries.length - 1);
  $('countryRange').value = String(state.countryIndex);
  $('countryFirst').textContent = countries[0].country;
  $('countryLast').textContent = countries[countries.length - 1].country;
  $('countrySelect').innerHTML = countries.map((item, index) => `<option value="${index}">${escapeHtml(item.country)}</option>`).join('');
  $('countrySelect').value = String(state.countryIndex);
  $('yearRange').value = String(state.year);
  $('yearOutput').textContent = state.year;
  $('countryRange').addEventListener('input', (event) => {
    state.countryIndex = Number(event.target.value);
    $('countrySelect').value = String(state.countryIndex);
    render();
  });
  $('countrySelect').addEventListener('change', (event) => {
    state.countryIndex = Number(event.target.value);
    $('countryRange').value = String(state.countryIndex);
    render();
  });
  $('yearRange').addEventListener('input', (event) => {
    state.year = Number(event.target.value);
    render();
  });
}

function renderLegend() {
  $('legend').innerHTML = `<div class="legend-item"><span class="legend-actual"></span>Actual</div><div class="legend-item"><span class="legend-holdout"></span>Holdout check</div>${MODEL_ORDER.map((key) => `<div class="legend-item"><span class="legend-swatch" style="background:${COLORS[key]}"></span>${MODEL_LABELS[key]}</div>`).join('')}`;
}

function renderMetrics() {
  $('metricsBody').innerHTML = MODEL_ORDER.map((key) => {
    const metric = dataset.metrics[key];
    const best = key === dataset.bestModel.key;
    return `<tr class="${best ? 'best' : ''}"><td>${MODEL_LABELS[key]}${best ? '<span class="best-mark">BEST</span>' : ''}</td><td>${formatMetric(metric.mae, 'mae')}</td><td>${formatMetric(metric.mse, 'mse')}</td><td>${formatMetric(metric.rmse, 'rmse')}</td><td>${formatMetric(metric.mape, 'mape')}</td><td>${formatMetric(metric.r2, 'r2')}</td><td>${metric.count}</td></tr>`;
  }).join('');
  const metricLabels = {
    mae: 'MAE', mse: 'MSE', rmse: 'RMSE', mape: 'MAPE', r2: 'R²'
  };
  const groups = {};
  for (const [key, winner] of Object.entries(dataset.metricWinners || {})) {
    if (!groups[winner.label]) groups[winner.label] = [];
    groups[winner.label].push(metricLabels[key] || key);
  }
  const summary = Object.entries(groups).map(([label, metrics]) => `${label}: ${metrics.join(', ')}`).join(' · ');
  $('metricSummary').textContent = `Metric leaders — ${summary}.`;
}

function linePath(points, key, x, y) {
  let path = '';
  let open = false;
  for (const point of points) {
    const value = point[key];
    if (value === null || value === undefined || !Number.isFinite(value)) { open = false; continue; }
    const segment = `${x(point.year)},${y(value)}`;
    path += `${open ? 'L' : 'M'}${segment}`;
    open = true;
  }
  return path;
}

function niceCeil(value) {
  if (!Number.isFinite(value) || value <= 0) return 1;
  const exponent = Math.floor(Math.log10(value));
  const base = Math.pow(10, exponent);
  const fraction = value / base;
  const niceFraction = fraction <= 1 ? 1 : fraction <= 2 ? 2 : fraction <= 2.5 ? 2.5 : fraction <= 5 ? 5 : 10;
  return niceFraction * base;
}

function renderChart() {
  const series = currentSeries();
  const points = series.points.filter((point) => point.year <= state.year);
  const svg = $('forecastChart');
  const width = 1080;
  const height = 470;
  const margin = { left: 64, right: 24, top: 22, bottom: 48 };
  const plotWidth = width - margin.left - margin.right;
  const plotHeight = height - margin.top - margin.bottom;
  const years = points.map((point) => point.year);
  const firstYear = years[0];
  const lastYear = years[years.length - 1];
  const values = points.flatMap((point) => [
    point.actual,
    ...MODEL_ORDER.map((key) => point[key]),
    ...(point.validation ? MODEL_ORDER.map((key) => point.validation[key]) : [])
  ]).filter((value) => value !== null && Number.isFinite(value));
  const maxValue = niceCeil(Math.max(...values, 1) * 1.06);
  const minValue = 0;
  const x = (year) => margin.left + ((year - firstYear) / Math.max(1, lastYear - firstYear)) * plotWidth;
  const y = (value) => margin.top + (1 - (value - minValue) / Math.max(1, maxValue - minValue)) * plotHeight;
  const ticks = 5;
  let content = '';
  // Shaded forecast region + divider at the 2023 | 2024 boundary.
  const boundaryYear = 2023.5;
  if (lastYear >= 2024) {
    const bx = x(boundaryYear);
    content += `<rect class="chart-forecast-band" x="${bx}" y="${margin.top}" width="${(width - margin.right) - bx}" height="${plotHeight}"/>`;
  }
  // Horizontal grid lines + y-axis labels.
  for (let i = 0; i <= ticks; i += 1) {
    const value = (maxValue / ticks) * i;
    const yPosition = y(value);
    content += `<line class="chart-grid" x1="${margin.left}" x2="${width - margin.right}" y1="${yPosition}" y2="${yPosition}"/><text class="chart-axis-label" x="${margin.left - 12}" y="${yPosition + 3}" text-anchor="end">${formatNumber(value, value >= 100 ? 0 : 1)}</text>`;
  }
  if (lastYear >= 2024) {
    const bx = x(boundaryYear);
    content += `<line class="chart-divider" x1="${bx}" x2="${bx}" y1="${margin.top}" y2="${height - margin.bottom}"/>`;
    content += `<text class="chart-region-label" x="${bx + 7}" y="${margin.top + 13}" text-anchor="start">Forecast →</text>`;
    content += `<text class="chart-region-label dim" x="${bx - 7}" y="${margin.top + 13}" text-anchor="end">Actual</text>`;
  }
  // X-axis year labels.
  const yearStep = years.length > 14 ? 2 : 1;
  for (const year of years.filter((value) => value === firstYear || value === lastYear || (value - firstYear) % yearStep === 0)) {
    content += `<text class="chart-axis-label" x="${x(year)}" y="${height - 15}" text-anchor="middle">${year}</text>`;
  }
  content += `<line class="chart-grid" x1="${margin.left}" x2="${margin.left}" y1="${margin.top}" y2="${height - margin.bottom}"/>`;
  content += `<line class="chart-grid" x1="${margin.left}" x2="${width - margin.right}" y1="${height - margin.bottom}" y2="${height - margin.bottom}"/>`;
  // Forecast lines (dashed), then the actual line on top (solid).
  for (const key of MODEL_ORDER) content += `<path class="chart-line forecast" style="stroke:${COLORS[key]}" d="${linePath(points, key, x, y)}"/>`;
  content += `<path class="chart-line actual" d="${linePath(points, 'actual', x, y)}"/>`;
  // Backtest predictions are shown as dots only where the actual holdout is known.
  for (const point of points) {
    if (!point.validation) continue;
    for (const key of MODEL_ORDER) {
      const value = point.validation[key];
      if (value !== null && Number.isFinite(value)) content += `<circle class="chart-holdout-dot" cx="${x(point.year)}" cy="${y(value)}" r="4.2" fill="${COLORS[key]}"/>`;
    }
  }
  const lastActual = points.filter((point) => point.actual !== null).slice(-1)[0];
  if (lastActual) content += `<circle class="chart-dot" cx="${x(lastActual.year)}" cy="${y(lastActual.actual)}" r="4.4" fill="#19292e"/>`;
  const lastPoint = points[points.length - 1];
  for (const key of MODEL_ORDER) {
    if (lastPoint[key] !== null && Number.isFinite(lastPoint[key])) content += `<circle class="chart-dot" cx="${x(lastPoint.year)}" cy="${y(lastPoint[key])}" r="3.4" fill="${COLORS[key]}"/>`;
  }
  content += `<rect id="chartOverlay" x="${margin.left}" y="${margin.top}" width="${plotWidth}" height="${plotHeight}" fill="transparent"/>`;
  svg.innerHTML = content;
  $('chartOverlay').addEventListener('mousemove', (event) => {
    const rect = svg.getBoundingClientRect();
    const localX = ((event.clientX - rect.left) / rect.width) * width;
    const nearest = points.reduce((best, point) => Math.abs(x(point.year) - localX) < Math.abs(x(best.year) - localX) ? point : best, points[0]);
    const hoverValues = [nearest.actual, ...MODEL_ORDER.map((key) => nearest.validation ? nearest.validation[key] : nearest[key])].filter((value) => value !== null && Number.isFinite(value));
    showTooltip(nearest, x(nearest.year), y(hoverValues.length ? Math.max(...hoverValues) : 0));
  });
  $('chartOverlay').addEventListener('mouseleave', hideTooltip);
}

function showTooltip(point, chartX, chartY) {
  const tooltip = $('chartTooltip');
  const wrap = document.querySelector('.chart-wrap');
  const svg = $('forecastChart');
  const rect = svg.getBoundingClientRect();
  const scaledX = chartX / 1080 * rect.width;
  const scaledY = chartY / 470 * rect.height;
  const rows = [`<div class="tooltip-row"><span>Actual</span><span class="tooltip-value">${point.actual === null ? '—' : formatNumber(point.actual, 2)}</span></div>`];
  for (const key of MODEL_ORDER) {
    const value = point.validation ? point.validation[key] : point[key];
    rows.push(`<div class="tooltip-row"><span style="color:${COLORS[key]}">${MODEL_LABELS[key]}</span><span class="tooltip-value">${value === null || value === undefined ? '—' : formatNumber(value, 2)}</span></div>`);
  }
  tooltip.innerHTML = `<div class="tooltip-year">${point.year}${point.validation ? ' · holdout check' : ''}</div>${rows.join('')}`;
  tooltip.hidden = false;
  const left = clamp(scaledX + 10, 4, wrap.clientWidth - tooltip.offsetWidth - 4);
  const top = clamp(scaledY - tooltip.offsetHeight - 10, 4, wrap.clientHeight - tooltip.offsetHeight - 4);
  tooltip.style.left = `${left}px`;
  tooltip.style.top = `${top}px`;
}

function hideTooltip() { $('chartTooltip').hidden = true; }

function render() {
  const country = currentCountry();
  const series = currentSeries();
  const visiblePoints = series.points.filter((point) => point.year <= state.year);
  const latestActual = visiblePoints.filter((point) => point.actual !== null).slice(-1)[0];
  const finalPoint = visiblePoints[visiblePoints.length - 1];
  $('countryOutput').textContent = country.country;
  $('yearOutput').textContent = state.year;
  $('selectedCountrySummary').textContent = country.country;
  $('selectedYearSummary').textContent = `Forecast to ${state.year}`;
  $('kpiCountry').textContent = country.country;
  $('kpiCode').textContent = country.code;
  $('kpiBest').textContent = dataset.bestModel.label;
  $('kpiLatest').textContent = latestActual ? formatNumber(latestActual.actual, 1) : '—';
  $('kpiLatestDetail').textContent = latestActual ? `${latestActual.year} · million tonnes CO₂` : 'No actual value';
  $('chartTitle').textContent = `${country.country} emissions trajectory`;
  $('insightTitle').textContent = `${dataset.bestModel.label} leads`;
  const bestMetric = dataset.metrics[dataset.bestModel.key];
  const percentageLeader = dataset.metricWinners && dataset.metricWinners.mape ? dataset.metricWinners.mape.label : 'the percentage-error leader';
  const projected = finalPoint[dataset.bestModel.key];
  const change = latestActual && projected ? ((projected - latestActual.actual) / Math.max(.001, latestActual.actual)) * 100 : null;
  const validationPoints = visiblePoints.filter((point) => point.validation);
  const validationNote = validationPoints.length
    ? `The chart shows ${validationPoints.length} colored holdout dot${validationPoints.length === 1 ? '' : 's'} for this country.`
    : `No complete holdout dot is available for this country; model features end in ${series.featureThrough || 'an earlier year'} and the post-2023 lines are extrapolations.`;
  $('insightCopy').textContent = `Across ${bestMetric.count} holdout observations, ${dataset.bestModel.label} has the best average rank across the five selected metrics, with an RMSE of ${formatNumber(bestMetric.rmse, 1)} million tonnes and an R² of ${bestMetric.r2.toFixed(4)}. ${percentageLeader} has the lowest MAPE. ${validationNote} For ${country.country}, the primary model's ${state.year} projection is ${formatNumber(projected, 1)} million tonnes${change === null ? '.' : `, ${change >= 0 ? 'up' : 'down'} ${Math.abs(change).toFixed(1)}% from the latest actual.`}`;
  renderChart();
}

async function init() {
  try {
    const response = await fetch('/data.json');
    dataset = await response.json();
    $('coverageLabel').textContent = `${dataset.meta.countryCount} countries · ${dataset.meta.rowCount.toLocaleString()} aligned rows`;
    $('dataNote').textContent = `${dataset.meta.rowCount.toLocaleString()} complete country-year records across ${dataset.meta.countryCount} countries were aligned by country code and year. The model panel uses ${dataset.meta.years.trainThrough} as the training cutoff and ${dataset.meta.years.testFrom}–${dataset.meta.years.lastActual} as the time-aware holdout. The five selected metrics are calculated from the supplied CSVs. Sector and transport values were converted to ${dataset.meta.unit}.`;
    setupControls();
    renderLegend();
    renderMetrics();
    render();
  } catch (error) {
    document.body.innerHTML = `<main style="padding:40px;font-family:Arial;color:#19292e"><h1>Unable to load the forecast data</h1><p>${escapeHtml(error.message)}</p><p>Run <code>npm run build</code> before starting the server.</p></main>`;
  }
}

init();
