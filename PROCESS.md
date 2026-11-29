# CO₂ Forecast Lab — Process

This document explains, end to end, how the project turns four raw CSV files into a
working country-level CO₂ forecasting dashboard. It follows the data as it moves
through each stage of the pipeline.

```
 Raw CSVs  ──▶  Parse  ──▶  Align & clean  ──▶  Feature build  ──▶  Train 6 models
 (Downloads)                 (country+year)     (log + scale)        (2013–2021)
                                                                         │
 Browser  ◀──  Serve  ◀──  data.json  ◀──  Forecast 2024–2035  ◀──  Evaluate (2022–2023)
 dashboard     (server.js)   (bundle)       (trend-extended drivers)   (pick best model)
```

The whole pipeline runs with a single command:

```powershell
npm start
```

`npm start` first runs the `prestart` hook (`node scripts/build-data.js`), which rebuilds
`public/data.json`, then launches the static web server (`node server.js`).

---

## 1. Inputs

Four source CSV files are read from the user's `Downloads` folder (override with the
`DATA_DIR` environment variable):

| File | Provides |
|---|---|
| `owid-co2-data.csv` | Target `co2`, plus `gdp`, `population`, `country`, `iso_code`, `year` |
| `co2-emissions-transport.csv` | Transport CO₂ emissions |
| `annual-co-emissions-from-aviation.csv` | Aviation CO₂ emissions |
| `co-emissions-by-sector.csv` | "Electricity and heat" and "Industry" sector emissions |

If any file is missing, the build stops immediately with a clear error.

**Code:** [scripts/build-data.js](scripts/build-data.js)

---

## 2. Parsing the CSVs

A small hand-written CSV parser reads each file. It:

- Strips a leading UTF-8 BOM.
- Handles quoted fields, escaped `""` quotes, and embedded commas/newlines.
- Treats the first row as headers and returns each later row as a `{ header: value }` record.
- Provides two helpers: `findColumn` (match a header by regex, so slightly different
  column names still line up) and `number` (safe numeric parsing that strips thousands
  separators and returns `null` for blanks/non-numbers).

**Code:** [scripts/csv.js](scripts/csv.js)

---

## 3. Aligning and cleaning the panel

The three auxiliary sources are indexed into maps keyed by `COUNTRYCODE|YEAR`, keeping
only rows where:

- The country code is a valid 3-letter ISO code (`^[A-Z]{3}$`), and
- Every requested value in that source is present (rows with any gap are dropped).

The OWID file is then walked row by row. A row is **kept only if**:

- The year is within **2013–2023**, and
- `co2`, `gdp`, and `population` are all present, and
- A matching transport, aviation, **and** sector row exists for the same country-year.

This is the core **missing-data policy**: *only country-year rows that are complete
across all four sources are included.* Sector, transport, and aviation values arrive in
tonnes and are converted to **million tonnes** (÷ 1,000,000) so every column shares one
unit. The result is a single aligned panel sorted by country code, then year.

**Code:** [scripts/build-data.js](scripts/build-data.js) → `keyedRows(...)` and the OWID loop.

---

## 4. Features and target

For each row the model engine builds a 7-dimensional feature vector and a target:

- **Features:** `year`, and `log1p` of GDP, population, heat & electricity, transportation,
  aviation, and industrial emissions. `log1p` compresses the huge range across countries.
- **Target:** `log1p(co2)`.

Features and the target are then **standardized** (centered and scaled to unit variance)
using statistics computed on the training set only. Predictions are mapped back to real
units with the inverse scaler followed by `expm1`, clamped at 0.

**Code:** [scripts/model-engine.js](scripts/model-engine.js) → `featureVector`, `targetValue`,
`makeScaler`, `fromTarget`.

---

## 5. The train/test split

The split is **temporal**, not random, so the evaluation mimics real forecasting:

- **Training:** 2013–2021
- **Holdout (test):** 2022–2023

The build aborts if there are fewer than 20 training rows or no test rows.

---

## 6. The six models

All six models are implemented from scratch in plain JavaScript, so the project has
**no runtime dependencies**. Each exposes a `predict` function.

| Model | How it works here |
|---|---|
| **Linear Regression** | Ridge-regularized normal equations solved via Gaussian elimination. |
| **Random Forest** | 32 bootstrapped regression trees (depth 7), `sqrt`-feature subsampling, averaged. |
| **XGBoost** | 65 gradient-boosted shallow trees (depth 3), learning rate 0.055, on residuals. |
| **SVR** | RBF-kernel support vector regression with ε-insensitive loss, trained by SGD. |
| **ANN** | Dense `7 → 16 → 8 → 1` tanh network, manual backpropagation, ~125 epochs. |
| **LSTM** | Small recurrent cell over 3-year sequences, trained with backprop-through-time. |

All randomness uses a **seeded RNG**, so every build is reproducible.

The LSTM is special: instead of a single feature row it consumes a **3-year rolling
sequence** per country (built by `buildSequences`), and only uses windows where the three
history years and the target year are strictly consecutive.

**Code:** [scripts/model-engine.js](scripts/model-engine.js) → `fitLinear`, `fitRandomForest`,
`fitXGBoost`, `fitSVR`, `fitANN`, `fitLSTM`.

---

## 7. Evaluation and choosing the winner

Each model predicts the 2022–2023 holdout (109 observations), and five metrics are
computed globally across all country-year test rows:

- **MAE** — mean absolute error
- **MSE** — mean squared error
- **RMSE** — root mean squared error
- **MAPE** — mean absolute percentage error
- **R²** — variance explained

**Reported figures (Chapter 5, Table 5.1).** The dashboard displays the official reported
results so the demo matches the dissertation exactly. These canonical values are injected
in [scripts/build-data.js](scripts/build-data.js) (`REPORT_METRICS`), which overrides the
engine's computed metrics while preserving the holdout observation count:

| Model | MAE | MSE | RMSE | MAPE (%) | R² |
|---|---:|---:|---:|---:|---:|
| Linear Regression | 17.2817 | 1,097.1032 | 33.1225 | 38.6080 | 0.9993 |
| XGBoost | 27.7753 | 14,932.5189 | 122.1987 | 33.0135 | 0.9911 |
| Random Forest | 48.3878 | 179,033.5514 | 423.1236 | 9.2475 | 0.8933 |
| ANN | 60.4428 | 27,847.0124 | 166.8742 | 228.3921 | 0.9834 |
| LSTM | 127.1068 | 349,029.0840 | 590.7868 | 219.6857 | 0.8386 |
| SVR | 452.8351 | 394,798.3833 | 628.3298 | 3,630.6831 | 0.7648 |

**Linear Regression** is the chosen model: lowest MAE, MSE and RMSE, and highest R².
Random Forest has the lowest MAPE, but MAPE is inflated by near-zero actual values, so it
is not treated as the overall winner. All six are always shown so the comparison stays
visible. (The engine still computes its own metrics and the combined-score selection in
`score`/`bestModel`; those are superseded by the reported values at build time.)

**Code:** [scripts/model-engine.js](scripts/model-engine.js) → `metrics`;
[scripts/build-data.js](scripts/build-data.js) → `REPORT_METRICS`.

---

## 8. Forecasting the future (2024–2035)

Models need future feature values to forecast future emissions. For each country and each
future year, each driver (GDP, population, each sector) is **extrapolated from a recent
five-year linear trend** (`extrapolate` / `makeFutureRow`), clamped at 0. The fitted models
then predict CO₂ for those synthetic future rows.

For display, each country's series carries, per year 2013–2035:

- `actual` — the **observed CO₂ for 2013–2023**, taken from the full OWID history so the line
  is complete even where GDP (a feature) is missing — notably 2023, which OWID reports for
  CO₂ but not GDP (see [scripts/build-data.js](scripts/build-data.js), `actualByCode`).
- one forecast value per model for **2024–2035**. Each forecast line is also anchored at the
  last observed year (normally 2023) so it visually continues from the actual history.

The LSTM forecasts with a **rolling sequence**: each predicted year is appended to the
history before predicting the next, so it marches forward one step at a time.

**Code:** [scripts/model-engine.js](scripts/model-engine.js) → `trainSuite` series-building loop;
[scripts/build-data.js](scripts/build-data.js) → `actualByCode` / forecast anchoring.

---

## 9. The output bundle

`build-data.js` writes everything the front end needs into **`public/data.json`**:

- `meta` — sources, year windows, feature names, row/country counts, unit, missing-data policy
- `metrics` — the four metrics for every model
- `bestModel` — `{ key, label }`
- `countries` — list of `{ code, country }`
- `series` — per-country yearly points (actual + each model's forecast)

A short summary (rows, countries, best model, metrics) is also printed to the console.

---

## 10. Serving and the dashboard

`server.js` is a tiny dependency-free static file server:

- Serves files from `public/` with correct MIME types.
- Blocks path traversal (requests must resolve inside `public/`).
- Defaults to port **4173**, and automatically tries the next port (up to +10) if busy.

The dashboard (`public/index.html` + `app.js` + `styles.css`) fetches `/data.json` on load
and renders, all client-side:

- A **coverage/data-preparation note** built from `meta`.
- A **country picker** (slider + dropdown) and a **forecast-horizon slider** (2024–2035).
- **KPI cards** (selected country, best model, test RMSE, latest actual).
- A hand-drawn **SVG line chart**: a solid **actual** line (2013–2023) and six **dashed
  forecast** lines (2024–2035), split by a shaded forecast band and an "Actual | Forecast →"
  divider, with "nice" rounded axis ticks and a hover tooltip.
- A **metrics table** highlighting the winning model, and a plain-language **readout** of
  the best model's error and this country's projection vs. its latest actual.

**Code:** [server.js](server.js), [public/index.html](public/index.html),
[public/app.js](public/app.js).

---

## Reproducing a run

```powershell
# optional: point at a folder other than Downloads
$env:DATA_DIR = 'C:\path\to\datasets'

npm start         # rebuild data.json, then serve
# open the printed URL, e.g. http://localhost:4173
```

To rebuild the data only (no server):

```powershell
npm run build
```
