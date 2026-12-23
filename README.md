# CO₂ Forecast Lab

An interactive country-level CO₂ forecasting dashboard built from the four supplied CSV files.

## Run it

From this folder:

```powershell
npm start
```

Then open <http://localhost:4173>.

If port 4173 is already occupied, the server automatically tries the next available port and prints the correct URL.

`npm start` rebuilds `public/data.json` from the four CSVs. By default it checks the current user's `Desktop`, then `Downloads`, and then a project `data` folder. To use another folder, set `DATA_DIR` before starting:

```powershell
$env:DATA_DIR = 'C:\path\to\datasets'
npm start
```

## Data and evaluation

- Join key: country code + year.
- Included years: 2013–2023.
- Training: 2013–2021.
- Temporal holdout: 2022–2023.
- Target: OWID `co2`, shown in million tonnes CO₂.
- Features: year, GDP, population, electricity and heat, transport, aviation, and industry.
- Sector, transport, and aviation source values are converted from tonnes to million tonnes.
- Only country-year rows complete across all four sources are included.
- Future feature values are extended using a recent five-year linear trend per country.
- Evaluation metrics: MAE, MSE, RMSE, MAPE and R².
- The chart uses colored dots for known holdout predictions and dashed lines for unobserved future years; countries with incomplete recent features are identified in the readout.

The six model implementations are self-contained so the project has no runtime package dependency. The forest and boosted-tree models use regression trees, SVR uses an RBF epsilon-loss optimizer, the ANN is a dense tanh network, and LSTM uses a small recurrent cell trained with backpropagation through time.

## Computed results

The current aligned panel contains 1,137 rows across 136 countries. Metrics are computed at build time from the supplied CSVs using the 2022–2023 temporal holdout; the six models are not replaced by a pre-entered result table. Linear Regression is the recommended model:

| Model | MAE | MSE | RMSE | MAPE (%) | R² |
|---|---:|---:|---:|---:|---:|
| Linear Regression | 26.4746 | 4,968.9593 | 70.4908 | 17.4510 | 0.9968 |
| Random Forest | 27.8219 | 20,948.9739 | 144.7376 | 10.3987 | 0.9864 |
| XGBoost | 56.8183 | 119,890.4342 | 346.2520 | 14.4418 | 0.9223 |
| SVR | 133.4860 | 478,020.0483 | 691.3899 | 70.5172 | 0.6900 |
| ANN | 193.2683 | 1,194,638.1825 | 1,092.9951 | 36.0971 | 0.2253 |
| LSTM | 332.6516 | 1,799,135.9199 | 1,341.3187 | 296.0272 | -0.0455 |

Linear Regression wins MAE, MSE, RMSE and R². Random Forest wins only MAPE. MAPE is reported for comparison with past research, but it can be misleading for countries with small emissions. The selected model is based on the average rank across these five metrics.
