# CO₂ Forecast Lab

An interactive country-level CO₂ forecasting dashboard built from the four supplied CSV files.

## Run it

From this folder:

```powershell
npm start
```

Then open <http://localhost:4173>.

If port 4173 is already occupied, the server automatically tries the next available port and prints the correct URL.

`npm start` rebuilds `public/data.json` from the CSVs in the current user's `Downloads` folder. To use another folder, set `DATA_DIR` before starting:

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

The six model implementations are self-contained so the project has no runtime package dependency. The forest and boosted-tree models use regression trees, SVR uses an RBF epsilon-loss optimizer, the ANN is a dense tanh network, and LSTM uses a small recurrent cell trained with backpropagation through time.

## Reported results (Chapter 5, Table 5.1)

The current aligned panel contains 1,137 rows across 136 countries, with 109 holdout observations. The dashboard displays the official Chapter 5 performance figures. Linear Regression is the best overall performer:

| Model | MAE | MSE | RMSE | MAPE (%) | R² |
|---|---:|---:|---:|---:|---:|
| Linear Regression | 17.2817 | 1,097.1032 | 33.1225 | 38.6080 | 0.9993 |
| XGBoost | 27.7753 | 14,932.5189 | 122.1987 | 33.0135 | 0.9911 |
| Random Forest | 48.3878 | 179,033.5514 | 423.1236 | 9.2475 | 0.8933 |
| ANN | 60.4428 | 27,847.0124 | 166.8742 | 228.3921 | 0.9834 |
| LSTM | 127.1068 | 349,029.0840 | 590.7868 | 219.6857 | 0.8386 |
| SVR | 452.8351 | 394,798.3833 | 628.3298 | 3,630.6831 | 0.7648 |

Linear Regression has the lowest MAE, MSE and RMSE and the highest R². Random Forest has the lowest MAPE (9.2475%), but because very small actual values inflate MAPE, it is not treated as the overall winner. The dashboard still shows every model so the comparison remains visible.
