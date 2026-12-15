# Sales Forecasting with Linear Regression

A beginner-friendly project that forecasts weekly retail sales with **linear regression** in Python and scikit-learn. It was built for a presentation on machine learning and follows the full workflow: load, clean, split by time, train, evaluate, and forecast.

![Forecast chart](forecast.png)

## Goal

Use the week number as the only input to predict the weekly sales of one Walmart store, then see where a straight line works and where it fails.

## Dataset

- **Source:** Kaggle, [Walmart Dataset (Retail)](https://www.kaggle.com/datasets/rutuspatel/walmart-dataset-retail)
- **Content:** weekly sales of 45 Walmart stores, from February 2010 to October 2012 (6,435 rows, 8 columns)
- **Used here:** Store 1 only, which gives 143 weekly values

| Column | Meaning |
|---|---|
| `Store` | Store number |
| `Date` | Week of the sales (day-month-year) |
| `Weekly_Sales` | Sales of the store that week (the target) |
| `Holiday_Flag` | 1 if the week contains a public holiday, 0 otherwise |
| `Temperature` | Average temperature of the week |
| `Fuel_Price` | Fuel price in the region |
| `CPI` | Consumer Price Index (a measure of inflation) |
| `Unemployment` | Unemployment rate in the region (%) |

## Method

1. **Load** the CSV with `kagglehub` and `pandas`
2. **Prepare:** keep Store 1, convert `Date` to a real date type, sort by date, check for missing values
3. **Build X and y:** `X` is the week number (1 to 143), `y` is `Weekly_Sales`
4. **Split by time:** the first 80% of the weeks (114) for training and the last 20% (29) for testing, with no shuffling, so the model never sees the future
5. **Train** a `LinearRegression` model on the training weeks
6. **Evaluate** on the test weeks with MAE, RMSE and R²
7. **Forecast** the next 12 weeks (weeks 144 to 155) and plot the result

## Results

Equation found by the model:

```
sales = 1357.36 × week + 1,473,041
```

| Metric | Value | Meaning |
|---|---|---|
| MAE | about $93,000 | Average error per week (about 6% of weekly sales) |
| RMSE | about $113,000 | Like MAE, but penalizes large errors more |
| R² | about -1.01 | Worse than always predicting the average |

## What we learned

- The model captures a slight upward trend.
- It **misses the holiday spikes** (Thanksgiving and Christmas), so the forecast for the next 12 weeks stays flat even though they include holidays.
- The average error looks reasonable, but the negative R² shows that a straight line on time alone is not enough for seasonal data.

## Ideas to improve

- Add `Holiday_Flag`, the month, or last week's sales (a lag feature) as extra features
- Try models built for seasonality: SARIMA or Prophet
- Try tree-based models (Random Forest, XGBoost) or LSTMs

## How to run

```bash
git clone <your-repository-url>
cd <your-repository-folder>
pip install kagglehub pandas numpy scikit-learn matplotlib jupyter
jupyter notebook
```

Open the notebook and run the cells in order. The dataset is downloaded automatically with `kagglehub` on the first run (a Kaggle account may be required).

## Tech stack

Python, pandas, NumPy, scikit-learn, Matplotlib, Jupyter

## Notes

- Only one store and one input feature are used, to keep the example simple and easy to explain.
- The data is historical (2010 to 2012), so the "forecast" weeks are an exercise and not a real prediction of recent sales.
