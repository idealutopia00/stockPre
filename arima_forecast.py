#!/usr/bin/env python3
"""
ARIMA Stock Market Forecasting (Refactored)
===========================================
Modernized version using statsmodels (latest ARIMA API) + pmdarima.

Original: Stock Market Forecasting ARIMA.ipynb
Target stock: ARCH CAPITAL GROUP (acgl.us.txt)
"""

import os
import json
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')  # headless backend
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import seaborn as sns
from statsmodels.tsa.stattools import adfuller
from statsmodels.tsa.seasonal import seasonal_decompose
from statsmodels.tsa.arima.model import ARIMA
from pmdarima import auto_arima
from sklearn.metrics import mean_squared_error, mean_absolute_error
import math

warnings.filterwarnings('ignore')
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, 'Data', 'Stocks', 'acgl.us.txt')
OUTPUT_DIR = os.path.join(BASE_DIR, 'outputs', 'arima')
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ---------------------------------------------------------------------------
# 1. Load Data
# ---------------------------------------------------------------------------
print("=" * 60)
print("ARIMA Stock Market Forecasting")
print("=" * 60)

dateparse = lambda dates: pd.to_datetime(dates, format='%Y-%m-%d')
stock_data = pd.read_csv(
    DATA_PATH, sep=',', index_col='Date',
    parse_dates=['Date'], date_parser=dateparse
).fillna(0)

print(f"Data shape: {stock_data.shape}")
print(f"Date range: {stock_data.index.min()} → {stock_data.index.max()}")
print(stock_data.head())

df_close = stock_data['Close']

# ---------------------------------------------------------------------------
# 2. EDA: Closing Price
# ---------------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(12, 5))
ax.plot(df_close.index, df_close.values, color='steelblue', linewidth=1.2)
ax.set_xlabel('Date')
ax.set_ylabel('Close Price (USD)')
ax.set_title('ARCH CAPITAL GROUP — Daily Closing Price')
ax.grid(True, alpha=0.3)
fig.tight_layout()
fig.savefig(os.path.join(OUTPUT_DIR, '01_close_price.png'), dpi=150)
plt.close(fig)
print("✓ Saved: 01_close_price.png")

# Distribution
fig, ax = plt.subplots(figsize=(10, 5))
df_close.plot(kind='kde', ax=ax, color='steelblue', linewidth=2)
ax.set_title('Close Price Distribution (KDE)')
ax.set_xlabel('Price (USD)')
ax.grid(True, alpha=0.3)
fig.tight_layout()
fig.savefig(os.path.join(OUTPUT_DIR, '02_price_distribution.png'), dpi=150)
plt.close(fig)
print("✓ Saved: 02_price_distribution.png")

# ---------------------------------------------------------------------------
# 3. Stationarity Test (ADF)
# ---------------------------------------------------------------------------
def test_stationarity(timeseries, title_suffix=''):
    """Run Augmented Dickey-Fuller test + plot rolling stats."""
    rolmean = timeseries.rolling(12).mean()
    rolstd = timeseries.rolling(12).std()

    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(timeseries.index, timeseries.values, color='steelblue', label='Original', linewidth=1)
    ax.plot(rolmean.index, rolmean.values, color='red', label='Rolling Mean (12)', linewidth=1.5)
    ax.plot(rolstd.index, rolstd.values, color='black', label='Rolling Std (12)', linewidth=1.5)
    ax.legend(loc='best')
    ax.set_title(f'Rolling Mean & Standard Deviation {title_suffix}')
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(OUTPUT_DIR, f'03_rolling_stats{title_suffix.replace(" ", "_")}.png'), dpi=150)
    plt.close(fig)

    adft = adfuller(timeseries.dropna(), autolag='AIC')
    output = pd.Series(
        adft[0:4],
        index=['Test Statistic', 'p-value', 'Lags Used', 'N Obs Used']
    )
    for key, val in adft[4].items():
        output[f'Critical Value ({key})'] = val

    print(f"\n--- ADF Test Results{title_suffix} ---")
    for k, v in output.items():
        print(f"  {k}: {v:.6f}" if isinstance(v, float) else f"  {k}: {v}")
    is_stationary = output['p-value'] < 0.05
    print(f"  → Stationary: {is_stationary}")
    return output, is_stationary

adf_result_raw, _ = test_stationarity(df_close, title_suffix='(Raw)')
print("✓ Saved: 03_rolling_stats_(Raw).png")

# ---------------------------------------------------------------------------
# 4. Seasonal Decomposition
# ---------------------------------------------------------------------------
print("\n--- Seasonal Decomposition ---")
result = seasonal_decompose(df_close, model='multiplicative', period=30)

fig, axes = plt.subplots(4, 1, figsize=(14, 10))
result.observed.plot(ax=axes[0], color='steelblue')
axes[0].set_ylabel('Observed')
axes[0].grid(True, alpha=0.3)
result.trend.plot(ax=axes[1], color='coral')
axes[1].set_ylabel('Trend')
axes[1].grid(True, alpha=0.3)
result.seasonal.plot(ax=axes[2], color='green')
axes[2].set_ylabel('Seasonal')
axes[2].grid(True, alpha=0.3)
result.resid.plot(ax=axes[3], color='gray')
axes[3].set_ylabel('Residual')
axes[3].grid(True, alpha=0.3)
fig.suptitle('Seasonal Decomposition (Multiplicative, freq=30)', fontsize=14)
fig.tight_layout()
fig.savefig(os.path.join(OUTPUT_DIR, '04_seasonal_decompose.png'), dpi=150)
plt.close(fig)
print("✓ Saved: 04_seasonal_decompose.png")

# ---------------------------------------------------------------------------
# 5. Log Transform & Moving Average
# ---------------------------------------------------------------------------
df_log = np.log(df_close)
moving_avg = df_log.rolling(12).mean()
std_dev = df_log.rolling(12).std()

fig, ax = plt.subplots(figsize=(12, 5))
ax.plot(df_log.index, df_log.values, color='steelblue', alpha=0.5, linewidth=0.8, label='Log Close')
ax.plot(moving_avg.index, moving_avg.values, color='red', linewidth=1.5, label='Moving Average (12)')
ax.plot(std_dev.index, std_dev.values, color='black', linewidth=1.5, label='Rolling Std (12)')
ax.legend(loc='best')
ax.set_title('Log-Transformed Close Price with Moving Average')
ax.grid(True, alpha=0.3)
fig.tight_layout()
fig.savefig(os.path.join(OUTPUT_DIR, '05_log_moving_avg.png'), dpi=150)
plt.close(fig)
print("✓ Saved: 05_log_moving_avg.png")

# ---------------------------------------------------------------------------
# 6. Train/Test Split (90/10)
# ---------------------------------------------------------------------------
train_data = df_log[3:int(len(df_log) * 0.9)]
test_data = df_log[int(len(df_log) * 0.9):]
print(f"\nTrain size: {len(train_data)}, Test size: {len(test_data)}")

fig, ax = plt.subplots(figsize=(12, 5))
ax.plot(train_data.index, train_data.values, 'green', label='Train Data', linewidth=1)
ax.plot(test_data.index, test_data.values, 'blue', label='Test Data', linewidth=1)
ax.legend(loc='best')
ax.set_title('Train / Test Split (Log Scale)')
ax.grid(True, alpha=0.3)
fig.tight_layout()
fig.savefig(os.path.join(OUTPUT_DIR, '06_train_test_split.png'), dpi=150)
plt.close(fig)
print("✓ Saved: 06_train_test_split.png")

# ---------------------------------------------------------------------------
# 7. Auto ARIMA — find optimal (p, d, q)
# ---------------------------------------------------------------------------
print("\n--- Auto ARIMA (finding optimal parameters) ---")
model_auto = auto_arima(
    train_data,
    start_p=0, start_q=0,
    test='adf',
    max_p=3, max_q=3,
    m=1,
    d=None,
    seasonal=False,
    start_P=0,
    D=0,
    trace=True,
    error_action='ignore',
    suppress_warnings=True,
    stepwise=True
)

print(f"\nBest model: ARIMA{model_auto.order}  (seasonal: {model_auto.seasonal_order})")
print(f"AIC: {model_auto.aic():.2f}")

# Diagnostics plot
fig = model_auto.plot_diagnostics(figsize=(14, 10))
fig.savefig(os.path.join(OUTPUT_DIR, '07_auto_arima_diagnostics.png'), dpi=150)
plt.close(fig)
print("✓ Saved: 07_auto_arima_diagnostics.png")

# ---------------------------------------------------------------------------
# 8. Fit ARIMA Model (modern API)
# ---------------------------------------------------------------------------
p, d, q = model_auto.order
print(f"\n--- Fitting ARIMA({p},{d},{q}) ---")

# Modern statsmodels ARIMA API — pass the original (non-differenced) series
# and specify the order including d
model = ARIMA(train_data, order=(p, d, q))
fitted = model.fit()
print(fitted.summary())

# ---------------------------------------------------------------------------
# 9. Forecast
# ---------------------------------------------------------------------------
n_forecast = len(test_data)
print(f"\n--- Forecasting {n_forecast} steps ---")

# Modern API: get_forecast() returns a ForecastResults object
forecast_result = fitted.get_forecast(steps=n_forecast)
fc = forecast_result.predicted_mean
conf_int = forecast_result.conf_int(alpha=0.05)  # 95% confidence

# Align indices
fc.index = test_data.index
conf_int.index = test_data.index

# ---------------------------------------------------------------------------
# 10. Plot Forecast
# ---------------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(14, 6))
ax.plot(train_data.index, train_data.values, color='green', label='Training Data', linewidth=1)
ax.plot(test_data.index, test_data.values, color='blue', label='Actual Price', linewidth=1.2)
ax.plot(fc.index, fc.values, color='orange', label='Predicted Price', linewidth=1.5, linestyle='--')
ax.fill_between(
    conf_int.index,
    conf_int.iloc[:, 0].values,
    conf_int.iloc[:, 1].values,
    color='gray', alpha=0.15, label='95% Confidence'
)
ax.legend(loc='upper left', fontsize=8)
ax.set_title(f'ARCH CAPITAL GROUP — ARIMA({p},{d},{q}) Stock Price Forecast')
ax.set_xlabel('Date')
ax.set_ylabel('Log Close Price')
ax.grid(True, alpha=0.3)
fig.tight_layout()
fig.savefig(os.path.join(OUTPUT_DIR, '08_forecast.png'), dpi=150)
plt.close(fig)
print("✓ Saved: 08_forecast.png")

# ---------------------------------------------------------------------------
# 11. Evaluation Metrics
# ---------------------------------------------------------------------------
mse = mean_squared_error(test_data, fc)
mae = mean_absolute_error(test_data, fc)
rmse = math.sqrt(mse)
mape = np.mean(np.abs((fc.values - test_data.values) / np.abs(test_data.values))) * 100

results = {
    'model': f'ARIMA({p},{d},{q})',
    'stock': 'ARCH CAPITAL GROUP (ACGL)',
    'train_size': len(train_data),
    'test_size': len(test_data),
    'forecast_horizon': n_forecast,
    'mse': round(mse, 6),
    'mae': round(mae, 6),
    'rmse': round(rmse, 6),
    'mape_pct': round(mape, 4),
    'accuracy_pct': round(100 - mape, 4),
    'aic': round(model_auto.aic(), 2),
}

print("\n" + "=" * 60)
print("Evaluation Metrics")
print("=" * 60)
print(f"  MSE : {mse:.6f}")
print(f"  MAE : {mae:.6f}")
print(f"  RMSE: {rmse:.6f}")
print(f"  MAPE: {mape:.4f}%")
print(f"  Accuracy: {100 - mape:.4f}%")

with open(os.path.join(OUTPUT_DIR, 'results.json'), 'w') as f:
    json.dump(results, f, indent=2)
print(f"\n✓ Results saved to: {OUTPUT_DIR}/results.json")

# ---------------------------------------------------------------------------
# 12. Bonus: Original-scale Forecast Plot
# ---------------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(14, 6))

train_orig = np.exp(train_data)
test_orig = np.exp(test_data)
fc_orig = np.exp(fc)
lower_orig = np.exp(conf_int.iloc[:, 0])
upper_orig = np.exp(conf_int.iloc[:, 1])

ax.plot(train_orig.index, train_orig.values, color='green', label='Training Data', linewidth=1)
ax.plot(test_orig.index, test_orig.values, color='blue', label='Actual Price', linewidth=1.2)
ax.plot(fc_orig.index, fc_orig.values, color='orange', label='Predicted Price', linewidth=1.5, linestyle='--')
ax.fill_between(
    lower_orig.index, lower_orig.values, upper_orig.values,
    color='gray', alpha=0.15, label='95% Confidence'
)
ax.legend(loc='upper left', fontsize=8)
ax.set_title(f'ARCH CAPITAL GROUP — ARIMA({p},{d},{q}) Forecast (Original USD Scale)')
ax.set_xlabel('Date')
ax.set_ylabel('Close Price (USD)')
ax.grid(True, alpha=0.3)
fig.tight_layout()
fig.savefig(os.path.join(OUTPUT_DIR, '09_forecast_original_scale.png'), dpi=150)
plt.close(fig)
print("✓ Saved: 09_forecast_original_scale.png")

print("\n" + "=" * 60)
print("ARIMA pipeline complete!")
print("=" * 60)
