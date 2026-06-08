#!/bin/bash
set -e
cd "$(dirname "$0")"
source venv/bin/activate
mkdir -p outputs/arima outputs/drl

echo "========================================"
echo " Step 1/2: ARIMA Forecasting"
echo "========================================"
python arima_forecast.py

echo ""
echo "========================================"
echo " Step 2/2: DRL Trading (DQN / Double DQN / Dueling DDQN)"
echo "========================================"
python drl_trading.py

echo ""
echo "========================================"
echo " All experiments complete!"
echo " Results: outputs/arima/ + outputs/drl/"
echo "========================================"
