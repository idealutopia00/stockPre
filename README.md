# Stock Market Prediction — ARIMA + Deep Reinforcement Learning

本项目使用两种方法对美股进行预测和交易策略建模：

1. **ARIMA 时间序列预测** — 对 ARCH CAPITAL GROUP (ACGL) 的收盘价进行时序建模和预测
2. **深度强化学习 (DRL) 交易策略** — 使用 DQN / Double DQN / Dueling Double DQN 对 GOOGLE (GOOG) 进行自动化交易

原始项目为 Kaggle notebooks（Chainer + 旧版 statsmodels），现已重构为 **PyTorch + 新版 statsmodels + Gymnasium** 接口。

## 项目结构

```
stockPre/
├── Data/Stocks/                # 美股日线数据 (需从 Kaggle 下载)
├── arima_forecast.py           # ARIMA 时序预测脚本
├── drl_trading.py              # DRL 交易策略脚本 (DQN/Double DQN/Dueling DDQN)
├── drl.ipynb                   # DRL 原始 Kaggle notebook (Chainer 版)
├── Stock Market Forecasting ARIMA.ipynb  # ARIMA 原始 Kaggle notebook
├── run_all.sh                  # 一键运行脚本
├── requirements.txt            # Python 依赖
├── experiment_report.md        # 实验报告 (含详细结果对比)
└── outputs/
    ├── arima/                  # ARIMA 输出图表和指标
    └── drl/                    # DRL 输出图表和指标
```

## 算法说明

| 算法 | 描述 | 测试利润 |
|------|------|----------|
| ARIMA(1,1,2) | 自回归积分滑动平均模型，MAPE 4.58% | — |
| DQN | 带经验回放和目标网络的 Q-learning | $1,287.99 |
| Double DQN | 解耦动作选择和 Q 值评估，减少高估偏差 | $394.78 |
| **Dueling DDQN** | 分离状态价值 V(s) 和动作优势 A(s,a) | **$3,261.88** |

详见 [`experiment_report.md`](experiment_report.md)。

## 快速开始

### 1. 下载数据

数据来源为 Kaggle 上的 **US Stocks & ETFs** 数据集：

**[Price Volume Data for All US Stocks & ETFs](https://www.kaggle.com/datasets/borismarjanovic/price-volume-data-for-all-us-stocks-etfs)**

#### 方式一：通过 Kaggle CLI 下载

#### 方式二：通过 Kaggle 网页下载

1. 访问 [数据集页面](https://www.kaggle.com/datasets/borismarjanovic/price-volume-data-for-all-us-stocks-etfs)
2. 点击 **Download** 按钮下载 zip 文件
3. 解压到项目根目录的 `Data/` 文件夹：

应生成如下结构：

```
Data/
├── Stocks/
│   ├── acgl.us.txt      # ARCH CAPITAL GROUP (ARIMA 目标股票)
│   ├── goog.us.txt      # GOOGLE (DRL 目标股票)
│   └── ...              # 其他 7000+ 美股数据
└── ETFs/
    └── ...
```

每股数据为 CSV 格式，包含字段：`Date, Open, High, Low, Close, Volume, OpenInt`

### 2. 创建虚拟环境并安装依赖

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

依赖项：

| 包 | 用途 |
|---|---|
| numpy, pandas | 数据处理 |
| matplotlib, seaborn | 图表绘制 |
| statsmodels | ARIMA 建模、ADF 检验、季节性分解 |
| pmdarima | 自动 ARIMA 参数选择 |
| scikit-learn | 评估指标 (MSE/MAE) |
| torch | DQN 网络训练 |
| gymnasium | RL 环境接口 |

### 3. 运行

#### 一键运行全部

```bash
chmod +x run_all.sh
./run_all.sh
```

#### 分别运行

```bash
source venv/bin/activate

# 仅运行 ARIMA 预测
python arima_forecast.py

# 仅运行 DRL 交易策略
python drl_trading.py
```

### 4. 查看结果

- ARIMA 结果：`outputs/arima/` — 包含预测图、诊断图、`results.json`
- DRL 结果：`outputs/drl/` — 包含训练曲线、交易动作图、算法对比图、`results.json`

## 实验结论

- **ARIMA(1,1,2)** 在测试集上 MAPE = 4.58%，预测准确率 95.42%，短期预测表现优异
- **Dueling Double DQN** 在三种 DRL 算法中表现最佳：测试利润 $3,261.88，远超 DQN ($1,287.99) 和 Double DQN ($394.78)
- Dueling 架构 + Double DQN 的解耦机制产生显著协同效应

## 技术栈

- Python 3.9+
- PyTorch 2.0+
- statsmodels 0.14+
- pmdarima 2.0+
- Gymnasium 0.29+

## License

原始数据集来自 Kaggle，本项目仅用于学习和研究目的。
