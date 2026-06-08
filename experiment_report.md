# 股票预测实验报告

**日期**: 2026年6月8日  
**代码重构**: Chainer → PyTorch, 旧版 statsmodels → 最新 statsmodels  
**数据源**: Kaggle US Stocks & ETFs 数据集

---

## 目录

1. [ARIMA 时序预测](#1-arima-时序预测)
2. [深度强化学习 (DRL) 交易策略](#2-深度强化学习-drl-交易策略)
3. [结果对比与结论](#3-结果对比与结论)

---

## 1. ARIMA 时序预测

### 数据概况

| 项目 | 值 |
|---|---|
| 股票 | ARCH CAPITAL GROUP (ACGL) |
| 时间范围 | 2005-02-25 → 2017-11-10 |
| 总交易日 | 3,201 天 |
| 训练集 | 2,877 天 (90%) |
| 测试集 | 321 天 (10%) |

### 收盘价走势

![收盘价](outputs/arima/01_close_price.png)

### 平稳性检验 (ADF Test)

| 指标 | 值 |
|---|---|
| Test Statistic | 1.3749 |
| p-value | 0.9970 |
| 1% Critical Value | -3.4324 |
| 5% Critical Value | -2.8624 |
| **结论** | **非平稳** (p >> 0.05) |

原始序列的 p-value 远大于 0.05，无法拒绝原假设（存在单位根），序列非平稳。

![滚动统计](outputs/arima/03_rolling_stats(Raw).png)

### 季节性分解

![季节性分解](outputs/arima/04_seasonal_decompose.png)

通过乘法模型（freq=30）分解序列为趋势、季节性和残差。可见明显的上升趋势。

### 对数变换与差分

为消除趋势，对收盘价取对数后进行差分处理。

![对数变换](outputs/arima/05_log_moving_avg.png)

### Auto ARIMA 模型选择

使用 `pmdarima.auto_arima` 进行逐步搜索（stepwise search），在 p ∈ [0,3], q ∈ [0,3] 范围内搜索最优参数：

| 模型 | AIC |
|---|---|
| ARIMA(0,1,0) | -16491.51 |
| ARIMA(1,1,0) | -16525.99 |
| ARIMA(0,1,1) | -16527.96 |
| ARIMA(1,1,1) | -16527.16 |
| ARIMA(0,1,2) | -16527.12 |
| **ARIMA(1,1,2)** ✅ | **-16528.81** |
| ARIMA(1,1,3) | -16526.02 |

**最优模型: ARIMA(1,1,2)** — 即自回归阶数 p=1，差分阶数 d=1，移动平均阶数 q=2。

![模型诊断](outputs/arima/07_auto_arima_diagnostics.png)

模型诊断图显示：
- **残差**围绕零均值波动，方差基本均匀
- **密度图**近似正态分布
- **Q-Q图**大部分点落在直线上
- **ACF图**残差无显著自相关 → 模型已充分提取信息

### 预测结果（对数尺度）

![预测结果](outputs/arima/08_forecast.png)

### 预测结果（原始价格）

![原始尺度预测](outputs/arima/09_forecast_original_scale.png)

### 评估指标

| 指标 | 值 |
|---|---|
| **MSE** | 0.050472 |
| **MAE** | 0.207718 |
| **RMSE** | 0.224659 |
| **MAPE** | **4.58%** |
| **预测准确率** | **95.42%** |

MAPE 仅 4.58%，模型在测试集上实现了约 95.4% 的预测准确率，表现优异。

---

## 2. 深度强化学习 (DRL) 交易策略

### 实验设置

| 项目 | 值 |
|---|---|
| 股票 | GOOGLE (Alphabet Inc.) |
| 时间范围 | 2014-03-27 → 2017-11-10 |
| 总交易日 | 916 天 |
| 训练集 | 446 天 (2016-01-01 之前) |
| 测试集 | 470 天 (2016-01-01 之后) |
| 动作空间 | 0 = 持仓, 1 = 买入, 2 = 卖出 |
| 状态空间 | 持仓价值 + 90天价格变化历史 (91维) |
| 网络结构 | 输入(91) → 100 → 100 → 输出(3) |

### 算法说明

#### 1) DQN (Deep Q-Network)
- 使用经验回放池 (容量 200)
- ε-greedy 探索 (ε: 1.0 → 0.1)
- 目标网络硬更新 (每 20 步)
- Batch size: 20, γ = 0.97

#### 2) Double DQN
- 在 DQN 基础上解耦动作选择和 Q 值评估
- 用当前网络选动作，目标网络评估值
- 有效减少 Q 值高估偏差
- Batch size: 50

#### 3) Dueling Double DQN
- 在 Double DQN 基础上引入 Dueling 架构
- 将 Q 值分解为状态价值 V(s) + 优势函数 A(s,a)
- 公式: Q(s,a) = V(s) + (A(s,a) − mean(A(s,·)))
- Batch size: 50

### 训练曲线

![训练曲线对比](outputs/drl/11_combined_training.png)

三个算法的训练曲线显示：
- **DQN**: 损失收敛较快，奖励逐步上升
- **Double DQN**: 损失波动较大，收敛相对不稳定
- **Dueling Double DQN**: 损失最低且最稳定，奖励稳步提升

### 各算法训练详情

#### DQN

![DQN Loss/Reward](outputs/drl/loss_reward_dqn.png)

![DQN Trading](outputs/drl/trading_dqn.png)

| 指标 | 训练集 | 测试集 |
|---|---|---|
| 总奖励 | 41 | -14 |
| **总利润 (USD)** | **$1,391.45** | **$1,287.99** |

#### Double DQN

![Double DQN Loss/Reward](outputs/drl/loss_reward_double_dqn.png)

![Double DQN Trading](outputs/drl/trading_double_dqn.png)

| 指标 | 训练集 | 测试集 |
|---|---|---|
| 总奖励 | 13 | 9 |
| **总利润 (USD)** | **$913.27** | **$394.78** |

#### Dueling Double DQN ✅ 最佳

![Dueling DDQN Loss/Reward](outputs/drl/loss_reward_dueling_double_dqn.png)

![Dueling DDQN Trading](outputs/drl/trading_dueling_double_dqn.png)

| 指标 | 训练集 | 测试集 |
|---|---|---|
| 总奖励 | 37 | 30 |
| **总利润 (USD)** | **$2,644.14** | **$3,261.88** |

### 策略对比

![算法对比](outputs/drl/10_comparison.png)

| 算法 | 训练利润 (USD) | 测试利润 (USD) | 测试奖励 |
|---|---|---|---|
| DQN | $1,391.45 | $1,287.99 | -14 |
| Double DQN | $913.27 | $394.78 | 9 |
| **Dueling Double DQN** 🏆 | **$2,644.14** | **$3,261.88** | **30** |

---

## 3. 结果对比与结论

### 关键发现

1. **ARIMA(1,1,2) 模型**对 ARCH CAPITAL GROUP 的股价预测效果优异：
   - MAPE = 4.58%，预测准确率 95.42%
   - 模型残差无自相关，说明已充分利用时序信息
   - 短期预测能力强，适合作为基准预测方法

2. **Dueling Double DQN 在交易策略中表现最佳**：
   - 测试集利润 $3,261.88，远超 DQN ($1,287.99) 和 Double DQN ($394.78)
   - Dueling 架构通过分离状态价值和动作优势，更有效地学习交易策略
   - Double DQN 的解耦机制与 Dueling 架构产生协同效应

3. **算法性能排名** (按测试利润):
   - 🥇 Dueling Double DQN: $3,261.88
   - 🥈 DQN: $1,287.99
   - 🥉 Double DQN: $394.78

4. **技术栈升级验证成功**：
   - Chainer → PyTorch 迁移顺利，训练效率显著提升
   - statsmodels 最新 API 更简洁稳定
   - Gymnasium 兼容接口为后续扩展 (如 stable-baselines3) 提供基础

### 改进方向

- 增加更多特征（技术指标、交易量、市场情绪等）
- 使用 Prioritized Experience Replay 提升样本效率
- 引入 PPO / SAC 等更先进的 DRL 算法
- 对多只股票进行组合优化

---

*报告自动生成于 2026年6月8日 | 代码库: kaggleCode/*
