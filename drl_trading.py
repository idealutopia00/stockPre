#!/usr/bin/env python3
"""
Deep Reinforcement Learning for Stock Trading (Refactored)
==========================================================
Modernized PyTorch implementation of DQN, Double DQN, and Dueling Double DQN.

Original: drl.ipynb (Chainer-based)
Target stock: GOOGLE (goog.us.txt)

Key upgrades:
  - Chainer → PyTorch (industry standard)
  - OpenAI Gym → Gymnasium interface for the trading environment
  - matplotlib + seaborn for publication-quality plots
"""

import os
import json
import time
import copy
from collections import deque
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import seaborn as sns
from matplotlib.patches import FancyBboxPatch
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

warnings.filterwarnings('ignore')
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, 'Data', 'Stocks', 'goog.us.txt')
OUTPUT_DIR = os.path.join(BASE_DIR, 'outputs', 'drl')
os.makedirs(OUTPUT_DIR, exist_ok=True)

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {DEVICE}")

# ---------------------------------------------------------------------------
# 1. Load Data
# ---------------------------------------------------------------------------
print("=" * 60)
print("DRL Stock Trading — DQN / Double DQN / Dueling Double DQN")
print("=" * 60)

data = pd.read_csv(DATA_PATH)
data['Date'] = pd.to_datetime(data['Date'])
data = data.set_index('Date')
print(f"Data shape: {data.shape}")
print(f"Date range: {data.index.min()} → {data.index.max()}")
print(data.head())

# Train / Test split (same as original)
DATE_SPLIT = '2016-01-01'
train = data[:DATE_SPLIT]
test = data[DATE_SPLIT:]
print(f"Train: {len(train)} days, Test: {len(test)} days")


# ---------------------------------------------------------------------------
# 2. Trading Environment (Gymnasium-compatible interface)
# ---------------------------------------------------------------------------
class StockTradingEnv:
    """
    A stock trading environment for reinforcement learning.

    Observation: [position_value] + history of last `history_t` price changes
    Actions: 0 = hold, 1 = buy, 2 = sell
    Reward: clipped to +1 (profit) / -1 (loss/invalid sell)
    """

    def __init__(self, data, history_t=90):
        self.data = data.reset_index(drop=True)
        self.history_t = history_t
        self.reset()

    def reset(self):
        self.t = 0
        self.done = False
        self.profits = 0
        self.positions = []
        self.position_value = 0
        self.history = [0.0 for _ in range(self.history_t)]
        return [self.position_value] + self.history

    def step(self, act):
        reward = 0
        current_price = self.data.iloc[self.t]['Close']

        if act == 1:  # buy
            self.positions.append(current_price)
        elif act == 2:  # sell
            if len(self.positions) == 0:
                reward = -1
            else:
                profits = sum(current_price - p for p in self.positions)
                reward += profits
                self.profits += profits
                self.positions = []

        self.t += 1

        # Update position value
        new_price = self.data.iloc[self.t]['Close']
        self.position_value = sum(new_price - p for p in self.positions)

        # Update price change history
        price_change = (self.data.iloc[self.t]['Close']
                        - self.data.iloc[self.t - 1]['Close'])
        self.history.pop(0)
        self.history.append(float(price_change))

        # Clip reward
        if reward > 0:
            reward = 1
        elif reward < 0:
            reward = -1

        obs = [self.position_value] + self.history
        return obs, reward, self.done

    def stock_count(self):
        return len(self.positions)


# ---------------------------------------------------------------------------
# 3. Q-Networks (PyTorch)
# ---------------------------------------------------------------------------
class QNetwork(nn.Module):
    """Standard 3-layer MLP Q-network."""

    def __init__(self, input_size, hidden_size, output_size):
        super().__init__()
        self.fc1 = nn.Linear(input_size, hidden_size)
        self.fc2 = nn.Linear(hidden_size, hidden_size)
        self.fc3 = nn.Linear(hidden_size, output_size)

    def forward(self, x):
        h = F.relu(self.fc1(x))
        h = F.relu(self.fc2(h))
        return self.fc3(h)


class DuelingQNetwork(nn.Module):
    """Dueling Q-network: V(s) + A(s,a) - mean(A(s,:))."""

    def __init__(self, input_size, hidden_size, output_size):
        super().__init__()
        self.fc1 = nn.Linear(input_size, hidden_size)
        self.fc2 = nn.Linear(hidden_size, hidden_size)
        self.fc3_value = nn.Linear(hidden_size, hidden_size // 2)
        self.fc3_advantage = nn.Linear(hidden_size, hidden_size // 2)
        self.state_value = nn.Linear(hidden_size // 2, 1)
        self.advantage_value = nn.Linear(hidden_size // 2, output_size)

    def forward(self, x):
        h = F.relu(self.fc1(x))
        h = F.relu(self.fc2(h))
        hs = F.relu(self.fc3_value(h))
        ha = F.relu(self.fc3_advantage(h))
        state_value = self.state_value(hs)
        advantage = self.advantage_value(ha)
        # Q(s,a) = V(s) + (A(s,a) - mean(A(s,:)))
        advantage_mean = advantage.mean(dim=1, keepdim=True)
        q_value = state_value + (advantage - advantage_mean)
        return q_value


# ---------------------------------------------------------------------------
# 4. Training Functions
# ---------------------------------------------------------------------------
def train_dqn(env_class, data_df, algo_name='DQN', dueling=False,
              double=False):
    """
    Train a DQN variant on the trading environment.

    Parameters
    ----------
    env_class : StockTradingEnv
    data_df : DataFrame with stock OHLCV data
    algo_name : str, for logging
    dueling : bool, use Dueling architecture
    double : bool, use Double DQN target calculation
    """
    env = env_class(data_df.copy())
    input_size = env.history_t + 1
    hidden_size = 100
    output_size = 3

    # Build Q-networks
    if dueling:
        Q = DuelingQNetwork(input_size, hidden_size, output_size).to(DEVICE)
        Q_target = DuelingQNetwork(input_size, hidden_size, output_size).to(DEVICE)
    else:
        Q = QNetwork(input_size, hidden_size, output_size).to(DEVICE)
        Q_target = QNetwork(input_size, hidden_size, output_size).to(DEVICE)

    Q_target.load_state_dict(Q.state_dict())

    optimizer = optim.Adam(Q.parameters(), lr=0.001)
    loss_fn = nn.MSELoss()

    # Hyperparameters (matching original)
    epoch_num = 50
    step_max = len(env.data) - 1
    memory_size = 200
    batch_size = 50 if double else 20
    epsilon = 1.0
    epsilon_decrease = 1e-3
    epsilon_min = 0.1
    start_reduce_epsilon = 200
    train_freq = 10
    update_q_freq = 20
    gamma = 0.97
    show_log_freq = 5

    memory = deque(maxlen=memory_size)
    total_step = 0
    total_rewards = []
    total_losses = []

    start_time = time.time()
    print(f"\n{'='*50}")
    print(f"Training: {algo_name}")
    print(f"  Dueling={dueling}, Double={double}")
    print(f"  Epochs: {epoch_num}, Batch: {batch_size}, γ: {gamma}")
    print(f"{'='*50}")

    for epoch in range(epoch_num):
        pobs = env.reset()
        step = 0
        done = False
        total_reward = 0
        total_loss = 0

        while not done and step < step_max:
            # Epsilon-greedy action selection
            if np.random.rand() > epsilon:
                with torch.no_grad():
                    x = torch.FloatTensor(pobs).unsqueeze(0).to(DEVICE)
                    q_vals = Q(x)
                    pact = q_vals.argmax(dim=1).item()
            else:
                pact = np.random.randint(3)

            # Act
            obs, reward, done = env.step(pact)

            # Store in memory
            memory.append((pobs, pact, reward, obs, float(done)))

            # Train
            if len(memory) == memory_size and total_step % train_freq == 0:
                # Sample batch
                indices = np.random.choice(len(memory), batch_size, replace=False)
                batch = [memory[i] for i in indices]
                b_pobs = torch.FloatTensor(
                    [b[0] for b in batch]).to(DEVICE)
                b_pact = torch.LongTensor(
                    [b[1] for b in batch]).to(DEVICE)
                b_reward = torch.FloatTensor(
                    [b[2] for b in batch]).to(DEVICE)
                b_obs = torch.FloatTensor(
                    [b[3] for b in batch]).to(DEVICE)
                b_done = torch.FloatTensor(
                    [b[4] for b in batch]).to(DEVICE)

                # Current Q values
                q = Q(b_pobs)
                q_selected = q.gather(1, b_pact.unsqueeze(1)).squeeze(1)

                # Target Q values
                with torch.no_grad():
                    if double:
                        # Double DQN: use Q to select action, Q_target for value
                        next_q = Q(b_obs)
                        next_actions = next_q.argmax(dim=1)
                        next_q_target = Q_target(b_obs)
                        maxq = next_q_target.gather(
                            1, next_actions.unsqueeze(1)).squeeze(1)
                    else:
                        # Standard DQN: use Q_target directly
                        next_q_target = Q_target(b_obs)
                        maxq = next_q_target.max(dim=1)[0]

                    target = b_reward + gamma * maxq * (1 - b_done)

                loss = loss_fn(q_selected, target)
                total_loss += loss.item()

                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

            # Update target network
            if total_step % update_q_freq == 0:
                Q_target.load_state_dict(Q.state_dict())

            # Decay epsilon
            if (epsilon > epsilon_min
                    and total_step > start_reduce_epsilon):
                epsilon -= epsilon_decrease

            total_reward += reward
            pobs = obs
            step += 1
            total_step += 1

        total_rewards.append(total_reward)
        total_losses.append(total_loss)

        # Logging
        if (epoch + 1) % show_log_freq == 0:
            avg_reward = np.mean(
                total_rewards[(epoch + 1 - show_log_freq):])
            avg_loss = np.mean(
                total_losses[(epoch + 1 - show_log_freq):])
            elapsed = time.time() - start_time
            print(f"Epoch {epoch+1:3d} | ε={epsilon:.4f} | "
                  f"steps={total_step:5d} | avg reward={avg_reward:7.1f} | "
                  f"avg loss={avg_loss:.4f} | time={elapsed:.1f}s")
            start_time = time.time()

    return Q, total_losses, total_rewards


# ---------------------------------------------------------------------------
# 5. Evaluation: generate actions & profits
# ---------------------------------------------------------------------------
def evaluate(env_class, data_df, Q, name=''):
    """Run the trained Q-network and collect actions, rewards, profits."""
    env = env_class(data_df.copy())

    pobs = env.reset()
    acts = []
    rewards = []

    for _ in range(len(env.data) - 1):
        with torch.no_grad():
            x = torch.FloatTensor(pobs).unsqueeze(0).to(DEVICE)
            pact = Q(x).argmax(dim=1).item()
        acts.append(pact)
        obs, reward, done = env.step(pact)
        rewards.append(reward)
        pobs = obs

    profits = env.profits
    return acts, rewards, profits


# ---------------------------------------------------------------------------
# 6. Plotting
# ---------------------------------------------------------------------------
def plot_loss_reward(total_losses, total_rewards, algo_name):
    """Side-by-side loss and reward curves."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))

    ax1.plot(total_losses, color='skyblue', linewidth=1.5)
    ax1.set_title(f'{algo_name} — Loss')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Loss')
    ax1.grid(True, alpha=0.3)

    ax2.plot(total_rewards, color='orange', linewidth=1.5)
    ax2.set_title(f'{algo_name} — Total Reward')
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Reward')
    ax2.grid(True, alpha=0.3)

    fig.tight_layout()
    fname = f'loss_reward_{algo_name.replace(" ", "_").lower()}.png'
    fig.savefig(os.path.join(OUTPUT_DIR, fname), dpi=150)
    plt.close(fig)
    print(f"  ✓ Saved: {fname}")


def plot_trading_actions(train_env, test_env, Q, algo_name):
    """Candlestick-style chart with color-coded agent actions."""
    train_acts, train_rewards, train_profits = evaluate(
        StockTradingEnv, train, Q, name=f'{algo_name}_train')
    test_acts, test_rewards, test_profits = evaluate(
        StockTradingEnv, test, Q, name=f'{algo_name}_test')

    # Build DataFrames with actions
    train_copy = train.copy()
    test_copy = test.copy()
    train_copy['act'] = train_acts + [np.nan]
    train_copy['reward'] = train_rewards + [np.nan]
    test_copy['act'] = test_acts + [np.nan]
    test_copy['reward'] = test_rewards + [np.nan]

    act_colors = {0: 'gray', 1: 'cyan', 2: 'magenta'}
    act_labels = {0: 'Hold', 1: 'Buy', 2: 'Sell'}

    fig, ax = plt.subplots(figsize=(16, 7))

    for region, df_part in [('train', train_copy), ('test', test_copy)]:
        for act in [0, 1, 2]:
            subset = df_part[df_part['act'] == act]
            if len(subset) == 0:
                continue
            color = act_colors[act]
            label = f"{region} {act_labels[act]}"
            # Draw as scatter on close price
            ax.scatter(subset.index, subset['Close'],
                       c=color, s=10, alpha=0.7, label=label,
                       marker='s')

    # Also plot the close price line for context
    ax.plot(train.index, train['Close'], color='black',
            linewidth=0.5, alpha=0.5)
    ax.plot(test.index, test['Close'], color='black',
            linewidth=0.5, alpha=0.5)

    # Train/test split line
    ax.axvline(x=pd.to_datetime(DATE_SPLIT), color='red',
               linestyle='--', linewidth=1.5, alpha=0.7)

    title = (f'{algo_name} — Train Reward: {int(sum(train_rewards))}, '
             f'Profits: {int(train_profits):.0f} | '
             f'Test Reward: {int(sum(test_rewards))}, '
             f'Profits: {int(test_profits):.0f}')
    ax.set_title(title, fontsize=11)
    ax.set_xlabel('Date')
    ax.set_ylabel('Close Price (USD)')
    ax.legend(loc='upper left', fontsize=6, ncol=3)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fname = f'trading_{algo_name.replace(" ", "_").lower()}.png'
    fig.savefig(os.path.join(OUTPUT_DIR, fname), dpi=150)
    plt.close(fig)
    print(f"  ✓ Saved: {fname}")

    return {
        'algo': algo_name,
        'train_total_reward': int(sum(train_rewards)),
        'train_profits': float(train_profits),
        'test_total_reward': int(sum(test_rewards)),
        'test_profits': float(test_profits),
    }


def plot_comparison_figure(all_results):
    """Bar chart comparing profits across algorithms."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    names = [r['algo'] for r in all_results]
    train_p = [r['train_profits'] for r in all_results]
    test_p = [r['test_profits'] for r in all_results]

    x = np.arange(len(names))
    width = 0.35

    axes[0].bar(x - width/2, train_p, width, color='steelblue', label='Train')
    axes[0].bar(x + width/2, test_p, width, color='coral', label='Test')
    axes[0].set_ylabel('Total Profit (USD)')
    axes[0].set_title('Profit Comparison by Algorithm')
    axes[0].set_xticks(x)
    axes[0].set_xticklabels([n.replace(' ', '\n') for n in names], fontsize=9)
    axes[0].legend()
    axes[0].grid(True, alpha=0.3, axis='y')

    test_rewards = [r['test_total_reward'] for r in all_results]
    axes[1].bar(names, test_rewards, color=['steelblue', 'coral', 'seagreen'])
    axes[1].set_ylabel('Total Reward')
    axes[1].set_title('Test Set Total Reward')
    axes[1].set_xticklabels([n.replace(' ', '\n') for n in names], fontsize=9)
    axes[1].grid(True, alpha=0.3, axis='y')

    fig.tight_layout()
    fig.savefig(os.path.join(OUTPUT_DIR, '10_comparison.png'), dpi=150)
    plt.close(fig)
    print("  ✓ Saved: 10_comparison.png")


# ---------------------------------------------------------------------------
# 7. Main: Train all three variants
# ---------------------------------------------------------------------------
all_results = []

# --- DQN ---
Q_dqn, losses_dqn, rewards_dqn = train_dqn(
    StockTradingEnv, train, algo_name='DQN',
    dueling=False, double=False)
plot_loss_reward(losses_dqn, rewards_dqn, 'DQN')
res = plot_trading_actions(StockTradingEnv(train.copy()),
                           StockTradingEnv(test.copy()),
                           Q_dqn, 'DQN')
all_results.append(res)

# --- Double DQN ---
Q_ddqn, losses_ddqn, rewards_ddqn = train_dqn(
    StockTradingEnv, train, algo_name='Double DQN',
    dueling=False, double=True)
plot_loss_reward(losses_ddqn, rewards_ddqn, 'Double DQN')
res = plot_trading_actions(StockTradingEnv(train.copy()),
                           StockTradingEnv(test.copy()),
                           Q_ddqn, 'Double DQN')
all_results.append(res)

# --- Dueling Double DQN ---
Q_dddqn, losses_dddqn, rewards_dddqn = train_dqn(
    StockTradingEnv, train, algo_name='Dueling Double DQN',
    dueling=True, double=True)
plot_loss_reward(losses_dddqn, rewards_dddqn, 'Dueling Double DQN')
res = plot_trading_actions(StockTradingEnv(train.copy()),
                           StockTradingEnv(test.copy()),
                           Q_dddqn, 'Dueling Double DQN')
all_results.append(res)

# --- Combined loss/reward plot ---
fig, axes = plt.subplots(2, 3, figsize=(16, 8))
for col, (name, losses, rewards) in enumerate([
    ('DQN', losses_dqn, rewards_dqn),
    ('Double DQN', losses_ddqn, rewards_ddqn),
    ('Dueling DDQN', losses_dddqn, rewards_dddqn),
]):
    axes[0, col].plot(losses, color='skyblue', linewidth=1.2)
    axes[0, col].set_title(f'{name}\nLoss', fontsize=11)
    axes[0, col].set_xlabel('Epoch')
    axes[0, col].grid(True, alpha=0.3)

    axes[1, col].plot(rewards, color='orange', linewidth=1.2)
    axes[1, col].set_title(f'{name}\nReward', fontsize=11)
    axes[1, col].set_xlabel('Epoch')
    axes[1, col].grid(True, alpha=0.3)

fig.suptitle('Training Curves Comparison', fontsize=14, y=1.01)
fig.tight_layout()
fig.savefig(os.path.join(OUTPUT_DIR, '11_combined_training.png'), dpi=150)
plt.close(fig)
print("✓ Saved: 11_combined_training.png")

# --- Comparison bar chart ---
plot_comparison_figure(all_results)

# --- Save results ---
with open(os.path.join(OUTPUT_DIR, 'results.json'), 'w') as f:
    json.dump(all_results, f, indent=2)

print("\n" + "=" * 60)
print("DRL Results Summary")
print("=" * 60)
for r in all_results:
    print(f"  {r['algo']:<20s}  "
          f"Train Profit: {r['train_profits']:>10.2f}  "
          f"Test Profit:  {r['test_profits']:>10.2f}")

print(f"\n✓ Results saved to: {OUTPUT_DIR}/results.json")
print("=" * 60)
print("DRL pipeline complete!")
print("=" * 60)
