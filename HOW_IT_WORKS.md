# How the Alpha System Works (Plain English)

## The Big Picture

This system picks 50 stocks from the S&P 500 every month and decides how much money to put in each one. The goal is to beat the S&P 500 index (SPY) after accounting for trading costs.

It works in **3 layers**, like an assembly line:

```
Layer 1: Features     -->  Layer 2: Alpha Model  -->  Layer 3: Portfolio RL
"What do we know        "Which stocks will        "How do we actually
 about each stock?"      go up?"                   build the portfolio?"
```

---

## Layer 1: Feature Engine

**What it does**: Collects ~63 numbers ("features") about each stock every month.

**Think of it like**: A scout report for each player before a fantasy draft.

**Examples of features**:
- **Momentum**: Has the stock been going up? (1 month, 3 month, 12 month returns)
- **Volatility**: How wild are the price swings? (5-day vol, 3-month vol)
- **RSI**: Is the stock overbought or oversold? (14-day, 24-day)
- **Volume**: Is trading activity unusual? (volume z-score, dollar volume)
- **Bollinger Bands**: Is the price stretched far from its average?
- **MACD**: Are short-term and long-term trends aligned?
- **52-week high/low**: How close to its yearly extremes?

All features use only **past data** (no peeking at the future). This is enforced by the leakage audit system.

**File**: `src/sp500_rl/alpha158.py`

---

## Layer 2: Alpha Model (Supervised ML)

**What it does**: Takes the 63 features and predicts which stocks will have the best returns next month.

**Think of it like**: A weather forecast. It looks at patterns in history to predict the future. It doesn't make decisions -- it just says "this stock looks promising" or "this stock looks risky."

**How it works**:
1. **LightGBM** (a tree-based ML model) is trained on historical data
2. It uses **walk-forward training**: only trains on past data, never peeks at the future
3. **5 models** with different random seeds vote together (ensemble) to reduce noise
4. Every 12 months, it retrains with all the new data collected since last time
5. Output: a score from 0 to 1 for each stock (1 = most likely to outperform)

**Why LightGBM and not a neural network?**
Research (NeurIPS 2022) shows that tree-based models like LightGBM consistently beat deep learning on tabular data (spreadsheet-like data with named columns). Financial features are exactly this type of data.

**Key metric**: Information Coefficient (IC) -- the correlation between predicted ranks and actual future returns. A realistic IC for US large-cap stocks is 0.03-0.06. Anything above 0.10 is likely overfit.

**Files**: `src/sp500_rl/alpha/lgbm_alpha.py`, `src/sp500_rl/alpha/ensemble.py`

---

## Layer 3: Portfolio RL (Reinforcement Learning)

**What it does**: Takes the alpha scores and builds an actual portfolio, deciding:
- Which 50 stocks to hold
- How much weight to give each one
- When to trade (balancing "better portfolio" vs "trading costs")

**Think of it like**: A fund manager who receives analyst reports (alpha scores) and then decides the actual trades, considering:
- **Transaction costs**: Every trade costs money (10 basis points = 0.10%)
- **Turnover**: Changing the portfolio too much is expensive
- **Concentration risk**: No single stock > 5%, no sector > 75%
- **Drawdown**: Avoid losing too much from the peak

**How it works (PPO algorithm)**:
1. The RL agent "lives through" many simulated months of trading
2. After each month, it gets a reward (how well did the portfolio do vs SPY?)
3. Over thousands of iterations, it learns rules like:
   - "High alpha score + low current position = buy"
   - "This stock's alpha dropped + I'm already heavy in tech = sell"
   - "Market volatility is high = be more conservative"

**Why separate RL from alpha?**
The old system asked PPO to do EVERYTHING -- discover stock patterns AND build portfolios. But PPO only gets ~12 reward signals per year (one per monthly rebalance). That's not enough data to learn stock patterns. By separating the jobs:
- Layer 2 gets ~5,400 labeled examples per year (450 stocks x 12 months) to learn patterns
- Layer 3 only needs to learn portfolio rules, which is much simpler

**Dense rewards**: To give PPO even more learning signal, we also compute weekly intermediate rewards (52 per year instead of 12), using the differential Sharpe ratio.

**Files**: `src/sp500_rl/model.py` (AlphaPortfolioPolicy), `src/sp500_rl/training/ppo.py`

---

## How Training Works

```
1. Load price data (2005-2025, ~450 S&P 500 stocks)
2. Build features for every stock at every monthly rebalance date
3. Run LightGBM walk-forward to generate alpha scores
4. Train PPO policy consuming those alpha scores
5. Evaluate on held-out validation period (e.g., 2021-2023)
6. Report: Information Ratio, Active CAGR, Max Drawdown
```

**Walk-forward** means we never train on future data. At each point in time, the model only sees what was available historically. This is critical -- many AI trading systems show amazing backtests but fail live because they accidentally used future information.

---

## Key Files

| File | Purpose |
|------|---------|
| `src/sp500_rl/alpha158.py` | 63 stock features from price/volume data |
| `src/sp500_rl/alpha/lgbm_alpha.py` | LightGBM alpha model (predicts returns) |
| `src/sp500_rl/alpha/ensemble.py` | Combines multiple alpha models |
| `src/sp500_rl/model.py` | Neural networks (full + simplified alpha policy) |
| `src/sp500_rl/training/ppo.py` | PPO training loop |
| `src/sp500_rl/features.py` | Original feature engineering + data loading |
| `src/sp500_rl/simulator.py` | Monthly portfolio simulation with costs |
| `src/sp500_rl/reward.py` | Reward calculation + dense weekly signals |
| `src/sp500_rl/config.py` | All configuration parameters |

---

## What "Good" Looks Like

| Metric | Bad | Okay | Good | Suspicious |
|--------|-----|------|------|------------|
| Alpha Model IC | < 0.02 | 0.03-0.04 | 0.05-0.06 | > 0.10 (overfit) |
| Validation IR | < 0 | 0.1-0.3 | 0.5-1.0 | > 2.0 (overfit) |
| Active CAGR | < 0% | 0-3% | 3-8% | > 15% (overfit) |
| Max Drawdown | > 30% | 15-25% | < 15% | < 5% (not enough risk) |
