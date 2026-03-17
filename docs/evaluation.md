# Evaluation

Evaluation harness (`sp500_rl/evaluation.py`) includes:

- Walk-forward fold test slicing (PRD 8.1)
- Seed-compatible policy evaluation
- Locked baselines:
  - Benchmark SPY
  - Equal-weight eligible
  - 12-1 momentum Top-K
  - Low-vol Top-K
  - Momentum+Vol filter
- Robustness:
  - Cost sensitivity at 1/5/10/25 bps
  - Regime split by SPY 3-month volatility top/bottom 30%
  - Bootstrap CI over monthly active returns (10,000 resamples)
