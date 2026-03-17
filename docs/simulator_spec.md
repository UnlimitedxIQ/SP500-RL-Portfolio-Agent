# Simulator Spec

`sp500_rl/simulator.py` implements monthly stepping:

- Rebalance at execution date
- Turnover: `0.5 * sum(abs(w_t - w_{t-1}))`
- Cost: `cost_rate * sum(abs(w_t - w_{t-1}))`
- Returns measured execution close `m -> m+1`
- Delisting path: liquidate at last available price in interval, apply penalty `200 bps * notional`
- Projection route: raw weights -> locked projection algorithm -> residual to cash
