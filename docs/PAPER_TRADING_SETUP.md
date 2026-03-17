# Paper Trading Setup

This project now includes a broker execution bridge that can preview and submit Alpaca equity orders from model-produced target weights.

## What it does

1. Reads a symbol-level `target_weight` CSV.
2. Pulls current Alpaca account and position state.
3. Fetches latest quotes for missing price references.
4. Computes target-vs-current deltas.
5. Enforces long-only, max-name-weight, turnover, and minimum-order thresholds.
6. Prints an order preview or submits market orders.

## Safety defaults

- Default mode is `paper`.
- Live trading is blocked unless `SP500_RL_ALLOW_LIVE=1`.
- Rebalance submission is blocked unless you pass `--submit`.
- Orders under the minimum notional threshold are skipped.
- Turnover above `--max-turnover` raises an error.

## End-to-end flow

1. Train or backtest the model and produce `weights_monthly.csv`.
2. Export the latest rebalance to a symbol-level file:

```powershell
python scripts/export_target_weights.py `
  --weights-csv runs\<run_id>\<strategy>\weights_monthly.csv `
  --mapping data\permno_ticker.parquet `
  --out tmp\latest_target_weights.csv
```

3. Preview the rebalance against your Alpaca paper account:

```powershell
python scripts/alpaca_rebalance.py `
  --weights-csv tmp\latest_target_weights.csv `
  --max-name-weight 0.05 `
  --max-turnover 0.25 `
  --min-order-notional 100
```

4. Submit to paper trading only after the preview looks correct:

```powershell
python scripts/alpaca_rebalance.py `
  --weights-csv tmp\latest_target_weights.csv `
  --submit `
  --cancel-open-orders
```

## Live-trading gate

If you later choose to enable the live endpoint, you must set `SP500_RL_ALLOW_LIVE=1` yourself and pass `--live`. The code is intentionally opinionated here because a backtest is not an operational control system, and profitable live trading cannot be guaranteed.

## Required environment

Copy [.env.alpaca.example](/C:/Users/bryso/sp500-rl-portfolio-agent-dashboard-v1/.env.alpaca.example) into your local environment management flow and supply your own Alpaca keys.
