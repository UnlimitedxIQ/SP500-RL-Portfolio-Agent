# PRD Locked Defaults

All defaults below are sourced from `final_prd_codex_ready.md` and must not change silently.

- Universe source: WRDS/CRSP point-in-time S&P 500 membership
- Rebalance frequency: monthly
- Eligible subset: top `N=450` liquidity-ranked names
- Selection: top `K=50`, equal-weight raw, then constrained projection
- Name cap: `0.05`
- Sector cap: `0.75`
- Budget: `<= 1` (cash residual allowed)
- Cost default: `10 bps` one-way (`c=0.001`)
- Delisting penalty: `200 bps`
- Projection constants: `max_iters=50`, `tol=1e-10`
- Reward lambdas: `lambda_tc=0.10`, `lambda_te=0.05`, `lambda_dd=0.20`
- EWMA beta: `0.94`
- Model architecture: fixed dimensions and layers from PRD Section 6
- PPO defaults: PRD Section 7
- Early stopping: eval every 50 updates, patience 10 evals on validation IR
- Seeds: `[0,1,2,3,4]`
- Folds: PRD Section 8.1
- Dashboard: Streamlit at `dashboard/app.py`

Any override must be explicit in run `config.json`.
