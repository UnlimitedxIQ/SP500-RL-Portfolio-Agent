# Dashboard

Run with:

```powershell
streamlit run dashboard/app.py
```

Pages:

1. Experiments Index (from `runs_index.parquet`)
2. Run Detail (KPIs, equity, active returns, drawdown, turnover/cost, sector/top holdings, cost sensitivity)
3. Rebalance Drilldown (ranked scores, selection, clipping, turnover contributors)
4. Guardrails (PASS/FAIL cards and event counts)
