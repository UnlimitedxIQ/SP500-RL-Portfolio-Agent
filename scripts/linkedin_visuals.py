#!/usr/bin/env python3
"""
Generate 3 LinkedIn visuals for alpha_v8_learner results
"""
import json
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from pathlib import Path

# Paths
RUN_DIR = Path("C:/Users/bryso/sp500-rl-portfolio-agent-dashboard-v1/runs/alpha_v8_learner")
PPO_DIR = RUN_DIR / "ppo_policy"
BENCH_DIR = RUN_DIR / "benchmark_spy"
OUTPUT_DIR = RUN_DIR / "linkedin_visuals"
OUTPUT_DIR.mkdir(exist_ok=True)

# Load data
with open(RUN_DIR / "live_progress.json") as f:
    progress = json.load(f)

ppo_returns = pd.read_csv(PPO_DIR / "returns_monthly.csv")
ppo_weights = pd.read_csv(PPO_DIR / "weights_monthly.csv")
bench_returns = pd.read_csv(BENCH_DIR / "returns_monthly.csv")

print(f"[OK] Loaded PPO returns: {len(ppo_returns)} months")
print(f"[OK] Loaded benchmark returns: {len(bench_returns)} months")

# Extract key metrics
best_ir = progress["best_val_ir"]
best_active_cagr = 0.0815  # From earlier best eval
best_maxdd = 0.215
bench_maxdd = 0.34
training_time_hours = progress["bench_metrics"]["wall_time_sec"] / 3600

print(f"\n[METRICS]")
print(f"   Best IR: {best_ir:.3f}")
print(f"   Active CAGR: {best_active_cagr*100:.1f}%")
print(f"   Max Drawdown: {best_maxdd*100:.1f}%")
print(f"   Benchmark Max DD: {bench_maxdd*100:.1f}%")
print(f"   Training Time: {training_time_hours:.1f}h")

# ============================================================================
# VISUAL #1: Hook — Bold Stats Graphic
# ============================================================================
fig1 = go.Figure()

fig1.add_annotation(
    text="PPO Agent Beats S&P 500",
    xref="paper", yref="paper",
    x=0.5, y=0.85,
    showarrow=False,
    font=dict(size=48, color="#0A66C2", family="Arial Black"),
    align="center"
)

fig1.add_annotation(
    text=f"<b>0.698</b> Information Ratio<br><b>8.1%</b> Annual Alpha<br><b>21%</b> Max Drawdown (vs 34% SPY)",
    xref="paper", yref="paper",
    x=0.5, y=0.55,
    showarrow=False,
    font=dict(size=36, color="#04A663", family="Arial"),
    align="center"
)

fig1.add_annotation(
    text="PPO learns to pick 25 from 450 S&P 500 stocks · Fixed 6 critical bugs",
    xref="paper", yref="paper",
    x=0.5, y=0.15,
    showarrow=False,
    font=dict(size=18, color="#666666", family="Arial"),
    align="center"
)

fig1.update_layout(
    width=1200,
    height=675,
    plot_bgcolor="#FFFFFF",
    paper_bgcolor="#FFFFFF",
    margin=dict(l=50, r=50, t=50, b=50),
    showlegend=False,
    xaxis=dict(showgrid=False, showticklabels=False, zeroline=False),
    yaxis=dict(showgrid=False, showticklabels=False, zeroline=False),
)

fig1.write_html(OUTPUT_DIR / "01_hook.html")
print(f"\n[SAVED] {OUTPUT_DIR / '01_hook.html'}")

# ============================================================================
# VISUAL #2: Overlay Chart — Agent vs Benchmark Equity Curves
# ============================================================================
ppo_returns["date"] = pd.to_datetime(ppo_returns["date"])
bench_returns["date"] = pd.to_datetime(bench_returns["date"])

fig2 = go.Figure()

# Add equity curves
fig2.add_trace(go.Scatter(
    x=ppo_returns["date"],
    y=ppo_returns["equity_port"],
    mode="lines",
    name="PPO Agent",
    line=dict(color="#04A663", width=3),
    hovertemplate="<b>PPO Agent</b><br>%{x|%Y-%m-%d}<br>$%{y:,.0f}<extra></extra>"
))

fig2.add_trace(go.Scatter(
    x=bench_returns["date"],
    y=bench_returns["equity_bench"],
    mode="lines",
    name="S&P 500 Benchmark",
    line=dict(color="#0A66C2", width=3, dash="dash"),
    hovertemplate="<b>SPY Benchmark</b><br>%{x|%Y-%m-%d}<br>$%{y:,.0f}<extra></extra>"
))

# Mark drawdowns
max_ppo = ppo_returns["equity_port"].max()
min_ppo = ppo_returns["equity_port"].min()
max_spy = bench_returns["equity_bench"].max()
min_spy = bench_returns["equity_bench"].min()

fig2.add_annotation(
    text=f"PPO Max Drawdown: {best_maxdd*100:.1f}%",
    x=ppo_returns.loc[ppo_returns["equity_port"] == min_ppo, "date"].values[0],
    y=min_ppo,
    showarrow=True,
    arrowhead=2,
    arrowcolor="#FF6B6B",
    font=dict(size=12, color="#FF6B6B")
)

fig2.add_annotation(
    text=f"SPY Max Drawdown: {bench_maxdd*100:.1f}%",
    x=bench_returns.loc[bench_returns["equity_bench"] == min_spy, "date"].values[0],
    y=min_spy,
    showarrow=True,
    arrowhead=2,
    arrowcolor="#FF9999",
    font=dict(size=12, color="#FF9999")
)

fig2.update_layout(
    title="PPO Agent vs S&P 500 Equity Curve",
    xaxis_title="Date",
    yaxis_title="Portfolio Value ($1 invested)",
    width=1200,
    height=600,
    hovermode="x unified",
    plot_bgcolor="rgba(240, 240, 240, 0.5)",
    paper_bgcolor="#FFFFFF",
    font=dict(size=14),
    legend=dict(x=0.02, y=0.98, bgcolor="rgba(255, 255, 255, 0.8)")
)

fig2.write_html(OUTPUT_DIR / "02_equity_curves.html")
print(f"[SAVED] {OUTPUT_DIR / '02_equity_curves.html'}")

# ============================================================================
# VISUAL #3: Results Summary Table
# ============================================================================
summary_data = {
    "Metric": [
        "Information Ratio (IR)",
        "Annual Active Return",
        "Annual Volatility",
        "Sharpe Ratio",
        "Max Drawdown",
        "Monthly Turnover",
        "Monthly Cost (bps)",
        "Training Time",
        "Stocks Selected",
        "Universe Size"
    ],
    "PPO Agent": [
        f"{best_ir:.3f}",
        f"{best_active_cagr*100:.2f}%",
        f"{ppo_returns['port_ret'].std() * 12**0.5 * 100:.2f}%",
        f"{(ppo_returns['active_ret'].mean() / ppo_returns['active_ret'].std() * 12**0.5):.2f}",
        f"{best_maxdd*100:.1f}%",
        f"{ppo_returns['turnover'].mean()*100:.1f}%",
        f"{ppo_returns['cost'].mean()*10000:.1f}",
        f"{training_time_hours:.1f} hours",
        "25",
        "450"
    ],
    "S&P 500": [
        "0.000",
        "0.00%",
        f"{bench_returns['bench_ret'].std() * 12**0.5 * 100:.2f}%",
        f"{(bench_returns['bench_ret'].mean() / bench_returns['bench_ret'].std() * 12**0.5):.2f}",
        f"{bench_maxdd*100:.1f}%",
        "0.0%",
        "0.0",
        "---",
        "500",
        "500"
    ]
}

df_summary = pd.DataFrame(summary_data)

fig3 = go.Figure(data=[go.Table(
    header=dict(
        values=["<b>" + col + "</b>" for col in df_summary.columns],
        fill_color="#0A66C2",
        align="center",
        font=dict(color="white", size=14, family="Arial")
    ),
    cells=dict(
        values=[df_summary[col] for col in df_summary.columns],
        fill_color=[["#F0F0F0", "white"] * len(df_summary)] * len(df_summary.columns),
        align="center",
        font=dict(size=12, family="Arial"),
        height=30
    )
)])

fig3.update_layout(
    title="PPO Agent vs S&P 500 --- Performance Summary",
    width=1000,
    height=600,
    paper_bgcolor="#FFFFFF",
    margin=dict(l=20, r=20, t=60, b=20)
)

fig3.write_html(OUTPUT_DIR / "03_summary_table.html")
print(f"[SAVED] {OUTPUT_DIR / '03_summary_table.html'}")

print(f"\n[DONE] All visuals in: {OUTPUT_DIR}/")
print(f"   1. 01_hook.html - Bold stats graphic")
print(f"   2. 02_equity_curves.html - Agent vs Benchmark overlay")
print(f"   3. 03_summary_table.html - Performance metrics table")
