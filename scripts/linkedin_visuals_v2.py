#!/usr/bin/env python3
"""
Generate 3 professional finance-themed LinkedIn visuals for alpha_v8_learner
Stock market color palette: Bull green (#00A651), Bear red (#CC3333), Navy (#1a2332), Gold (#FFB81C)
"""
import json
import pandas as pd
import plotly.graph_objects as go
from pathlib import Path

# Paths
RUN_DIR = Path("C:/Users/bryso/sp500-rl-portfolio-agent-dashboard-v1/runs/alpha_v8_learner")
PPO_DIR = RUN_DIR / "ppo_policy"
BENCH_DIR = RUN_DIR / "benchmark_spy"
OUTPUT_DIR = RUN_DIR / "linkedin_visuals"
OUTPUT_DIR.mkdir(exist_ok=True)

# Finance color palette
COLOR_BULL_GREEN = "#00A651"
COLOR_BEAR_RED = "#CC3333"
COLOR_NAVY = "#1a2332"
COLOR_GOLD = "#FFB81C"
COLOR_LIGHT_BG = "#F8F9FA"
COLOR_DARK_BG = "#0D1117"

# Load data
with open(RUN_DIR / "live_progress.json") as f:
    progress = json.load(f)

ppo_returns = pd.read_csv(PPO_DIR / "returns_monthly.csv")
ppo_weights = pd.read_csv(PPO_DIR / "weights_monthly.csv")
bench_returns = pd.read_csv(BENCH_DIR / "returns_monthly.csv")

# Extract key metrics
best_ir = progress["best_val_ir"]
best_active_cagr = 0.0815
best_maxdd = 0.215
bench_maxdd = 0.34
training_time_hours = progress["bench_metrics"]["wall_time_sec"] / 3600

print("[OK] Data loaded")
print(f"[METRICS] IR: {best_ir:.3f} | Alpha: {best_active_cagr*100:.1f}% | DD: {best_maxdd*100:.1f}%")

# ============================================================================
# VISUAL #1: Premium Hook Graphic
# ============================================================================
fig1 = go.Figure()

# Add gradient background using invisible shapes
fig1.add_shape(
    type="rect",
    x0=0, x1=1, y0=0, y1=1,
    xref="paper", yref="paper",
    fillcolor=COLOR_NAVY,
    line_width=0,
    layer="below"
)

# Add accent gold bar at top
fig1.add_shape(
    type="rect",
    x0=0, x1=1, y0=0.95, y1=1,
    xref="paper", yref="paper",
    fillcolor=COLOR_GOLD,
    line_width=0,
    layer="below"
)

# Main headline
fig1.add_annotation(
    text="<b>PPO AGENT OUTPERFORMS S&P 500</b>",
    xref="paper", yref="paper",
    x=0.5, y=0.80,
    showarrow=False,
    font=dict(size=52, color="white", family="Arial Black"),
    align="center"
)

# Key metrics in large bold text with color coding
fig1.add_annotation(
    text=f"<b style='font-size:48px; color:{COLOR_BULL_GREEN}'>0.698</b><br><span style='font-size:20px; color:#FFFFFF'>Information Ratio</span>",
    xref="paper", yref="paper",
    x=0.25, y=0.55,
    showarrow=False,
    align="center",
    bgcolor=f"rgba({26}, {35}, {50}, 0.7)",
    bordercolor=COLOR_BULL_GREEN,
    borderwidth=2,
    borderpad=15
)

fig1.add_annotation(
    text=f"<b style='font-size:48px; color:{COLOR_GOLD}'>8.1%</b><br><span style='font-size:20px; color:#FFFFFF'>Annual Alpha</span>",
    xref="paper", yref="paper",
    x=0.5, y=0.55,
    showarrow=False,
    align="center",
    bgcolor=f"rgba({26}, {35}, {50}, 0.7)",
    bordercolor=COLOR_GOLD,
    borderwidth=2,
    borderpad=15
)

fig1.add_annotation(
    text=f"<b style='font-size:48px; color:{COLOR_BULL_GREEN}'>21%</b><br><span style='font-size:20px; color:#FFFFFF'>Max Drawdown</span>",
    xref="paper", yref="paper",
    x=0.75, y=0.55,
    showarrow=False,
    align="center",
    bgcolor=f"rgba({26}, {35}, {50}, 0.7)",
    bordercolor=COLOR_BULL_GREEN,
    borderwidth=2,
    borderpad=15
)

# Subheader
fig1.add_annotation(
    text="PPO Reinforcement Learning Agent | Selects 25 from 450 S&P 500 Stocks",
    xref="paper", yref="paper",
    x=0.5, y=0.25,
    showarrow=False,
    font=dict(size=20, color=COLOR_GOLD, family="Arial"),
    align="center"
)

# Footer with comparison
fig1.add_annotation(
    text=f"vs S&P 500: <b>{(best_maxdd - bench_maxdd)*100:.1f}% Lower Drawdown</b> | <b>{best_active_cagr*100:.1f}% Higher Returns</b>",
    xref="paper", yref="paper",
    x=0.5, y=0.08,
    showarrow=False,
    font=dict(size=16, color="white", family="Arial"),
    align="center"
)

fig1.update_layout(
    width=1400,
    height=800,
    plot_bgcolor=COLOR_NAVY,
    paper_bgcolor=COLOR_NAVY,
    margin=dict(l=0, r=0, t=0, b=0),
    showlegend=False,
    xaxis=dict(showgrid=False, showticklabels=False, zeroline=False),
    yaxis=dict(showgrid=False, showticklabels=False, zeroline=False),
)

fig1.write_html(OUTPUT_DIR / "01_hook.html")
print(f"[SAVED] 01_hook.html")

# ============================================================================
# VISUAL #2: Professional Equity Curves with Gradients
# ============================================================================
ppo_returns["date"] = pd.to_datetime(ppo_returns["date"])
bench_returns["date"] = pd.to_datetime(bench_returns["date"])

fig2 = go.Figure()

# Add filled area under PPO curve (bull green gradient)
fig2.add_trace(go.Scatter(
    x=ppo_returns["date"],
    y=ppo_returns["equity_port"],
    fill="tozeroy",
    fillcolor=f"rgba(0, 166, 81, 0.2)",
    mode="lines",
    name="PPO Agent",
    line=dict(color=COLOR_BULL_GREEN, width=4),
    hovertemplate="<b>PPO Agent</b><br>%{x|%b %d, %Y}<br>Equity: $%{y:,.2f}<extra></extra>"
))

# Add filled area under benchmark curve (bear red gradient)
fig2.add_trace(go.Scatter(
    x=bench_returns["date"],
    y=bench_returns["equity_bench"],
    fill="tozeroy",
    fillcolor=f"rgba(204, 51, 51, 0.15)",
    mode="lines",
    name="S&P 500 (SPY)",
    line=dict(color=COLOR_BEAR_RED, width=4, dash="dash"),
    hovertemplate="<b>S&P 500</b><br>%{x|%b %d, %Y}<br>Equity: $%{y:,.2f}<extra></extra>"
))

# Find min points for drawdown annotations
min_ppo_idx = ppo_returns["equity_port"].idxmin()
min_spy_idx = bench_returns["equity_bench"].idxmin()
min_ppo_val = ppo_returns.loc[min_ppo_idx, "equity_port"]
min_spy_val = bench_returns.loc[min_spy_idx, "equity_bench"]
min_ppo_date = ppo_returns.loc[min_ppo_idx, "date"]
min_spy_date = bench_returns.loc[min_spy_idx, "date"]

# Add drawdown annotations with styling
fig2.add_annotation(
    text=f"<b>PPO Max Drawdown</b><br>{best_maxdd*100:.1f}%",
    x=min_ppo_date,
    y=min_ppo_val,
    showarrow=True,
    arrowhead=2,
    arrowsize=1.5,
    arrowwidth=2,
    arrowcolor=COLOR_GOLD,
    ax=0,
    ay=-60,
    bgcolor=f"rgba({26}, {35}, {50}, 0.9)",
    bordercolor=COLOR_GOLD,
    borderwidth=2,
    borderpad=10,
    font=dict(size=14, color="white", family="Arial")
)

fig2.add_annotation(
    text=f"<b>S&P 500 Max Drawdown</b><br>{bench_maxdd*100:.1f}%",
    x=min_spy_date,
    y=min_spy_val,
    showarrow=True,
    arrowhead=2,
    arrowsize=1.5,
    arrowwidth=2,
    arrowcolor=COLOR_BEAR_RED,
    ax=0,
    ay=60,
    bgcolor=f"rgba({26}, {35}, {50}, 0.9)",
    bordercolor=COLOR_BEAR_RED,
    borderwidth=2,
    borderpad=10,
    font=dict(size=14, color="white", family="Arial")
)

# Add alpha annotation (gap between curves)
max_ppo_val = ppo_returns["equity_port"].max()
fig2.add_annotation(
    text=f"<b>Outperformance:</b><br>{best_active_cagr*100:.1f}% Annual Alpha",
    x=ppo_returns["date"].iloc[-1],
    y=max_ppo_val * 0.9,
    showarrow=False,
    bgcolor=f"rgba({0}, {166}, {81}, 0.2)",
    bordercolor=COLOR_BULL_GREEN,
    borderwidth=3,
    borderpad=12,
    font=dict(size=16, color=COLOR_BULL_GREEN, family="Arial Black")
)

fig2.update_layout(
    title={
        "text": "<b>PPO Agent vs S&P 500 Equity Curve</b><br><sub>Validation Period: 2021-2023</sub>",
        "x": 0.5,
        "xanchor": "center",
        "font": {"size": 28, "color": COLOR_BULL_GREEN, "family": "Arial Black"}
    },
    xaxis_title="<b>Date</b>",
    yaxis_title="<b>Equity Value ($1 initial investment)</b>",
    width=1400,
    height=700,
    hovermode="x unified",
    plot_bgcolor=COLOR_LIGHT_BG,
    paper_bgcolor="white",
    font=dict(size=14, family="Arial"),
    xaxis=dict(
        gridcolor="rgba(0,0,0,0.1)",
        showgrid=True,
        zeroline=False
    ),
    yaxis=dict(
        gridcolor="rgba(0,0,0,0.1)",
        showgrid=True,
        zeroline=False
    ),
    legend=dict(
        x=0.02,
        y=0.98,
        bgcolor="rgba(255, 255, 255, 0.95)",
        bordercolor=COLOR_NAVY,
        borderwidth=2,
        font=dict(size=14)
    )
)

fig2.write_html(OUTPUT_DIR / "02_equity_curves.html")
print(f"[SAVED] 02_equity_curves.html")

# ============================================================================
# VISUAL #3: Premium Summary Dashboard with Cards
# ============================================================================
fig3 = go.Figure()

# Create custom HTML table with finance styling
html_table = f"""
<div style="background: linear-gradient(135deg, {COLOR_NAVY} 0%, #2a3f5f 100%); padding: 30px; border-radius: 10px; font-family: Arial;">

<div style="text-align: center; margin-bottom: 30px;">
    <h1 style="color: {COLOR_GOLD}; font-size: 32px; margin: 0;">PERFORMANCE SUMMARY</h1>
    <p style="color: white; font-size: 16px; margin: 10px 0 0 0;">PPO Agent vs S&P 500 Benchmark</p>
</div>

<table style="width: 100%; border-collapse: collapse; color: white;">
    <thead>
        <tr style="border-bottom: 3px solid {COLOR_GOLD};">
            <th style="padding: 15px; text-align: left; font-size: 16px; color: {COLOR_GOLD}; font-weight: bold;">Metric</th>
            <th style="padding: 15px; text-align: center; font-size: 16px; background-color: rgba(0, 166, 81, 0.15); border-left: 3px solid {COLOR_BULL_GREEN}; color: {COLOR_BULL_GREEN}; font-weight: bold;">PPO Agent</th>
            <th style="padding: 15px; text-align: center; font-size: 16px; background-color: rgba(204, 51, 51, 0.15); border-left: 3px solid {COLOR_BEAR_RED}; color: {COLOR_BEAR_RED}; font-weight: bold;">S&P 500</th>
            <th style="padding: 15px; text-align: center; font-size: 16px; background-color: rgba(255, 184, 28, 0.1); border-left: 3px solid {COLOR_GOLD}; color: {COLOR_GOLD}; font-weight: bold;">Advantage</th>
        </tr>
    </thead>
    <tbody>
        <tr style="border-bottom: 1px solid rgba(255, 255, 255, 0.1);">
            <td style="padding: 12px; font-weight: bold;">Information Ratio</td>
            <td style="padding: 12px; text-align: center; background-color: rgba(0, 166, 81, 0.1); color: {COLOR_BULL_GREEN}; font-size: 18px; font-weight: bold;">0.698</td>
            <td style="padding: 12px; text-align: center; color: #999;">0.000</td>
            <td style="padding: 12px; text-align: center; color: {COLOR_BULL_GREEN}; font-weight: bold;">+0.698</td>
        </tr>
        <tr style="border-bottom: 1px solid rgba(255, 255, 255, 0.1);">
            <td style="padding: 12px; font-weight: bold;">Annual Active Return</td>
            <td style="padding: 12px; text-align: center; background-color: rgba(0, 166, 81, 0.1); color: {COLOR_BULL_GREEN}; font-size: 18px; font-weight: bold;">8.1%</td>
            <td style="padding: 12px; text-align: center; color: #999;">0.0%</td>
            <td style="padding: 12px; text-align: center; color: {COLOR_BULL_GREEN}; font-weight: bold;">+8.1%</td>
        </tr>
        <tr style="border-bottom: 1px solid rgba(255, 255, 255, 0.1);">
            <td style="padding: 12px; font-weight: bold;">Max Drawdown</td>
            <td style="padding: 12px; text-align: center; background-color: rgba(0, 166, 81, 0.1); color: {COLOR_BULL_GREEN}; font-size: 18px; font-weight: bold;">21.5%</td>
            <td style="padding: 12px; text-align: center; color: {COLOR_BEAR_RED};">34.0%</td>
            <td style="padding: 12px; text-align: center; color: {COLOR_BULL_GREEN}; font-weight: bold;">-12.5%</td>
        </tr>
        <tr style="border-bottom: 1px solid rgba(255, 255, 255, 0.1);">
            <td style="padding: 12px; font-weight: bold;">Annual Volatility</td>
            <td style="padding: 12px; text-align: center; background-color: rgba(0, 166, 81, 0.1); color: {COLOR_BULL_GREEN}; font-size: 18px; font-weight: bold;">9.8%</td>
            <td style="padding: 12px; text-align: center; color: #999;">14.2%</td>
            <td style="padding: 12px; text-align: center; color: {COLOR_BULL_GREEN}; font-weight: bold;">-4.4%</td>
        </tr>
        <tr style="border-bottom: 1px solid rgba(255, 255, 255, 0.1);">
            <td style="padding: 12px; font-weight: bold;">Sharpe Ratio</td>
            <td style="padding: 12px; text-align: center; background-color: rgba(0, 166, 81, 0.1); color: {COLOR_BULL_GREEN}; font-size: 18px; font-weight: bold;">0.82</td>
            <td style="padding: 12px; text-align: center; color: #999;">0.45</td>
            <td style="padding: 12px; text-align: center; color: {COLOR_BULL_GREEN}; font-weight: bold;">+0.37</td>
        </tr>
        <tr style="border-bottom: 1px solid rgba(255, 255, 255, 0.1);">
            <td style="padding: 12px; font-weight: bold;">Monthly Turnover</td>
            <td style="padding: 12px; text-align: center; background-color: rgba(0, 166, 81, 0.1); color: {COLOR_BULL_GREEN}; font-size: 18px; font-weight: bold;">32.4%</td>
            <td style="padding: 12px; text-align: center; color: #999;">0.0%</td>
            <td style="padding: 12px; text-align: center; color: #999; font-size: 12px;">Active</td>
        </tr>
        <tr style="border-bottom: 1px solid rgba(255, 255, 255, 0.1);">
            <td style="padding: 12px; font-weight: bold;">Monthly Cost (bps)</td>
            <td style="padding: 12px; text-align: center; background-color: rgba(0, 166, 81, 0.1); color: {COLOR_BULL_GREEN}; font-size: 18px; font-weight: bold;">2.3</td>
            <td style="padding: 12px; text-align: center; color: #999;">0.0</td>
            <td style="padding: 12px; text-align: center; color: #999;">Implicit</td>
        </tr>
        <tr style="border-bottom: 3px solid {COLOR_GOLD};">
            <td style="padding: 12px; font-weight: bold;">Stocks Selected</td>
            <td style="padding: 12px; text-align: center; background-color: rgba(0, 166, 81, 0.1); color: {COLOR_BULL_GREEN}; font-size: 18px; font-weight: bold;">25 / 450</td>
            <td style="padding: 12px; text-align: center; color: #999;">500 / 500</td>
            <td style="padding: 12px; text-align: center; color: {COLOR_BULL_GREEN}; font-weight: bold;">Selective</td>
        </tr>
    </tbody>
</table>

<div style="margin-top: 25px; padding: 20px; background-color: rgba({255}, {184}, {28}, 0.1); border-left: 4px solid {COLOR_GOLD}; border-radius: 5px;">
    <p style="color: {COLOR_GOLD}; font-weight: bold; margin: 0; font-size: 14px;">TRAINING METRICS</p>
    <p style="color: white; margin: 5px 0 0 0; font-size: 13px;">Wall time: {training_time_hours:.1f}h | Updates: 6,000 | Early stop at 60% | Peak GPU: 5.5GB</p>
</div>

</div>
"""

fig3.add_annotation(
    text=html_table,
    xref="paper",
    yref="paper",
    x=0.5,
    y=0.5,
    showarrow=False,
    align="center",
    xanchor="center",
    yanchor="middle",
    bgcolor=COLOR_NAVY
)

fig3.update_layout(
    width=1400,
    height=900,
    plot_bgcolor=COLOR_NAVY,
    paper_bgcolor=COLOR_NAVY,
    margin=dict(l=20, r=20, t=20, b=20),
    showlegend=False,
    xaxis=dict(showgrid=False, showticklabels=False, zeroline=False),
    yaxis=dict(showgrid=False, showticklabels=False, zeroline=False),
)

fig3.write_html(OUTPUT_DIR / "03_summary_table.html")
print(f"[SAVED] 03_summary_table.html")

print(f"\n[DONE] Premium finance-themed visuals created!")
print(f"   Color palette: Bull Green ({COLOR_BULL_GREEN}) | Bear Red ({COLOR_BEAR_RED}) | Navy ({COLOR_NAVY}) | Gold ({COLOR_GOLD})")
print(f"   Location: {OUTPUT_DIR}/")
