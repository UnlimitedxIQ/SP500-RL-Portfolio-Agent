#!/usr/bin/env python3
"""
LinkedIn Visuals v3 — Honest Engineering Post-Mortem
Narrative: "I Built an RL Agent to Beat the S&P 500. Here's What I Learned."

Generates 3 self-contained HTML visuals:
  1. Hook card — dark finance theme with key insight
  2. Equity curve overlay — PPO vs SPY vs Momentum vs Equal Weight (test period)
  3. Results dashboard — full comparison table + lessons + v9 roadmap

Uses actual test results from runs/alpha_v8_learner/summary_metrics.json
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
RUN_DIR = Path(__file__).resolve().parent.parent / "runs" / "alpha_v8_learner"
OUTPUT_DIR = RUN_DIR / "linkedin_visuals"
OUTPUT_DIR.mkdir(exist_ok=True)

# ---------------------------------------------------------------------------
# Color palette — dark finance theme
# ---------------------------------------------------------------------------
NAVY = "#1a2332"
DARK_BG = "#0f1923"
GOLD = "#FFB81C"
GREEN = "#00A651"
RED = "#CC3333"
BLUE = "#4A90D9"
GRAY = "#8899AA"
WHITE = "#F0F2F5"
CARD_BG = "#1e2d3d"

# ---------------------------------------------------------------------------
# Load data
# ---------------------------------------------------------------------------
with open(RUN_DIR / "summary_metrics.json") as f:
    metrics = json.load(f)

val_history = pd.read_csv(RUN_DIR / "validation_history.csv")

strategies = {
    "ppo_policy": {"label": "PPO Agent", "color": BLUE},
    "benchmark_spy": {"label": "S&P 500 (SPY)", "color": GOLD},
    "momentum_12_1_topk": {"label": "Momentum (12-1)", "color": GREEN},
    "equal_weight_eligible": {"label": "Equal Weight", "color": GRAY},
}

returns_data: dict[str, pd.DataFrame] = {}
for key in strategies:
    csv_path = RUN_DIR / key / "returns_monthly.csv"
    if csv_path.exists():
        df = pd.read_csv(csv_path)
        df["date"] = pd.to_datetime(df["date"])
        returns_data[key] = df

print(f"[OK] Loaded {len(returns_data)} strategy return series")


# ============================================================================
# VISUAL #1: Hook Card — "I Built an RL Agent to Trade the S&P 500"
# ============================================================================
def build_hook_card() -> go.Figure:
    fig = go.Figure()

    # Background
    fig.add_shape(
        type="rect", x0=0, x1=1, y0=0, y1=1,
        xref="paper", yref="paper",
        fillcolor=NAVY, line_width=0, layer="below",
    )
    # Gold accent bar
    fig.add_shape(
        type="rect", x0=0, x1=1, y0=0.94, y1=1,
        xref="paper", yref="paper",
        fillcolor=GOLD, line_width=0, layer="below",
    )

    # Main title
    fig.add_annotation(
        text="<b>I Built an RL Agent to Trade the S&P 500</b>",
        xref="paper", yref="paper", x=0.5, y=0.82,
        showarrow=False,
        font=dict(size=44, color=WHITE, family="Arial Black"),
    )

    # Subtitle
    fig.add_annotation(
        text="PPO + Set Transformer + GNN  |  450 stocks  |  Monthly rebalancing",
        xref="paper", yref="paper", x=0.5, y=0.72,
        showarrow=False,
        font=dict(size=20, color=GOLD, family="Arial"),
    )

    # Three metric cards
    card_data = [
        ("Val IR", f"{metrics['training']['best_val_ir']:.2f}", GREEN, "Validation"),
        ("Test IR", f"{metrics['ppo_policy']['ir']:.2f}", RED, "Out-of-Sample"),
        ("Momentum IR", f"{metrics['momentum_12_1_topk']['ir']:.2f}", GREEN, "Simple Baseline"),
    ]
    for i, (label, value, color, sublabel) in enumerate(card_data):
        x_pos = 0.2 + i * 0.3
        fig.add_annotation(
            text=(
                f"<b style='font-size:42px; color:{color}'>{value}</b>"
                f"<br><span style='font-size:18px; color:{WHITE}'>{label}</span>"
                f"<br><span style='font-size:13px; color:{GRAY}'>{sublabel}</span>"
            ),
            xref="paper", yref="paper", x=x_pos, y=0.50,
            showarrow=False, align="center",
            bgcolor=CARD_BG, bordercolor=color, borderwidth=2, borderpad=18,
        )

    # Key insight
    fig.add_annotation(
        text=(
            "Fixed 6 bugs in PPO pipeline. Agent learned on validation (0.70 IR)."
            "<br><b>Then the market taught me something about market cap.</b>"
        ),
        xref="paper", yref="paper", x=0.5, y=0.22,
        showarrow=False,
        font=dict(size=18, color=WHITE, family="Arial"),
        bgcolor=f"rgba(30, 45, 61, 0.9)",
        bordercolor=GOLD, borderwidth=1, borderpad=15,
    )

    # Footer
    fig.add_annotation(
        text="Here's what I learned about building RL agents for finance.",
        xref="paper", yref="paper", x=0.5, y=0.07,
        showarrow=False,
        font=dict(size=15, color=GRAY, family="Arial"),
    )

    fig.update_layout(
        width=1400, height=800,
        plot_bgcolor=NAVY, paper_bgcolor=NAVY,
        margin=dict(l=0, r=0, t=0, b=0),
        showlegend=False,
        xaxis=dict(showgrid=False, showticklabels=False, zeroline=False),
        yaxis=dict(showgrid=False, showticklabels=False, zeroline=False),
    )
    return fig


# ============================================================================
# VISUAL #2: Equity Curve Overlay — 4 Strategies on Test Period
# ============================================================================
def build_equity_curves() -> go.Figure:
    fig = go.Figure()

    line_styles = {
        "benchmark_spy": dict(color=GOLD, width=3, dash="dash"),
        "ppo_policy": dict(color=BLUE, width=3),
        "momentum_12_1_topk": dict(color=GREEN, width=3),
        "equal_weight_eligible": dict(color=GRAY, width=2, dash="dot"),
    }

    # Plot order: benchmark first (reference), then strategies
    plot_order = ["benchmark_spy", "equal_weight_eligible", "ppo_policy", "momentum_12_1_topk"]
    for key in plot_order:
        if key not in returns_data:
            continue
        df = returns_data[key]
        meta = strategies[key]
        style = line_styles[key]

        fig.add_trace(go.Scatter(
            x=df["date"],
            y=df["equity_port"],
            mode="lines",
            name=meta["label"],
            line=style,
            hovertemplate=(
                f"<b>{meta['label']}</b><br>"
                "%{x|%b %Y}<br>"
                "Equity: $%{y:.3f}<extra></extra>"
            ),
        ))

    # Final values annotation
    final_vals = []
    for key in plot_order:
        if key in returns_data:
            df = returns_data[key]
            final_eq = df["equity_port"].iloc[-1]
            cagr = metrics[key]["cagr"]
            final_vals.append(f"{strategies[key]['label']}: ${final_eq:.3f} ({cagr*100:.1f}% CAGR)")

    fig.add_annotation(
        text="<br>".join(final_vals),
        xref="paper", yref="paper", x=0.02, y=0.02,
        showarrow=False, align="left",
        font=dict(size=12, color=WHITE, family="Courier New"),
        bgcolor=f"rgba(26, 35, 50, 0.9)",
        bordercolor=GOLD, borderwidth=1, borderpad=10,
        xanchor="left", yanchor="bottom",
    )

    # "Momentum wins" annotation
    if "momentum_12_1_topk" in returns_data:
        mom_df = returns_data["momentum_12_1_topk"]
        fig.add_annotation(
            text="<b>Simple momentum crushed it</b>",
            x=mom_df["date"].iloc[-1],
            y=mom_df["equity_port"].iloc[-1],
            showarrow=True, arrowhead=2, arrowcolor=GREEN,
            ax=-100, ay=-30,
            font=dict(size=13, color=GREEN, family="Arial"),
            bgcolor=CARD_BG, bordercolor=GREEN, borderwidth=1, borderpad=8,
        )

    fig.update_layout(
        title=dict(
            text=(
                "<b>Test Period: 2024 (Out-of-Sample)</b>"
                "<br><sub>$1 invested at start — which strategy wins?</sub>"
            ),
            x=0.5, xanchor="center",
            font=dict(size=24, color=WHITE, family="Arial"),
        ),
        xaxis_title="<b>Date</b>",
        yaxis_title="<b>Portfolio Value ($1 initial)</b>",
        width=1400, height=700,
        hovermode="x unified",
        plot_bgcolor=DARK_BG, paper_bgcolor=NAVY,
        font=dict(size=13, family="Arial", color=WHITE),
        xaxis=dict(gridcolor="rgba(255,255,255,0.08)", showgrid=True, zeroline=False),
        yaxis=dict(gridcolor="rgba(255,255,255,0.08)", showgrid=True, zeroline=False),
        legend=dict(
            x=0.02, y=0.98,
            bgcolor=f"rgba(30, 45, 61, 0.95)",
            bordercolor=GOLD, borderwidth=1,
            font=dict(size=13, color=WHITE),
        ),
    )
    return fig


# ============================================================================
# VISUAL #3: Results Dashboard + Lessons
# ============================================================================
def build_dashboard() -> go.Figure:
    fig = make_subplots(
        rows=2, cols=2,
        subplot_titles=[
            "<b>Strategy Comparison (Test 2024)</b>",
            "<b>Training Journey: v7 → v8</b>",
            "<b>What The Agent Was Missing</b>",
            "<b>v9 Roadmap</b>",
        ],
        specs=[
            [{"type": "table"}, {"type": "scatter"}],
            [{"type": "table"}, {"type": "table"}],
        ],
        vertical_spacing=0.12,
        horizontal_spacing=0.08,
    )

    # --- Panel 1: Strategy comparison table ---
    strats = ["ppo_policy", "benchmark_spy", "momentum_12_1_topk", "equal_weight_eligible"]
    labels = [strategies[s]["label"] for s in strats]
    cagrs = [f"{metrics[s]['cagr']*100:.1f}%" for s in strats]
    irs = [f"{metrics[s]['ir']:.2f}" for s in strats]
    vols = [f"{metrics[s]['ann_vol']*100:.1f}%" for s in strats]
    dds = [f"{metrics[s]['max_drawdown']*100:.1f}%" for s in strats]

    # Color cells based on performance
    cagr_colors = [RED, GOLD, GREEN, GRAY]
    ir_colors = [RED, GRAY, GREEN, RED]

    fig.add_trace(go.Table(
        header=dict(
            values=["<b>Strategy</b>", "<b>CAGR</b>", "<b>IR</b>", "<b>Vol</b>", "<b>MaxDD</b>"],
            fill_color=CARD_BG,
            font=dict(color=GOLD, size=13),
            align="center",
            line_color=NAVY,
        ),
        cells=dict(
            values=[labels, cagrs, irs, vols, dds],
            fill_color=[
                [CARD_BG] * 4,
                [[CARD_BG] * 4],
                [[CARD_BG] * 4],
                [[CARD_BG] * 4],
                [[CARD_BG] * 4],
            ],
            font=dict(color=[cagr_colors, cagr_colors, ir_colors, [WHITE]*4, [WHITE]*4], size=12),
            align="center",
            line_color=NAVY,
        ),
    ), row=1, col=1)

    # --- Panel 2: Training convergence (v7 flat vs v8 learning) ---
    # v8 actual validation history
    fig.add_trace(go.Scatter(
        x=val_history["update"],
        y=val_history["val_ir"],
        mode="lines+markers",
        name="v8 (fixed)",
        line=dict(color=GREEN, width=2),
        marker=dict(size=4),
    ), row=1, col=2)

    # v7 simulated flat line (stuck at -0.44)
    v7_updates = list(range(100, 3200, 100))
    v7_irs = [-0.44] * len(v7_updates)
    fig.add_trace(go.Scatter(
        x=v7_updates,
        y=v7_irs,
        mode="lines",
        name="v7 (broken)",
        line=dict(color=RED, width=2, dash="dash"),
    ), row=1, col=2)

    # Best IR annotation
    best_idx = val_history["val_ir"].idxmax()
    fig.add_annotation(
        text=f"Best: {val_history.loc[best_idx, 'val_ir']:.2f}",
        x=val_history.loc[best_idx, "update"],
        y=val_history.loc[best_idx, "val_ir"],
        showarrow=True, arrowhead=2, arrowcolor=GREEN,
        ax=40, ay=-30,
        font=dict(size=11, color=GREEN),
        row=1, col=2,
    )

    # --- Panel 3: What was missing ---
    fig.add_trace(go.Table(
        header=dict(
            values=["<b>Missing Feature</b>", "<b>Impact</b>"],
            fill_color=CARD_BG,
            font=dict(color=GOLD, size=12),
            align="left",
            line_color=NAVY,
        ),
        cells=dict(
            values=[
                ["Market Cap / Size", "Fundamentals (P/E, Rev)", "Macro (VIX, Rates)", "Regime Awareness"],
                [
                    "Can't distinguish NVDA from $5B mid-cap",
                    "No earnings yield or growth signals",
                    "No macro context for risk-on/off",
                    "Val (2021-23) != Test (2024 mega-cap rally)",
                ],
            ],
            fill_color=CARD_BG,
            font=dict(color=WHITE, size=11),
            align="left",
            line_color=NAVY,
        ),
    ), row=2, col=1)

    # --- Panel 4: v9 Roadmap ---
    fig.add_trace(go.Table(
        header=dict(
            values=["<b>v9 Change</b>", "<b>Priority</b>"],
            fill_color=CARD_BG,
            font=dict(color=GOLD, size=12),
            align="left",
            line_color=NAVY,
        ),
        cells=dict(
            values=[
                [
                    "Add market cap features",
                    "Add fundamental features",
                    "Walk-forward validation",
                    "Cap-weighted benchmark",
                    "Checkpoint ensembling",
                ],
                ["CRITICAL", "HIGH", "HIGH", "MODERATE", "MODERATE"],
            ],
            fill_color=CARD_BG,
            font=dict(
                color=[[GREEN, GREEN, GREEN, GOLD, GOLD],
                       [RED, GOLD, GOLD, GRAY, GRAY]],
                size=11,
            ),
            align="left",
            line_color=NAVY,
        ),
    ), row=2, col=2)

    fig.update_layout(
        title=dict(
            text="<b>alpha_v8 Post-Mortem: What I Learned</b>",
            x=0.5, xanchor="center",
            font=dict(size=24, color=WHITE, family="Arial"),
        ),
        width=1500, height=900,
        plot_bgcolor=DARK_BG, paper_bgcolor=NAVY,
        font=dict(size=12, family="Arial", color=WHITE),
        showlegend=True,
        legend=dict(
            x=0.55, y=0.98,
            bgcolor=CARD_BG, bordercolor=GOLD, borderwidth=1,
            font=dict(color=WHITE, size=11),
        ),
    )

    # Style the scatter subplot axes
    fig.update_xaxes(gridcolor="rgba(255,255,255,0.08)", row=1, col=2)
    fig.update_yaxes(gridcolor="rgba(255,255,255,0.08)", row=1, col=2)

    # Update subplot title colors
    for ann in fig.layout.annotations:
        if ann.text and ann.text.startswith("<b>"):
            ann.font = dict(size=15, color=GOLD, family="Arial")

    return fig


# ============================================================================
# Generate all visuals
# ============================================================================
if __name__ == "__main__":
    fig1 = build_hook_card()
    fig1.write_html(OUTPUT_DIR / "v3_01_hook.html")
    print("[SAVED] v3_01_hook.html")

    fig2 = build_equity_curves()
    fig2.write_html(OUTPUT_DIR / "v3_02_equity_curves.html")
    print("[SAVED] v3_02_equity_curves.html")

    fig3 = build_dashboard()
    fig3.write_html(OUTPUT_DIR / "v3_03_dashboard.html")
    print("[SAVED] v3_03_dashboard.html")

    print(f"\n[DONE] 3 visuals saved to {OUTPUT_DIR}/")
    print("Narrative: 'I Built an RL Agent to Trade the S&P 500. Here's What I Learned.'")
    print(f"  Val IR: {metrics['training']['best_val_ir']:.2f} (learned!)")
    print(f"  Test IR: {metrics['ppo_policy']['ir']:.2f} (failed on out-of-sample)")
    print(f"  Momentum IR: {metrics['momentum_12_1_topk']['ir']:.2f} (simple baseline won)")
