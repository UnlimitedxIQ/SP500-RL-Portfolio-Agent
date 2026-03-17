#!/usr/bin/env python3
"""
LinkedIn Visuals v4 — Nano Banana Prompts + Premium 1080x1080 Data Charts

Deliverables:
  1. Nano Banana image prompts (printed to console)
  2. Equity curve overlay (1080x1080 square)
  3. Strategy comparison horizontal bars (1080x1080 square)
  4. Training journey — val_ir over updates (1080x1080 square)

All data from runs/alpha_v8_learner/ — no fake numbers.
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
RUN_DIR = Path(__file__).resolve().parent.parent / "runs" / "alpha_v8_learner"
OUTPUT_DIR = RUN_DIR / "linkedin_visuals"
OUTPUT_DIR.mkdir(exist_ok=True)

# ---------------------------------------------------------------------------
# GitHub-dark color palette
# ---------------------------------------------------------------------------
NAVY = "#0d1117"
CARD_BG = "#161b22"
GOLD = "#f0b429"
GREEN = "#2ea043"
RED = "#da3633"
BLUE = "#58a6ff"
GRAY = "#8b949e"
WHITE = "#e6edf3"

GRID_COLOR = "rgba(230, 237, 243, 0.05)"
MONO_FONT = "JetBrains Mono, SF Mono, Courier New, monospace"

# ---------------------------------------------------------------------------
# Shared layout helper
# ---------------------------------------------------------------------------
def square_layout(**overrides) -> dict:
    base = dict(
        width=1080,
        height=1080,
        plot_bgcolor=NAVY,
        paper_bgcolor=NAVY,
        font=dict(size=13, family=MONO_FONT, color=WHITE),
        margin=dict(l=80, r=40, t=100, b=80),
    )
    base.update(overrides)
    return base


# ---------------------------------------------------------------------------
# Load real data
# ---------------------------------------------------------------------------
with open(RUN_DIR / "summary_metrics.json") as f:
    metrics = json.load(f)

val_history = pd.read_csv(RUN_DIR / "validation_history.csv")

STRATEGIES = {
    "ppo_policy": {"label": "PPO Agent", "color": BLUE},
    "benchmark_spy": {"label": "S&P 500 (SPY)", "color": GOLD},
    "momentum_12_1_topk": {"label": "Momentum 12-1", "color": GREEN},
    "equal_weight_eligible": {"label": "Equal Weight", "color": GRAY},
}

returns_data: dict[str, pd.DataFrame] = {}
for key in STRATEGIES:
    csv_path = RUN_DIR / key / "returns_monthly.csv"
    if csv_path.exists():
        df = pd.read_csv(csv_path)
        df["date"] = pd.to_datetime(df["date"])
        returns_data[key] = df

print(f"[OK] Loaded {len(returns_data)} strategy return series")


# ============================================================================
# CHART 1: Equity Curve Overlay (1080x1080)
# ============================================================================
def build_equity_curve_square() -> go.Figure:
    fig = go.Figure()

    line_styles = {
        "benchmark_spy": dict(color=GOLD, width=3, dash="dash"),
        "ppo_policy": dict(color=BLUE, width=3),
        "momentum_12_1_topk": dict(color=GREEN, width=3),
        "equal_weight_eligible": dict(color=GRAY, width=2, dash="dot"),
    }

    plot_order = ["equal_weight_eligible", "benchmark_spy", "ppo_policy", "momentum_12_1_topk"]

    for key in plot_order:
        if key not in returns_data:
            continue
        df = returns_data[key]
        meta = STRATEGIES[key]
        style = line_styles[key]

        # Prepend $1.00 starting point
        dates = pd.concat([pd.Series([df["date"].iloc[0] - pd.Timedelta(days=1)]), df["date"]])
        equity = pd.concat([pd.Series([1.0]), df["equity_port"]])

        fig.add_trace(go.Scatter(
            x=dates,
            y=equity,
            mode="lines",
            name=meta["label"],
            line=style,
            hovertemplate=(
                f"<b>{meta['label']}</b><br>"
                "%{x|%b %Y}<br>"
                "$%{y:.3f}<extra></extra>"
            ),
        ))

    # Annotate final values at right edge
    for key in plot_order:
        if key not in returns_data:
            continue
        df = returns_data[key]
        final_eq = df["equity_port"].iloc[-1]
        cagr = metrics[key]["cagr"]
        meta = STRATEGIES[key]

        fig.add_annotation(
            x=df["date"].iloc[-1],
            y=final_eq,
            text=f"  ${final_eq:.2f} ({cagr*100:.0f}%)",
            showarrow=False,
            xanchor="left",
            font=dict(size=12, color=meta["color"], family=MONO_FONT),
        )

    fig.update_layout(
        **square_layout(
            title=dict(
                text=(
                    "<b>Test Period Equity Curves</b>"
                    "<br><span style='font-size:14px; color:#8b949e'>"
                    "Jan — Nov 2024  |  $1.00 initial investment</span>"
                ),
                x=0.5, xanchor="center",
                font=dict(size=26, color=WHITE, family=MONO_FONT),
            ),
            xaxis=dict(
                title=None,
                gridcolor=GRID_COLOR,
                showgrid=True,
                zeroline=False,
                tickformat="%b '%y",
                tickfont=dict(size=12, color=GRAY),
            ),
            yaxis=dict(
                title=dict(text="Portfolio Value ($)", font=dict(size=13, color=GRAY)),
                gridcolor=GRID_COLOR,
                showgrid=True,
                zeroline=False,
                tickprefix="$",
                tickfont=dict(size=12, color=GRAY),
            ),
            legend=dict(
                x=0.02, y=0.98,
                bgcolor="rgba(22, 27, 34, 0.92)",
                bordercolor="rgba(240, 180, 41, 0.3)",
                borderwidth=1,
                font=dict(size=13, color=WHITE, family=MONO_FONT),
            ),
            hovermode="x unified",
            margin=dict(l=80, r=120, t=110, b=60),
        )
    )
    return fig


# ============================================================================
# CHART 2: Strategy Comparison Horizontal Bars (1080x1080)
# ============================================================================
def build_strategy_bars_square() -> go.Figure:
    fig = go.Figure()

    strat_order = ["momentum_12_1_topk", "benchmark_spy", "equal_weight_eligible", "ppo_policy"]
    labels = [STRATEGIES[s]["label"] for s in strat_order]

    metric_configs = [
        ("CAGR", lambda s: metrics[s]["cagr"] * 100, "%", BLUE),
        ("Info Ratio", lambda s: metrics[s]["ir"], "", GOLD),
        ("Volatility", lambda s: metrics[s]["ann_vol"] * 100, "%", GRAY),
        ("Max DD", lambda s: -metrics[s]["max_drawdown"] * 100, "%", RED),
    ]

    bar_height = 0.18
    offsets = [-1.5, -0.5, 0.5, 1.5]

    for i, (metric_name, extractor, suffix, color) in enumerate(metric_configs):
        values = [extractor(s) for s in strat_order]
        y_positions = [j + offsets[i] * bar_height for j in range(len(strat_order))]

        text_labels = []
        for v in values:
            if suffix == "%":
                text_labels.append(f"{v:+.1f}{suffix}" if metric_name != "Volatility" else f"{abs(v):.1f}{suffix}")
            else:
                text_labels.append(f"{v:+.2f}")

        fig.add_trace(go.Bar(
            y=y_positions,
            x=values,
            orientation="h",
            name=metric_name,
            marker_color=color,
            text=text_labels,
            textposition="outside",
            textfont=dict(size=11, color=WHITE, family=MONO_FONT),
            width=bar_height,
            hovertemplate=f"<b>{metric_name}</b>: %{{x:.2f}}<extra></extra>",
        ))

    # Zero reference line
    fig.add_vline(x=0, line=dict(color="rgba(230, 237, 243, 0.2)", width=1))

    fig.update_layout(
        **square_layout(
            title=dict(
                text=(
                    "<b>Strategy Comparison</b>"
                    "<br><span style='font-size:14px; color:#8b949e'>"
                    "Test Period Jan — Nov 2024  |  4 strategies x 4 metrics</span>"
                ),
                x=0.5, xanchor="center",
                font=dict(size=26, color=WHITE, family=MONO_FONT),
            ),
            yaxis=dict(
                tickvals=list(range(len(strat_order))),
                ticktext=labels,
                tickfont=dict(size=14, color=WHITE, family=MONO_FONT),
                gridcolor=GRID_COLOR,
                showgrid=False,
            ),
            xaxis=dict(
                title=None,
                gridcolor=GRID_COLOR,
                showgrid=True,
                zeroline=False,
                tickfont=dict(size=11, color=GRAY),
            ),
            legend=dict(
                orientation="h",
                x=0.5, xanchor="center",
                y=-0.05,
                bgcolor="rgba(22, 27, 34, 0.92)",
                bordercolor="rgba(240, 180, 41, 0.3)",
                borderwidth=1,
                font=dict(size=13, color=WHITE, family=MONO_FONT),
            ),
            barmode="group",
            bargroupgap=0.15,
            margin=dict(l=160, r=80, t=110, b=80),
        )
    )
    return fig


# ============================================================================
# CHART 3: Training Journey — Val IR Over Updates (1080x1080)
# ============================================================================
def build_training_journey_square() -> go.Figure:
    fig = go.Figure()

    # Only show meaningful data (before early-stop flatline)
    # Find where val_ir first becomes the repeating flatline value
    flatline_val = val_history["val_ir"].iloc[-1]
    meaningful = val_history[
        (val_history["val_ir"] != flatline_val) | (val_history.index <= val_history[val_history["val_ir"] != flatline_val].index.max() + 3)
    ].copy()
    # Actually, let's show the full picture — the flatline IS the story
    full = val_history.copy()

    # Main v8 line
    fig.add_trace(go.Scatter(
        x=full["update"],
        y=full["val_ir"],
        mode="lines+markers",
        name="v8 Val IR",
        line=dict(color=GREEN, width=2.5),
        marker=dict(size=5, color=GREEN),
        hovertemplate="Update %{x:.0f}<br>Val IR: %{y:.3f}<extra></extra>",
    ))

    # v7 baseline (flat at -0.44)
    fig.add_trace(go.Scatter(
        x=[100, 6000],
        y=[-0.44, -0.44],
        mode="lines",
        name="v7 baseline (broken)",
        line=dict(color=RED, width=2, dash="dash"),
    ))

    # Breakeven reference line
    fig.add_hline(
        y=0, line=dict(color="rgba(230, 237, 243, 0.2)", width=1, dash="dash"),
        annotation_text="IR = 0 (breakeven)",
        annotation_font=dict(size=11, color=GRAY, family=MONO_FONT),
        annotation_position="top left",
    )

    # Peak annotation
    best_idx = val_history["val_ir"].idxmax()
    best_update = val_history.loc[best_idx, "update"]
    best_ir = val_history.loc[best_idx, "val_ir"]

    fig.add_trace(go.Scatter(
        x=[best_update],
        y=[best_ir],
        mode="markers",
        name="Peak",
        marker=dict(size=14, color=GOLD, symbol="star", line=dict(width=2, color=WHITE)),
        showlegend=False,
        hovertemplate=f"Peak: IR {best_ir:.3f} at update {best_update:.0f}<extra></extra>",
    ))

    fig.add_annotation(
        x=best_update,
        y=best_ir,
        text=(
            f"<b>Peak IR: {best_ir:.2f}</b>"
            f"<br><span style='font-size:11px'>Update {best_update:.0f}</span>"
        ),
        showarrow=True,
        arrowhead=2,
        arrowcolor=GOLD,
        arrowwidth=2,
        ax=80,
        ay=-50,
        font=dict(size=13, color=WHITE, family=MONO_FONT),
        bgcolor=CARD_BG,
        bordercolor=GOLD,
        borderwidth=1,
        borderpad=8,
    )

    # Collapse annotation
    fig.add_annotation(
        x=2300,
        y=-0.23,
        text=(
            "<b>Collapsed</b>"
            "<br><span style='font-size:11px'>Early stop triggered</span>"
        ),
        showarrow=True,
        arrowhead=2,
        arrowcolor=RED,
        arrowwidth=2,
        ax=80,
        ay=40,
        font=dict(size=13, color=WHITE, family=MONO_FONT),
        bgcolor=CARD_BG,
        bordercolor=RED,
        borderwidth=1,
        borderpad=8,
    )

    # Shade the "learning" zone
    fig.add_vrect(
        x0=100, x1=2000,
        fillcolor="rgba(46, 160, 67, 0.06)",
        line_width=0,
        annotation_text="Learning",
        annotation_position="top",
        annotation_font=dict(size=12, color=GREEN, family=MONO_FONT),
    )

    fig.add_vrect(
        x0=2100, x1=6000,
        fillcolor="rgba(218, 54, 51, 0.04)",
        line_width=0,
        annotation_text="Collapsed / Flatline",
        annotation_position="top",
        annotation_font=dict(size=12, color=RED, family=MONO_FONT),
    )

    fig.update_layout(
        **square_layout(
            title=dict(
                text=(
                    "<b>Training Journey: Validation IR</b>"
                    "<br><span style='font-size:14px; color:#8b949e'>"
                    "6,000 PPO updates  |  Peaked then collapsed</span>"
                ),
                x=0.5, xanchor="center",
                font=dict(size=26, color=WHITE, family=MONO_FONT),
            ),
            xaxis=dict(
                title=dict(text="PPO Update", font=dict(size=13, color=GRAY)),
                gridcolor=GRID_COLOR,
                showgrid=True,
                zeroline=False,
                tickfont=dict(size=12, color=GRAY),
                dtick=1000,
            ),
            yaxis=dict(
                title=dict(text="Validation IR", font=dict(size=13, color=GRAY)),
                gridcolor=GRID_COLOR,
                showgrid=True,
                zeroline=False,
                tickfont=dict(size=12, color=GRAY),
                range=[-0.7, 0.85],
            ),
            legend=dict(
                x=0.98, y=0.02,
                xanchor="right", yanchor="bottom",
                bgcolor="rgba(22, 27, 34, 0.92)",
                bordercolor="rgba(240, 180, 41, 0.3)",
                borderwidth=1,
                font=dict(size=13, color=WHITE, family=MONO_FONT),
            ),
            margin=dict(l=80, r=40, t=110, b=70),
        )
    )
    return fig


# ============================================================================
# Nano Banana Prompts
# ============================================================================
NANO_BANANA_PROMPTS = {
    "prompt_1_hook": (
        "A cinematic wide shot of a futuristic trading floor control room at night. "
        "Multiple curved ultrawide monitors display stock market candlestick charts, "
        "neural network node graphs, and portfolio allocation heatmaps in electric blue "
        "and gold on dark backgrounds. A single desk chair faces the screens, empty — "
        "implying the AI agent runs autonomously. Subtle green and red price ticker "
        "reflections on the glass desk surface. Dark navy atmosphere with volumetric "
        "lighting from the screens. No text overlays. Photorealistic, 8K, shallow depth "
        "of field focused on the main screen showing a rising equity curve that suddenly drops."
    ),
    "prompt_2_debugging": (
        "Split composition: left side shows a tangled mess of red wires and circuits "
        "sparking with error symbols, chaotic and broken — representing a broken ML "
        "training pipeline. Right side shows the same circuits now clean, organized, "
        "glowing blue and gold, with smooth data flowing through them — representing "
        "the fixed pipeline. The transition between left and right is a sharp diagonal "
        "line. Dark background. Technical/engineering aesthetic, not cartoon. Circuit "
        "board macro photography style. No text."
    ),
    "prompt_3_missing_data": (
        "A robot trader sitting at a desk, looking at a stock market screen through a "
        "narrow keyhole or tunnel vision opening. Outside the keyhole, clearly visible "
        "to the viewer but NOT to the robot, are floating holographic displays showing: "
        "a giant golden bar chart labeled with dollar signs (market cap), a pie chart "
        "(sector weights), newspaper headlines (sentiment), and a yield curve graph "
        "(macro). The robot only sees candlestick price charts through its narrow view. "
        "Moody blue and gold lighting. Conceptual illustration style, cinematic "
        "composition. No text overlays."
    ),
}


# ============================================================================
# Generate all outputs
# ============================================================================
if __name__ == "__main__":
    # Print Nano Banana prompts
    print("\n" + "=" * 70)
    print("NANO BANANA IMAGE PROMPTS")
    print("=" * 70)
    for name, prompt in NANO_BANANA_PROMPTS.items():
        print(f"\n--- {name} ---")
        print(prompt)
    print("\n" + "=" * 70)

    # Generate charts
    fig1 = build_equity_curve_square()
    fig1.write_html(str(OUTPUT_DIR / "v4_01_equity_curve.html"))
    fig1.write_image(str(OUTPUT_DIR / "v4_01_equity_curve.jpg"), format="jpg", scale=2, width=1080, height=1080)
    print("\n[SAVED] v4_01_equity_curve.html + .jpg (1080x1080)")

    fig2 = build_strategy_bars_square()
    fig2.write_html(str(OUTPUT_DIR / "v4_02_strategy_bars.html"))
    fig2.write_image(str(OUTPUT_DIR / "v4_02_strategy_bars.jpg"), format="jpg", scale=2, width=1080, height=1080)
    print("[SAVED] v4_02_strategy_bars.html + .jpg (1080x1080)")

    fig3 = build_training_journey_square()
    fig3.write_html(str(OUTPUT_DIR / "v4_03_training_journey.html"))
    fig3.write_image(str(OUTPUT_DIR / "v4_03_training_journey.jpg"), format="jpg", scale=2, width=1080, height=1080)
    print("[SAVED] v4_03_training_journey.html + .jpg (1080x1080)")

    print(f"\n[DONE] 3 charts + 3 prompts generated")
    print(f"Output: {OUTPUT_DIR}/")
    print(f"\nKey numbers (from summary_metrics.json):")
    print(f"  PPO Agent:    CAGR {metrics['ppo_policy']['cagr']*100:.1f}%  IR {metrics['ppo_policy']['ir']:.2f}")
    print(f"  S&P 500:      CAGR {metrics['benchmark_spy']['cagr']*100:.1f}%  IR {metrics['benchmark_spy']['ir']:.2f}")
    print(f"  Momentum:     CAGR {metrics['momentum_12_1_topk']['cagr']*100:.1f}%  IR {metrics['momentum_12_1_topk']['ir']:.2f}")
    print(f"  Equal Weight: CAGR {metrics['equal_weight_eligible']['cagr']*100:.1f}%  IR {metrics['equal_weight_eligible']['ir']:.2f}")
    print(f"  Best Val IR:  {metrics['training']['best_val_ir']:.3f} at best checkpoint")
