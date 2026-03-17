"""Alpha158-style factor library (Qlib-inspired).

Computes ~100 cross-sectional features from OHLCV data for each stock at each
decision date. Features are grouped into:
  - Momentum (multi-horizon returns, skip-month)
  - Mean reversion (RSI, Bollinger bands, MA ratios)
  - Volatility (rolling std, GARCH proxy, vol-of-vol)
  - Volume (turnover ratios, volume momentum, OBV)
  - Price patterns (MACD, ATR, candlestick ratios)
  - Liquidity (Amihud illiquidity, dollar volume)

All features operate on data up to and including ``decision_date`` (no leakage).
The output is a flat dict[str, float] per stock, ready for cross-sectional ranking.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def _safe_div(a: float, b: float, default: float = 0.0) -> float:
    return a / b if abs(b) > 1e-12 else default


def _ema(arr: np.ndarray, span: int) -> np.ndarray:
    """Exponential moving average (vectorized)."""
    alpha = 2.0 / (span + 1)
    out = np.empty_like(arr, dtype=np.float64)
    out[0] = arr[0]
    for i in range(1, len(arr)):
        out[i] = alpha * arr[i] + (1.0 - alpha) * out[i - 1]
    return out


def _wilder_rsi(closes: np.ndarray, period: int = 14) -> float:
    """Wilder RSI over the last (period+1) prices."""
    if len(closes) < period + 1:
        return np.nan
    diffs = np.diff(closes[-(period + 1) :])
    gains = np.where(diffs > 0, diffs, 0.0)
    losses = np.where(diffs < 0, -diffs, 0.0)
    avg_gain = float(np.mean(gains))
    avg_loss = float(np.mean(losses))
    if avg_loss < 1e-12:
        return 100.0
    if avg_gain < 1e-12:
        return 0.0
    rs = avg_gain / avg_loss
    return 100.0 - 100.0 / (1.0 + rs)


def compute_alpha158(
    closes: np.ndarray,
    highs: np.ndarray,
    lows: np.ndarray,
    opens: np.ndarray,
    volumes: np.ndarray,
) -> dict[str, float]:
    """Compute Alpha158-style features from OHLCV arrays.

    All arrays must be sorted by date ascending, ending at decision_date.
    Requires at least 253 data points.

    Returns a dict of feature_name -> raw value (NOT percentile-ranked).
    NaN for any feature that cannot be computed.
    """
    n = len(closes)
    if n < 253:
        return {}

    c = closes.astype(np.float64)
    h = highs.astype(np.float64)
    lo = lows.astype(np.float64)
    o = opens.astype(np.float64)
    v = volumes.astype(np.float64)

    rets = np.diff(c) / np.where(c[:-1] > 0, c[:-1], 1.0)
    log_rets = np.log(np.where(c[1:] > 0, c[1:], 1.0)) - np.log(np.where(c[:-1] > 0, c[:-1], 1.0))

    out: dict[str, float] = {}

    # ── Momentum features ──────────────────────────────────────────────
    for days, label in [(5, "5d"), (10, "10d"), (21, "1m"), (63, "3m"),
                        (126, "6m"), (252, "12m")]:
        if n > days:
            out[f"ret_{label}"] = float(c[-1] / c[-1 - days] - 1.0)
        else:
            out[f"ret_{label}"] = np.nan

    # Skip-1-month momentum: 12m return excluding last month
    if n > 252:
        r12 = c[-1] / c[-253] - 1.0
        r1 = c[-1] / c[-22] - 1.0
        out["ret_12_1"] = float((1.0 + r12) / (1.0 + r1) - 1.0) if r1 != -1.0 else np.nan
    else:
        out["ret_12_1"] = np.nan

    # Rate of change variants
    for days, label in [(5, "5d"), (10, "10d"), (20, "20d")]:
        if n > days:
            out[f"roc_{label}"] = float(c[-1] / c[-1 - days] - 1.0)

    # ── Mean reversion features ────────────────────────────────────────
    # RSI at multiple periods
    for period in [6, 14, 24]:
        out[f"rsi_{period}"] = _wilder_rsi(c, period)

    # Bollinger band position: (close - SMA) / (2 * std)
    for window in [20, 60]:
        if n >= window:
            sma = float(np.mean(c[-window:]))
            std = float(np.std(c[-window:], ddof=1))
            out[f"bb_pos_{window}d"] = _safe_div(c[-1] - sma, 2.0 * std)
            out[f"bb_width_{window}d"] = _safe_div(4.0 * std, sma)
        else:
            out[f"bb_pos_{window}d"] = np.nan
            out[f"bb_width_{window}d"] = np.nan

    # MA ratios
    for short, long in [(5, 20), (10, 50), (20, 60), (50, 200)]:
        if n >= long:
            ma_s = float(np.mean(c[-short:]))
            ma_l = float(np.mean(c[-long:]))
            out[f"ma_ratio_{short}_{long}"] = _safe_div(ma_s, ma_l)
        else:
            out[f"ma_ratio_{short}_{long}"] = np.nan

    # Distance from 52-week high/low
    if n >= 252:
        h252 = float(np.nanmax(h[-252:]))
        l252 = float(np.nanmin(lo[-252:]))
        out["dist_52w_high"] = _safe_div(c[-1], h252) if h252 > 0 else np.nan
        out["dist_52w_low"] = _safe_div(c[-1], l252) if l252 > 0 else np.nan
    else:
        out["dist_52w_high"] = np.nan
        out["dist_52w_low"] = np.nan

    # ── Volatility features ────────────────────────────────────────────
    for window, label in [(5, "5d"), (10, "10d"), (21, "1m"), (63, "3m"), (126, "6m")]:
        if len(rets) >= window:
            out[f"vol_{label}"] = float(np.std(rets[-window:], ddof=1) * np.sqrt(252))
        else:
            out[f"vol_{label}"] = np.nan

    # Vol ratio (short/long)
    if len(rets) >= 63:
        v_short = float(np.std(rets[-21:], ddof=1))
        v_long = float(np.std(rets[-63:], ddof=1))
        out["vol_ratio_1m_3m"] = _safe_div(v_short, v_long)
    else:
        out["vol_ratio_1m_3m"] = np.nan

    # Realized skewness and kurtosis (63-day)
    if len(rets) >= 63:
        r63 = rets[-63:]
        mu = float(np.mean(r63))
        sigma = float(np.std(r63, ddof=1))
        if sigma > 1e-12:
            out["skew_63d"] = float(np.mean(((r63 - mu) / sigma) ** 3))
            out["kurt_63d"] = float(np.mean(((r63 - mu) / sigma) ** 4) - 3.0)
        else:
            out["skew_63d"] = 0.0
            out["kurt_63d"] = 0.0
    else:
        out["skew_63d"] = np.nan
        out["kurt_63d"] = np.nan

    # Max drawdown (63-day)
    if n >= 63:
        c63 = c[-63:]
        running_max = np.maximum.accumulate(c63)
        drawdowns = (c63 - running_max) / np.where(running_max > 0, running_max, 1.0)
        out["max_dd_63d"] = float(np.min(drawdowns))
    else:
        out["max_dd_63d"] = np.nan

    # GARCH proxy: ratio of recent vol to longer-term vol
    if len(rets) >= 126:
        recent_var = float(np.var(rets[-21:], ddof=1))
        longer_var = float(np.var(rets[-126:], ddof=1))
        out["garch_proxy"] = _safe_div(recent_var, longer_var)
    else:
        out["garch_proxy"] = np.nan

    # Intraday volatility (high-low range / close)
    if n >= 21:
        ranges = (h[-21:] - lo[-21:]) / np.where(c[-21:] > 0, c[-21:], 1.0)
        out["avg_range_21d"] = float(np.mean(ranges))
    else:
        out["avg_range_21d"] = np.nan

    # ── Volume features ────────────────────────────────────────────────
    # Volume z-score
    for window, label in [(20, "20d"), (60, "60d")]:
        if n >= window:
            vol_w = v[-window:]
            vol_mean = float(np.mean(vol_w))
            vol_std = float(np.std(vol_w, ddof=1))
            out[f"vol_z_{label}"] = _safe_div(v[-1] - vol_mean, vol_std)
        else:
            out[f"vol_z_{label}"] = np.nan

    # Volume momentum (5d avg / 20d avg)
    if n >= 20:
        out["vol_mom_5_20"] = _safe_div(float(np.mean(v[-5:])), float(np.mean(v[-20:])))
    else:
        out["vol_mom_5_20"] = np.nan

    # Dollar volume (avg 20d, 60d)
    for window, label in [(20, "20d"), (60, "60d")]:
        if n >= window:
            out[f"dollar_vol_{label}"] = float(np.mean(c[-window:] * v[-window:]))
        else:
            out[f"dollar_vol_{label}"] = np.nan

    # OBV slope (On-Balance Volume trend over 20 days)
    if n >= 21:
        obv = np.cumsum(np.where(rets[-20:] > 0, v[-20:], -v[-20:]))
        x = np.arange(len(obv), dtype=np.float64)
        if len(obv) > 1:
            slope = float(np.polyfit(x, obv, 1)[0])
            out["obv_slope_20d"] = slope
        else:
            out["obv_slope_20d"] = 0.0
    else:
        out["obv_slope_20d"] = np.nan

    # Amihud illiquidity (avg |return| / dollar_volume, 21d)
    if n >= 22 and len(rets) >= 21:
        dv = c[-21:] * v[-21:]
        dv_safe = np.where(dv > 0, dv, 1.0)
        amihud = np.abs(rets[-21:]) / dv_safe[:21]
        out["amihud_21d"] = float(np.mean(amihud))
    else:
        out["amihud_21d"] = np.nan

    # Volume-weighted return (VWAP return vs close)
    if n >= 5:
        vwap_5d = float(np.sum(c[-5:] * v[-5:]) / np.sum(v[-5:])) if np.sum(v[-5:]) > 0 else c[-1]
        out["vwap_ratio_5d"] = _safe_div(c[-1], vwap_5d)
    else:
        out["vwap_ratio_5d"] = np.nan

    # ── Price pattern features ─────────────────────────────────────────
    # MACD (12, 26, 9)
    if n >= 35:
        ema12 = _ema(c, 12)
        ema26 = _ema(c, 26)
        macd_line = ema12 - ema26
        signal = _ema(macd_line[-9:], 9) if len(macd_line) >= 9 else macd_line[-1:]
        out["macd"] = float(macd_line[-1])
        out["macd_signal"] = float(signal[-1])
        out["macd_hist"] = float(macd_line[-1] - signal[-1])
        out["macd_norm"] = _safe_div(macd_line[-1], c[-1])
    else:
        out["macd"] = np.nan
        out["macd_signal"] = np.nan
        out["macd_hist"] = np.nan
        out["macd_norm"] = np.nan

    # ATR (Average True Range, 14-day)
    if n >= 15:
        tr = np.maximum(
            h[-14:] - lo[-14:],
            np.maximum(
                np.abs(h[-14:] - c[-15:-1]),
                np.abs(lo[-14:] - c[-15:-1]),
            ),
        )
        atr = float(np.mean(tr))
        out["atr_14d"] = atr
        out["atr_norm_14d"] = _safe_div(atr, c[-1])
    else:
        out["atr_14d"] = np.nan
        out["atr_norm_14d"] = np.nan

    # Candlestick features (averaged over last 5 days)
    if n >= 5:
        body = np.abs(c[-5:] - o[-5:])
        full_range = h[-5:] - lo[-5:]
        full_range_safe = np.where(full_range > 0, full_range, 1.0)
        out["candle_body_ratio_5d"] = float(np.mean(body / full_range_safe))
        upper_shadow = h[-5:] - np.maximum(c[-5:], o[-5:])
        lower_shadow = np.minimum(c[-5:], o[-5:]) - lo[-5:]
        out["upper_shadow_ratio_5d"] = float(np.mean(upper_shadow / full_range_safe))
        out["lower_shadow_ratio_5d"] = float(np.mean(lower_shadow / full_range_safe))
    else:
        out["candle_body_ratio_5d"] = np.nan
        out["upper_shadow_ratio_5d"] = np.nan
        out["lower_shadow_ratio_5d"] = np.nan

    # Close location value: (close - low) / (high - low), avg 5 days
    if n >= 5:
        hl = h[-5:] - lo[-5:]
        hl_safe = np.where(hl > 0, hl, 1.0)
        out["clv_5d"] = float(np.mean((c[-5:] - lo[-5:]) / hl_safe))
    else:
        out["clv_5d"] = np.nan

    # ── Autocorrelation features ───────────────────────────────────────
    if len(rets) >= 21:
        r20 = rets[-20:]
        out["ret_autocorr_1"] = float(np.corrcoef(r20[1:], r20[:-1])[0, 1]) if len(r20) > 2 else 0.0
    else:
        out["ret_autocorr_1"] = np.nan

    if len(rets) >= 10:
        r5_a = rets[-10:-5]
        r5_b = rets[-5:]
        if len(r5_a) == len(r5_b) == 5:
            out["ret_autocorr_5d"] = float(np.corrcoef(r5_a, r5_b)[0, 1])
        else:
            out["ret_autocorr_5d"] = np.nan
    else:
        out["ret_autocorr_5d"] = np.nan

    # ── Trend strength features ────────────────────────────────────────
    # Linear regression R-squared of log prices over 60 days
    if n >= 60:
        y = np.log(np.where(c[-60:] > 0, c[-60:], 1.0))
        x = np.arange(60, dtype=np.float64)
        coeffs = np.polyfit(x, y, 1)
        y_hat = np.polyval(coeffs, x)
        ss_res = float(np.sum((y - y_hat) ** 2))
        ss_tot = float(np.sum((y - np.mean(y)) ** 2))
        out["trend_r2_60d"] = 1.0 - _safe_div(ss_res, ss_tot, default=1.0)
        out["trend_slope_60d"] = float(coeffs[0])
    else:
        out["trend_r2_60d"] = np.nan
        out["trend_slope_60d"] = np.nan

    # ── Return distribution features ───────────────────────────────────
    if len(rets) >= 63:
        sorted_rets = np.sort(rets[-63:])
        n_rets = len(sorted_rets)
        out["ret_q10_63d"] = float(sorted_rets[int(0.1 * n_rets)])
        out["ret_q90_63d"] = float(sorted_rets[int(0.9 * n_rets)])
        out["ret_iqr_63d"] = float(sorted_rets[int(0.75 * n_rets)] - sorted_rets[int(0.25 * n_rets)])
        # Proportion of positive return days
        out["pct_positive_63d"] = float(np.mean(rets[-63:] > 0))
    else:
        out["ret_q10_63d"] = np.nan
        out["ret_q90_63d"] = np.nan
        out["ret_iqr_63d"] = np.nan
        out["pct_positive_63d"] = np.nan

    # ── Gap features ───────────────────────────────────────────────────
    if n >= 21:
        gaps = o[-20:] / np.where(c[-21:-1] > 0, c[-21:-1], 1.0) - 1.0
        out["avg_gap_20d"] = float(np.mean(gaps))
        out["max_gap_up_20d"] = float(np.max(gaps))
        out["max_gap_down_20d"] = float(np.min(gaps))
    else:
        out["avg_gap_20d"] = np.nan
        out["max_gap_up_20d"] = np.nan
        out["max_gap_down_20d"] = np.nan

    return out


# Feature names for reference (deterministic ordering)
ALPHA158_FEATURE_NAMES: list[str] = sorted(
    compute_alpha158(
        closes=np.arange(1.0, 254.0),
        highs=np.arange(1.1, 254.1),
        lows=np.arange(0.9, 253.9),
        opens=np.arange(1.0, 254.0),
        volumes=np.arange(1000.0, 1253.0),
    ).keys()
)


def compute_alpha158_dataframe(
    price_groups: dict[int, pd.DataFrame],
    decision_date: pd.Timestamp,
    permnos: list[int],
) -> pd.DataFrame:
    """Compute Alpha158 features for a cross-section of stocks.

    Args:
        price_groups: permno -> DataFrame with date index, columns: adj_close, adj_high, adj_low, adj_open, volume
        decision_date: date up to which data is used
        permnos: list of permnos to compute features for

    Returns:
        DataFrame indexed by permno, columns are Alpha158 feature names.
    """
    rows: list[dict[str, float]] = []
    valid_permnos: list[int] = []

    for permno in permnos:
        pdf = price_groups.get(permno)
        if pdf is None:
            continue
        hist = pdf.loc[pdf.index <= decision_date]
        if len(hist) < 253:
            continue

        # Extract OHLCV arrays
        closes = hist["adj_close"].to_numpy(dtype=np.float64)
        highs = hist.get("adj_high", hist["adj_close"]).to_numpy(dtype=np.float64)
        lows = hist.get("adj_low", hist["adj_close"]).to_numpy(dtype=np.float64)
        opens = hist.get("adj_open", hist["adj_close"]).to_numpy(dtype=np.float64)
        volumes = hist["volume"].to_numpy(dtype=np.float64)

        feats = compute_alpha158(closes, highs, lows, opens, volumes)
        if feats:
            valid_permnos.append(permno)
            rows.append(feats)

    if not rows:
        return pd.DataFrame()

    df = pd.DataFrame(rows, index=valid_permnos)
    df.index.name = "permno"
    return df
