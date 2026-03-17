"""Configurable feature set registry.

Supports switching between the original 24-feature set (v1_24) and the
expanded Alpha158 + fundamentals set (alpha158_full, ~72 features).
"""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class FeatureSetConfig:
    name: str
    alpha158_enabled: bool = False
    fundamental_enabled: bool = True
    feature_dim: int = 24


# ── Alpha158 columns (63 features) ─────────────────────────────────────
# These are the pct-ranked columns produced by compute_alpha158.
# Order matters — it defines the feature vector layout.
ALPHA158_COLUMNS: list[str] = [
    # Returns at multiple horizons
    "pct_a158_ret_1d", "pct_a158_ret_5d", "pct_a158_ret_10d",
    "pct_a158_ret_20d", "pct_a158_ret_60d", "pct_a158_ret_120d",
    # Volatility
    "pct_a158_vol_5d", "pct_a158_vol_10d", "pct_a158_vol_20d",
    "pct_a158_vol_60d", "pct_a158_vol_120d",
    # OHLCV ratios
    "pct_a158_close_open", "pct_a158_high_low", "pct_a158_high_close",
    "pct_a158_low_close", "pct_a158_high_open", "pct_a158_low_open",
    # Volume
    "pct_a158_volume_z_5d", "pct_a158_volume_z_10d", "pct_a158_volume_z_20d",
    "pct_a158_volume_z_60d",
    # Correlation/beta
    "pct_a158_corr_close_vol_5d", "pct_a158_corr_close_vol_10d",
    "pct_a158_corr_close_vol_20d",
    # MA ratios
    "pct_a158_ma_ratio_5_20", "pct_a158_ma_ratio_5_60", "pct_a158_ma_ratio_10_60",
    "pct_a158_ma_ratio_20_60", "pct_a158_ma_ratio_20_120",
    # RSI
    "pct_a158_rsi_5", "pct_a158_rsi_10", "pct_a158_rsi_20",
    # MACD variants
    "pct_a158_macd_12_26", "pct_a158_macd_5_20",
    # Bollinger
    "pct_a158_bb_upper_20", "pct_a158_bb_lower_20", "pct_a158_bb_width_20",
    # ATR
    "pct_a158_atr_5", "pct_a158_atr_10", "pct_a158_atr_20",
    # OBV trend
    "pct_a158_obv_z_5d", "pct_a158_obv_z_20d",
    # High/low distance
    "pct_a158_dist_high_5d", "pct_a158_dist_high_20d", "pct_a158_dist_high_60d",
    "pct_a158_dist_low_5d", "pct_a158_dist_low_20d", "pct_a158_dist_low_60d",
    # Range / body ratio
    "pct_a158_range_5d", "pct_a158_range_20d",
    # Skew / kurtosis
    "pct_a158_skew_20d", "pct_a158_skew_60d",
    "pct_a158_kurt_20d", "pct_a158_kurt_60d",
    # Price acceleration
    "pct_a158_accel_5d", "pct_a158_accel_20d",
    # Volume-price trend
    "pct_a158_vpt_5d", "pct_a158_vpt_20d",
    # Relative volume
    "pct_a158_rvol_5_20", "pct_a158_rvol_5_60",
    # Intraday intensity
    "pct_a158_intraday_intensity_5d", "pct_a158_intraday_intensity_20d",
    # Momentum quality (consistency)
    "pct_a158_momentum_quality_20d",
]

# ── Fundamental columns (9 features) ──────────────────────────────────
FUNDAMENTAL_COLUMNS: list[str] = [
    "pct_beta_63d",
    "pct_idio_vol_63d",
    "pct_days_since_earnings",
    "pct_earnings_surprise",
    "pct_log_market_cap",
    "pct_index_weight",
    "pct_revenue_growth",
    "pct_earnings_yield",
    "pct_debt_to_equity",
]

# ── V1 columns (the original 24) ──────────────────────────────────────
V1_COLUMNS: list[str] = [
    "pct_ret_1m", "pct_ret_3m", "pct_ret_6m", "pct_ret_12m",
    "pct_ret_5d", "pct_ret_12_1",
    "pct_vol_3m", "pct_vol_6m", "pct_idio_vol_63d",
    "pct_ma_ratio_3_12", "pct_rsi_14", "pct_ratio_52w_high", "pct_52w_low_ratio",
    "pct_beta_63d", "pct_volume_z_3m",
    "pct_days_since_earnings", "pct_earnings_surprise",
    "pct_log_market_cap", "pct_index_weight", "pct_revenue_growth",
    "pct_dynamic_market_cap", "pct_earnings_yield", "pct_profit_margin",
    "pct_debt_to_equity",
]

assert len(V1_COLUMNS) == 24, f"V1 has {len(V1_COLUMNS)} features, expected 24"


# ── Registry ──────────────────────────────────────────────────────────
_REGISTRY: dict[str, FeatureSetConfig] = {
    "v1_24": FeatureSetConfig(
        name="v1_24",
        alpha158_enabled=False,
        fundamental_enabled=True,
        feature_dim=24,
    ),
    "alpha158_full": FeatureSetConfig(
        name="alpha158_full",
        alpha158_enabled=True,
        fundamental_enabled=True,
        feature_dim=len(ALPHA158_COLUMNS) + len(FUNDAMENTAL_COLUMNS),  # 63 + 9 = 72
    ),
}


def get_feature_set(name: str) -> FeatureSetConfig:
    """Look up a named feature set configuration."""
    if name not in _REGISTRY:
        raise ValueError(f"Unknown feature set '{name}'. Available: {list(_REGISTRY.keys())}")
    return _REGISTRY[name]


def get_feature_columns(config: FeatureSetConfig) -> list[str]:
    """Return the ordered list of pct_* column names for a feature set."""
    if config.name == "v1_24":
        return list(V1_COLUMNS)
    if config.alpha158_enabled:
        cols = list(ALPHA158_COLUMNS)
        if config.fundamental_enabled:
            cols.extend(FUNDAMENTAL_COLUMNS)
        return cols
    return list(V1_COLUMNS)
