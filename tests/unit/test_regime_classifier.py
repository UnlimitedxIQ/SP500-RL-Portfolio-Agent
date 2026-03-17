"""Unit tests for sp500_rl.regime_classifier."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
import pytest

from sp500_rl.regime_classifier import RegimeClassifier, RegimeLabel


# ---------------------------------------------------------------------------
# Minimal FeatureSnapshot stub — only regime_bin needed for static helpers
# ---------------------------------------------------------------------------

@dataclass
class _SnapStub:
    regime_bin: int


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

def _make_benchmark(n: int = 200, vol_scale: float = 1.0) -> pd.DataFrame:
    """Synthetic benchmark DataFrame with controllable volatility."""
    rng = np.random.default_rng(42)
    daily_rets = rng.normal(0.0, 0.01 * vol_scale, size=n)
    prices = 100.0 * np.cumprod(1.0 + daily_rets)
    dates = pd.date_range("2020-01-01", periods=n, freq="B")
    return pd.DataFrame({"date": dates, "spy_adj_close": prices})


# ---------------------------------------------------------------------------
# RegimeLabel tests
# ---------------------------------------------------------------------------

def test_regime_label_name_property() -> None:
    """RegimeLabel.name returns the human-readable regime string."""
    label = RegimeLabel(regime_bin=2, vol_3m=0.02, quantile_low=0.01, quantile_high=0.015)
    assert label.name == "high_vol"


# ---------------------------------------------------------------------------
# regime_from_context tests
# ---------------------------------------------------------------------------

def test_regime_from_context_low() -> None:
    """Context with one-hot [1, 0, 0] at positions [-3:] → regime_bin 0."""
    ctx = np.array([0.01, 0.03, 0.012, 0.55, 1.0, 0.0, 0.0], dtype=np.float32)
    assert RegimeClassifier.regime_from_context(ctx) == 0


def test_regime_from_context_mid() -> None:
    """Context with one-hot [0, 1, 0] at positions [-3:] → regime_bin 1."""
    ctx = np.array([0.01, 0.03, 0.012, 0.55, 0.0, 1.0, 0.0], dtype=np.float32)
    assert RegimeClassifier.regime_from_context(ctx) == 1


def test_regime_from_context_high() -> None:
    """Context with one-hot [0, 0, 1] at positions [-3:] → regime_bin 2."""
    ctx = np.array([0.01, 0.03, 0.015, 0.40, 0.0, 0.0, 1.0], dtype=np.float32)
    assert RegimeClassifier.regime_from_context(ctx) == 2


# ---------------------------------------------------------------------------
# regime_labels_for_snaps tests
# ---------------------------------------------------------------------------

def test_regime_labels_for_snaps() -> None:
    """regime_labels_for_snaps returns correct int32 array from .regime_bin."""
    expected = [0, 2, 1, 0, 2]
    snaps = [_SnapStub(r) for r in expected]
    labels = RegimeClassifier.regime_labels_for_snaps(snaps)
    assert labels.dtype == np.int32
    np.testing.assert_array_equal(labels, np.array(expected, dtype=np.int32))


def test_regime_labels_for_snaps_empty() -> None:
    """Empty snap list → empty array."""
    labels = RegimeClassifier.regime_labels_for_snaps([])
    assert len(labels) == 0


# ---------------------------------------------------------------------------
# regime_name tests
# ---------------------------------------------------------------------------

def test_regime_name_valid() -> None:
    assert RegimeClassifier.regime_name(0) == "low_vol"
    assert RegimeClassifier.regime_name(1) == "mid_vol"
    assert RegimeClassifier.regime_name(2) == "high_vol"


def test_regime_name_invalid() -> None:
    with pytest.raises(ValueError, match="Invalid regime_bin"):
        RegimeClassifier.regime_name(3)


# ---------------------------------------------------------------------------
# RegimeClassifier.__init__ validation
# ---------------------------------------------------------------------------

def test_init_invalid_quantiles() -> None:
    """low_quantile >= high_quantile should raise ValueError."""
    bm = _make_benchmark()
    with pytest.raises(ValueError, match="must be <"):
        RegimeClassifier(bm, low_quantile=0.7, high_quantile=0.3)

    with pytest.raises(ValueError, match="must be <"):
        RegimeClassifier(bm, low_quantile=0.5, high_quantile=0.5)


# ---------------------------------------------------------------------------
# RegimeClassifier.classify tests
# ---------------------------------------------------------------------------

def test_classify_returns_none_insufficient_history() -> None:
    """Fewer than 64 rows before decision_date → None."""
    bm = _make_benchmark(n=50)
    clf = RegimeClassifier(bm)
    result = clf.classify(bm["date"].iloc[-1])
    assert result is None


def test_classify_returns_regime_label() -> None:
    """With enough history, classify() returns a RegimeLabel."""
    bm = _make_benchmark(n=200)
    clf = RegimeClassifier(bm)
    label = clf.classify(bm["date"].iloc[-1])
    assert label is not None
    assert isinstance(label, RegimeLabel)
    assert label.regime_bin in {0, 1, 2}
    assert label.vol_3m > 0.0
    assert label.quantile_low < label.quantile_high


def test_classify_high_vol_regime() -> None:
    """Artificially spiked vol at the end should land in high_vol regime."""
    bm = _make_benchmark(n=300, vol_scale=1.0)
    # Append a spike window — very high vol period at the end
    rng = np.random.default_rng(99)
    spike_rets = rng.normal(0.0, 0.08, size=70)  # 8% daily vol — extreme
    last_price = float(bm["spy_adj_close"].iloc[-1])
    spike_prices = last_price * np.cumprod(1.0 + spike_rets)
    spike_dates = pd.date_range(bm["date"].iloc[-1], periods=71, freq="B")[1:]
    spike_df = pd.DataFrame({"date": spike_dates, "spy_adj_close": spike_prices})
    bm_extended = pd.concat([bm, spike_df], ignore_index=True)
    clf = RegimeClassifier(bm_extended)
    label = clf.classify(bm_extended["date"].iloc[-1])
    assert label is not None
    assert label.regime_bin == 2, f"Expected high_vol (2), got {label.regime_bin} ({label.name})"


def test_classify_low_vol_regime() -> None:
    """Near-zero vol at the end should land in low_vol regime."""
    bm = _make_benchmark(n=300, vol_scale=1.0)
    rng = np.random.default_rng(7)
    calm_rets = rng.normal(0.0, 0.0002, size=70)  # 0.02% daily vol — extremely calm
    last_price = float(bm["spy_adj_close"].iloc[-1])
    calm_prices = last_price * np.cumprod(1.0 + calm_rets)
    calm_dates = pd.date_range(bm["date"].iloc[-1], periods=71, freq="B")[1:]
    calm_df = pd.DataFrame({"date": calm_dates, "spy_adj_close": calm_prices})
    bm_extended = pd.concat([bm, calm_df], ignore_index=True)
    clf = RegimeClassifier(bm_extended)
    label = clf.classify(bm_extended["date"].iloc[-1])
    assert label is not None
    assert label.regime_bin == 0, f"Expected low_vol (0), got {label.regime_bin} ({label.name})"


def test_classify_regime_label_is_immutable() -> None:
    """RegimeLabel is a frozen dataclass — mutation should raise."""
    label = RegimeLabel(regime_bin=1, vol_3m=0.012, quantile_low=0.008, quantile_high=0.015)
    with pytest.raises((AttributeError, TypeError)):
        label.regime_bin = 2  # type: ignore[misc]


def test_classify_custom_quantiles() -> None:
    """Custom quantile thresholds are respected in classification."""
    bm = _make_benchmark(n=200)
    # Using 0.3 / 0.7 (evaluation.py style) instead of 1/3 / 2/3
    clf = RegimeClassifier(bm, low_quantile=0.3, high_quantile=0.7)
    label = clf.classify(bm["date"].iloc[-1])
    assert label is not None
    assert label.regime_bin in {0, 1, 2}
