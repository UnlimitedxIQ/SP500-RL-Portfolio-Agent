"""Regime classification module for market regime detection.

Extracts the vol-percentile regime logic from features._benchmark_context()
into a standalone, reusable class. Phases B-E of Regime-Conditional SAC
consume regime labels via this module.

Three regimes based on 63-day rolling SPY volatility percentiles:
  0 = low_vol  (vol <= low_quantile threshold)
  1 = mid_vol  (low_quantile < vol <= high_quantile threshold)
  2 = high_vol (vol > high_quantile threshold)
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class RegimeLabel:
    """Immutable regime classification result."""

    regime_bin: int  # 0=low_vol, 1=mid_vol, 2=high_vol
    vol_3m: float  # raw 63-day rolling vol (annualised daily std)
    quantile_low: float  # vol threshold between low and mid regime
    quantile_high: float  # vol threshold between mid and high regime

    @property
    def name(self) -> str:
        """Human-readable regime name."""
        return RegimeClassifier.regime_name(self.regime_bin)


class RegimeClassifier:
    """Classifies market regimes from SPY benchmark data.

    Mirrors the tertile-quantile bucketing from features._benchmark_context()
    so that regime detection can be reused outside of feature engineering
    (e.g. during SAC training, evaluation, and model selection).

    Usage::

        clf = RegimeClassifier(benchmark_df)
        label = clf.classify(pd.Timestamp("2023-06-30"))
        if label is not None:
            print(label.regime_bin, label.name)

        # Or from pre-computed FeatureSnapshot objects:
        labels = RegimeClassifier.regime_labels_for_snaps(train_snaps)
    """

    REGIMES: dict[int, str] = {0: "low_vol", 1: "mid_vol", 2: "high_vol"}
    _VOL_WINDOW: int = 63  # 63 trading days ≈ 3 calendar months

    def __init__(
        self,
        benchmark: pd.DataFrame,
        low_quantile: float = 1.0 / 3.0,
        high_quantile: float = 2.0 / 3.0,
    ) -> None:
        """
        Args:
            benchmark: DataFrame with 'date' and 'spy_adj_close' columns.
            low_quantile: Percentile below which regime is low_vol (default 1/3).
            high_quantile: Percentile above which regime is high_vol (default 2/3).

        Raises:
            ValueError: If low_quantile >= high_quantile.
        """
        if low_quantile >= high_quantile:
            raise ValueError(
                f"low_quantile ({low_quantile:.3f}) must be < high_quantile ({high_quantile:.3f})"
            )
        self._benchmark = benchmark.copy()
        self._low_quantile = low_quantile
        self._high_quantile = high_quantile

    def classify(self, decision_date: pd.Timestamp) -> RegimeLabel | None:
        """Classify the market regime at a given decision date.

        Computes 63-day rolling vol from SPY closes and compares against
        tertile quantiles of the full historical rolling-vol distribution,
        exactly matching the logic in features._benchmark_context().

        Args:
            decision_date: The date to classify (inclusive).

        Returns:
            RegimeLabel or None if insufficient history (< 64 rows).
        """
        hist = self._benchmark[self._benchmark["date"] <= decision_date].copy()
        if len(hist) < self._VOL_WINDOW + 1:
            return None
        hist = hist.sort_values("date")
        closes = hist["spy_adj_close"].astype(float)
        daily_rets = closes.pct_change()
        vol_3m = float(daily_rets.iloc[-self._VOL_WINDOW :].std(ddof=0))
        vol_hist = daily_rets.rolling(self._VOL_WINDOW).std(ddof=0).dropna()
        if vol_hist.empty:
            return None
        q_low = float(vol_hist.quantile(self._low_quantile))
        q_high = float(vol_hist.quantile(self._high_quantile))
        if vol_3m <= q_low:
            regime_bin = 0
        elif vol_3m <= q_high:
            regime_bin = 1
        else:
            regime_bin = 2
        return RegimeLabel(
            regime_bin=regime_bin,
            vol_3m=vol_3m,
            quantile_low=q_low,
            quantile_high=q_high,
        )

    # ------------------------------------------------------------------
    # Static helpers — operate on already-computed data
    # ------------------------------------------------------------------

    @staticmethod
    def regime_from_context(context: np.ndarray) -> int:
        """Extract regime bin from a FeatureSnapshot context vector.

        When use_regime_embedding=True, the last 3 elements of the context
        vector are [regime_low, regime_mid, regime_high] as a one-hot.

        Args:
            context: np.ndarray of shape (7,) — the full context vector.

        Returns:
            Regime bin integer: 0=low_vol, 1=mid_vol, 2=high_vol.
        """
        regime_onehot = context[-3:]
        return int(np.argmax(regime_onehot))

    @staticmethod
    def regime_labels_for_snaps(snaps: list) -> np.ndarray:
        """Return a regime label array for a list of FeatureSnapshots.

        Uses the pre-computed ``regime_bin`` field on each snapshot (set
        during feature engineering in features._benchmark_context()), so
        no recomputation is needed.

        Args:
            snaps: List of FeatureSnapshot objects (must have .regime_bin).

        Returns:
            int32 ndarray of shape (len(snaps),) with values 0, 1, or 2.
        """
        return np.array([s.regime_bin for s in snaps], dtype=np.int32)

    @staticmethod
    def regime_name(regime_bin: int) -> str:
        """Human-readable name for a regime bin.

        Args:
            regime_bin: 0, 1, or 2.

        Returns:
            One of 'low_vol', 'mid_vol', 'high_vol'.

        Raises:
            ValueError: If regime_bin is not in {0, 1, 2}.
        """
        names = {0: "low_vol", 1: "mid_vol", 2: "high_vol"}
        if regime_bin not in names:
            raise ValueError(
                f"Invalid regime_bin {regime_bin!r}. Must be 0, 1, or 2."
            )
        return names[regime_bin]
