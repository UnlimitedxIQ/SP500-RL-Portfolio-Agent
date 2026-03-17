"""IC-weighted ensemble combination of alpha models.

Combines predictions from multiple alpha models (LightGBM, MASTER, etc.)
using rolling IC (Information Coefficient) to determine blend weights.
Models with higher recent predictive accuracy get more weight.
"""

from __future__ import annotations

import logging
from collections import defaultdict
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .lgbm_alpha import AlphaSnapshot, _pct_rank_array, _rank_ic

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class EnsembleConfig:
    ic_lookback_months: int = 12   # rolling window for IC calculation
    min_ic_samples: int = 6        # minimum months before using IC weights
    floor_weight: float = 0.1      # minimum weight for any model (prevent zero)


@dataclass
class EnsembleResult:
    """Combined alpha scores from multiple models."""
    snapshots: list[AlphaSnapshot]
    model_weights_by_date: dict[pd.Timestamp, dict[str, float]]
    ic_history: dict[str, dict[pd.Timestamp, float]]  # model_name -> {date -> IC}


class AlphaEnsemble:
    """IC-weighted ensemble of alpha models."""

    def __init__(self, config: EnsembleConfig | None = None):
        self.config = config or EnsembleConfig()
        self._ic_history: dict[str, list[tuple[pd.Timestamp, float]]] = defaultdict(list)

    def _compute_rolling_ic(self, model_name: str, as_of: pd.Timestamp) -> float:
        """Get mean IC for a model over the lookback window."""
        history = self._ic_history.get(model_name, [])
        if not history:
            return 0.0
        cutoff = as_of - pd.DateOffset(months=self.config.ic_lookback_months)
        recent = [ic for d, ic in history if d >= cutoff]
        if len(recent) < self.config.min_ic_samples:
            return 0.0  # not enough data, equal weight
        return float(np.mean(recent))

    def _compute_weights(
        self,
        model_names: list[str],
        date: pd.Timestamp,
    ) -> tuple[dict[str, float], dict[str, float]]:
        """Compute IC-weighted blend weights for each model.

        Returns:
            (weights, ic_signs) where ic_signs maps model_name to +1.0 or -1.0.
            Models with negative rolling IC get sign -1.0 so their predictions
            are flipped before averaging.
        """
        n = len(model_names)
        if n == 1:
            return {model_names[0]: 1.0}, {model_names[0]: 1.0}

        ics = {name: self._compute_rolling_ic(name, date) for name in model_names}
        ic_signs = {name: 1.0 if ic >= 0 else -1.0 for name, ic in ics.items()}

        # If all ICs are near zero (not enough data), use equal weights
        if all(abs(ic) < 1e-6 for ic in ics.values()):
            return {name: 1.0 / n for name in model_names}, {name: 1.0 for name in model_names}

        # IC-weighted using absolute IC: a model with IC=-0.05 contains
        # information (anti-correlated) — its predictions are flipped before
        # averaging in combine(). Weight by |IC| to capture all signal.
        abs_ics = {name: abs(ic) for name, ic in ics.items()}
        total_abs = sum(abs_ics.values())

        if total_abs < 1e-8:
            return {name: 1.0 / n for name in model_names}, {name: 1.0 for name in model_names}

        weights = {}
        for name in model_names:
            raw_w = abs_ics[name] / total_abs
            weights[name] = max(raw_w, self.config.floor_weight)

        # Renormalize
        total = sum(weights.values())
        return {name: w / total for name, w in weights.items()}, ic_signs

    def update_ic(
        self,
        model_name: str,
        date: pd.Timestamp,
        predicted: np.ndarray,
        actual_returns: np.ndarray,
    ) -> float:
        """Record IC for a model at a date. Returns the IC value."""
        ic = _rank_ic(predicted, actual_returns)
        self._ic_history[model_name].append((date, ic))
        return ic

    def combine(
        self,
        model_snapshots: dict[str, list[AlphaSnapshot]],
        forward_returns: dict[pd.Timestamp, pd.Series] | None = None,
    ) -> EnsembleResult:
        """Combine alpha snapshots from multiple models.

        Args:
            model_snapshots: model_name -> list of AlphaSnapshot (sorted by date)
            forward_returns: optional date -> Series(permno -> raw return) for IC tracking

        Returns:
            EnsembleResult with combined alpha scores.
        """
        model_names = list(model_snapshots.keys())
        if not model_names:
            return EnsembleResult(snapshots=[], model_weights_by_date={}, ic_history={})

        # Build date -> {model_name -> snapshot} map
        date_model_map: dict[pd.Timestamp, dict[str, AlphaSnapshot]] = defaultdict(dict)
        all_dates: set[pd.Timestamp] = set()
        for name, snaps in model_snapshots.items():
            for snap in snaps:
                date_model_map[snap.decision_date][name] = snap
                all_dates.add(snap.decision_date)

        sorted_dates = sorted(all_dates)
        combined_snapshots: list[AlphaSnapshot] = []
        weights_by_date: dict[pd.Timestamp, dict[str, float]] = {}

        for date in sorted_dates:
            available_models = date_model_map[date]
            if not available_models:
                continue

            # Update ICs from previous period's forward returns
            if forward_returns is not None:
                for name, snap in available_models.items():
                    fwd = forward_returns.get(date)
                    if fwd is not None:
                        actual = fwd.reindex(snap.permnos).to_numpy(dtype=np.float64)
                        self.update_ic(name, date, snap.raw_predictions, actual)

            # Compute blend weights and IC signs
            avail_names = list(available_models.keys())
            weights, ic_signs = self._compute_weights(avail_names, date)
            weights_by_date[date] = weights

            # Find union of all permnos across models
            all_permnos_set: set[int] = set()
            for snap in available_models.values():
                all_permnos_set.update(snap.permnos.tolist())
            all_permnos = np.array(sorted(all_permnos_set), dtype=np.int64)

            # Weighted average of raw predictions (flip sign for negative-IC models)
            combined_raw = np.zeros(len(all_permnos), dtype=np.float64)
            total_weight = np.zeros(len(all_permnos), dtype=np.float64)
            permno_to_idx = {int(p): i for i, p in enumerate(all_permnos)}

            for name, snap in available_models.items():
                w = weights.get(name, 0.0)
                sign = ic_signs.get(name, 1.0)
                for j, p in enumerate(snap.permnos):
                    idx = permno_to_idx.get(int(p))
                    if idx is not None:
                        combined_raw[idx] += w * sign * snap.raw_predictions[j]
                        total_weight[idx] += w

            # Normalize by total weight received
            valid = total_weight > 1e-12
            combined_raw[valid] /= total_weight[valid]
            combined_raw[~valid] = 0.0

            # Re-rank combined predictions
            alpha_scores = _pct_rank_array(combined_raw)

            combined_snapshots.append(AlphaSnapshot(
                decision_date=date,
                permnos=all_permnos,
                alpha_scores=alpha_scores,
                raw_predictions=combined_raw,
            ))

        return EnsembleResult(
            snapshots=combined_snapshots,
            model_weights_by_date=weights_by_date,
            ic_history={
                name: {d: ic for d, ic in entries}
                for name, entries in self._ic_history.items()
            },
        )


def align_to_universe(
    alpha_snapshots: list[AlphaSnapshot],
    padded_permnos_by_date: dict[pd.Timestamp, np.ndarray],
    n_eligible: int,
    alpha_dim: int = 2,
    neutral_score: float = 0.5,
) -> tuple[np.ndarray, list[pd.Timestamp], np.ndarray]:
    """Align variable-length alpha scores to fixed N_ELIGIBLE-slot padded layout.

    Args:
        alpha_snapshots: list of AlphaSnapshot (from ensemble or single model)
        padded_permnos_by_date: decision_date → padded permno array from FeatureStore
        n_eligible: fixed universe size (e.g., 450)
        alpha_dim: number of alpha score channels (default 2: 1m, 3m)
        neutral_score: fill value for missing permnos (0.5 = neutral)

    Returns:
        (alpha_scores, alpha_dates, alpha_permnos) where:
        - alpha_scores: ndarray (T, N_ELIGIBLE, alpha_dim)
        - alpha_dates: list of pd.Timestamp
        - alpha_permnos: ndarray (N_ELIGIBLE,) — padded universe permnos
    """
    sorted_snaps = sorted(alpha_snapshots, key=lambda s: s.decision_date)
    dates = [s.decision_date for s in sorted_snaps]
    T = len(dates)

    scores = np.full((T, n_eligible, alpha_dim), neutral_score, dtype=np.float32)

    for t, snap in enumerate(sorted_snaps):
        padded = padded_permnos_by_date.get(snap.decision_date)
        if padded is None:
            continue
        # Build permno → slot index for this snapshot's padded universe
        permno_to_slot = {int(p): i for i, p in enumerate(padded) if p >= 0}
        for j, p in enumerate(snap.permnos):
            slot = permno_to_slot.get(int(p))
            if slot is not None:
                scores[t, slot, 0] = snap.alpha_scores[j]
                # If raw_predictions available, use as second channel
                if alpha_dim > 1 and snap.raw_predictions is not None:
                    scores[t, slot, 1] = snap.raw_predictions[j]

    # Use the first snapshot's padded permnos as reference
    alpha_permnos = padded_permnos_by_date.get(dates[0], np.full(n_eligible, -1, dtype=np.int64)) if dates else np.full(n_eligible, -1, dtype=np.int64)

    return scores, dates, alpha_permnos
