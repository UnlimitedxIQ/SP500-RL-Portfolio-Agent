"""LightGBM walk-forward alpha model.

Trains an ensemble of LightGBM models on cross-sectional stock features to predict
winsorized raw forward returns. Uses expanding-window walk-forward to prevent
look-ahead bias.

Key design:
  - Target: winsorized raw forward return (preserves magnitude information)
  - Ensemble: N models with different random seeds, averaged
  - Walk-forward: retrain every ``retrain_months`` on expanding window
  - Output: per-stock alpha score in [0, 1], higher = better predicted return
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class LGBMAlphaConfig:
    num_leaves: int = 63
    learning_rate: float = 0.05
    n_estimators: int = 500
    subsample: float = 0.8
    colsample_bytree: float = 0.8
    min_child_samples: int = 20
    reg_alpha: float = 0.1
    reg_lambda: float = 1.0
    ensemble_seeds: int = 5
    retrain_months: int = 12
    min_train_months: int = 60
    target_horizon: str = "1m"  # 1m | 3m


@dataclass
class AlphaSnapshot:
    """Alpha scores for one decision date."""
    decision_date: pd.Timestamp
    permnos: np.ndarray         # shape (N,)
    alpha_scores: np.ndarray    # shape (N,), values in [0, 1]
    raw_predictions: np.ndarray  # shape (N,), raw model output before ranking


@dataclass
class WalkForwardResult:
    """Results from walk-forward alpha generation."""
    snapshots: list[AlphaSnapshot]
    ic_by_date: dict[pd.Timestamp, float]       # date -> rank IC
    cumulative_ic: float
    model_retrain_dates: list[pd.Timestamp]
    feature_importance: dict[str, float]


def _pct_rank_array(arr: np.ndarray) -> np.ndarray:
    """Percentile rank an array, handling NaN."""
    valid = ~np.isnan(arr)
    if valid.sum() <= 1:
        out = np.full_like(arr, 0.5)
        out[~valid] = np.nan
        return out
    ranks = np.empty_like(arr)
    ranks[:] = np.nan
    order = np.argsort(arr[valid])
    n = int(valid.sum())
    ranks_valid = np.empty(n, dtype=np.float64)
    ranks_valid[order] = np.arange(n, dtype=np.float64) / max(n - 1, 1)
    ranks[valid] = ranks_valid
    return ranks


def _rank_ic(predicted: np.ndarray, actual: np.ndarray) -> float:
    """Spearman rank information coefficient."""
    valid = ~(np.isnan(predicted) | np.isnan(actual))
    if valid.sum() < 5:
        return 0.0
    p = _pct_rank_array(predicted[valid])
    a = _pct_rank_array(actual[valid])
    return float(np.corrcoef(p, a)[0, 1])


class LGBMAlphaModel:
    """Walk-forward LightGBM alpha model with ensemble."""

    def __init__(self, config: LGBMAlphaConfig | None = None):
        self.config = config or LGBMAlphaConfig()
        self.models: list[Any] = []  # list of fitted LGBMRegressor
        self.feature_names: list[str] = []
        self._last_train_date: pd.Timestamp | None = None
        self._feature_importance: dict[str, float] = {}

    def _needs_retrain(self, current_date: pd.Timestamp) -> bool:
        if self._last_train_date is None:
            return True
        months_elapsed = (current_date.year - self._last_train_date.year) * 12 + (
            current_date.month - self._last_train_date.month
        )
        return months_elapsed >= self.config.retrain_months

    def _train_ensemble(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        feature_names: list[str],
    ) -> None:
        """Train ensemble of LightGBM models with different seeds.

        Uses 80/20 train/val split with early stopping to prevent overfitting.
        """
        try:
            import lightgbm as lgb
        except ImportError:
            raise ImportError(
                "lightgbm is required for alpha model. Install: pip install lightgbm"
            )

        self.models = []
        self.feature_names = feature_names
        importances = np.zeros(len(feature_names), dtype=np.float64)

        # Hold out last 20% as validation for early stopping
        split_idx = int(len(X_train) * 0.8)
        X_fit, X_val = X_train[:split_idx], X_train[split_idx:]
        y_fit, y_val = y_train[:split_idx], y_train[split_idx:]

        for seed_idx in range(self.config.ensemble_seeds):
            model = lgb.LGBMRegressor(
                num_leaves=self.config.num_leaves,
                learning_rate=self.config.learning_rate,
                n_estimators=self.config.n_estimators,
                subsample=self.config.subsample,
                colsample_bytree=self.config.colsample_bytree,
                min_child_samples=self.config.min_child_samples,
                reg_alpha=self.config.reg_alpha,
                reg_lambda=self.config.reg_lambda,
                random_state=seed_idx * 42,
                verbose=-1,
                n_jobs=-1,
            )
            model.fit(
                X_fit, y_fit,
                eval_set=[(X_val, y_val)],
                callbacks=[lgb.early_stopping(20, verbose=False)],
            )
            self.models.append(model)
            importances += model.feature_importances_

        importances /= self.config.ensemble_seeds
        self._feature_importance = dict(zip(feature_names, importances.tolist()))

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict alpha scores using the ensemble (average of all models)."""
        if not self.models:
            return np.full(X.shape[0], 0.5)
        preds = np.zeros(X.shape[0], dtype=np.float64)
        for model in self.models:
            preds += model.predict(X)
        preds /= len(self.models)
        return preds

    def walk_forward(
        self,
        feature_dfs: list[tuple[pd.Timestamp, pd.DataFrame]],
        forward_returns: list[tuple[pd.Timestamp, pd.Series]],
    ) -> WalkForwardResult:
        """Run walk-forward training and prediction.

        Args:
            feature_dfs: list of (decision_date, DataFrame) where DataFrame has
                         permno as index, feature columns as values.
            forward_returns: list of (decision_date, Series) where Series is
                            indexed by permno with raw forward returns.

        Returns:
            WalkForwardResult with alpha snapshots and IC metrics.
        """
        if not feature_dfs:
            return WalkForwardResult(
                snapshots=[], ic_by_date={}, cumulative_ic=0.0,
                model_retrain_dates=[], feature_importance={},
            )

        # Sort by date
        feature_dfs = sorted(feature_dfs, key=lambda x: x[0])
        fwd_ret_map = {d: s for d, s in forward_returns}

        snapshots: list[AlphaSnapshot] = []
        ic_by_date: dict[pd.Timestamp, float] = {}
        retrain_dates: list[pd.Timestamp] = []

        # Accumulate training data
        train_X_list: list[np.ndarray] = []
        train_y_list: list[np.ndarray] = []
        feature_names: list[str] = []

        for i, (decision_date, feat_df) in enumerate(feature_dfs):
            if feat_df.empty:
                continue

            if not feature_names:
                feature_names = [c for c in feat_df.columns if c != "permno"]

            permnos = feat_df.index.to_numpy(dtype=np.int64)
            X = feat_df[feature_names].to_numpy(dtype=np.float64)
            # Replace NaN with 0 for tree models (they handle missing internally, but safer)
            np.nan_to_num(X, nan=0.0, copy=False)

            # Get forward returns for this date
            fwd_rets = fwd_ret_map.get(decision_date)

            # Predict if model is trained
            if self.models:
                raw_pred = self.predict(X)
                alpha_scores = _pct_rank_array(raw_pred)
                snapshots.append(AlphaSnapshot(
                    decision_date=decision_date,
                    permnos=permnos,
                    alpha_scores=alpha_scores,
                    raw_predictions=raw_pred,
                ))

                # Compute IC if we have forward returns
                if fwd_rets is not None:
                    actual = fwd_rets.reindex(permnos).to_numpy(dtype=np.float64)
                    ic = _rank_ic(raw_pred, actual)
                    ic_by_date[decision_date] = ic
            else:
                # No model yet -- output uniform 0.5
                snapshots.append(AlphaSnapshot(
                    decision_date=decision_date,
                    permnos=permnos,
                    alpha_scores=np.full(len(permnos), 0.5),
                    raw_predictions=np.full(len(permnos), 0.0),
                ))

            # Add to training set if we have forward returns
            # Use winsorized raw returns (not percentile ranks) to preserve
            # magnitude information — critical for LGBM to learn meaningful signal
            if fwd_rets is not None:
                y_raw = fwd_rets.reindex(permnos).to_numpy(dtype=np.float64)
                valid = ~np.isnan(y_raw)
                if valid.sum() > 10:
                    y_clipped = np.clip(y_raw[valid], -0.5, 0.5)
                    train_X_list.append(X[valid])
                    train_y_list.append(y_clipped)

            # Retrain check
            if self._needs_retrain(decision_date) and train_X_list:
                total_samples = sum(x.shape[0] for x in train_X_list)
                min_samples = self.config.min_train_months * 30  # rough estimate
                if total_samples >= min_samples:
                    X_train = np.concatenate(train_X_list, axis=0)
                    y_train = np.concatenate(train_y_list, axis=0)
                    logger.info(
                        f"Retraining LightGBM at {decision_date.date()}: "
                        f"{X_train.shape[0]} samples, {X_train.shape[1]} features"
                    )
                    self._train_ensemble(X_train, y_train, feature_names)
                    self._last_train_date = decision_date
                    retrain_dates.append(decision_date)

        # Cumulative IC
        ics = list(ic_by_date.values())
        cumulative_ic = float(np.mean(ics)) if ics else 0.0

        return WalkForwardResult(
            snapshots=snapshots,
            ic_by_date=ic_by_date,
            cumulative_ic=cumulative_ic,
            model_retrain_dates=retrain_dates,
            feature_importance=self._feature_importance,
        )

    def save(self, path: Path) -> None:
        """Save models to disk using LightGBM's native format."""
        path.mkdir(parents=True, exist_ok=True)
        for i, model in enumerate(self.models):
            model.booster_.save_model(str(path / f"lgbm_seed_{i}.txt"))
        meta = {
            "feature_names": self.feature_names,
            "config": {
                "num_leaves": self.config.num_leaves,
                "learning_rate": self.config.learning_rate,
                "n_estimators": self.config.n_estimators,
                "ensemble_seeds": self.config.ensemble_seeds,
                "target_horizon": self.config.target_horizon,
            },
            "last_train_date": str(self._last_train_date) if self._last_train_date else None,
            "feature_importance": self._feature_importance,
        }
        with open(path / "meta.json", "w") as f:
            json.dump(meta, f, indent=2)

    def load(self, path: Path) -> None:
        """Load models from disk using LightGBM's native format."""
        try:
            import lightgbm as lgb
        except ImportError:
            raise ImportError("lightgbm is required. Install: pip install lightgbm")

        with open(path / "meta.json") as f:
            meta = json.load(f)
        self.feature_names = meta["feature_names"]
        self._feature_importance = meta.get("feature_importance", {})
        if meta["last_train_date"]:
            self._last_train_date = pd.Timestamp(meta["last_train_date"])
        self.models = []
        for i in range(meta["config"]["ensemble_seeds"]):
            model_path = path / f"lgbm_seed_{i}.txt"
            if model_path.exists():
                booster = lgb.Booster(model_file=str(model_path))
                self.models.append(booster)
