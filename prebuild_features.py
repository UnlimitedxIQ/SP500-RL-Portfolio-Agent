"""
prebuild_features.py — Pre-build and cache the FeatureStore without starting training.

Usage:
    cd C:/Users/bryso/sp500-rl-portfolio-agent-dashboard-v1
    .venv/Scripts/python prebuild_features.py --config configs/alpha_v13_wrds_daily.json
"""
from __future__ import annotations

import argparse
import hashlib
import pickle  # noqa: S403 - safe: only caches our own FeatureStore objects
import time
from pathlib import Path

from sp500_rl.config import RunConfig
from sp500_rl.constants import PRD
from sp500_rl.data.loaders import load_canonical_data
from sp500_rl.features import build_feature_store


def main() -> None:
    parser = argparse.ArgumentParser(description="Pre-build FeatureStore cache")
    parser.add_argument("--config", required=True, help="Path to config JSON")
    parser.add_argument("--force", action="store_true", help="Rebuild even if cache exists")
    args = parser.parse_args()

    config = RunConfig.from_path(args.config)
    data = load_canonical_data(config.data_dir, require_manifest=True)
    if config.data_version_id != data.data_version_id:
        config.data_version_id = data.data_version_id

    # Same cache key logic as main.py — must stay in sync
    cache_key_parts = [
        config.data_version_id, str(config.n_eligible), str(config.use_regime_embedding),
        str(getattr(config, "use_macro_features", False)), str(config.sequence_lookback),
        str(getattr(config, "rebalance_freq", "monthly")),
        str(getattr(config, "use_fundamental_features", False)),
        str(getattr(config, "use_ibes_features", False)),
        str(PRD.FEATURE_DIM),
    ]
    cache_key = hashlib.md5("_".join(cache_key_parts).encode()).hexdigest()[:12]
    cache_dir = Path("data/cache")
    cache_path = cache_dir / f"fs_{cache_key}.pkl"

    if cache_path.exists() and not args.force:
        print(f"Cache already exists: {cache_path}")
        print(f"  Size: {cache_path.stat().st_size / 1024**2:.1f} MB")
        print("Use --force to rebuild.")
        return

    print(f"Building FeatureStore (cache key: {cache_key})...")
    print(f"  FEATURE_DIM={PRD.FEATURE_DIM}, n_eligible={config.n_eligible}")
    print(f"  rebalance_freq={getattr(config, 'rebalance_freq', 'monthly')}")
    t0 = time.time()

    feature_store = build_feature_store(
        data,
        n_eligible=config.n_eligible,
        use_regime_embedding=config.use_regime_embedding,
        use_macro_features=getattr(config, "use_macro_features", False),
        sequence_lookback=config.sequence_lookback,
        rebalance_freq=getattr(config, "rebalance_freq", "monthly"),
    )

    elapsed = time.time() - t0
    print(f"FeatureStore built in {elapsed / 60:.1f} min ({len(feature_store.snapshots)} snapshots)")

    # pickle is used intentionally here — FeatureStore contains numpy arrays and
    # dataclass instances that are internal to this project (not untrusted data)
    cache_dir.mkdir(parents=True, exist_ok=True)
    with open(cache_path, "wb") as f:
        pickle.dump(feature_store, f, protocol=pickle.HIGHEST_PROTOCOL)  # noqa: S301
    print(f"Saved to {cache_path} ({cache_path.stat().st_size / 1024**2:.1f} MB)")


if __name__ == "__main__":
    main()
