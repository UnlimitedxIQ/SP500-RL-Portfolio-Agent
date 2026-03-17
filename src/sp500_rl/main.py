from __future__ import annotations

import argparse
import json
import os
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .artifacts import write_run_package
from .config import RunConfig, apply_fold, detect_git_commit_hash
from .constants import PRD, REQUIRED_TABLES
from .data.loaders import load_canonical_data
from .evaluation import bootstrap_active_ci, evaluate_suite, regime_metrics, snapshots_in_range
from .features import FeatureSnapshot, FeatureStore, build_feature_store
from .guardrails import build_guardrail_report
from .runs_index import build_runs_index
from .simulator import Simulator
from .training.ppo import train_ppo
from .utils.seeding import seed_everything


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="PRD-locked S&P 500 RL portfolio runner")
    sub = parser.add_subparsers(dest="command", required=True)

    p_run = sub.add_parser("run", help="Run a full training + evaluation job")
    p_run.add_argument("--config", required=True, help="Path to config JSON")
    p_run.add_argument("--fold", default=None, help="Optional fold override")
    p_run.add_argument("--seed", type=int, default=None, help="Optional seed override")
    p_run.add_argument("--run-id", default=None, help="Optional run_id override")

    p_run_exp = sub.add_parser("run_experiment", help="Deterministic single-command experiment runner")
    p_run_exp.add_argument("--config", required=True, help="Path to config JSON")
    p_run_exp.add_argument("--fold", default=None, help="Optional fold override")
    p_run_exp.add_argument("--seed", type=int, default=None, help="Optional seed override")
    p_run_exp.add_argument("--run-id", default=None, help="Optional run_id override")

    p_cfg = sub.add_parser("init-config", help="Write default config")
    p_cfg.add_argument("--out", default="configs/default.json")
    p_cfg.add_argument("--data-version-id", default="unknown")

    p_idx = sub.add_parser("build-index", help="Build runs_index.parquet")
    p_idx.add_argument("--runs-dir", default="runs")
    p_idx.add_argument("--out", default="runs_index.parquet")

    return parser.parse_args()


def write_default_config(path: str | Path, data_version_id: str) -> None:
    run_id = datetime.utcnow().strftime("run_%Y%m%d_%H%M%S")
    cfg = RunConfig(run_id=run_id, data_version_id=data_version_id)
    cfg = apply_fold(cfg)
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    cfg.to_path(out)
    print(f"wrote {out}")


def _validate_prd_defaults(config: RunConfig) -> None:
    required = ["run_id", "data_version_id", "fold_id"]
    missing = [k for k in required if not getattr(config, k, None)]
    if missing:
        raise ValueError(f"Missing required config keys: {missing}")


def _apply_runtime_overrides(
    config: RunConfig,
    *,
    fold_override: str | None,
    seed_override: int | None,
    run_id_override: str | None,
) -> RunConfig:
    update = {}
    if fold_override:
        fold_norm = str(fold_override)
        if fold_norm.isdigit():
            fold_norm = f"fold_{fold_norm}"
        update["fold_id"] = fold_norm
    if seed_override is not None:
        update["seed"] = int(seed_override)
    if run_id_override:
        update["run_id"] = run_id_override
    if update:
        config = config.model_copy(update=update)
    config = apply_fold(config)
    return config


def _missing_required_tables(data_dir: str | Path) -> list[str]:
    root = Path(data_dir)
    return [name for name in REQUIRED_TABLES if not (root / name).exists()]


def _prepare_data_if_needed(config: RunConfig) -> None:
    missing = _missing_required_tables(config.data_dir)
    if not missing:
        return
    if not config.auto_prepare_data:
        raise FileNotFoundError(
            f"Missing canonical data tables in {config.data_dir}: {missing}. "
            "Enable auto_prepare_data or run a pull script first."
        )

    if config.data_source == "kaggle":
        from .data.kaggle_pull import pull_kaggle_canonical

        print(
            "auto_prepare_data=kaggle "
            f"dataset={config.kaggle_dataset} raw_dir={config.kaggle_raw_dir} out_dir={config.data_dir}"
        )
        data_version_id = pull_kaggle_canonical(
            out_dir=config.data_dir,
            dataset=config.kaggle_dataset,
            raw_dir=config.kaggle_raw_dir,
            force_download=config.kaggle_force_download,
        )
        config.adjustments_log.append(f"auto_prepared_data_source_kaggle:{data_version_id}")
        return

    if config.data_source == "wrds":
        from .data.wrds_pull import pull_wrds_canonical

        print(f"auto_prepare_data=wrds out_dir={config.data_dir}")
        data_version_id = pull_wrds_canonical(out_dir=config.data_dir)
        config.adjustments_log.append(f"auto_prepared_data_source_wrds:{data_version_id}")
        return

    raise FileNotFoundError(
        f"Missing canonical data tables in {config.data_dir}: {missing}. "
        "data_source=canonical expects prebuilt canonical files."
    )


def build_alpha_inputs(
    feature_store: FeatureStore,
    config: RunConfig,
    snapshots: list[FeatureSnapshot],
) -> dict[str, np.ndarray | list]:
    """Build alpha model inputs from FeatureStore and run walk-forward prediction.

    Returns dict with keys: train_alpha_scores, val_alpha_scores (ndarrays),
    or empty dict if alpha not enabled.
    """
    from .alpha.lgbm_alpha import LGBMAlphaConfig, LGBMAlphaModel
    from .alpha.ensemble import AlphaEnsemble, align_to_universe

    print("Building alpha inputs...")

    # Build per-snapshot feature DataFrames and forward returns
    feature_dfs: list[tuple[pd.Timestamp, pd.DataFrame]] = []
    forward_returns: list[tuple[pd.Timestamp, pd.Series]] = []

    for snap in snapshots:
        valid = snap.mask
        permnos = snap.permnos[valid]
        features = snap.x[valid]  # (n_valid, FEATURE_DIM)

        feat_df = pd.DataFrame(features, index=permnos)
        feature_dfs.append((snap.decision_date, feat_df))

        # Forward return = aux_target (pct-ranked 1m fwd return)
        # Use raw detail_df fwd_ret_1m for actual returns (needed for IC)
        if hasattr(snap, 'detail_df') and 'fwd_ret_1m' in snap.detail_df.columns:
            fwd = snap.detail_df.set_index('permno')['fwd_ret_1m'].dropna()
            forward_returns.append((snap.decision_date, fwd))

    # Train LightGBM alpha model
    lgbm_config = LGBMAlphaConfig(
        num_leaves=config.alpha_lgbm_num_leaves,
        learning_rate=config.alpha_lgbm_learning_rate,
        n_estimators=config.alpha_lgbm_n_estimators,
        subsample=config.alpha_lgbm_subsample,
        ensemble_seeds=config.alpha_ensemble_seeds,
        retrain_months=config.alpha_retrain_months,
        min_train_months=config.alpha_lookback_months,
    )
    lgbm = LGBMAlphaModel(lgbm_config)
    wf_result = lgbm.walk_forward(feature_dfs, forward_returns)

    if not wf_result.snapshots:
        print("Alpha walk-forward produced no snapshots, skipping alpha pipeline")
        return {}

    print(f"Alpha walk-forward: {len(wf_result.snapshots)} snapshots, "
          f"cumulative IC={wf_result.cumulative_ic:.4f}")

    # Build padded permnos map from feature store
    padded_permnos_by_date = {
        snap.decision_date: snap.permnos
        for snap in feature_store.snapshots
    }

    # Align to fixed universe layout
    alpha_scores, alpha_dates, alpha_permnos = align_to_universe(
        alpha_snapshots=wf_result.snapshots,
        padded_permnos_by_date=padded_permnos_by_date,
        n_eligible=config.n_eligible,
        alpha_dim=2,
    )

    return {
        "alpha_scores": alpha_scores,
        "alpha_dates": alpha_dates,
        "alpha_permnos": alpha_permnos,
    }


def run_pipeline(
    config_path: str,
    *,
    fold_override: str | None = None,
    seed_override: int | None = None,
    run_id_override: str | None = None,
) -> None:
    pipeline_started = time.perf_counter()
    config = RunConfig.from_path(config_path)
    config = _apply_runtime_overrides(
        config,
        fold_override=fold_override,
        seed_override=seed_override,
        run_id_override=run_id_override,
    )
    _validate_prd_defaults(config)

    if not config.git_commit_hash:
        config.git_commit_hash = detect_git_commit_hash()

    print("resolved_config_start")
    print(config.model_dump_json(indent=2))
    print("resolved_config_end")

    seed_everything(config.seed)
    _prepare_data_if_needed(config)
    data = load_canonical_data(config.data_dir, require_manifest=True)
    if config.data_version_id != data.data_version_id:
        config.adjustments_log.append(
            f"data_version_id_overridden_from_{config.data_version_id}_to_{data.data_version_id}"
        )
        config.data_version_id = data.data_version_id

    # Feature store disk caching: key = hash of config fields that affect features
    # Uses pickle for internal-only caching of our own FeatureStore (not untrusted data)
    import hashlib
    import pickle  # noqa: S403 - safe: only loads our own cached FeatureStore
    cache_key_parts = [
        config.data_version_id, str(config.n_eligible), str(config.use_regime_embedding),
        str(config.use_macro_features), str(config.sequence_lookback),
        str(config.rebalance_freq),
        str(config.feature_refresh_freq),
        str(config.use_fundamental_features),
        str(config.use_ibes_features),
        str(PRD.FEATURE_DIM),
    ]
    cache_key = hashlib.md5("_".join(cache_key_parts).encode()).hexdigest()[:12]
    cache_dir = Path("data/cache")
    cache_path = cache_dir / f"fs_{cache_key}.pkl"

    feature_store = None
    if cache_path.exists():
        try:
            with open(cache_path, "rb") as f:
                feature_store = pickle.load(f)  # noqa: S301 - safe: our own cached data
            print(f"Loaded cached FeatureStore from {cache_path}")
        except Exception as exc:
            print(f"Cache load failed ({exc}), rebuilding FeatureStore")
            feature_store = None

    if feature_store is None:
        feature_store = build_feature_store(
            data,
            n_eligible=config.n_eligible,
            use_regime_embedding=config.use_regime_embedding,
            use_macro_features=config.use_macro_features,
            sequence_lookback=config.sequence_lookback,
            rebalance_freq=config.rebalance_freq,
            feature_refresh_freq=config.feature_refresh_freq,
        )
        try:
            cache_dir.mkdir(parents=True, exist_ok=True)
            with open(cache_path, "wb") as f:
                pickle.dump(feature_store, f, protocol=pickle.HIGHEST_PROTOCOL)
            print(f"Cached FeatureStore to {cache_path}")
        except Exception as exc:
            print(f"Cache save failed ({exc}), continuing without cache")
    train_snaps = snapshots_in_range(feature_store, config.train_start, config.train_end)
    val_snaps = snapshots_in_range(feature_store, config.val_start, config.val_end)
    test_snaps = snapshots_in_range(feature_store, config.test_start, config.test_end)
    if not train_snaps or not val_snaps or not test_snaps:
        raise RuntimeError(
            f"Insufficient snapshots for fold {config.fold_id}. "
            f"train={len(train_snaps)} val={len(val_snaps)} test={len(test_snaps)}"
        )

    run_root = Path(config.runs_dir) / config.run_id
    checkpoint_dir = run_root / "checkpoints"
    progress_path = run_root / "live_progress.json"
    control_dir = run_root / "control"
    run_root.mkdir(parents=True, exist_ok=True)
    control_dir.mkdir(parents=True, exist_ok=True)
    (run_root / "pid.txt").write_text(str(os.getpid()), encoding="utf-8")
    simulator = Simulator(data=data, features=feature_store, config=config)

    # Build alpha inputs if alpha pipeline is enabled
    train_alpha_scores = None
    val_alpha_scores = None
    test_alpha_scores = None
    if config.alpha_enabled:
        # Build alpha for all snapshots (train + val + test combined for walk-forward)
        all_snaps = train_snaps + val_snaps + test_snaps
        alpha_inputs = build_alpha_inputs(feature_store, config, all_snaps)
        if alpha_inputs:
            full_scores = alpha_inputs["alpha_scores"]  # (T_all, N, alpha_dim)
            n_train = len(train_snaps)
            n_val = len(val_snaps)
            train_alpha_scores = full_scores[:n_train]
            val_alpha_scores = full_scores[n_train:n_train + n_val]
            test_alpha_scores = full_scores[n_train + n_val:]
            print(f"Alpha scores: train={train_alpha_scores.shape}, val={val_alpha_scores.shape}, test={test_alpha_scores.shape}")

    try:
        if config.training_algorithm == "sac":
            from .training.sac import train_sac
            train_result = train_sac(
                config=config,
                simulator=simulator,
                train_snaps=train_snaps,
                val_snaps=val_snaps,
                checkpoint_dir=checkpoint_dir,
                progress_path=progress_path,
                control_dir=control_dir,
                train_alpha_scores=train_alpha_scores,
                val_alpha_scores=val_alpha_scores,
                feature_store=feature_store if config.multi_fold_validation else None,
            )
        else:
            train_result = train_ppo(
                config=config,
                simulator=simulator,
                train_snaps=train_snaps,
                val_snaps=val_snaps,
                checkpoint_dir=checkpoint_dir,
                progress_path=progress_path,
                control_dir=control_dir,
                train_alpha_scores=train_alpha_scores,
                val_alpha_scores=val_alpha_scores,
            )
    except Exception as exc:
        payload: dict[str, object]
        if progress_path.exists():
            payload = json.loads(progress_path.read_text(encoding="utf-8"))
        else:
            payload = {
                "run_id": config.run_id,
                "fold_id": config.fold_id,
                "seed": int(config.seed),
                "device": config.device,
            }
        reason = "runtime_error"
        if "out of memory" in str(exc).lower():
            reason = "cuda_oom"
        payload.update(
            {
                "state": "failed",
                "stop_reason": reason,
                "failed_at_utc": datetime.utcnow().isoformat(timespec="seconds") + "Z",
                "error_type": type(exc).__name__,
                "error_message": str(exc)[:500],
            }
        )
        progress_path.parent.mkdir(parents=True, exist_ok=True)
        progress_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        raise

    pd.DataFrame(train_result.validation_history).to_csv(run_root / "validation_history.csv", index=False)

    if train_result.best_checkpoint_path:
        best_ckpt = Path(train_result.best_checkpoint_path)
        if best_ckpt.exists():
            state = torch.load(best_ckpt, map_location="cpu", weights_only=True)
            train_result.model.load_state_dict(state)

    evaluation_started = time.perf_counter()
    eval_output = evaluate_suite(
        model=train_result.model,
        simulator=simulator,
        store=feature_store,
        test_start=config.test_start,
        test_end=config.test_end,
        device=config.device,
        k_select=config.k_select,
        annualization_factor=getattr(config, "annualization_factor", 12),
        alpha_scores=test_alpha_scores,
    )
    evaluation_time_sec = time.perf_counter() - evaluation_started

    ppo_returns = eval_output.strategy_results["ppo_policy"].returns_monthly.copy()
    ppo_cost_sensitivity: dict[str, dict[str, float]] = {}
    for cost_bps, cost_rate in [(1, 0.0001), (5, 0.0005), (10, 0.001), (25, 0.0025)]:
        sim_cost = Simulator(data=data, features=feature_store, config=config)
        from .evaluation import run_model_policy

        res = run_model_policy(
            model=train_result.model,
            simulator=sim_cost,
            snapshots=test_snaps,
            device=config.device,
            k_select=config.k_select,
            cost_rate=cost_rate,
            strategy_name=f"ppo_cost_{cost_bps}bps",
            alpha_scores=test_alpha_scores,
        )
        eval_output.strategy_results[res.strategy_name] = res
        ppo_cost_sensitivity[f"{cost_bps}bps"] = {
            "cagr": float((1 + res.returns_monthly["port_ret"]).prod() ** (config.annualization_factor / max(1, len(res.returns_monthly))) - 1)
            if not res.returns_monthly.empty
            else 0.0,
            "ir": float(
                (
                    res.returns_monthly["active_ret"].mean()
                    / (res.returns_monthly["active_ret"].std(ddof=1) + 1e-12)
                )
                * np.sqrt(config.annualization_factor)
            )
            if len(res.returns_monthly) > 1
            else 0.0,
        }

    spy_hist = data.benchmark.sort_values("date").copy()
    spy_hist["spy_ret_1d"] = spy_hist["spy_adj_close"].pct_change()
    spy_hist["spy_vol_3m"] = spy_hist["spy_ret_1d"].rolling(63).std(ddof=0)
    vol_by_date = spy_hist.set_index("date")["spy_vol_3m"]
    regime = regime_metrics(ppo_returns, vol_by_date)
    boot = bootstrap_active_ci(ppo_returns["active_ret"].to_numpy(dtype=float), n_resamples=10_000)

    ppo_result = eval_output.strategy_results["ppo_policy"]
    guardrails = build_guardrail_report(config=config, store=feature_store, result=ppo_result)
    config_dict = config.to_dict()
    config_dict["guardrails_pass"] = bool(guardrails.pass_all)
    config = RunConfig(**config_dict)

    summary_metrics = dict(eval_output.summary_metrics)
    summary_metrics["training"] = {
        "best_val_ir": float(train_result.best_val_ir),
        "updates_run": int(train_result.updates_run),
        "stop_reason": str(train_result.stop_reason),
        "best_checkpoint_path": str(checkpoint_dir / "checkpoint_best.pt"),
        "last_checkpoint_path": str(checkpoint_dir / "checkpoint_last.pt"),
    }
    summary_metrics["robustness"] = {
        "cost_sensitivity": ppo_cost_sensitivity,
        "regime": regime,
        "bootstrap_ci": boot,
    }
    summary_metrics["guardrails"] = guardrails.to_dict()

    run_dir = write_run_package(
        runs_dir=config.runs_dir,
        config=config,
        summary_metrics=summary_metrics,
        strategy_results=eval_output.strategy_results,
    )
    feature_store.leakage_audit.to_csv(run_dir / "leakage_audit.csv", index=False)

    bench_metrics = dict(train_result.bench_metrics)
    bench_metrics["evaluation_time_sec"] = float(evaluation_time_sec)
    bench_metrics["total_pipeline_time_sec"] = float(time.perf_counter() - pipeline_started)
    (run_dir / "bench_metrics.json").write_text(json.dumps(bench_metrics, indent=2), encoding="utf-8")

    build_runs_index(config.runs_dir, Path(config.runs_dir).parent / "runs_index.parquet")
    print(f"run_complete={run_dir}")


def main() -> None:
    args = parse_args()
    if args.command == "init-config":
        write_default_config(args.out, args.data_version_id)
        return
    if args.command == "build-index":
        df = build_runs_index(args.runs_dir, args.out)
        print(f"rows={len(df)} out={args.out}")
        return
    if args.command in {"run", "run_experiment"}:
        run_pipeline(
            args.config,
            fold_override=getattr(args, "fold", None),
            seed_override=getattr(args, "seed", None),
            run_id_override=getattr(args, "run_id", None),
        )
        return
    raise ValueError(f"Unsupported command: {args.command}")


if __name__ == "__main__":
    main()
