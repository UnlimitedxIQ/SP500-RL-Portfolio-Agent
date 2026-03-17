from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch

from .baselines import (
    BacktestResult,
    run_baseline_equal_weight,
    run_baseline_low_vol_topk,
    run_baseline_momentum_topk,
    run_baseline_mom_vol_filter,
    run_benchmark_only,
)
from .features import FeatureSnapshot, FeatureStore
from .model import PortfolioActorCritic, resolve_device
from .simulator import Simulator
from .training.actions import deterministic_topk


@dataclass
class EvaluationOutput:
    strategy_results: dict[str, BacktestResult]
    summary_metrics: dict[str, dict[str, float]]


def snapshots_in_range(
    store: FeatureStore,
    start: str,
    end: str,
) -> list[FeatureSnapshot]:
    s = pd.Timestamp(start).normalize()
    e = pd.Timestamp(end).normalize()
    return [x for x in store.snapshots if s <= x.execution_date <= e]


def compute_metrics(
    returns_monthly: pd.DataFrame,
    annualization_factor: int = 12,
) -> dict[str, float]:
    if returns_monthly.empty:
        return {
            "months": 0.0,
            "cagr": 0.0,
            "ann_vol": 0.0,
            "ir": 0.0,
            "active_cagr": 0.0,
            "max_drawdown": 0.0,
            "mean_turnover": 0.0,
            "total_cost": 0.0,
        }
    r = returns_monthly.copy()
    n = len(r)
    years = n / annualization_factor
    eq_port = float(r["equity_port"].iloc[-1])
    eq_bench = float(r["equity_bench"].iloc[-1])
    cagr = (eq_port ** (1.0 / years) - 1.0) if years > 0 and eq_port > 0 else 0.0
    cagr_b = (eq_bench ** (1.0 / years) - 1.0) if years > 0 and eq_bench > 0 else 0.0
    active_cagr = cagr - cagr_b

    vol = float(r["port_ret"].std(ddof=1) * np.sqrt(annualization_factor)) if n > 1 else 0.0
    ar = r["active_ret"].to_numpy(dtype=float)
    std_ar = float(np.std(ar, ddof=1)) if n > 1 else 0.0
    ir = float((np.mean(ar) / std_ar) * np.sqrt(annualization_factor)) if std_ar > 0 else 0.0

    peaks = r["equity_port"].cummax()
    dd = 1.0 - (r["equity_port"] / peaks.replace(0, np.nan))
    max_dd = float(np.nanmax(dd.fillna(0.0)))

    return {
        "months": float(n),
        "cagr": float(cagr),
        "ann_vol": float(vol),
        "ir": float(ir),
        "active_cagr": float(active_cagr),
        "max_drawdown": max_dd,
        "mean_turnover": float(r["turnover"].mean()),
        "total_cost": float(r["cost"].sum()),
    }


def run_model_policy(
    *,
    model: PortfolioActorCritic,
    simulator: Simulator,
    snapshots: list[FeatureSnapshot],
    device: str,
    k_select: int,
    cost_rate: float | None = None,
    strategy_name: str = "ppo_policy",
    alpha_scores: np.ndarray | None = None,
) -> BacktestResult:
    torch_device = resolve_device(device)
    model = model.to(torch_device)
    model.eval()

    state = simulator.initial_state()
    rows_returns: list[dict[str, float | str]] = []
    rows_weights: list[dict[str, float | str | int]] = []
    rows_proj: list[dict[str, float | str | int]] = []
    rows_events: list[dict[str, str | int]] = []
    rebalance_details: dict[str, pd.DataFrame] = {}

    with torch.no_grad():
        for snap_idx, snap in enumerate(snapshots):
            if alpha_scores is not None:
                x = torch.as_tensor(alpha_scores[snap_idx][None, ...], dtype=torch.float32, device=torch_device)
            else:
                x = torch.as_tensor(snap.x[None, ...], dtype=torch.float32, device=torch_device)
            context = torch.as_tensor(snap.context[None, ...], dtype=torch.float32, device=torch_device)
            mask = torch.as_tensor(snap.mask[None, ...], dtype=torch.bool, device=torch_device)
            w_prev_t = torch.as_tensor(
                simulator.position_state_features(snap, state)[None, ...],
                dtype=torch.float32,
                device=torch_device,
            )
            seq_x_t = torch.as_tensor(snap.seq_x[None, ...], dtype=torch.float32, device=torch_device)
            sector_ids_t = torch.as_tensor(snap.sector_ids[None, ...], dtype=torch.long, device=torch_device)

            scores, _value, _aux, _aux_3m, _aux_vol = model(x, w_prev_t, context, mask, seq_x=seq_x_t, sector_ids=sector_ids_t)
            action_idx = deterministic_topk(scores, mask, k_select)[0].detach().cpu().numpy()

            # Priority 1: Score-weighted position sizing
            s_row = scores[0].detach().cpu().numpy()
            sel_valid = action_idx[action_idx >= 0]
            raw_weight_by_permno: dict[int, float] | None = None
            if len(sel_valid) > 0:
                sel_scores = s_row[sel_valid]
                sel_weights = np.exp(sel_scores - sel_scores.max())
                sel_weights /= sel_weights.sum()
                raw_weight_by_permno = {
                    int(snap.permnos[i]): float(w)
                    for i, w in zip(sel_valid, sel_weights)
                    if snap.permnos[i] >= 0
                }

            # score_by_permno kept for rebalance_detail logging
            score_by_permno = {
                int(permno): float(s_row[idx])
                for idx, permno in enumerate(snap.permnos)
                if permno >= 0
            }

            out, state = simulator.step_with_selected(
                snapshot=snap,
                selected_permnos=[],
                state=state,
                score_by_permno=score_by_permno,
                raw_weight_by_permno=raw_weight_by_permno,
                cost_rate=cost_rate,
            )
            d = str(snap.execution_date.date())
            rows_returns.append(
                {
                    "date": d,
                    "port_ret": out.port_ret,
                    "bench_ret": out.bench_ret,
                    "active_ret": out.active_ret,
                    "turnover": out.turnover,
                    "cost": out.cost,
                    "equity_port": state.reward_state.equity_port,
                    "equity_bench": state.reward_state.equity_bench,
                }
            )
            for permno, weight in out.weights.items():
                rows_weights.append({"date": d, "permno": int(permno), "weight": float(weight)})
            rows_proj.append(
                {
                    "date": d,
                    "name_clips": out.projection_log.name_clips,
                    "sector_clips": out.projection_log.sector_clips,
                    "clipped_mass_name": out.projection_log.clipped_mass_name,
                    "clipped_mass_sector": out.projection_log.clipped_mass_sector,
                    "cash_weight": out.projection_log.cash_weight,
                    "max_iters_hit": out.projection_log.max_iters_hit,
                }
            )
            for event in out.events:
                rows_events.append(event)
            rebalance_details[d] = out.rebalance_detail

    return BacktestResult(
        strategy_name=strategy_name,
        returns_monthly=pd.DataFrame(rows_returns),
        weights_monthly=pd.DataFrame(rows_weights, columns=["date", "permno", "weight"]),
        projection_log=pd.DataFrame(rows_proj),
        events_log=pd.DataFrame(rows_events, columns=["date", "permno", "event_type", "details_json"]),
        rebalance_detail_by_date=rebalance_details,
    )


def evaluate_suite(
    *,
    model: PortfolioActorCritic,
    simulator: Simulator,
    store: FeatureStore,
    test_start: str,
    test_end: str,
    device: str,
    k_select: int,
    annualization_factor: int = 12,
    alpha_scores: np.ndarray | None = None,
) -> EvaluationOutput:
    snaps = snapshots_in_range(store, test_start, test_end)
    rl = run_model_policy(
        model=model,
        simulator=simulator,
        snapshots=snaps,
        device=device,
        k_select=k_select,
        strategy_name="ppo_policy",
        alpha_scores=alpha_scores,
    )
    out: dict[str, BacktestResult] = {
        "ppo_policy": rl,
        "benchmark_spy": run_benchmark_only(simulator, snaps),
        "equal_weight_eligible": run_baseline_equal_weight(simulator, snaps),
        "momentum_12_1_topk": run_baseline_momentum_topk(simulator, snaps, k=k_select),
        "low_vol_topk": run_baseline_low_vol_topk(simulator, snaps, k=k_select),
        "momentum_plus_vol_filter": run_baseline_mom_vol_filter(simulator, snaps),
    }
    metrics = {
        name: compute_metrics(res.returns_monthly, annualization_factor=annualization_factor)
        for name, res in out.items()
    }
    return EvaluationOutput(strategy_results=out, summary_metrics=metrics)


# Alias kept for backward compatibility and external callers.
evaluate_policy = evaluate_suite


def bootstrap_active_ci(
    active_returns: np.ndarray,
    n_resamples: int = 10_000,
    annualization_factor: int = 12,
) -> dict[str, float]:
    if len(active_returns) == 0:
        return {"active_cagr_lo": 0.0, "active_cagr_hi": 0.0, "ir_lo": 0.0, "ir_hi": 0.0}
    rng = np.random.default_rng(42)
    cagr_vals = []
    ir_vals = []
    n = len(active_returns)
    for _ in range(n_resamples):
        sample = rng.choice(active_returns, size=n, replace=True)
        eq = float(np.prod(1.0 + sample))
        years = n / annualization_factor
        cagr = (eq ** (1.0 / years) - 1.0) if years > 0 else 0.0
        sd = float(np.std(sample, ddof=1)) if n > 1 else 0.0
        ir = float((np.mean(sample) / sd) * np.sqrt(annualization_factor)) if sd > 0 else 0.0
        cagr_vals.append(cagr)
        ir_vals.append(ir)
    return {
        "active_cagr_lo": float(np.percentile(cagr_vals, 2.5)),
        "active_cagr_hi": float(np.percentile(cagr_vals, 97.5)),
        "ir_lo": float(np.percentile(ir_vals, 2.5)),
        "ir_hi": float(np.percentile(ir_vals, 97.5)),
    }


def regime_metrics(
    returns_monthly: pd.DataFrame,
    spy_vol_3m: pd.Series,
    annualization_factor: int = 12,
) -> dict[str, float]:
    if returns_monthly.empty or spy_vol_3m.empty:
        return {
            "high_vol_ir": 0.0,
            "low_vol_ir": 0.0,
            "high_vol_active_cagr": 0.0,
            "low_vol_active_cagr": 0.0,
        }
    q_hi = float(spy_vol_3m.quantile(0.7))
    q_lo = float(spy_vol_3m.quantile(0.3))
    df = returns_monthly.copy()
    df["date"] = pd.to_datetime(df["date"])
    vol_df = pd.DataFrame({"date": pd.to_datetime(spy_vol_3m.index), "spy_vol_3m": spy_vol_3m.values})
    merged = df.merge(vol_df, on="date", how="left")
    high = merged[merged["spy_vol_3m"] >= q_hi]
    low = merged[merged["spy_vol_3m"] <= q_lo]

    def _ir(x: pd.DataFrame) -> float:
        if len(x) <= 1:
            return 0.0
        ar = x["active_ret"].to_numpy(dtype=float)
        sd = float(np.std(ar, ddof=1))
        return float(np.mean(ar) / sd * np.sqrt(annualization_factor)) if sd > 0 else 0.0

    def _active_cagr(x: pd.DataFrame) -> float:
        if x.empty:
            return 0.0
        eq_p = float(np.prod(1.0 + x["port_ret"].to_numpy(dtype=float)))
        eq_b = float(np.prod(1.0 + x["bench_ret"].to_numpy(dtype=float)))
        years = len(x) / annualization_factor
        if years <= 0:
            return 0.0
        c_p = eq_p ** (1.0 / years) - 1.0
        c_b = eq_b ** (1.0 / years) - 1.0
        return float(c_p - c_b)

    return {
        "high_vol_ir": _ir(high),
        "low_vol_ir": _ir(low),
        "high_vol_active_cagr": _active_cagr(high),
        "low_vol_active_cagr": _active_cagr(low),
    }


def regime_metrics_from_bins(
    active_rets: list[float],
    port_rets: list[float],
    bench_rets: list[float],
    regime_bins: list[int],
    annualization_factor: int = 12,
) -> dict[str, float]:
    """Compute per-regime IR using pre-discretised regime_bin labels.

    Avoids needing a raw spy_vol_3m Series during online validation by using
    the regime_bin already embedded in each FeatureSnapshot (0=low-vol,
    1=mid, 2=high-vol).
    """

    def _ir(arr: np.ndarray) -> float:
        if len(arr) <= 1:
            return 0.0
        sd = float(np.std(arr, ddof=1))
        return float(np.mean(arr) / sd * np.sqrt(annualization_factor)) if sd > 0 else 0.0

    high_ar = np.array([r for r, b in zip(active_rets, regime_bins) if b == 2], dtype=float)
    low_ar = np.array([r for r, b in zip(active_rets, regime_bins) if b == 0], dtype=float)
    return {
        "high_vol_ir": _ir(high_ar),
        "low_vol_ir": _ir(low_ar),
    }


def regime_weighted_score(
    overall_ir: float,
    regime_dict: dict[str, float],
    weights: dict[str, float],
) -> float:
    """Compute a weighted model-selection score from overall and per-regime IR.

    Args:
        overall_ir: Aggregate information ratio from the full validation window.
        regime_dict: Dict with at least ``high_vol_ir`` and ``low_vol_ir`` keys.
        weights: Mapping of component name → weight. Expected keys:
            ``overall_ir``, ``high_vol_ir``, ``low_vol_ir``.

    Returns:
        Scalar selection score. Higher is better.
    """
    score = weights.get("overall_ir", 0.5) * overall_ir
    score += weights.get("high_vol_ir", 0.35) * regime_dict.get("high_vol_ir", 0.0)
    score += weights.get("low_vol_ir", 0.15) * regime_dict.get("low_vol_ir", 0.0)
    return float(score)
