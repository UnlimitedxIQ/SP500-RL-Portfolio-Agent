from __future__ import annotations

from dataclasses import dataclass, field
from math import sqrt

import numpy as np


@dataclass
class RewardState:
    ewma_var: float = 0.0
    equity_port: float = 1.0
    equity_bench: float = 1.0
    peak_equity_port: float = 1.0
    prev_drawdown: float = 0.0


@dataclass
class RewardComponents:
    reward: float
    active_return: float
    tracking_error: float
    drawdown: float
    delta_drawdown: float
    active_component: float
    turnover_penalty: float
    te_penalty: float
    dd_penalty: float
    invest_bonus: float


def compute_reward(
    *,
    state: RewardState,
    port_ret: float,
    bench_ret: float,
    turnover: float,
    ewma_beta: float,
    lambda_tc: float,
    lambda_te: float,
    lambda_dd: float,
    cash_weight: float = 0.0,
    lambda_invest: float = 0.0,
) -> tuple[RewardComponents, RewardState]:
    active = port_ret - bench_ret
    ewma_var = ewma_beta * state.ewma_var + (1.0 - ewma_beta) * (active**2)
    te = sqrt(max(0.0, ewma_var))

    equity_port = state.equity_port * (1.0 + port_ret)
    equity_bench = state.equity_bench * (1.0 + bench_ret)
    peak = max(state.peak_equity_port, equity_port)
    drawdown = 1.0 - (equity_port / peak if peak > 0 else 1.0)
    delta_dd = max(0.0, drawdown - state.prev_drawdown)

    active_component = port_ret - bench_ret
    turn_pen = lambda_tc * turnover
    te_pen = lambda_te * te
    dd_pen = lambda_dd * delta_dd
    invest_bonus = lambda_invest * (1.0 - cash_weight)
    reward = active_component - turn_pen - te_pen - dd_pen + invest_bonus

    new_state = RewardState(
        ewma_var=ewma_var,
        equity_port=equity_port,
        equity_bench=equity_bench,
        peak_equity_port=peak,
        prev_drawdown=drawdown,
    )
    comp = RewardComponents(
        reward=reward,
        active_return=active,
        tracking_error=te,
        drawdown=drawdown,
        delta_drawdown=delta_dd,
        active_component=active_component,
        turnover_penalty=turn_pen,
        te_penalty=te_pen,
        dd_penalty=dd_pen,
        invest_bonus=invest_bonus,
    )
    return comp, new_state


@dataclass
class DifferentialSharpeState:
    """Running state for differential Sharpe ratio reward shaping."""
    A: float = 0.0   # EMA of returns
    B: float = 0.0   # EMA of squared returns
    n: int = 0
    eta: float = 0.01  # adaptation rate


def differential_sharpe_reward(
    state: DifferentialSharpeState,
    ret: float,
) -> tuple[float, DifferentialSharpeState]:
    """Compute differential Sharpe ratio as a dense reward signal.

    Based on Moody & Saffell (2001). Returns the marginal contribution
    of the current return to the overall Sharpe ratio. This provides
    a dense, informative reward signal even from single-period returns.
    """
    eta = state.eta
    A_new = state.A + eta * (ret - state.A)
    B_new = state.B + eta * (ret ** 2 - state.B)

    denom = (B_new - A_new ** 2) ** 1.5
    if abs(denom) < 1e-12 or state.n < 2:
        dsr = ret  # fallback to raw return when insufficient data
    else:
        dsr = (B_new * (ret - 0.5 * A_new) - 0.5 * A_new * (ret ** 2 - B_new)) / denom

    new_state = DifferentialSharpeState(
        A=A_new, B=B_new, n=state.n + 1, eta=eta,
    )
    return float(dsr), new_state


def compute_weekly_dense_rewards(
    monthly_reward: float,
    weekly_port_returns: list[float],
    weekly_bench_returns: list[float],
    dense_weight: float = 0.3,
) -> list[float]:
    """Augment monthly reward with weekly intermediate signals.

    Splits the monthly period into weekly sub-periods and computes
    intermediate reward signals. The final reward for each week is a
    blend of:
      - The weekly active return (dense signal)
      - A fraction of the monthly reward (sparse but accurate)

    Args:
        monthly_reward: the full monthly reward from compute_reward()
        weekly_port_returns: list of weekly portfolio returns within the month
        weekly_bench_returns: list of weekly benchmark returns within the month
        dense_weight: weight for weekly signal vs monthly (0 = pure monthly)

    Returns:
        List of reward signals (one per week). Sum approximates monthly_reward.
    """
    n_weeks = len(weekly_port_returns)
    if n_weeks == 0:
        return [monthly_reward]

    # Monthly reward distributed equally across weeks
    monthly_per_week = monthly_reward * (1.0 - dense_weight) / n_weeks

    rewards: list[float] = []
    for i in range(n_weeks):
        weekly_active = weekly_port_returns[i] - weekly_bench_returns[i]
        dense_signal = dense_weight * weekly_active
        rewards.append(monthly_per_week + dense_signal)

    return rewards
