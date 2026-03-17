from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np


@dataclass
class ProjectionLog:
    name_clips: int
    sector_clips: int
    clipped_mass_name: float
    clipped_mass_sector: float
    cash_weight: float
    max_iters_hit: int


@dataclass
class ProjectionResult:
    weights: np.ndarray
    cash_weight: float
    log: ProjectionLog


def _redistribute(
    weights: np.ndarray,
    amount: float,
    receiver_mask: np.ndarray,
    name_cap: float,
    tol: float,
) -> float:
    if amount <= tol:
        return 0.0

    remaining = float(amount)
    for _ in range(10):
        receivers = receiver_mask & (weights < name_cap - tol)
        idx = np.where(receivers)[0]
        if len(idx) == 0:
            break
        room = np.maximum(0.0, name_cap - weights[idx])
        total_room = float(room.sum())
        if total_room <= tol:
            break
        give = min(remaining, total_room)
        alloc = (room / total_room) * give
        weights[idx] += alloc
        remaining -= float(alloc.sum())
        if remaining <= tol:
            break
    return remaining


def project_weights(
    raw_weights: np.ndarray,
    sectors: Iterable[str],
    *,
    name_cap: float,
    sector_cap: float,
    budget_cap: float = 1.0,
    max_iters: int = 50,
    tol: float = 1e-10,
) -> ProjectionResult:
    """
    PRD loop order:
    1) non-negativity, normalize if sum > 1
    2) name-cap water-filling
    3) sector-cap scaling
    4) redistribute removed mass
    5) repeat 2-4
    """
    w = np.asarray(raw_weights, dtype=np.float64).copy()
    sec = np.asarray(list(sectors), dtype=object)

    # Step 1
    w = np.maximum(w, 0.0)
    s = float(w.sum())
    if s > budget_cap + tol:
        w *= budget_cap / s

    name_clips = 0
    sector_clips = 0
    clipped_mass_name = 0.0
    clipped_mass_sector = 0.0
    max_iters_hit = 0

    unique_sectors = np.unique(sec)
    for it in range(max_iters):
        prev = w.copy()

        # Step 2: name-cap water-filling.
        over_name = w > name_cap + tol
        removed_name = 0.0
        if np.any(over_name):
            name_clips += int(np.sum(over_name))
            before = float(w.sum())
            w[over_name] = name_cap
            removed_name = before - float(w.sum())
            clipped_mass_name += removed_name

        # Step 3: sector-cap scaling.
        violating_sectors: set[str] = set()
        removed_sector = 0.0
        for sct in unique_sectors:
            idx = np.where(sec == sct)[0]
            sec_sum = float(w[idx].sum())
            if sec_sum > sector_cap + tol:
                violating_sectors.add(str(sct))
                scale = sector_cap / sec_sum
                before = float(w[idx].sum())
                w[idx] *= scale
                removed = before - float(w[idx].sum())
                removed_sector += removed
                clipped_mass_sector += removed
                sector_clips += 1

        # Step 4: redistribute removed mass.
        if removed_name > tol:
            receiver_name = w < name_cap - tol
            _ = _redistribute(w, removed_name, receiver_name, name_cap, tol)
        if removed_sector > tol:
            receiver_sector = np.array(
                [(s not in violating_sectors) for s in sec], dtype=bool
            ) & (w < name_cap - tol)
            _ = _redistribute(w, removed_sector, receiver_sector, name_cap, tol)

        # Keep budget <= 1.
        total = float(w.sum())
        if total > budget_cap + tol:
            w *= budget_cap / total

        if float(np.max(np.abs(w - prev))) <= tol:
            break
    else:
        max_iters_hit = 1

    w = np.maximum(w, 0.0)
    total = float(w.sum())
    if total > budget_cap + tol:
        w *= budget_cap / total
        total = float(w.sum())
    cash = max(0.0, budget_cap - total)

    return ProjectionResult(
        weights=w.astype(np.float64),
        cash_weight=float(cash),
        log=ProjectionLog(
            name_clips=name_clips,
            sector_clips=sector_clips,
            clipped_mass_name=float(clipped_mass_name),
            clipped_mass_sector=float(clipped_mass_sector),
            cash_weight=float(cash),
            max_iters_hit=max_iters_hit,
        ),
    )
