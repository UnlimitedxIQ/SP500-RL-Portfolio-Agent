from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

from .calendar import RebalanceDecision, build_monthly_schedule, build_daily_schedule
from .constants import GICS_11, PRD
from .data.schemas import DataBundle


FEATURE_COLUMNS = [
    # Original 8 features
    "pct_ret_1m",
    "pct_ret_3m",
    "pct_ret_6m",
    "pct_ret_12m",
    "pct_vol_3m",
    "pct_vol_6m",
    "pct_ma_ratio_3_12",
    "pct_volume_z_3m",
    # New 5 price/vol features (Priority 2)
    "pct_ret_5d",           # 5-day return (short-term reversal — negative predictor)
    "pct_ratio_52w_high",   # closes[-1] / max(closes[-252:]) — 52-week high proximity
    "pct_beta_63d",         # rolling 63-day beta to SPY benchmark
    "pct_idio_vol_63d",     # std(ret_stock - beta * ret_spy) over 63 days, annualized
    "pct_ret_12_1",         # (1+ret_12m)/(1+ret_1m) - 1 — momentum skip-1-month
    # New 4 alpha features (Priority 3 / Change 3)
    "pct_days_since_earnings",  # days since last 8-K Item 2.02 filing (SEC EDGAR)
    # pct_pead_20d REMOVED — post-earnings 20-day return is a forward return, not a predictor (lookahead bias)
    "pct_rsi_14",               # 14-day Wilder RSI
    "pct_52w_low_ratio",        # close / min(close[-252:]) — 52-week low proximity
    # Fundamental features (v9 — static from Kaggle sp500_companies.csv)
    "pct_log_market_cap",       # cross-sectional percentile rank of log(market_cap)
    "pct_index_weight",         # S&P 500 index weight percentile rank
    "pct_revenue_growth",       # revenue growth percentile rank
    # Dynamic fundamental features (v9 — quarterly from yfinance, forward-filled)
    "pct_dynamic_market_cap",   # time-varying log(price * shares_outstanding)
    "pct_earnings_yield",       # TTM net income / market cap (E/P)
    "pct_profit_margin",        # TTM net income / TTM revenue
    "pct_debt_to_equity",       # total debt / stockholder equity
    # Sentiment proxy (v9 — derived from existing price + earnings data)
    "pct_earnings_surprise",    # abnormal return on/around earnings date
]


@dataclass(frozen=True)
class FeatureSnapshot:
    decision_date: pd.Timestamp
    execution_date: pd.Timestamp
    next_execution_date: pd.Timestamp
    permnos: np.ndarray  # shape (N_ELIGIBLE,), padded with -1
    sectors: np.ndarray  # shape (N_ELIGIBLE,), padded with "Unknown"
    sector_ids: np.ndarray  # shape (N_ELIGIBLE,), padded with -1
    x: np.ndarray  # shape (N_ELIGIBLE, FEATURE_DIM)
    context: np.ndarray  # shape (4) or (7) with regime embedding
    mask: np.ndarray  # shape (N_ELIGIBLE,), bool
    aux_target: np.ndarray    # shape (N_ELIGIBLE,), pct-ranked 1m fwd return
    aux_target_3m: np.ndarray  # shape (N_ELIGIBLE,), pct-ranked 3m fwd return (Priority 5)
    aux_target_vol: np.ndarray  # shape (N_ELIGIBLE,), pct-ranked 1m realized vol (Priority 5)
    seq_x: np.ndarray  # shape (N_ELIGIBLE, seq_len, 5), padded with zeros
    regime_bin: int  # 0 low, 1 mid, 2 high
    eligible_count: int
    detail_df: pd.DataFrame


@dataclass(frozen=True)
class FeatureStore:
    snapshots: list[FeatureSnapshot]
    schedule: list[RebalanceDecision]
    leakage_audit: pd.DataFrame

    def filter_by_range(self, start: str, end: str) -> list[FeatureSnapshot]:
        s = pd.Timestamp(start).normalize()
        e = pd.Timestamp(end).normalize()
        return [x for x in self.snapshots if s <= x.execution_date <= e]


def _pct_rank(series: pd.Series) -> pd.Series:
    ranks = series.rank(method="average")
    n = ranks.notna().sum()
    if n <= 1:
        return pd.Series(np.where(ranks.notna(), 0.5, np.nan), index=series.index)
    return (ranks - 1.0) / (n - 1.0)


def _lookup_quarterly(
    quarterly_entries: list[tuple[pd.Timestamp, dict[str, float]]],
    as_of_date: pd.Timestamp,
) -> dict[str, float]:
    """Find the most recent quarterly values on or before as_of_date (forward-fill).

    If as_of_date is before all quarters, uses the earliest quarter (backward-fill).
    """
    if not quarterly_entries:
        return {}
    # Binary search for most recent entry <= as_of_date
    best = None
    for qdate, vals in quarterly_entries:
        if qdate <= as_of_date:
            best = vals
        else:
            break
    # Backward-fill: if no quarter found, use earliest
    if best is None:
        best = quarterly_entries[0][1]
    return best


def _universe_permnos(membership: pd.DataFrame, date: pd.Timestamp) -> np.ndarray:
    in_universe = membership[
        (membership["start_date"] <= date) & (membership["end_date"] >= date)
    ]["permno"].drop_duplicates()
    return in_universe.to_numpy(dtype=np.int64)


def _build_sector_map(sectors: pd.DataFrame) -> dict[int, str]:
    out: dict[int, str] = {}
    for permno, grp in sectors.groupby("permno", sort=False):
        # If history exists, freeze earliest available label date (PRD 1.2);
        # with canonical schema lacking dates we use first row.
        out[int(permno)] = str(grp.iloc[0]["sector"]) if not grp.empty else "Unknown"
    return out


def _build_price_groups(prices: pd.DataFrame) -> dict[int, pd.DataFrame]:
    out: dict[int, pd.DataFrame] = {}
    for permno, grp in prices.groupby("permno", sort=False):
        g = grp.sort_values("date").copy()
        g["ret_1d"] = g["adj_close"].pct_change()
        out[int(permno)] = g.set_index("date")
    return out


def _feature_row(
    price_df: pd.DataFrame,
    decision_date: pd.Timestamp,
    execution_date: pd.Timestamp,
    next_execution_date: pd.Timestamp,
    sequence_lookback: int,
    spy_rets: pd.Series | None = None,  # daily SPY returns indexed by date
    ticker_earnings_dates: list[pd.Timestamp] | None = None,  # sorted SEC EDGAR 8-K Item 2.02 dates
) -> tuple[dict[str, float], dict[str, pd.Timestamp], np.ndarray, float, float, float] | None:
    hist = price_df.loc[price_df.index <= decision_date]
    if len(hist) < max(253, sequence_lookback + 1):
        return None

    if execution_date not in price_df.index or next_execution_date not in price_df.index:
        return None

    closes = hist["adj_close"].astype(float)
    vols = hist["volume"].astype(float)
    rets = hist["ret_1d"].astype(float)

    if closes.iloc[-1] <= 0:
        return None

    try:
        ret_1m = closes.iloc[-1] / closes.iloc[-22] - 1.0
        ret_3m = closes.iloc[-1] / closes.iloc[-64] - 1.0
        ret_6m = closes.iloc[-1] / closes.iloc[-127] - 1.0
        ret_12m = closes.iloc[-1] / closes.iloc[-253] - 1.0
    except IndexError:
        return None

    vol_3m = rets.iloc[-63:].std(ddof=0)
    vol_6m = rets.iloc[-126:].std(ddof=0)
    ma_3 = closes.iloc[-63:].mean()
    ma_12 = closes.iloc[-252:].mean()
    ma_ratio_3_12 = ma_3 / ma_12 if ma_12 != 0 else np.nan

    vol_window = vols.iloc[-63:]
    vol_std = vol_window.std(ddof=0)
    if vol_std == 0 or np.isnan(vol_std):
        volume_z_3m = 0.0
    else:
        volume_z_3m = (vol_window.iloc[-1] - vol_window.mean()) / vol_std

    dollar_volume = (closes.iloc[-63:] * vols.iloc[-63:]).mean()
    if np.isnan(dollar_volume):
        return None

    # --- New features (Priority 2) ---
    # 5-day return (short-term reversal)
    try:
        ret_5d = closes.iloc[-1] / closes.iloc[-6] - 1.0
    except IndexError:
        ret_5d = np.nan

    # 52-week high proximity
    closes_52w = closes.iloc[-252:]
    max_52w = float(np.nanmax(closes_52w.to_numpy()))
    ratio_52w_high = closes.iloc[-1] / max_52w if max_52w > 0 else np.nan

    # Beta and idiosyncratic volatility (63-day)
    asset_rets_63 = rets.iloc[-63:].fillna(0.0).to_numpy(dtype=np.float64)
    beta_63d = np.nan
    idio_vol_63d = np.nan
    if spy_rets is not None:
        # Align SPY returns to the asset's date index for the last 63 days
        asset_dates_63 = rets.iloc[-63:].index
        spy_aligned = spy_rets.reindex(asset_dates_63).fillna(0.0).to_numpy(dtype=np.float64)
        if len(asset_rets_63) >= 10 and len(spy_aligned) >= 10:
            try:
                cov_xy = np.cov(asset_rets_63, spy_aligned)
                spy_var = cov_xy[1, 1]
                if spy_var > 1e-12:
                    beta_63d = float(cov_xy[0, 1] / spy_var)
                    residuals = asset_rets_63 - beta_63d * spy_aligned
                    idio_vol_63d = float(np.std(residuals, ddof=1) * np.sqrt(252))
            except Exception:
                pass

    # Momentum skip-1-month: (1+ret_12m)/(1+ret_1m) - 1
    ret_12_1 = float((1.0 + ret_12m) / (1.0 + ret_1m) - 1.0) if ret_1m != -1.0 else np.nan

    # --- New alpha features (Change 3) ---
    # days_since_earnings: days since last SEC EDGAR 8-K Item 2.02 filing
    days_since_earnings = np.nan
    last_earnings_date: pd.Timestamp | None = None
    _earnings_audit_date: pd.Timestamp | None = None
    if ticker_earnings_dates is not None and len(ticker_earnings_dates) > 0:
        # Binary-search for last date <= decision_date
        past = [d for d in ticker_earnings_dates if d <= decision_date]
        if past:
            last_earnings_date = past[-1]
            days_since_earnings = float(min((decision_date - last_earnings_date).days, 180))
            _earnings_audit_date = last_earnings_date

    # pead_20d: cumulative return over the 20 trading days after last earnings
    # Only computed if the full 20-day window has closed before decision_date.
    pead_20d = np.nan
    _pead_audit_date: pd.Timestamp | None = None
    if last_earnings_date is not None:
        # Find trading days strictly after last_earnings_date in price_df
        after_earnings = price_df.loc[price_df.index > last_earnings_date]
        if len(after_earnings) >= 20:
            window_end_date = after_earnings.index[19]  # 20th trading day
            if window_end_date < decision_date:
                pead_prices = after_earnings.iloc[:20]["adj_close"].astype(float)
                p0_series = price_df.loc[price_df.index <= last_earnings_date, "adj_close"]
                p0 = float(p0_series.iloc[-1]) if len(p0_series) > 0 else np.nan
                if not np.isnan(p0) and p0 > 0:
                    pead_20d = float(pead_prices.iloc[-1] / p0 - 1.0)
                _pead_audit_date = window_end_date

    # rsi_14: Wilder RSI over last 15 closes (14 price differences)
    rsi_14 = np.nan
    if len(closes) >= 15:
        rsi_closes = closes.iloc[-15:].to_numpy(dtype=np.float64)
        diffs = np.diff(rsi_closes)
        gains = diffs[diffs > 0]
        losses = -diffs[diffs < 0]
        avg_gain = float(np.mean(gains)) if len(gains) > 0 else 0.0
        avg_loss = float(np.mean(losses)) if len(losses) > 0 else 0.0
        if avg_loss == 0.0:
            rsi_14 = 100.0
        elif avg_gain == 0.0:
            rsi_14 = 0.0
        else:
            rs = avg_gain / avg_loss
            rsi_14 = float(100.0 - 100.0 / (1.0 + rs))

    # Earnings surprise proxy: abnormal return in the [-1, +1] trading day window
    # around the most recent earnings date. Measures market reaction to earnings.
    earnings_surprise = np.nan
    if last_earnings_date is not None:
        # Find the earnings date in the price index
        try:
            earn_loc = price_df.index.get_indexer([last_earnings_date], method="nearest")[0]
            if earn_loc >= 1 and earn_loc < len(price_df) - 1:
                p_before = float(price_df.iloc[earn_loc - 1]["adj_close"])
                p_after = float(price_df.iloc[min(earn_loc + 1, len(price_df) - 1)]["adj_close"])
                if p_before > 0:
                    stock_ret = p_after / p_before - 1.0
                    # Subtract market return for the same window
                    if spy_rets is not None:
                        earn_dates = price_df.index[earn_loc - 1 : earn_loc + 2]
                        spy_window = spy_rets.reindex(earn_dates).fillna(0.0)
                        mkt_ret = float((1 + spy_window).prod() - 1.0)
                    else:
                        mkt_ret = 0.0
                    earnings_surprise = stock_ret - mkt_ret
        except Exception:
            pass

    # 52w_low_ratio: close / min(close[-252:])
    ratio_52w_low = np.nan
    closes_52w_arr = closes.iloc[-252:].to_numpy(dtype=np.float64)
    min_52w = float(np.nanmin(closes_52w_arr))
    if min_52w > 0:
        ratio_52w_low = float(closes.iloc[-1] / min_52w)

    exec_price = float(price_df.loc[execution_date, "adj_close"])
    next_exec_price = float(price_df.loc[next_execution_date, "adj_close"])
    if exec_price <= 0 or next_exec_price <= 0:
        return None
    fwd_ret_1m = next_exec_price / exec_price - 1.0

    # --- 3-month forward return (for Priority 5 aux target) ---
    # Use closes 3 months after execution (approx 64 trading days after execution_date)
    fwd_ret_3m = np.nan
    hist_after = price_df.loc[price_df.index > execution_date]
    if len(hist_after) >= 64:
        price_3m = float(hist_after.iloc[63]["adj_close"])
        if price_3m > 0 and exec_price > 0:
            fwd_ret_3m = price_3m / exec_price - 1.0

    # --- Forward realized vol (1m) for Priority 5 aux target ---
    fwd_vol_1m = np.nan
    if len(hist_after) >= 22:
        fwd_rets = hist_after.iloc[:22]["adj_close"].pct_change().dropna()
        if len(fwd_rets) >= 5:
            fwd_vol_1m = float(fwd_rets.std(ddof=1) * np.sqrt(252))

    # --- Sequence window (5 channels, Priority 4) ---
    ret_seq = rets.iloc[-sequence_lookback:].fillna(0.0).to_numpy(dtype=np.float32)
    vol_seq = vols.iloc[-sequence_lookback:].to_numpy(dtype=np.float32)
    vol_std_seq = float(np.std(vol_seq, ddof=0))
    if vol_std_seq == 0:
        vol_seq_z = np.zeros_like(vol_seq, dtype=np.float32)
    else:
        vol_seq_z = ((vol_seq - float(np.mean(vol_seq))) / vol_std_seq).astype(np.float32)

    # Channel 2: excess return (asset_ret - spy_ret)
    if spy_rets is not None:
        seq_dates = rets.iloc[-sequence_lookback:].index
        spy_seq = spy_rets.reindex(seq_dates).fillna(0.0).to_numpy(dtype=np.float32)
        excess_ret_seq = (ret_seq - spy_seq).astype(np.float32)
    else:
        excess_ret_seq = np.zeros_like(ret_seq, dtype=np.float32)

    # Channel 3: close / rolling 63-day high within the sequence window
    # Use closes over the entire lookback window + 63 extra days for the rolling max
    close_seq_raw = hist["adj_close"].astype(float)
    close_seq = close_seq_raw.iloc[-sequence_lookback:].to_numpy(dtype=np.float32)
    close_full = close_seq_raw.iloc[-(sequence_lookback + 62):].to_numpy(dtype=np.float64)
    high_ratio_seq = np.zeros(sequence_lookback, dtype=np.float32)
    for i in range(sequence_lookback):
        # offset into close_full: if close_full has (lookback+62) elements,
        # the first element of ret_seq corresponds to index 62 in close_full.
        offset = len(close_full) - sequence_lookback + i
        window_start = max(0, offset - 62)
        window = close_full[window_start : offset + 1]
        wmax = float(np.nanmax(window)) if len(window) > 0 else 1.0
        high_ratio_seq[i] = float(close_seq[i] / wmax) if wmax > 0 else 1.0

    # Channel 4: 5-day rolling std of returns (vol-of-vol signal)
    vol5_seq = np.zeros(sequence_lookback, dtype=np.float32)
    for i in range(sequence_lookback):
        window = ret_seq[max(0, i - 4) : i + 1]
        vol5_seq[i] = float(np.std(window, ddof=0)) if len(window) > 1 else 0.0

    seq_window = np.stack([ret_seq, vol_seq_z, excess_ret_seq, high_ratio_seq, vol5_seq], axis=1).astype(np.float32)

    out = {
        "ret_1m": float(ret_1m),
        "ret_3m": float(ret_3m),
        "ret_6m": float(ret_6m),
        "ret_12m": float(ret_12m),
        "vol_3m": float(vol_3m),
        "vol_6m": float(vol_6m),
        "ma_ratio_3_12": float(ma_ratio_3_12),
        "volume_z_3m": float(volume_z_3m),
        "ret_5d": float(ret_5d),
        "ratio_52w_high": float(ratio_52w_high),
        "beta_63d": float(beta_63d),
        "idio_vol_63d": float(idio_vol_63d),
        "ret_12_1": float(ret_12_1),
        "liquidity_proxy_63d": float(dollar_volume),
        # Change 3 features — NaN if earnings dates unavailable (graceful degradation)
        "days_since_earnings": float(days_since_earnings),
        "pead_20d": float(pead_20d),
        "rsi_14": float(rsi_14),
        "52w_low_ratio": float(ratio_52w_low),
        # Sentiment proxy
        "earnings_surprise": float(earnings_surprise) if not np.isnan(earnings_surprise) else np.nan,
    }

    # Drop rows with NaN in non-beta/idio features (beta/idio allowed to be NaN if no SPY)
    core_keys = ["ret_1m", "ret_3m", "ret_6m", "ret_12m", "vol_3m", "vol_6m",
                 "ma_ratio_3_12", "volume_z_3m", "ret_5d", "ratio_52w_high", "ret_12_1"]
    if any(np.isnan(out[k]) for k in core_keys):
        return None

    # If beta/idio are NaN (no spy data), fill with 0.5 (neutral after pct_rank)
    if np.isnan(out["beta_63d"]):
        out["beta_63d"] = 0.0
    if np.isnan(out["idio_vol_63d"]):
        out["idio_vol_63d"] = 0.0

    max_used = pd.Timestamp(hist.index.max()).normalize()
    audit = {
        "ret_1m": max_used,
        "ret_3m": max_used,
        "ret_6m": max_used,
        "ret_12m": max_used,
        "vol_3m": max_used,
        "vol_6m": max_used,
        "ma_ratio_3_12": max_used,
        "volume_z_3m": max_used,
        "ret_5d": max_used,
        "ratio_52w_high": max_used,
        "beta_63d": max_used,
        "idio_vol_63d": max_used,
        "ret_12_1": max_used,
        # rsi_14 and 52w_low_ratio are pure OHLCV lookback — same max date
        "rsi_14": max_used,
        "52w_low_ratio": max_used,
    }
    # Earnings features: audit date is the SEC filing date used (must be <= decision_date)
    if _earnings_audit_date is not None:
        audit["days_since_earnings"] = pd.Timestamp(_earnings_audit_date).normalize()
    if _pead_audit_date is not None:
        audit["pead_20d"] = pd.Timestamp(_pead_audit_date).normalize()

    return out, audit, seq_window, float(fwd_ret_1m), float(fwd_ret_3m) if not np.isnan(fwd_ret_3m) else float("nan"), float(fwd_vol_1m) if not np.isnan(fwd_vol_1m) else float("nan")


def _benchmark_context(
    benchmark: pd.DataFrame,
    decision_date: pd.Timestamp,
    breadth_3m: float,
    use_regime_embedding: bool,
    macro_indexed: pd.DataFrame | None = None,
    use_macro_features: bool = False,
) -> tuple[np.ndarray, dict[str, pd.Timestamp], int] | None:
    hist = benchmark[benchmark["date"] <= decision_date].copy()
    if len(hist) < 64:
        return None
    hist = hist.sort_values("date")
    closes = hist["spy_adj_close"].astype(float)
    ret_1m = closes.iloc[-1] / closes.iloc[-22] - 1.0
    ret_3m = closes.iloc[-1] / closes.iloc[-64] - 1.0
    vol_3m = closes.pct_change().iloc[-63:].std(ddof=0)
    vol_hist = closes.pct_change().rolling(63).std(ddof=0).dropna()
    if vol_hist.empty:
        return None
    q1 = float(vol_hist.quantile(1.0 / 3.0))
    q2 = float(vol_hist.quantile(2.0 / 3.0))
    if vol_3m <= q1:
        regime_bin = 0
        regime_onehot = [1.0, 0.0, 0.0]
    elif vol_3m <= q2:
        regime_bin = 1
        regime_onehot = [0.0, 1.0, 0.0]
    else:
        regime_bin = 2
        regime_onehot = [0.0, 0.0, 1.0]

    context_list: list[float] = [ret_1m, ret_3m, vol_3m, breadth_3m]
    # Macro features: VIX z-score, 10y yield, yield spread, spread change
    if use_macro_features and macro_indexed is not None:
        # Find the most recent macro row on or before decision_date
        macro_before = macro_indexed.loc[macro_indexed.index <= decision_date]
        if not macro_before.empty:
            mrow = macro_before.iloc[-1]
            context_list.append(float(mrow.get("vix_z", 0.0)))
            context_list.append(float(mrow.get("yield_10y", 0.0)))
            context_list.append(float(mrow.get("yield_spread", 0.0)))
            context_list.append(float(mrow.get("yield_spread_chg_3m", 0.0)))
        else:
            context_list.extend([0.0, 0.0, 0.0, 0.0])
    if use_regime_embedding:
        context_list.extend(regime_onehot)
    context = np.array(context_list, dtype=np.float32)
    # Replace NaN with 0 (macro values already filled, but safety net)
    np.nan_to_num(context, nan=0.0, copy=False)
    if np.isnan(context).any():
        return None
    max_used = pd.Timestamp(hist["date"].max()).normalize()
    audit = {
        "spy_ret_1m": max_used,
        "spy_ret_3m": max_used,
        "spy_vol_3m": max_used,
        "breadth_3m": decision_date,
    }
    return context, audit, regime_bin


def _pad_snapshot(
    rows: pd.DataFrame,
    sector_to_id: dict[str, int],
    seq_len: int,
    n_eligible: int,
    seq_feat_dim: int = 5,
    feature_columns: list[str] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    n = len(rows)
    feat_dim = len(feature_columns) if feature_columns is not None else PRD.FEATURE_DIM
    x = np.zeros((n_eligible, feat_dim), dtype=np.float32)
    mask = np.zeros((n_eligible,), dtype=bool)
    permnos = np.full((n_eligible,), -1, dtype=np.int64)
    sectors = np.full((n_eligible,), "Unknown", dtype=object)
    sector_ids = np.full((n_eligible,), -1, dtype=np.int64)
    aux_target = np.full((n_eligible,), np.nan, dtype=np.float32)
    aux_target_3m = np.full((n_eligible,), np.nan, dtype=np.float32)
    aux_target_vol = np.full((n_eligible,), np.nan, dtype=np.float32)
    seq_x = np.zeros((n_eligible, seq_len, seq_feat_dim), dtype=np.float32)

    if n > 0:
        use = min(n, n_eligible)
        cols = feature_columns if feature_columns is not None else FEATURE_COLUMNS
        raw_features = rows[cols].to_numpy(dtype=np.float32)[:use, :]
        np.nan_to_num(raw_features, nan=0.5, copy=False)
        x[:use, :] = raw_features
        mask[:use] = True
        permnos[:use] = rows["permno"].to_numpy(dtype=np.int64)[:use]
        sectors[:use] = rows["sector"].astype(str).to_numpy()[:use]
        sector_ids[:use] = np.array(
            [sector_to_id.get(str(s), sector_to_id["Unknown"]) for s in sectors[:use]], dtype=np.int64
        )
        aux_target[:use] = rows["aux_target_pct"].to_numpy(dtype=np.float32)[:use]
        if "aux_target_3m_pct" in rows.columns:
            aux_target_3m[:use] = rows["aux_target_3m_pct"].to_numpy(dtype=np.float32)[:use]
        if "aux_target_vol_pct" in rows.columns:
            aux_target_vol[:use] = rows["aux_target_vol_pct"].to_numpy(dtype=np.float32)[:use]
        seq_rows = rows["seq_window"].to_list()[:use]
        for idx, arr in enumerate(seq_rows):
            arr_np = np.asarray(arr, dtype=np.float32)
            # Handle both old 2-channel and new 5-channel seq windows
            channels = min(arr_np.shape[1], seq_feat_dim)
            seq_x[idx, :, :channels] = arr_np[:, :channels]
    return x, mask, permnos, sectors, sector_ids, aux_target, aux_target_3m, aux_target_vol, seq_x


def build_feature_store(
    data: DataBundle,
    n_eligible: int = PRD.N_ELIGIBLE,
    *,
    use_regime_embedding: bool = True,
    use_macro_features: bool = False,
    sequence_lookback: int = 63,
    rebalance_freq: str = "monthly",
    feature_refresh_freq: str = "weekly",
) -> FeatureStore:
    prices = data.prices.sort_values(["permno", "date"]).copy()
    benchmark = data.benchmark.sort_values("date").copy()
    membership = data.membership.copy()

    trading_dates = benchmark["date"]
    if rebalance_freq == "daily":
        schedule = build_daily_schedule(
            trading_dates,
            feature_refresh_freq=feature_refresh_freq,
        )
    else:
        schedule = build_monthly_schedule(trading_dates)

    sector_map = _build_sector_map(data.sectors)
    sector_to_id = {s: i for i, s in enumerate(GICS_11)}
    price_groups = _build_price_groups(prices)

    # Precompute SPY daily returns for beta/idio_vol features
    benchmark_indexed = benchmark.set_index("date").sort_index()
    spy_rets: pd.Series | None = None
    if "spy_adj_close" in benchmark_indexed.columns:
        spy_rets = benchmark_indexed["spy_adj_close"].pct_change().rename("spy_ret")

    # Load SEC EDGAR earnings dates (graceful degradation if file absent)
    # We need the permno→ticker mapping to look up earnings dates by ticker.
    permno_to_ticker: dict[int, str] = {}
    # 1. Try data/permno_ticker.parquet (written by kaggle_pull or standalone script)
    _perm_ticker_paths = [
        Path("data/permno_ticker.parquet"),
        Path(getattr(data, "data_dir", "data")) / "permno_ticker.parquet",
    ]
    for _pt_path in _perm_ticker_paths:
        if _pt_path.exists():
            try:
                _pt = pd.read_parquet(_pt_path)
                permno_to_ticker = dict(zip(_pt["permno"].astype(int), _pt["ticker"].astype(str)))
                break
            except Exception:
                pass
    # 2. Fallback: ticker column in membership or sectors tables
    if not permno_to_ticker:
        if "ticker" in data.membership.columns:
            mem_tk = data.membership[["permno", "ticker"]].drop_duplicates("permno")
            permno_to_ticker = dict(zip(mem_tk["permno"].astype(int), mem_tk["ticker"].astype(str)))
        elif "ticker" in data.sectors.columns:
            sec_tk = data.sectors[["permno", "ticker"]].drop_duplicates("permno")
            permno_to_ticker = dict(zip(sec_tk["permno"].astype(int), sec_tk["ticker"].astype(str)))

    # earnings_dict: ticker (upper) → sorted list of pd.Timestamp filing dates
    earnings_dict: dict[str, list[pd.Timestamp]] = {}
    _edgar_path = Path(getattr(data, "data_dir", "data")) / "edgar" / "earnings_dates.parquet"
    if not _edgar_path.exists():
        # Also try relative to CWD
        _edgar_path = Path("data/edgar/earnings_dates.parquet")
    if _edgar_path.exists():
        try:
            _ed = pd.read_parquet(_edgar_path)
            for ticker, grp in _ed.groupby("ticker"):
                dates = sorted(grp["date"].dropna().tolist())
                earnings_dict[str(ticker).upper()] = dates
        except Exception:
            pass  # graceful degradation — earnings features will be NaN

    # Fundamentals lookup: permno → {log_market_cap, index_weight, revenue_growth}
    fundamentals_map: dict[int, dict[str, float]] = {}
    if data.fundamentals is not None:
        for _, frow in data.fundamentals.iterrows():
            pno = int(frow["permno"])
            fundamentals_map[pno] = {
                "log_market_cap": float(frow.get("log_market_cap", np.nan)),
                "index_weight": float(frow.get("index_weight", np.nan)),
                "revenue_growth": float(frow.get("revenue_growth", np.nan)),
            }

    # Quarterly fundamentals lookup: (permno, date) → {earnings_yield, profit_margin, ...}
    # Build a dict of permno → sorted list of (quarter_date, values_dict)
    quarterly_map: dict[int, list[tuple[pd.Timestamp, dict[str, float]]]] = {}
    if data.fundamentals_quarterly is not None and not data.fundamentals_quarterly.empty:
        qdf = data.fundamentals_quarterly.sort_values(["permno", "quarter_date"])
        for permno, grp in qdf.groupby("permno"):
            entries = []
            grp_sorted = grp.reset_index(drop=True)
            for idx, qrow in grp_sorted.iterrows():
                def safe_float(val):
                    if pd.isna(val):
                        return np.nan
                    return float(val)

                # Compute TTM (trailing twelve months) net income from last 4 quarters
                ttm_ni = np.nan
                if idx >= 3:
                    # Use last 4 quarters including current
                    last_4_ni = grp_sorted.iloc[idx-3:idx+1]["net_income"].values
                    if not all(pd.isna(last_4_ni)):
                        ttm_ni = float(np.nansum(last_4_ni))

                # Compute profit margin: net_income / revenue
                profit_margin = np.nan
                revenue = safe_float(qrow.get("revenue", np.nan))
                ni = safe_float(qrow.get("net_income", np.nan))
                if not np.isnan(ni) and not np.isnan(revenue) and revenue != 0:
                    profit_margin = ni / revenue

                # Compute debt to equity: total_liabilities / book_equity
                debt_to_equity = np.nan
                total_liab = safe_float(qrow.get("total_liabilities", np.nan))
                book_eq = safe_float(qrow.get("book_equity", np.nan))
                if not np.isnan(total_liab) and not np.isnan(book_eq) and book_eq != 0:
                    debt_to_equity = total_liab / book_eq

                entries.append((
                    pd.Timestamp(qrow["quarter_date"]),
                    {
                        "shares_outstanding": safe_float(qrow.get("shares_outstanding", np.nan)),
                        "ttm_net_income": ttm_ni,
                        "profit_margin": profit_margin,
                        "debt_to_equity": debt_to_equity,
                    },
                ))
            quarterly_map[int(permno)] = entries

    # Macro lookup: date → {vix_z, yield_10y, yield_spread, yield_spread_chg_3m}
    macro_indexed: pd.DataFrame | None = None
    if data.macro is not None and not data.macro.empty:
        macro_indexed = data.macro.set_index("date").sort_index()

    snapshots: list[FeatureSnapshot] = []
    leakage_rows: list[dict[str, object]] = []
    last_snapshot: FeatureSnapshot | None = None
    for decision in schedule:
        # On non-refresh days with a cached snapshot, clone it with updated dates only
        if not decision.feature_refresh and last_snapshot is not None:
            cloned = FeatureSnapshot(
                decision_date=decision.decision_date,
                execution_date=decision.execution_date,
                next_execution_date=decision.next_execution_date,
                permnos=last_snapshot.permnos,
                sectors=last_snapshot.sectors,
                sector_ids=last_snapshot.sector_ids,
                x=last_snapshot.x.copy(),
                context=last_snapshot.context.copy(),
                mask=last_snapshot.mask,
                aux_target=last_snapshot.aux_target,
                aux_target_3m=last_snapshot.aux_target_3m,
                aux_target_vol=last_snapshot.aux_target_vol,
                seq_x=last_snapshot.seq_x,
                regime_bin=last_snapshot.regime_bin,
                eligible_count=last_snapshot.eligible_count,
                detail_df=last_snapshot.detail_df,
            )
            snapshots.append(cloned)
            continue

        # === Full feature computation ===
        universe = _universe_permnos(membership, decision.decision_date)
        rows: list[dict[str, float | int | str]] = []
        max_dates: dict[str, pd.Timestamp] = {}
        for permno in universe:
            p = price_groups.get(int(permno))
            if p is None:
                continue
            ticker = permno_to_ticker.get(int(permno), "").upper()
            ticker_earnings_dates = earnings_dict.get(ticker, None) if ticker else None
            feature_out = _feature_row(
                price_df=p,
                decision_date=decision.decision_date,
                execution_date=decision.execution_date,
                next_execution_date=decision.next_execution_date,
                sequence_lookback=sequence_lookback,
                spy_rets=spy_rets,
                ticker_earnings_dates=ticker_earnings_dates,
            )
            if feature_out is None:
                continue
            feats, audit, seq_window, fwd_ret_1m, fwd_ret_3m, fwd_vol_1m = feature_out
            row: dict[str, float | int | str] = {"permno": int(permno), "sector": sector_map.get(int(permno), "Unknown")}
            row.update(feats)
            # Merge static fundamentals (market cap, index weight, revenue growth)
            fund = fundamentals_map.get(int(permno), {})
            row["log_market_cap"] = fund.get("log_market_cap", np.nan)
            row["index_weight"] = fund.get("index_weight", np.nan)
            row["revenue_growth"] = fund.get("revenue_growth", np.nan)
            # Merge dynamic quarterly fundamentals (forward-filled)
            q_entries = quarterly_map.get(int(permno), [])
            q_vals = _lookup_quarterly(q_entries, decision.decision_date)
            shares = q_vals.get("shares_outstanding", np.nan)
            current_price = float(feats.get("ret_1m", 0.0))  # not actual price
            # Dynamic market cap: use last close price × shares outstanding
            p = price_groups.get(int(permno))
            if p is not None and not np.isnan(shares) and shares > 0:
                last_close = float(p.loc[p.index <= decision.decision_date, "adj_close"].iloc[-1])
                row["dynamic_market_cap"] = np.log1p(max(last_close * shares, 0))
            else:
                row["dynamic_market_cap"] = fund.get("log_market_cap", np.nan)  # fallback to static
            # Earnings yield: TTM net income / market cap
            ttm_ni = q_vals.get("ttm_net_income", np.nan)
            if not np.isnan(ttm_ni) and not np.isnan(shares) and shares > 0 and p is not None:
                last_close = float(p.loc[p.index <= decision.decision_date, "adj_close"].iloc[-1])
                mkt_cap = last_close * shares
                row["earnings_yield"] = ttm_ni / mkt_cap if mkt_cap > 0 else np.nan
            else:
                row["earnings_yield"] = np.nan
            row["profit_margin"] = q_vals.get("profit_margin", np.nan)
            row["debt_to_equity"] = q_vals.get("debt_to_equity", np.nan)
            row["fwd_ret_1m"] = float(fwd_ret_1m)
            row["fwd_ret_3m"] = float(fwd_ret_3m)
            row["fwd_vol_1m"] = float(fwd_vol_1m)
            row["seq_window"] = seq_window
            rows.append(row)
            for key, d in audit.items():
                max_dates[key] = max(max_dates.get(key, pd.Timestamp.min), d)

        if not rows:
            continue
        df = pd.DataFrame(rows)
        df = df.sort_values("liquidity_proxy_63d", ascending=False).reset_index(drop=True)
        df = df.iloc[:n_eligible].copy()
        if df.empty:
            continue

        # Cross-sectional percentile normalization.
        base_features = [
            "ret_1m",
            "ret_3m",
            "ret_6m",
            "ret_12m",
            "vol_3m",
            "vol_6m",
            "ma_ratio_3_12",
            "volume_z_3m",
            "ret_5d",
            "ratio_52w_high",
            "beta_63d",
            "idio_vol_63d",
            "ret_12_1",
            # Change 3 features (pead_20d removed — lookahead bias)
            "days_since_earnings",
            "rsi_14",
            "52w_low_ratio",
            # Fundamental features (v9)
            "log_market_cap",
            "index_weight",
            "revenue_growth",
            # Dynamic fundamental features (v9)
            "dynamic_market_cap",
            "earnings_yield",
            "profit_margin",
            "debt_to_equity",
            # Sentiment proxy (v9)
            "earnings_surprise",
        ]
        for f in base_features:
            df[f"pct_{f}"] = _pct_rank(df[f]).astype(float)

        df["aux_target_pct"] = _pct_rank(df["fwd_ret_1m"]).astype(float)

        # 3-month return aux target (Priority 5) — rank only valid (non-NaN) values
        if df["fwd_ret_3m"].notna().sum() > 1:
            df["aux_target_3m_pct"] = _pct_rank(df["fwd_ret_3m"]).astype(float)
        else:
            df["aux_target_3m_pct"] = np.nan

        # Realized vol aux target (Priority 5) — lower vol gets higher rank (inverted)
        if df["fwd_vol_1m"].notna().sum() > 1:
            df["aux_target_vol_pct"] = _pct_rank(-df["fwd_vol_1m"]).astype(float)
        else:
            df["aux_target_vol_pct"] = np.nan

        breadth_3m = float((df["ret_3m"] > 0).mean())
        context_out = _benchmark_context(
            benchmark,
            decision.decision_date,
            breadth_3m,
            use_regime_embedding=use_regime_embedding,
            macro_indexed=macro_indexed,
            use_macro_features=use_macro_features,
        )
        if context_out is None:
            continue
        context, ctx_audit, regime_bin = context_out
        for key, d in ctx_audit.items():
            max_dates[key] = max(max_dates.get(key, pd.Timestamp.min), d)

        for feature_name, max_used in max_dates.items():
            pass_flag = pd.Timestamp(max_used).normalize() <= decision.decision_date
            leakage_rows.append(
                {
                    "decision_date": str(decision.decision_date.date()),
                    "feature_name": feature_name,
                    "max_date_used": str(pd.Timestamp(max_used).date()),
                    "passes_guard": bool(pass_flag),
                }
            )
            if not pass_flag:
                raise ValueError(
                    f"Leakage sentinel failed for {feature_name} at {decision.decision_date.date()}: "
                    f"max_date_used={pd.Timestamp(max_used).date()}"
                )

        x, mask, permnos, sectors, sector_ids, aux_target, aux_target_3m, aux_target_vol, seq_x = _pad_snapshot(
            df, sector_to_id, sequence_lookback, n_eligible, seq_feat_dim=PRD.SEQUENCE_FEAT_DIM
        )
        snapshots.append(
            FeatureSnapshot(
                decision_date=decision.decision_date,
                execution_date=decision.execution_date,
                next_execution_date=decision.next_execution_date,
                permnos=permnos,
                sectors=sectors,
                sector_ids=sector_ids,
                x=x,
                context=context.astype(np.float32),
                mask=mask,
                aux_target=aux_target,
                aux_target_3m=aux_target_3m,
                aux_target_vol=aux_target_vol,
                seq_x=seq_x,
                regime_bin=regime_bin,
                eligible_count=int(mask.sum()),
                detail_df=df,
            )
        )
        last_snapshot = snapshots[-1]
    leakage_audit = pd.DataFrame(
        leakage_rows, columns=["decision_date", "feature_name", "max_date_used", "passes_guard"]
    )
    return FeatureStore(snapshots=snapshots, schedule=schedule, leakage_audit=leakage_audit)


def assert_no_lookahead(snapshot: FeatureSnapshot, source_dates: Iterable[pd.Timestamp]) -> bool:
    max_date = pd.Timestamp(max(source_dates)).normalize()
    return max_date <= snapshot.decision_date
