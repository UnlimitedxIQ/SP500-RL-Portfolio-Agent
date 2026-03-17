from __future__ import annotations

import os


def resolve_trading_mode(live_requested: bool) -> str:
    if not live_requested:
        return "paper"
    if os.getenv("SP500_RL_ALLOW_LIVE", "").strip() != "1":
        raise RuntimeError(
            "Live trading is disabled by default. Set SP500_RL_ALLOW_LIVE=1 "
            "only after paper-trading and small-capital validation."
        )
    return "live"
