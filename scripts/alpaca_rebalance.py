from __future__ import annotations

import argparse
import sys
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from sp500_rl.execution import (  # noqa: E402
    AlpacaClient,
    build_trade_intents,
    intents_to_frame,
    load_target_weights_csv,
    normalize_long_only_weights,
    resolve_trading_mode,
    validate_turnover,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Preview or submit Alpaca rebalances from target weights")
    parser.add_argument("--weights-csv", required=True, help="CSV with symbol,target_weight")
    parser.add_argument("--submit", action="store_true", help="Actually submit orders")
    parser.add_argument("--live", action="store_true", help="Use live endpoint (blocked by default)")
    parser.add_argument("--cancel-open-orders", action="store_true", help="Cancel open orders before submit")
    parser.add_argument("--gross-cap", type=float, default=1.0, help="Max gross exposure for targets")
    parser.add_argument("--max-name-weight", type=float, default=0.05, help="Max single-name weight")
    parser.add_argument("--max-turnover", type=float, default=0.25, help="Max notional turnover per rebalance")
    parser.add_argument(
        "--min-order-notional",
        type=float,
        default=100.0,
        help="Skip orders smaller than this notional amount",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    mode = resolve_trading_mode(args.live)
    client = AlpacaClient(paper=(mode == "paper"))
    account = client.get_account()
    if account.trading_blocked:
        raise RuntimeError("broker account is currently trading_blocked")

    targets = load_target_weights_csv(args.weights_csv)
    targets = normalize_long_only_weights(
        targets,
        gross_cap=args.gross_cap,
        max_name_weight=args.max_name_weight,
    )
    positions = client.get_positions()
    symbols = sorted({item.symbol for item in targets} | set(positions))
    latest_prices = client.get_latest_quotes(symbols)
    intents = build_trade_intents(
        account_equity=account.equity,
        targets=targets,
        current_positions=positions,
        latest_prices=latest_prices,
        min_order_notional=args.min_order_notional,
    )
    validate_turnover(intents, account_equity=account.equity, max_turnover=args.max_turnover)

    preview = intents_to_frame(intents)
    print(f"mode={mode} equity={account.equity:.2f} buying_power={account.buying_power:.2f}")
    if preview.empty:
        print("No orders required after thresholds and constraints.")
        return
    print(preview.to_string(index=False))

    if not args.submit:
        print("Preview only. Re-run with --submit to place orders.")
        return

    if args.cancel_open_orders:
        client.cancel_all_orders()
        print("Canceled all open orders before rebalance.")

    stamp = datetime.now(UTC).strftime("%Y%m%d%H%M%S")
    for idx, item in enumerate(intents, start=1):
        response = client.submit_market_order(
            symbol=item.symbol,
            side=item.side,
            qty=item.qty_estimate,
            client_order_id=f"sp500rl-{mode}-{stamp}-{idx}",
        )
        print(
            f"submitted {item.side} {item.symbol} qty={item.qty_estimate:.6f} "
            f"order_id={response.get('id', 'unknown')}"
        )


if __name__ == "__main__":
    main()
