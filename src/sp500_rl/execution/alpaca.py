from __future__ import annotations

import json
import os
from decimal import Decimal, ROUND_DOWN
from itertools import islice
from typing import Any
from urllib import error, parse, request

from .models import BrokerAccount, Position


class AlpacaAPIError(RuntimeError):
    pass


def _as_float(payload: dict[str, Any], key: str) -> float:
    value = payload.get(key, 0.0)
    if value in (None, ""):
        return 0.0
    return float(value)


def _batched(values: list[str], size: int) -> list[list[str]]:
    batches: list[list[str]] = []
    iterator = iter(values)
    while True:
        batch = list(islice(iterator, size))
        if not batch:
            return batches
        batches.append(batch)


def _format_qty(value: float) -> str:
    quantized = Decimal(str(value)).quantize(Decimal("0.000001"), rounding=ROUND_DOWN)
    normalized = format(quantized.normalize(), "f")
    return normalized if "." in normalized else f"{normalized}.0"


class AlpacaClient:
    def __init__(
        self,
        *,
        api_key: str | None = None,
        api_secret: str | None = None,
        paper: bool = True,
        trading_base_url: str | None = None,
        market_data_base_url: str | None = None,
        timeout_seconds: float = 20.0,
    ) -> None:
        self.api_key = api_key or os.getenv("ALPACA_API_KEY") or os.getenv("APCA_API_KEY_ID")
        self.api_secret = api_secret or os.getenv("ALPACA_API_SECRET") or os.getenv(
            "APCA_API_SECRET_KEY"
        )
        if not self.api_key or not self.api_secret:
            raise RuntimeError("Alpaca credentials are required via ALPACA_API_KEY/ALPACA_API_SECRET")

        default_trading = "https://paper-api.alpaca.markets" if paper else "https://api.alpaca.markets"
        self.trading_base_url = (
            trading_base_url
            or os.getenv("APCA_API_BASE_URL")
            or os.getenv("ALPACA_TRADING_BASE_URL")
            or default_trading
        ).rstrip("/")
        self.market_data_base_url = (
            market_data_base_url or os.getenv("ALPACA_MARKET_DATA_BASE_URL") or "https://data.alpaca.markets"
        ).rstrip("/")
        self.timeout_seconds = timeout_seconds

    def _request_json(
        self,
        method: str,
        url: str,
        *,
        payload: dict[str, Any] | None = None,
        query: dict[str, Any] | None = None,
    ) -> Any:
        full_url = url
        if query:
            encoded = parse.urlencode(query, doseq=True)
            full_url = f"{url}?{encoded}"

        body = None
        headers = {
            "APCA-API-KEY-ID": self.api_key,
            "APCA-API-SECRET-KEY": self.api_secret,
            "Accept": "application/json",
        }
        if payload is not None:
            body = json.dumps(payload).encode("utf-8")
            headers["Content-Type"] = "application/json"

        req = request.Request(full_url, data=body, headers=headers, method=method.upper())
        try:
            with request.urlopen(req, timeout=self.timeout_seconds) as response:
                raw = response.read().decode("utf-8")
        except error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")
            raise AlpacaAPIError(f"{method.upper()} {full_url} failed: {exc.code} {detail}") from exc
        except error.URLError as exc:
            raise AlpacaAPIError(f"{method.upper()} {full_url} failed: {exc.reason}") from exc

        return json.loads(raw) if raw else None

    def get_account(self) -> BrokerAccount:
        payload = self._request_json("GET", f"{self.trading_base_url}/v2/account")
        return BrokerAccount(
            equity=_as_float(payload, "equity"),
            cash=_as_float(payload, "cash"),
            buying_power=_as_float(payload, "buying_power"),
            portfolio_value=_as_float(payload, "portfolio_value"),
            pattern_day_trader=bool(payload.get("pattern_day_trader", False)),
            trading_blocked=bool(payload.get("trading_blocked", False)),
        )

    def get_positions(self) -> dict[str, Position]:
        payload = self._request_json("GET", f"{self.trading_base_url}/v2/positions")
        positions: dict[str, Position] = {}
        for row in payload or []:
            symbol = str(row.get("symbol", "")).upper()
            if not symbol:
                continue
            positions[symbol] = Position(
                symbol=symbol,
                qty=_as_float(row, "qty"),
                market_value=_as_float(row, "market_value"),
                current_price=_as_float(row, "current_price"),
                side=str(row.get("side", "long")).lower(),
            )
        return positions

    def get_latest_quotes(self, symbols: list[str]) -> dict[str, float]:
        clean = sorted({str(symbol).upper().strip() for symbol in symbols if str(symbol).strip()})
        if not clean:
            return {}

        prices: dict[str, float] = {}
        for batch in _batched(clean, 100):
            payload = self._request_json(
                "GET",
                f"{self.market_data_base_url}/v2/stocks/quotes/latest",
                query={"symbols": ",".join(batch)},
            )
            quotes = payload.get("quotes", {}) if isinstance(payload, dict) else {}
            for symbol, quote in quotes.items():
                ask = float(quote.get("ap") or 0.0)
                bid = float(quote.get("bp") or 0.0)
                midpoint = 0.0
                if ask > 0 and bid > 0:
                    midpoint = (ask + bid) / 2.0
                elif ask > 0:
                    midpoint = ask
                elif bid > 0:
                    midpoint = bid
                if midpoint > 0:
                    prices[str(symbol).upper()] = midpoint
        return prices

    def list_open_orders(self) -> list[dict[str, Any]]:
        payload = self._request_json(
            "GET",
            f"{self.trading_base_url}/v2/orders",
            query={"status": "open", "direction": "asc"},
        )
        return list(payload or [])

    def cancel_all_orders(self) -> None:
        self._request_json("DELETE", f"{self.trading_base_url}/v2/orders")

    def submit_market_order(
        self,
        *,
        symbol: str,
        side: str,
        qty: float,
        time_in_force: str = "day",
        client_order_id: str | None = None,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "symbol": symbol.upper(),
            "side": side,
            "type": "market",
            "time_in_force": time_in_force,
            "qty": _format_qty(qty),
        }
        if client_order_id:
            payload["client_order_id"] = client_order_id
        return self._request_json("POST", f"{self.trading_base_url}/v2/orders", payload=payload)
