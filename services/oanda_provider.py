"""Read-only OANDA v20 market-data adapter."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Optional

import pandas as pd
import requests

from quant.config import TIMEFRAMES
from quant.data import DataUnavailableError, MarketData, normalize_ohlcv

GRANULARITY = {"15m": "M15", "1h": "H1", "4h": "H4", "1d": "D"}
MAX_CANDLES = 5000


class OandaProvider:
    """Fetch XAU/USD candles and current bid/ask spread from OANDA."""

    name = "OANDA"

    def __init__(self, api_key: Optional[str], account_id: Optional[str],
                 environment: str = "practice", timeout: int = 15) -> None:
        self.api_key = api_key.strip() if api_key else None
        self.account_id = account_id.strip() if account_id else None
        self.environment = environment.lower()
        self.timeout = timeout
        hosts = {
            "practice": "https://api-fxpractice.oanda.com/v3",
            "live": "https://api-fxtrade.oanda.com/v3",
        }
        self.base_url = hosts.get(self.environment)

    @property
    def configured(self) -> bool:
        return bool(self.api_key and self.account_id and self.base_url)

    def fetch(self, timeframe: str) -> MarketData:
        if not self.configured:
            raise DataUnavailableError(
                "OANDA credentials or a valid practice/live environment are not configured."
            )
        if timeframe not in GRANULARITY:
            raise ValueError(f"Unsupported OANDA timeframe: {timeframe}")

        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Accept-Datetime-Format": "RFC3339",
        }
        cfg = TIMEFRAMES[timeframe]
        estimated_count = cfg["lookback_days"] * 1440 // cfg["minutes"]
        params = {
            "granularity": GRANULARITY[timeframe],
            "count": min(max(estimated_count, 250), MAX_CANDLES),
            "price": "M",
        }
        response = requests.get(
            f"{self.base_url}/instruments/XAU_USD/candles",
            headers=headers, params=params, timeout=self.timeout,
        )
        response.raise_for_status()
        payload = response.json()
        candles = payload.get("candles")
        if not candles:
            raise DataUnavailableError("OANDA returned no XAU/USD candles.")

        records = []
        timestamps = []
        for candle in candles:
            mid = candle.get("mid")
            if not mid:
                continue
            timestamps.append(candle["time"])
            records.append({
                "open": mid["o"], "high": mid["h"], "low": mid["l"],
                "close": mid["c"], "volume": candle.get("volume", 0),
            })
        if not records:
            raise DataUnavailableError("OANDA returned candles without mid prices.")

        frame = pd.DataFrame(records, index=pd.to_datetime(timestamps, utc=True))
        frame = normalize_ohlcv(frame)
        spread, spread_note = self._fetch_spread(headers)
        return MarketData(
            df=frame, source=self.name, symbol="XAU_USD", timeframe=timeframe,
            fetched_at=datetime.now(timezone.utc), note=spread_note, spread=spread,
        )

    def _fetch_spread(self, headers: dict) -> tuple[Optional[float], str]:
        try:
            response = requests.get(
                f"{self.base_url}/accounts/{self.account_id}/pricing",
                headers=headers, params={"instruments": "XAU_USD"}, timeout=self.timeout,
            )
            response.raise_for_status()
            prices = response.json().get("prices", [])
            if not prices or prices[0].get("status") != "tradeable":
                return None, "OANDA pricing is currently not tradeable."
            price = prices[0]
            bid = max(float(level["price"]) for level in price.get("bids", []))
            ask = min(float(level["price"]) for level in price.get("asks", []))
            spread = ask - bid
            if spread < 0:
                return None, "OANDA returned invalid bid/ask prices."
            return spread, ""
        except (requests.RequestException, KeyError, TypeError, ValueError) as exc:
            return None, f"Current OANDA spread unavailable: {exc}"
