"""Provider-independent data facade with an OANDA-first fallback chain."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Protocol

from quant.config import TIMEFRAMES, DataSettings, get_secret
from quant.data import (
    AlphaVantageSource,
    DataUnavailableError,
    DemoDataSource,
    MarketData,
    YahooFinanceSource,
)
from quant.logger import get_logger
from services.oanda_provider import OandaProvider

log = get_logger("providers")


class DataProvider(Protocol):
    """Interface consumed by the application analysis layer."""

    def get(self, timeframe: str) -> MarketData: ...


class MarketDataProvider:
    """Resolve XAU/USD data without leaking provider details into business logic."""

    MIN_BARS = 250
    DEMO_SPREAD = 0.30

    def __init__(self, settings: DataSettings) -> None:
        self.settings = settings
        self.oanda = OandaProvider(
            get_secret("OANDA_API_KEY"), get_secret("OANDA_ACCOUNT_ID"),
            settings.oanda_environment,
        )
        self.alpha = AlphaVantageSource(get_secret("ALPHA_VANTAGE_API_KEY"))
        self.yahoo = YahooFinanceSource()
        self.demo = DemoDataSource()

    def get(self, timeframe: str) -> MarketData:
        if timeframe not in TIMEFRAMES:
            raise ValueError(f"Unknown timeframe: {timeframe}")
        if self.settings.demo_mode:
            return MarketData(
                df=self.demo.fetch(timeframe), source=self.demo.name, symbol="DEMO",
                timeframe=timeframe, fetched_at=datetime.now(timezone.utc), is_demo=True,
                note="Synthetic prices and spread - for testing only.",
                spread=self.DEMO_SPREAD,
            )

        errors: list[str] = []
        sources = []
        if self.oanda.configured:
            sources.append(("OANDA", lambda: self.oanda.fetch(timeframe)))
        else:
            errors.append("OANDA: credentials not configured")
        if self.settings.use_alpha_vantage_fallback:
            sources.append(("Alpha Vantage", lambda: self._alpha_data(timeframe)))
        sources.extend(
            (f"Yahoo {symbol}", lambda symbol=symbol: self._yahoo_data(symbol, timeframe))
            for symbol in self._yahoo_symbols()
        )

        for label, fetch in sources:
            try:
                market_data = fetch()
                if len(market_data.df) < self.MIN_BARS:
                    errors.append(f"{label}: only {len(market_data.df)} bars")
                    continue
                return market_data
            except Exception as exc:
                log.warning("%s data request failed: %s", label, exc)
                errors.append(f"{label}: {exc}")

        raise DataUnavailableError(" | ".join(errors) or "No data source is available.")

    def _alpha_data(self, timeframe: str) -> MarketData:
        frame = self.alpha.fetch(timeframe)
        return MarketData(
            df=frame, source=self.alpha.name, symbol="XAU/USD", timeframe=timeframe,
            fetched_at=datetime.now(timezone.utc),
            note="Spot FX data from Alpha Vantage; spread is unavailable.",
        )

    def _yahoo_data(self, symbol: str, timeframe: str) -> MarketData:
        frame = self.yahoo.fetch(symbol, timeframe)
        note = ("COMEX gold futures - typically a few dollars above spot XAUUSD."
                if symbol.upper() == "GC=F" else "")
        if not note:
            note = "Yahoo Finance does not provide a verified live spread."
        return MarketData(
            df=frame, source=self.yahoo.name, symbol=symbol, timeframe=timeframe,
            fetched_at=datetime.now(timezone.utc), note=note,
        )

    def _yahoo_symbols(self) -> list[str]:
        symbols = [self.settings.yahoo_symbol]
        fallback = self.settings.fallback_yahoo_symbol
        if fallback and fallback not in symbols:
            symbols.append(fallback)
        return symbols
