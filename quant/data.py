"""
Market data retrieval.

Priority:
    1. Yahoo Finance (``yfinance``)  - primary symbol, then fallback symbol
    2. Alpha Vantage (FX endpoints)  - requires ``ALPHA_VANTAGE_API_KEY`` secret
    3. Demo data                     - synthetic, only when explicitly enabled

All loaders return a DataFrame indexed by a tz-aware UTC ``DatetimeIndex``
with columns ``open, high, low, close, volume``.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Optional, Tuple

import numpy as np
import pandas as pd
import requests

from quant.config import TIMEFRAMES, DataSettings, get_secret
from quant.logger import get_logger

log = get_logger("data")

OHLCV = ["open", "high", "low", "close", "volume"]


class DataUnavailableError(RuntimeError):
    """Raised when no data source could deliver data."""


@dataclass
class MarketData:
    """Container returned by :class:`MarketDataProvider`."""

    df: pd.DataFrame
    source: str
    symbol: str
    timeframe: str
    fetched_at: datetime
    is_demo: bool = False
    note: str = ""


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def normalize_ohlcv(df: pd.DataFrame) -> pd.DataFrame:
    """Lower-case columns, enforce OHLCV, UTC index, sorted, de-duplicated, no NaN prices."""
    if df is None or df.empty:
        return pd.DataFrame(columns=OHLCV)
    out = df.copy()
    if isinstance(out.columns, pd.MultiIndex):
        out.columns = out.columns.get_level_values(0)
    out.columns = [str(c).strip().lower() for c in out.columns]
    if "volume" not in out.columns:
        out["volume"] = 0.0
    missing = [c for c in ["open", "high", "low", "close"] if c not in out.columns]
    if missing:
        raise ValueError(f"Data is missing columns: {missing}")
    out = out[OHLCV].apply(pd.to_numeric, errors="coerce")
    idx = pd.DatetimeIndex(pd.to_datetime(out.index))
    idx = idx.tz_localize("UTC") if idx.tz is None else idx.tz_convert("UTC")
    out.index = idx
    out.index.name = "timestamp"
    out = out[~out.index.duplicated(keep="last")].sort_index()
    out = out.dropna(subset=["open", "high", "low", "close"])
    out["volume"] = out["volume"].fillna(0.0)
    # Remove obviously broken bars (zero / negative prices)
    out = out[(out[["open", "high", "low", "close"]] > 0).all(axis=1)]
    return out


def resample_ohlcv(df: pd.DataFrame, rule: str) -> pd.DataFrame:
    """Resample OHLCV bars to a lower frequency (e.g. 1h -> 4h)."""
    agg = {"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"}
    out = df.resample(rule, label="left", closed="left").agg(agg)
    return out.dropna(subset=["open", "high", "low", "close"])


def last_bar_is_incomplete(df: pd.DataFrame, timeframe: str,
                           now: Optional[datetime] = None) -> bool:
    """True if the last bar's period has not finished yet (still forming)."""
    if df.empty:
        return False
    minutes = TIMEFRAMES[timeframe]["minutes"]
    now = now or datetime.now(timezone.utc)
    last_ts = df.index[-1].to_pydatetime()
    return last_ts + timedelta(minutes=minutes) > now


# --------------------------------------------------------------------------- #
# Sources
# --------------------------------------------------------------------------- #
class YahooFinanceSource:
    """Yahoo Finance loader via ``yfinance``."""

    name = "Yahoo Finance"

    def fetch(self, symbol: str, timeframe: str) -> pd.DataFrame:
        import yfinance as yf  # imported lazily so tests run without network

        cfg = TIMEFRAMES[timeframe]
        end = datetime.now(timezone.utc) + timedelta(days=1)
        start = end - timedelta(days=cfg["lookback_days"])
        log.info("Yahoo: fetching %s %s from %s", symbol, cfg["yf_interval"], start.date())
        raw = yf.Ticker(symbol).history(
            start=start.strftime("%Y-%m-%d"), end=end.strftime("%Y-%m-%d"),
            interval=cfg["yf_interval"], auto_adjust=False, actions=False,
        )
        df = normalize_ohlcv(raw)
        if cfg["resample"]:
            df = resample_ohlcv(df, cfg["resample"])
        return df


class AlphaVantageSource:
    """Alpha Vantage FX loader (XAU/USD)."""

    name = "Alpha Vantage"
    BASE_URL = "https://www.alphavantage.co/query"

    def __init__(self, api_key: Optional[str]) -> None:
        self.api_key = api_key

    def fetch(self, timeframe: str) -> pd.DataFrame:
        if not self.api_key:
            raise DataUnavailableError("ALPHA_VANTAGE_API_KEY is not configured.")
        cfg = TIMEFRAMES[timeframe]
        params = {"from_symbol": "XAU", "to_symbol": "USD", "outputsize": "full",
                  "apikey": self.api_key, "datatype": "json"}
        if cfg["av_interval"] is None:
            params["function"] = "FX_DAILY"
            key = "Time Series FX (Daily)"
        else:
            params["function"] = "FX_INTRADAY"
            params["interval"] = cfg["av_interval"]
            key = f"Time Series FX ({cfg['av_interval']})"
        log.info("Alpha Vantage: fetching %s", params["function"])
        resp = requests.get(self.BASE_URL, params=params, timeout=20)
        resp.raise_for_status()
        payload = resp.json()
        for err_key in ("Error Message", "Note", "Information"):
            if err_key in payload:
                raise DataUnavailableError(f"Alpha Vantage: {payload[err_key]}")
        series = payload.get(key)
        if not series:
            raise DataUnavailableError("Alpha Vantage returned no time series.")
        df = pd.DataFrame.from_dict(series, orient="index")
        df.columns = [c.split(". ", 1)[-1] for c in df.columns]
        df = normalize_ohlcv(df)
        if cfg["resample"]:
            df = resample_ohlcv(df, cfg["resample"])
        return df


class DemoDataSource:
    """
    Synthetic gold-like price series (regime-switching random walk).

    For offline testing and UI previews ONLY. Never trade from demo data.
    """

    name = "Demo (synthetic)"

    def fetch(self, timeframe: str, seed: int = 7, bars: int = 3000) -> pd.DataFrame:
        cfg = TIMEFRAMES[timeframe]
        rng = np.random.default_rng(seed)
        freq = f"{cfg['minutes']}min"
        end = pd.Timestamp.now(tz="UTC").floor(freq)
        idx = pd.date_range(end=end, periods=bars, freq=freq)
        bar_vol = 0.012 * np.sqrt(cfg["minutes"] / 1440)
        regimes = np.repeat(rng.choice([-1.0, 0.0, 1.0], size=bars // 150 + 1), 150)[:bars]
        drift = regimes * bar_vol * 0.15
        rets = drift + rng.normal(0, bar_vol, bars)
        close = 2400 * np.exp(np.cumsum(rets))
        open_ = np.concatenate([[close[0]], close[:-1]])
        spread = np.abs(rng.normal(0, bar_vol, bars)) * close
        high = np.maximum(open_, close) + spread * 0.6
        low = np.minimum(open_, close) - spread * 0.6
        vol = rng.integers(500, 5000, bars).astype(float)
        df = pd.DataFrame({"open": open_, "high": high, "low": low, "close": close,
                           "volume": vol}, index=idx)
        return normalize_ohlcv(df)


# --------------------------------------------------------------------------- #
# Provider with fallback chain
# --------------------------------------------------------------------------- #
class MarketDataProvider:
    """Fetches XAUUSD data with automatic fallback across sources."""

    MIN_BARS = 250  # EMA200 needs a warm-up period

    def __init__(self, settings: DataSettings) -> None:
        self.settings = settings
        self.yahoo = YahooFinanceSource()
        self.alpha = AlphaVantageSource(get_secret("ALPHA_VANTAGE_API_KEY"))
        self.demo = DemoDataSource()

    def get(self, timeframe: str) -> MarketData:
        """Return market data for ``timeframe`` using the fallback chain."""
        if timeframe not in TIMEFRAMES:
            raise ValueError(f"Unknown timeframe: {timeframe}")
        now = datetime.now(timezone.utc)

        if self.settings.demo_mode:
            df = self.demo.fetch(timeframe)
            return MarketData(df, self.demo.name, "DEMO", timeframe, now, is_demo=True,
                              note="Synthetic prices - for testing only.")

        errors: list[str] = []
        symbols = [self.settings.yahoo_symbol]
        if self.settings.fallback_yahoo_symbol and \
                self.settings.fallback_yahoo_symbol != self.settings.yahoo_symbol:
            symbols.append(self.settings.fallback_yahoo_symbol)

        for sym in symbols:
            try:
                df = self.yahoo.fetch(sym, timeframe)
                if len(df) >= self.MIN_BARS:
                    note = ("COMEX gold futures - typically a few dollars above spot XAUUSD."
                            if sym.upper() == "GC=F" else "")
                    return MarketData(df, self.yahoo.name, sym, timeframe, now, note=note)
                errors.append(f"Yahoo {sym}: only {len(df)} bars")
            except Exception as exc:  # network, parsing, rate limit...
                log.warning("Yahoo %s failed: %s", sym, exc)
                errors.append(f"Yahoo {sym}: {exc}")

        if self.settings.use_alpha_vantage_fallback:
            try:
                df = self.alpha.fetch(timeframe)
                if len(df) >= self.MIN_BARS:
                    return MarketData(df, self.alpha.name, "XAU/USD", timeframe, now,
                                      note="Spot FX data from Alpha Vantage (no volume).")
                errors.append(f"Alpha Vantage: only {len(df)} bars")
            except Exception as exc:
                log.warning("Alpha Vantage failed: %s", exc)
                errors.append(f"Alpha Vantage: {exc}")

        raise DataUnavailableError(" | ".join(errors) or "No data source available.")


def filter_date_range(df: pd.DataFrame, start: Optional[datetime],
                      end: Optional[datetime]) -> Tuple[pd.DataFrame, str]:
    """Slice ``df`` to [start, end] and return a note if the range was clamped."""
    note = ""
    if df.empty:
        return df, note

    def _utc(value: datetime) -> pd.Timestamp:
        ts = pd.Timestamp(value)
        return ts.tz_localize("UTC") if ts.tz is None else ts.tz_convert("UTC")

    lo, hi = df.index[0], df.index[-1]
    s = _utc(start) if start else lo
    # End date is inclusive: include the whole day.
    e = _utc(end) + pd.Timedelta(days=1) - pd.Timedelta(seconds=1) if end else hi
    if s < lo - pd.Timedelta(days=1):
        note = (f"Data for this timeframe is only available from {lo.date()}; "
                "the start date was clamped.")
    return df.loc[(df.index >= s) & (df.index <= e)], note
