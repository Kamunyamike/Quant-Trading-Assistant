"""
Technical analysis engine.

Computes core indicators (EMA50, EMA200, RSI14, ATR14, ADX14) with the
``ta`` library, plus derived metrics:

* trend strength (ADX classification)
* distance from moving averages (% and ATR multiples)
* momentum score (-100 .. +100)
* volatility score (ATR% percentile, 0 .. 100)
* market regime
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

import numpy as np
import pandas as pd
from ta.momentum import RSIIndicator
from ta.trend import ADXIndicator, EMAIndicator
from ta.volatility import AverageTrueRange

from quant.config import StrategySettings
from quant.logger import get_logger

log = get_logger("indicators")


@dataclass
class MarketSnapshot:
    """Human-readable summary of the latest bar."""

    price: float
    change: float
    change_pct: float
    trend: str                # Bullish / Bearish / Neutral
    volatility: str           # Low / Moderate / High
    volatility_score: float
    trend_strength: str
    momentum_score: float
    regime: str
    ema_fast: float
    ema_slow: float
    rsi: float
    atr: float
    adx: float
    dist_ema_fast_pct: float
    dist_ema_slow_pct: float
    dist_ema_fast_atr: float
    dist_ema_slow_atr: float

    def as_dict(self) -> Dict[str, float | str]:
        return self.__dict__.copy()


def classify_trend_strength(adx: float) -> str:
    """Map an ADX value to a descriptive trend-strength label."""
    if np.isnan(adx):
        return "n/a"
    if adx < 20:
        return "Weak / No trend"
    if adx < 25:
        return "Developing"
    if adx < 40:
        return "Strong"
    if adx < 50:
        return "Very strong"
    return "Extreme"


def classify_volatility(score: float) -> str:
    """Map a volatility percentile (0-100) to Low / Moderate / High."""
    if np.isnan(score):
        return "n/a"
    if score < 33:
        return "Low"
    if score < 67:
        return "Moderate"
    return "High"


class TechnicalAnalyzer:
    """Adds indicator and derived-metric columns to an OHLCV DataFrame."""

    def __init__(self, settings: StrategySettings) -> None:
        self.s = settings

    @property
    def warmup(self) -> int:
        """Bars needed before all indicators are valid."""
        return max(self.s.ema_slow, self.s.volatility_lookback, self.s.adx_period * 2) + 1

    # ------------------------------------------------------------------ #
    def compute(self, df: pd.DataFrame) -> pd.DataFrame:
        """Return a copy of ``df`` with all indicator columns added."""
        if len(df) < self.s.ema_slow + 5:
            raise ValueError(
                f"Need at least {self.s.ema_slow + 5} bars to compute indicators; got {len(df)}."
            )
        s = self.s
        out = df.copy()
        close, high, low = out["close"], out["high"], out["low"]

        out["ema_fast"] = EMAIndicator(close, window=s.ema_fast, fillna=False).ema_indicator()
        out["ema_slow"] = EMAIndicator(close, window=s.ema_slow, fillna=False).ema_indicator()
        out["rsi"] = RSIIndicator(close, window=s.rsi_period, fillna=False).rsi()
        atr = AverageTrueRange(high, low, close, window=s.atr_period, fillna=False)
        out["atr"] = atr.average_true_range().replace(0.0, np.nan)
        with np.errstate(divide="ignore", invalid="ignore"):
            adx = ADXIndicator(high, low, close, window=s.adx_period, fillna=False)
            out["adx"] = adx.adx()
            out["di_plus"] = adx.adx_pos()
            out["di_minus"] = adx.adx_neg()
        # ta returns 0.0 during ADX warm-up; treat as missing.
        out.loc[out.index[: s.adx_period * 2], ["adx", "di_plus", "di_minus"]] = np.nan

        # ---- Derived metrics ---------------------------------------------
        out["ema_spread"] = (out["ema_fast"] - out["ema_slow"]) / close * 100
        out["dist_ema_fast_pct"] = (close - out["ema_fast"]) / out["ema_fast"] * 100
        out["dist_ema_slow_pct"] = (close - out["ema_slow"]) / out["ema_slow"] * 100
        out["dist_ema_fast_atr"] = (close - out["ema_fast"]) / out["atr"]
        out["dist_ema_slow_atr"] = (close - out["ema_slow"]) / out["atr"]
        out["ema_fast_slope"] = out["ema_fast"].diff(10)

        out["atr_pct"] = out["atr"] / close * 100
        out["volatility_score"] = (
            out["atr_pct"].rolling(s.volatility_lookback, min_periods=20).rank(pct=True) * 100
        )

        rsi_component = ((out["rsi"] - 50) * 2.5).clip(-100, 100)
        roc = close - close.shift(10)
        roc_component = (roc / (out["atr"] * np.sqrt(10)) * 33).clip(-100, 100)
        out["momentum_score"] = (0.5 * rsi_component + 0.5 * roc_component).round(1)

        out["trend"] = np.select(
            [(out["ema_fast"] > out["ema_slow"]) & (close > out["ema_slow"]),
             (out["ema_fast"] < out["ema_slow"]) & (close < out["ema_slow"])],
            ["Bullish", "Bearish"], default="Neutral",
        )
        out["regime"] = self._regime(out)
        return out

    @staticmethod
    def _regime(out: pd.DataFrame) -> pd.Series:
        adx = out["adx"]
        trend = out["trend"]
        vol = out["volatility_score"]
        prior_high = out["high"].shift(1).rolling(20, min_periods=20).max()
        prior_low = out["low"].shift(1).rolling(20, min_periods=20).min()
        breakout = ((out["close"] > prior_high) | (out["close"] < prior_low)) & (vol >= 70)
        conditions = [
            breakout,
            vol >= 80,
            vol <= 20,
            (adx >= 25) & (trend == "Bullish"),
            (adx >= 25) & (trend == "Bearish"),
            adx < 20,
        ]
        labels = [
            "Breakout Conditions", "High Volatility", "Low Volatility",
            "Trending Bullish", "Trending Bearish", "Range Bound",
        ]
        base = pd.Series(np.select(conditions, labels, default="Range Bound"),
                         index=out.index)
        base.loc[adx.isna() | vol.isna()] = "Unknown"
        return base

    # ------------------------------------------------------------------ #
    def snapshot(self, df_ind: pd.DataFrame) -> MarketSnapshot:
        """Summarise the latest row of an indicator DataFrame."""
        last = df_ind.iloc[-1]
        prev_close = df_ind["close"].iloc[-2] if len(df_ind) > 1 else last["close"]
        change = float(last["close"] - prev_close)
        return MarketSnapshot(
            price=float(last["close"]),
            change=change,
            change_pct=float(change / prev_close * 100) if prev_close else 0.0,
            trend=str(last["trend"]),
            volatility=classify_volatility(float(last["volatility_score"])),
            volatility_score=float(last["volatility_score"]),
            trend_strength=classify_trend_strength(float(last["adx"])),
            momentum_score=float(last["momentum_score"]),
            regime=str(last["regime"]),
            ema_fast=float(last["ema_fast"]),
            ema_slow=float(last["ema_slow"]),
            rsi=float(last["rsi"]),
            atr=float(last["atr"]),
            adx=float(last["adx"]),
            dist_ema_fast_pct=float(last["dist_ema_fast_pct"]),
            dist_ema_slow_pct=float(last["dist_ema_slow_pct"]),
            dist_ema_fast_atr=float(last["dist_ema_fast_atr"]),
            dist_ema_slow_atr=float(last["dist_ema_slow_atr"]),
        )
