"""
Signal generator and confidence-scoring model.

A signal is produced ONLY when every rule for its direction passes.

BUY:  EMA50 > EMA200, close > EMA200, RSI > 50, ADX > 25,
      close within the EMA50 pullback zone, risk/reward >= 2
SELL: EMA50 < EMA200, close < EMA200, RSI < 50, ADX > 25,
      close within the EMA50 pullback zone, risk/reward >= 2

Levels
------
* Entry  = close of the last completed bar
* Stop   = beyond the recent swing (low for buys / high for sells) plus an
           ATR buffer, clamped between ``stop_min_atr`` and ``stop_max_atr``
* Target = entry +/- ``target_atr_mult`` x ATR
* RR     = target distance / stop distance

Confidence (0-100)
------------------
Trend alignment 30 · ADX strength 20 · Momentum 15 ·
Pullback quality 15 · Session quality 10 · Spread quality 10

All rules are computed vectorially so that the live signal, chart markers
and the backtester share exactly the same logic.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from quant.config import DEFAULT_CONFIDENCE_WEIGHTS, StrategySettings
from quant.sessions import SESSION_SCORES, session_series

BUY, SELL, NO_TRADE = "BUY", "SELL", "NO TRADE"

WEIGHTS = DEFAULT_CONFIDENCE_WEIGHTS.copy()


def confidence_label(score: float) -> str:
    """0-40 Weak, 40-70 Medium, 70-100 Strong."""
    if score >= 70:
        return "Strong"
    if score >= 40:
        return "Medium"
    return "Weak"


def setup_grade(score: float) -> str:
    """Translate a confidence score into the decision-desk setup grade."""
    if score >= 90:
        return "A+"
    if score >= 85:
        return "A"
    if score >= 80:
        return "B"
    return "Ignore"


@dataclass
class Signal:
    """A fully-specified trading signal (or a NO TRADE verdict)."""

    signal_type: str
    timestamp: pd.Timestamp
    timeframe: str
    price: float
    entry: Optional[float] = None
    stop: Optional[float] = None
    target: Optional[float] = None
    risk_reward: Optional[float] = None
    confidence: float = 0.0
    confidence_label: str = "Weak"
    bias: str = "Neutral"
    reasoning: str = ""
    buy_rules: Dict[str, bool] = field(default_factory=dict)
    sell_rules: Dict[str, bool] = field(default_factory=dict)
    components: Dict[str, float] = field(default_factory=dict)
    candidate_levels: Dict[str, Dict[str, float]] = field(default_factory=dict)
    setup_grade: str = "Ignore"
    regime: str = "Unknown"
    spread: Optional[float] = None
    spread_limit: Optional[float] = None
    entry_zone: Optional[tuple[float, float]] = None
    checklist: Dict[str, bool] = field(default_factory=dict)
    minimum_confidence: float = 80.0

    @property
    def is_trade(self) -> bool:
        return self.signal_type in (BUY, SELL)

    @property
    def status(self) -> str:
        """Dashboard status label."""
        return {BUY: "Buy Setup", SELL: "Sell Setup"}.get(self.signal_type, "No Trade")


class SignalGenerator:
    """Evaluates rule sets and scores confidence."""

    RULE_NAMES = {
        "trend": "EMA{f} {op} EMA{s}",
        "price_vs_slow": "Price {op2} EMA{s}",
        "rsi": "RSI {op} {mid:g}",
        "adx": "ADX > {adx:g}",
        "pullback": "Price within EMA{f} pullback zone (±{pb:g} ATR)",
        "rr": "Risk/Reward ≥ {rr:g}",
    }

    def __init__(self, settings: StrategySettings) -> None:
        self.s = settings
        configured = getattr(settings, "confidence_weights", DEFAULT_CONFIDENCE_WEIGHTS)
        positive = {
            key: max(0.0, float(configured.get(key, default)))
            for key, default in DEFAULT_CONFIDENCE_WEIGHTS.items()
        }
        total = sum(positive.values())
        self.weights = ({key: value * 100.0 / total for key, value in positive.items()}
                        if total > 0 else DEFAULT_CONFIDENCE_WEIGHTS.copy())

    # ------------------------------------------------------------------ #
    # Vectorised computation
    # ------------------------------------------------------------------ #
    def compute(self, df: pd.DataFrame, timeframe: str = "1h",
                spread: Optional[float] = None, max_spread: float = 0.80) -> pd.DataFrame:
        """
        Add rule, level, confidence and signal columns to an indicator frame.

        ``df`` must already contain the columns produced by
        :class:`quant.indicators.TechnicalAnalyzer`.
        """
        s = self.s
        out = df.copy()
        c, atr = out["close"], out["atr"]
        spread = float(spread) if spread is not None and np.isfinite(spread) else np.nan
        out["spread"] = spread
        out["spread_limit"] = max_spread
        out["spread_ok"] = np.isfinite(spread) and spread <= max_spread
        valid = out[["ema_fast", "ema_slow", "rsi", "atr", "adx"]].notna().all(axis=1)

        pull_dist = (c - out["ema_fast"]).abs() / atr

        # ---- Levels ------------------------------------------------------
        swing_low = out["low"].rolling(s.swing_lookback, min_periods=1).min()
        swing_high = out["high"].rolling(s.swing_lookback, min_periods=1).max()

        buy_risk = (c - (swing_low - s.stop_buffer_atr * atr)).clip(
            lower=s.stop_min_atr * atr, upper=s.stop_max_atr * atr)
        sell_risk = ((swing_high + s.stop_buffer_atr * atr) - c).clip(
            lower=s.stop_min_atr * atr, upper=s.stop_max_atr * atr)
        reward = s.target_atr_mult * atr

        out["buy_stop"] = c - buy_risk
        out["buy_target"] = c + reward
        out["buy_rr"] = reward / buy_risk
        out["sell_stop"] = c + sell_risk
        out["sell_target"] = c - reward
        out["sell_rr"] = reward / sell_risk

        # ---- Rules -------------------------------------------------------
        out["buy_r_trend"] = out["ema_fast"] > out["ema_slow"]
        out["buy_r_price_vs_slow"] = c > out["ema_slow"]
        out["buy_r_rsi"] = out["rsi"] > s.rsi_midline
        out["buy_r_adx"] = out["adx"] > s.adx_threshold
        out["buy_r_pullback"] = pull_dist <= s.pullback_atr_mult
        out["buy_r_rr"] = out["buy_rr"] >= s.min_risk_reward - 1e-9

        out["sell_r_trend"] = out["ema_fast"] < out["ema_slow"]
        out["sell_r_price_vs_slow"] = c < out["ema_slow"]
        out["sell_r_rsi"] = out["rsi"] < s.rsi_midline
        out["sell_r_adx"] = out["adx"] > s.adx_threshold
        out["sell_r_pullback"] = pull_dist <= s.pullback_atr_mult
        out["sell_r_rr"] = out["sell_rr"] >= s.min_risk_reward - 1e-9

        rule_keys = list(self.RULE_NAMES)
        out["buy_all"] = valid & np.logical_and.reduce([out[f"buy_r_{k}"] for k in rule_keys])
        out["sell_all"] = valid & np.logical_and.reduce([out[f"sell_r_{k}"] for k in rule_keys])

        # ---- Confidence --------------------------------------------------
        sess = session_series(out.index)
        out["session"] = sess
        intraday = timeframe != "1d"
        sess_pts = sess.map(SESSION_SCORES).astype(float) if intraday \
            else pd.Series(10.0, index=out.index)

        for side, d in (("buy", 1.0), ("sell", -1.0)):
            comps = self._confidence_components(out, d, sess_pts, max_spread)
            for k, v in comps.items():
                out[f"{side}_c_{k}"] = v
            out[f"{side}_conf"] = sum(comps.values()).round(1)

        min_conf = max(80.0, float(s.min_confidence))
        out["buy_signal"] = out["buy_all"] & out["spread_ok"] & \
            (out["buy_conf"] >= min_conf)
        out["sell_signal"] = out["sell_all"] & out["spread_ok"] & \
            (out["sell_conf"] >= min_conf)
        return out

    def _confidence_components(self, out: pd.DataFrame, d: float,
                               sess_pts: pd.Series, max_spread: float) -> Dict[str, pd.Series]:
        """Return the six weighted score components for direction ``d``."""
        c = out["close"]
        weights = self.weights
        trend_alignment = weights["trend_alignment"] * (
            (12.0 / 30.0) * (np.sign(out["ema_fast"] - out["ema_slow"]) == d)
            + (10.0 / 30.0) * (np.sign(c - out["ema_slow"]) == d)
            + (8.0 / 30.0) * (np.sign(out["ema_fast_slope"]) == d)
        )
        adx_strength = weights["adx_strength"] * pd.Series(
            np.interp(out["adx"].fillna(0), [0, 20, 25, 40, 55, 100],
                      [0, 0, 0.4, 1, 1, 0.7]), index=out.index)
        directional_momentum = (out["momentum_score"].fillna(0) * d).clip(0, 100) / 100
        pullback_limit = max(float(self.s.pullback_atr_mult), 0.01)
        pullback_ratio = (c - out["ema_fast"]).abs() / out["atr"] / pullback_limit
        pullback_quality = (
            1 - 0.2 * pullback_ratio
        ).clip(0, 1) * weights["pullback_quality"]
        session_quality = sess_pts / 15.0 * weights["session_quality"]
        rsi_direction = out["rsi"] if d > 0 else 100 - out["rsi"]
        rsi_momentum = ((rsi_direction - 50) / 15).clip(0, 1)
        spread_quality = pd.Series(0.0, index=out.index)
        if max_spread > 0:
            spread_quality = (
                1.5 * (1 - out["spread"].fillna(max_spread) / max_spread)
            ).clip(0, 1) * weights["spread_quality"]
        return {
            "trend_alignment": pd.Series(trend_alignment, index=out.index, dtype=float),
            "adx_strength": adx_strength.astype(float),
            "momentum": (
                (rsi_momentum * 0.75 + directional_momentum * 0.25)
                * weights["momentum"]
            ).fillna(0).astype(float),
            "pullback_quality": pullback_quality.fillna(0).astype(float),
            "session_quality": session_quality.astype(float),
            "spread_quality": spread_quality.fillna(0).astype(float),
        }

    # ------------------------------------------------------------------ #
    # Latest signal
    # ------------------------------------------------------------------ #
    def rule_labels(self, side: str) -> Dict[str, str]:
        """Readable descriptions of each rule for ``side`` ('buy' / 'sell')."""
        s = self.s
        op = ">" if side == "buy" else "<"
        op2 = "above" if side == "buy" else "below"
        fmt = dict(f=s.ema_fast, s=s.ema_slow, op=op, op2=op2, mid=s.rsi_midline,
                   adx=s.adx_threshold, pb=s.pullback_atr_mult, rr=s.min_risk_reward)
        return {k: v.format(**fmt) for k, v in self.RULE_NAMES.items()}

    def latest(self, sig_df: pd.DataFrame, timeframe: str) -> Signal:
        """Build a :class:`Signal` from the last row of a computed frame."""
        row = sig_df.iloc[-1]
        ts = sig_df.index[-1]
        price = float(row["close"])
        buy_rules = {k: bool(row[f"buy_r_{k}"]) for k in self.RULE_NAMES}
        sell_rules = {k: bool(row[f"sell_r_{k}"]) for k in self.RULE_NAMES}

        if row["trend"] == "Bullish":
            bias = "Bullish"
        elif row["trend"] == "Bearish":
            bias = "Bearish"
        else:
            bias = "Neutral"

        if bool(row["buy_signal"]):
            side, stype = "buy", BUY
        elif bool(row["sell_signal"]):
            side, stype = "sell", SELL
        else:
            side = "buy" if row["buy_conf"] >= row["sell_conf"] else "sell"
            stype = NO_TRADE

        comps = {k: float(row[f"{side}_c_{k}"]) for k in self.weights}
        conf = float(row[f"{side}_conf"])
        candidates = {
            sd: {"entry": price, "stop": float(row[f"{sd}_stop"]),
                 "target": float(row[f"{sd}_target"]), "rr": float(row[f"{sd}_rr"])}
            for sd in ("buy", "sell")
        }
        rules = buy_rules if side == "buy" else sell_rules
        spread_value = float(row["spread"]) if pd.notna(row["spread"]) else None
        spread_limit = float(row["spread_limit"])
        checklist = {
            "Trend alignment": bool(rules["trend"] and rules["price_vs_slow"]),
            "ADX confirms trend": bool(rules["adx"]),
            "Healthy pullback": bool(rules["pullback"]),
            "Momentum alignment": bool(rules["rsi"]),
            "Acceptable spread": bool(row["spread_ok"]),
            "Session alignment": str(row["session"]) in {
                "London", "London/NY Overlap", "New York"
            },
        }
        sig = Signal(
            signal_type=stype, timestamp=ts, timeframe=timeframe, price=price,
            confidence=round(conf, 1), confidence_label=confidence_label(conf),
            bias=bias, buy_rules=buy_rules, sell_rules=sell_rules,
            components=comps, candidate_levels=candidates,
            setup_grade=setup_grade(conf), regime=str(row["regime"]),
            spread=spread_value, spread_limit=spread_limit,
            minimum_confidence=max(80.0, float(self.s.min_confidence)),
            checklist=checklist,
        )
        if sig.is_trade:
            lv = candidates[side]
            sig.entry, sig.stop, sig.target = round(lv["entry"], 2), round(lv["stop"], 2), \
                round(lv["target"], 2)
            sig.risk_reward = round(lv["rr"], 2)
            half_zone = float(row["atr"]) * 0.25
            sig.entry_zone = (round(price - half_zone, 2), round(price + half_zone, 2))
        sig.reasoning = self._reasoning(sig, row, side)
        return sig

    def _reasoning(self, sig: Signal, row: pd.Series, side: str) -> str:
        parts: List[str] = []
        adx, rsi = float(row["adx"]), float(row["rsi"])
        dist = float(row["dist_ema_fast_atr"])
        if sig.is_trade:
            word = "bullish" if sig.signal_type == BUY else "bearish"
            parts.append(f"All {len(self.RULE_NAMES)} {sig.signal_type} rules passed.")
            parts.append(f"{'Strong' if adx >= 30 else 'Established'} {word} trend "
                         f"(ADX {adx:.1f}, EMA{self.s.ema_fast} "
                         f"{'above' if side == 'buy' else 'below'} EMA{self.s.ema_slow}).")
            parts.append(f"RSI {rsi:.1f} confirms {word} momentum.")
            parts.append(f"Healthy pullback: price is {abs(dist):.2f} ATR from "
                         f"EMA{self.s.ema_fast}.")
            parts.append(f"Session: {row['session']}.")
        else:
            rules = sig.buy_rules if side == "buy" else sig.sell_rules
            labels = self.rule_labels(side)
            failed = [labels[k] for k, ok in rules.items() if not ok]
            if not bool(row["spread_ok"]):
                if pd.isna(row["spread"]):
                    parts.append("Signal blocked because a verified current spread is unavailable.")
                else:
                    parts.append(
                        f"Signal blocked due to spread conditions "
                        f"({row['spread']:.2f} > {sig.spread_limit:.2f})."
                    )
            elif sig.confidence < sig.minimum_confidence:
                parts.append(
                    f"Market conditions are not good enough. Confidence "
                    f"{sig.confidence:.0f}% is below the {sig.minimum_confidence:.0f}% "
                    "minimum. Wait."
                )
            else:
                parts.append(f"No setup. Closest candidate is a {side.upper()} "
                             f"({sum(rules.values())}/{len(rules)} rules passed).")
            if failed:
                parts.append("Failing: " + "; ".join(failed) + ".")
            if adx < self.s.adx_threshold:
                parts.append(f"ADX {adx:.1f} shows no strong trend - patience pays here.")
        return " ".join(parts)
