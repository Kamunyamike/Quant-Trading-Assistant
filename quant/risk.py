"""
Risk management engine.

For XAUUSD a price move of $1.00 on 1 oz is worth $1.00, so:

    max_loss      = account_size x risk%
    position (oz) = max_loss / |entry - stop|
    lots          = position_oz / contract_size   (1 lot = 100 oz at most brokers)

Lots are rounded DOWN to the broker's lot step so the real risk never
exceeds the planned risk.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import List, Optional

from quant.config import RiskSettings


@dataclass
class RiskResult:
    """Outcome of a position-size calculation."""

    direction: str
    account_size: float
    risk_percent: float
    entry: float
    stop: float
    target: Optional[float]
    stop_distance: float
    max_loss: float
    position_oz: float
    lot_size_exact: float
    lot_size: float
    actual_risk: float
    actual_risk_pct: float
    reward: Optional[float]
    risk_reward: Optional[float]
    value_per_dollar_move: float
    warnings: List[str] = field(default_factory=list)
    explanation: List[str] = field(default_factory=list)


class RiskCalculator:
    """Position-size and reward calculator."""

    def __init__(self, settings: RiskSettings) -> None:
        self.s = settings

    def _round_lot(self, lots: float) -> float:
        step = self.s.lot_step if self.s.lot_step > 0 else 0.01
        rounded = math.floor(lots / step + 1e-9) * step
        return round(rounded, 4)

    def calculate(self, account_size: float, risk_percent: float, entry: float,
                  stop: float, target: Optional[float] = None,
                  contract_size: Optional[float] = None) -> RiskResult:
        """Compute position size, max loss, reward and R:R."""
        if account_size <= 0:
            raise ValueError("Account size must be positive.")
        if not 0 < risk_percent <= 100:
            raise ValueError("Risk % must be between 0 and 100.")
        if entry <= 0 or stop <= 0:
            raise ValueError("Entry and stop must be positive prices.")
        if entry == stop:
            raise ValueError("Entry and stop cannot be equal.")

        contract = contract_size or self.s.contract_size_oz
        direction = "BUY" if stop < entry else "SELL"
        warnings: List[str] = []

        if target is not None:
            if direction == "BUY" and target <= entry:
                warnings.append("For a BUY, the target should be above the entry.")
            if direction == "SELL" and target >= entry:
                warnings.append("For a SELL, the target should be below the entry.")

        stop_distance = abs(entry - stop)
        max_loss = account_size * risk_percent / 100
        position_oz = max_loss / stop_distance
        lots_exact = position_oz / contract
        lots = self._round_lot(lots_exact)

        if lots < self.s.min_lot:
            warnings.append(
                f"Calculated size ({lots_exact:.3f} lots) is below the minimum lot "
                f"({self.s.min_lot}). Even the minimum would risk "
                f"${self.s.min_lot * contract * stop_distance:,.2f}. Widen the account, "
                "reduce stop distance, or skip the trade."
            )
        actual_risk = lots * contract * stop_distance
        actual_risk_pct = actual_risk / account_size * 100

        reward = rr = None
        if target is not None:
            reward_per_oz = (target - entry) if direction == "BUY" else (entry - target)
            reward = max(reward_per_oz, 0.0) * lots * contract
            rr = reward_per_oz / stop_distance if stop_distance else None
            if rr is not None and rr < 2:
                warnings.append(f"Risk/Reward of 1:{rr:.2f} is below the 1:2 minimum.")
        if risk_percent > 2:
            warnings.append("Risking more than 2% per trade is aggressive for most traders.")

        value_per_dollar = lots * contract
        explanation = [
            f"You chose to risk {risk_percent:g}% of ${account_size:,.2f} = "
            f"**${max_loss:,.2f}** maximum loss.",
            f"The stop is **${stop_distance:,.2f}** away from entry "
            f"({direction}: entry {entry:,.2f} → stop {stop:,.2f}).",
            f"Position size = ${max_loss:,.2f} ÷ ${stop_distance:,.2f} = "
            f"**{position_oz:,.2f} oz** of gold.",
            f"With 1 lot = {contract:g} oz, that is {lots_exact:.4f} lots, rounded "
            f"down to **{lots:.2f} lots** (lot step {self.s.lot_step}).",
            f"At {lots:.2f} lots, every $1 move in gold = **${value_per_dollar:,.2f}** "
            "profit or loss.",
            f"If the stop is hit you lose about **${actual_risk:,.2f}** "
            f"({actual_risk_pct:.2f}% of the account).",
        ]
        if reward is not None and rr is not None:
            explanation.append(
                f"If the target is hit you gain about **${reward:,.2f}**, a reward-to-risk "
                f"of **1:{rr:.2f}**."
            )
        explanation.append("Spread, commission and slippage are not included - "
                           "real results will be slightly worse.")

        return RiskResult(
            direction=direction, account_size=account_size, risk_percent=risk_percent,
            entry=entry, stop=stop, target=target, stop_distance=stop_distance,
            max_loss=max_loss, position_oz=position_oz, lot_size_exact=lots_exact,
            lot_size=lots, actual_risk=actual_risk, actual_risk_pct=actual_risk_pct,
            reward=reward, risk_reward=rr, value_per_dollar_move=value_per_dollar,
            warnings=warnings, explanation=explanation,
        )
