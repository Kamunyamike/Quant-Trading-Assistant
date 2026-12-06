"""Telegram signal notifications with confidence gating."""

from __future__ import annotations

from datetime import timedelta, timezone

import requests

from quant.logger import get_logger
from quant.signals import Signal

log = get_logger("telegram")


class TelegramAlertService:
    """Deliver one plain-text alert for an already-qualified signal."""

    def __init__(self, timeout: int = 10) -> None:
        self.timeout = timeout

    def send_signal(self, signal: Signal, token: str, chat_id: str,
                    minimum_confidence: float = 80.0) -> bool:
        if not signal.is_trade or signal.confidence < minimum_confidence:
            return False
        if not token.strip() or not chat_id.strip():
            return False
        if signal.stop is None or signal.target is None or signal.risk_reward is None:
            return False

        zone = signal.entry_zone or (signal.entry or signal.price, signal.entry or signal.price)
        timestamp = signal.timestamp.to_pydatetime().astimezone(
            timezone(timedelta(hours=3), name="EAT")
        )
        text = (
            f"🚨 XAUUSD {signal.signal_type} SIGNAL\n\n"
            f"Trend: {signal.bias.upper()}\n"
            f"Entry: {zone[0]:,.2f} - {zone[1]:,.2f}\n"
            f"Stop: {signal.stop:,.2f}\n"
            f"Target: {signal.target:,.2f}\n"
            f"Risk Reward: 1:{signal.risk_reward:.2f}\n"
            f"Confidence: {signal.confidence:.0f}%\n"
            f"Grade: {signal.setup_grade}\n"
            f"Market Regime: {signal.regime}\n"
            f"Generated: {timestamp:%H:%M} EAT"
        )
        try:
            response = requests.post(
                f"https://api.telegram.org/bot{token}/sendMessage",
                json={"chat_id": chat_id, "text": text}, timeout=self.timeout,
            )
            if response.status_code >= 400:
                log.warning("Telegram rejected alert with HTTP status %d",
                            response.status_code)
                return False
            result = response.json()
            if not isinstance(result, dict) or not result.get("ok", False):
                log.warning("Telegram API did not accept the alert")
                return False
            return True
        except (requests.RequestException, ValueError, AttributeError, TypeError) as exc:
            log.warning("Telegram alert failed (%s)", type(exc).__name__)
            return False
