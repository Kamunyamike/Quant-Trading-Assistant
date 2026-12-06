"""Network-free tests for external provider and alert adapters."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pandas as pd
import pytest

from quant.config import DataSettings
from quant.data import DataUnavailableError, DemoDataSource, MarketData
from quant.signals import BUY, Signal
from services import data_provider as data_provider_module
from services import oanda_provider as oanda_module
from services.telegram_alerts import TelegramAlertService
from services.data_provider import MarketDataProvider
from services.oanda_provider import OandaProvider


class FakeResponse:
    def __init__(self, payload, status_code=200):
        self.payload = payload
        self.status_code = status_code

    def raise_for_status(self):
        if self.status_code >= 400:
            raise RuntimeError(f"HTTP {self.status_code}")

    def json(self):
        return self.payload


def test_oanda_provider_parses_candles_and_best_bid_ask(monkeypatch):
    start = datetime(2025, 1, 1, tzinfo=timezone.utc)
    candles = [
        {
            "time": (start + timedelta(hours=i)).isoformat().replace("+00:00", "Z"),
            "complete": True,
            "volume": 12,
            "mid": {"o": "3339.0", "h": "3342.0", "l": "3338.0", "c": "3341.0"},
        }
        for i in range(260)
    ]
    calls = []

    def fake_get(url, **kwargs):
        calls.append((url, kwargs))
        if url.endswith("/candles"):
            return FakeResponse({"candles": candles})
        return FakeResponse({
            "prices": [{
                "status": "tradeable",
                "bids": [{"price": "3338.00"}, {"price": "3338.20"}],
                "asks": [{"price": "3338.60"}, {"price": "3338.70"}],
            }]
        })

    monkeypatch.setattr(oanda_module.requests, "get", fake_get)
    market = OandaProvider("api-token", "account", "practice").fetch("1h")

    assert market.source == "OANDA"
    assert market.symbol == "XAU_USD"
    assert len(market.df) == 260
    assert str(market.df.index.tz) == "UTC"
    assert market.spread == pytest.approx(0.4)
    assert "api-fxpractice.oanda.com" in calls[0][0]
    assert calls[0][1]["headers"]["Authorization"] == "Bearer api-token"
    assert calls[0][1]["params"]["granularity"] == "H1"


def test_oanda_provider_requires_credentials():
    with pytest.raises(DataUnavailableError, match="credentials"):
        OandaProvider(None, None).fetch("1h")


def test_provider_uses_oanda_before_fallbacks(monkeypatch):
    calls = []
    frame = DemoDataSource().fetch("1h", bars=300)

    class FakeOanda:
        configured = True

        def __init__(self, *args):
            pass

        def fetch(self, timeframe):
            calls.append("OANDA")
            return MarketData(
                frame, "OANDA", "XAU_USD", timeframe, datetime.now(timezone.utc), spread=0.3)

    monkeypatch.setattr(data_provider_module, "OandaProvider", FakeOanda)
    monkeypatch.setattr(data_provider_module, "get_secret", lambda name: "configured")
    provider = MarketDataProvider(DataSettings())
    monkeypatch.setattr(provider.alpha, "fetch", lambda timeframe: calls.append("Alpha"))
    monkeypatch.setattr(provider.yahoo, "fetch", lambda symbol, timeframe: calls.append("Yahoo"))

    result = provider.get("1h")

    assert result.source == "OANDA"
    assert calls == ["OANDA"]


def test_provider_falls_back_to_alpha_before_yahoo(monkeypatch):
    calls = []
    frame = DemoDataSource().fetch("1h", bars=300)

    class MissingOanda:
        configured = False

        def __init__(self, *args):
            pass

        def fetch(self, timeframe):
            raise AssertionError("unconfigured OANDA should not be called")

    monkeypatch.setattr(data_provider_module, "OandaProvider", MissingOanda)
    monkeypatch.setattr(
        data_provider_module, "get_secret",
        lambda name: "alpha-key" if name == "ALPHA_VANTAGE_API_KEY" else None,
    )
    provider = MarketDataProvider(DataSettings())

    def alpha_fetch(timeframe):
        calls.append("Alpha Vantage")
        return frame

    monkeypatch.setattr(provider.alpha, "fetch", alpha_fetch)
    monkeypatch.setattr(
        provider.yahoo, "fetch",
        lambda symbol, timeframe: calls.append(f"Yahoo {symbol}"),
    )

    result = provider.get("1h")

    assert result.source == "Alpha Vantage"
    assert calls == ["Alpha Vantage"]


def test_telegram_alert_is_gated_and_contains_decision_details(monkeypatch):
    signal = Signal(
        signal_type=BUY, timestamp=pd.Timestamp("2025-01-01T11:00:00Z"),
        timeframe="1h", price=3340, entry=3340, stop=3320, target=3380,
        risk_reward=2.0, confidence=92, bias="Bullish", setup_grade="A+",
        regime="Trending Bullish", entry_zone=(3338, 3342),
    )
    sent = {}

    def fake_post(url, **kwargs):
        sent.update(url=url, **kwargs)
        return FakeResponse({"ok": True})

    monkeypatch.setattr("services.telegram_alerts.requests.post", fake_post)
    service = TelegramAlertService()

    assert service.send_signal(signal, "telegram-token", "chat", 80)
    assert "XAUUSD BUY SIGNAL" in sent["json"]["text"]
    assert "Grade: A+" in sent["json"]["text"]
    assert "Market Regime: Trending Bullish" in sent["json"]["text"]
    assert "Generated: 14:00 EAT" in sent["json"]["text"]
    assert not service.send_signal(signal, "telegram-token", "chat", 95)
