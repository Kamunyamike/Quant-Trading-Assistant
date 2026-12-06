"""Smoke-test every page of the Streamlit app in demo mode (no network)."""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

import pytest

os.environ.setdefault("XAUUSD_DB_PATH", str(Path(tempfile.mkdtemp()) / "app_test.db"))

from streamlit.testing.v1 import AppTest  # noqa: E402

from quant.config import AppSettings  # noqa: E402
from quant.data import DataUnavailableError  # noqa: E402
from ui.state import _analyze, _fetch_market  # noqa: E402
from services.data_provider import MarketDataProvider  # noqa: E402

APP = str(Path(__file__).resolve().parent.parent / "app.py")
PAGES = ["📊 Dashboard", "🎯 Signals", "🧮 Risk Calculator", "🔁 Backtesting",
         "📓 Trade Journal", "⚙️ Settings", "ℹ️ About"]


def _demo_app(timeframe: str = "1h") -> AppTest:
    at = AppTest.from_file(APP, default_timeout=60)
    s = AppSettings()
    s.data.demo_mode = True
    s.default_timeframe = timeframe
    at.session_state["settings"] = s
    return at


@pytest.mark.parametrize("page", PAGES)
def test_page_renders(page):
    at = _demo_app()
    at.session_state["nav"] = page
    at.run()
    assert not at.exception, at.exception
    assert not at.error, [e.value for e in at.error]


@pytest.mark.parametrize("tf", ["15m", "4h", "1d"])
def test_dashboard_timeframes(tf):
    at = _demo_app(tf)
    at.run()
    assert not at.exception and not at.error


def test_backtest_button():
    at = _demo_app()
    at.session_state["nav"] = "🔁 Backtesting"
    at.run()
    run_btn = next(b for b in at.button if "Run backtest" in b.label)
    run_btn.click().run()
    assert not at.exception, at.exception
    assert not at.error, [e.value for e in at.error]
    assert any("Results" in m.value for m in at.markdown)


@pytest.mark.parametrize("page", [
    "📊 Dashboard", "🎯 Signals", "🧮 Risk Calculator", "🔁 Backtesting",
])
def test_market_data_failure_does_not_break_page(monkeypatch, page):
    def unavailable(self, timeframe):
        raise DataUnavailableError("No market data source is available.")

    monkeypatch.setattr(MarketDataProvider, "get", unavailable)
    _fetch_market.clear()
    _analyze.clear()

    at = AppTest.from_file(APP, default_timeout=60)
    at.session_state["settings"] = AppSettings()
    at.session_state["nav"] = page
    at.run()

    assert not at.exception, at.exception
    assert not at.error, [e.value for e in at.error]
    assert any("Could not load market data" in warning.value for warning in at.warning)
