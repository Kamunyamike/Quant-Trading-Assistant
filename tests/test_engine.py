"""Unit tests for the core engine (run with: pytest -q). No network required."""

from __future__ import annotations

from datetime import datetime, timezone

import numpy as np
import pandas as pd
import pytest

from quant.backtest import Backtester
from quant.config import AppSettings, BacktestSettings, RiskSettings, StrategySettings
from quant.data import DemoDataSource, filter_date_range, normalize_ohlcv, resample_ohlcv
from quant.database import Database
from quant.indicators import TechnicalAnalyzer
from quant.ml_pipeline import MLDatasetBuilder
from quant.risk import RiskCalculator
from quant.sessions import current_session
from quant.signals import BUY, SELL, SignalGenerator, confidence_label


@pytest.fixture(scope="module")
def sig_df() -> pd.DataFrame:
    df = DemoDataSource().fetch("1h")
    s = StrategySettings()
    return SignalGenerator(s).compute(TechnicalAnalyzer(s).compute(df), "1h")


def test_normalize_handles_multiindex_and_naive_index():
    idx = pd.date_range("2024-01-01", periods=3, freq="h")
    df = pd.DataFrame([[1, 2, 0.5, 1.5, 10]] * 3, index=idx,
                      columns=pd.MultiIndex.from_product([["Open", "High", "Low", "Close",
                                                           "Volume"], ["GC=F"]]))
    out = normalize_ohlcv(df)
    assert list(out.columns) == ["open", "high", "low", "close", "volume"]
    assert str(out.index.tz) == "UTC"


def test_resample_4h():
    df = DemoDataSource().fetch("1h", bars=400)
    out = resample_ohlcv(df, "4h")
    assert len(out) <= len(df) / 4 + 2
    assert (out["high"] >= out["low"]).all()


def test_indicators_columns_and_ranges(sig_df):
    for col in ["ema_fast", "ema_slow", "rsi", "atr", "adx", "momentum_score",
                "volatility_score", "regime", "trend"]:
        assert col in sig_df
    valid = sig_df.dropna(subset=["rsi", "adx", "volatility_score"])
    assert valid["rsi"].between(0, 100).all()
    assert valid["momentum_score"].between(-100, 100).all()
    assert set(valid["trend"]) <= {"Bullish", "Bearish", "Neutral"}


def test_signals_obey_all_rules(sig_df):
    buys = sig_df[sig_df["buy_signal"]]
    sells = sig_df[sig_df["sell_signal"]]
    assert len(buys) + len(sells) > 0
    assert (buys["ema_fast"] > buys["ema_slow"]).all()
    assert (buys["close"] > buys["ema_slow"]).all()
    assert (buys["rsi"] > 50).all() and (buys["adx"] > 25).all()
    assert (buys["buy_rr"] >= 2 - 1e-9).all()
    assert (buys["buy_stop"] < buys["close"]).all() and (buys["buy_target"] > buys["close"]).all()
    assert (sells["ema_fast"] < sells["ema_slow"]).all()
    assert (sells["rsi"] < 50).all()
    assert (sells["sell_stop"] > sells["close"]).all()
    assert not (sig_df["buy_signal"] & sig_df["sell_signal"]).any()


def test_confidence_bounds(sig_df):
    for side in ("buy", "sell"):
        assert sig_df[f"{side}_conf"].between(0, 100).all()
    assert confidence_label(30) == "Weak"
    assert confidence_label(55) == "Medium"
    assert confidence_label(85) == "Strong"


def test_latest_signal_consistent(sig_df):
    gen = SignalGenerator(StrategySettings())
    last_buy = sig_df.index[sig_df["buy_signal"]][-1]
    sig = gen.latest(sig_df.loc[:last_buy], "1h")
    assert sig.signal_type == BUY
    assert sig.stop < sig.entry < sig.target
    assert sig.risk_reward >= 2
    assert "rules passed" in sig.reasoning
    assert sig.status == "Buy Setup"
    if sig_df["sell_signal"].any():
        last_sell = sig_df.index[sig_df["sell_signal"]][-1]
        s2 = gen.latest(sig_df.loc[:last_sell], "1h")
        assert s2.signal_type == SELL and s2.target < s2.entry < s2.stop


def test_risk_calculator_example():
    calc = RiskCalculator(RiskSettings())
    r = calc.calculate(10_000, 1, 3340, 3320, 3380)
    assert r.direction == "BUY"
    assert r.max_loss == pytest.approx(100)
    assert r.position_oz == pytest.approx(5)
    assert r.lot_size == pytest.approx(0.05)
    assert r.risk_reward == pytest.approx(2)
    assert r.reward == pytest.approx(200)
    sell = calc.calculate(10_000, 1, 3340, 3360, 3300)
    assert sell.direction == "SELL" and sell.risk_reward == pytest.approx(2)
    with pytest.raises(ValueError):
        calc.calculate(10_000, 1, 3340, 3340)


def test_risk_lot_rounds_down():
    r = RiskCalculator(RiskSettings()).calculate(10_000, 1, 3000, 2987, None)
    assert r.lot_size == pytest.approx(0.07)   # exact 0.0769
    assert r.actual_risk <= r.max_loss


def test_backtest_runs_and_metrics_consistent(sig_df):
    res = Backtester(BacktestSettings()).run(sig_df)
    m = res.metrics
    assert m["number_of_trades"] == len(res.trades) > 0
    assert m["final_equity"] == pytest.approx(10_000 + res.trades["pnl"].sum(), abs=0.05)
    assert 0 <= m["win_rate"] <= 100
    assert m["max_drawdown_pct"] <= 0
    # one position at a time: entries never overlap previous exits
    t = res.trades
    assert (t["entry_time"].iloc[1:].values >= t["exit_time"].iloc[:-1].values).all()
    assert not res.monthly_returns.empty


def test_backtest_stop_first_when_both_hit():
    idx = pd.date_range("2024-01-01", periods=3, freq="h", tz="UTC")
    df = pd.DataFrame({
        "open": [100, 100, 100], "high": [101, 120, 101], "low": [99, 80, 99],
        "close": [100, 100, 100], "buy_signal": [True, False, False],
        "sell_signal": [False] * 3, "buy_stop": [95] * 3, "buy_target": [110] * 3,
        "sell_stop": [0] * 3, "sell_target": [0] * 3, "buy_conf": [80] * 3,
        "sell_conf": [0] * 3, "session": ["London"] * 3}, index=idx)
    res = Backtester(BacktestSettings(spread=0)).run(df)
    assert res.trades.iloc[0]["exit_reason"] == "Stop"
    assert res.trades.iloc[0]["r_multiple"] == pytest.approx(-1)


def test_sessions():
    assert current_session(datetime(2024, 7, 10, 13, 0, tzinfo=timezone.utc)) == \
        "London/NY Overlap"
    assert current_session(datetime(2024, 7, 10, 2, 0, tzinfo=timezone.utc)) == "Asian"
    assert current_session(datetime(2024, 7, 10, 9, 0, tzinfo=timezone.utc)) == "London"
    assert current_session(datetime(2024, 7, 10, 18, 0, tzinfo=timezone.utc)) == "New York"
    assert current_session(datetime(2024, 7, 13, 12, 0, tzinfo=timezone.utc)) == "Closed"


def test_filter_date_range():
    df = DemoDataSource().fetch("1d", bars=500)
    start, end = df.index[100].date(), df.index[200].date()
    out, _ = filter_date_range(df, start, end)
    assert out.index[0].date() >= start and out.index[-1].date() <= end


def test_database_roundtrip(tmp_path):
    db = Database(tmp_path / "t.db")
    tid = db.add_trade({"date": "2024-01-02", "signal": "BUY", "entry": 2000, "stop": 1990,
                        "target": 2020, "result": "Win", "profit_loss": 50,
                        "emotion": "Calm"})
    db.update_trade(tid, {"notes": "good"})
    df = db.get_trades()
    assert df.iloc[0]["notes"] == "good"
    assert db.import_trades(df) == 1
    assert len(db.get_trades()) == 2
    db.delete_trade(tid)
    assert len(db.get_trades()) == 1
    assert db.log_signal("2024-01-01T00:00", "1h", "BUY", 1, 0.5, 2, 2, 80, "x", "test")
    assert not db.log_signal("2024-01-01T00:00", "1h", "BUY", 1, 0.5, 2, 2, 80, "x", "test")
    db.save_settings("app", AppSettings().to_dict())
    assert AppSettings.from_dict(db.load_settings("app")).strategy.ema_fast == 50


def test_ml_dataset(tmp_path, sig_df):
    db = Database(tmp_path / "m.db")
    b = MLDatasetBuilder(horizon=12, db=db, out_dir=tmp_path)
    feats = b.build_and_save(sig_df, "1h")
    assert {"ema_spread", "rsi", "atr", "adx", "price_change", "volume",
            "future_return"} <= set(feats.columns)
    assert not feats.isna().any().any()
    # label = return 12 bars ahead, no look-ahead in features
    ts = feats.index[0]
    i = sig_df.index.get_loc(ts)
    expected = (sig_df["close"].iloc[i + 12] / sig_df["close"].iloc[i] - 1) * 100
    assert feats["future_return"].iloc[0] == pytest.approx(expected, rel=1e-4)
    b.save(feats, "1h")  # merge path
    assert len(pd.read_csv(b.csv_path("1h"))) == len(feats)
    assert int(db.count_ml_features()["rows"].iloc[0]) == len(feats)


def test_settings_from_dict_ignores_garbage():
    s = AppSettings.from_dict({"strategy": {"ema_fast": "21", "bogus": 1},
                               "default_timeframe": "nope"})
    assert s.strategy.ema_fast == 21 and s.default_timeframe == "1h"
    assert np.isclose(s.strategy.adx_threshold, 25)


def test_yahoo_and_alpha_vantage_parsing(monkeypatch):
    """Mock both sources to verify parsing and the fallback chain without network."""
    import sys
    import types

    from quant import data as data_mod
    from quant.config import DataSettings

    idx = pd.date_range("2024-01-01", periods=400, freq="h", tz="America/New_York")
    yf_frame = pd.DataFrame({"Open": 2000.0, "High": 2001.0, "Low": 1999.0, "Close": 2000.5,
                             "Volume": 10}, index=idx)

    class FakeTicker:
        def __init__(self, sym):
            self.sym = sym

        def history(self, **kw):
            if self.sym == "GC=F":
                raise ConnectionError("blocked")
            return yf_frame

    monkeypatch.setitem(sys.modules, "yfinance", types.SimpleNamespace(Ticker=FakeTicker))
    md = data_mod.MarketDataProvider(DataSettings()).get("1h")
    assert md.symbol == "XAUUSD=X" and len(md.df) == 400
    assert str(md.df.index.tz) == "UTC"

    # Now both Yahoo symbols fail -> Alpha Vantage
    FakeTicker.history = lambda self, **kw: (_ for _ in ()).throw(ConnectionError("x"))
    series = {f"2024-01-{d:02d}": {"1. open": "2000", "2. high": "2010", "3. low": "1990",
                                   "4. close": "2005"} for d in range(1, 29)}
    series.update({f"2023-{m:02d}-{d:02d}": {"1. open": "1900", "2. high": "1910",
                                             "3. low": "1890", "4. close": "1905"}
                   for m in range(1, 13) for d in range(1, 29)})

    class Resp:
        def raise_for_status(self):
            pass

        def json(self):
            return {"Time Series FX (Daily)": series}

    monkeypatch.setattr(data_mod.requests, "get", lambda *a, **k: Resp())
    monkeypatch.setattr(data_mod, "get_secret", lambda name: "demo-key")
    md = data_mod.MarketDataProvider(DataSettings()).get("1d")
    assert md.source == "Alpha Vantage" and (md.df["volume"] == 0).all()
    assert md.df.index.is_monotonic_increasing
