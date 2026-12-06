"""
Application state, cached resources and the shared analysis pipeline.

Core modules in ``quant/`` are Streamlit-free; this module is the only place
that wires them to Streamlit caching and session state.
"""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass
from datetime import datetime
from typing import Optional

import pandas as pd
import streamlit as st

from quant.config import AppSettings, DataSettings, StrategySettings
from quant.data import DataUnavailableError, MarketDataProvider, last_bar_is_incomplete
from quant.database import Database
from quant.indicators import MarketSnapshot, TechnicalAnalyzer
from quant.logger import get_logger
from quant.ml_pipeline import MLDatasetBuilder
from quant.signals import Signal, SignalGenerator

log = get_logger("state")


# --------------------------------------------------------------------------- #
# Resources & settings
# --------------------------------------------------------------------------- #
@st.cache_resource(show_spinner=False)
def get_db() -> Database:
    """Single shared database handle (tables auto-created)."""
    return Database()


def get_settings() -> AppSettings:
    """Settings for this browser session, loaded from SQLite on first access."""
    if "settings" not in st.session_state:
        try:
            raw = get_db().load_settings("app")
        except Exception as exc:  # pragma: no cover - defensive
            log.error("Could not load settings: %s", exc)
            raw = None
        st.session_state.settings = AppSettings.from_dict(raw)
    return st.session_state.settings


def save_settings(settings: AppSettings) -> None:
    """Persist settings and refresh caches that depend on them."""
    get_db().save_settings("app", settings.to_dict())
    st.session_state.settings = settings
    st.cache_data.clear()


# --------------------------------------------------------------------------- #
# Cached data & analysis
# --------------------------------------------------------------------------- #
@st.cache_data(show_spinner=False, max_entries=16)
def _fetch_market(timeframe: str, data_cfg: dict, time_bucket: int) -> tuple[pd.DataFrame, dict]:
    """Fetch OHLCV data. ``time_bucket`` changes every TTL seconds to expire the cache."""
    md = MarketDataProvider(DataSettings(**data_cfg)).get(timeframe)
    meta = {"source": md.source, "symbol": md.symbol, "is_demo": md.is_demo,
            "note": md.note, "fetched_at": md.fetched_at.isoformat()}
    return md.df, meta


@st.cache_data(show_spinner=False, max_entries=16)
def _analyze(df: pd.DataFrame, timeframe: str, strategy_cfg: dict) -> pd.DataFrame:
    strat = StrategySettings(**strategy_cfg)
    ind = TechnicalAnalyzer(strat).compute(df)
    return SignalGenerator(strat).compute(ind, timeframe)


@dataclass
class Analysis:
    """Everything a page needs about the current market."""

    timeframe: str
    raw: pd.DataFrame
    sig_df: pd.DataFrame          # all bars incl. the forming one
    closed_df: pd.DataFrame       # completed bars only (signals use this)
    signal: Signal
    snapshot: MarketSnapshot
    source: str
    symbol: str
    is_demo: bool
    note: str
    fetched_at: datetime
    last_bar_forming: bool

    @property
    def source_label(self) -> str:
        return f"{self.source} ({self.symbol})"


def load_analysis(timeframe: str, stop_on_error: bool = True) -> Optional[Analysis]:
    """Fetch data, run indicators and signals, log signals, update ML dataset."""
    settings = get_settings()
    ttl = max(int(settings.data.cache_ttl_seconds), 30)
    try:
        with st.spinner("Loading XAUUSD market data…"):
            df, meta = _fetch_market(timeframe, asdict(settings.data), int(time.time() // ttl))
            sig_df = _analyze(df, timeframe, asdict(settings.strategy))
    except DataUnavailableError as exc:
        st.error("**Could not load market data from any source.**\n\n"
                 f"Details: {exc}\n\nCheck your internet connection, add an Alpha Vantage "
                 "key in secrets, or enable Demo mode in Settings to explore the app.")
        if stop_on_error:
            st.stop()
        return None
    except Exception as exc:
        log.exception("Analysis failed")
        st.error(f"Analysis failed: {exc}")
        if stop_on_error:
            st.stop()
        return None

    forming = last_bar_is_incomplete(df, timeframe) and not meta["is_demo"]
    closed = sig_df.iloc[:-1] if forming and len(sig_df) > 1 else sig_df
    strat = settings.strategy
    signal = SignalGenerator(strat).latest(closed, timeframe)
    snapshot = TechnicalAnalyzer(strat).snapshot(sig_df)

    analysis = Analysis(
        timeframe=timeframe, raw=df, sig_df=sig_df, closed_df=closed, signal=signal,
        snapshot=snapshot, source=meta["source"], symbol=meta["symbol"],
        is_demo=meta["is_demo"], note=meta["note"],
        fetched_at=datetime.fromisoformat(meta["fetched_at"]), last_bar_forming=forming,
    )
    _post_process(analysis, settings)
    return analysis


def _post_process(a: Analysis, settings: AppSettings) -> None:
    """Side effects run once per new bar: log signal, save ML dataset."""
    key = f"processed_{a.timeframe}_{a.closed_df.index[-1].isoformat()}_{a.is_demo}"
    if st.session_state.get(key):
        return
    st.session_state[key] = True
    db = get_db()
    try:
        if a.signal.is_trade and not a.is_demo:
            s = a.signal
            db.log_signal(s.timestamp.isoformat(), a.timeframe, s.signal_type, s.entry, s.stop,
                          s.target, s.risk_reward, s.confidence, s.reasoning, a.source_label)
    except Exception as exc:
        log.warning("Signal logging failed: %s", exc)
    try:
        if settings.ml.auto_save and not a.is_demo:
            MLDatasetBuilder(settings.ml.future_return_horizon, db).build_and_save(
                a.closed_df, a.timeframe)
    except Exception as exc:
        log.warning("ML dataset save failed: %s", exc)


def refresh_data() -> None:
    """Clear cached market data so the next run refetches."""
    _fetch_market.clear()
    _analyze.clear()
