"""
Application state, cached resources and the shared analysis pipeline.

Core modules in ``quant/`` are Streamlit-free; this module is the only place
that wires them to Streamlit caching and session state.
"""

from __future__ import annotations

import time
import tempfile
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Optional

import pandas as pd
import streamlit as st

from quant.config import AppSettings, DataSettings, StrategySettings, get_secret
from quant.data import DataUnavailableError, last_bar_is_incomplete
from quant.database import Database
from quant.indicators import MarketSnapshot, TechnicalAnalyzer
from quant.logger import get_logger
from quant.ml_pipeline import MLDatasetBuilder
from quant.signals import Signal, SignalGenerator
from services.data_provider import MarketDataProvider
from services.telegram_alerts import TelegramAlertService

log = get_logger("state")
_fallback_db_dir: Optional[tempfile.TemporaryDirectory] = None
_database_warning: Optional[str] = None


# --------------------------------------------------------------------------- #
# Resources & settings
# --------------------------------------------------------------------------- #
@st.cache_resource(show_spinner=False)
def get_db() -> Database:
    """Single shared database handle (tables auto-created)."""
    global _fallback_db_dir, _database_warning
    try:
        return Database()
    except Exception as exc:
        log.exception("Persistent database could not be initialised; using temporary storage")
        try:
            _fallback_db_dir = tempfile.TemporaryDirectory(prefix="xauusd_quant_assistant_")
            fallback_path = Path(_fallback_db_dir.name) / "trading.db"
            database = Database(fallback_path)
        except Exception as fallback_exc:
            log.exception("Temporary database fallback could not be initialised")
            raise RuntimeError("Neither the configured nor temporary database is available.") \
                from fallback_exc
        _database_warning = (
            f"Persistent database unavailable ({exc}). Using temporary storage; "
            "journal and settings changes will be lost when this process exits."
        )
        return database


def get_database_warning() -> Optional[str]:
    """Return a warning when the app is using its temporary database fallback."""
    return _database_warning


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
            "note": md.note, "fetched_at": md.fetched_at.isoformat(), "spread": md.spread}
    return md.df, meta


@st.cache_data(show_spinner=False, max_entries=16)
def _analyze(df: pd.DataFrame, timeframe: str, strategy_cfg: dict, spread: Optional[float],
             max_spread: float) -> pd.DataFrame:
    strat = StrategySettings(**strategy_cfg)
    ind = TechnicalAnalyzer(strat).compute(df)
    return SignalGenerator(strat).compute(ind, timeframe, spread, max_spread)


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
    spread: Optional[float]
    spread_limit: float

    @property
    def source_label(self) -> str:
        return f"{self.source} ({self.symbol})"


def load_analysis(timeframe: str) -> Optional[Analysis]:
    """Fetch data, run indicators and signals, log signals, update ML dataset."""
    settings = get_settings()
    ttl = max(int(settings.data.cache_ttl_seconds), 30)
    try:
        with st.spinner("Loading XAUUSD market data…"):
            df, meta = _fetch_market(timeframe, asdict(settings.data), int(time.time() // ttl))
            sig_df = _analyze(
                df, timeframe, asdict(settings.strategy), meta["spread"],
                settings.data.max_spread,
            )
    except DataUnavailableError as exc:
        st.warning("**Could not load market data from any source.**\n\n"
                 f"Details: {exc}\n\nCheck your internet connection, add an Alpha Vantage "
                 "key in secrets, or enable Demo mode in Settings to explore the app. "
                 "Pages that do not need live data remain available.")
        return None
    except Exception as exc:
        log.exception("Analysis failed")
        st.warning(f"Market analysis is temporarily unavailable: {exc}")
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
        spread=meta["spread"], spread_limit=settings.data.max_spread,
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
            inserted = db.log_signal(
                s.timestamp.isoformat(), a.timeframe, s.signal_type, s.entry, s.stop,
                s.target, s.risk_reward, s.confidence, s.reasoning, a.source_label,
                s.setup_grade, s.regime, s.spread,
                str(a.closed_df["session"].iloc[-1]),
            )
            if inserted and settings.alerts.telegram_enabled:
                token = get_secret("TELEGRAM_BOT_TOKEN")
                chat_id = get_secret("TELEGRAM_CHAT_ID")
                if not token or not chat_id:
                    st.warning("Telegram alerts are enabled but bot token/chat ID are missing. "
                               "Configure TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID in secrets.")
                else:
                    alert_key = f"{s.timestamp.isoformat()}:{a.timeframe}:{s.signal_type}"
                    if db.claim_telegram_alert(alert_key):
                        try:
                            sent = TelegramAlertService().send_signal(
                                s, token, chat_id, s.minimum_confidence,
                            )
                        except Exception:
                            log.exception("Telegram alert processing failed")
                            sent = False
                        db.finish_telegram_alert(alert_key, "sent" if sent else "failed")
                        if not sent:
                            st.warning("Telegram alert could not be delivered; see application "
                                       "logs for the failure status.")
    except Exception as exc:
        log.warning("Signal logging failed: %s", exc)
    try:
        if settings.ml.auto_save and not a.is_demo:
            MLDatasetBuilder(settings.ml.future_return_horizon, db).build_and_save(
                a.closed_df, a.timeframe, a.source_label, a.spread)
    except Exception as exc:
        log.warning("ML dataset save failed: %s", exc)


def refresh_data() -> None:
    """Clear cached market data so the next run refetches."""
    _fetch_market.clear()
    _analyze.clear()
