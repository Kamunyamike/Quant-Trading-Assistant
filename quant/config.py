"""
Configuration management for the XAUUSD Quant Trading Assistant.

All tunable parameters live in typed dataclasses with safe defaults.
User overrides are persisted in SQLite (see ``quant.database``) and merged
on top of these defaults at runtime. API keys are NEVER stored here: they are
read from Streamlit secrets or environment variables only.
"""

from __future__ import annotations

import os
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any, Dict, Optional

# --------------------------------------------------------------------------- #
# Paths
# --------------------------------------------------------------------------- #
PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent
DATA_DIR: Path = PROJECT_ROOT / "data"
ML_DIR: Path = DATA_DIR / "ml"
DB_PATH: Path = Path(os.environ.get("XAUUSD_DB_PATH", DATA_DIR / "trading.db"))

APP_NAME: str = "XAUUSD Quant Trading Assistant"
APP_VERSION: str = "1.0.0"

# --------------------------------------------------------------------------- #
# Timeframes
# --------------------------------------------------------------------------- #
# Yahoo Finance intraday limits: 15m -> last 60 days, 1h -> last 730 days.
TIMEFRAMES: Dict[str, Dict[str, Any]] = {
    "15m": {"yf_interval": "15m", "lookback_days": 59, "resample": None,
            "minutes": 15, "av_interval": "15min", "label": "15 Minutes"},
    "1h": {"yf_interval": "1h", "lookback_days": 729, "resample": None,
           "minutes": 60, "av_interval": "60min", "label": "1 Hour"},
    "4h": {"yf_interval": "1h", "lookback_days": 729, "resample": "4h",
           "minutes": 240, "av_interval": "60min", "label": "4 Hours"},
    "1d": {"yf_interval": "1d", "lookback_days": 365 * 15, "resample": None,
           "minutes": 1440, "av_interval": None, "label": "Daily"},
}
DEFAULT_TIMEFRAME: str = "1h"


# --------------------------------------------------------------------------- #
# Settings dataclasses
# --------------------------------------------------------------------------- #
@dataclass
class DataSettings:
    """Market data configuration."""

    yahoo_symbol: str = "GC=F"          # COMEX gold futures (closest free proxy for XAUUSD)
    fallback_yahoo_symbol: str = "XAUUSD=X"
    use_alpha_vantage_fallback: bool = True
    demo_mode: bool = False             # synthetic data, for offline testing ONLY
    cache_ttl_seconds: int = 300
    display_timezone: str = "UTC"


@dataclass
class StrategySettings:
    """Indicator and signal-rule parameters."""

    ema_fast: int = 50
    ema_slow: int = 200
    rsi_period: int = 14
    atr_period: int = 14
    adx_period: int = 14
    adx_threshold: float = 25.0
    rsi_midline: float = 50.0
    pullback_atr_mult: float = 1.0      # |close - EMA50| <= mult * ATR
    swing_lookback: int = 10            # bars used to find the protective swing
    stop_buffer_atr: float = 0.25       # extra buffer beyond swing point
    stop_min_atr: float = 1.0           # stop is never tighter than this
    stop_max_atr: float = 3.0           # stop is never wider than this
    target_atr_mult: float = 3.0        # take-profit distance in ATR
    min_risk_reward: float = 2.0
    min_confidence: float = 0.0         # optional extra filter (0 = disabled)
    volatility_lookback: int = 100      # bars used for ATR percentile


@dataclass
class RiskSettings:
    """Default account and risk parameters."""

    account_size: float = 10_000.0
    risk_percent: float = 1.0
    contract_size_oz: float = 100.0     # 1 standard lot of XAUUSD = 100 oz at most brokers
    min_lot: float = 0.01
    lot_step: float = 0.01
    spread: float = 0.30                # typical round-trip cost in USD per oz


@dataclass
class BacktestSettings:
    """Backtest engine defaults."""

    initial_capital: float = 10_000.0
    risk_percent: float = 1.0
    compounding: bool = True
    spread: float = 0.30
    max_bars_in_trade: int = 0          # 0 = unlimited


@dataclass
class MLSettings:
    """Machine-learning dataset preparation."""

    future_return_horizon: int = 12     # bars ahead used as the label
    auto_save: bool = True


@dataclass
class AppSettings:
    """Root settings object."""

    data: DataSettings = field(default_factory=DataSettings)
    strategy: StrategySettings = field(default_factory=StrategySettings)
    risk: RiskSettings = field(default_factory=RiskSettings)
    backtest: BacktestSettings = field(default_factory=BacktestSettings)
    ml: MLSettings = field(default_factory=MLSettings)
    default_timeframe: str = DEFAULT_TIMEFRAME

    # ------------------------------------------------------------------ #
    def to_dict(self) -> Dict[str, Any]:
        """Serialise to a plain nested dict."""
        return asdict(self)

    @classmethod
    def from_dict(cls, raw: Optional[Dict[str, Any]]) -> "AppSettings":
        """Build settings from a (possibly partial) dict, ignoring unknown keys."""
        raw = raw or {}
        settings = cls()
        section_types = {
            "data": DataSettings, "strategy": StrategySettings, "risk": RiskSettings,
            "backtest": BacktestSettings, "ml": MLSettings,
        }
        for name, section_cls in section_types.items():
            section_raw = raw.get(name) or {}
            current = getattr(settings, name)
            for f in fields(section_cls):
                if f.name in section_raw:
                    default_val = getattr(current, f.name)
                    try:
                        value = type(default_val)(section_raw[f.name])
                    except (TypeError, ValueError):
                        value = default_val
                    setattr(current, f.name, value)
        tf = raw.get("default_timeframe")
        if tf in TIMEFRAMES:
            settings.default_timeframe = tf
        return settings


# --------------------------------------------------------------------------- #
# Secrets
# --------------------------------------------------------------------------- #
def get_secret(name: str) -> Optional[str]:
    """
    Read a secret from Streamlit secrets first, then from environment variables.

    Keys are never hard-coded. Configure them in ``.streamlit/secrets.toml``
    locally, or in the Streamlit Cloud "Secrets" panel.
    """
    try:
        import streamlit as st  # local import keeps core modules Streamlit-free

        if name in st.secrets:
            value = str(st.secrets[name]).strip()
            if value:
                return value
    except Exception:  # secrets file absent or not running under Streamlit
        pass
    value = os.environ.get(name, "").strip()
    return value or None


def ensure_dirs() -> None:
    """Create runtime data directories if they do not exist."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    ML_DIR.mkdir(parents=True, exist_ok=True)
