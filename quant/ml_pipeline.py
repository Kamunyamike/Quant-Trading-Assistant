"""
Machine-learning dataset preparation (no models yet).

Builds a clean feature table from indicator data and stores it both as a
CSV file (``data/ml/xauusd_<tf>_features.csv``) and in the SQLite
``ml_features`` table, merging with previously saved rows so the dataset
grows over time.

Features
--------
ema_spread     (EMA50 - EMA200) / close, in %
rsi            RSI14
atr            ATR14 in USD
adx            ADX14
price_change   1-bar % change
volume         bar volume (0 when the source has none)
future_return  % return ``horizon`` bars ahead  <- the training label

Rows whose future return is not yet known are excluded, so there is no
look-ahead leakage in stored data.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from quant.config import ML_DIR, ensure_dirs
from quant.database import Database
from quant.logger import get_logger
from quant.signals import setup_grade

log = get_logger("ml")

FEATURE_COLUMNS = [
    "close", "ema_spread", "rsi", "atr", "adx", "price_change", "volume",
    "signal_score", "setup_grade", "outcome", "future_return", "horizon",
    "market_regime", "session", "data_source", "spread",
]


class MLDatasetBuilder:
    """Generates and persists the ML training dataset."""

    def __init__(self, horizon: int = 12, db: Optional[Database] = None,
                 out_dir: Optional[Path] = None) -> None:
        if horizon < 1:
            raise ValueError("Horizon must be >= 1 bar.")
        self.horizon = horizon
        self.db = db
        self.out_dir = Path(out_dir) if out_dir else ML_DIR

    def build(self, df_ind: pd.DataFrame, source: str = "unknown",
              spread: Optional[float] = None) -> pd.DataFrame:
        """Return the feature table for an indicator DataFrame."""
        feats = pd.DataFrame(index=df_ind.index)
        feats["close"] = df_ind["close"]
        feats["ema_spread"] = df_ind["ema_spread"]
        feats["rsi"] = df_ind["rsi"]
        feats["atr"] = df_ind["atr"]
        feats["adx"] = df_ind["adx"]
        feats["price_change"] = df_ind["close"].pct_change() * 100
        feats["volume"] = df_ind["volume"].fillna(0.0)
        feats["future_return"] = (df_ind["close"].shift(-self.horizon) / df_ind["close"]
                                  - 1) * 100
        feats["horizon"] = self.horizon
        if {"buy_conf", "sell_conf"} <= set(df_ind.columns):
            buy_score = df_ind["buy_conf"]
            sell_score = df_ind["sell_conf"]
            feats["signal_score"] = pd.concat([buy_score, sell_score], axis=1).max(axis=1)
            direction = pd.Series(
                (buy_score >= sell_score).map({True: 1.0, False: -1.0}),
                index=df_ind.index,
            )
        else:
            feats["signal_score"] = 0.0
            direction = pd.Series(1.0, index=df_ind.index)
        feats["setup_grade"] = feats["signal_score"].map(setup_grade)
        signed_return = feats["future_return"] * direction
        feats["outcome"] = np.select(
            [signed_return > 0, signed_return < 0],
            ["Win", "Loss"], default="Flat",
        )
        feats["market_regime"] = df_ind.get(
            "regime", pd.Series("Unknown", index=df_ind.index))
        feats["session"] = df_ind.get(
            "session", pd.Series("Unknown", index=df_ind.index))
        feats["data_source"] = source
        feats["spread"] = spread
        required = [
            "close", "ema_spread", "rsi", "atr", "adx", "price_change",
            "future_return", "signal_score",
        ]
        feats = feats.dropna(subset=required)
        feats.index.name = "timestamp"
        return feats.round(6)

    def csv_path(self, timeframe: str) -> Path:
        return self.out_dir / f"xauusd_{timeframe}_features.csv"

    def save(self, feats: pd.DataFrame, timeframe: str) -> Path:
        """Merge with any existing CSV, de-duplicate by timestamp, and save."""
        ensure_dirs()
        self.out_dir.mkdir(parents=True, exist_ok=True)
        path = self.csv_path(timeframe)
        combined = feats
        if path.exists():
            try:
                old = pd.read_csv(path, index_col="timestamp", parse_dates=True)
                old.index = pd.to_datetime(old.index, utc=True)
                old = old[old["horizon"] == self.horizon] if "horizon" in old else old
                combined = pd.concat([old, feats])
                combined = combined[~combined.index.duplicated(keep="last")].sort_index()
            except Exception as exc:
                log.warning("Could not merge existing dataset (%s); overwriting.", exc)
        combined.to_csv(path)
        if self.db is not None:
            self.db.upsert_ml_features(feats, timeframe)
        log.info("ML dataset saved: %s (%d rows)", path.name, len(combined))
        return path

    def build_and_save(self, df_ind: pd.DataFrame, timeframe: str,
                       source: str = "unknown", spread: Optional[float] = None) -> pd.DataFrame:
        feats = self.build(df_ind, source, spread)
        self.save(feats, timeframe)
        return feats
