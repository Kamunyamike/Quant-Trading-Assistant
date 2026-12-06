"""
SQLite persistence layer.

Tables are created automatically on first use:

* ``trades``       - the trade journal
* ``signals``      - every generated BUY/SELL signal (for performance tracking)
* ``settings``     - user settings (JSON)
* ``ml_features``  - machine-learning training dataset

Works locally and on Streamlit Cloud. NOTE: Streamlit Cloud's disk is
ephemeral - the database is reset whenever the app is rebooted or redeployed.
Use the CSV export / import on the Journal page to keep a permanent copy.
"""

from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Dict, Iterator, Optional

import pandas as pd

from quant.config import DB_PATH, ensure_dirs
from quant.logger import get_logger

log = get_logger("database")

JOURNAL_COLUMNS = [
    "trade_id", "date", "signal", "setup", "session", "entry", "stop", "target",
    "exit_price", "lot_size", "result", "profit_loss", "notes", "emotion", "confidence",
    "setup_grade", "market_regime", "spread", "risk_reward", "source",
]

SCHEMA = """
CREATE TABLE IF NOT EXISTS trades (
    trade_id     INTEGER PRIMARY KEY AUTOINCREMENT,
    date         TEXT NOT NULL,
    signal       TEXT NOT NULL CHECK (signal IN ('BUY','SELL')),
    setup        TEXT DEFAULT 'EMA50 Pullback',
    session      TEXT,
    entry        REAL NOT NULL,
    stop         REAL NOT NULL,
    target       REAL,
    exit_price   REAL,
    lot_size     REAL,
    result       TEXT DEFAULT 'Open',
    profit_loss  REAL DEFAULT 0,
    notes        TEXT,
    emotion      TEXT,
    confidence   REAL,
    setup_grade  TEXT,
    market_regime TEXT,
    spread       REAL,
    risk_reward  REAL,
    source       TEXT,
    created_at   TEXT DEFAULT CURRENT_TIMESTAMP
);
CREATE TABLE IF NOT EXISTS signals (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    bar_time     TEXT NOT NULL,
    timeframe    TEXT NOT NULL,
    signal       TEXT NOT NULL,
    entry        REAL, stop REAL, target REAL, risk_reward REAL,
    confidence   REAL, reasoning TEXT, source TEXT, setup_grade TEXT,
    market_regime TEXT, spread REAL, session TEXT,
    created_at   TEXT DEFAULT CURRENT_TIMESTAMP,
    UNIQUE (bar_time, timeframe, signal)
);
CREATE TABLE IF NOT EXISTS settings (
    key          TEXT PRIMARY KEY,
    value        TEXT NOT NULL,
    updated_at   TEXT DEFAULT CURRENT_TIMESTAMP
);
CREATE TABLE IF NOT EXISTS ml_features (
    timestamp     TEXT NOT NULL,
    timeframe     TEXT NOT NULL,
    close         REAL, ema_spread REAL, rsi REAL, atr REAL, adx REAL,
    price_change  REAL, volume REAL, future_return REAL, horizon INTEGER,
    signal_score REAL, setup_grade TEXT, outcome TEXT, market_regime TEXT,
    session TEXT, data_source TEXT, spread REAL,
    PRIMARY KEY (timestamp, timeframe)
);
CREATE TABLE IF NOT EXISTS telegram_alerts (
    signal_key TEXT PRIMARY KEY,
    status TEXT NOT NULL,
    created_at TEXT DEFAULT CURRENT_TIMESTAMP,
    error TEXT
);
"""


class Database:
    """Thin, thread-safe wrapper around SQLite (one connection per operation)."""

    def __init__(self, path: Optional[Path] = None) -> None:
        if path is None:
            ensure_dirs()
            path = DB_PATH
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    @contextmanager
    def connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self.path, timeout=10, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def _init_schema(self) -> None:
        with self.connect() as conn:
            conn.executescript(SCHEMA)
            self._migrate_schema(conn)
        log.info("Database ready at %s", self.path)

    @staticmethod
    def _migrate_schema(conn: sqlite3.Connection) -> None:
        """Add V2 fields to existing V1 databases without dropping user data."""
        additions = {
            "trades": {
                "confidence": "REAL", "setup_grade": "TEXT", "market_regime": "TEXT",
                "spread": "REAL", "risk_reward": "REAL", "source": "TEXT",
            },
            "signals": {
                "setup_grade": "TEXT", "market_regime": "TEXT", "spread": "REAL",
                "session": "TEXT",
            },
            "ml_features": {
                "signal_score": "REAL", "setup_grade": "TEXT", "outcome": "TEXT",
                "market_regime": "TEXT", "session": "TEXT", "data_source": "TEXT",
                "spread": "REAL",
            },
        }
        for table, columns in additions.items():
            present = {row["name"] for row in conn.execute(f"PRAGMA table_info({table})")}
            for name, sql_type in columns.items():
                if name not in present:
                    conn.execute(f"ALTER TABLE {table} ADD COLUMN {name} {sql_type}")

    # ------------------------------------------------------------------ #
    # Journal
    # ------------------------------------------------------------------ #
    def add_trade(self, trade: Dict[str, Any]) -> int:
        cols = [c for c in JOURNAL_COLUMNS if c != "trade_id" and c in trade]
        sql = f"INSERT INTO trades ({', '.join(cols)}) VALUES ({', '.join('?' * len(cols))})"
        with self.connect() as conn:
            cur = conn.execute(sql, [trade[c] for c in cols])
            return int(cur.lastrowid)

    def update_trade(self, trade_id: int, updates: Dict[str, Any]) -> None:
        cols = [c for c in JOURNAL_COLUMNS if c != "trade_id" and c in updates]
        if not cols:
            return
        sql = f"UPDATE trades SET {', '.join(f'{c} = ?' for c in cols)} WHERE trade_id = ?"
        with self.connect() as conn:
            conn.execute(sql, [updates[c] for c in cols] + [trade_id])

    def delete_trade(self, trade_id: int) -> None:
        with self.connect() as conn:
            conn.execute("DELETE FROM trades WHERE trade_id = ?", (trade_id,))

    def get_trades(self) -> pd.DataFrame:
        with self.connect() as conn:
            df = pd.read_sql_query(
                f"SELECT {', '.join(JOURNAL_COLUMNS)} FROM trades ORDER BY date DESC, "
                "trade_id DESC", conn)
        return df

    def import_trades(self, df: pd.DataFrame) -> int:
        """Import journal rows from a CSV export. Returns rows imported."""
        required = {"date", "signal", "entry", "stop"}
        missing = required - set(df.columns)
        if missing:
            raise ValueError(f"CSV is missing required columns: {sorted(missing)}")
        count = 0
        for rec in df.to_dict(orient="records"):
            rec = {k: (None if pd.isna(v) else v) for k, v in rec.items()
                   if k in JOURNAL_COLUMNS and k != "trade_id"}
            rec["signal"] = str(rec["signal"]).upper()
            if rec["signal"] not in ("BUY", "SELL"):
                continue
            self.add_trade(rec)
            count += 1
        return count

    # ------------------------------------------------------------------ #
    # Signals log
    # ------------------------------------------------------------------ #
    def log_signal(self, bar_time: str, timeframe: str, signal: str, entry: float,
                   stop: float, target: float, rr: float, confidence: float,
                   reasoning: str, source: str, setup_grade: Optional[str] = None,
                   market_regime: Optional[str] = None, spread: Optional[float] = None,
                   session: Optional[str] = None) -> bool:
        """Insert a signal once per bar. Returns True if it was new."""
        with self.connect() as conn:
            cur = conn.execute(
                "INSERT OR IGNORE INTO signals (bar_time, timeframe, signal, entry, stop, "
                "target, risk_reward, confidence, reasoning, source, setup_grade, "
                "market_regime, spread, session) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (bar_time, timeframe, signal, entry, stop, target, rr, confidence,
                 reasoning, source, setup_grade, market_regime, spread, session))
            return cur.rowcount > 0

    def get_signals(self, limit: int = 200) -> pd.DataFrame:
        with self.connect() as conn:
            return pd.read_sql_query(
                "SELECT bar_time, timeframe, signal, entry, stop, target, risk_reward, "
                "confidence, setup_grade, market_regime, spread, session, source, created_at "
                "FROM signals ORDER BY bar_time DESC LIMIT ?",
                conn, params=(limit,))

    def get_signal_summary(self, since: str) -> Dict[str, Any]:
        """Return all-time latest signal and 30-day A+ counts."""
        with self.connect() as conn:
            row = conn.execute(
                "SELECT MAX(bar_time) AS last_signal, "
                "MAX(CASE WHEN setup_grade = 'A+' THEN bar_time END) AS last_a_plus, "
                "SUM(CASE WHEN setup_grade = 'A+' AND bar_time >= ? THEN 1 ELSE 0 END) "
                "AS a_plus_30d FROM signals", (since,),
            ).fetchone()
        return dict(row) if row else {"last_signal": None, "last_a_plus": None, "a_plus_30d": 0}

    def claim_telegram_alert(self, signal_key: str) -> bool:
        """Claim a unique signal alert so Streamlit reruns cannot send duplicates."""
        with self.connect() as conn:
            cur = conn.execute(
                "INSERT OR IGNORE INTO telegram_alerts (signal_key, status) VALUES (?, 'pending')",
                (signal_key,),
            )
        return cur.rowcount > 0

    def finish_telegram_alert(self, signal_key: str, status: str,
                              error: Optional[str] = None) -> None:
        if status not in {"sent", "failed"}:
            raise ValueError(f"Unknown Telegram alert status: {status}")
        with self.connect() as conn:
            conn.execute(
                "UPDATE telegram_alerts SET status = ?, error = ? WHERE signal_key = ?",
                (status, error[:500] if error else None, signal_key),
            )

    # ------------------------------------------------------------------ #
    # Settings
    # ------------------------------------------------------------------ #
    def save_settings(self, key: str, value: Dict[str, Any]) -> None:
        with self.connect() as conn:
            conn.execute(
                "INSERT INTO settings (key, value, updated_at) VALUES (?, ?, CURRENT_TIMESTAMP) "
                "ON CONFLICT(key) DO UPDATE SET value = excluded.value, "
                "updated_at = CURRENT_TIMESTAMP", (key, json.dumps(value)))

    def load_settings(self, key: str) -> Optional[Dict[str, Any]]:
        with self.connect() as conn:
            row = conn.execute("SELECT value FROM settings WHERE key = ?", (key,)).fetchone()
        if not row:
            return None
        try:
            return json.loads(row["value"])
        except json.JSONDecodeError:
            log.warning("Corrupt settings for key %s - using defaults", key)
            return None

    # ------------------------------------------------------------------ #
    # ML features
    # ------------------------------------------------------------------ #
    def upsert_ml_features(self, df: pd.DataFrame, timeframe: str) -> int:
        if df.empty:
            return 0
        columns = (
            "close", "ema_spread", "rsi", "atr", "adx", "price_change", "volume",
            "future_return", "horizon", "signal_score", "setup_grade", "outcome",
            "market_regime", "session", "data_source", "spread",
        )
        rows = [
            (ts.isoformat(), timeframe, *(
                int(row[name]) if name == "horizon" and pd.notna(row.get(name))
                else (None if pd.isna(row.get(name)) else row.get(name))
                for name in columns
            ))
            for ts, row in df.iterrows()
        ]
        with self.connect() as conn:
            conn.executemany(
                "INSERT OR REPLACE INTO ml_features (timestamp, timeframe, close, ema_spread, "
                "rsi, atr, adx, price_change, volume, future_return, horizon, signal_score, "
                "setup_grade, outcome, market_regime, session, data_source, spread) "
                "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)", rows)
        return len(rows)

    def count_ml_features(self) -> pd.DataFrame:
        with self.connect() as conn:
            return pd.read_sql_query(
                "SELECT timeframe, COUNT(*) AS rows, MIN(timestamp) AS first, "
                "MAX(timestamp) AS last FROM ml_features GROUP BY timeframe", conn)

    def clear_table(self, table: str) -> None:
        if table not in {"trades", "signals", "ml_features", "settings"}:
            raise ValueError(f"Unknown table {table}")
        with self.connect() as conn:
            conn.execute(f"DELETE FROM {table}")
