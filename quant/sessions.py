"""
Trading-session detection (DST-aware).

Sessions are defined in local exchange time so that daylight-saving
changes are handled automatically:

* London:   08:00-17:00 Europe/London
* New York: 08:00-17:00 America/New_York
* Asian:    any other time the gold market is open (Sydney/Tokyo/Singapore)

Gold (spot & COMEX) is closed from Friday 17:00 New York until Sunday 18:00
New York, plus a daily maintenance break 17:00-18:00 New York.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Optional

import numpy as np
import pandas as pd

SESSION_SCORES = {
    "London/NY Overlap": 15.0,
    "London": 13.0,
    "New York": 12.0,
    "Asian": 6.0,
    "Closed": 0.0,
}


def _classify(ny_hour: np.ndarray, ny_dow: np.ndarray, ldn_hour: np.ndarray) -> np.ndarray:
    """Vectorised classification given local hours / weekday (Mon=0)."""
    london = (ldn_hour >= 8) & (ldn_hour < 17)
    newyork = (ny_hour >= 8) & (ny_hour < 17)
    closed = (
        ((ny_dow == 4) & (ny_hour >= 17))      # Friday after 17:00 NY
        | (ny_dow == 5)                        # Saturday
        | ((ny_dow == 6) & (ny_hour < 18))     # Sunday before 18:00 NY
        | (ny_hour == 17)                      # daily break
    )
    out = np.where(london & newyork, "London/NY Overlap",
                   np.where(london, "London", np.where(newyork, "New York", "Asian")))
    return np.where(closed, "Closed", out)


def session_series(index: pd.DatetimeIndex) -> pd.Series:
    """Return the session label for every timestamp in a tz-aware index."""
    idx = index if index.tz is not None else index.tz_localize("UTC")
    ny = idx.tz_convert("America/New_York")
    ldn = idx.tz_convert("Europe/London")
    labels = _classify(np.asarray(ny.hour), np.asarray(ny.dayofweek), np.asarray(ldn.hour))
    return pd.Series(labels, index=index, name="session")


def current_session(now: Optional[datetime] = None) -> str:
    """Return the session label for ``now`` (UTC)."""
    now = now or datetime.now(timezone.utc)
    ts = pd.DatetimeIndex([pd.Timestamp(now).tz_convert("UTC")
                           if pd.Timestamp(now).tz else pd.Timestamp(now).tz_localize("UTC")])
    return str(session_series(ts).iloc[0])


def session_score(label: str) -> float:
    """Points (0-15) awarded to a session in the confidence model."""
    return SESSION_SCORES.get(label, 0.0)
