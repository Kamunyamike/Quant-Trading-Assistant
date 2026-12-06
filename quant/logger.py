"""Centralised logging configuration."""

from __future__ import annotations

import logging
import sys

_CONFIGURED = False


def get_logger(name: str) -> logging.Logger:
    """
    Return a module logger, configuring the root handler once.

    Logs go to stdout so they appear in the Streamlit Cloud log viewer.
    """
    global _CONFIGURED
    if not _CONFIGURED:
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(
            logging.Formatter("%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
                              datefmt="%Y-%m-%d %H:%M:%S")
        )
        root = logging.getLogger("xauusd")
        root.setLevel(logging.INFO)
        if not root.handlers:
            root.addHandler(handler)
        root.propagate = False
        # Quieten chatty third-party libraries.
        for noisy in ("yfinance", "urllib3", "peewee", "matplotlib"):
            logging.getLogger(noisy).setLevel(logging.WARNING)
        _CONFIGURED = True
    return logging.getLogger(f"xauusd.{name}")
