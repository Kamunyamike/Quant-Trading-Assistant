"""
XAUUSD Quant Trading Assistant - Streamlit entry point.

Run locally:   streamlit run app.py
"""

from __future__ import annotations

import streamlit as st

from quant.config import APP_NAME, APP_VERSION, TIMEFRAMES
from quant.logger import get_logger

st.set_page_config(page_title="XAUUSD Quant Assistant", page_icon="🥇", layout="wide",
                   initial_sidebar_state="expanded")

from ui.state import get_database_warning, get_db, get_settings, refresh_data  # noqa: E402
from ui.styles import inject_css  # noqa: E402
from views import (about, backtesting, dashboard, journal, risk_calculator,  # noqa: E402
                   settings_page, signals)

log = get_logger("app")

PAGES = {
    "📊 Dashboard": dashboard,
    "🎯 Signals": signals,
    "🧮 Risk Calculator": risk_calculator,
    "🔁 Backtesting": backtesting,
    "📓 Trade Journal": journal,
    "⚙️ Settings": settings_page,
    "ℹ️ About": about,
}


def sidebar() -> tuple[str, str]:
    """Render the sidebar and return (page name, timeframe)."""
    settings = get_settings()
    with st.sidebar:
        st.markdown(f"<div class='brand' style='font-size:1.25rem'>🥇 XAUUSD</div>"
                    f"<div class='muted' style='margin-bottom:12px'>Quant Trading Assistant "
                    f"v{APP_VERSION}</div>", unsafe_allow_html=True)
        if "pending_nav" in st.session_state:  # set by in-page buttons
            st.session_state.nav = st.session_state.pop("pending_nav")
        page = st.radio("Navigation", list(PAGES), key="nav", label_visibility="collapsed")
        st.divider()
        tf_keys = list(TIMEFRAMES)
        default_idx = tf_keys.index(settings.default_timeframe)
        timeframe = st.selectbox("Timeframe", tf_keys, index=default_idx, key="timeframe",
                                 format_func=lambda k: TIMEFRAMES[k]["label"])
        if st.button("🔄 Refresh data", width="stretch"):
            refresh_data()
            st.rerun()
        if settings.data.demo_mode:
            st.warning("Demo mode is ON (synthetic data).")
        st.caption("Signals are analysis only, not financial advice. "
                   "The app never places trades.")
    return page, timeframe


def main() -> None:
    inject_css()
    try:
        get_db()
        if warning := get_database_warning():
            st.warning(warning)
    except Exception as exc:
        log.exception("Database could not be initialised")
        st.error(f"Database could not be initialised: {exc}")
        st.stop()
    page, timeframe = sidebar()
    try:
        PAGES[page].render(timeframe)
    except Exception as exc:  # last-resort guard; st.stop()/rerun are BaseException, unaffected
        log.exception("Page %s crashed", page)
        st.error(f"Something went wrong on this page: {exc}")


if __name__ == "__main__":
    main()
