"""Settings page: data source, strategy, risk, ML and maintenance."""

from __future__ import annotations

import copy

import streamlit as st

from quant.config import TIMEFRAMES, AppSettings, get_secret
from quant.ml_pipeline import MLDatasetBuilder
from ui.state import get_db, get_settings, refresh_data, save_settings


def render(timeframe: str) -> None:
    st.title("Settings")
    current = get_settings()
    s = copy.deepcopy(current)

    tab_data, tab_strat, tab_risk, tab_alerts, tab_ml, tab_db = st.tabs(
        ["Data source", "Strategy", "Risk & backtest", "Alerts", "ML dataset", "Database"])

    with tab_data:
        st.markdown("**Provider priority:** OANDA → Alpha Vantage → Yahoo Finance")
        s.data.oanda_environment = st.selectbox(
            "OANDA environment", ["practice", "live"],
            index=["practice", "live"].index(s.data.oanda_environment),
            format_func=lambda value: value.title(),
        )
        st.caption("Credentials are read from Streamlit secrets/environment first. "
                   "Session-only values below are never saved to SQLite.")
        st.text_input(
            "OANDA API Key", type="password", key="runtime_OANDA_API_KEY",
            disabled=bool(get_secret("OANDA_API_KEY") and
                          not st.session_state.get("runtime_OANDA_API_KEY")),
        )
        st.text_input(
            "OANDA Account ID", type="password", key="runtime_OANDA_ACCOUNT_ID",
            disabled=bool(get_secret("OANDA_ACCOUNT_ID") and
                          not st.session_state.get("runtime_OANDA_ACCOUNT_ID")),
        )
        oanda_configured = bool(
            get_secret("OANDA_API_KEY") and get_secret("OANDA_ACCOUNT_ID"))
        st.caption(f"OANDA credentials: {'configured' if oanda_configured else 'missing'}")
        if s.data.oanda_environment == "live":
            st.warning("Live environment selected. The app only requests prices and candles; "
                       "it never submits orders.")
        if st.button("Refresh using current credentials", key="refresh_oanda_credentials"):
            refresh_data()
        s.data.max_spread = float(st.number_input(
            "Maximum acceptable spread ($/oz)", min_value=0.01, max_value=10.0,
            value=float(s.data.max_spread), step=0.05,
        ))
        c1, c2 = st.columns(2)
        s.data.yahoo_symbol = c1.text_input(
            "Primary Yahoo fallback symbol", s.data.yahoo_symbol,
            help="Yahoo is only used after OANDA and Alpha Vantage are unavailable.")
        s.data.fallback_yahoo_symbol = c2.text_input(
            "Secondary Yahoo fallback symbol", s.data.fallback_yahoo_symbol)
        s.data.use_alpha_vantage_fallback = st.checkbox(
            "Use Alpha Vantage as fallback", s.data.use_alpha_vantage_fallback)
        has_key = bool(get_secret("ALPHA_VANTAGE_API_KEY"))
        st.markdown(f"Alpha Vantage key: {'✅ configured' if has_key else '❌ not configured'}")
        if not has_key:
            st.caption("Add `ALPHA_VANTAGE_API_KEY = \"...\"` to `.streamlit/secrets.toml` "
                       "locally, or in Streamlit Cloud → App settings → Secrets. Keys are "
                       "never stored in the code or database.")
        s.data.cache_ttl_seconds = int(st.number_input(
            "Data refresh interval (seconds)", 30, 3600, int(s.data.cache_ttl_seconds), 30))
        s.default_timeframe = st.selectbox(
            "Default timeframe", list(TIMEFRAMES), list(TIMEFRAMES).index(s.default_timeframe),
            format_func=lambda k: TIMEFRAMES[k]["label"])
        s.data.demo_mode = st.toggle(
            "Demo mode (synthetic data — for testing the app offline only)", s.data.demo_mode)

    with tab_strat:
        st.caption("Defaults follow the specification. Change with care — then re-run a "
                   "backtest before trusting new parameters.")
        st_ = s.strategy
        c1, c2, c3 = st.columns(3)
        st_.ema_fast = int(c1.number_input("Fast EMA", 5, 200, st_.ema_fast))
        st_.ema_slow = int(c2.number_input("Slow EMA", 20, 400, st_.ema_slow))
        st_.rsi_period = int(c3.number_input("RSI period", 2, 50, st_.rsi_period))
        c4, c5, c6 = st.columns(3)
        st_.atr_period = int(c4.number_input("ATR period", 2, 50, st_.atr_period))
        st_.adx_period = int(c5.number_input("ADX period", 2, 50, st_.adx_period))
        st_.adx_threshold = float(c6.number_input("ADX threshold", 10.0, 50.0,
                                                  st_.adx_threshold, 1.0))
        c7, c8, c9 = st.columns(3)
        st_.pullback_atr_mult = float(c7.number_input(
            "Pullback zone (± ATR from EMA50)", 0.1, 5.0, st_.pullback_atr_mult, 0.1))
        st_.swing_lookback = int(c8.number_input("Swing lookback (bars)", 2, 100,
                                                 st_.swing_lookback))
        st_.stop_buffer_atr = float(c9.number_input("Stop buffer (ATR)", 0.0, 2.0,
                                                    st_.stop_buffer_atr, 0.05))
        c10, c11, c12 = st.columns(3)
        st_.stop_min_atr = float(c10.number_input("Min stop (ATR)", 0.1, 5.0,
                                                  st_.stop_min_atr, 0.1))
        st_.stop_max_atr = float(c11.number_input("Max stop (ATR)", 0.5, 10.0,
                                                  st_.stop_max_atr, 0.1))
        st_.target_atr_mult = float(c12.number_input("Target (ATR)", 0.5, 15.0,
                                                     st_.target_atr_mult, 0.1))
        c13, c14 = st.columns(2)
        st_.min_risk_reward = float(c13.number_input("Minimum R:R", 0.5, 10.0,
                                                     st_.min_risk_reward, 0.1))
        st_.min_confidence = float(c14.slider("Minimum confidence for signals", 80, 100,
                                              int(st_.min_confidence)))
        st.markdown("**Confidence score weights · must total 100**")
        weight_cols = st.columns(3)
        weight_specs = (
            ("trend_alignment", "Trend alignment"),
            ("adx_strength", "ADX strength"),
            ("momentum", "Momentum"),
            ("pullback_quality", "Pullback quality"),
            ("session_quality", "Session quality"),
            ("spread_quality", "Spread quality"),
        )
        for index, (key, label) in enumerate(weight_specs):
            st_.confidence_weights[key] = float(weight_cols[index % 3].number_input(
                label, min_value=0.0, max_value=100.0,
                value=float(st_.confidence_weights[key]), step=1.0,
                key=f"confidence_weight_{key}",
            ))
        weights_valid = sum(st_.confidence_weights.values()) == 100
        if not weights_valid:
            st.warning(f"Confidence weights currently total "
                       f"{sum(st_.confidence_weights.values()):g}; adjust them to total 100.")
        if st_.ema_fast >= st_.ema_slow:
            st.error("Fast EMA must be shorter than slow EMA.")
        if st_.stop_min_atr > st_.stop_max_atr:
            st.error("Min stop must not exceed max stop.")

    with tab_risk:
        r, b = s.risk, s.backtest
        c1, c2, c3 = st.columns(3)
        r.account_size = float(c1.number_input("Default account size ($)", 1.0, 1e9,
                                               r.account_size, 500.0))
        r.risk_percent = float(c2.number_input("Default risk %", 0.01, 100.0, r.risk_percent,
                                               0.25))
        r.contract_size_oz = float(c3.number_input("Contract size (oz per lot)", 1.0, 1000.0,
                                                   r.contract_size_oz, 1.0))
        c4, c5, c6 = st.columns(3)
        r.min_lot = float(c4.number_input("Minimum lot", 0.001, 10.0, r.min_lot, 0.01,
                                          format="%.3f"))
        r.lot_step = float(c5.number_input("Lot step", 0.001, 10.0, r.lot_step, 0.01,
                                           format="%.3f"))
        r.spread = float(c6.number_input("Typical spread ($/oz)", 0.0, 10.0, r.spread, 0.05))
        st.markdown("**Backtest defaults**")
        c7, c8, c9 = st.columns(3)
        b.initial_capital = float(c7.number_input("Initial capital", 100.0, 1e9,
                                                  b.initial_capital, 1000.0))
        b.risk_percent = float(c8.number_input("Backtest risk %", 0.05, 20.0, b.risk_percent,
                                               0.25))
        b.spread = float(c9.number_input("Backtest spread ($/oz)", 0.0, 10.0, b.spread, 0.05))
        b.compounding = st.checkbox("Compounding", b.compounding)

    with tab_alerts:
        s.alerts.telegram_enabled = st.toggle(
            "Enable Telegram alerts for qualified signals", s.alerts.telegram_enabled)
        st.caption("Alerts are sent once per new qualified signal and never for suppressed "
                   "setups. Credentials entered here live only for this Streamlit session.")
        st.text_input("Telegram bot token", type="password",
                      key="runtime_TELEGRAM_BOT_TOKEN")
        st.text_input("Telegram chat ID", type="password",
                      key="runtime_TELEGRAM_CHAT_ID")
        token_configured = bool(get_secret("TELEGRAM_BOT_TOKEN"))
        chat_configured = bool(get_secret("TELEGRAM_CHAT_ID"))
        st.caption(f"Telegram bot token: {'configured' if token_configured else 'missing'} · "
                   f"chat ID: {'configured' if chat_configured else 'missing'}")

    with tab_ml:
        st.markdown("The app saves a feature dataset automatically every time new bars "
                    "load (live data only). No models are trained yet.")
        s.ml.auto_save = st.checkbox("Save training dataset automatically", s.ml.auto_save)
        s.ml.future_return_horizon = int(st.number_input(
            "Future-return horizon (bars ahead)", 1, 500, s.ml.future_return_horizon))
        db = get_db()
        counts = db.count_ml_features()
        if counts.empty:
            st.caption("No rows stored yet.")
        else:
            st.dataframe(counts, hide_index=True, width="stretch")
        builder = MLDatasetBuilder(current.ml.future_return_horizon, db)
        path = builder.csv_path(timeframe)
        if path.exists():
            st.download_button(f"⬇ Download {path.name}", path.read_bytes(), path.name,
                               "text/csv")
        else:
            st.caption(f"No CSV yet for {timeframe}.")

    with tab_db:
        db = get_db()
        st.write(f"SQLite file: `{db.path}`")
        st.warning("Streamlit Cloud resets local files on reboot/redeploy. Export your journal "
                   "regularly from the Trade Journal page.")
        c1, c2, c3 = st.columns(3)
        confirm = st.checkbox("I understand this permanently deletes data")
        if c1.button("Clear signal log", disabled=not confirm):
            db.clear_table("signals")
            st.success("Signal log cleared.")
        if c2.button("Clear ML dataset (DB)", disabled=not confirm):
            db.clear_table("ml_features")
            st.success("ML table cleared.")
        if c3.button("Clear trade journal", disabled=not confirm):
            db.clear_table("trades")
            st.success("Journal cleared.")

    st.divider()
    a, b, _ = st.columns([1, 1, 3])
    valid = (
        s.strategy.ema_fast < s.strategy.ema_slow
        and s.strategy.stop_min_atr <= s.strategy.stop_max_atr
        and weights_valid
        and s.data.max_spread > 0
    )
    if a.button("💾 Save settings", type="primary", disabled=not valid,
                width="stretch"):
        save_settings(s)
        st.success("Settings saved.")
        st.rerun()
    if b.button("↺ Reset to defaults", width="stretch"):
        save_settings(AppSettings())
        st.success("Defaults restored.")
        st.rerun()
