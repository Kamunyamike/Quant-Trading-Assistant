"""Dashboard page: market overview at a glance."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import streamlit as st

from quant.config import get_secret
from quant.sessions import current_session
from ui import charts
from ui.components import demo_banner, kpi, signal_card, tone_for
from ui.state import get_db, load_analysis


def _brief(a) -> str:
    """One-paragraph plain-English market brief for a busy trader."""
    snap, sig = a.snapshot, a.signal
    lines = [
        f"Gold is **{snap.trend.lower()}** on the {a.timeframe} chart "
        f"({snap.regime.lower()}).",
        f"Trend strength is **{snap.trend_strength.lower()}** (ADX {snap.adx:.1f}); "
        f"momentum score {snap.momentum_score:+.0f}/100.",
    ]
    if sig.is_trade:
        lines.append(f"A **{sig.signal_type}** setup is active with {sig.confidence:.0f}% "
                     "confidence — open the Signals page for levels.")
    else:
        lines.append("No setup right now. Nothing to do — check back after the next bar closes.")
    return " ".join(lines)


def render(timeframe: str) -> None:
    st.title("Decision Desk")
    a = load_analysis(timeframe)
    if a is None:
        st.info("Live market data is unavailable. The Journal, Settings, Risk Calculator, "
                "and About pages remain available.")
        return
    if a.is_demo:
        demo_banner()
    snap, sig = a.snapshot, a.signal
    session = current_session()
    signal_card(sig, a.source_label)

    if a.source == "OANDA":
        oanda_status = "Connected" if a.spread is not None else "Connected · spread unavailable"
    elif get_secret("OANDA_API_KEY") and get_secret("OANDA_ACCOUNT_ID"):
        oanda_status = "Unavailable · fallback active"
    else:
        oanda_status = "Not configured · fallback active"
    spread_label = f"${a.spread:.2f}" if a.spread is not None else "Unavailable"
    spread_badge = "good" if a.spread is not None and a.spread <= a.spread_limit else "warn"

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        kpi("Current data source", a.source, a.symbol)
    with c2:
        kpi("OANDA status", oanda_status, a.note)
    with c3:
        kpi("Last refresh", a.fetched_at.strftime("%H:%M:%S UTC"))
    with c4:
        kpi("Current spread", spread_label, f"Maximum ${a.spread_limit:.2f}",
            badge=spread_badge)

    summary = get_db().get_signal_summary(
        (datetime.now(timezone.utc) - timedelta(days=30)).isoformat())
    last_signal = summary.get("last_signal")
    if last_signal:
        saved = get_db().get_signals(limit=1)
        if not saved.empty:
            row = saved.iloc[0]
            last_signal_label = f"{row['signal']} · {row['bar_time']}"
        else:
            last_signal_label = str(last_signal)
    else:
        last_signal_label = "None logged"
    last_a_plus = summary.get("last_a_plus")
    days_since_a_plus = "Never"
    if last_a_plus:
        try:
            last_a_plus_time = datetime.fromisoformat(last_a_plus)
            if last_a_plus_time.tzinfo is None:
                last_a_plus_time = last_a_plus_time.replace(tzinfo=timezone.utc)
            days_since_a_plus = str(max(
                0, (datetime.now(timezone.utc) - last_a_plus_time).days))
        except ValueError:
            days_since_a_plus = "Unknown"
    a_plus_count = int(summary.get("a_plus_30d") or 0)
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        kpi("Current session", session, "DST-aware", badge=tone_for(session))
    with c2:
        kpi("Current regime", snap.regime, f"Trend {snap.trend} · ADX {snap.adx:.1f}")
    with c3:
        kpi("Last qualified signal", last_signal_label)
    with c4:
        kpi("A+ signals · last 30 days", str(a_plus_count),
            f"Days since last A+: {days_since_a_plus}")

    with st.expander("Market context and chart", expanded=False):
        st.info(_brief(a), icon="🧭")
        left, right = st.columns([3, 1])
        with left:
            bars = st.slider("Bars to display", 100, 800, 300, 50, key="dash_bars")
            fig = charts.price_chart(a.sig_df, timeframe, bars=bars,
                                     signal=sig if sig.is_trade else None)
            st.plotly_chart(fig, width="stretch", config=charts.CONFIG)
        with right:
            st.subheader("Indicators")
            st.markdown(f"""
| Metric | Value |
|---|---|
| Price | ${snap.price:,.2f} |
| EMA50 | {snap.ema_fast:,.2f} |
| EMA200 | {snap.ema_slow:,.2f} |
| RSI14 | {snap.rsi:.1f} |
| ATR14 | {snap.atr:,.2f} |
| ADX14 | {snap.adx:.1f} |
| Dist. EMA50 | {snap.dist_ema_fast_pct:+.2f}% ({snap.dist_ema_fast_atr:+.2f} ATR) |
| Dist. EMA200 | {snap.dist_ema_slow_pct:+.2f}% ({snap.dist_ema_slow_atr:+.2f} ATR) |
| Momentum | {snap.momentum_score:+.0f} / 100 |
| Volatility score | {snap.volatility_score:.0f} / 100 |
""")
            st.caption(f"Data: {a.source_label} · fetched {a.fetched_at:%H:%M:%S} UTC"
                       + (" · last bar still forming" if a.last_bar_forming else ""))
            if a.note:
                st.caption(a.note)
