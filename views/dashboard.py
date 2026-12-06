"""Dashboard page: market overview at a glance."""

from __future__ import annotations

import streamlit as st

from quant.sessions import current_session
from ui import charts
from ui.components import demo_banner, kpi, tone_for
from ui.state import load_analysis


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
    st.title("Dashboard")
    a = load_analysis(timeframe)
    if a is None:
        st.info("Dashboard metrics require market data. You can still use the Journal, "
                "Settings, and About pages.")
        return
    if a.is_demo:
        demo_banner()
    snap, sig = a.snapshot, a.signal
    session = current_session()

    c1, c2, c3, c4, c5 = st.columns(5)
    with c1:
        kpi("XAUUSD price", f"${snap.price:,.2f}",
            f"{snap.change:+,.2f} ({snap.change_pct:+.2f}%) vs prev bar")
    with c2:
        kpi("Market trend", snap.trend, snap.trend_strength, badge=tone_for(snap.trend))
    with c3:
        kpi("Volatility", snap.volatility, f"ATR ${snap.atr:,.2f} · pct {snap.volatility_score:.0f}",
            badge={"Low": "neutral", "Moderate": "warn", "High": "bad"}.get(snap.volatility,
                                                                            "neutral"))
    with c4:
        kpi("Current session", session, "Live, DST-aware", badge=tone_for(session))
    with c5:
        tone = "good" if sig.signal_type == "BUY" else "bad" if sig.signal_type == "SELL" \
            else "neutral"
        if sig.is_trade:
            sub = f"Confidence {sig.confidence:.0f}% ({sig.confidence_label})"
        else:
            nb, ns = sum(sig.buy_rules.values()), sum(sig.sell_rules.values())
            sub = f"Buy {nb}/6 · Sell {ns}/6 rules met"
        kpi("Signal status", sig.status, sub, badge=tone)

    st.markdown("")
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
        st.subheader("Regime")
        st.write(snap.regime)
        st.caption(f"Data: {a.source_label} · fetched {a.fetched_at:%H:%M:%S} UTC"
                   + (" · last bar still forming" if a.last_bar_forming else ""))
        if a.note:
            st.caption(a.note)
