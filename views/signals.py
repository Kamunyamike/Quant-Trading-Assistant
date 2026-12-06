"""Signals page: current signal, rule checklist, confidence and history."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from quant.signals import SignalGenerator
from ui import charts
from ui.components import demo_banner, rule_checklist, signal_card
from ui.state import get_db, get_settings, load_analysis


def render(timeframe: str) -> None:
    st.title("Signals")
    settings = get_settings()
    a = load_analysis(timeframe)
    if a is None:
        st.info("Signal analysis requires market data. You can still review previously "
                "logged signals below.")
        logged = get_db().get_signals()
        if logged.empty:
            st.write("No signals have been logged yet.")
        else:
            st.dataframe(logged, hide_index=True, width="stretch")
        return
    if a.is_demo:
        demo_banner()
    sig = a.signal
    gen = SignalGenerator(settings.strategy)

    signal_card(sig, a.source_label)
    if a.last_bar_forming:
        st.caption("Signals are evaluated on the last **completed** bar; the forming bar is "
                   "ignored to avoid signals that disappear.")

    b1, b2, _ = st.columns([1, 1, 3])
    with b1:
        if st.button("🧮 Size this trade", disabled=not sig.is_trade, width="stretch"):
            st.session_state.risk_prefill = {"entry": sig.entry, "stop": sig.stop,
                                             "target": sig.target}
            st.session_state.pending_nav = "🧮 Risk Calculator"
            st.rerun()
    with b2:
        if st.button("📓 Log to journal", disabled=not sig.is_trade, width="stretch"):
            st.session_state.journal_prefill = {
                "signal": sig.signal_type, "entry": sig.entry, "stop": sig.stop,
                "target": sig.target, "session": str(a.closed_df["session"].iloc[-1]),
                "confidence": sig.confidence, "setup_grade": sig.setup_grade,
                "market_regime": sig.regime, "spread": sig.spread,
                "risk_reward": sig.risk_reward, "source": a.source_label}
            st.session_state.pending_nav = "📓 Trade Journal"
            st.rerun()

    st.markdown("### Rule checklist")
    c1, c2, c3 = st.columns([1, 1, 1.2])
    with c1:
        rule_checklist("BUY rules", sig.buy_rules, gen.rule_labels("buy"))
    with c2:
        rule_checklist("SELL rules", sig.sell_rules, gen.rule_labels("sell"))
    with c3:
        st.plotly_chart(charts.confidence_bars(sig.components, gen.weights),
                        width="stretch", config=charts.CONFIG)
        st.caption("0–40 Weak · 40–70 Medium · 70–100 Strong")

    with st.expander("Candidate levels (what a trade would look like right now)"):
        rows = [{"Side": side.upper(), "Entry": lv["entry"], "Stop": lv["stop"],
                 "Target": lv["target"], "R:R": lv["rr"]}
                for side, lv in sig.candidate_levels.items()]
        st.dataframe(pd.DataFrame(rows).round(2), hide_index=True, width="stretch")

    st.markdown("### Chart")
    fig = charts.price_chart(a.sig_df, timeframe, bars=250,
                             signal=sig if sig.is_trade else None)
    st.plotly_chart(fig, width="stretch", config=charts.CONFIG)

    st.markdown("### Recent signals on this chart")
    hist = a.closed_df[a.closed_df["buy_signal"] | a.closed_df["sell_signal"]].tail(15)
    if hist.empty:
        st.write("No signals in the loaded history.")
    else:
        recs = []
        for ts, r in hist.iloc[::-1].iterrows():
            side = "buy" if r["buy_signal"] else "sell"
            recs.append({"Bar (UTC)": ts.strftime("%Y-%m-%d %H:%M"), "Signal": side.upper(),
                         "Entry": r["close"], "Stop": r[f"{side}_stop"],
                         "Target": r[f"{side}_target"], "R:R": r[f"{side}_rr"],
                         "Confidence": r[f"{side}_conf"], "Session": r["session"]})
        st.dataframe(pd.DataFrame(recs).round(2), hide_index=True, width="stretch")

    logged = get_db().get_signals()
    with st.expander(f"Signal log saved to database ({len(logged)})"):
        if logged.empty:
            st.write("Live signals are saved here automatically as they appear.")
        else:
            st.dataframe(logged, hide_index=True, width="stretch")
            st.download_button("Download signal log CSV", logged.to_csv(index=False),
                               "signal_log.csv", "text/csv")
