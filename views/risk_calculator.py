"""Risk calculator page: position sizing with a plain-English explanation."""

from __future__ import annotations

import streamlit as st

from quant.risk import RiskCalculator
from ui.components import kpi
from ui.state import get_settings, load_analysis


def _apply_prefill(timeframe: str) -> None:
    """Seed widget values from a signal (button on Signals page) or the live signal."""
    pre = st.session_state.pop("risk_prefill", None)
    if pre is None and "rc_entry" not in st.session_state:
        a = load_analysis(timeframe, stop_on_error=False)
        if a is not None:
            sig = a.signal
            if sig.is_trade:
                pre = {"entry": sig.entry, "stop": sig.stop, "target": sig.target}
            else:
                lv = sig.candidate_levels["buy" if sig.bias != "Bearish" else "sell"]
                pre = {"entry": round(lv["entry"], 2), "stop": round(lv["stop"], 2),
                       "target": round(lv["target"], 2)}
    if pre:
        st.session_state.rc_entry = float(pre["entry"])
        st.session_state.rc_stop = float(pre["stop"])
        st.session_state.rc_target = float(pre["target"] or 0.0)


def render(timeframe: str) -> None:
    st.title("Risk Calculator")
    settings = get_settings()
    _apply_prefill(timeframe)
    calc = RiskCalculator(settings.risk)

    with st.form("risk_form"):
        c1, c2, c3 = st.columns(3)
        account = c1.number_input("Account size ($)", min_value=1.0,
                                  value=float(settings.risk.account_size), step=500.0)
        risk_pct = c2.number_input("Risk per trade (%)", min_value=0.01, max_value=100.0,
                                   value=float(settings.risk.risk_percent), step=0.25)
        contract = c3.number_input("Contract size (oz per lot)", min_value=1.0,
                                   value=float(settings.risk.contract_size_oz), step=1.0,
                                   help="Most brokers: 1 lot XAUUSD = 100 oz. Check yours.")
        c4, c5, c6 = st.columns(3)
        entry = c4.number_input("Entry price", min_value=0.0, step=0.1, key="rc_entry",
                                format="%.2f")
        stop = c5.number_input("Stop loss", min_value=0.0, step=0.1, key="rc_stop",
                               format="%.2f")
        target = c6.number_input("Take profit (0 = none)", min_value=0.0, step=0.1,
                                 key="rc_target", format="%.2f")
        submitted = st.form_submit_button("Calculate", type="primary",
                                          width="stretch")

    st.caption("Levels are pre-filled from the current signal (or the nearest candidate "
               "setup). Direction is inferred: stop below entry = BUY, above = SELL.")

    if not (entry and stop):
        st.info("Enter an entry and stop to calculate.")
        return
    try:
        res = calc.calculate(account, risk_pct, entry, stop, target or None, contract)
    except ValueError as exc:
        st.error(str(exc))
        return
    if submitted:
        st.toast("Calculated", icon="✅")

    k1, k2, k3, k4, k5 = st.columns(5)
    with k1:
        kpi("Direction", res.direction, f"Stop distance ${res.stop_distance:,.2f}",
            badge="good" if res.direction == "BUY" else "bad")
    with k2:
        kpi("Lot size", f"{res.lot_size:.2f}", f"exact {res.lot_size_exact:.4f}")
    with k3:
        kpi("Position size", f"{res.position_oz:,.2f} oz", f"${res.value_per_dollar_move:,.2f} "
            "per $1 move")
    with k4:
        kpi("Max loss", f"${res.actual_risk:,.2f}", f"{res.actual_risk_pct:.2f}% of account "
            f"(planned ${res.max_loss:,.2f})")
    with k5:
        rr = f"1 : {res.risk_reward:.2f}" if res.risk_reward is not None else "—"
        rew = f"${res.reward:,.2f}" if res.reward is not None else "no target"
        kpi("Reward · R:R", rr, rew,
            badge=("good" if (res.risk_reward or 0) >= 2 else "warn") if res.risk_reward
            else None)

    for w in res.warnings:
        st.warning(w)

    st.markdown("### How this was calculated")
    for line in res.explanation:
        st.markdown(f"- {line}")

    with st.expander("Why fixed-percentage risk?"):
        st.markdown(
            "Risking a fixed small percentage (typically 0.5–2%) means a losing streak "
            "shrinks your position sizes automatically, protecting the account. With 1% "
            "risk, ten losses in a row costs roughly 9.6% of the account — painful but "
            "recoverable. At 5% risk the same streak costs about 40%.")
