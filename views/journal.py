"""Trade journal page: log demo trades and review performance."""

from __future__ import annotations

from datetime import date
from typing import Optional

import numpy as np
import pandas as pd
import streamlit as st

from ui import charts
from ui.components import kpi, money
from ui.state import get_db, get_settings

SETUPS = ["EMA50 Pullback", "Breakout", "Reversal", "Range", "News", "Other"]
EMOTIONS = ["Calm", "Confident", "Anxious", "Fearful", "Greedy", "FOMO", "Revenge",
            "Bored", "Tired"]
RESULTS = ["Open", "Win", "Loss", "Breakeven"]
SESSIONS = ["Asian", "London", "London/NY Overlap", "New York", "Closed"]


def _calc_pnl(signal: str, entry: float, exit_price: float, lots: float,
              contract: float) -> float:
    d = 1 if signal == "BUY" else -1
    return round((exit_price - entry) * d * lots * contract, 2)


def _r_multiple(row: pd.Series) -> Optional[float]:
    if pd.isna(row.get("exit_price")) or row["entry"] == row["stop"]:
        return np.nan
    d = 1 if row["signal"] == "BUY" else -1
    return (row["exit_price"] - row["entry"]) * d / abs(row["entry"] - row["stop"])


def _add_trade_form() -> None:
    settings = get_settings()
    pre = st.session_state.pop("journal_prefill", None)
    if pre:
        # Seed widget state (not `value=`) so the values survive the submit rerun.
        st.session_state.jr_signal = pre.get("signal", "BUY")
        st.session_state.jr_entry = float(pre.get("entry") or 0.0)
        st.session_state.jr_stop = float(pre.get("stop") or 0.0)
        st.session_state.jr_target = float(pre.get("target") or 0.0)
        if pre.get("session") in SESSIONS:
            st.session_state.jr_session = pre["session"]
        st.session_state.jr_open = True
    st.session_state.setdefault("jr_session", "London")
    with st.expander("➕ Add a trade", expanded=bool(st.session_state.get("jr_open"))):
        if pre:
            st.success("Pre-filled from the current signal. Add your fill details and save.")
        with st.form("add_trade", clear_on_submit=True):
            c1, c2, c3, c4 = st.columns(4)
            d = c1.date_input("Date", value=date.today())
            signal = c2.selectbox("Signal", ["BUY", "SELL"], key="jr_signal")
            setup = c3.selectbox("Setup", SETUPS)
            session = c4.selectbox("Session", SESSIONS, key="jr_session")
            c5, c6, c7, c8 = st.columns(4)
            entry = c5.number_input("Entry", min_value=0.0, format="%.2f", key="jr_entry")
            stop = c6.number_input("Stop", min_value=0.0, format="%.2f", key="jr_stop")
            target = c7.number_input("Target", min_value=0.0, format="%.2f", key="jr_target")
            lots = c8.number_input("Lot size", min_value=0.0, value=0.01, step=0.01,
                                   format="%.2f")
            c9, c10, c11, c12 = st.columns(4)
            result = c9.selectbox("Result", RESULTS)
            exit_price = c10.number_input("Exit price (0 = open)", min_value=0.0, value=0.0,
                                          format="%.2f")
            pnl = c11.number_input("Profit/Loss ($)", value=0.0, step=1.0, format="%.2f",
                                   help="Leave 0 to auto-calculate from exit price and lots.")
            emotion = c12.selectbox("Emotion", EMOTIONS)
            notes = st.text_area("Notes", placeholder="Why did you take it? What did you learn?")
            if st.form_submit_button("Save trade", type="primary"):
                if entry <= 0 or stop <= 0:
                    st.error("Entry and stop are required.")
                    return
                if exit_price > 0 and pnl == 0 and lots > 0:
                    pnl = _calc_pnl(signal, entry, exit_price, lots,
                                    settings.risk.contract_size_oz)
                if exit_price > 0 and result == "Open":
                    result = "Win" if pnl > 0 else "Loss" if pnl < 0 else "Breakeven"
                get_db().add_trade({
                    "date": d.isoformat(), "signal": signal, "setup": setup,
                    "session": session, "entry": entry, "stop": stop,
                    "target": target or None, "exit_price": exit_price or None,
                    "lot_size": lots or None, "result": result, "profit_loss": pnl,
                    "notes": notes, "emotion": emotion,
                    "confidence": pre.get("confidence") if pre else None,
                    "setup_grade": pre.get("setup_grade") if pre else None,
                    "market_regime": pre.get("market_regime") if pre else None,
                    "spread": pre.get("spread") if pre else None,
                    "risk_reward": (
                        pre.get("risk_reward") if pre else
                        abs(target - entry) / abs(entry - stop) if target and stop != entry else None
                    ),
                    "source": pre.get("source") if pre else None,
                })
                st.session_state.jr_open = False
                st.toast("Trade saved", icon="✅")
                st.rerun()


def _performance(df: pd.DataFrame) -> None:
    closed = df[df["result"].isin(["Win", "Loss", "Breakeven"])].copy()
    st.markdown("### Performance")
    if closed.empty:
        st.info("Close a trade (Win / Loss / Breakeven) to see performance statistics.")
        return
    closed["r"] = closed.apply(_r_multiple, axis=1)
    wins = closed[closed["profit_loss"] > 0]
    losses = closed[closed["profit_loss"] < 0]
    win_rate = len(wins) / len(closed) * 100
    gross_loss = -losses["profit_loss"].sum()
    pf = wins["profit_loss"].sum() / gross_loss if gross_loss > 0 else float("inf")
    closed["setup_key"] = closed["setup"].fillna("Other") + " · " + closed["signal"]
    by_setup = closed.groupby("setup_key")["profit_loss"].agg(["sum", "count", "mean"])
    best = by_setup["sum"].idxmax()
    worst = by_setup["sum"].idxmin()

    c = st.columns(7)
    with c[0]:
        kpi("Net P/L", money(closed["profit_loss"].sum()), f"{len(closed)} closed trades",
            badge="good" if closed["profit_loss"].sum() > 0 else "bad")
    with c[1]:
        kpi("Win rate", f"{win_rate:.1f}%", f"{len(wins)}W / {len(losses)}L")
    with c[2]:
        avg_r = wins["r"].mean()
        kpi("Average reward", f"${wins['profit_loss'].mean() if len(wins) else 0:,.2f}",
            f"{avg_r:.2f} R per win" if pd.notna(avg_r) else "per winning trade")
    with c[3]:
        kpi("Profit factor", "∞" if pf == float("inf") else f"{pf:.2f}")
    with c[4]:
        kpi("Best setup", best, money(by_setup.loc[best, "sum"]), badge="good")
    with c[5]:
        a_plus = closed[closed["setup_grade"] == "A+"]
        best_a_plus = (
            a_plus.groupby("setup")["profit_loss"].sum().idxmax()
            if not a_plus.empty else "No A+ results"
        )
        kpi("Best A+ setup", best_a_plus,
            money(a_plus.groupby("setup")["profit_loss"].sum().max())
            if not a_plus.empty else "—")
    with c[6]:
        kpi("Worst setup", worst, money(by_setup.loc[worst, "sum"]),
            badge="bad" if by_setup.loc[worst, "sum"] < 0 else "neutral")

    st.markdown("### Win rate by setup quality")
    for column, title in (
        ("setup_grade", "Setup grade"), ("market_regime", "Market regime"),
        ("session", "Session"),
    ):
        grouped = closed.assign(
            _group=closed[column].fillna("Unrated")
        ).groupby("_group").agg(
            trades=("trade_id", "size"),
            win_rate=("profit_loss", lambda values: (values > 0).mean() * 100),
            net_pnl=("profit_loss", "sum"),
        )
        with st.expander(title):
            st.dataframe(grouped.round(2), width="stretch")

    closed["date"] = pd.to_datetime(closed["date"])
    monthly = closed.groupby(closed["date"].dt.to_period("M"))["profit_loss"].sum()
    cum = closed.sort_values("date").set_index("date")["profit_loss"].cumsum()
    l, r = st.columns(2)
    with l:
        st.plotly_chart(charts.bar_chart(monthly.index.astype(str), monthly.values,
                                         "Monthly performance", "P/L ($)"),
                        width="stretch", config=charts.CONFIG)
    with r:
        st.plotly_chart(charts.line_chart(cum.index, cum.values, "Cumulative P/L", "$"),
                        width="stretch", config=charts.CONFIG)
    l2, r2 = st.columns(2)
    with l2:
        st.plotly_chart(charts.bar_chart(by_setup.index, by_setup["sum"], "P/L by setup"),
                        width="stretch", config=charts.CONFIG)
    with r2:
        by_emotion = closed.groupby(closed["emotion"].fillna("—"))["profit_loss"].sum() \
            .sort_values()
        st.plotly_chart(charts.bar_chart(by_emotion.index, by_emotion.values,
                                         "P/L by emotion"),
                        width="stretch", config=charts.CONFIG)
    by_session = closed.groupby(closed["session"].fillna("—")).agg(
        trades=("profit_loss", "size"), net=("profit_loss", "sum"),
        win_rate=("profit_loss", lambda s: (s > 0).mean() * 100))
    st.markdown("**By session**")
    st.dataframe(by_session.round(2), width="stretch")


def render(timeframe: str) -> None:  # noqa: ARG001 - signature shared by all pages
    st.title("Trade Journal")
    db = get_db()
    _add_trade_form()

    df = db.get_trades()
    _performance(df)

    st.markdown("### All trades")
    if df.empty:
        st.write("No trades yet.")
    else:
        edited = st.data_editor(
            df, hide_index=True, width="stretch", key="journal_editor",
            disabled=["trade_id"],
            column_config={
                "signal": st.column_config.SelectboxColumn(options=["BUY", "SELL"]),
                "result": st.column_config.SelectboxColumn(options=RESULTS),
                "setup": st.column_config.SelectboxColumn(options=SETUPS),
                "emotion": st.column_config.SelectboxColumn(options=EMOTIONS),
                "session": st.column_config.SelectboxColumn(options=SESSIONS),
                "profit_loss": st.column_config.NumberColumn("P/L ($)", format="%.2f"),
                "confidence": st.column_config.NumberColumn("Confidence (%)", format="%.1f"),
                "spread": st.column_config.NumberColumn("Spread ($)", format="%.2f"),
                "risk_reward": st.column_config.NumberColumn("R:R", format="%.2f"),
            })
        c1, c2 = st.columns([1, 3])
        if c1.button("💾 Save edits", width="stretch"):
            changes = 0
            for _, row in edited.iterrows():
                orig = df[df["trade_id"] == row["trade_id"]].iloc[0]
                diff = {k: (None if pd.isna(v) else v) for k, v in row.items()
                        if k != "trade_id" and not (pd.isna(v) and pd.isna(orig[k]))
                        and v != orig[k]}
                if diff:
                    db.update_trade(int(row["trade_id"]), diff)
                    changes += 1
            st.toast(f"Saved {changes} trade(s)", icon="💾")
            st.rerun()
        with c2:
            dcol1, dcol2 = st.columns([2, 1])
            to_delete = dcol1.selectbox("Delete trade", df["trade_id"].tolist(),
                                        index=None, placeholder="Choose trade ID…",
                                        label_visibility="collapsed")
            if dcol2.button("🗑 Delete", disabled=to_delete is None, width="stretch"):
                db.delete_trade(int(to_delete))
                st.toast(f"Deleted trade {to_delete}")
                st.rerun()

    st.markdown("### Backup")
    st.caption("Streamlit Cloud storage is temporary — download a CSV backup regularly and "
               "re-import it after a redeploy.")
    b1, b2 = st.columns(2)
    b1.download_button("⬇ Export journal CSV", df.to_csv(index=False), "trade_journal.csv",
                       "text/csv", disabled=df.empty, width="stretch")
    up = b2.file_uploader("Import journal CSV", type="csv", label_visibility="collapsed")
    if up is not None and st.button("Import file"):
        try:
            n = db.import_trades(pd.read_csv(up))
            st.success(f"Imported {n} trades.")
            st.rerun()
        except Exception as exc:
            st.error(f"Import failed: {exc}")
