"""Backtesting page."""

from __future__ import annotations

from dataclasses import replace
from datetime import date, timedelta

import pandas as pd
import streamlit as st

from quant.backtest import Backtester
from quant.config import TIMEFRAMES
from quant.data import filter_date_range
from quant.indicators import TechnicalAnalyzer
from quant.signals import SignalGenerator
from ui import charts
from ui.components import demo_banner, kpi, money
from ui.state import get_settings, load_analysis


def _fmt_pf(pf: float) -> str:
    return "∞" if pf == float("inf") else f"{pf:.2f}"


def render(timeframe: str) -> None:
    st.title("Backtesting")
    settings = get_settings()
    a = load_analysis(timeframe)
    if a is None:
        st.info("Backtesting requires market data. Enable Demo mode in Settings to explore "
                "the backtester without a live data source.")
        return
    if a.is_demo:
        demo_banner()

    data_start = a.closed_df.index[0].date()
    data_end = a.closed_df.index[-1].date()
    st.caption(f"{TIMEFRAMES[timeframe]['label']} data available: {data_start} → {data_end} "
               f"({len(a.closed_df):,} bars, source {a.source_label}). "
               "Yahoo limits intraday history: 15m ≈ 60 days, 1h/4h ≈ 2 years.")

    bt = settings.backtest
    with st.form("bt_form"):
        c1, c2, c3, c4 = st.columns(4)
        default_start = max(data_start, data_end - timedelta(days=365))
        start = c1.date_input("Start date", value=default_start, min_value=date(2000, 1, 1),
                              max_value=data_end)
        end = c2.date_input("End date", value=data_end, min_value=date(2000, 1, 1),
                            max_value=data_end)
        capital = c3.number_input("Initial capital ($)", min_value=100.0,
                                  value=float(bt.initial_capital), step=1000.0)
        risk = c4.number_input("Risk per trade (%)", min_value=0.05, max_value=20.0,
                               value=float(bt.risk_percent), step=0.25)
        c5, c6, c7, c8 = st.columns(4)
        spread = c5.number_input("Spread / cost ($ per oz)", min_value=0.0,
                                 value=float(bt.spread), step=0.05)
        max_bars = c6.number_input("Max bars in trade (0 = none)", min_value=0,
                                   value=int(bt.max_bars_in_trade), step=10)
        c7.markdown("**Confidence comparison**\n\n80% · 85% · 90%")
        compounding = c8.checkbox("Compounding", value=bool(bt.compounding))
        run = st.form_submit_button("▶ Run backtest", type="primary", width="stretch")

    if run:
        if start >= end:
            st.error("Start date must be before end date.")
            return
        historical_signals = SignalGenerator(settings.strategy).compute(
            TechnicalAnalyzer(settings.strategy).compute(a.raw), timeframe,
            spread=bt.spread, max_spread=settings.data.max_spread,
        )
        if a.last_bar_forming and len(historical_signals) > 1:
            historical_signals = historical_signals.iloc[:-1]
        sliced, note = filter_date_range(historical_signals, start, end)
        if note:
            st.warning(note)
        if len(sliced) < 10:
            st.error("Not enough bars in the selected range.")
            return
        cfg = replace(bt, initial_capital=capital, risk_percent=risk, spread=spread,
                      max_bars_in_trade=int(max_bars), compounding=compounding)
        results, frames = {}, {}
        with st.spinner("Comparing confidence thresholds…"):
            for threshold in (80, 85, 90):
                thresholded = sliced.copy()
                thresholded["buy_signal"] = (
                    thresholded["buy_all"] & thresholded["spread_ok"]
                    & (thresholded["buy_conf"] >= threshold)
                )
                thresholded["sell_signal"] = (
                    thresholded["sell_all"] & thresholded["spread_ok"]
                    & (thresholded["sell_conf"] >= threshold)
                )
                results[threshold] = Backtester(cfg).run(thresholded)
                frames[threshold] = thresholded
        st.session_state.bt_results = results
        st.session_state.bt_frames = frames
        st.session_state.bt_meta = f"{timeframe} · {start} → {end} · {a.source_label}"

    results = st.session_state.get("bt_results")
    if not results:
        st.info("Choose a date range and press **Run backtest**. Indicators are computed on "
                "the full history first, so EMA200 is already warmed up at your start date. "
                "The app compares 80%, 85%, and 90% confidence floors.")
        return

    comparison = pd.DataFrame([
        {
            "Min confidence": threshold,
            "Trades": result.metrics["number_of_trades"],
            "Profit factor": _fmt_pf(result.metrics["profit_factor"]),
            "Max drawdown": f"{result.metrics['max_drawdown_pct']:.2f}%",
            "Win rate": f"{result.metrics['win_rate']:.1f}%",
            "Expectancy": money(result.metrics["expected_value"]),
        }
        for threshold, result in results.items()
    ]).set_index("Min confidence")
    st.markdown("### Threshold comparison")
    st.dataframe(comparison, width="stretch")
    eligible = [
        threshold for threshold, result in results.items()
        if result.metrics["number_of_trades"] >= 10
    ]
    if eligible:
        recommended = max(
            eligible,
            key=lambda threshold: (
                results[threshold].metrics["expected_value"],
                results[threshold].metrics["max_drawdown_pct"],
                threshold,
            ),
        )
        st.success(
            f"Historical recommendation: {recommended}% confidence floor "
            f"(at least 10 trades; based on expectancy and drawdown)."
        )
    else:
        recommended = 80
        st.warning("Too few trades to recommend a confidence floor. Extend the date range "
                   "or verify the modeled spread before comparing thresholds.")

    selected_threshold = st.selectbox(
        "Detailed results for threshold",
        [80, 85, 90],
        index=[80, 85, 90].index(recommended),
        format_func=lambda value: f"{value}% confidence",
    )
    res = results[selected_threshold]
    st.session_state.bt_result = res
    st.session_state.bt_df = st.session_state.bt_frames[selected_threshold]
    m = res.metrics
    st.markdown(f"### Results · {selected_threshold}% confidence · "
                f"{st.session_state.bt_meta}")
    r1 = st.columns(5)
    with r1[0]:
        kpi("Net profit", money(m["net_profit"]), f"{m['total_return_pct']:+.2f}% return",
            badge="good" if m["net_profit"] > 0 else "bad")
    with r1[1]:
        kpi("Profit factor", _fmt_pf(m["profit_factor"]), "gross win ÷ gross loss")
    with r1[2]:
        kpi("Win rate", f"{m['win_rate']:.1f}%", f"{m.get('wins', 0)}W / {m.get('losses', 0)}L")
    with r1[3]:
        kpi("Sharpe ratio", f"{m['sharpe_ratio']:.2f}", "daily, annualised")
    with r1[4]:
        kpi("Max drawdown", f"{m['max_drawdown_pct']:.2f}%", money(m["max_drawdown_usd"]))
    st.markdown("")
    r2 = st.columns(5)
    with r2[0]:
        kpi("Trades", f"{m['number_of_trades']}", f"avg {m.get('avg_bars_held', 0):.1f} bars held")
    with r2[1]:
        kpi("Average win", money(m["average_win"]))
    with r2[2]:
        kpi("Average loss", money(m["average_loss"]))
    with r2[3]:
        kpi("Expected value", money(m["expected_value"]), f"{m.get('expected_r', 0):+.2f} R "
            "per trade")
    with r2[4]:
        kpi("Max losing streak", f"{m.get('max_consecutive_losses', 0)}")

    if not res.has_trades:
        st.warning("No trades were triggered in this period. Try a longer range, another "
                   "timeframe, or relax the strategy parameters in Settings.")
        return

    st.plotly_chart(charts.equity_chart(res.equity_curve, res.drawdown),
                    width="stretch", config=charts.CONFIG)
    if not res.monthly_returns.empty:
        st.plotly_chart(charts.monthly_heatmap(res.monthly_returns), width="stretch",
                        config=charts.CONFIG)

    st.markdown("#### Trades on chart")
    df = st.session_state.bt_frames[selected_threshold]
    bars = st.slider("Bars to display", 100, max(len(df), 101), min(len(df), 600), 50,
                     key="bt_bars")
    st.plotly_chart(charts.price_chart(df, timeframe, bars=bars, trades=res.trades,
                                       show_signals=False),
                    width="stretch", config=charts.CONFIG)

    st.markdown("#### Trade log")
    log_df = res.trades.copy()
    for col in ("entry_time", "exit_time"):
        log_df[col] = pd.to_datetime(log_df[col]).dt.strftime("%Y-%m-%d %H:%M")
    st.dataframe(log_df, hide_index=True, width="stretch")
    d1, d2, d3 = st.columns(3)
    d1.download_button("⬇ Trade log CSV", log_df.to_csv(index=False), "backtest_trades.csv",
                       "text/csv", width="stretch")
    d2.download_button("⬇ Equity curve CSV", res.equity_curve.rename("equity").to_csv(),
                       "backtest_equity.csv", "text/csv", width="stretch")
    d3.download_button("⬇ Monthly returns CSV", res.monthly_returns.to_csv(),
                       "backtest_monthly.csv", "text/csv", width="stretch")
    st.caption("Assumptions: entry at signal-bar close, one position at a time, stop assumed "
               "first if stop and target hit in the same bar, gaps filled at the open. Past "
               "performance does not guarantee future results.")
