"""
Event-driven backtesting engine.

Mechanics (deliberately conservative):

* Signals are evaluated on bar close; the trade is entered at that close
  (the same price the live signal shows) with half the spread as cost on entry
  and half on exit.
* One position at a time. New signals are ignored while a trade is open.
* From the next bar on, the stop and target are checked against high/low.
  If both are touched in the same bar, the STOP is assumed to be hit first.
  If a bar opens beyond the stop/target (gap), the fill is at the open.
* Optional time exit after ``max_bars_in_trade`` bars.
* Risk per trade = risk% of current equity (compounding) or initial capital.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from quant.config import BacktestSettings
from quant.logger import get_logger

log = get_logger("backtest")


@dataclass
class BacktestResult:
    """All outputs of a backtest run."""

    trades: pd.DataFrame
    equity_curve: pd.Series
    daily_equity: pd.Series
    drawdown: pd.Series
    monthly_returns: pd.DataFrame
    metrics: Dict[str, float]
    settings: Dict[str, float] = field(default_factory=dict)

    @property
    def has_trades(self) -> bool:
        return not self.trades.empty


class Backtester:
    """Runs the signal strategy over historical bars."""

    def __init__(self, settings: BacktestSettings) -> None:
        self.s = settings

    def run(self, sig_df: pd.DataFrame) -> BacktestResult:
        """
        Run the backtest on a frame produced by ``SignalGenerator.compute``.

        Required columns: open, high, low, close, buy_signal, sell_signal,
        buy_stop, buy_target, sell_stop, sell_target, buy_conf, sell_conf, session.
        """
        s = self.s
        n = len(sig_df)
        idx = sig_df.index
        o = sig_df["open"].to_numpy(float)
        h = sig_df["high"].to_numpy(float)
        lo = sig_df["low"].to_numpy(float)
        c = sig_df["close"].to_numpy(float)
        buy = sig_df["buy_signal"].to_numpy(bool)
        sell = sig_df["sell_signal"].to_numpy(bool)
        half_spread = s.spread / 2.0

        equity = s.initial_capital
        trades: List[dict] = []
        pos: Optional[dict] = None

        for i in range(n):
            # ---- Manage open position -----------------------------------
            if pos is not None and i > pos["i"]:
                d = pos["dir"]
                exit_px = reason = None
                stop, tgt = pos["stop"], pos["target"]
                if d == 1:
                    if o[i] <= stop:
                        exit_px, reason = o[i], "Stop (gap)"
                    elif o[i] >= tgt:
                        exit_px, reason = o[i], "Target (gap)"
                    elif lo[i] <= stop:
                        exit_px, reason = stop, "Stop"
                    elif h[i] >= tgt:
                        exit_px, reason = tgt, "Target"
                else:
                    if o[i] >= stop:
                        exit_px, reason = o[i], "Stop (gap)"
                    elif o[i] <= tgt:
                        exit_px, reason = o[i], "Target (gap)"
                    elif h[i] >= stop:
                        exit_px, reason = stop, "Stop"
                    elif lo[i] <= tgt:
                        exit_px, reason = tgt, "Target"
                if exit_px is None and s.max_bars_in_trade > 0 and \
                        i - pos["i"] >= s.max_bars_in_trade:
                    exit_px, reason = c[i], "Time exit"
                if exit_px is None and i == n - 1:
                    exit_px, reason = c[i], "End of data"
                if exit_px is not None:
                    fill = exit_px - d * half_spread
                    pnl = (fill - pos["fill"]) * d * pos["oz"]
                    equity += pnl
                    r_mult = pnl / pos["risk_usd"] if pos["risk_usd"] else 0.0
                    trades.append({
                        "entry_time": idx[pos["i"]], "exit_time": idx[i],
                        "direction": "BUY" if d == 1 else "SELL",
                        "entry": round(pos["entry"], 2), "stop": round(stop, 2),
                        "target": round(tgt, 2), "exit": round(exit_px, 2),
                        "exit_reason": reason, "bars_held": i - pos["i"],
                        "size_oz": round(pos["oz"], 3), "risk_usd": round(pos["risk_usd"], 2),
                        "pnl": round(pnl, 2), "r_multiple": round(r_mult, 2),
                        "confidence": pos["conf"], "session": pos["session"],
                        "equity": round(equity, 2),
                    })
                    pos = None

            # ---- Look for new entry ------------------------------------
            if pos is None and i < n - 1 and (buy[i] or sell[i]) and equity > 0:
                d = 1 if buy[i] else -1
                side = "buy" if d == 1 else "sell"
                stop = float(sig_df[f"{side}_stop"].iat[i])
                tgt = float(sig_df[f"{side}_target"].iat[i])
                fill = c[i] + d * half_spread
                dist = abs(fill - stop)
                if dist <= 0 or np.isnan(dist):
                    continue
                base = equity if s.compounding else s.initial_capital
                risk_usd = base * s.risk_percent / 100
                pos = {"i": i, "dir": d, "entry": c[i], "fill": fill, "stop": stop,
                       "target": tgt, "oz": risk_usd / dist, "risk_usd": risk_usd,
                       "conf": float(sig_df[f"{side}_conf"].iat[i]),
                       "session": str(sig_df["session"].iat[i])}

        trades_df = pd.DataFrame(trades)
        equity_curve = self._equity_curve(idx, trades_df)
        daily = equity_curve.resample("1D").last().ffill()
        dd = equity_curve / equity_curve.cummax() - 1
        metrics = self._metrics(trades_df, equity_curve, daily)
        monthly = self._monthly_returns(daily)
        log.info("Backtest complete: %d trades, net %.2f", len(trades_df),
                 metrics.get("net_profit", 0))
        return BacktestResult(trades_df, equity_curve, daily, dd, monthly, metrics,
                              settings=self.s.__dict__.copy())

    # ------------------------------------------------------------------ #
    def _equity_curve(self, idx: pd.DatetimeIndex, trades: pd.DataFrame) -> pd.Series:
        start = pd.Series([self.s.initial_capital], index=[idx[0]])
        if trades.empty:
            return pd.concat([start, pd.Series([self.s.initial_capital], index=[idx[-1]])])
        curve = pd.Series(trades["equity"].to_numpy(), index=pd.DatetimeIndex(
            trades["exit_time"]))
        end = pd.Series([float(trades["equity"].iloc[-1])], index=[idx[-1]])
        curve = pd.concat([start, curve, end])
        curve = curve[~curve.index.duplicated(keep="first")].sort_index()
        curve.name = "equity"
        return curve

    def _metrics(self, t: pd.DataFrame, eq: pd.Series, daily: pd.Series) -> Dict[str, float]:
        init = self.s.initial_capital
        m: Dict[str, float] = {"initial_capital": init, "final_equity": float(eq.iloc[-1]),
                               "number_of_trades": int(len(t))}
        m["net_profit"] = m["final_equity"] - init
        m["total_return_pct"] = m["net_profit"] / init * 100
        dd = eq / eq.cummax() - 1
        m["max_drawdown_pct"] = float(dd.min() * 100) if len(dd) else 0.0
        m["max_drawdown_usd"] = float((eq - eq.cummax()).min()) if len(eq) else 0.0

        if t.empty:
            m.update(win_rate=0.0, profit_factor=0.0, sharpe_ratio=0.0, average_win=0.0,
                     average_loss=0.0, expected_value=0.0, expected_r=0.0,
                     max_consecutive_losses=0, wins=0, losses=0, avg_bars_held=0.0)
            return m

        wins, losses = t[t["pnl"] > 0], t[t["pnl"] <= 0]
        gross_win, gross_loss = wins["pnl"].sum(), -losses["pnl"].sum()
        m["wins"], m["losses"] = int(len(wins)), int(len(losses))
        m["win_rate"] = len(wins) / len(t) * 100
        m["profit_factor"] = float(gross_win / gross_loss) if gross_loss > 0 else float("inf")
        m["average_win"] = float(wins["pnl"].mean()) if len(wins) else 0.0
        m["average_loss"] = float(losses["pnl"].mean()) if len(losses) else 0.0
        m["expected_value"] = float(t["pnl"].mean())
        m["expected_r"] = float(t["r_multiple"].mean())
        m["avg_bars_held"] = float(t["bars_held"].mean())

        streak = best = 0
        for p in t["pnl"]:
            streak = streak + 1 if p <= 0 else 0
            best = max(best, streak)
        m["max_consecutive_losses"] = int(best)

        rets = daily.pct_change().dropna()
        m["sharpe_ratio"] = float(rets.mean() / rets.std() * np.sqrt(252)) \
            if len(rets) > 1 and rets.std() > 0 else 0.0
        return m

    @staticmethod
    def _monthly_returns(daily: pd.Series) -> pd.DataFrame:
        if daily.empty:
            return pd.DataFrame()
        monthly_eq = daily.resample("ME").last()
        prev = monthly_eq.shift(1)
        prev.iloc[0] = daily.iloc[0]
        rets = (monthly_eq / prev - 1) * 100
        tbl = pd.DataFrame({"year": rets.index.year, "month": rets.index.strftime("%b"),
                            "ret": rets.to_numpy()})
        months = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct",
                  "Nov", "Dec"]
        pivot = tbl.pivot_table(index="year", columns="month", values="ret", aggfunc="sum")
        pivot = pivot.reindex(columns=[m for m in months if m in pivot.columns])
        yearly = daily.resample("YE").last()
        yprev = yearly.shift(1)
        yprev.iloc[0] = daily.iloc[0]
        pivot["Year"] = ((yearly / yprev - 1) * 100).to_numpy()
        return pivot.round(2)
