"""Interactive Plotly charts (dark theme)."""

from __future__ import annotations

from typing import List, Optional

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from quant.config import TIMEFRAMES
from quant.signals import Signal
from ui import theme as t

CONFIG = {"displaylogo": False, "scrollZoom": True,
          "modeBarButtonsToRemove": ["lasso2d", "select2d", "autoScale2d"]}


def _base_layout(fig: go.Figure, height: int, title: str = "") -> go.Figure:
    fig.update_layout(
        template="plotly_dark", height=height, paper_bgcolor=t.SURFACE,
        plot_bgcolor=t.SURFACE, font=dict(family=t.FONT, color=t.TEXT, size=12),
        margin=dict(l=10, r=10, t=40 if title else 16, b=10),
        title=dict(text=title, x=0.01, font=dict(size=15)) if title else None,
        legend=dict(orientation="h", yanchor="bottom", y=1.01, xanchor="left", x=0,
                    bgcolor="rgba(0,0,0,0)"),
        hovermode="x unified", hoverlabel=dict(bgcolor=t.SURFACE_2, font_color=t.TEXT),
        xaxis_rangeslider_visible=False,
    )
    fig.update_xaxes(gridcolor=t.GRID, zeroline=False, showspikes=True, spikemode="across",
                     spikecolor=t.TEXT_MUTED, spikethickness=1, spikedash="dot")
    fig.update_yaxes(gridcolor=t.GRID, zeroline=False, side="right")
    return fig


def _rangebreaks(index: pd.DatetimeIndex, timeframe: str) -> List[dict]:
    """Hide market-closed gaps (weekends, daily breaks) so candles are contiguous."""
    if len(index) < 3:
        return []
    if timeframe == "1d":
        return [dict(bounds=["sat", "mon"])]
    minutes = TIMEFRAMES[timeframe]["minutes"]
    full = pd.date_range(index[0], index[-1], freq=f"{minutes}min")
    missing = full.difference(index)
    if len(missing) == 0 or len(missing) > 20000:
        return []
    return [dict(values=missing.tz_convert(None).astype(str).tolist(),
                 dvalue=minutes * 60 * 1000)]


def _first_of_runs(mask: pd.Series) -> pd.Series:
    """True only on the first bar of each consecutive run of True values."""
    m = mask.fillna(False).astype(bool)
    return m & ~m.shift(1, fill_value=False)


def price_chart(sig_df: pd.DataFrame, timeframe: str, bars: int = 300,
                signal: Optional[Signal] = None, trades: Optional[pd.DataFrame] = None,
                show_signals: bool = True, show_indicators: bool = True,
                title: str = "") -> go.Figure:
    """
    Candlestick chart with EMA50/EMA200, historical buy/sell markers,
    current stop/target levels, optional backtest trades, and RSI/ADX panels.
    """
    df = sig_df.tail(bars)
    x = df.index.tz_convert(None)
    rows = 3 if show_indicators else 1
    heights = [0.64, 0.18, 0.18] if show_indicators else [1.0]
    fig = make_subplots(rows=rows, cols=1, shared_xaxes=True, vertical_spacing=0.05,
                        row_heights=heights)

    fig.add_trace(go.Candlestick(
        x=x, open=df["open"], high=df["high"], low=df["low"], close=df["close"],
        name="XAUUSD", increasing_line_color=t.CANDLE_UP, decreasing_line_color=t.CANDLE_DOWN,
        increasing_fillcolor=t.CANDLE_UP, decreasing_fillcolor=t.CANDLE_DOWN,
        line=dict(width=1), showlegend=False), row=1, col=1)
    fig.add_trace(go.Scatter(x=x, y=df["ema_fast"], name="EMA50",
                             line=dict(color=t.BLUE, width=2)), row=1, col=1)
    fig.add_trace(go.Scatter(x=x, y=df["ema_slow"], name="EMA200",
                             line=dict(color=t.ORANGE, width=2)), row=1, col=1)

    if show_signals and "buy_signal" in df:
        for side, col, sym, color, anchor in (
            ("buy", "buy_signal", "triangle-up", t.GOOD, "low"),
            ("sell", "sell_signal", "triangle-down", t.BAD, "high"),
        ):
            pts = df[_first_of_runs(df[col])]
            if pts.empty:
                continue
            offset = pts["atr"] * (-0.6 if side == "buy" else 0.6)
            fig.add_trace(go.Scatter(
                x=pts.index.tz_convert(None), y=pts[anchor] + offset, mode="markers",
                name=f"{side.title()} signal",
                marker=dict(symbol=sym, size=12, color=color,
                            line=dict(color=t.SURFACE, width=2)),
                customdata=np.stack([pts["close"], pts[f"{side}_stop"],
                                     pts[f"{side}_target"], pts[f"{side}_conf"]], axis=1),
                hovertemplate=(f"<b>{side.upper()}</b><br>Entry %{{customdata[0]:.2f}}"
                               "<br>Stop %{customdata[1]:.2f}<br>Target %{customdata[2]:.2f}"
                               "<br>Confidence %{customdata[3]:.0f}%<extra></extra>"),
            ), row=1, col=1)

    if signal is not None and signal.is_trade:
        for level, label, color in ((signal.entry, "Entry", t.TEXT_MUTED),
                                    (signal.stop, "Stop", t.BAD),
                                    (signal.target, "Target", t.GOOD)):
            fig.add_hline(y=level, line=dict(color=color, width=1.5, dash="dash"),
                          annotation_text=f"{label} {level:,.2f}",
                          annotation_position="top left",
                          annotation_font=dict(color=t.TEXT, size=11), row=1, col=1)

    if trades is not None and not trades.empty:
        _add_trades(fig, trades, df.index[0], df.index[-1])

    if show_indicators:
        fig.add_trace(go.Scatter(x=x, y=df["rsi"], name="RSI14",
                                 line=dict(color=t.VIOLET, width=1.6)), row=2, col=1)
        for lvl, dash in ((70, "dot"), (50, "dash"), (30, "dot")):
            fig.add_hline(y=lvl, line=dict(color=t.NEUTRAL, width=1, dash=dash), row=2, col=1)
        fig.add_trace(go.Scatter(x=x, y=df["adx"], name="ADX14",
                                 line=dict(color=t.AQUA, width=1.6)), row=3, col=1)
        fig.add_hline(y=25, line=dict(color=t.NEUTRAL, width=1, dash="dash"), row=3, col=1)
        fig.update_yaxes(title_text="RSI", range=[0, 100], row=2, col=1)
        fig.update_yaxes(title_text="ADX", row=3, col=1)

    _base_layout(fig, 720 if show_indicators else 480, title)
    fig.update_xaxes(rangebreaks=_rangebreaks(df.index, timeframe))
    return fig


def _add_trades(fig: go.Figure, trades: pd.DataFrame, start: pd.Timestamp,
                end: pd.Timestamp) -> None:
    tr = trades[(trades["entry_time"] >= start) & (trades["entry_time"] <= end)]
    if tr.empty:
        return
    et = pd.DatetimeIndex(tr["entry_time"]).tz_convert(None)
    xt = pd.DatetimeIndex(tr["exit_time"]).tz_convert(None)
    win = tr["pnl"] > 0

    def segs(x0, x1, y0, y1):
        xs, ys = [], []
        for a, b, c, d in zip(x0, x1, y0, y1):
            xs += [a, b, None]
            ys += [c, d, None]
        return xs, ys

    for mask, color, name in ((win, t.GOOD, "Winning trade"), (~win, t.BAD, "Losing trade")):
        if mask.any():
            xs, ys = segs(et[mask.values], xt[mask.values], tr.loc[mask, "entry"],
                          tr.loc[mask, "exit"])
            fig.add_trace(go.Scatter(x=xs, y=ys, mode="lines", name=name,
                                     line=dict(color=color, width=2, dash="dot"),
                                     hoverinfo="skip"), row=1, col=1)
    for col, color, name in (("stop", t.BAD, "Trade stop"), ("target", t.GOOD, "Trade target")):
        xs, ys = segs(et, xt, tr[col], tr[col])
        fig.add_trace(go.Scatter(x=xs, y=ys, mode="lines", name=name, opacity=0.7,
                                 line=dict(color=color, width=1.5), hoverinfo="skip",
                                 legendgroup=name), row=1, col=1)
    fig.add_trace(go.Scatter(
        x=et, y=tr["entry"], mode="markers", name="Entry",
        marker=dict(symbol=np.where(tr["direction"] == "BUY", "triangle-up", "triangle-down"),
                    color=np.where(tr["direction"] == "BUY", t.GOOD, t.BAD), size=11,
                    line=dict(color=t.TEXT, width=1)),
        customdata=np.stack([tr["direction"], tr["stop"], tr["target"]], axis=1),
        hovertemplate="<b>%{customdata[0]}</b> entry %{y:.2f}<br>Stop %{customdata[1]}"
                      "<br>Target %{customdata[2]}<extra></extra>"), row=1, col=1)
    fig.add_trace(go.Scatter(
        x=xt, y=tr["exit"], mode="markers", name="Exit",
        marker=dict(symbol="x", color=np.where(win, t.GOOD, t.BAD), size=9),
        customdata=np.stack([tr["exit_reason"], tr["pnl"]], axis=1),
        hovertemplate="Exit %{y:.2f} (%{customdata[0]})<br>P/L $%{customdata[1]}"
                      "<extra></extra>"), row=1, col=1)


def equity_chart(equity: pd.Series, drawdown: pd.Series) -> go.Figure:
    """Equity curve with drawdown panel below."""
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.7, 0.3],
                        vertical_spacing=0.04)
    x = equity.index.tz_convert(None)
    fig.add_trace(go.Scatter(x=x, y=equity, name="Equity", line=dict(color=t.GOLD, width=2),
                             line_shape="hv",
                             hovertemplate="$%{y:,.2f}<extra>Equity</extra>"), row=1, col=1)
    fig.add_trace(go.Scatter(x=x, y=drawdown * 100, name="Drawdown", fill="tozeroy",
                             line=dict(color=t.BAD, width=1.5), line_shape="hv",
                             fillcolor="rgba(235,98,99,0.2)",
                             hovertemplate="%{y:.2f}%<extra>Drawdown</extra>"), row=2, col=1)
    fig.update_yaxes(title_text="Equity ($)", row=1, col=1)
    fig.update_yaxes(title_text="DD (%)", row=2, col=1)
    _base_layout(fig, 460, "Equity curve & drawdown")
    fig.update_layout(showlegend=False)
    return fig


def monthly_heatmap(monthly: pd.DataFrame, title: str = "Monthly returns (%)") -> go.Figure:
    """Year x month returns heatmap with values printed in each cell."""
    data = monthly.copy()
    z = data.to_numpy(dtype=float)
    lim = float(np.nanmax(np.abs(z))) if np.isfinite(z).any() else 1.0
    lim = lim or 1.0
    text = np.where(np.isnan(z), "", np.vectorize(lambda v: f"{v:+.1f}")(np.nan_to_num(z)))
    fig = go.Figure(go.Heatmap(
        z=z, x=list(data.columns), y=[str(i) for i in data.index], text=text,
        texttemplate="%{text}", textfont=dict(size=11), zmid=0, zmin=-lim, zmax=lim,
        colorscale=[[0, t.BAD], [0.5, "#2a3142"], [1, t.GOOD]], xgap=2, ygap=2,
        hovertemplate="%{y} %{x}: %{z:.2f}%<extra></extra>", colorbar=dict(title="%"),
    ))
    _base_layout(fig, 120 + 38 * max(len(data), 1), title)
    fig.update_layout(hovermode="closest")
    fig.update_xaxes(showspikes=False, side="top")
    fig.update_yaxes(showspikes=False, side="left", autorange="reversed")
    return fig


def confidence_bars(components: dict, weights: dict) -> go.Figure:
    """Horizontal bars: points earned vs maximum for each confidence component."""
    names = list(weights)
    earned = [components.get(k, 0) for k in names]
    maxes = [weights[k] for k in names]
    labels = [k.replace("_", " ").title() for k in names]
    fig = go.Figure()
    fig.add_trace(go.Bar(y=labels, x=maxes, orientation="h", name="Max",
                         marker=dict(color=t.SURFACE_2), hoverinfo="skip"))
    fig.add_trace(go.Bar(y=labels, x=earned, orientation="h", name="Earned",
                         marker=dict(color=t.GOLD, cornerradius=4),
                         text=[f"{e:.1f} / {m}" for e, m in zip(earned, maxes)],
                         textposition="outside", textfont=dict(color=t.TEXT),
                         hovertemplate="%{y}: %{x:.1f} pts<extra></extra>"))
    _base_layout(fig, max(260, 34 * len(names) + 60), "Confidence breakdown")
    fig.update_layout(barmode="overlay", showlegend=False, hovermode="closest",
                      xaxis=dict(range=[0, max(maxes, default=1) * 1.4], showspikes=False))
    fig.update_yaxes(side="left", autorange="reversed", showspikes=False)
    return fig


def bar_chart(x, y, title: str, y_title: str = "", money: bool = True) -> go.Figure:
    """Simple single-series bar chart, green for positive, red for negative values."""
    y = pd.Series(y, dtype=float)
    colors = np.where(y >= 0, t.GOOD, t.BAD)
    fmt = "$%{y:,.2f}" if money else "%{y:.2f}"
    fig = go.Figure(go.Bar(x=list(x), y=y, marker=dict(color=colors, cornerradius=4),
                           hovertemplate=f"%{{x}}: {fmt}<extra></extra>"))
    _base_layout(fig, 320, title)
    fig.update_layout(hovermode="closest", showlegend=False, bargap=0.25)
    fig.update_yaxes(title_text=y_title, side="left")
    fig.update_xaxes(showspikes=False)
    return fig


def line_chart(x, y, title: str, y_title: str = "") -> go.Figure:
    """Single-series line chart (e.g. cumulative P/L)."""
    fig = go.Figure(go.Scatter(x=list(x), y=list(y), mode="lines+markers",
                               line=dict(color=t.GOLD, width=2), marker=dict(size=8),
                               hovertemplate="%{x}: $%{y:,.2f}<extra></extra>"))
    _base_layout(fig, 320, title)
    fig.update_layout(showlegend=False)
    fig.update_yaxes(title_text=y_title, side="left")
    return fig
