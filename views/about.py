"""About page: methodology and disclaimer."""

from __future__ import annotations

import streamlit as st

from quant.config import APP_NAME, APP_VERSION


def render(timeframe: str) -> None:  # noqa: ARG001
    st.title("About")
    st.markdown(f"""
**{APP_NAME}** · v{APP_VERSION}

A signal-analysis assistant for part-time XAUUSD (gold) traders. It watches the
market for you, tells you when a high-quality trend-pullback setup appears, sizes
the position, backtests the rules, and keeps your trading journal.
**It never places trades.**

### Daily workflow (5 minutes)
1. Open **Dashboard** — trend, volatility, session and signal status at a glance.
2. If the status is *Buy Setup* or *Sell Setup*, open **Signals** to read the levels,
   rule checklist and confidence breakdown.
3. Click **Size this trade** → the **Risk Calculator** gives your lot size.
4. Place the trade on your **demo** account, then click **Log to journal**.
5. Update the result when it closes. Review **Trade Journal** weekly.

### Strategy: trend pullback
| | BUY | SELL |
|---|---|---|
| Trend | EMA50 > EMA200 | EMA50 < EMA200 |
| Location | Price above EMA200 | Price below EMA200 |
| Momentum | RSI14 > 50 | RSI14 < 50 |
| Strength | ADX14 > 25 | ADX14 > 25 |
| Entry zone | within ±1 ATR of EMA50 | within ±1 ATR of EMA50 |
| Quality | Reward:Risk ≥ 2 | Reward:Risk ≥ 2 |

**Stop:** beyond the 10-bar swing low/high plus a 0.25 ATR buffer, kept between 1 and
3 ATR. **Target:** 3 ATR from entry. All parameters are adjustable in Settings.

### Confidence score (0–100)
Trend alignment 30 · RSI alignment 20 · ADX strength 20 · ATR volatility 15 ·
Market session 15. 0–40 Weak, 40–70 Medium, 70–100 Strong.

### Data
Yahoo Finance first (default `GC=F` COMEX gold futures — usually a few dollars
above spot), Alpha Vantage spot XAU/USD as fallback. Yahoo intraday data is
delayed roughly 10–15 minutes.

### Disclaimer
This software is for education and research. It is **not financial advice**.
Trading leveraged products such as gold CFDs or futures carries a high risk of
loss. Backtest results are hypothetical and do not include every real-world cost.
Practise on a demo account first.
""")
