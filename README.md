# 🥇 XAUUSD Quant Trading Assistant

A Streamlit app for **part-time gold traders**. It watches XAUUSD for you, flags
high-quality trend-pullback setups, sizes your position, backtests the rules and keeps
your trading journal, so you only need to check in, read the signal and place a demo
trade by hand.

> **The app never places trades.** It is an analysis tool, not financial advice.

---

## Features

| Page | What it does |
|---|---|
| **Dashboard** | Live price, trend (Bullish/Bearish/Neutral), volatility (Low/Moderate/High), current session (Asian/London/New York, DST-aware), signal status, a plain-English market brief and an interactive chart |
| **Signals** | Current BUY / SELL / NO TRADE with entry, stop, target, R:R, confidence and reasoning; a ✓/✗ checklist of every rule; confidence breakdown; signal history and a database log |
| **Risk Calculator** | Account size + risk % → position size (oz), lot size, max loss, reward, R:R, with a step-by-step explanation. Pre-filled from the current signal |
| **Backtesting** | Pick dates and run. Net profit, profit factor, win rate, Sharpe, max drawdown, average win/loss, expected value, trade count, equity curve, monthly returns heatmap, trades on the chart, trade log, CSV exports |
| **Trade Journal** | SQLite journal (trade_id, date, signal, entry, stop, target, result, profit_loss, notes, emotion + setup, session, exit, lots). Win rate, average reward, best/worst setup, monthly performance, P/L by emotion and session, inline editing, CSV export/import |
| **Settings** | Data source, strategy parameters, risk defaults, ML dataset, database maintenance |
| **About** | Workflow, methodology and disclaimer |

**Technical engine:** EMA50, EMA200, RSI14, ATR14, ADX14, plus trend strength,
distance from moving averages (% and ATR), momentum score, volatility score and a
market-regime detector.

**ML preparation:** every time new live bars load, a feature dataset (EMA spread,
RSI, ATR, ADX, price change, volume, future return) is saved to
`data/ml/xauusd_<tf>_features.csv` and the `ml_features` SQLite table. No models are
trained yet.

---

## Strategy

A signal fires **only when every rule passes** on the last *completed* bar.

| Rule | BUY | SELL |
|---|---|---|
| Trend | EMA50 > EMA200 | EMA50 < EMA200 |
| Location | Price above EMA200 | Price below EMA200 |
| Momentum | RSI > 50 | RSI < 50 |
| Strength | ADX > 25 | ADX > 25 |
| Pullback | Price within ±1 ATR of EMA50 | Price within ±1 ATR of EMA50 |
| Quality | Reward:Risk ≥ 2 | Reward:Risk ≥ 2 |

* **Entry:** close of the signal bar
* **Stop:** beyond the 10-bar swing low/high + 0.25 ATR, kept between 1 and 3 ATR
* **Target:** 3 ATR from entry (so R:R ≥ 2 requires a stop no wider than 1.5 ATR)

**Confidence score (0–100):** trend alignment 30 · RSI alignment 20 · ADX strength 20 ·
ATR volatility 15 · market session 15. 0–40 Weak, 40–70 Medium, 70–100 Strong.

Every parameter can be changed on the Settings page.

---

## Project structure

```
xauusd-quant-assistant/
├── app.py                      # Streamlit entry point + sidebar navigation
├── requirements.txt
├── pytest.ini
├── README.md
├── .gitignore
├── .streamlit/
│   ├── config.toml             # dark theme
│   └── secrets.toml.example    # copy to secrets.toml (git-ignored)
├── quant/                      # core engine (no Streamlit imports, fully testable)
│   ├── config.py               # typed settings, paths, secrets access
│   ├── logger.py               # logging setup
│   ├── data.py                 # Yahoo → Alpha Vantage → (demo) data loader
│   ├── indicators.py           # TechnicalAnalyzer: indicators + derived metrics
│   ├── sessions.py             # DST-aware trading-session detection
│   ├── signals.py              # SignalGenerator + confidence model
│   ├── risk.py                 # RiskCalculator
│   ├── backtest.py             # Backtester + performance metrics
│   ├── database.py             # SQLite layer (tables auto-created)
│   └── ml_pipeline.py          # MLDatasetBuilder
├── ui/                         # Streamlit presentation layer
│   ├── theme.py                # colour tokens
│   ├── styles.py               # global CSS
│   ├── components.py           # KPI cards, signal card, checklists
│   ├── charts.py               # Plotly charts
│   └── state.py                # caching, settings, shared analysis pipeline
├── views/                      # one module per page
│   ├── dashboard.py  signals.py  risk_calculator.py  backtesting.py
│   ├── journal.py    settings_page.py  about.py
├── tests/
│   ├── test_engine.py          # unit tests for the engine (no network)
│   └── test_app.py             # renders every page in demo mode
└── data/                       # SQLite DB + ML datasets (created at runtime)
```

---

## Run locally

Requires **Python 3.10 – 3.13** (3.11 recommended).

```bash
# 1. Get the code
git clone https://github.com/<your-username>/xauusd-quant-assistant.git
cd xauusd-quant-assistant

# 2. Create a virtual environment
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS / Linux:
source .venv/bin/activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. (Optional) add your Alpha Vantage key
# Windows: copy .streamlit\secrets.toml.example .streamlit\secrets.toml
# macOS/Linux: cp .streamlit/secrets.toml.example .streamlit/secrets.toml
# then edit the file and paste your key

# 5. Start the app
streamlit run app.py
```

The app opens at <http://localhost:8501>.

**Run the tests:** `pytest -q` (pytest is installed with `requirements.txt`).

---

## Put it on GitHub

```bash
cd xauusd-quant-assistant
git init
git add .
git commit -m "XAUUSD Quant Trading Assistant v1.0"
git branch -M main
git remote add origin https://github.com/<your-username>/xauusd-quant-assistant.git
git push -u origin main
```

`.gitignore` already excludes `secrets.toml`, the database and generated datasets.
Double-check that `.streamlit/secrets.toml` is **not** in `git status` before pushing.

---

## Deploy to Streamlit Community Cloud

1. Push the project to a GitHub repository (public or private).
2. Go to <https://share.streamlit.io> and sign in with GitHub.
3. Click **Create app** → **Deploy a public app from GitHub**.
4. Choose your repository, branch `main`, and main file path **`app.py`**.
5. Open **Advanced settings**:
   * **Python version:** 3.11
   * **Secrets:** paste
     ```toml
     ALPHA_VANTAGE_API_KEY = "your-key"
     ```
     (optional - only needed for the fallback data source; free key at
     <https://www.alphavantage.co/support/#api-key>)
6. Click **Deploy**. The first build takes a few minutes.

To update the app later, just `git push`; Streamlit Cloud redeploys automatically.

### ⚠ Important: data persistence on Streamlit Cloud

Streamlit Cloud's file system is **temporary**. The SQLite database (journal, signal
log, settings) is wiped whenever the app restarts, sleeps for a long time or is
redeployed. To keep your journal:

* Use **Trade Journal → Export journal CSV** regularly, and
* **Import journal CSV** after a restart.

Running locally keeps everything permanently in `data/trading.db`.

---

## Data sources

| Priority | Source | Notes |
|---|---|---|
| 1 | Yahoo Finance `GC=F` | COMEX gold futures. Free, reliable, ~10–15 min delayed. Usually a few dollars **above** spot XAUUSD, so your broker's price will differ slightly |
| 1b | Yahoo Finance `XAUUSD=X` | Spot, tried if `GC=F` fails (not always available) |
| 2 | Alpha Vantage `XAU/USD` | Fallback; needs `ALPHA_VANTAGE_API_KEY`. Free tier is rate-limited and intraday FX may require a premium plan; daily data works on the free tier |
| – | Demo mode | Synthetic prices for offline testing only. Off by default; a warning banner shows when it is on |

Yahoo intraday history limits: **15m ≈ 60 days**, **1h / 4h ≈ 2 years**, daily = many years.
The backtester clamps your date range to what is available and tells you.

Because futures and your broker's spot price differ by a few dollars, read the
signal's **distances** (stop and target relative to entry) and apply them to your
broker's live price when you place a demo trade.

---

## Backtest assumptions

* Entry at the signal bar's close; one position at a time
* Stop and target checked against each later bar's high/low; if both are hit in the
  same bar, the **stop** is assumed (conservative)
* Price gaps through a level fill at the bar's open
* Spread cost (default $0.30/oz) charged half on entry, half on exit
* Risk per trade = % of current equity (compounding) or of starting capital
* Sharpe ratio uses daily equity returns, annualised with √252

Backtests are hypothetical. Slippage, swaps and commissions vary by broker.

---

## Troubleshooting

| Problem | Fix |
|---|---|
| "Could not load market data" | Yahoo may be rate-limiting. Wait a minute and press **Refresh data**, add an Alpha Vantage key, or try another symbol in Settings |
| No signals for days | Normal. The rules are strict on purpose. Check the rule checklist on the Signals page to see what is missing |
| Journal disappeared on Streamlit Cloud | The cloud disk was reset. Import your last CSV backup |
| `ModuleNotFoundError` | Activate your virtual environment and re-run `pip install -r requirements.txt` |

---

## Disclaimer

For education and research only. **Not financial advice.** Trading leveraged
products such as gold CFDs or futures carries a high risk of losing money. Practise on
a demo account first.
