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
| **Dashboard** | Decision-first trade card, current source/status, spread, session and regime, signal history and an interactive chart |
| **Signals** | Current BUY / SELL / NO TRADE with entry, stop, target, R:R, confidence and reasoning; a ✓/✗ checklist of every rule; confidence breakdown; signal history and a database log |
| **Risk Calculator** | Account size + risk % → position size (oz), lot size, max loss, reward, R:R, with a step-by-step explanation. Pre-filled from the current signal |
| **Backtesting** | Compare 80%, 85% and 90% confidence floors; profit factor, win rate, expectancy, drawdown, trade count and a historical threshold recommendation |
| **Trade Journal** | SQLite journal with signal confidence, grade, regime, spread and session reporting, plus trade outcomes and CSV export/import |
| **Settings** | OANDA environment, spread limit, confidence threshold and weights, optional Telegram alerts, data source, risk defaults, ML dataset and database maintenance |
| **About** | Workflow, methodology and disclaimer |

**Technical engine:** EMA50, EMA200, RSI14, ATR14, ADX14, plus momentum, volatility,
session, spread and regime features. The default minimum confidence is 80%; setups
below the configured floor are suppressed. Grades: A+ (90-100), A (85-89), B (80-84);
below 80 is ignored. A qualified signal also requires a known spread at or below the
configured limit (default $0.80/oz).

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

**Confidence score (0–100):** trend alignment 30 · ADX strength 20 · momentum 15 ·
pullback quality 15 · session quality 10 · spread quality 10. Weights can be adjusted
in Settings and must total 100.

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
│   ├── data.py                 # Provider-neutral market data and fallback sources
│   ├── indicators.py           # TechnicalAnalyzer: indicators + derived metrics
│   ├── sessions.py             # DST-aware trading-session detection
│   ├── signals.py              # SignalGenerator + confidence model
│   ├── risk.py                 # RiskCalculator
│   ├── backtest.py             # Backtester + performance metrics
│   ├── database.py             # SQLite layer (tables auto-created)
│   └── ml_pipeline.py          # MLDatasetBuilder
├── services/
│   ├── data_provider.py        # OANDA → Alpha Vantage → Yahoo provider facade
│   ├── oanda_provider.py       # OANDA read-only candles and pricing
│   └── telegram_alerts.py      # Optional qualified-signal alerts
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
Runtime dependencies are declared in `requirements.txt`: Streamlit 1.50+, pandas
2.2+, NumPy 1.26+, Plotly 5.22+, yfinance 0.2.54+, `ta` 0.11+, and requests 2.31+.
pytest 8.3+ is included for development and page smoke tests. Major upgrades are
bounded to avoid unverified breaking changes.

```bash
# 1. Get the code
git clone https://github.com/Kamunyamike/Quant-Trading-Assistant.git
cd Quant-Trading-Assistant

# 2. Create a virtual environment
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS / Linux:
source .venv/bin/activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. (Optional) configure credentials
# Windows: copy .streamlit\secrets.toml.example .streamlit\secrets.toml
# macOS/Linux: cp .streamlit/secrets.toml.example .streamlit/secrets.toml
# then add only the credentials you use (see below)

# 5. Start the app
streamlit run app.py
```

The app opens at <http://localhost:8501>.

**Run the tests:** `pytest -q` (pytest is installed with `requirements.txt`).

---

## Put it on GitHub

```bash
git add .
git commit -m "Describe your changes"
git push origin main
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
     OANDA_API_KEY = "your-oanda-api-token"
     OANDA_ACCOUNT_ID = "your-oanda-account-id"
     TELEGRAM_BOT_TOKEN = "your-telegram-bot-token"
     TELEGRAM_CHAT_ID = "your-telegram-chat-id"
     ```
     All credentials are optional. OANDA is preferred; Alpha Vantage and Yahoo are
     fallbacks. Telegram alerts are off by default and require enabling in Settings.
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
| 1 | OANDA | Preferred source; configure API token and account ID. Select practice or live pricing environment in Settings. The app only reads candles/prices and never submits orders |
| 2 | Alpha Vantage `XAU/USD` | Fallback; requires `ALPHA_VANTAGE_API_KEY`. Free tier is rate-limited; intraday availability may vary |
| 3 | Yahoo Finance `GC=F`, then `XAUUSD=X` | Fallback only. Futures prices may differ from spot, and neither Yahoo nor Alpha Vantage provides a verified live spread |
| – | Demo mode | Synthetic prices and spread for offline testing only. Explicitly enabled in Settings and marked in the app |

Signals from Alpha Vantage or Yahoo data are suppressed unless a verified spread is
available. They remain usable for charts and analysis; no spread-based trade
recommendation or Telegram alert is generated without the spread check passing.
OANDA practice is the default environment. Live mode still only reads market data.
Do not place actual trades solely based on this application.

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
| "Could not load market data" | Check OANDA credentials/environment, then Alpha Vantage key or Yahoo availability; press **Refresh data**. Enable Demo mode to explore without a provider |
| No signals for days | Normal. The rules are strict on purpose. Check the rule checklist on the Signals page to see what is missing |
| Journal disappeared on Streamlit Cloud | The cloud disk was reset. Import your last CSV backup |
| `ModuleNotFoundError` | Activate your virtual environment and re-run `pip install -r requirements.txt` |

---

## Disclaimer

For education and research only. **Not financial advice.** Trading leveraged
products such as gold CFDs or futures carries a high risk of losing money. Practise on
a demo account first.
