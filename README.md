# Market Intelligence

A crypto market analysis and paper-trading lab: deterministic indicators and signals, walk-forward backtesting, Monte Carlo volatility ranges, a no-code strategy engine and a portfolio risk guard. An LLM only explains numbers that were already computed; it never sees raw candles and is never asked to predict prices.

Built as a module of my AI Orchestra platform, and runnable on its own.

## Design principles

- **No fake data.** Every number comes from Binance's public REST API (no key needed) or is clearly labelled as a statistical projection.
- **The LLM narrates, it does not decide.** It receives a compact JSON snapshot of computed values.
- **Propose, never silently apply.** Nothing moves (virtual) money without an explicit user confirmation.
- **No look-ahead.** Backtests walk forward one closed candle at a time; strategy results use a chronological 60/20/20 train/validation/test split, never a random one.

## Modules (`orchestra_market/`)

| Area | Modules |
| --- | --- |
| Data and maths | `data.py` (Binance REST, TTL cache), `indicators.py` (RSI, MACD, EMA, Bollinger, ATR; pure Python), `structure.py` (swings, support/resistance), `regime.py` (trend / range / volatility), `signals.py` (scored snapshot), `correlation.py`, `ob_history.py` (order-book imbalance over time) |
| Analysis | `analysis.py` (snapshot and numbers-only LLM prompt), `agent.py` (conversational analyst), `backtest.py` (does the signal score predict the next move?), `projection.py` (Monte Carlo, 2,000 paths, 10th–90th percentile band) |
| Paper trading | `paper.py` (spot, preview-then-confirm), `leverage.py` (isolated margin with real liquidation maths), `strategy.py` (JSON rule engine, no arbitrary code), `autotrade.py` (suggestions only, off by default) |
| Risk and reporting | `risk.py` (exposure, correlated bets, daily-loss kill switch, per-order caps), `performance.py` (win rate, profit factor, max drawdown), `alerts.py`, `notify.py` (WhatsApp via the user's own Twilio account) |

`market.py` is a Flask blueprint that exposes all of this under `/market` and `/market/api/*`.

## Run

```bash
pip install -r requirements.txt
python run.py
# open http://127.0.0.1:5000/market
```

Without an LLM router the AI narrative and chat are disabled; everything else works.

**Not financial advice.** Paper trading only; no real orders are ever placed.

## Stack

Python (standard library for all maths), Flask, Binance public REST API.

## Author

Ali Farashah – [LinkedIn](https://www.linkedin.com/in/ali-hosseini-farashah-6988a313a) · [GitHub](https://github.com/alifarashah67)
