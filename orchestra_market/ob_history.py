# -*- coding: utf-8 -*-
"""
orchestra_market/ob_history.py — order-book-imbalance sampled over time.

Binance has no historical order-book API at all (a book is a live snapshot,
not a time series a REST endpoint can hand you retroactively) — unlike
funding rate and open interest, which Binance genuinely does keep history
for (see data.py's get_funding_rate_history / get_open_interest_history).

So this is the one series in the "swap any indicator into the main chart"
feature that is honestly forward-only: a lightweight background sampler
that records the imbalance value periodically FROM NOW ON, per symbol.
Same "no backfill, no pretending" pattern already used for the paper
trading equity curve — the chart for this will simply be short (or empty)
right after this deploys, and grow over time. Never claims otherwise.
"""

import json
import os
import stat
import threading
import time

from . import data as market_data

_PATH = os.environ.get("MARKET_OB_HISTORY_PATH", "/app/data/market_ob_history.json")
POLL_INTERVAL_S = 60
MAX_POINTS_PER_SYMBOL = 1000

_lock = threading.Lock()
_watcher_started = False


def _ensure_dir(path):
    d = os.path.dirname(path)
    if d and not os.path.isdir(d):
        os.makedirs(d, exist_ok=True)


def _load_all():
    if not os.path.exists(_PATH):
        return {}
    try:
        with open(_PATH, encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return {}


def _save_all(all_data):
    _ensure_dir(_PATH)
    tmp = _PATH + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(all_data, f)
    os.replace(tmp, _PATH)
    os.chmod(_PATH, stat.S_IRUSR | stat.S_IWUSR)


def get_history(symbol):
    symbol = symbol.upper()
    all_data = _load_all()
    return all_data.get(symbol, [])


def _sample_once():
    all_data = _load_all()
    changed = False
    for symbol in market_data.CRYPTO_SYMBOLS:  # order book / futures-style concept, crypto-only
        ob = market_data.get_order_book_imbalance(symbol)
        if ob is None:
            continue
        series = all_data.setdefault(symbol, [])
        series.append({"t": int(time.time()), "value": ob["imbalance"]})
        all_data[symbol] = series[-MAX_POINTS_PER_SYMBOL:]
        changed = True
    if changed:
        with _lock:
            _save_all(all_data)


def _watch_loop():
    while True:
        try:
            _sample_once()
        except Exception:
            pass
        time.sleep(POLL_INTERVAL_S)


def start_watcher():
    """Idempotent: safe to call once per process at mount time."""
    global _watcher_started
    with _lock:
        if _watcher_started:
            return
        _watcher_started = True
    t = threading.Thread(target=_watch_loop, daemon=True)
    t.start()
