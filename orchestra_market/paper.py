# -*- coding: utf-8 -*-
"""
orchestra_market/paper.py — self-hosted paper trading.

Built to replace trading.py's Binance-Testnet dependency after finding
out Binance won't let Iranian users create even a testnet account (their
own geo/sanctions block, not something fixable in this app's code). This
module needs NO external exchange account at all: orders execute against
the same live prices the dashboard already pulls from Binance's public
(unauthenticated) market-data endpoints — server-to-Binance, never
touching the end user's own connection or identity — and the "exchange"
itself is just a virtual per-user ledger stored locally.

Same UX and same safety pattern as the old trading.py: order-intent
preview (short-lived, single-use, server-held) → explicit confirm → fill.
The only thing that changed is where the fill happens — here, instead of
on Binance's matching engine.
"""

import json
import os
import re
import stat
import threading
import time
import uuid

from . import data as market_data

_ACCOUNTS_DIR = os.environ.get("MARKET_PAPER_DIR", "/app/data/paper_accounts")
STARTING_BALANCE_USDT = 10000.0
FEE_BPS = 10  # 0.10%, same assumption used in backtest.py, for consistency
MAX_ORDER_HISTORY = 200

# Equity curve: a simple append-only log of {t, equity} points. We only
# ever log points going forward from whenever a user starts using paper
# trading — there's no way to backfill equity for a portfolio that didn't
# exist yet, and this deliberately doesn't pretend otherwise. Downsampled
# so a dashboard left open all day doesn't turn this into an enormous
# file: a new point is only appended if enough time has passed OR equity
# moved enough to be worth a point.
MAX_EQUITY_POINTS = 2000
_EQUITY_MIN_INTERVAL_S = 300      # at most one point per 5 minutes...
_EQUITY_MIN_CHANGE_PCT = 0.5      # ...unless equity moved at least this much

INTENT_TTL_S = 45
_intents = {}
_intents_lock = threading.Lock()

_account_locks = {}
_account_locks_guard = threading.Lock()


class PaperError(Exception):
    pass


def _safe_user_id(user_id):
    uid = re.sub(r"[^a-zA-Z0-9_-]", "", str(user_id or ""))
    if not uid:
        raise PaperError("no user")
    return uid


def _account_path(user_id):
    return os.path.join(_ACCOUNTS_DIR, f"{_safe_user_id(user_id)}.json")


def _equity_path(user_id):
    return os.path.join(_ACCOUNTS_DIR, f"{_safe_user_id(user_id)}.equity.json")


def _lock_for(user_id):
    uid = _safe_user_id(user_id)
    with _account_locks_guard:
        if uid not in _account_locks:
            _account_locks[uid] = threading.Lock()
        return _account_locks[uid]


def _ensure_dir(path):
    d = os.path.dirname(path)
    if d and not os.path.isdir(d):
        os.makedirs(d, exist_ok=True)


def _default_account():
    return {
        "cash_usdt": STARTING_BALANCE_USDT,
        "holdings": {},  # base asset (e.g. "BTC") -> quantity
        "orders": [],    # most recent last
        "created_at": time.time(),
    }


def _load_account(user_id):
    path = _account_path(user_id)
    if not os.path.exists(path):
        return _default_account()
    with open(path, encoding="utf-8") as f:
        acct = json.load(f)
    acct.setdefault("cash_usdt", STARTING_BALANCE_USDT)
    acct.setdefault("holdings", {})
    acct.setdefault("orders", [])
    return acct


def _save_account(user_id, acct):
    path = _account_path(user_id)
    _ensure_dir(path)
    tmp_path = path + ".tmp"
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(acct, f)
    os.replace(tmp_path, path)
    os.chmod(path, stat.S_IRUSR | stat.S_IWUSR)


def reset_account(user_id):
    with _lock_for(user_id):
        _save_account(user_id, _default_account())
        path = _equity_path(user_id)
        if os.path.exists(path):
            try:
                os.remove(path)
            except OSError:
                pass


def get_account(user_id):
    """Returns cash, holdings, and recent orders. Mark-to-market equity
    (using current live prices) is computed by the caller — this module
    only owns the ledger, not price lookups for display."""
    acct = _load_account(user_id)
    return {
        "cash_usdt": round(acct["cash_usdt"], 2),
        "holdings": {k: v for k, v in acct["holdings"].items() if v > 1e-12},
        "orders": list(reversed(acct["orders"][-50:])),
    }


def log_equity_point(user_id, equity):
    """Called by market.py whenever it computes a fresh mark-to-market
    equity figure (on page load, periodic poll, and after every order) —
    this module doesn't fetch multi-asset prices itself, so it can't
    compute equity on its own. Downsamples so routine polling doesn't
    bloat the file; never raises (a logging hiccup shouldn't break the
    account endpoint)."""
    try:
        path = _equity_path(user_id)
        with _lock_for(user_id):
            points = []
            if os.path.exists(path):
                try:
                    with open(path, encoding="utf-8") as f:
                        points = json.load(f)
                except Exception:
                    points = []
            now = time.time()
            if points:
                last = points[-1]
                elapsed = now - last["t"]
                pct_change = abs(equity - last["eq"]) / last["eq"] * 100 if last["eq"] else 100
                if elapsed < _EQUITY_MIN_INTERVAL_S and pct_change < _EQUITY_MIN_CHANGE_PCT:
                    return
            points.append({"t": now, "eq": round(equity, 2)})
            points = points[-MAX_EQUITY_POINTS:]
            _ensure_dir(path)
            tmp = path + ".tmp"
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(points, f)
            os.replace(tmp, path)
            os.chmod(path, stat.S_IRUSR | stat.S_IWUSR)
    except Exception:
        pass


def get_equity_history(user_id):
    path = _equity_path(user_id)
    if not os.path.exists(path):
        return []
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return []


def _purge_expired_intents():
    now = time.time()
    with _intents_lock:
        expired = [k for k, v in _intents.items() if v["expires_at"] < now]
        for k in expired:
            _intents.pop(k, None)


def create_intent(user_id, symbol, side, quote_qty):
    symbol = symbol.upper()
    side = side.upper()
    if side not in ("BUY", "SELL"):
        raise PaperError("side must be BUY or SELL")
    try:
        quote_qty = float(quote_qty)
    except (TypeError, ValueError):
        raise PaperError("quote_qty must be a number")
    if quote_qty < 1:
        raise PaperError("minimum order is 1 USDT (virtual)")

    ticker = market_data.get_ticker_24h(symbol)
    price = ticker["last_price"]
    if not price:
        raise PaperError(f"no live price available for {symbol}")

    acct = _load_account(user_id)
    # Holdings are keyed by the actual tradeable SYMBOL (e.g. "AAPL",
    # "BTCUSDT", "^GSPC"), not its display label — that's what makes
    # re-pricing a holding later (see market.py's api_account()) a plain
    # lookup instead of trying to guess a symbol back from a label like
    # "Apple", which isn't reversible the way "BTC"+"USDT" used to be
    # before stock/index symbols existed.
    asset = symbol
    if side == "BUY" and quote_qty > acct["cash_usdt"]:
        raise PaperError(f"insufficient virtual balance: have {acct['cash_usdt']:.2f} USDT, need {quote_qty:.2f}")
    if side == "SELL":
        have = acct["holdings"].get(asset, 0)
        needed_base = quote_qty / price
        if needed_base > have:
            raise PaperError(f"insufficient {asset} holdings: have {have:.8f}, need ~{needed_base:.8f}")

    _purge_expired_intents()
    intent_id = uuid.uuid4().hex
    now = time.time()
    with _intents_lock:
        _intents[intent_id] = {
            "user_id": str(user_id), "symbol": symbol, "side": side,
            "quote_qty": round(quote_qty, 2), "asset": asset,
            "created_at": now, "expires_at": now + INTENT_TTL_S,
        }
    est_base_qty = quote_qty / price
    return intent_id, INTENT_TTL_S, price, est_base_qty


def _consume_intent(user_id, intent_id):
    with _intents_lock:
        intent = _intents.pop(intent_id, None)
    if not intent:
        raise PaperError("this order preview has expired or was already used — please preview again")
    if intent["user_id"] != str(user_id):
        raise PaperError("intent does not belong to this user")
    if intent["expires_at"] < time.time():
        raise PaperError("this order preview has expired — please preview again")
    return intent


def place_order(user_id, intent_id, confirm=False):
    if not confirm:
        raise PaperError("order not confirmed — refusing to place")
    intent = _consume_intent(user_id, intent_id)

    # Fill at the CURRENT live price (not the preview-time price) — same
    # as a real exchange, and it's what keeps this an honest simulation
    # rather than a price the user could game by waiting for a preview.
    ticker = market_data.get_ticker_24h(intent["symbol"])
    price = ticker["last_price"]
    if not price:
        raise PaperError(f"no live price available for {intent['symbol']}")

    fee_rate = FEE_BPS / 10000.0
    asset = intent["asset"]
    quote_qty = intent["quote_qty"]

    with _lock_for(user_id):
        acct = _load_account(user_id)
        if intent["side"] == "BUY":
            if quote_qty > acct["cash_usdt"]:
                raise PaperError(f"insufficient virtual balance: have {acct['cash_usdt']:.2f} USDT")
            base_qty = (quote_qty * (1 - fee_rate)) / price
            acct["cash_usdt"] -= quote_qty
            acct["holdings"][asset] = acct["holdings"].get(asset, 0) + base_qty
        else:  # SELL
            base_qty = quote_qty / price
            have = acct["holdings"].get(asset, 0)
            if base_qty > have:
                raise PaperError(f"insufficient {asset} holdings: have {have:.8f}")
            proceeds = quote_qty * (1 - fee_rate)
            acct["holdings"][asset] = have - base_qty
            acct["cash_usdt"] += proceeds

        order = {
            "id": uuid.uuid4().hex[:12],
            "ts": time.time(),
            "symbol": intent["symbol"],
            "side": intent["side"],
            "price": price,
            "quote_qty": quote_qty,
            "base_qty": round(base_qty, 8),
            "fee_bps": FEE_BPS,
            "status": "FILLED",
        }
        acct["orders"].append(order)
        acct["orders"] = acct["orders"][-MAX_ORDER_HISTORY:]
        _save_account(user_id, acct)

    return order
