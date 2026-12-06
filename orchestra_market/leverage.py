# -*- coding: utf-8 -*-
"""
orchestra_market/leverage.py — leveraged (1x-100x) paper positions.

Binance-Futures-style ISOLATED margin, with real liquidation mechanics —
not a cosmetic multiplier. This is the user's explicit choice (asked via
AskUserQuestion: "بالا (تا ۱۰۰x)، مثل بایننس فیوچرز"), so the whole point
of this module is that leverage can actually blow up a position, exactly
like it can on a real exchange. No safety net beyond what isolated margin
itself provides (max loss = posted margin, never more, never the rest of
the paper.py spot account).

Shares the SAME per-user cash ledger as paper.py (same account JSON file,
same account lock) — opening a leveraged position reserves margin out of
the same cash_usdt pool spot trading uses, and closing/liquidating a
position returns whatever's left of that margin back into cash_usdt. We
deliberately reuse paper.py's private account load/save/lock helpers
instead of duplicating a second ledger, to avoid two sources of truth for
the same balance.

Liquidation price (isolated margin, simplified vs. Binance's real tiered
maintenance-margin table — documented, not hidden):

    LONG:  liq_price = entry_price * (1 - 1/leverage + MMR)
    SHORT: liq_price = entry_price * (1 + 1/leverage - MMR)

MMR (maintenance margin rate) is held constant here instead of scaling
with notional size the way Binance's real bracket table does — a
reasonable approximation for a paper simulator, called out explicitly in
the API response so nobody mistakes this for real-exchange-exact pricing.

Same "propose/inform honestly" discipline as the rest of this project:
this NEVER touches signal_score or any of the AI scoring — it's an
isolated, self-contained execution feature.
"""

import json
import os
import threading
import time
import uuid

from . import data as market_data
from . import paper as market_paper

POLL_INTERVAL_S = 15
MAINTENANCE_MARGIN_RATE = 0.005  # 0.5% — constant approximation, see module docstring
MIN_LEVERAGE = 1
MAX_LEVERAGE = 100
MIN_MARGIN_USDT = 5.0
MAX_OPEN_POSITIONS_PER_USER = 10
FEE_BPS = 4  # 0.04% taker, matches typical USDT-M futures fee tier (lower than spot's 10bps)

_watcher_started = False
_watch_lock = threading.Lock()


class LeverageError(Exception):
    pass


# ── math ──────────────────────────────────────────────────────────

def liquidation_price(entry_price, leverage, side):
    if side == "LONG":
        return entry_price * (1 - 1.0 / leverage + MAINTENANCE_MARGIN_RATE)
    else:  # SHORT
        return entry_price * (1 + 1.0 / leverage - MAINTENANCE_MARGIN_RATE)


def _unrealized_pnl(pos, mark_price):
    if pos["side"] == "LONG":
        return pos["qty"] * (mark_price - pos["entry_price"])
    else:
        return pos["qty"] * (pos["entry_price"] - mark_price)


def _is_liquidated(pos, mark_price):
    if pos["side"] == "LONG":
        return mark_price <= pos["liq_price"]
    else:
        return mark_price >= pos["liq_price"]


def position_view(pos, mark_price):
    """Read-only snapshot for the UI: adds live PnL/ROI to a stored
    position record without mutating it."""
    pnl = _unrealized_pnl(pos, mark_price) if mark_price else None
    roi_pct = (pnl / pos["margin_usdt"] * 100) if (pnl is not None and pos["margin_usdt"]) else None
    return {
        **pos,
        "mark_price": mark_price,
        "unrealized_pnl": round(pnl, 4) if pnl is not None else None,
        "roi_pct": round(roi_pct, 2) if roi_pct is not None else None,
    }


# ── storage (piggybacks on paper.py's account file + lock) ─────────

def _load(user_id):
    acct = market_paper._load_account(user_id)
    acct.setdefault("leverage_positions", [])
    return acct


def _save(user_id, acct):
    market_paper._save_account(user_id, acct)


def list_positions(user_id, include_closed=False):
    acct = _load(user_id)
    positions = acct["leverage_positions"]
    if not include_closed:
        positions = [p for p in positions if p["status"] == "OPEN"]

    out = []
    price_cache = {}
    for p in positions:
        if p["status"] == "OPEN":
            if p["symbol"] not in price_cache:
                try:
                    price_cache[p["symbol"]] = market_data.get_ticker_24h(p["symbol"])["last_price"]
                except Exception:
                    price_cache[p["symbol"]] = None
            out.append(position_view(p, price_cache[p["symbol"]]))
        else:
            out.append(p)
    out.sort(key=lambda p: p.get("opened_at", 0), reverse=True)
    return out[:100]


def open_position(user_id, symbol, side, leverage, margin_usdt, stop_loss=None, take_profit=None):
    symbol = symbol.upper()
    if symbol not in market_data.CRYPTO_SYMBOLS:
        # Leveraged/liquidation mechanics here are modeled on Binance
        # Futures specifically (see module docstring) — not extended to
        # stock/index symbols, which have entirely different margin
        # rules on real exchanges. Spot-style paper trading (paper.py)
        # covers those instead.
        raise LeverageError(f"leveraged trading is crypto-only for now — {symbol} isn't supported")
    side = (side or "").upper()
    if side not in ("LONG", "SHORT"):
        raise LeverageError("side must be LONG or SHORT")
    try:
        leverage = int(leverage)
    except (TypeError, ValueError):
        raise LeverageError("leverage must be a whole number")
    if not (MIN_LEVERAGE <= leverage <= MAX_LEVERAGE):
        raise LeverageError(f"leverage must be between {MIN_LEVERAGE}x and {MAX_LEVERAGE}x")
    try:
        margin_usdt = float(margin_usdt)
    except (TypeError, ValueError):
        raise LeverageError("margin_usdt must be a number")
    if margin_usdt < MIN_MARGIN_USDT:
        raise LeverageError(f"minimum margin is {MIN_MARGIN_USDT} USDT (virtual)")

    ticker = market_data.get_ticker_24h(symbol)
    entry_price = ticker["last_price"]
    if not entry_price:
        raise LeverageError(f"no live price available for {symbol}")

    liq_price = liquidation_price(entry_price, leverage, side)

    if stop_loss is not None:
        stop_loss = float(stop_loss)
        if side == "LONG" and not (liq_price < stop_loss < entry_price):
            raise LeverageError("stop-loss for a LONG must sit between the liquidation price and entry price")
        if side == "SHORT" and not (entry_price < stop_loss < liq_price):
            raise LeverageError("stop-loss for a SHORT must sit between entry price and the liquidation price")
    if take_profit is not None:
        take_profit = float(take_profit)
        if side == "LONG" and take_profit <= entry_price:
            raise LeverageError("take-profit for a LONG must be above entry price")
        if side == "SHORT" and take_profit >= entry_price:
            raise LeverageError("take-profit for a SHORT must be below entry price")

    qty = (margin_usdt * leverage) / entry_price
    notional = qty * entry_price
    open_fee = notional * (FEE_BPS / 10000.0)

    with market_paper._lock_for(user_id):
        acct = _load(user_id)
        open_count = sum(1 for p in acct["leverage_positions"] if p["status"] == "OPEN")
        if open_count >= MAX_OPEN_POSITIONS_PER_USER:
            raise LeverageError(f"max {MAX_OPEN_POSITIONS_PER_USER} open leveraged positions allowed at once")
        reserve = margin_usdt + open_fee
        if reserve > acct["cash_usdt"]:
            raise LeverageError(
                f"insufficient virtual balance: have {acct['cash_usdt']:.2f} USDT, need {reserve:.2f} "
                f"(margin {margin_usdt:.2f} + open fee {open_fee:.2f})"
            )
        acct["cash_usdt"] -= reserve

        pos = {
            "id": uuid.uuid4().hex[:12],
            "symbol": symbol,
            "side": side,
            "leverage": leverage,
            "margin_usdt": round(margin_usdt, 2),
            "qty": qty,
            "entry_price": entry_price,
            "liq_price": round(liq_price, 8),
            "stop_loss": stop_loss,
            "take_profit": take_profit,
            "open_fee": round(open_fee, 4),
            "status": "OPEN",
            "opened_at": time.time(),
            "closed_at": None,
            "close_price": None,
            "close_reason": None,
            "realized_pnl": None,
        }
        acct["leverage_positions"].append(pos)
        acct["leverage_positions"] = acct["leverage_positions"][-300:]
        _save(user_id, acct)

    return pos


def _close_at(acct, pos, exit_price, reason):
    """Mutates pos in place and returns the cash payout. Caller holds the
    account lock and saves afterward."""
    pnl = _unrealized_pnl(pos, exit_price)
    close_notional = pos["qty"] * exit_price
    close_fee = close_notional * (FEE_BPS / 10000.0)
    # Isolated margin: the position can never cost the user more than the
    # margin they posted for it — that ceiling is the entire point of
    # isolated (vs. cross) margin, and it's what "liquidation" enforces
    # rather than a debt.
    payout = max(0.0, pos["margin_usdt"] + pnl - close_fee)

    pos["status"] = "CLOSED"
    pos["closed_at"] = time.time()
    pos["close_price"] = exit_price
    pos["close_reason"] = reason
    pos["close_fee"] = round(close_fee, 4)
    pos["realized_pnl"] = round(payout - pos["margin_usdt"] - pos["open_fee"], 4)

    acct["cash_usdt"] += payout
    return payout


def close_position(user_id, position_id, reason="manual"):
    """Close at the current live price. `reason` defaults to "manual"
    (the user's own Close button) but callers like risk.py's kill switch
    pass their own reason (e.g. "kill_switch") so the closed position's
    audit trail says what actually closed it, not a generic "manual"."""
    with market_paper._lock_for(user_id):
        acct = _load(user_id)
        pos = next((p for p in acct["leverage_positions"] if p["id"] == position_id), None)
        if not pos:
            raise LeverageError("position not found")
        if pos["status"] != "OPEN":
            raise LeverageError("position is already closed")

        ticker = market_data.get_ticker_24h(pos["symbol"])
        price = ticker["last_price"]
        if not price:
            raise LeverageError(f"no live price available for {pos['symbol']}")

        _close_at(acct, pos, price, reason)
        _save(user_id, acct)
        return pos


# ── background watcher: liquidation / stop-loss / take-profit ──────

def _check_once():
    # Scan every user's account file for open positions, in one pass per
    # user directory listing — same shape as paper.py's account storage
    # (one JSON file per user), so we just list that directory.
    accounts_dir = market_paper._ACCOUNTS_DIR
    if not os.path.isdir(accounts_dir):
        return
    for fname in os.listdir(accounts_dir):
        if not fname.endswith(".json") or fname.endswith(".equity.json") or fname.endswith(".tmp"):
            continue
        user_id = fname[:-5]

        # Cheap pre-check without the lock: does this account even have
        # open leveraged positions worth fetching a lock + prices for?
        try:
            with open(os.path.join(accounts_dir, fname), encoding="utf-8") as f:
                peek = json.load(f)
        except Exception:
            continue
        if not any(p.get("status") == "OPEN" for p in peek.get("leverage_positions", [])):
            continue

        needed_symbols = {p["symbol"] for p in peek["leverage_positions"] if p["status"] == "OPEN"}
        prices = {}
        for symbol in needed_symbols:
            try:
                prices[symbol] = market_data.get_ticker_24h(symbol)["last_price"]
            except Exception:
                continue
        if not prices:
            continue

        with market_paper._lock_for(user_id):
            acct = _load(user_id)
            changed = False
            for pos in acct["leverage_positions"]:
                if pos["status"] != "OPEN":
                    continue
                price = prices.get(pos["symbol"])
                if price is None:
                    continue

                if _is_liquidated(pos, price):
                    _close_at(acct, pos, pos["liq_price"], "liquidation")
                    changed = True
                elif pos["stop_loss"] is not None and (
                    (pos["side"] == "LONG" and price <= pos["stop_loss"]) or
                    (pos["side"] == "SHORT" and price >= pos["stop_loss"])
                ):
                    _close_at(acct, pos, price, "stop_loss")
                    changed = True
                elif pos["take_profit"] is not None and (
                    (pos["side"] == "LONG" and price >= pos["take_profit"]) or
                    (pos["side"] == "SHORT" and price <= pos["take_profit"])
                ):
                    _close_at(acct, pos, price, "take_profit")
                    changed = True
            if changed:
                _save(user_id, acct)


def _watch_loop():
    while True:
        try:
            _check_once()
        except Exception:
            pass
        time.sleep(POLL_INTERVAL_S)


def start_watcher():
    """Idempotent: safe to call once per process at mount time."""
    global _watcher_started
    with _watch_lock:
        if _watcher_started:
            return
        _watcher_started = True
    t = threading.Thread(target=_watch_loop, daemon=True)
    t.start()
