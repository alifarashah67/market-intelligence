# -*- coding: utf-8 -*-
"""
orchestra_market/alerts.py — simple one-shot price alerts.

Not part of the signal engine at all: this is a plain "tell me when BTC
crosses $X" threshold watcher, independent of regime/score/indicators.
An alert fires once (price crosses the target), deactivates itself, and
optionally sends a WhatsApp message via notify.py if the user has that
configured — otherwise it just sits in the user's alert list marked as
fired, for the dashboard to show.

State lives in one file (all users, keyed by user_id) so the watcher can
check every alert in a single pass without scanning a directory. Because
each alert carries its own "active" flag in that same persisted record,
there's no separate crossing-state file needed the way notify.py needs
one — a process restart just re-reads whichever alerts are still active.
"""

import json
import os
import stat
import threading
import time
import uuid

from . import data as market_data
from . import notify as market_notify

_ALERTS_PATH = os.environ.get("MARKET_ALERTS_PATH", "/app/data/market_alerts.json")
POLL_INTERVAL_S = 30
MAX_ACTIVE_ALERTS_PER_USER = 20
MAX_TOTAL_ALERTS_PER_USER = 100  # includes fired history, oldest trimmed first

_lock = threading.Lock()
_watcher_started = False


class AlertError(Exception):
    pass


def _ensure_dir(path):
    d = os.path.dirname(path)
    if d and not os.path.isdir(d):
        os.makedirs(d, exist_ok=True)


def _load_all():
    if not os.path.exists(_ALERTS_PATH):
        return {}
    try:
        with open(_ALERTS_PATH, encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return {}


def _save_all(all_data):
    _ensure_dir(_ALERTS_PATH)
    tmp = _ALERTS_PATH + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(all_data, f, indent=2)
    os.replace(tmp, _ALERTS_PATH)
    os.chmod(_ALERTS_PATH, stat.S_IRUSR | stat.S_IWUSR)


def create_alert(user_id, symbol, target_price, direction):
    symbol = symbol.upper()
    if symbol not in market_data.SYMBOLS:
        raise AlertError(f"unsupported symbol {symbol}")
    direction = (direction or "").lower()
    if direction not in ("above", "below"):
        raise AlertError("direction must be 'above' or 'below'")
    try:
        target_price = float(target_price)
    except (TypeError, ValueError):
        raise AlertError("target_price must be a number")
    if target_price <= 0:
        raise AlertError("target_price must be positive")

    with _lock:
        all_data = _load_all()
        user_alerts = all_data.setdefault(str(user_id), [])
        active_count = sum(1 for a in user_alerts if a.get("active"))
        if active_count >= MAX_ACTIVE_ALERTS_PER_USER:
            raise AlertError(f"max {MAX_ACTIVE_ALERTS_PER_USER} active alerts allowed at once")
        alert = {
            "id": uuid.uuid4().hex[:12],
            "symbol": symbol,
            "target_price": target_price,
            "direction": direction,
            "active": True,
            "created_at": time.time(),
            "fired_at": None,
            "fired_price": None,
        }
        user_alerts.append(alert)
        user_alerts.sort(key=lambda a: a["created_at"])
        all_data[str(user_id)] = user_alerts[-MAX_TOTAL_ALERTS_PER_USER:]
        _save_all(all_data)
        return alert


def list_alerts(user_id):
    all_data = _load_all()
    return list(reversed(all_data.get(str(user_id), [])))


def delete_alert(user_id, alert_id):
    with _lock:
        all_data = _load_all()
        user_alerts = all_data.get(str(user_id), [])
        new_list = [a for a in user_alerts if a["id"] != alert_id]
        if len(new_list) == len(user_alerts):
            raise AlertError("alert not found")
        all_data[str(user_id)] = new_list
        _save_all(all_data)


def _check_once():
    with _lock:
        all_data = _load_all()

    needed_symbols = set()
    for user_alerts in all_data.values():
        for a in user_alerts:
            if a.get("active"):
                needed_symbols.add(a["symbol"])
    if not needed_symbols:
        return

    prices = {}
    for symbol in needed_symbols:
        try:
            prices[symbol] = market_data.get_ticker_24h(symbol)["last_price"]
        except Exception:
            continue
    if not prices:
        return

    # Re-read under lock before mutating — an alert could have been
    # created/deleted by a request thread while we were fetching prices
    # above (deliberately done without holding the lock, so a slow/failed
    # ticker fetch can't block the create/delete API). Low-risk window
    # given how infrequently alerts change relative to this 30s poll.
    changed = False
    with _lock:
        all_data = _load_all()
        for user_id, user_alerts in all_data.items():
            for a in user_alerts:
                if not a.get("active"):
                    continue
                price = prices.get(a["symbol"])
                if price is None:
                    continue
                fired = ((a["direction"] == "above" and price >= a["target_price"]) or
                         (a["direction"] == "below" and price <= a["target_price"]))
                if not fired:
                    continue
                a["active"] = False
                a["fired_at"] = time.time()
                a["fired_price"] = price
                changed = True
                label = market_data.SYMBOL_LABELS.get(a["symbol"], a["symbol"])
                msg = (f"Price alert: {label} is now "
                       f"{'above' if a['direction'] == 'above' else 'below'} "
                       f"${a['target_price']:,.2f} (currently ${price:,.2f}). "
                       f"— AI Orchestra Market Intelligence")
                try:
                    market_notify.send_whatsapp(user_id, msg)
                except market_notify.NotifyError:
                    pass  # best-effort; the alert still fires in-app either way
        if changed:
            _save_all(all_data)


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
    if _watcher_started:
        return
    _watcher_started = True
    t = threading.Thread(target=_watch_loop, daemon=True)
    t.start()
