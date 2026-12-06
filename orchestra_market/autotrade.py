# -*- coding: utf-8 -*-
"""
orchestra_market/autotrade.py — semi-automatic trade SUGGESTIONS.

Explicitly NOT autonomous trading. This module only ever PROPOSES a
paper-trading order when the signal engine crosses into strong
bullish/bearish territory, for a user who has opted in (off by default).
There is no code path from "signal crossed" to "order placed" that
skips an explicit human click — confirm_suggestion() is the only
function here that touches money (virtual money), and it's only ever
called from a user-initiated "Confirm" request, never from the
background watcher.

This mirrors what was explicitly asked for: "نیمه‌خودکار — هشدار بده ولی
منتظر تأییدیه" (semi-automatic — alert, then wait for confirmation), not
full automation. A suggestion that sits unconfirmed simply expires; nothing
ever fires on its own.

Reuses paper.py's create_intent()/place_order() at confirm time — the
same order-intent-then-confirm security pattern the manual Buy/Sell panel
uses, just triggered from a suggestion click instead of a manual form.
"""

import json
import os
import stat
import threading
import time
import uuid

from . import data as market_data
from . import paper as market_paper
from . import notify as market_notify
from . import strategy as market_strategy

_CFG_PATH = os.environ.get("MARKET_AUTOTRADE_CFG_PATH", "/app/data/market_autotrade_cfg.json")
_SUGGESTIONS_PATH = os.environ.get(
    "MARKET_AUTOTRADE_SUGGESTIONS_PATH", "/app/data/market_autotrade_suggestions.json")
_STATE_PATH = os.environ.get("MARKET_AUTOTRADE_STATE_PATH", "/app/data/market_autotrade_state.json")

POLL_INTERVAL_S = 90
WATCH_TIMEFRAMES = ["1h", "4h"]
BULLISH_ENTER = 70
BEARISH_ENTER = 30
COOLDOWN_S = 30 * 60          # don't re-suggest same user/symbol/tf/direction within this window
SUGGESTION_TTL_S = 30 * 60    # unconfirmed suggestions expire on their own
DEFAULT_ORDER_USDT = 100.0
MAX_ORDER_USDT = 5000.0
MAX_PENDING_PER_USER = 5
MAX_SUGGESTION_HISTORY = 100  # per user, including expired/rejected/confirmed

_cfg_lock = threading.Lock()
_sugg_lock = threading.Lock()
_state_lock = threading.Lock()
_last_score = {}          # (user_id, symbol, tf) -> last seen score
_last_suggested_at = {}   # (user_id, symbol, tf, direction) -> ts
_last_strategy_snap = {}  # (user_id, strategy_id) -> flattened snapshot, for crosses_above/below
_watcher_started = False
_strategy_watcher_started = False


class AutotradeError(Exception):
    pass


def _ensure_dir(path):
    d = os.path.dirname(path)
    if d and not os.path.isdir(d):
        os.makedirs(d, exist_ok=True)


def _load_json(path, default):
    if not os.path.exists(path):
        return default
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return default


def _save_json(path, data):
    _ensure_dir(path)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
    os.replace(tmp, path)
    os.chmod(path, stat.S_IRUSR | stat.S_IWUSR)


def _key_to_str(key):
    return "|".join(str(p) for p in key)


def _load_state():
    global _last_score, _last_suggested_at
    raw = _load_json(_STATE_PATH, {})
    for k, v in (raw.get("last_score") or {}).items():
        parts = k.split("|", 2)
        if len(parts) == 3:
            _last_score[(parts[0], parts[1], parts[2])] = v
    for k, v in (raw.get("last_suggested_at") or {}).items():
        parts = k.split("|", 3)
        if len(parts) == 4:
            _last_suggested_at[(parts[0], parts[1], parts[2], parts[3])] = v


def _save_state():
    with _state_lock:
        out = {
            "last_score": {_key_to_str(k): v for k, v in _last_score.items()},
            "last_suggested_at": {_key_to_str(k): v for k, v in _last_suggested_at.items()},
        }
    _save_json(_STATE_PATH, out)


_load_state()


# ───────────────────────── per-user config (opt-in) ─────────────────────

def get_config(user_id):
    cfgs = _load_json(_CFG_PATH, {})
    cfg = cfgs.get(str(user_id))
    if not cfg:
        return {"enabled": False, "order_usdt": DEFAULT_ORDER_USDT}
    return cfg


def set_config(user_id, enabled, order_usdt=DEFAULT_ORDER_USDT):
    try:
        order_usdt = float(order_usdt)
    except (TypeError, ValueError):
        raise AutotradeError("order_usdt must be a number")
    if order_usdt <= 0 or order_usdt > MAX_ORDER_USDT:
        raise AutotradeError(f"order_usdt must be between 0 and {MAX_ORDER_USDT}")
    with _cfg_lock:
        cfgs = _load_json(_CFG_PATH, {})
        cfgs[str(user_id)] = {"enabled": bool(enabled), "order_usdt": order_usdt}
        _save_json(_CFG_PATH, cfgs)


# ───────────────────────── suggestions ─────────────────────

def _load_suggestions():
    return _load_json(_SUGGESTIONS_PATH, {})


def _save_suggestions(data):
    _save_json(_SUGGESTIONS_PATH, data)


def _expire_stale(user_alerts, now):
    changed = False
    for s in user_alerts:
        if s["status"] == "pending" and s["expires_at"] < now:
            s["status"] = "expired"
            changed = True
    return changed


def list_suggestions(user_id):
    with _sugg_lock:
        all_data = _load_suggestions()
        user_list = all_data.get(str(user_id), [])
        if _expire_stale(user_list, time.time()):
            all_data[str(user_id)] = user_list
            _save_suggestions(all_data)
        return list(reversed(user_list))


def confirm_suggestion(user_id, suggestion_id):
    """The ONLY function in this module that can move virtual money — and
    it only ever runs because a user clicked Confirm. Re-checks the live
    price at confirm time via paper.py's own intent flow, exactly like a
    manual order; the suggestion just pre-fills symbol/side/amount."""
    with _sugg_lock:
        all_data = _load_suggestions()
        user_list = all_data.get(str(user_id), [])
        _expire_stale(user_list, time.time())
        suggestion = next((s for s in user_list if s["id"] == suggestion_id), None)
        if not suggestion:
            raise AutotradeError("suggestion not found")
        if suggestion["status"] != "pending":
            raise AutotradeError(f"suggestion is already {suggestion['status']}")
        all_data[str(user_id)] = user_list
        _save_suggestions(all_data)

    try:
        intent_id, _ttl, _price, _qty = market_paper.create_intent(
            user_id, suggestion["symbol"], suggestion["side"], suggestion["suggested_usdt"])
        order = market_paper.place_order(user_id, intent_id, confirm=True)
    except market_paper.PaperError as e:
        raise AutotradeError(str(e))
    except market_data.DataError as e:
        raise AutotradeError(f"could not fetch live price to fill this order: {e}")

    with _sugg_lock:
        all_data = _load_suggestions()
        user_list = all_data.get(str(user_id), [])
        for s in user_list:
            if s["id"] == suggestion_id:
                s["status"] = "confirmed"
                s["order_id"] = order["id"]
        all_data[str(user_id)] = user_list
        _save_suggestions(all_data)

    try:
        market_notify.send_whatsapp(
            user_id,
            f"Autotrade executed: {order['side']} {order['symbol']} at ${order['price']} "
            f"(~${order['quote_qty']:.0f}) — order {order['id']}."
        )
    except market_notify.NotifyError:
        pass  # confirmation already happened; the notification is just a nudge

    return order


def reject_suggestion(user_id, suggestion_id):
    with _sugg_lock:
        all_data = _load_suggestions()
        user_list = all_data.get(str(user_id), [])
        suggestion = next((s for s in user_list if s["id"] == suggestion_id), None)
        if not suggestion:
            raise AutotradeError("suggestion not found")
        if suggestion["status"] != "pending":
            raise AutotradeError(f"suggestion is already {suggestion['status']}")
        suggestion["status"] = "rejected"
        all_data[str(user_id)] = user_list
        _save_suggestions(all_data)


# ───────────────────────── watcher ─────────────────────

def _direction_for(score):
    if score >= BULLISH_ENTER:
        return "bullish"
    if score <= BEARISH_ENTER:
        return "bearish"
    return None


def _check_once(build_snapshot_fn, symbols):
    cfgs = _load_json(_CFG_PATH, {})
    enabled_users = {uid: cfg for uid, cfg in cfgs.items() if cfg.get("enabled")}
    if not enabled_users:
        return
    now = time.time()

    snap_cache = {}
    for symbol in symbols:
        for tf in WATCH_TIMEFRAMES:
            try:
                snap_cache[(symbol, tf)] = build_snapshot_fn(symbol, tf)
            except Exception:
                continue

    with _sugg_lock:
        all_suggestions = _load_suggestions()
    changed = False

    for uid, cfg in enabled_users.items():
        user_list = all_suggestions.setdefault(uid, [])
        _expire_stale(user_list, now)
        pending_count = sum(1 for s in user_list if s["status"] == "pending")

        for symbol in symbols:
            for tf in WATCH_TIMEFRAMES:
                snap = snap_cache.get((symbol, tf))
                if not snap:
                    continue
                score_key = (uid, symbol, tf)
                score = snap["signal_score"]
                prev = _last_score.get(score_key)
                _last_score[score_key] = score

                direction = _direction_for(score)
                prev_direction = _direction_for(prev) if prev is not None else None
                crossed = direction is not None and direction != prev_direction
                if not crossed:
                    continue
                if pending_count >= MAX_PENDING_PER_USER:
                    continue

                cooldown_key = (uid, symbol, tf, direction)
                with _state_lock:
                    last = _last_suggested_at.get(cooldown_key, 0)
                    if now - last < COOLDOWN_S:
                        continue
                    _last_suggested_at[cooldown_key] = now

                label = market_data.SYMBOL_LABELS.get(symbol, symbol)
                suggestion = {
                    "id": uuid.uuid4().hex[:12],
                    "symbol": symbol,
                    "timeframe": tf,
                    "side": "BUY" if direction == "bullish" else "SELL",
                    "suggested_usdt": cfg.get("order_usdt", DEFAULT_ORDER_USDT),
                    "reason": f"{direction} confluence, score {score}/100, regime {snap['regime'].replace('_',' ')}",
                    "score": score,
                    "regime": snap["regime"],
                    "created_at": now,
                    "expires_at": now + SUGGESTION_TTL_S,
                    "status": "pending",
                    "order_id": None,
                }
                user_list.append(suggestion)
                user_list[:] = user_list[-MAX_SUGGESTION_HISTORY:]
                pending_count += 1
                changed = True

                try:
                    market_notify.send_whatsapp(
                        uid,
                        f"Suggested {suggestion['side']} {label} (~${suggestion['suggested_usdt']:.0f}) — "
                        f"{suggestion['reason']}. Open the dashboard to Confirm or Reject — "
                        f"nothing executes automatically."
                    )
                except market_notify.NotifyError:
                    pass  # WhatsApp is a nudge, not the confirmation mechanism

        all_suggestions[uid] = user_list

    if changed:
        with _sugg_lock:
            _save_suggestions(all_suggestions)
    try:
        _save_state()
    except Exception:
        pass


def _watch_loop(build_snapshot_fn, symbols):
    while True:
        try:
            _check_once(build_snapshot_fn, symbols)
        except Exception:
            pass
        time.sleep(POLL_INTERVAL_S)


def start_watcher(build_snapshot_fn, symbols):
    """Idempotent: safe to call once per process at mount time."""
    global _watcher_started
    if _watcher_started:
        return
    _watcher_started = True
    t = threading.Thread(target=_watch_loop, args=(build_snapshot_fn, symbols), daemon=True)
    t.start()


# ───────────────────────── strategy-based suggestions (v19) ─────────────
# Same propose-only discipline as the score-crossing watcher above — this
# just adds a second source of suggestions, driven by a user's own saved
# Strategy Lab rules (see strategy.py) instead of the built-in bullish/
# bearish score thresholds. A strategy only participates here if the user
# explicitly turned on its per-strategy "autotrade_enabled" flag (off by
# default, see strategy.set_autotrade) — and even then, this thread only
# ever creates a PENDING suggestion; confirm_suggestion() above is still
# the only function that can move virtual money, unchanged.
#
# Restricted to 'long' + crypto strategies (enforced at set_autotrade time
# already, re-checked here defensively) because the suggestion pipeline
# reuses paper.py's spot BUY/SELL — there is no spot "short".

def _check_strategies_once(build_snapshot_fn):
    all_strats = market_strategy._load_all()
    now = time.time()

    with _sugg_lock:
        all_suggestions = _load_suggestions()
    changed = False

    for uid, strat_list in all_strats.items():
        enabled = [s for s in strat_list
                   if s.get("autotrade_enabled")
                   and s.get("rules", {}).get("side") == "long"
                   and s.get("symbol") in market_data.CRYPTO_SYMBOLS]
        if not enabled:
            continue

        user_list = all_suggestions.setdefault(uid, [])
        _expire_stale(user_list, now)
        pending_count = sum(1 for s in user_list if s["status"] == "pending")
        user_cfg = _load_json(_CFG_PATH, {}).get(uid, {})
        order_usdt = user_cfg.get("order_usdt", DEFAULT_ORDER_USDT)

        for strat in enabled:
            if pending_count >= MAX_PENDING_PER_USER:
                break
            symbol, tf = strat["symbol"], strat["timeframe"]
            try:
                snap = build_snapshot_fn(symbol, tf)
            except Exception:
                continue
            flat_snap = market_strategy._flatten(snap)
            snap_key = (uid, strat["id"])
            flat_prev = _last_strategy_snap.get(snap_key)
            _last_strategy_snap[snap_key] = flat_snap

            try:
                fired = market_strategy._eval_group(strat["rules"]["entry"], flat_snap, flat_prev)
            except Exception:
                continue
            if not fired:
                continue

            cooldown_key = (uid, "strategy", strat["id"])
            with _state_lock:
                last = _last_suggested_at.get(cooldown_key, 0)
                if now - last < COOLDOWN_S:
                    continue
                _last_suggested_at[cooldown_key] = now

            label = market_data.SYMBOL_LABELS.get(symbol, symbol)
            suggestion = {
                "id": uuid.uuid4().hex[:12],
                "symbol": symbol,
                "timeframe": tf,
                "side": "BUY",
                "suggested_usdt": order_usdt,
                "reason": f"Strategy \"{strat['name']}\" entry condition matched",
                "source": "strategy",
                "strategy_id": strat["id"],
                "strategy_name": strat["name"],
                "score": snap.get("signal_score"),
                "regime": snap.get("regime"),
                "created_at": now,
                "expires_at": now + SUGGESTION_TTL_S,
                "status": "pending",
                "order_id": None,
            }
            user_list.append(suggestion)
            user_list[:] = user_list[-MAX_SUGGESTION_HISTORY:]
            pending_count += 1
            changed = True

            try:
                market_notify.send_whatsapp(
                    uid,
                    f"Strategy \"{strat['name']}\" fired: suggested BUY {label} "
                    f"(~${order_usdt:.0f}). Open the dashboard to Confirm or Reject — "
                    f"nothing executes automatically."
                )
            except market_notify.NotifyError:
                pass

        all_suggestions[uid] = user_list

    if changed:
        with _sugg_lock:
            _save_suggestions(all_suggestions)
    try:
        _save_state()
    except Exception:
        pass


def _watch_strategies_loop(build_snapshot_fn):
    while True:
        try:
            _check_strategies_once(build_snapshot_fn)
        except Exception:
            pass
        time.sleep(POLL_INTERVAL_S)


def start_strategy_watcher(build_snapshot_fn):
    """Idempotent: safe to call once per process at mount time. Separate
    thread from start_watcher() above so a bug in one loop can't stop the
    other from running."""
    global _strategy_watcher_started
    if _strategy_watcher_started:
        return
    _strategy_watcher_started = True
    t = threading.Thread(target=_watch_strategies_loop, args=(build_snapshot_fn,), daemon=True)
    t.start()
