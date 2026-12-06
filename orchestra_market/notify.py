# -*- coding: utf-8 -*-
"""
orchestra_market/notify.py — WhatsApp alerts via Twilio's WhatsApp API,
per user.

Config for every user's WhatsApp setup lives in one JSON file keyed by
user_id (the app's own login username — see market.py's current_user_id())
so the background watcher can enumerate everyone who wants alerts in a
single pass, instead of scanning a directory of per-user files every poll.

The watcher polls the signal engine every POLL_INTERVAL_S and, for each
enabled user, sends a WhatsApp message on a genuine threshold CROSSING
(not on every poll) — bullish confluence crossing up into strong
territory, bearish crossing down, or a regime flip into
breakout/breakdown — with a per-user-per-symbol cooldown so it can't spam.

Crossing/cooldown state is persisted to disk (not just kept in RAM), so a
process restart can't make the watcher think every symbol just crossed a
threshold again and re-fire alerts that already went out before the
restart. Known limitation, not yet solved here: if this process ever runs
with more than one gunicorn worker, each worker starts its own watcher
thread and they'd race/duplicate — fine for today's single-worker
deployment, worth revisiting if that changes.

This is a notification system, not a trading system: it never places an
order. It only ever tells the user "you might want to look at this."
"""

import json
import os
import stat
import threading
import time
import urllib.request
import urllib.parse
import urllib.error
import base64

_CFG_PATH = os.environ.get("MARKET_NOTIFY_PATH", "/app/data/market_notify.json")
_STATE_PATH = os.environ.get("MARKET_NOTIFY_STATE_PATH", "/app/data/market_notify_state.json")

POLL_INTERVAL_S = 90
WATCH_TIMEFRAMES = ["1h", "4h"]
COOLDOWN_S = 30 * 60  # don't re-alert the same user/symbol/timeframe/direction for 30 min

BULLISH_ENTER = 70
BEARISH_ENTER = 30

_cfg_lock = threading.Lock()
_state_lock = threading.Lock()
_last_alert_at = {}   # (user_id, symbol, tf, direction) -> ts
_last_score = {}      # (user_id, symbol, tf) -> last seen score
_watcher_started = False
_state_dirty = False


def _key_to_str(key):
    return "|".join(str(part) for part in key)


def _load_state():
    """Populates _last_score/_last_alert_at from disk at import time, so a
    process restart resumes with the same crossing history instead of
    treating every symbol as freshly crossed."""
    global _last_score, _last_alert_at
    if not os.path.exists(_STATE_PATH):
        return
    try:
        with open(_STATE_PATH, encoding="utf-8") as f:
            raw = json.load(f)
        # last_score keys: "user|symbol|tf" -> score
        for k, v in (raw.get("last_score") or {}).items():
            parts = k.split("|", 2)
            if len(parts) == 3:
                _last_score[(parts[0], parts[1], parts[2])] = v
        # last_alert_at keys: "user|symbol|tf|direction" -> ts
        for k, v in (raw.get("last_alert_at") or {}).items():
            parts = k.split("|", 3)
            if len(parts) == 4:
                _last_alert_at[(parts[0], parts[1], parts[2], parts[3])] = v
    except Exception:
        pass  # corrupt/missing state file — start fresh rather than crash


def _save_state():
    _ensure_dir(_STATE_PATH)
    with _state_lock:
        out = {
            "last_score": {_key_to_str(k): v for k, v in _last_score.items()},
            "last_alert_at": {_key_to_str(k): v for k, v in _last_alert_at.items()},
        }
    tmp_path = _STATE_PATH + ".tmp"
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(out, f)
    os.replace(tmp_path, _STATE_PATH)  # atomic swap, no torn writes


_load_state()


class NotifyError(Exception):
    pass


def _ensure_dir(path):
    d = os.path.dirname(path)
    if d and not os.path.isdir(d):
        os.makedirs(d, exist_ok=True)


def _load_all():
    if not os.path.exists(_CFG_PATH):
        return {}
    with open(_CFG_PATH, encoding="utf-8") as f:
        return json.load(f)


def _save_all(cfgs):
    _ensure_dir(_CFG_PATH)
    with open(_CFG_PATH, "w", encoding="utf-8") as f:
        json.dump(cfgs, f, indent=2)
    os.chmod(_CFG_PATH, stat.S_IRUSR | stat.S_IWUSR)


def save_config(user_id, account_sid, auth_token, from_number, to_number, enabled=True):
    account_sid = (account_sid or "").strip()
    auth_token = (auth_token or "").strip()
    from_number = (from_number or "").strip()
    to_number = (to_number or "").strip()
    if not all([account_sid, auth_token, from_number, to_number]):
        raise NotifyError("account_sid, auth_token, from_number and to_number are all required")
    with _cfg_lock:
        cfgs = _load_all()
        cfgs[str(user_id)] = {
            "account_sid": account_sid, "auth_token": auth_token,
            "from_number": from_number, "to_number": to_number,
            "enabled": bool(enabled),
        }
        _save_all(cfgs)


def clear_config(user_id):
    with _cfg_lock:
        cfgs = _load_all()
        cfgs.pop(str(user_id), None)
        _save_all(cfgs)


def _get_config(user_id):
    return _load_all().get(str(user_id))


def status(user_id):
    cfg = _get_config(user_id)
    if not cfg:
        return {"configured": False, "enabled": False}
    tail = cfg["account_sid"][-4:] if len(cfg["account_sid"]) >= 4 else "****"
    return {"configured": True, "enabled": cfg.get("enabled", True),
            "sid_hint": "…" + tail, "to_number": cfg.get("to_number")}


def _send_via_twilio(cfg, body):
    url = f"https://api.twilio.com/2010-04-01/Accounts/{cfg['account_sid']}/Messages.json"
    data = urllib.parse.urlencode({
        "From": f"whatsapp:{cfg['from_number']}",
        "To": f"whatsapp:{cfg['to_number']}",
        "Body": body,
    }).encode()
    auth = base64.b64encode(f"{cfg['account_sid']}:{cfg['auth_token']}".encode()).decode()
    req = urllib.request.Request(url, data=data, method="POST",
                                  headers={"Authorization": f"Basic {auth}",
                                           "User-Agent": "ai-orchestra-market/1.0"})
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            return json.loads(resp.read())
    except urllib.error.HTTPError as e:
        raise NotifyError(f"twilio error {e.code}: {e.read().decode(errors='replace')}")
    except urllib.error.URLError as e:
        raise NotifyError(f"twilio unreachable: {e.reason}")


def send_whatsapp(user_id, body):
    cfg = _get_config(user_id)
    if not cfg or not cfg.get("enabled"):
        raise NotifyError("whatsapp notifications not configured/enabled")
    return _send_via_twilio(cfg, body)


def send_test_message(user_id):
    return send_whatsapp(user_id, "AI Orchestra Market Intelligence: test alert — WhatsApp notifications are wired up correctly.")


# ───────────────────────── watcher ─────────────────────────

def _direction_for(score):
    if score >= BULLISH_ENTER:
        return "bullish"
    if score <= BEARISH_ENTER:
        return "bearish"
    return None


def _check_once(build_snapshot_fn, symbols):
    cfgs = _load_all()
    enabled_users = {uid: cfg for uid, cfg in cfgs.items() if cfg.get("enabled")}
    if not enabled_users:
        return
    now = time.time()

    # compute each (symbol, tf) snapshot once, reuse for every user watching it
    snap_cache = {}
    for symbol in symbols:
        for tf in WATCH_TIMEFRAMES:
            try:
                snap_cache[(symbol, tf)] = build_snapshot_fn(symbol, tf)
            except Exception:
                continue

    for uid, cfg in enabled_users.items():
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
                regime_flip = snap["regime"] in ("breakout", "breakdown")
                if not (crossed or regime_flip):
                    continue

                alert_key = (uid, symbol, tf, direction or snap["regime"])
                with _state_lock:
                    last = _last_alert_at.get(alert_key, 0)
                    if now - last < COOLDOWN_S:
                        continue
                    _last_alert_at[alert_key] = now

                label = snap["label"]
                msg = (
                    f"[{label}/USDT {tf}] score {score}/100 ({direction or snap['regime'].replace('_',' ')}). "
                    f"Price ${snap['price']}. Regime: {snap['regime'].replace('_',' ')}. "
                    f"Resistance {snap['resistance']}, support {snap['support']}. "
                    f"— AI Orchestra Market Intelligence"
                )
                try:
                    _send_via_twilio(cfg, msg)
                except NotifyError:
                    pass  # best-effort; one user's bad Twilio config can't crash the watcher

    try:
        _save_state()
    except Exception:
        pass  # persistence is a nice-to-have here, never worth crashing the watcher over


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
