# -*- coding: utf-8 -*-
"""
orchestra_market/risk.py — Lightweight Risk Engine + kill switch.

Looks at the WHOLE paper-trading account at once (spot holdings + open
leveraged positions together), not one trade in isolation: gross/net
exposure, exposure per asset, portfolio-level leverage, correlation
between open positions (with a plain-language framing, not just a bare
number — see portfolio_snapshot()'s correlation_notes), a concentration
warning, and a daily-loss kill switch.

Kill switch scope, explicitly: it gates NEW orders (paper spot buy/sell
AND leveraged position opens — the actual gate check lives in market.py's
routes, calling is_halted() before market_paper.create_intent() /
market_leverage.open_position(), to avoid a risk.py <-> paper.py/
leverage.py import cycle). Optionally it can also force-close open
LEVERAGED positions when it trips (configurable, off by default — closing
positions automatically is a bigger action than just refusing new ones).
It does NOT touch spot holdings even when "close positions" is enabled —
liquidating spot automatically is a materially different, riskier action
than closing a leveraged position via the same mechanism this app already
uses for stop-loss/liquidation, so it's out of scope here. Once tripped,
it stays tripped until the user explicitly resets it — a new day does
NOT auto-clear it, and a server restart does not either (state is a JSON
file on disk, not in-memory).
"""

import datetime
import json
import os
import stat
import threading
import time

from . import data as market_data
from . import paper as market_paper
from . import leverage as market_leverage
from . import correlation as market_correlation
from . import notify as market_notify

_CONFIG_PATH = os.environ.get("MARKET_RISK_PATH", "/app/data/market_risk.json")
_lock = threading.Lock()

DEFAULT_MAX_DAILY_LOSS_PCT = 5.0
CONCENTRATION_WARN_PCT = 50.0       # one symbol/direction over this share of gross exposure
CORRELATION_FLAG_THRESHOLD = 0.7    # |correlation| at/above this gets called out by name


class RiskError(Exception):
    pass


def _ensure_dir(path):
    d = os.path.dirname(path)
    if d and not os.path.isdir(d):
        os.makedirs(d, exist_ok=True)


def _load_all():
    if not os.path.exists(_CONFIG_PATH):
        return {}
    try:
        with open(_CONFIG_PATH, encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return {}


def _save_all(all_data):
    _ensure_dir(_CONFIG_PATH)
    tmp = _CONFIG_PATH + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(all_data, f, indent=2)
    os.replace(tmp, _CONFIG_PATH)
    os.chmod(_CONFIG_PATH, stat.S_IRUSR | stat.S_IWUSR)


def _default_config():
    return {
        "enabled": False,
        "max_daily_loss_pct": DEFAULT_MAX_DAILY_LOSS_PCT,
        "close_positions_on_trigger": False,
        "halted": False, "halted_at": None, "halted_reason": None,
        "day_start_date": None, "day_start_equity": None,
        # v19: enhanced guardrails, both off/None by default —
        # per-symbol concentration cap and a correlation-aware sizing
        # guard, independent of the kill switch (these can block a
        # single order without halting the whole account).
        "per_symbol_max_pct": None,
        "correlation_guard_enabled": False,
    }


def get_config(user_id):
    with _lock:
        all_data = _load_all()
    cfg = all_data.get(str(user_id))
    if not cfg:
        return _default_config()
    out = _default_config()
    out.update(cfg)
    return out


def set_config(user_id, enabled, max_daily_loss_pct, close_positions_on_trigger,
                per_symbol_max_pct=None, correlation_guard_enabled=False):
    try:
        max_daily_loss_pct = float(max_daily_loss_pct)
    except (TypeError, ValueError):
        raise RiskError("max_daily_loss_pct must be a number")
    if not (0.1 <= max_daily_loss_pct <= 100):
        raise RiskError("max_daily_loss_pct must be between 0.1 and 100")
    if per_symbol_max_pct is not None and str(per_symbol_max_pct).strip() != "":
        try:
            per_symbol_max_pct = float(per_symbol_max_pct)
        except (TypeError, ValueError):
            raise RiskError("per_symbol_max_pct must be a number")
        if not (1.0 <= per_symbol_max_pct <= 100):
            raise RiskError("per_symbol_max_pct must be between 1 and 100")
    else:
        per_symbol_max_pct = None
    with _lock:
        all_data = _load_all()
        cfg = all_data.get(str(user_id)) or _default_config()
        cfg["enabled"] = bool(enabled)
        cfg["max_daily_loss_pct"] = max_daily_loss_pct
        cfg["close_positions_on_trigger"] = bool(close_positions_on_trigger)
        cfg["per_symbol_max_pct"] = per_symbol_max_pct
        cfg["correlation_guard_enabled"] = bool(correlation_guard_enabled)
        all_data[str(user_id)] = cfg
        _save_all(all_data)
    return get_config(user_id)


def reset_kill_switch(user_id):
    """The ONLY way halted goes back to False — an explicit user action,
    never automatic (not on a new day, not on a server restart)."""
    with _lock:
        all_data = _load_all()
        cfg = all_data.get(str(user_id)) or _default_config()
        cfg["halted"] = False
        cfg["halted_at"] = None
        cfg["halted_reason"] = None
        all_data[str(user_id)] = cfg
        _save_all(all_data)
    return get_config(user_id)


def is_halted(user_id):
    return get_config(user_id).get("halted", False)


# ── portfolio math ───────────────────────────────────────────────

def compute_total_equity(user_id):
    """cash + spot holdings value + (margin + unrealized_pnl) for every
    open leveraged position — the one number that captures both realized
    (already reflected in cash_usdt) and unrealized (reflected via each
    position's live mark price) P&L together, which is what the kill
    switch actually needs to watch."""
    acct = market_paper.get_account(user_id)
    equity = acct["cash_usdt"]
    for symbol, qty in acct["holdings"].items():
        try:
            price = market_data.get_ticker_24h(symbol)["last_price"]
            equity += qty * price
        except Exception:
            continue
    positions = market_leverage.list_positions(user_id, include_closed=False)
    for p in positions:
        equity += p["margin_usdt"] + (p["unrealized_pnl"] or 0)
    return equity


def _today_utc():
    return datetime.datetime.utcnow().strftime("%Y-%m-%d")


def _ensure_daily_baseline(user_id, cfg, current_equity):
    """Rotates day_start_equity at UTC midnight — daily P&L is measured
    against THIS, independent of whether the kill switch is halted (a
    halted account from yesterday still gets a fresh baseline today for
    reporting purposes; the halted flag itself is untouched here)."""
    today = _today_utc()
    if cfg.get("day_start_date") != today:
        cfg["day_start_date"] = today
        cfg["day_start_equity"] = current_equity
        with _lock:
            all_data = _load_all()
            stored = all_data.get(str(user_id)) or _default_config()
            stored["day_start_date"] = today
            stored["day_start_equity"] = current_equity
            all_data[str(user_id)] = stored
            _save_all(all_data)
    return cfg


def check_and_maybe_halt(user_id):
    """Call this before any order/position-open attempt (from market.py's
    routes). Rotates the daily baseline, checks drawdown against
    max_daily_loss_pct, and trips the kill switch (once) if breached.
    Safe/cheap to call on every order attempt — it's just a few reads."""
    cfg = get_config(user_id)
    if not cfg["enabled"] or cfg["halted"]:
        return cfg
    try:
        equity = compute_total_equity(user_id)
    except Exception:
        return cfg
    cfg = _ensure_daily_baseline(user_id, cfg, equity)
    baseline = cfg.get("day_start_equity")
    if not baseline or baseline <= 0:
        return cfg
    drawdown_pct = (baseline - equity) / baseline * 100
    if drawdown_pct >= cfg["max_daily_loss_pct"]:
        reason = (f"daily loss {drawdown_pct:.2f}% reached the {cfg['max_daily_loss_pct']}% "
                  f"limit (equity ${equity:.2f} vs today's start ${baseline:.2f})")
        with _lock:
            all_data = _load_all()
            stored = all_data.get(str(user_id)) or _default_config()
            stored["halted"] = True
            stored["halted_at"] = time.time()
            stored["halted_reason"] = reason
            all_data[str(user_id)] = stored
            _save_all(all_data)
        if cfg.get("close_positions_on_trigger"):
            for p in market_leverage.list_positions(user_id, include_closed=False):
                try:
                    market_leverage.close_position(user_id, p["id"], reason="kill_switch")
                except Exception:
                    continue
        try:
            market_notify.send_whatsapp(
                user_id,
                f"Kill switch TRIPPED: {reason} New orders are blocked until you reset it "
                f"from Risk Guard on the dashboard."
            )
        except market_notify.NotifyError:
            pass  # the halt itself is already in effect regardless of whether the message sends
        return get_config(user_id)
    return cfg


# ── enhanced guardrails (v19): per-symbol cap + correlation-aware sizing ──
# Independent of the kill switch above — these can block a SINGLE new
# order without halting the whole account, and don't require a reset to
# clear (the next order just gets re-checked against current exposure).

def check_order_risk(user_id, symbol, side, notional_usdt):
    """Call before creating an order intent / opening a leveraged
    position (from market.py's routes), same spot as check_and_maybe_halt.
    No-op if the user hasn't turned either guard on. Raises RiskError to
    block the order; never silently reduces the requested size — this
    project's "propose/inform, never silently apply" rule applies here
    too, so a blocked order is a clear error, not a quietly-resized one."""
    cfg = get_config(user_id)
    if not cfg.get("per_symbol_max_pct") and not cfg.get("correlation_guard_enabled"):
        return
    try:
        notional_usdt = float(notional_usdt)
    except (TypeError, ValueError):
        return  # let the normal order-validation error surface instead
    if notional_usdt <= 0:
        return
    symbol = (symbol or "").upper()
    side = (side or "").upper()

    try:
        snap = portfolio_snapshot(user_id)
    except Exception:
        return  # a risk-check failure shouldn't block trading on its own

    if cfg.get("per_symbol_max_pct"):
        gross = snap["gross_exposure_usdt"]
        existing = snap["exposure_per_asset"].get(symbol, {}).get("notional_usdt", 0.0)
        projected_gross = gross + notional_usdt
        projected_symbol = existing + notional_usdt
        pct = (projected_symbol / projected_gross * 100) if projected_gross > 0 else 100.0
        if pct > cfg["per_symbol_max_pct"]:
            raise RiskError(
                f"order blocked by per-symbol exposure limit: {symbol} would be "
                f"{pct:.1f}% of gross exposure (limit {cfg['per_symbol_max_pct']}%)"
            )

    if cfg.get("correlation_guard_enabled"):
        open_symbols = [s for s in snap["exposure_per_asset"] if s != symbol]
        market_group = market_data.symbol_market(symbol)
        if open_symbols and market_group:
            try:
                corr_result = market_correlation.compute_correlation("1h", market=market_group)
                matrix = corr_result["matrix"]
            except Exception:
                matrix = {}
            new_side = "LONG" if side in ("BUY", "LONG") else "SHORT"
            for s in open_symbols:
                c = matrix.get(symbol, {}).get(s)
                if c is None or abs(c) < CORRELATION_FLAG_THRESHOLD:
                    continue
                existing_side = snap["exposure_per_asset"][s]["side"]
                same_direction = (existing_side == new_side) if c > 0 else (existing_side != new_side)
                if not same_direction:
                    continue
                label_new = market_data.SYMBOL_LABELS.get(symbol, symbol)
                label_ex = market_data.SYMBOL_LABELS.get(s, s)
                raise RiskError(
                    f"order blocked by correlation guard: {label_new} is {c:+.2f} correlated with "
                    f"your open {label_ex} {existing_side} position and would compound the same bet"
                )


def portfolio_snapshot(user_id):
    acct = market_paper.get_account(user_id)
    positions = market_leverage.list_positions(user_id, include_closed=False)

    legs = []  # {symbol, side, notional, leverage}
    for symbol, qty in acct["holdings"].items():
        try:
            price = market_data.get_ticker_24h(symbol)["last_price"]
        except Exception:
            continue
        legs.append({"symbol": symbol, "side": "LONG", "notional": qty * price, "leverage": 1})
    for p in positions:
        notional = p["qty"] * (p.get("mark_price") or p["entry_price"])
        legs.append({"symbol": p["symbol"], "side": p["side"], "notional": notional, "leverage": p["leverage"]})

    gross_exposure = sum(leg["notional"] for leg in legs)
    net_exposure = sum(leg["notional"] if leg["side"] == "LONG" else -leg["notional"] for leg in legs)

    exposure_per_asset = {}
    for leg in legs:
        e = exposure_per_asset.setdefault(leg["symbol"], {"notional": 0.0, "side": leg["side"]})
        e["notional"] += leg["notional"]

    try:
        equity = compute_total_equity(user_id)
    except Exception:
        equity = acct["cash_usdt"]
    total_leverage = round(gross_exposure / equity, 2) if equity > 0 else None

    concentration_pct = None
    concentration_symbol = None
    if gross_exposure > 0 and exposure_per_asset:
        top_symbol, top = max(exposure_per_asset.items(), key=lambda kv: kv[1]["notional"])
        concentration_pct = round(top["notional"] / gross_exposure * 100, 1)
        concentration_symbol = top_symbol

    correlation_notes = []
    symbols_open = sorted(set(leg["symbol"] for leg in legs))
    if len(symbols_open) >= 2:
        # Only meaningful within the same market group (see correlation.py)
        by_market = {}
        for s in symbols_open:
            by_market.setdefault(market_data.symbol_market(s), []).append(s)
        for market, syms in by_market.items():
            if not market or len(syms) < 2:
                continue
            try:
                corr_result = market_correlation.compute_correlation("1h", market=market)
            except Exception:
                continue
            matrix = corr_result["matrix"]
            for i, s1 in enumerate(syms):
                for s2 in syms[i + 1:]:
                    c = matrix.get(s1, {}).get(s2)
                    if c is None or abs(c) < CORRELATION_FLAG_THRESHOLD:
                        continue
                    dir1 = next(leg["side"] for leg in legs if leg["symbol"] == s1)
                    dir2 = next(leg["side"] for leg in legs if leg["symbol"] == s2)
                    same_direction = (dir1 == dir2) if c > 0 else (dir1 != dir2)
                    combined_pct = round(
                        (exposure_per_asset[s1]["notional"] + exposure_per_asset[s2]["notional"])
                        / gross_exposure * 100, 1) if gross_exposure > 0 else None
                    label1, label2 = market_data.SYMBOL_LABELS.get(s1, s1), market_data.SYMBOL_LABELS.get(s2, s2)
                    note = (f"{label1} {dir1} and {label2} {dir2} have {c:+.2f} correlation"
                            + (f" and move in the SAME effective direction — {combined_pct}% of "
                               f"gross exposure is effectively one bet" if same_direction and combined_pct else "") + ".")
                    correlation_notes.append({
                        "symbol1": s1, "symbol2": s2, "correlation": round(c, 3),
                        "same_direction": same_direction, "note": note,
                    })

    day_start_equity = None
    daily_pnl_pct = None
    cfg = get_config(user_id)
    if cfg.get("day_start_equity"):
        day_start_equity = cfg["day_start_equity"]
        if day_start_equity > 0:
            daily_pnl_pct = round((equity - day_start_equity) / day_start_equity * 100, 3)

    return {
        "equity_usdt": round(equity, 2),
        "gross_exposure_usdt": round(gross_exposure, 2),
        "net_exposure_usdt": round(net_exposure, 2),
        "total_leverage": total_leverage,
        "exposure_per_asset": {
            s: {"notional_usdt": round(v["notional"], 2), "side": v["side"],
                "label": market_data.SYMBOL_LABELS.get(s, s)}
            for s, v in exposure_per_asset.items()
        },
        "concentration_pct": concentration_pct,
        "concentration_symbol": concentration_symbol,
        "concentration_warning": bool(concentration_pct and concentration_pct >= CONCENTRATION_WARN_PCT),
        "correlation_notes": correlation_notes,
        "day_start_equity": round(day_start_equity, 2) if day_start_equity else None,
        "daily_pnl_pct": daily_pnl_pct,
        "kill_switch": {
            "enabled": cfg["enabled"], "halted": cfg["halted"],
            "max_daily_loss_pct": cfg["max_daily_loss_pct"],
            "close_positions_on_trigger": cfg["close_positions_on_trigger"],
            "halted_reason": cfg.get("halted_reason"),
        },
        "open_leg_count": len(legs),
    }
