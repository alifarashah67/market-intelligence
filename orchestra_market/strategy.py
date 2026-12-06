# -*- coding: utf-8 -*-
"""
orchestra_market/strategy.py — Strategy Lab: a no-code rule engine, not an
open-ended scripting sandbox. Every rule is a plain JSON object built from
a small fixed vocabulary (comparators + crosses + AND/OR groups over the
SAME indicator fields the live dashboard already shows) — deliberately
narrow, so a saved strategy can never do anything the user didn't
explicitly compose from named, visible building blocks.

Rule schema:
    {
      "side": "long" | "short",
      "entry": {"all": [<condition>, ...]}  or  {"any": [<condition>, ...]},
      "exit_rule": {"all": [...]} or {"any": [...]}  (optional),
      "exit": {
        "stop_loss_pct": 2.0,           # OR
        "stop_loss_atr_mult": 2.0,      # (pick one, not both)
        "take_profit_pct": 4.0,         # OR
        "take_profit_atr_mult": 3.0,
        "trailing_stop_pct": 1.5,       # optional, independent of the above
        "max_hold_bars": 40             # optional time-based exit
      }
    }
    condition = {"left": <field-or-literal>, "op": <comparator>, "right": <field-or-literal>}

`left`/`right`: a string matching a snapshot field name (see FIELDS below)
is treated as a field reference; anything else (a number, or a string
like "trend"/"range" for a regime/trend comparison) is a literal.

Comparators: >, <, >=, <=, ==, crosses_above, crosses_below.

Evaluated bar-by-bar over the EXACT same snapshot dict
analysis.compute_snapshot_from_candles() produces for the live dashboard
and for backtest.py — a strategy's rules mean the same thing a live
"RSI 63" on the dashboard means, never a separately (re)computed number.
"""

import json
import os
import re
import stat
import statistics
import threading
import time
import uuid

from . import data as market_data
from . import analysis as market_analysis

FEE_BPS = 10  # same round-trip cost assumption as backtest.py/paper.py, for consistency
WARMUP_BARS = 210  # EMA200 + structure lookback, same as backtest.py

# Which snapshot fields a rule is allowed to reference — the whole point
# of a closed vocabulary instead of arbitrary key lookup.
NUMERIC_FIELDS = {
    "price", "rsi", "macd_line", "macd_signal_line", "macd_histogram",
    "ema20", "ema50", "ema200", "vwap", "atr",
    "bollinger_upper", "bollinger_mid", "bollinger_lower", "bollinger_position_pct",
    "volume_strength", "momentum_pct", "signal_score", "confluence_strength",
    "funding_rate_pct",  # flattened from snapshot["funding_rate"]["funding_rate_pct"] — crypto only
}
STRING_FIELDS = {"regime", "trend", "macd"}  # macd here is the bullish/bearish state string
ALL_FIELDS = NUMERIC_FIELDS | STRING_FIELDS

COMPARATORS = {">", "<", ">=", "<=", "==", "crosses_above", "crosses_below"}


class StrategyError(Exception):
    pass


# ── rule validation ──────────────────────────────────────────────

def _validate_condition(cond):
    if not isinstance(cond, dict) or "left" not in cond or "op" not in cond or "right" not in cond:
        raise StrategyError(f"malformed condition: {cond}")
    if cond["op"] not in COMPARATORS:
        raise StrategyError(f"unknown operator {cond['op']!r} — must be one of {sorted(COMPARATORS)}")
    left, right = cond["left"], cond["right"]
    if cond["op"] in ("crosses_above", "crosses_below"):
        if isinstance(left, str) and left in STRING_FIELDS:
            raise StrategyError(f"crosses_above/crosses_below need numeric fields, not {left!r}")
        if isinstance(right, str) and right in STRING_FIELDS:
            raise StrategyError(f"crosses_above/crosses_below need numeric fields, not {right!r}")
    for side, val in (("left", left), ("right", right)):
        if isinstance(val, str) and val in ALL_FIELDS:
            continue
        if isinstance(val, (int, float)):
            continue
        if isinstance(val, str):
            continue  # literal string (e.g. a regime/trend name) — validated at eval time
        raise StrategyError(f"condition {side} must be a field name, number, or string: {val!r}")


def _validate_group(group, group_name):
    if group is None:
        return
    if not isinstance(group, dict) or len(group) != 1 or next(iter(group)) not in ("all", "any"):
        raise StrategyError(f'{group_name} must be {{"all": [...]}} or {{"any": [...]}}')
    key = next(iter(group))
    conds = group[key]
    if not isinstance(conds, list) or not conds:
        raise StrategyError(f"{group_name}.{key} must be a non-empty list of conditions")
    for c in conds:
        _validate_condition(c)


def validate_strategy(strategy):
    if not isinstance(strategy, dict):
        raise StrategyError("strategy must be an object")
    if strategy.get("side") not in ("long", "short"):
        raise StrategyError('strategy.side must be "long" or "short"')
    _validate_group(strategy.get("entry"), "entry")
    if not strategy.get("entry"):
        raise StrategyError("strategy.entry is required")
    _validate_group(strategy.get("exit_rule"), "exit_rule")

    exit_cfg = strategy.get("exit") or {}
    if not isinstance(exit_cfg, dict):
        raise StrategyError("strategy.exit must be an object")
    if exit_cfg.get("stop_loss_pct") is not None and exit_cfg.get("stop_loss_atr_mult") is not None:
        raise StrategyError("use either stop_loss_pct or stop_loss_atr_mult, not both")
    if exit_cfg.get("take_profit_pct") is not None and exit_cfg.get("take_profit_atr_mult") is not None:
        raise StrategyError("use either take_profit_pct or take_profit_atr_mult, not both")
    for k in ("stop_loss_pct", "take_profit_pct", "trailing_stop_pct", "stop_loss_atr_mult", "take_profit_atr_mult"):
        v = exit_cfg.get(k)
        if v is not None and (not isinstance(v, (int, float)) or v <= 0):
            raise StrategyError(f"exit.{k} must be a positive number")
    mhb = exit_cfg.get("max_hold_bars")
    if mhb is not None and (not isinstance(mhb, int) or mhb <= 0):
        raise StrategyError("exit.max_hold_bars must be a positive integer")


# ── field resolution + condition evaluation ─────────────────────

def _flatten(snap):
    """The live snapshot nests funding_rate/open_interest/order_book as
    sub-objects (deliberately, per analysis.py's own "context, not score"
    separation) — flatten just the one field a strategy is allowed to
    reference (funding_rate_pct) so rule conditions stay a flat lookup."""
    out = dict(snap)
    fr = snap.get("funding_rate")
    out["funding_rate_pct"] = fr["funding_rate_pct"] if fr and fr.get("funding_rate_pct") is not None else None
    return out


def _resolve(val, flat_snap):
    if isinstance(val, str) and val in ALL_FIELDS:
        return flat_snap.get(val)
    return val


def _eval_condition(cond, flat_snap, flat_prev):
    op = cond["op"]
    left_raw, right_raw = cond["left"], cond["right"]

    if op in ("crosses_above", "crosses_below"):
        if flat_prev is None:
            return False
        cur_l, cur_r = _resolve(left_raw, flat_snap), _resolve(right_raw, flat_snap)
        prev_l, prev_r = _resolve(left_raw, flat_prev), _resolve(right_raw, flat_prev)
        if None in (cur_l, cur_r, prev_l, prev_r):
            return False
        if op == "crosses_above":
            return prev_l <= prev_r and cur_l > cur_r
        return prev_l >= prev_r and cur_l < cur_r

    # String-field comparisons (regime/trend/macd) always treat the OTHER
    # side as a literal category label, never as a field reference — a
    # valid value like regime's "trend" would otherwise collide with the
    # "trend" FIELD name and silently compare against the wrong thing.
    if isinstance(left_raw, str) and left_raw in STRING_FIELDS:
        left, right = flat_snap.get(left_raw), right_raw
    elif isinstance(right_raw, str) and right_raw in STRING_FIELDS:
        left, right = left_raw, flat_snap.get(right_raw)
    else:
        left, right = _resolve(left_raw, flat_snap), _resolve(right_raw, flat_snap)

    if left is None or right is None:
        return False
    try:
        if op == ">": return left > right
        if op == "<": return left < right
        if op == ">=": return left >= right
        if op == "<=": return left <= right
        if op == "==": return left == right
    except TypeError:
        return False
    return False


def _eval_group(group, flat_snap, flat_prev):
    if not group:
        return True
    key = next(iter(group))
    conds = group[key]
    results = [_eval_condition(c, flat_snap, flat_prev) for c in conds]
    return all(results) if key == "all" else any(results)


# ── simulation ────────────────────────────────────────────────────

def _atr_at(snap):
    return snap.get("atr")


def _open_position(strategy, snap, i, entry_price):
    side = strategy["side"].upper()
    exit_cfg = strategy.get("exit") or {}
    atr = _atr_at(snap) or 0.0

    if exit_cfg.get("stop_loss_pct") is not None:
        d = exit_cfg["stop_loss_pct"] / 100.0
        stop = entry_price * (1 - d) if side == "LONG" else entry_price * (1 + d)
    elif exit_cfg.get("stop_loss_atr_mult") is not None and atr:
        d = exit_cfg["stop_loss_atr_mult"] * atr
        stop = entry_price - d if side == "LONG" else entry_price + d
    else:
        stop = None

    if exit_cfg.get("take_profit_pct") is not None:
        d = exit_cfg["take_profit_pct"] / 100.0
        target = entry_price * (1 + d) if side == "LONG" else entry_price * (1 - d)
    elif exit_cfg.get("take_profit_atr_mult") is not None and atr:
        d = exit_cfg["take_profit_atr_mult"] * atr
        target = entry_price + d if side == "LONG" else entry_price - d
    else:
        target = None

    return {
        "side": side, "entry_bar": i, "entry_price": entry_price,
        "stop": stop, "target": target, "trail_extreme": entry_price,
    }


def _check_exit(strategy, pos, i, bar, snap, flat_snap, flat_prev):
    """Priority: stop-loss > take-profit > trailing-stop > exit_rule >
    max_hold_bars — checked against the bar's own high/low (not just
    close) so a stop/target hit intrabar isn't missed, same realism level
    backtest.py already assumes elsewhere in this codebase."""
    side = pos["side"]
    high, low, close = bar["high"], bar["low"], bar["close"]
    exit_cfg = strategy.get("exit") or {}

    if pos["stop"] is not None:
        hit = (low <= pos["stop"]) if side == "LONG" else (high >= pos["stop"])
        if hit:
            return pos["stop"], "stop_loss"

    if pos["target"] is not None:
        hit = (high >= pos["target"]) if side == "LONG" else (low <= pos["target"])
        if hit:
            return pos["target"], "take_profit"

    trail_pct = exit_cfg.get("trailing_stop_pct")
    if trail_pct is not None:
        if side == "LONG":
            pos["trail_extreme"] = max(pos["trail_extreme"], high)
            trail_stop = pos["trail_extreme"] * (1 - trail_pct / 100.0)
            if low <= trail_stop:
                return trail_stop, "trailing_stop"
        else:
            pos["trail_extreme"] = min(pos["trail_extreme"], low)
            trail_stop = pos["trail_extreme"] * (1 + trail_pct / 100.0)
            if high >= trail_stop:
                return trail_stop, "trailing_stop"

    exit_rule = strategy.get("exit_rule")
    if exit_rule and _eval_group(exit_rule, flat_snap, flat_prev):
        return close, "exit_rule"

    max_hold = exit_cfg.get("max_hold_bars")
    if max_hold is not None and (i - pos["entry_bar"]) >= max_hold:
        return close, "max_hold_bars"

    return None, None


def simulate(strategy, candles, symbol, timeframe):
    """Walk forward one CLOSED bar at a time (same no-look-ahead
    discipline as backtest.py), single position at a time (a real
    sequential equity curve, not backtest.py's overlapping-bucket
    approach — this is what makes 'total_return'/'max_drawdown' here
    mean something an actual account curve would). Returns the list of
    completed trades; the caller (run_strategy) turns that into metrics
    and splits it into train/val/test by entry bar index."""
    validate_strategy(strategy)
    fee = FEE_BPS / 10000.0
    max_window = market_data._KLINE_LIMIT

    trades = []
    position = None
    prev_snap = None
    n = len(candles)

    for i in range(WARMUP_BARS, n):
        window = candles[max(0, i + 1 - max_window):i + 1]
        try:
            snap = market_analysis.compute_snapshot_from_candles(symbol, timeframe, window)
        except Exception:
            prev_snap = None
            continue
        flat_snap = _flatten(snap)
        flat_prev = _flatten(prev_snap) if prev_snap else None
        bar = candles[i]

        if position is None:
            if _eval_group(strategy["entry"], flat_snap, flat_prev):
                position = _open_position(strategy, snap, i, bar["close"])
        else:
            exit_price, reason = _check_exit(strategy, position, i, bar, snap, flat_snap, flat_prev)
            if exit_price is not None:
                entry_price = position["entry_price"]
                if position["side"] == "LONG":
                    raw_ret = (exit_price - entry_price) / entry_price
                else:
                    raw_ret = (entry_price - exit_price) / entry_price
                net_ret = raw_ret - fee
                trades.append({
                    "side": position["side"],
                    "entry_bar": position["entry_bar"], "exit_bar": i,
                    "entry_time": candles[position["entry_bar"]]["t"] // 1000,
                    "exit_time": bar["t"] // 1000,
                    "entry_price": entry_price, "exit_price": exit_price,
                    "return_pct": round(net_ret * 100, 4),
                    "hold_bars": i - position["entry_bar"],
                    "exit_reason": reason,
                })
                position = None

        prev_snap = snap

    return trades, position is not None  # (trades, position_open_at_end)


# ── metrics ───────────────────────────────────────────────────────

def _metrics_for(trades, candles):
    if not trades:
        return {
            "trade_count": 0, "win_rate": None, "profit_factor": None,
            "total_return_pct": 0.0, "expectancy_pct": None,
            "max_drawdown_pct": 0.0, "sharpe": None, "sortino": None,
            "avg_hold_bars": None, "equity_curve": [], "buy_hold_return_pct": None,
        }
    rets = [t["return_pct"] / 100.0 for t in trades]
    wins = [r for r in rets if r > 0]
    losses = [r for r in rets if r <= 0]
    n = len(rets)

    cum = 0.0
    peak = 0.0
    max_dd = 0.0
    equity_curve = []
    for t, r in zip(trades, rets):
        cum += r
        peak = max(peak, cum)
        max_dd = min(max_dd, cum - peak)
        equity_curve.append({"t": t["exit_time"], "cum_return_pct": round(cum * 100, 3)})

    gross_win = sum(wins) or 0.0
    gross_loss = abs(sum(losses)) or 0.0
    profit_factor = round(gross_win / gross_loss, 3) if gross_loss > 0 else (None if gross_win == 0 else float("inf"))

    mean_r = statistics.mean(rets)
    stdev_r = statistics.pstdev(rets) if n > 1 else 0.0
    sharpe = round((mean_r / stdev_r) * (n ** 0.5), 3) if stdev_r > 0 else None

    downside = [r for r in rets if r < 0]
    downside_dev = statistics.pstdev(downside) if len(downside) > 1 else (abs(downside[0]) if downside else 0.0)
    sortino = round((mean_r / downside_dev) * (n ** 0.5), 3) if downside_dev > 0 else None

    first_close = candles[0]["close"] if candles else None
    last_close = candles[-1]["close"] if candles else None
    buy_hold = round((last_close - first_close) / first_close * 100, 3) if first_close else None

    return {
        "trade_count": n,
        "win_rate": round(len(wins) / n, 3),
        "profit_factor": profit_factor if profit_factor != float("inf") else None,
        "total_return_pct": round(cum * 100, 3),
        "expectancy_pct": round(mean_r * 100, 4),
        "max_drawdown_pct": round(max_dd * 100, 3),
        "sharpe": sharpe,  # trade-level approximation, NOT annualized — see run_strategy() note
        "sortino": sortino,
        "avg_hold_bars": round(statistics.mean(t["hold_bars"] for t in trades), 1),
        "equity_curve": equity_curve,
        "buy_hold_return_pct": buy_hold,
    }


SHARPE_NOTE = (
    "sharpe/sortino here are TRADE-level approximations (mean/stdev of "
    "per-trade returns, scaled by sqrt(trade count)) — not the annualized, "
    "time-series Sharpe ratio the term usually means. Useful for comparing "
    "two runs of this same tool, not for comparing against a fund's "
    "published Sharpe ratio."
)


def run_strategy(strategy, symbol, timeframe, lookback_days):
    """Full pipeline: fetch history -> simulate once over the whole
    window -> split completed trades into train/val/test by ENTRY bar
    index (chronological 60/20/20, never random — a random split would
    leak future information into "training"). Crypto-only for now, same
    constraint as backtest.py (get_klines_range is Binance-specific)."""
    symbol = symbol.upper()
    if symbol not in market_data.CRYPTO_SYMBOLS:
        raise StrategyError(f"Strategy Lab backtesting is crypto-only for now — {symbol} isn't supported yet")
    validate_strategy(strategy)

    end_ms = int(time.time() * 1000)
    start_ms = end_ms - lookback_days * 24 * 3600 * 1000
    candles = market_data.get_klines_range(symbol, timeframe, start_ms, end_ms)
    if len(candles) < WARMUP_BARS + 50:
        raise StrategyError(
            f"not enough history for {symbol} {timeframe} "
            f"({len(candles)} candles, need at least {WARMUP_BARS + 50})")

    trades, still_open = simulate(strategy, candles, symbol, timeframe)

    n = len(candles)
    split1 = WARMUP_BARS + int((n - WARMUP_BARS) * 0.6)
    split2 = WARMUP_BARS + int((n - WARMUP_BARS) * 0.8)

    def _split_trades(lo, hi):
        return [t for t in trades if lo <= t["entry_bar"] < hi]

    train_trades = _split_trades(WARMUP_BARS, split1)
    val_trades = _split_trades(split1, split2)
    test_trades = _split_trades(split2, n)

    return {
        "symbol": symbol, "timeframe": timeframe, "lookback_days": lookback_days,
        "candles_used": n, "fee_bps_assumed": FEE_BPS,
        "position_open_at_end": still_open,
        "sharpe_note": SHARPE_NOTE,
        "train": _metrics_for(train_trades, candles[WARMUP_BARS:split1] or candles),
        "validation": _metrics_for(val_trades, candles[split1:split2] or candles),
        "test": _metrics_for(test_trades, candles[split2:n] or candles),
        "all_trades_count": len(trades),
    }


# ── persistence (per-user named strategies) ─────────────────────

_STORE_PATH = os.environ.get("MARKET_STRATEGIES_PATH", "/app/data/market_strategies.json")
_lock = threading.Lock()


def _safe_user_id(user_id):
    uid = re.sub(r"[^a-zA-Z0-9_-]", "", str(user_id or ""))
    if not uid:
        raise StrategyError("no user")
    return uid


def _ensure_dir(path):
    d = os.path.dirname(path)
    if d and not os.path.isdir(d):
        os.makedirs(d, exist_ok=True)


def _load_all():
    if not os.path.exists(_STORE_PATH):
        return {}
    try:
        with open(_STORE_PATH, encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return {}


def _save_all(all_data):
    _ensure_dir(_STORE_PATH)
    tmp = _STORE_PATH + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(all_data, f, indent=2)
    os.replace(tmp, _STORE_PATH)
    os.chmod(_STORE_PATH, stat.S_IRUSR | stat.S_IWUSR)


MAX_STRATEGIES_PER_USER = 30


def save_strategy(user_id, name, symbol, timeframe, rules):
    uid = _safe_user_id(user_id)
    if not name or not name.strip():
        raise StrategyError("name is required")
    validate_strategy(rules)
    with _lock:
        all_data = _load_all()
        user_strats = all_data.setdefault(uid, [])
        if len(user_strats) >= MAX_STRATEGIES_PER_USER:
            raise StrategyError(f"max {MAX_STRATEGIES_PER_USER} saved strategies allowed")
        obj = {
            "id": uuid.uuid4().hex[:12], "name": name.strip(),
            "symbol": symbol.upper(), "timeframe": timeframe, "rules": rules,
            "created_at": time.time(),
            "autotrade_enabled": False,  # opt-in, off by default — see autotrade.py
        }
        user_strats.append(obj)
        all_data[uid] = user_strats
        _save_all(all_data)
        return obj


def list_strategies(user_id):
    uid = _safe_user_id(user_id)
    all_data = _load_all()
    return list(reversed(all_data.get(uid, [])))


def delete_strategy(user_id, strategy_id):
    uid = _safe_user_id(user_id)
    with _lock:
        all_data = _load_all()
        user_strats = all_data.get(uid, [])
        new_list = [s for s in user_strats if s["id"] != strategy_id]
        if len(new_list) == len(user_strats):
            raise StrategyError("strategy not found")
        all_data[uid] = new_list
        _save_all(all_data)


def set_autotrade(user_id, strategy_id, enabled):
    """Per-strategy opt-in for autotrade.py's suggestion watcher (see that
    module's docstring — this NEVER places an order on its own, it only
    ever creates a pending suggestion the user must confirm). Restricted
    to 'long' strategies on crypto symbols: the suggestion pipeline reuses
    paper.py's spot BUY/SELL, which can't express a short."""
    uid = _safe_user_id(user_id)
    with _lock:
        all_data = _load_all()
        user_strats = all_data.get(uid, [])
        strat = next((s for s in user_strats if s["id"] == strategy_id), None)
        if not strat:
            raise StrategyError("strategy not found")
        if enabled:
            if strat["rules"].get("side") != "long":
                raise StrategyError(
                    "autotrade suggestions are only available for 'long' strategies for now "
                    "(spot paper trading can't express a short)")
            if strat["symbol"] not in market_data.CRYPTO_SYMBOLS:
                raise StrategyError("autotrade suggestions are crypto-only for now")
        strat["autotrade_enabled"] = bool(enabled)
        all_data[uid] = user_strats
        _save_all(all_data)
        return strat
