# -*- coding: utf-8 -*-
"""
orchestra_market/performance.py — portfolio performance report over REAL
(paper) trades, as opposed to strategy.py's backtest-over-history report.

Combines two trade sources into one timeline:
  - spot paper orders (paper.py) — paired FIFO per asset into round-trip
    trades (a BUY then a later SELL of the same asset)
  - closed leveraged positions (leverage.py) — already a complete
    round-trip with realized_pnl computed at close time

Equity curve reuses paper.py's own downsampled equity log
(log_equity_point/get_equity_history) rather than recomputing one — that
log is the actual mark-to-market history already written by market.py on
every poll, so this module doesn't reconstruct history it doesn't have.

Read-only: this module never touches the account ledger, only reports on
what paper.py/leverage.py have already recorded.
"""

import statistics

from . import paper as market_paper
from . import leverage as market_leverage


def _fifo_spot_trades(orders):
    """Pairs BUY -> SELL per asset symbol, oldest lot first. A SELL only
    partially matching an open lot splits it; a SELL bigger than all open
    lots combined only realizes against what was actually bought (any
    excess is ignored here — paper.py itself would already have refused
    an over-sell, so this is just defensive, not a real code path)."""
    lots = {}  # symbol -> list of {qty, price, ts}
    trades = []
    for o in sorted(orders, key=lambda o: o["ts"]):
        symbol = o["symbol"]
        if o["side"] == "BUY":
            lots.setdefault(symbol, []).append(
                {"qty": o["base_qty"], "price": o["price"], "ts": o["ts"]})
        else:  # SELL
            remaining = o["base_qty"]
            queue = lots.setdefault(symbol, [])
            while remaining > 1e-12 and queue:
                lot = queue[0]
                matched = min(lot["qty"], remaining)
                pnl_pct = (o["price"] - lot["price"]) / lot["price"] * 100 if lot["price"] else 0.0
                trades.append({
                    "symbol": symbol, "side": "SPOT",
                    "entry_price": lot["price"], "exit_price": o["price"],
                    "qty": matched, "opened_at": lot["ts"], "closed_at": o["ts"],
                    "pnl_pct": round(pnl_pct, 4),
                    "pnl_usdt": round(matched * (o["price"] - lot["price"]), 4),
                })
                lot["qty"] -= matched
                remaining -= matched
                if lot["qty"] <= 1e-12:
                    queue.pop(0)
    return trades


def _leverage_trades(user_id):
    positions = market_leverage.list_positions(user_id, include_closed=True)
    out = []
    for p in positions:
        if p.get("status") != "CLOSED" or p.get("realized_pnl") is None:
            continue
        margin = p["margin_usdt"] or 1
        out.append({
            "symbol": p["symbol"], "side": p["side"],
            "entry_price": p["entry_price"], "exit_price": p["close_price"],
            "qty": p["qty"], "opened_at": p["opened_at"], "closed_at": p["closed_at"],
            "pnl_pct": round(p["realized_pnl"] / margin * 100, 4),
            "pnl_usdt": p["realized_pnl"],
            "close_reason": p.get("close_reason"),
        })
    return out


def _max_drawdown_pct(equity_points):
    if not equity_points:
        return 0.0
    peak = equity_points[0]["eq"]
    max_dd = 0.0
    for pt in equity_points:
        peak = max(peak, pt["eq"])
        if peak > 0:
            dd = (pt["eq"] - peak) / peak * 100
            max_dd = min(max_dd, dd)
    return round(max_dd, 3)


def build_report(user_id):
    acct = market_paper.get_account(user_id)
    spot_trades = _fifo_spot_trades(acct["orders"])
    lev_trades = _leverage_trades(user_id)
    trades = sorted(spot_trades + lev_trades, key=lambda t: t["closed_at"])

    equity_points = market_paper.get_equity_history(user_id)

    if not trades:
        return {
            "trade_count": 0, "win_rate": None, "profit_factor": None,
            "total_realized_pnl_usdt": 0.0, "avg_trade_pnl_pct": None,
            "max_drawdown_pct": _max_drawdown_pct(equity_points),
            "equity_curve": equity_points, "trades": [],
        }

    pnls = [t["pnl_usdt"] for t in trades]
    wins = [p for p in pnls if p > 0]
    losses = [p for p in pnls if p <= 0]
    gross_win = sum(wins) or 0.0
    gross_loss = abs(sum(losses)) or 0.0
    profit_factor = round(gross_win / gross_loss, 3) if gross_loss > 0 else None

    return {
        "trade_count": len(trades),
        "win_rate": round(len(wins) / len(trades), 3),
        "profit_factor": profit_factor,
        "total_realized_pnl_usdt": round(sum(pnls), 2),
        "avg_trade_pnl_pct": round(statistics.mean(t["pnl_pct"] for t in trades), 3),
        "max_drawdown_pct": _max_drawdown_pct(equity_points),
        "equity_curve": equity_points,
        "trades": list(reversed(trades))[:100],
    }
