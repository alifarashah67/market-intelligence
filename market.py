# -*- coding: utf-8 -*-
"""
Market Intelligence / Crypto Lab — Flask blueprint, mounted the exact same
way vision.py and orchestra_bridge.py are: one standalone file, one mount
call from app.py, nothing in app.py itself touched beyond that one line.

Architecture (per the user's own spec):
  Market Data (Binance REST) -> Indicators -> Structure -> Regime
  -> Signals/Scoring -> (optional) AI narrative -> Dashboard

All numeric work happens in orchestra_market/*.py, dependency-free, no
LLM involved. The LLM is only ever handed the final computed JSON
snapshot and asked to describe it in words — never asked to guess a
price. See orchestra_market/analysis.py for the exact prompt contract.
"""

from flask import Blueprint, jsonify, request, Response, session

from orchestra_market import data as market_data
from orchestra_market import indicators as ind
from orchestra_market import analysis as market_analysis
from orchestra_market import paper as market_paper
from orchestra_market import notify as market_notify
from orchestra_market import agent as market_agent
from orchestra_market import backtest as market_backtest
from orchestra_market import projection as market_projection
from orchestra_market import alerts as market_alerts
from orchestra_market import correlation as market_correlation
from orchestra_market import autotrade as market_autotrade
from orchestra_market import leverage as market_leverage
from orchestra_market import ob_history as market_ob_history
from orchestra_market import strategy as market_strategy
from orchestra_market import risk as market_risk
from orchestra_market import performance as market_performance


def current_user_id():
    """Keys every user's trading/notify config off the app's OWN existing
    login system (session["user"], set by the app's own /login route —
    see the `guard()` before_request in app.py) rather than anything new.
    Falls back to a single shared bucket only if the site's login is
    switched off (no ACCESS_PASSWORD / no users configured yet), so
    Market still works before the owner has turned login on."""
    return session.get("user") or "shared"


bp = Blueprint("market", __name__)
_router = None  # set by mount_market()


# ───────────────────────── API ─────────────────────────

@bp.route("/market/api/snapshot")
def api_snapshot():
    symbol = (request.args.get("symbol") or "BTCUSDT").upper()
    tf = request.args.get("tf") or "4h"
    try:
        snap = market_analysis.build_snapshot(symbol, tf)
        return jsonify({"ok": True, "snapshot": snap})
    except market_data.DataError as e:
        return jsonify({"ok": False, "error": str(e)}), 502
    except Exception as e:
        return jsonify({"ok": False, "error": f"internal error: {e}"}), 500


@bp.route("/market/api/klines")
def api_klines():
    """Candle data + EMA20/50/200 + VWAP series, aligned by index, for the
    chart. Kept separate from /snapshot so the (cheap) chart data and the
    (equally cheap, but conceptually separate) scored snapshot can be
    fetched/cached independently."""
    symbol = (request.args.get("symbol") or "BTCUSDT").upper()
    tf = request.args.get("tf") or "4h"
    try:
        candles = market_data.get_klines(symbol, tf)
        closes = [c["close"] for c in candles]
        highs = [c["high"] for c in candles]
        lows = [c["low"] for c in candles]
        volumes = [c["volume"] for c in candles]

        ema20 = ind.ema_series(closes, 20)
        ema50 = ind.ema_series(closes, 50)
        ema200 = ind.ema_series(closes, 200)
        vwap = ind.vwap_session(highs, lows, closes, volumes)
        rsi = ind.rsi_series(closes, 14)
        macd_line, macd_signal, macd_hist = ind.macd(closes)
        bb_upper, bb_mid, bb_lower = ind.bollinger_bands(closes, 20, 2)

        out = []
        for i, c in enumerate(candles):
            out.append({
                "time": c["t"] // 1000,
                "open": c["open"], "high": c["high"],
                "low": c["low"], "close": c["close"],
                "volume": c["volume"],
                "ema20": ema20[i], "ema50": ema50[i],
                "ema200": ema200[i], "vwap": vwap[i],
                "rsi": rsi[i],
                "macd_line": macd_line[i], "macd_signal": macd_signal[i], "macd_hist": macd_hist[i],
                "bb_upper": bb_upper[i], "bb_mid": bb_mid[i], "bb_lower": bb_lower[i],
            })
        return jsonify({"ok": True, "candles": out})
    except market_data.DataError as e:
        return jsonify({"ok": False, "error": str(e)}), 502
    except Exception as e:
        return jsonify({"ok": False, "error": f"internal error: {e}"}), 500


@bp.route("/market/api/compare")
def api_compare():
    tf = request.args.get("tf") or "4h"
    market = request.args.get("market") or "crypto"
    try:
        rows = market_analysis.build_compare(tf, market=market)
        return jsonify({"ok": True, "rows": rows})
    except market_data.DataError as e:
        return jsonify({"ok": False, "error": str(e)}), 400
    except Exception as e:
        return jsonify({"ok": False, "error": f"internal error: {e}"}), 500


@bp.route("/market/api/correlation")
def api_correlation():
    tf = request.args.get("tf") or "4h"
    market = request.args.get("market") or "crypto"
    try:
        result = market_correlation.compute_correlation(tf, market=market)
        return jsonify({"ok": True, "result": result})
    except market_data.DataError as e:
        return jsonify({"ok": False, "error": str(e)}), 400
    except Exception as e:
        return jsonify({"ok": False, "error": f"internal error: {e}"}), 500


# ───────────────────────── Strategy Lab (no-code rule engine) ───────────
# See orchestra_market/strategy.py: a closed vocabulary of comparators +
# crosses + AND/OR groups over the same snapshot fields the dashboard
# already shows — never arbitrary code, never look-ahead (walk-forward,
# one closed bar at a time), never a random train/val/test split.

@bp.route("/market/api/strategy/backtest", methods=["POST"])
def api_strategy_backtest():
    body = request.get_json(silent=True) or {}
    symbol = (body.get("symbol") or "").upper()
    tf = body.get("tf") or "1h"
    lookback_days = body.get("lookback_days") or market_backtest.DEFAULT_LOOKBACK_DAYS.get(tf, 90)
    rules = body.get("rules")
    if not rules:
        return jsonify({"ok": False, "error": "missing rules"}), 400
    try:
        result = market_strategy.run_strategy(rules, symbol, tf, int(lookback_days))
        return jsonify({"ok": True, "result": result})
    except market_strategy.StrategyError as e:
        return jsonify({"ok": False, "error": str(e)}), 400
    except market_data.DataError as e:
        return jsonify({"ok": False, "error": str(e)}), 502
    except Exception as e:
        return jsonify({"ok": False, "error": f"internal error: {e}"}), 500


@bp.route("/market/api/strategy/list", methods=["GET"])
def api_strategy_list():
    return jsonify({"ok": True, "strategies": market_strategy.list_strategies(current_user_id())})


@bp.route("/market/api/strategy/save", methods=["POST"])
def api_strategy_save():
    body = request.get_json(silent=True) or {}
    try:
        obj = market_strategy.save_strategy(
            current_user_id(), body.get("name"), body.get("symbol") or "",
            body.get("tf") or "1h", body.get("rules"))
        return jsonify({"ok": True, "strategy": obj})
    except market_strategy.StrategyError as e:
        return jsonify({"ok": False, "error": str(e)}), 400


@bp.route("/market/api/strategy/<strategy_id>", methods=["DELETE"])
def api_strategy_delete(strategy_id):
    try:
        market_strategy.delete_strategy(current_user_id(), strategy_id)
        return jsonify({"ok": True})
    except market_strategy.StrategyError as e:
        return jsonify({"ok": False, "error": str(e)}), 400


@bp.route("/market/api/strategy/<strategy_id>/autotrade", methods=["POST"])
def api_strategy_autotrade(strategy_id):
    """Per-strategy opt-in for the autotrade suggestion watcher — see
    orchestra_market/autotrade.py's strategy-based section. Restricted to
    'long' + crypto strategies (enforced in strategy.set_autotrade)."""
    data = request.get_json(silent=True) or {}
    try:
        strat = market_strategy.set_autotrade(current_user_id(), strategy_id, bool(data.get("enabled")))
        return jsonify({"ok": True, "strategy": strat})
    except market_strategy.StrategyError as e:
        return jsonify({"ok": False, "error": str(e)}), 400


# ───────────────────────── Performance report (real paper trades) ───────
# Distinct from strategy.py's backtest-over-history report: this reports
# on trades the account has ACTUALLY made (spot round-trips + closed
# leveraged positions), not a simulation. Read-only. See
# orchestra_market/performance.py.

@bp.route("/market/api/performance/report")
def api_performance_report():
    try:
        return jsonify({"ok": True, "report": market_performance.build_report(current_user_id())})
    except Exception as e:
        return jsonify({"ok": False, "error": f"internal error: {e}"}), 500


# ───────────────────────── Risk Guard (portfolio + kill switch) ────────
# Looks at the whole paper-trading account at once — see
# orchestra_market/risk.py. The kill switch is enforced by inserting a
# check into the order/leverage-open routes below (search "risk gate"),
# not inside paper.py/leverage.py themselves, to avoid a risk.py <->
# paper.py/leverage.py import cycle.

@bp.route("/market/api/risk/snapshot")
def api_risk_snapshot():
    try:
        return jsonify({"ok": True, "snapshot": market_risk.portfolio_snapshot(current_user_id())})
    except Exception as e:
        return jsonify({"ok": False, "error": f"internal error: {e}"}), 500


@bp.route("/market/api/risk/config", methods=["GET"])
def api_risk_config_get():
    return jsonify({"ok": True, "config": market_risk.get_config(current_user_id())})


@bp.route("/market/api/risk/config", methods=["POST"])
def api_risk_config_set():
    data = request.get_json(force=True, silent=True) or {}
    try:
        cfg = market_risk.set_config(
            current_user_id(), bool(data.get("enabled")),
            data.get("max_daily_loss_pct", market_risk.DEFAULT_MAX_DAILY_LOSS_PCT),
            bool(data.get("close_positions_on_trigger")),
            per_symbol_max_pct=data.get("per_symbol_max_pct"),
            correlation_guard_enabled=bool(data.get("correlation_guard_enabled")))
        return jsonify({"ok": True, "config": cfg})
    except market_risk.RiskError as e:
        return jsonify({"ok": False, "error": str(e)}), 400


@bp.route("/market/api/risk/reset_kill_switch", methods=["POST"])
def api_risk_reset():
    cfg = market_risk.reset_kill_switch(current_user_id())
    return jsonify({"ok": True, "config": cfg})


@bp.route("/market/api/multi_tf")
def api_multi_tf():
    symbol = (request.args.get("symbol") or "BTCUSDT").upper()
    if symbol not in market_data.SYMBOLS:
        return jsonify({"ok": False, "error": "invalid symbol"}), 400
    try:
        result = market_analysis.build_multi_tf(symbol)
        return jsonify({"ok": True, "result": result})
    except Exception as e:
        return jsonify({"ok": False, "error": f"internal error: {e}"}), 500


@bp.route("/market/api/markets")
def api_markets():
    """Feeds the region/market tab row above the symbol tabs."""
    return jsonify({"ok": True, "markets": [
        {"id": m, "label": market_data.MARKET_GROUP_LABELS.get(m, m),
         "symbols": [{"sym": s, "label": market_data.SYMBOL_LABELS.get(s, s)} for s in syms]}
        for m, syms in market_data.MARKET_GROUPS.items()
    ]})


def _direction_for_score(score):
    if score >= market_backtest.BULLISH_ENTER:
        return "bullish"
    if score <= market_backtest.BEARISH_ENTER:
        return "bearish"
    return "neutral"


@bp.route("/market/api/analysis", methods=["POST"])
def api_analysis():
    """On-demand AI narrative over an already-computed snapshot. Stateless:
    doesn't touch chat sessions or history, same isolation as Game Vision's
    AI Jam feature. If a backtest for this symbol/timeframe is already
    cached, its matching regime/direction bucket rides along so the model
    can cite real historical stats instead of just the bare score — never
    triggers a fresh (slow) backtest run itself."""
    body = request.get_json(silent=True) or {}
    symbol = (body.get("symbol") or "BTCUSDT").upper()
    tf = body.get("tf") or "4h"
    try:
        snap = market_analysis.build_snapshot(symbol, tf)
        bt_stats = market_backtest.cached_stats_for(
            symbol, tf, snap["regime"], _direction_for_score(snap["signal_score"]))
        text = market_analysis.get_ai_narrative(snap, _router, backtest_stats=bt_stats)
        return jsonify({"ok": True, "text": text, "snapshot": snap})
    except market_data.DataError as e:
        return jsonify({"ok": False, "error": str(e)}), 502
    except RuntimeError as e:
        return jsonify({"ok": False, "error": str(e)}), 503
    except Exception as e:
        return jsonify({"ok": False, "error": f"internal error: {e}"}), 500


@bp.route("/market/api/backtest/cached")
def api_backtest_cached():
    """Peek-only — never triggers a computation. Dashboard uses this on
    symbol/timeframe switch so browsing around never silently kicks off a
    slow backtest; the user has to explicitly click Run."""
    symbol = (request.args.get("symbol") or "BTCUSDT").upper()
    tf = request.args.get("tf") or "4h"
    result = market_backtest.get_cached_result(symbol, tf)
    return jsonify({"ok": True, "result": result})


@bp.route("/market/api/backtest")
def api_backtest():
    """Runs (or returns the cached result of) the walk-forward backtest
    for this symbol/timeframe. Can take several seconds on a cold cache —
    that's expected, results are cached for an hour after."""
    symbol = (request.args.get("symbol") or "BTCUSDT").upper()
    tf = request.args.get("tf") or "4h"
    force = request.args.get("force") == "1"
    if symbol not in market_data.SYMBOLS:
        return jsonify({"ok": False, "error": "invalid symbol"}), 400
    try:
        result = market_backtest.run_backtest(symbol, tf, force=force)
        return jsonify({"ok": True, "result": result})
    except market_backtest.BacktestError as e:
        return jsonify({"ok": False, "error": str(e)}), 400
    except market_data.DataError as e:
        return jsonify({"ok": False, "error": str(e)}), 502
    except Exception as e:
        return jsonify({"ok": False, "error": f"internal error: {e}"}), 500


@bp.route("/market/api/projection")
def api_projection():
    """A statistical volatility range extending past the last candle —
    NOT a price prediction. See orchestra_market/projection.py for the
    method and orchestra_market/projection.PROJECTION_DISCLAIMER for the
    exact wording shown alongside it in the UI."""
    symbol = (request.args.get("symbol") or "BTCUSDT").upper()
    tf = request.args.get("tf") or "4h"
    if symbol not in market_data.SYMBOLS:
        return jsonify({"ok": False, "error": "invalid symbol"}), 400
    try:
        result = market_projection.compute_projection(symbol, tf)
        return jsonify({"ok": True, "result": result})
    except market_projection.ProjectionError as e:
        return jsonify({"ok": False, "error": str(e)}), 400
    except market_data.DataError as e:
        return jsonify({"ok": False, "error": str(e)}), 502
    except Exception as e:
        return jsonify({"ok": False, "error": f"internal error: {e}"}), 500


@bp.route("/market/api/indicators/available")
def api_indicators_available():
    """Lets the frontend build the "swap into main chart" selector from
    the same list the backend actually supports, instead of duplicating
    it — see orchestra_market/projection.INDICATOR_META."""
    return jsonify({"ok": True, "indicators": [
        {"id": k, "label": v["label"]} for k, v in market_projection.INDICATOR_META.items()
    ]})


@bp.route("/market/api/indicator_series")
def api_indicator_series():
    symbol = (request.args.get("symbol") or "BTCUSDT").upper()
    tf = request.args.get("tf") or "4h"
    indicator = request.args.get("indicator") or "price"
    if symbol not in market_data.SYMBOLS:
        return jsonify({"ok": False, "error": "invalid symbol"}), 400
    try:
        result = market_projection.compute_indicator_series(symbol, tf, indicator)
        return jsonify({"ok": True, "result": result})
    except market_projection.ProjectionError as e:
        return jsonify({"ok": False, "error": str(e)}), 400
    except market_data.DataError as e:
        return jsonify({"ok": False, "error": str(e)}), 502
    except Exception as e:
        return jsonify({"ok": False, "error": f"internal error: {e}"}), 500


@bp.route("/market/api/indicator_projection")
def api_indicator_projection():
    """Same random-walk-with-drift idea as /market/api/projection, but
    generalized to any swappable indicator (each has its own value range
    and volatility, so this is NOT the price model reused blindly — see
    orchestra_market/projection.compute_generic_projection)."""
    symbol = (request.args.get("symbol") or "BTCUSDT").upper()
    tf = request.args.get("tf") or "4h"
    indicator = request.args.get("indicator") or "price"
    if symbol not in market_data.SYMBOLS:
        return jsonify({"ok": False, "error": "invalid symbol"}), 400
    if indicator == "price":
        # identical math/response shape to the dedicated price route —
        # keep them as one implementation (compute_projection) rather
        # than two, so price behavior can never silently drift apart
        try:
            result = market_projection.compute_projection(symbol, tf)
            return jsonify({"ok": True, "result": result})
        except market_projection.ProjectionError as e:
            return jsonify({"ok": False, "error": str(e)}), 400
        except market_data.DataError as e:
            return jsonify({"ok": False, "error": str(e)}), 502
    try:
        result = market_projection.compute_generic_projection(symbol, tf, indicator)
        return jsonify({"ok": True, "result": result})
    except market_projection.ProjectionError as e:
        return jsonify({"ok": False, "error": str(e)}), 400
    except market_data.DataError as e:
        return jsonify({"ok": False, "error": str(e)}), 502
    except Exception as e:
        return jsonify({"ok": False, "error": f"internal error: {e}"}), 500


# ───────────────────────── Paper trading (self-hosted, confirm-gated) ───
# Not Binance Testnet — that required an account Binance won't open for
# users in some countries. This is a fully self-hosted virtual ledger:
# no exchange account, no API key, no geo-restriction possible. Orders
# fill against the same live prices the dashboard already pulls
# server-side. See orchestra_market/paper.py for the full rationale.

@bp.route("/market/api/keys/status")
def api_keys_status():
    return jsonify({"ok": True, "notify": market_notify.status(current_user_id())})


@bp.route("/market/api/account")
def api_account():
    uid = current_user_id()
    acct = market_paper.get_account(uid)
    equity = acct["cash_usdt"]
    priced_holdings = {}
    for asset, qty in acct["holdings"].items():
        # Holdings created by the current code are keyed by the real
        # tradeable symbol (e.g. "AAPL", "BTCUSDT"). Accounts with
        # holdings from before stock symbols existed may still have the
        # OLD label-keyed format (e.g. "BTC") — falls back to the
        # historical "label+USDT" reconstruction for those, and shows an
        # unpriced (but still visible) row rather than erroring if
        # neither lookup resolves to a real symbol.
        if asset in market_data.SYMBOLS:
            symbol = asset
        elif (asset + "USDT") in market_data.SYMBOLS:
            symbol = asset + "USDT"
        else:
            symbol = None
        price = None
        if symbol:
            try:
                price = market_data.get_ticker_24h(symbol)["last_price"]
            except market_data.DataError:
                price = None
        value = round(qty * price, 2) if price else None
        if value:
            equity += value
        label = market_data.SYMBOL_LABELS.get(symbol, asset) if symbol else asset
        priced_holdings[label] = {"qty": qty, "price": price, "value_usdt": value}
    equity = round(equity, 2)
    market_paper.log_equity_point(uid, equity)
    return jsonify({"ok": True, "account": {
        "cash_usdt": acct["cash_usdt"], "holdings": priced_holdings,
        "equity_usdt": equity,
    }})


@bp.route("/market/api/account/equity_history")
def api_account_equity_history():
    return jsonify({"ok": True, "points": market_paper.get_equity_history(current_user_id())})


@bp.route("/market/api/account/reset", methods=["POST"])
def api_account_reset():
    market_paper.reset_account(current_user_id())
    return jsonify({"ok": True})


@bp.route("/market/api/orders")
def api_orders():
    acct = market_paper.get_account(current_user_id())
    return jsonify({"ok": True, "orders": acct["orders"]})


# ───────────────────────── Price alerts ─────────────────────────
# Independent of the signal engine — a plain "tell me when BTC crosses
# $X" one-shot threshold, not a trading action and not scored/regime-
# aware. See orchestra_market/alerts.py.

@bp.route("/market/api/alerts", methods=["GET"])
def api_alerts_list():
    return jsonify({"ok": True, "alerts": market_alerts.list_alerts(current_user_id())})


@bp.route("/market/api/alerts", methods=["POST"])
def api_alerts_create():
    data = request.get_json(force=True, silent=True) or {}
    try:
        alert = market_alerts.create_alert(
            current_user_id(), data.get("symbol"),
            data.get("target_price"), data.get("direction"))
        return jsonify({"ok": True, "alert": alert})
    except market_alerts.AlertError as e:
        return jsonify({"ok": False, "error": str(e)}), 400


@bp.route("/market/api/alerts/<alert_id>", methods=["DELETE"])
def api_alerts_delete(alert_id):
    try:
        market_alerts.delete_alert(current_user_id(), alert_id)
        return jsonify({"ok": True})
    except market_alerts.AlertError as e:
        return jsonify({"ok": False, "error": str(e)}), 400


# ───────────────────────── Semi-automatic trade suggestions ─────────────
# Opt-in, OFF by default. The background watcher only ever creates a
# PENDING suggestion when the signal crosses — it never places an order.
# Only confirm_suggestion() (triggered by the user's own Confirm click
# below) can move virtual money. See orchestra_market/autotrade.py.

@bp.route("/market/api/autotrade/config", methods=["GET"])
def api_autotrade_config_get():
    return jsonify({"ok": True, "config": market_autotrade.get_config(current_user_id())})


@bp.route("/market/api/autotrade/config", methods=["POST"])
def api_autotrade_config_set():
    data = request.get_json(force=True, silent=True) or {}
    try:
        market_autotrade.set_config(
            current_user_id(), bool(data.get("enabled")),
            data.get("order_usdt", market_autotrade.DEFAULT_ORDER_USDT))
        return jsonify({"ok": True, "config": market_autotrade.get_config(current_user_id())})
    except market_autotrade.AutotradeError as e:
        return jsonify({"ok": False, "error": str(e)}), 400


@bp.route("/market/api/autotrade/suggestions", methods=["GET"])
def api_autotrade_suggestions():
    return jsonify({"ok": True, "suggestions": market_autotrade.list_suggestions(current_user_id())})


@bp.route("/market/api/autotrade/suggestions/<sid>/confirm", methods=["POST"])
def api_autotrade_confirm(sid):
    try:
        order = market_autotrade.confirm_suggestion(current_user_id(), sid)
        return jsonify({"ok": True, "order": order})
    except market_autotrade.AutotradeError as e:
        return jsonify({"ok": False, "error": str(e)}), 400


@bp.route("/market/api/autotrade/suggestions/<sid>/reject", methods=["POST"])
def api_autotrade_reject(sid):
    try:
        market_autotrade.reject_suggestion(current_user_id(), sid)
        return jsonify({"ok": True})
    except market_autotrade.AutotradeError as e:
        return jsonify({"ok": False, "error": str(e)}), 400


@bp.route("/market/api/order/preview", methods=["POST"])
def api_order_preview():
    """Creates a short-lived, single-use, server-held order intent — the
    real security boundary, not the frontend's confirm button — and
    checks the virtual balance/holdings up front."""
    body = request.get_json(silent=True) or {}
    symbol = (body.get("symbol") or "").upper()
    side = (body.get("side") or "").upper()
    quote_qty = body.get("quote_qty")
    if symbol not in market_data.SYMBOLS or side not in ("BUY", "SELL"):
        return jsonify({"ok": False, "error": "invalid symbol/side"}), 400
    market_risk.check_and_maybe_halt(current_user_id())
    if market_risk.is_halted(current_user_id()):
        return jsonify({"ok": False, "error": "trading halted — daily loss limit reached, reset required in Risk Guard"}), 400
    try:
        market_risk.check_order_risk(current_user_id(), symbol, side, quote_qty)
    except market_risk.RiskError as e:
        return jsonify({"ok": False, "error": str(e)}), 400
    try:
        intent_id, ttl_s, price, est_base_qty = market_paper.create_intent(
            current_user_id(), symbol, side, quote_qty)
        return jsonify({"ok": True, "preview": {
            "intent_id": intent_id, "expires_in_s": ttl_s,
            "symbol": symbol, "side": side, "quote_qty": float(quote_qty),
            "est_price": price, "est_base_qty": round(est_base_qty, 8),
            "venue": "Paper trading (virtual funds, self-hosted)",
        }})
    except market_paper.PaperError as e:
        return jsonify({"ok": False, "error": str(e)}), 400
    except market_data.DataError as e:
        return jsonify({"ok": False, "error": str(e)}), 502


@bp.route("/market/api/order/place", methods=["POST"])
def api_order_place():
    """Takes ONLY an intent_id — never raw symbol/side/qty from the
    client — so this endpoint can't be used to place an arbitrary order
    even by someone who bypasses the frontend entirely. Still requires
    confirm: true as a second, explicit gate. Fills at the live price at
    the moment of confirm, not the (possibly stale) preview-time price."""
    body = request.get_json(silent=True) or {}
    intent_id = body.get("intent_id")
    confirm = bool(body.get("confirm"))
    if not intent_id:
        return jsonify({"ok": False, "error": "missing intent_id — preview an order first"}), 400
    if not confirm:
        return jsonify({"ok": False, "error": "order not confirmed"}), 400
    try:
        result = market_paper.place_order(current_user_id(), intent_id, confirm=True)
        return jsonify({"ok": True, "order": result})
    except market_paper.PaperError as e:
        return jsonify({"ok": False, "error": str(e)}), 400
    except market_data.DataError as e:
        return jsonify({"ok": False, "error": str(e)}), 502


# ───────────────────────── Leveraged paper trading ─────────────────────
# Binance-Futures-style isolated margin, up to 100x, WITH real liquidation
# — explicitly requested (not a cosmetic multiplier). Shares the same
# cash_usdt ledger as spot paper trading above; see orchestra_market/
# leverage.py for the liquidation-price math and the isolated-margin
# payout floor (a position can never cost more than its own margin).

@bp.route("/market/api/leverage/positions", methods=["GET"])
def api_leverage_positions():
    include_closed = request.args.get("include_closed") == "1"
    return jsonify({"ok": True, "positions": market_leverage.list_positions(
        current_user_id(), include_closed=include_closed)})


@bp.route("/market/api/leverage/open", methods=["POST"])
def api_leverage_open():
    body = request.get_json(silent=True) or {}
    market_risk.check_and_maybe_halt(current_user_id())
    if market_risk.is_halted(current_user_id()):
        return jsonify({"ok": False, "error": "trading halted — daily loss limit reached, reset required in Risk Guard"}), 400
    try:
        _lev = float(body.get("leverage") or 0)
        _mgn = float(body.get("margin_usdt") or 0)
        market_risk.check_order_risk(
            current_user_id(), (body.get("symbol") or "").upper(),
            body.get("side") or "LONG", _lev * _mgn)
    except market_risk.RiskError as e:
        return jsonify({"ok": False, "error": str(e)}), 400
    except (TypeError, ValueError):
        pass  # let open_position()'s own validation surface the real error below
    try:
        pos = market_leverage.open_position(
            current_user_id(),
            body.get("symbol"), body.get("side"),
            body.get("leverage"), body.get("margin_usdt"),
            stop_loss=body.get("stop_loss"), take_profit=body.get("take_profit"),
        )
        return jsonify({"ok": True, "position": pos})
    except market_leverage.LeverageError as e:
        return jsonify({"ok": False, "error": str(e)}), 400
    except market_data.DataError as e:
        return jsonify({"ok": False, "error": str(e)}), 502


@bp.route("/market/api/leverage/positions/<position_id>/close", methods=["POST"])
def api_leverage_close(position_id):
    try:
        pos = market_leverage.close_position(current_user_id(), position_id)
        return jsonify({"ok": True, "position": pos})
    except market_leverage.LeverageError as e:
        return jsonify({"ok": False, "error": str(e)}), 400
    except market_data.DataError as e:
        return jsonify({"ok": False, "error": str(e)}), 502


@bp.route("/market/api/leverage/liquidation_price", methods=["GET"])
def api_leverage_liquidation_price():
    """Live preview while the user drags the leverage slider — no
    position is created here, just the math."""
    try:
        entry_price = float(request.args.get("entry_price"))
        leverage = int(request.args.get("leverage"))
        side = (request.args.get("side") or "LONG").upper()
        if side not in ("LONG", "SHORT"):
            raise ValueError("bad side")
        if not (market_leverage.MIN_LEVERAGE <= leverage <= market_leverage.MAX_LEVERAGE):
            raise ValueError("bad leverage")
    except (TypeError, ValueError):
        return jsonify({"ok": False, "error": "invalid entry_price/leverage/side"}), 400
    liq = market_leverage.liquidation_price(entry_price, leverage, side)
    return jsonify({"ok": True, "liquidation_price": round(liq, 8),
                     "maintenance_margin_rate": market_leverage.MAINTENANCE_MARGIN_RATE})


# ───────────────────────── WhatsApp notifications ────────────────────────

@bp.route("/market/api/notify/config", methods=["POST"])
def api_notify_config():
    body = request.get_json(silent=True) or {}
    try:
        market_notify.save_config(
            current_user_id(),
            body.get("account_sid"), body.get("auth_token"),
            body.get("from_number"), body.get("to_number"),
            body.get("enabled", True),
        )
        return jsonify({"ok": True})
    except market_notify.NotifyError as e:
        return jsonify({"ok": False, "error": str(e)}), 400


@bp.route("/market/api/notify/config", methods=["DELETE"])
def api_notify_config_clear():
    market_notify.clear_config(current_user_id())
    return jsonify({"ok": True})


@bp.route("/market/api/notify/test", methods=["POST"])
def api_notify_test():
    try:
        market_notify.send_test_message(current_user_id())
        return jsonify({"ok": True})
    except market_notify.NotifyError as e:
        return jsonify({"ok": False, "error": str(e)}), 400


# ───────────────────────── Conversational analyst ────────────────────────

@bp.route("/market/api/chat", methods=["POST"])
def api_chat():
    body = request.get_json(silent=True) or {}
    symbol = (body.get("symbol") or "BTCUSDT").upper()
    tf = body.get("tf") or "4h"
    message = body.get("message") or ""
    history = body.get("history") or []
    try:
        snap = market_analysis.build_snapshot(symbol, tf)
        bt_stats = market_backtest.cached_stats_for(
            symbol, tf, snap["regime"], _direction_for_score(snap["signal_score"]))
        if bt_stats:
            snap = dict(snap, historical_backtest=bt_stats)
        text = market_agent.chat(snap, history, message, _router)
        return jsonify({"ok": True, "text": text})
    except market_data.DataError as e:
        return jsonify({"ok": False, "error": str(e)}), 502
    except (RuntimeError, ValueError) as e:
        return jsonify({"ok": False, "error": str(e)}), 400
    except Exception as e:
        return jsonify({"ok": False, "error": f"internal error: {e}"}), 500


# ───────────────────────── Page ─────────────────────────

@bp.route("/market")
def page():
    return Response(PAGE, mimetype="text/html")


def mount_market(app, router=None):
    global _router
    _router = router
    app.register_blueprint(bp)
    try:
        market_notify.start_watcher(market_analysis.build_snapshot, market_data.SYMBOLS)
    except Exception as _e:
        print("market notify watcher skipped:", _e)
    try:
        market_alerts.start_watcher()
    except Exception as _e:
        print("market alerts watcher skipped:", _e)
    try:
        market_autotrade.start_watcher(market_analysis.build_snapshot, market_data.SYMBOLS)
    except Exception as _e:
        print("market autotrade watcher skipped:", _e)
    try:
        market_autotrade.start_strategy_watcher(market_analysis.build_snapshot)
    except Exception as _e:
        print("market autotrade strategy watcher skipped:", _e)
    try:
        market_leverage.start_watcher()
    except Exception as _e:
        print("market leverage watcher skipped:", _e)
    try:
        market_ob_history.start_watcher()
    except Exception as _e:
        print("market ob_history watcher skipped:", _e)


PAGE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Market Intelligence — mycs.app</title>
<script src="https://unpkg.com/lightweight-charts@4.1.3/dist/lightweight-charts.standalone.production.js"></script>
<style>
  :root{
    --bg:#0a0d14; --panel:#10141f; --panel2:#141a29; --line:#232a3d;
    --txt:#e8ecf6; --sub:#8b93ab; --up:#4fd1a5; --down:#ff6b6b;
    --accent:#7b8cff; --gold:#ffd666; --warn:#ffb454;
  }
  *{box-sizing:border-box}
  body{margin:0;background:var(--bg);color:var(--txt);font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Inter,Roboto,sans-serif;}
  a{color:inherit}
  .wrap{max-width:1400px;margin:0 auto;padding:16px}
  header.top{display:flex;align-items:center;gap:14px;padding:10px 4px 18px}
  header.top h1{font-size:18px;margin:0;font-weight:700;letter-spacing:.2px}
  header.top .tag{color:var(--sub);font-size:12px}
  .backlink{margin-left:auto;color:var(--sub);text-decoration:none;font-size:13px;border:1px solid var(--line);padding:6px 12px;border-radius:8px}
  .backlink:hover{color:var(--txt);border-color:var(--accent)}

  .markettabs{display:flex;gap:8px;margin-bottom:10px}
  .markettab{background:transparent;border:1px solid var(--line);color:var(--sub);padding:6px 14px;border-radius:8px;font-size:12px;cursor:pointer;font-weight:600}
  .markettab.active{color:var(--txt);border-color:var(--accent);background:rgba(123,140,255,.12)}
  .symtabs{display:flex;gap:8px;margin-bottom:14px}
  .symtab{background:var(--panel);border:1px solid var(--line);color:var(--sub);padding:9px 18px;border-radius:10px;font-weight:700;cursor:pointer;font-size:14px}
  .symtab.active{color:var(--txt);border-color:var(--accent);background:linear-gradient(180deg,rgba(123,140,255,.15),rgba(123,140,255,.03))}

  .grid{display:grid;grid-template-columns:1fr 340px;gap:14px}
  @media (max-width:980px){.grid{grid-template-columns:1fr}}

  .panel{background:var(--panel);border:1px solid var(--line);border-radius:14px;padding:14px}
  .chartcard .head{display:flex;align-items:baseline;gap:12px;margin-bottom:8px;flex-wrap:wrap}
  .chartcard .head .px{font-size:26px;font-weight:800}
  .chartcard .head .chg{font-size:14px;font-weight:700}
  .chg.pos{color:var(--up)} .chg.neg{color:var(--down)}
  .tfrow{display:flex;gap:6px;margin-left:auto}
  .tfbtn{background:transparent;border:1px solid var(--line);color:var(--sub);padding:6px 11px;border-radius:8px;font-size:12px;cursor:pointer;font-weight:600}
  .tfbtn.active{color:var(--txt);border-color:var(--accent);background:rgba(123,140,255,.12)}
  #chartHost{width:100%;height:420px;margin-top:6px}
  #volHost{width:100%;height:90px}
  #rsiHost{width:100%;height:90px}
  #macdHost{width:100%;height:110px}

  .statgrid{display:grid;grid-template-columns:repeat(3,1fr);gap:10px;margin-top:14px}
  .stat{background:var(--panel2);border:1px solid var(--line);border-radius:10px;padding:10px 12px}
  .stat .k{color:var(--sub);font-size:11px;text-transform:uppercase;letter-spacing:.4px}
  .stat .v{font-size:15px;font-weight:700;margin-top:3px}
  .v.up{color:var(--up)} .v.down{color:var(--down)} .v.neutral{color:var(--warn)}

  .side .sechead{color:var(--sub);font-size:11px;text-transform:uppercase;letter-spacing:.6px;margin:14px 0 8px}
  .side .sechead:first-child{margin-top:0}
  .regimebadge{display:inline-block;padding:6px 12px;border-radius:20px;font-weight:700;font-size:13px;border:1px solid var(--line)}
  .regimebadge.trend{color:var(--up);border-color:var(--up)}
  .regimebadge.range{color:var(--warn);border-color:var(--warn)}
  .regimebadge.high_volatility{color:var(--down);border-color:var(--down)}
  .regimebadge.breakout{color:var(--up);border-color:var(--up)}
  .regimebadge.breakdown{color:var(--down);border-color:var(--down)}

  .levelrow{display:flex;justify-content:space-between;font-size:13px;padding:5px 0;border-bottom:1px dashed var(--line)}
  .levelrow:last-child{border-bottom:none}
  .levelrow .k{color:var(--sub)}
  .levelrow .v{font-weight:700}

  .siglist{list-style:none;margin:0;padding:0;font-size:13px}
  .siglist li{display:flex;gap:8px;align-items:flex-start;padding:5px 0}
  .siglist .dot{flex:0 0 auto;width:8px;height:8px;border-radius:50%;margin-top:5px}
  .dot.pos{background:var(--up)} .dot.neg{background:var(--down)} .dot.neu{background:var(--warn)}

  .aiview{font-size:13.5px;line-height:1.55;color:#cfd5ea;min-height:48px}
  .aiview.loading{color:var(--sub);font-style:italic}
  .aiview p{margin:0 0 10px 0}
  .aiview p:last-child{margin-bottom:0}
  .aiview .aihead{display:block;color:var(--txt);font-size:13px;margin:12px 0 4px 0}
  .aiview .aihead:first-child{margin-top:0}
  .aiview ul{margin:0 0 10px 18px;padding:0}
  .aiview li{margin-bottom:4px}
  .refreshai{margin-top:10px;background:rgba(123,140,255,.14);border:1px solid var(--accent);color:var(--txt);padding:7px 14px;border-radius:8px;font-size:12px;font-weight:700;cursor:pointer}
  .refreshai:disabled{opacity:.5;cursor:default}

  .sub2{color:var(--sub);font-size:11.5px;line-height:1.5;margin:4px 0 10px}

  .alertbanner{border-radius:10px;padding:10px 12px;font-size:12.5px;margin-bottom:10px;border:1px solid}
  .alertbanner.bullish{border-color:var(--up);background:rgba(79,209,165,.08);color:var(--up)}
  .alertbanner.bearish{border-color:var(--down);background:rgba(255,107,107,.08);color:var(--down)}

  .acctbox{background:var(--panel2);border:1px solid var(--line);border-radius:10px;padding:10px 12px;font-size:12.5px;margin-bottom:10px}
  .acctbox .balrow{display:flex;justify-content:space-between;padding:3px 0}
  .acctbox .balrow .k{color:var(--sub)}

  .traderow{display:flex;gap:6px;margin-bottom:10px}
  .traderow input{width:90px;background:var(--panel2);border:1px solid var(--line);border-radius:8px;color:var(--txt);padding:8px 10px;font-size:13px}
  .tradebtn{flex:1;border:none;border-radius:8px;font-weight:700;font-size:13px;cursor:pointer;padding:8px 0}
  .tradebtn.buy{background:rgba(79,209,165,.18);color:var(--up)}
  .tradebtn.sell{background:rgba(255,107,107,.18);color:var(--down)}

  .orderrow{display:flex;justify-content:space-between;align-items:center;font-size:12px;padding:5px 0;border-bottom:1px dashed var(--line)}
  .orderrow button{background:none;border:1px solid var(--line);color:var(--sub);border-radius:6px;padding:2px 8px;cursor:pointer;font-size:11px}

  .modalbg{display:none;position:fixed;inset:0;background:rgba(4,6,12,.7);z-index:50;align-items:center;justify-content:center}
  .modalbg.open{display:flex}
  .modal{background:var(--panel);border:1px solid var(--line);border-radius:14px;padding:18px;width:360px;max-width:92vw;max-height:86vh;overflow:auto}
  .modalhead{display:flex;justify-content:space-between;align-items:center;margin-bottom:6px}
  .xbtn{background:none;border:none;color:var(--sub);font-size:20px;cursor:pointer;line-height:1}
  .modal input{width:100%;background:var(--panel2);border:1px solid var(--line);border-radius:8px;color:var(--txt);padding:9px 10px;font-size:13px;margin-bottom:8px}
  .modalrow{display:flex;gap:8px;align-items:center;margin-top:4px;flex-wrap:wrap}
  .savebtn{background:rgba(123,140,255,.18);border:1px solid var(--accent);color:var(--txt);padding:7px 14px;border-radius:8px;font-size:12px;font-weight:700;cursor:pointer}
  .clearbtn{background:transparent;border:1px solid var(--line);color:var(--sub);padding:7px 14px;border-radius:8px;font-size:12px;cursor:pointer}
  .keystatus{font-size:11.5px;color:var(--sub)}

  .chatfab{position:fixed;right:20px;bottom:20px;width:52px;height:52px;border-radius:50%;background:var(--accent);border:none;font-size:22px;cursor:pointer;z-index:40;box-shadow:0 6px 20px rgba(0,0,0,.4)}
  .chatpanel{display:none;position:fixed;right:20px;bottom:84px;width:340px;max-width:90vw;height:440px;background:var(--panel);border:1px solid var(--line);border-radius:14px;z-index:41;flex-direction:column;overflow:hidden;box-shadow:0 12px 40px rgba(0,0,0,.5)}
  .chatpanel.open{display:flex}
  .chathead{display:flex;justify-content:space-between;align-items:center;padding:10px 12px;border-bottom:1px solid var(--line)}
  .chatlog{flex:1;overflow-y:auto;padding:10px 12px;font-size:13px;display:flex;flex-direction:column;gap:8px}
  .chatmsg{max-width:88%;padding:8px 10px;border-radius:10px;line-height:1.45}
  .chatmsg.user{align-self:flex-end;background:rgba(123,140,255,.18)}
  .chatmsg.assistant{align-self:flex-start;background:var(--panel2)}
  .chatinputrow{display:flex;gap:6px;padding:10px;border-top:1px solid var(--line)}
  .chatinputrow input{flex:1;background:var(--panel2);border:1px solid var(--line);border-radius:8px;color:var(--txt);padding:8px 10px;font-size:13px}
  .chatinputrow button{background:var(--accent);border:none;color:#0a0d14;font-weight:700;border-radius:8px;padding:8px 14px;cursor:pointer;font-size:12px}

  .comparecard{margin-top:14px}
  table.cmp{width:100%;border-collapse:collapse;font-size:13px}
  table.cmp th{text-align:left;color:var(--sub);font-weight:600;font-size:11px;text-transform:uppercase;padding:6px 8px;border-bottom:1px solid var(--line)}
  table.cmp td{padding:8px;border-bottom:1px solid var(--line)}
  table.cmp tr:last-child td{border-bottom:none}
  .scorepill{display:inline-block;padding:2px 9px;border-radius:12px;font-weight:700;font-size:12px}
  .err{color:var(--down);font-size:13px;padding:10px 0}
</style>
</head>
<body>
<div class="wrap">
  <header class="top">
    <h1>Market Intelligence</h1>
    <span class="tag">real-time technical read on BTC / ETH / SOL — not financial advice</span>
    <button class="backlink" id="settingsBtn" style="cursor:pointer">&#9881; Settings</button>
    <a class="backlink" href="/">&larr; Back to chat</a>
  </header>

  <div class="markettabs" id="markettabs"></div>
  <div class="symtabs" id="symtabs"></div>

  <div class="grid">
    <div class="panel chartcard">
      <div class="head">
        <div class="px" id="pxVal">—</div>
        <div class="chg" id="pxChg">—</div>
        <div class="tfrow" id="tfrow"></div>
      </div>
      <div class="sub2" style="margin:2px 0 6px">Main chart:
        <select id="mainChartSelect" style="background:var(--panel);color:var(--txt);border:1px solid var(--line);border-radius:8px;padding:2px 8px;margin-left:4px"></select>
        <span id="mainChartHint"></span>
      </div>
      <div id="chartHost"></div>
      <div id="volHost"></div>
      <div class="sub2" style="margin-top:8px">RSI (14)</div>
      <div id="rsiHost"></div>
      <div class="sub2" style="margin-top:8px">MACD (12,26,9)</div>
      <div id="macdHost"></div>
      <div class="sub2" id="projDisclaimer" style="display:none"></div>

      <div class="statgrid" id="statgrid"></div>
    </div>

    <div class="panel side">
      <div class="sechead">Market Regime</div>
      <div id="regimeBox">—</div>

      <div class="sechead">Key Levels</div>
      <div id="levelsBox"></div>

      <div class="sechead">Signals</div>
      <ul class="siglist" id="sigList"></ul>

      <div class="sechead">Multi-Timeframe Matrix</div>
      <div class="sub2">One symbol across all 5 timeframes at once — catches the "bullish on 4h, actually ranging on 1h" trap.</div>
      <div id="multiTfAlignment" class="sub2" style="margin:6px 0"></div>
      <table class="cmp" id="multiTfTable"></table>

      <div class="sechead">Price Alerts</div>
      <div class="traderow">
        <input type="number" id="alertPriceInput" placeholder="Target price ($)" min="0" step="any">
        <select id="alertDirInput" style="background:var(--panel);color:var(--txt);border:1px solid var(--line);border-radius:8px;padding:0 8px">
          <option value="above">Above</option>
          <option value="below">Below</option>
        </select>
        <button class="tradebtn buy" id="addAlertBtn">Set</button>
      </div>
      <div id="alertsListBox"></div>

      <div class="sechead">AI View</div>
      <div class="aiview" id="aiView">Click "Refresh AI" for a read on this chart.</div>
      <button class="refreshai" id="refreshAiBtn">Refresh AI</button>

      <div class="sechead">Backtest — historical, not predictive</div>
      <div id="backtestBox" class="sub2">Not run yet for this symbol/timeframe.</div>
      <div id="suggestedThresholds"></div>
      <button class="refreshai" id="runBacktestBtn">Run backtest</button>

      <div class="sechead">Suggested Trades (semi-automatic — confirm required)</div>
      <div class="sub2">Off by default. When enabled in Settings, a suggestion appears here whenever a symbol crosses into strong bullish/bearish territory — nothing executes until you click Confirm.</div>
      <div id="suggestionsBox"></div>

      <div class="sechead">Paper Trading (virtual funds)</div>
      <div id="alertBanner"></div>
      <div id="acctBox" class="acctbox"></div>
      <svg id="equitySpark" viewBox="0 0 300 60" style="width:100%;height:60px;margin:6px 0;display:none"></svg>
      <div class="traderow">
        <input type="number" id="qtyInput" placeholder="USDT amount" min="1" step="1">
        <button class="tradebtn buy" id="buyBtn">Buy</button>
        <button class="tradebtn sell" id="sellBtn">Sell</button>
      </div>
      <button class="clearbtn" id="resetAcctBtn" style="width:100%;margin-bottom:8px">Reset to $10,000</button>
      <div id="ordersBox"></div>

      <div id="leveragePanel">
        <div class="sechead">Leveraged Positions (up to 100x, isolated margin)</div>
        <div class="sub2">Crypto-only — same virtual balance as Paper Trading above. Real liquidation mechanics — a position can be force-closed if price moves against it, losing up to (but never more than) its own margin.</div>
        <div class="traderow">
          <input type="number" id="levMarginInput" placeholder="Margin USDT" min="5" step="1">
          <input type="number" id="levLeverageInput" placeholder="Leverage" min="1" max="100" step="1" value="10" style="max-width:90px">
          <span class="sub2" id="levXLabel">10x</span>
        </div>
        <input type="range" id="levLeverageSlider" min="1" max="100" step="1" value="10" style="width:100%">
        <div class="traderow">
          <input type="number" id="levSlInput" placeholder="Stop-loss $ (optional)" min="0" step="any">
          <input type="number" id="levTpInput" placeholder="Take-profit $ (optional)" min="0" step="any">
        </div>
        <div class="sub2" id="levLiqPreview">—</div>
        <div class="traderow">
          <button class="tradebtn buy" id="levLongBtn">Open LONG</button>
          <button class="tradebtn sell" id="levShortBtn">Open SHORT</button>
        </div>
        <div id="levPositionsBox"></div>
      </div>
      <div class="sub2" id="leveragePanelHidden" style="display:none">Leveraged trading is crypto-only — switch to the Crypto tab above to use it.</div>

      <div class="sechead">Strategy Lab</div>
      <div class="sub2">Build a no-code rule strategy, backtest it walk-forward with a chronological train/validation/test split (never random), and save it.</div>
      <button class="refreshai" id="openStrategyLabBtn">Open Strategy Lab</button>

      <div class="sechead">Risk Guard</div>
      <div class="sub2">Whole-account view: exposure, concentration, correlated bets, and an optional daily-loss kill switch. Not part of any symbol's score.</div>
      <div id="riskBox" class="sub2">Loading…</div>
      <label style="display:flex;align-items:center;gap:8px;margin:8px 0;font-size:13px">
        <input type="checkbox" id="riskEnabled" style="width:auto"> Enable kill switch
      </label>
      <div class="traderow">
        <input type="number" id="riskMaxLossPct" placeholder="Max daily loss %" min="0.1" step="0.1">
        <label style="display:flex;align-items:center;gap:6px;font-size:12.5px;white-space:nowrap">
          <input type="checkbox" id="riskAutoClose" style="width:auto"> auto-close on trip
        </label>
      </div>
      <div class="sub2" style="margin-top:6px">Per-order guardrails — block a single new order without halting the whole account.</div>
      <div class="traderow">
        <input type="number" id="riskPerSymbolMaxPct" placeholder="Max % per symbol (blank = off)" min="1" max="100" step="1">
        <label style="display:flex;align-items:center;gap:6px;font-size:12.5px;white-space:nowrap">
          <input type="checkbox" id="riskCorrelationGuard" style="width:auto"> correlation guard
        </label>
      </div>
      <div class="modalrow">
        <button class="savebtn" id="saveRiskConfigBtn">Save</button>
        <button class="clearbtn" id="resetKillSwitchBtn">Reset kill switch</button>
      </div>

      <div class="sechead">Performance</div>
      <div class="sub2">Real (paper) trades only — spot round-trips + closed leveraged positions, not a backtest.</div>
      <div id="perfBox" class="sub2">Loading…</div>
    </div>
  </div>

  <div class="panel comparecard">
    <div class="sechead" style="margin:0 0 10px">Compare</div>
    <table class="cmp">
      <thead><tr><th></th><th>Trend</th><th>RSI</th><th>Momentum</th><th>Score</th></tr></thead>
      <tbody id="cmpBody"></tbody>
    </table>
    <div class="sechead" style="margin:14px 0 6px">Correlation (returns, rolling window)</div>
    <div class="sub2" style="margin-bottom:6px">Context only — not part of any symbol's score.</div>
    <table class="cmp" id="corrTable"></table>
  </div>
</div>

<!-- ── Settings modal ── -->
<div class="modalbg" id="settingsModal">
  <div class="modal">
    <div class="modalhead">
      <b>Settings</b>
      <button class="xbtn" id="closeSettings">&times;</button>
    </div>
    <div class="sechead">Paper trading</div>
    <div class="sub2">Self-hosted virtual account — no exchange sign-up, no API key, works regardless of where you're connecting from. Starts at $10,000 virtual USDT; use the Reset button on the dashboard any time to start over.</div>

    <div class="sechead">WhatsApp alerts (Twilio)</div>
    <div class="sub2">Uses your own Twilio account. Sends a message when a symbol's signal crosses into strong bullish/bearish territory, or flips into breakout/breakdown — checked roughly every 90s in the background, max one alert per symbol/direction per 30 minutes.</div>
    <input type="text" id="twSid" placeholder="Twilio Account SID">
    <input type="password" id="twToken" placeholder="Twilio Auth Token">
    <input type="text" id="twFrom" placeholder="From WhatsApp number, e.g. +14155238886">
    <input type="text" id="twTo" placeholder="Your WhatsApp number, e.g. +989123456789">
    <div class="modalrow">
      <button class="savebtn" id="saveNotify">Save</button>
      <button class="clearbtn" id="clearNotify">Remove</button>
      <button class="clearbtn" id="testNotify">Send test</button>
    </div>
    <span class="keystatus" id="notifyStatus"></span>

    <div class="sechead">Semi-automatic trade suggestions</div>
    <div class="sub2">Off by default. When on, the background watcher (same crossing-detection as WhatsApp alerts above) creates a pending suggestion — it never places an order on its own. You confirm or reject each one from the dashboard. Max 5 pending at once, each expires after 30 minutes unconfirmed.</div>
    <label style="display:flex;align-items:center;gap:8px;margin:8px 0;font-size:13px">
      <input type="checkbox" id="autotradeEnabled" style="width:auto">
      Enable trade suggestions
    </label>
    <input type="number" id="autotradeOrderUsdt" placeholder="Suggested order size (USDT)" min="1" step="1">
    <div class="modalrow">
      <button class="savebtn" id="saveAutotrade">Save</button>
    </div>
    <span class="keystatus" id="autotradeStatus"></span>
  </div>
</div>

<!-- ── Order confirm modal ── -->
<div class="modalbg" id="orderModal">
  <div class="modal">
    <div class="modalhead"><b>Confirm order</b><button class="xbtn" id="closeOrder">&times;</button></div>
    <div id="orderPreviewBox" class="sub2"></div>
    <div class="modalrow">
      <button class="savebtn" id="confirmOrderBtn">Confirm — place order</button>
      <button class="clearbtn" id="cancelOrderBtn">Cancel</button>
    </div>
  </div>
</div>

<!-- ── Strategy Lab modal ── -->
<div class="modalbg" id="strategyModal">
  <div class="modal" style="max-width:720px;width:94vw">
    <div class="modalhead"><b>Strategy Lab</b><button class="xbtn" id="closeStrategyModal">&times;</button></div>
    <div class="sub2">Closed set of comparators and fields only — never arbitrary code. Backtest walks forward one closed bar at a time (no look-ahead) and splits history chronologically 60/20/20 into train/validation/test.</div>

    <div class="sechead" style="margin-top:10px">Saved strategies</div>
    <div id="strategyListBox" class="sub2">None saved yet.</div>

    <div class="sechead">Builder</div>
    <div class="traderow">
      <input type="text" id="stratName" placeholder="Strategy name">
      <select id="stratSide" style="background:var(--panel);color:var(--txt);border:1px solid var(--line);border-radius:8px;padding:0 8px">
        <option value="long">Long</option>
        <option value="short">Short</option>
      </select>
    </div>
    <div class="traderow">
      <input type="text" id="stratSymbol" placeholder="Symbol e.g. BTCUSDT">
      <select id="stratTf" style="background:var(--panel);color:var(--txt);border:1px solid var(--line);border-radius:8px;padding:0 8px">
        <option>5m</option><option>15m</option><option selected>1h</option><option>4h</option><option>1d</option>
      </select>
      <input type="number" id="stratLookback" placeholder="Lookback days" min="10" step="1" value="90" style="max-width:120px">
    </div>

    <div class="sub2" style="margin-top:8px">Entry conditions (<select id="stratEntryMode" style="background:var(--panel);color:var(--txt);border:1px solid var(--line);border-radius:6px"><option value="all">ALL must be true</option><option value="any">ANY may be true</option></select>)</div>
    <div id="stratEntryRows"></div>
    <button class="clearbtn" id="addEntryRowBtn" style="width:auto">+ Add condition</button>

    <div class="sub2" style="margin-top:10px">Exit</div>
    <div class="traderow">
      <input type="number" id="stratSlPct" placeholder="Stop-loss %" min="0.1" step="0.1">
      <input type="number" id="stratTpPct" placeholder="Take-profit %" min="0.1" step="0.1">
      <input type="number" id="stratTrailPct" placeholder="Trailing %" min="0.1" step="0.1">
      <input type="number" id="stratMaxHold" placeholder="Max hold bars" min="1" step="1">
    </div>

    <div class="modalrow">
      <button class="savebtn" id="runStrategyBacktestBtn">Run backtest</button>
      <button class="clearbtn" id="saveStrategyBtn">Save strategy</button>
    </div>
    <div id="strategyResultBox"></div>
  </div>
</div>

<!-- ── Chat widget ── -->
<button class="chatfab" id="chatFab">&#128172;</button>
<div class="chatpanel" id="chatPanel">
  <div class="chathead"><b>Market Analyst</b><button class="xbtn" id="closeChat">&times;</button></div>
  <div class="chatlog" id="chatLog"></div>
  <div class="chatinputrow">
    <input type="text" id="chatInput" placeholder="Ask about this chart…">
    <button id="chatSendBtn">Send</button>
  </div>
</div>

<script>
let SYMBOLS = [
  {sym:"BTCUSDT", label:"BTC"},
  {sym:"ETHUSDT", label:"ETH"},
  {sym:"SOLUSDT", label:"SOL"},
];
const TFS = ["5m","15m","1h","4h","1d"];

let allMarkets = [];
let symbolLabelMap = {};

let state = { symbol: "BTCUSDT", tf: "4h", mainIndicator: "price", market: "crypto" };
let chart, candleSeries, ema20Series, ema50Series, ema200Series, vwapSeries;
let projUpperSeries, projCenterSeries, projLowerSeries;
let volChart, volSeries;
let bbUpperSeries, bbMidSeries, bbLowerSeries;
let rsiChart, rsiSeries;
let macdChart, macdLineSeries, macdSignalSeries, macdHistSeries;
let indicatorMainSeries;
let lastCandles = [];
let mainIndicators = [];
let aiCache = {}; // key -> text, invalidated on symbol/tf change

function $(id){ return document.getElementById(id); }

function mdLite(text){
  // Minimal, safe markdown-ish renderer for the AI narrative only (our
  // own trusted LLM output, never user input): escapes HTML first, then
  // handles headers, **bold**, *italic*, "- " bullet lists, and blank-
  // line paragraphs. Not a full markdown parser — just enough so the
  // AI's own formatting (headers/bold it likes to use) actually renders
  // instead of showing literal ** and # characters.
  if (!text) return "";
  let html = String(text)
    .replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
  // only treat a "# " line as a real header if it's short — the model
  // sometimes writes "# Title **Label:** a whole paragraph..." on one
  // line with no break, and that should NOT get swallowed into one big
  // heading-styled block. Longer "#" lines just get the hashes stripped.
  html = html.replace(/^#{1,6}\s+(.{1,60})$/gm, "<strong class=\"aihead\">$1</strong>");
  html = html.replace(/^#{1,6}\s+/gm, "");
  html = html.replace(/\*\*(.+?)\*\*/g, "<strong>$1</strong>");
  html = html.replace(/(?<!\*)\*([^*\n]+?)\*(?!\*)/g, "<em>$1</em>");
  html = html.replace(/^(?:- |\* )(.*)$/gm, "<li>$1</li>");
  html = html.replace(/(<li>[\s\S]*?<\/li>\n?)+/g, m => "<ul>" + m.trim() + "</ul>");
  html = html.split(/\n{2,}/).map(block => {
    block = block.trim();
    if (!block) return "";
    if (block.startsWith("<ul>") || block.startsWith("<strong class=\"aihead\">")) return block;
    return "<p>" + block.replace(/\n/g, "<br>") + "</p>";
  }).join("");
  return html;
}

function fmtPrice(p){
  if (p == null) return "—";
  if (p >= 1000) return p.toLocaleString(undefined,{maximumFractionDigits:2});
  if (p >= 1) return p.toFixed(2);
  return p.toFixed(6);
}

async function loadMarkets(){
  try {
    const j = await fetchJSON("/market/api/markets");
    allMarkets = j.markets || [];
    allMarkets.forEach(m => m.symbols.forEach(s => { symbolLabelMap[s.sym] = s.label; }));
    const current = allMarkets.find(m => m.id === state.market);
    if (current) SYMBOLS = current.symbols;
    buildMarketTabs();
    toggleCryptoOnlyPanels();
  } catch (e) {
    allMarkets = [];
  }
}

function buildMarketTabs(){
  const host = $("markettabs");
  if (!allMarkets.length) { host.innerHTML = ""; return; }
  host.innerHTML = "";
  allMarkets.forEach(m => {
    const b = document.createElement("button");
    b.className = "markettab" + (m.id === state.market ? " active" : "");
    b.textContent = m.label;
    b.onclick = () => switchMarket(m.id);
    host.appendChild(b);
  });
}

function switchMarket(marketId){
  const m = allMarkets.find(x => x.id === marketId);
  if (!m || !m.symbols.length) return;
  state.market = marketId;
  SYMBOLS = m.symbols;
  state.symbol = m.symbols[0].sym;
  buildMarketTabs();
  toggleCryptoOnlyPanels();
  onSelectionChanged();
}

function toggleCryptoOnlyPanels(){
  const isCrypto = state.market === "crypto";
  $("leveragePanel").style.display = isCrypto ? "" : "none";
  $("leveragePanelHidden").style.display = isCrypto ? "none" : "block";
}

function buildTabs(){
  const host = $("symtabs");
  host.innerHTML = "";
  SYMBOLS.forEach(s => {
    const b = document.createElement("button");
    b.className = "symtab" + (s.sym === state.symbol ? " active" : "");
    b.textContent = s.label + "/USDT";
    b.onclick = () => { state.symbol = s.sym; onSelectionChanged(); };
    host.appendChild(b);
  });
}

function buildTfRow(){
  const host = $("tfrow");
  host.innerHTML = "";
  TFS.forEach(tf => {
    const b = document.createElement("button");
    b.className = "tfbtn" + (tf === state.tf ? " active" : "");
    b.textContent = tf.toUpperCase();
    b.onclick = () => { state.tf = tf; onSelectionChanged(); };
    host.appendChild(b);
  });
}

async function loadMainIndicatorList(){
  try {
    const j = await fetchJSON("/market/api/indicators/available");
    mainIndicators = j.indicators || [];
  } catch (e) {
    mainIndicators = [{ id: "price", label: "Price" }];
  }
  buildMainChartSelect();
}

function buildMainChartSelect(){
  const sel = $("mainChartSelect");
  if (!mainIndicators.length) return;
  sel.innerHTML = mainIndicators.map(i => `<option value="${i.id}">${i.label}</option>`).join("");
  sel.value = state.mainIndicator;
  $("mainChartHint").textContent = state.mainIndicator === "price"
    ? ""
    : "— historical + projected range for this indicator, replacing candles until you switch back to Price.";
}

function initCharts(){
  chart = LightweightCharts.createChart($("chartHost"), {
    layout: { background: { color: "transparent" }, textColor: "#8b93ab" },
    grid: { vertLines: { color: "#161c2b" }, horzLines: { color: "#161c2b" } },
    rightPriceScale: { borderColor: "#232a3d" },
    timeScale: { borderColor: "#232a3d", timeVisible: true },
    crosshair: { mode: 0 },
  });
  candleSeries = chart.addCandlestickSeries({
    upColor: "#4fd1a5", downColor: "#ff6b6b",
    borderUpColor: "#4fd1a5", borderDownColor: "#ff6b6b",
    wickUpColor: "#4fd1a5", wickDownColor: "#ff6b6b",
  });
  ema20Series = chart.addLineSeries({ color: "#7b8cff", lineWidth: 1, priceLineVisible:false, lastValueVisible:false });
  ema50Series = chart.addLineSeries({ color: "#ffd666", lineWidth: 1, priceLineVisible:false, lastValueVisible:false });
  ema200Series = chart.addLineSeries({ color: "#ff6b6b", lineWidth: 1, priceLineVisible:false, lastValueVisible:false });
  vwapSeries = chart.addLineSeries({ color: "#4fd1a5", lineWidth: 1, lineStyle: 2, priceLineVisible:false, lastValueVisible:false });

  // Projection band — deliberately faint/dashed/translucent so it never
  // visually competes with real candles; this is a statistical estimate,
  // not a forecast, and the styling should say that before the label does.
  // Center = the single most-likely path (highest-probability line of the
  // three) — given its own bold, solid color so it reads as "the one
  // projection" at a glance. Upper/lower are just the surrounding
  // uncertainty band, kept muted and dashed so they don't compete with it.
  projCenterSeries = chart.addLineSeries({ color: "#ff9f0a", lineWidth: 2, lineStyle: 0, priceLineVisible:false, lastValueVisible:false });
  projUpperSeries = chart.addLineSeries({ color: "rgba(255,255,255,.22)", lineWidth: 1, lineStyle: 2, priceLineVisible:false, lastValueVisible:false });
  projLowerSeries = chart.addLineSeries({ color: "rgba(255,255,255,.22)", lineWidth: 1, lineStyle: 2, priceLineVisible:false, lastValueVisible:false });

  // Bollinger Bands — faint overlay on the main chart, same treatment as
  // EMAs: informational lines, never drawn over the candles' own colors.
  bbUpperSeries = chart.addLineSeries({ color: "rgba(155,140,255,.35)", lineWidth: 1, priceLineVisible:false, lastValueVisible:false });
  bbMidSeries = chart.addLineSeries({ color: "rgba(155,140,255,.2)", lineWidth: 1, lineStyle: 2, priceLineVisible:false, lastValueVisible:false });
  bbLowerSeries = chart.addLineSeries({ color: "rgba(155,140,255,.35)", lineWidth: 1, priceLineVisible:false, lastValueVisible:false });

  // When the main panel is swapped to a non-price indicator (RSI, MACD,
  // funding rate, etc. — see the selector above the chart), candles/EMA/
  // VWAP/Bollinger are cleared and this single line series takes over
  // instead. Empty by default so it's invisible while price mode is active.
  indicatorMainSeries = chart.addLineSeries({ color: "#7b8cff", lineWidth: 2, priceLineVisible:false, lastValueVisible:true });

  volChart = LightweightCharts.createChart($("volHost"), {
    layout: { background: { color: "transparent" }, textColor: "#8b93ab" },
    grid: { vertLines: { color: "#161c2b" }, horzLines: { color: "#161c2b" } },
    rightPriceScale: { borderColor: "#232a3d" },
    timeScale: { borderColor: "#232a3d", visible: false },
  });
  volSeries = volChart.addHistogramSeries({ color: "#3a4260" });

  rsiChart = LightweightCharts.createChart($("rsiHost"), {
    layout: { background: { color: "transparent" }, textColor: "#8b93ab" },
    grid: { vertLines: { color: "#161c2b" }, horzLines: { color: "#161c2b" } },
    rightPriceScale: { borderColor: "#232a3d" },
    timeScale: { borderColor: "#232a3d", visible: false },
  });
  rsiSeries = rsiChart.addLineSeries({ color: "#7b8cff", lineWidth: 1.5, priceLineVisible:false, lastValueVisible:true });
  rsiChart.priceScale("right").applyOptions({ scaleMargins: { top: 0.1, bottom: 0.1 } });
  // 30/70 reference lines drawn once as constant series
  const rsiHi = rsiChart.addLineSeries({ color: "rgba(255,107,107,.35)", lineWidth: 1, lineStyle: 2, priceLineVisible:false, lastValueVisible:false });
  const rsiLo = rsiChart.addLineSeries({ color: "rgba(79,209,165,.35)", lineWidth: 1, lineStyle: 2, priceLineVisible:false, lastValueVisible:false });
  window.__rsiRefLines = { hi: rsiHi, lo: rsiLo };

  macdChart = LightweightCharts.createChart($("macdHost"), {
    layout: { background: { color: "transparent" }, textColor: "#8b93ab" },
    grid: { vertLines: { color: "#161c2b" }, horzLines: { color: "#161c2b" } },
    rightPriceScale: { borderColor: "#232a3d" },
    timeScale: { borderColor: "#232a3d", visible: false },
  });
  macdHistSeries = macdChart.addHistogramSeries({ priceLineVisible:false, lastValueVisible:false });
  macdLineSeries = macdChart.addLineSeries({ color: "#7b8cff", lineWidth: 1.5, priceLineVisible:false, lastValueVisible:false });
  macdSignalSeries = macdChart.addLineSeries({ color: "#ffd666", lineWidth: 1.5, priceLineVisible:false, lastValueVisible:false });

  chart.timeScale().subscribeVisibleLogicalRangeChange(range => {
    if (range) {
      volChart.timeScale().setVisibleLogicalRange(range);
      rsiChart.timeScale().setVisibleLogicalRange(range);
      macdChart.timeScale().setVisibleLogicalRange(range);
    }
  });
}

async function fetchJSON(url, opts){
  const r = await fetch(url, opts);
  const j = await r.json();
  if (!j.ok) throw new Error(j.error || "request failed");
  return j;
}

async function loadChart(){
  try {
    const j = await fetchJSON(`/market/api/klines?symbol=${state.symbol}&tf=${state.tf}`);
    const candles = j.candles;
    lastCandles = candles;

    // Volume + RSI + MACD subcharts are always populated regardless of
    // what's selected for the big main panel below — they're the
    // always-on quick-reference row, independent of the swap selector.
    volSeries.setData(candles.map(c => ({ time: c.time, value: c.volume, color: c.close >= c.open ? "#2b4a45" : "#4a2b2b" })));

    rsiSeries.setData(candles.filter(c=>c.rsi!=null).map(c => ({ time: c.time, value: c.rsi })));
    if (candles.length) {
      const t0 = candles[0].time, t1 = candles[candles.length-1].time;
      window.__rsiRefLines.hi.setData([{ time: t0, value: 70 }, { time: t1, value: 70 }]);
      window.__rsiRefLines.lo.setData([{ time: t0, value: 30 }, { time: t1, value: 30 }]);
    }

    macdLineSeries.setData(candles.filter(c=>c.macd_line!=null).map(c => ({ time: c.time, value: c.macd_line })));
    macdSignalSeries.setData(candles.filter(c=>c.macd_signal!=null).map(c => ({ time: c.time, value: c.macd_signal })));
    macdHistSeries.setData(candles.filter(c=>c.macd_hist!=null).map(c => ({ time: c.time, value: c.macd_hist, color: c.macd_hist >= 0 ? "#2b4a45" : "#4a2b2b" })));

    volChart.timeScale().fitContent();
    rsiChart.timeScale().fitContent();
    macdChart.timeScale().fitContent();

    await applyMainChartDisplay();

    const last = candles[candles.length-1];
    const first = candles[0];
    state.lastPrice = last.close;
    $("pxVal").textContent = "$" + fmtPrice(last.close);
    const chg = ((last.close - first.close) / first.close) * 100;
    const chgEl = $("pxChg");
    chgEl.textContent = (chg >= 0 ? "+" : "") + chg.toFixed(2) + "%";
    chgEl.className = "chg " + (chg >= 0 ? "pos" : "neg");
  } catch (e) {
    console.error("loadChart failed", e);
  }
}

async function applyMainChartDisplay(){
  // The BIG main panel can show either price candles (default) or any
  // single indicator swapped in from the selector — see
  // orchestra_market/projection.INDICATOR_META for the full list. The
  // volume/RSI/MACD subcharts above are unaffected either way.
  const candles = lastCandles;
  if (state.mainIndicator === "price") {
    indicatorMainSeries.setData([]);
    candleSeries.setData(candles.map(c => ({ time: c.time, open: c.open, high: c.high, low: c.low, close: c.close })));
    ema20Series.setData(candles.filter(c=>c.ema20!=null).map(c => ({ time: c.time, value: c.ema20 })));
    ema50Series.setData(candles.filter(c=>c.ema50!=null).map(c => ({ time: c.time, value: c.ema50 })));
    ema200Series.setData(candles.filter(c=>c.ema200!=null).map(c => ({ time: c.time, value: c.ema200 })));
    vwapSeries.setData(candles.filter(c=>c.vwap!=null).map(c => ({ time: c.time, value: c.vwap })));
    bbUpperSeries.setData(candles.filter(c=>c.bb_upper!=null).map(c => ({ time: c.time, value: c.bb_upper })));
    bbMidSeries.setData(candles.filter(c=>c.bb_mid!=null).map(c => ({ time: c.time, value: c.bb_mid })));
    bbLowerSeries.setData(candles.filter(c=>c.bb_lower!=null).map(c => ({ time: c.time, value: c.bb_lower })));
  } else {
    candleSeries.setData([]);
    ema20Series.setData([]); ema50Series.setData([]); ema200Series.setData([]);
    vwapSeries.setData([]);
    bbUpperSeries.setData([]); bbMidSeries.setData([]); bbLowerSeries.setData([]);
    try {
      const j = await fetchJSON(`/market/api/indicator_series?symbol=${state.symbol}&tf=${state.tf}&indicator=${state.mainIndicator}`);
      const series = j.result.series || [];
      indicatorMainSeries.setData(series.map(p => ({ time: p.t, value: p.value })));
    } catch (e) {
      indicatorMainSeries.setData([]);
    }
  }
  renderLeveragePriceLines(lastLeveragePositions);
  chart.timeScale().fitContent();
  await loadMainProjection();
}

async function loadMainProjection(){
  if (state.mainIndicator === "price") { await loadProjection(); return; }
  try {
    const j = await fetchJSON(`/market/api/indicator_projection?symbol=${state.symbol}&tf=${state.tf}&indicator=${state.mainIndicator}`);
    const r = j.result;
    const anchor = { t: r.last_time, v: r.last_value };
    const centerPts = [{ time: anchor.t, value: anchor.v }, ...r.points.map(p => ({ time: p.t, value: p.center }))];
    const upperPts = [{ time: anchor.t, value: anchor.v }, ...r.points.map(p => ({ time: p.t, value: p.upper }))];
    const lowerPts = [{ time: anchor.t, value: anchor.v }, ...r.points.map(p => ({ time: p.t, value: p.lower }))];
    projCenterSeries.setData(centerPts);
    projUpperSeries.setData(upperPts);
    projLowerSeries.setData(lowerPts);
    const dEl = $("projDisclaimer");
    dEl.style.display = "block";
    dEl.innerHTML = `⚠ <span style="color:#ff9f0a">— orange</span> is one simulated sample path for ${r.label}, shown for texture, not the expected value; the grey dashed lines are the statistical uncertainty range. ${r.disclaimer}`;
  } catch (e) {
    projCenterSeries.setData([]); projUpperSeries.setData([]); projLowerSeries.setData([]);
    const dEl = $("projDisclaimer");
    dEl.style.display = "block";
    dEl.textContent = "Projection unavailable: " + e.message;
  }
}

async function loadProjection(){
  try {
    const j = await fetchJSON(`/market/api/projection?symbol=${state.symbol}&tf=${state.tf}`);
    const r = j.result;
    // anchor the band to the last real close so it visually connects,
    // instead of starting with a gap
    const anchor = { t: r.last_time, v: r.last_price };
    const centerPts = [{ time: anchor.t, value: anchor.v }, ...r.points.map(p => ({ time: p.t, value: p.center }))];
    const upperPts = [{ time: anchor.t, value: anchor.v }, ...r.points.map(p => ({ time: p.t, value: p.upper }))];
    const lowerPts = [{ time: anchor.t, value: anchor.v }, ...r.points.map(p => ({ time: p.t, value: p.lower }))];
    projCenterSeries.setData(centerPts);
    projUpperSeries.setData(upperPts);
    projLowerSeries.setData(lowerPts);

    const dEl = $("projDisclaimer");
    dEl.style.display = "block";
    dEl.innerHTML = `⚠ <span style="color:#ff9f0a">— orange</span> is one simulated sample path, shown for texture, not the expected value; the grey dashed lines are the statistical uncertainty range. ${r.disclaimer}`;
  } catch (e) {
    console.error("loadProjection failed", e);
    projCenterSeries.setData([]); projUpperSeries.setData([]); projLowerSeries.setData([]);
    $("projDisclaimer").style.display = "none";
  }
}

function renderSignalMarkers(markers){
  if (!markers || !markers.length) { candleSeries.setMarkers([]); return; }
  const formatted = markers.map(m => ({
    time: m.time,
    position: m.direction === "bullish" ? "belowBar" : "aboveBar",
    color: m.direction === "bullish" ? "#4fd1a5" : "#ff6b6b",
    shape: m.direction === "bullish" ? "arrowUp" : "arrowDown",
    text: String(Math.round(m.score)),
  }));
  candleSeries.setMarkers(formatted);
}

function renderPositioning(snap){
  // Funding rate / open interest / order book imbalance — leveraged-
  // positioning and liquidity CONTEXT, deliberately not folded into
  // signal_score (see analysis.py). Shown separately so it's never
  // mistaken for part of the score.
  const rows = [];
  const fr = snap.funding_rate;
  if (fr && fr.funding_rate_pct != null) {
    const v = fr.funding_rate_pct;
    const note = v > 0.02 ? " (longs somewhat crowded)" : v < -0.02 ? " (shorts somewhat crowded)" : "";
    rows.push(`<div class="levelrow"><span class="k">Funding rate</span><span class="v">${v >= 0 ? '+' : ''}${v}%${note}</span></div>`);
  }
  const oi = snap.open_interest;
  if (oi && oi.open_interest != null) {
    rows.push(`<div class="levelrow"><span class="k">Open interest</span><span class="v">${Math.round(oi.open_interest).toLocaleString()} ${snap.label}</span></div>`);
  }
  const ob = snap.order_book;
  if (ob && ob.imbalance != null) {
    const pct = Math.round(ob.imbalance * 100);
    const note = pct > 15 ? " (bid-heavy)" : pct < -15 ? " (ask-heavy)" : " (balanced)";
    rows.push(`<div class="levelrow"><span class="k">Order book</span><span class="v">${pct >= 0 ? '+' : ''}${pct}%${note}</span></div>`);
  }
  if (!rows.length) return "";
  return `<div class="sub2" style="margin-top:10px;">Positioning &amp; liquidity (context only — not part of the score above)</div>` + rows.join("");
}

function statCard(k, v, cls){
  const d = document.createElement("div");
  d.className = "stat";
  d.innerHTML = `<div class="k">${k}</div><div class="v ${cls||''}">${v}</div>`;
  return d;
}

function renderSnapshot(snap){
  const grid = $("statgrid");
  grid.innerHTML = "";
  const trendCls = snap.trend === "bullish" ? "up" : snap.trend === "bearish" ? "down" : "neutral";
  grid.appendChild(statCard("Trend", snap.trend[0].toUpperCase()+snap.trend.slice(1), trendCls));
  grid.appendChild(statCard("Momentum", snap.momentum[0].toUpperCase()+snap.momentum.slice(1), ""));
  grid.appendChild(statCard("RSI", snap.rsi != null ? snap.rsi.toFixed(0) : "—", ""));
  grid.appendChild(statCard("Volatility", snap.volatility[0].toUpperCase()+snap.volatility.slice(1), ""));
  grid.appendChild(statCard("Volume", snap.volume_strength >= 1.15 ? "Rising" : snap.volume_strength <= 0.85 ? "Falling" : "Steady", ""));
  grid.appendChild(statCard("Confluence", Math.round(snap.confluence_strength*100) + "%", ""));

  const rb = $("regimeBox");
  rb.innerHTML = `<span class="regimebadge ${snap.regime}">${snap.regime.replace('_',' ')}</span>
    <div style="color:var(--sub);font-size:12px;margin-top:8px">${(snap.regime_reasons||[]).join('; ')}</div>`;

  const lb = $("levelsBox");
  lb.innerHTML = `
    <div class="levelrow"><span class="k">Resistance</span><span class="v">${snap.resistance!=null ? '$'+fmtPrice(snap.resistance) : '—'}</span></div>
    <div class="levelrow"><span class="k">Support</span><span class="v">${snap.support!=null ? '$'+fmtPrice(snap.support) : '—'}</span></div>
    <div class="levelrow"><span class="k">EMA alignment</span><span class="v">${snap.ema_alignment}</span></div>
    <div class="levelrow"><span class="k">Signal score</span><span class="v">${snap.signal_score}/100</span></div>
    ${renderPositioning(snap)}
  `;

  const sl = $("sigList");
  sl.innerHTML = "";
  (snap.signals || []).forEach(f => {
    const li = document.createElement("li");
    const dotCls = f.positive === true ? "pos" : f.positive === false ? "neg" : "neu";
    li.innerHTML = `<span class="dot ${dotCls}"></span><span>${f.label}</span>`;
    sl.appendChild(li);
  });

  // Alert banner — purely informational, mirrors the same thresholds the
  // background WhatsApp watcher uses server-side. Never triggers a trade
  // by itself; it just surfaces the same suggestion a WhatsApp alert would.
  const ab = $("alertBanner");
  if (snap.signal_score >= 70) {
    ab.innerHTML = `<div class="alertbanner bullish">Strong bullish confluence (score ${snap.signal_score}/100) on ${snap.label} ${snap.timeframe}. Worth a look — nothing trades automatically.</div>`;
  } else if (snap.signal_score <= 30) {
    ab.innerHTML = `<div class="alertbanner bearish">Strong bearish confluence (score ${snap.signal_score}/100) on ${snap.label} ${snap.timeframe}. Worth a look — nothing trades automatically.</div>`;
  } else {
    ab.innerHTML = "";
  }
}

async function loadSnapshot(){
  try {
    const j = await fetchJSON(`/market/api/snapshot?symbol=${state.symbol}&tf=${state.tf}`);
    renderSnapshot(j.snapshot);
  } catch (e) {
    $("regimeBox").innerHTML = `<div class="err">${e.message}</div>`;
  }
}

async function loadAI(force){
  const key = state.symbol + "|" + state.tf;
  const box = $("aiView");
  if (!force && aiCache[key]) { box.innerHTML = mdLite(aiCache[key]); box.className = "aiview"; return; }
  box.textContent = "Reading the chart…";
  box.className = "aiview loading";
  $("refreshAiBtn").disabled = true;
  try {
    const j = await fetchJSON("/market/api/analysis", {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ symbol: state.symbol, tf: state.tf }),
    });
    aiCache[key] = j.text;
    box.innerHTML = mdLite(j.text);
    box.className = "aiview";
  } catch (e) {
    box.textContent = "AI analysis unavailable: " + e.message;
    box.className = "aiview";
  } finally {
    $("refreshAiBtn").disabled = false;
  }
}

const ALIGNMENT_LABELS = {
  strong_bullish: "Strong bullish alignment", strong_bearish: "Strong bearish alignment",
  mixed: "Mixed / no clear alignment", unknown: "Not enough data",
};
const ALIGNMENT_COLORS = { strong_bullish: "#4fd1a5", strong_bearish: "#ff6b6b", mixed: "#ffd666", unknown: "var(--sub)" };

async function loadMultiTf(){
  const box = $("multiTfAlignment");
  const table = $("multiTfTable");
  try {
    const j = await fetchJSON(`/market/api/multi_tf?symbol=${state.symbol}`);
    const r = j.result;
    const color = ALIGNMENT_COLORS[r.alignment] || "var(--sub)";
    box.innerHTML = `<b style="color:${color}">${ALIGNMENT_LABELS[r.alignment] || r.alignment}</b> — ${r.bullish_count} bullish / ${r.bearish_count} bearish of ${r.timeframes_ok} timeframes`;
    table.innerHTML = "<thead><tr><th>TF</th><th>Regime</th><th>Trend</th><th>RSI</th><th>MACD</th><th>Score</th></tr></thead><tbody>" +
      r.rows.map(row => {
        if (row.error) return `<tr><td>${row.timeframe}</td><td colspan="5" class="err">${row.error}</td></tr>`;
        const trendCls = row.trend === "bullish" ? "up" : row.trend === "bearish" ? "down" : "neutral";
        const scoreColor = row.signal_score >= 60 ? "var(--up)" : row.signal_score <= 40 ? "var(--down)" : "var(--warn)";
        return `<tr>
          <td><b>${row.timeframe.toUpperCase()}</b></td>
          <td>${row.regime.replace('_',' ')}</td>
          <td class="v ${trendCls}" style="font-weight:700">${row.trend[0].toUpperCase()+row.trend.slice(1)}</td>
          <td>${row.rsi != null ? row.rsi.toFixed(0) : '—'}</td>
          <td>${row.macd}</td>
          <td><span class="scorepill" style="background:${scoreColor}22;color:${scoreColor}">${row.signal_score}</span></td>
        </tr>`;
      }).join("") + "</tbody>";
  } catch (e) {
    box.textContent = "";
    table.innerHTML = "";
  }
}

async function loadCompare(){
  try {
    const j = await fetchJSON(`/market/api/compare?tf=${state.tf}&market=${state.market}`);
    const body = $("cmpBody");
    body.innerHTML = "";
    j.rows.forEach(row => {
      const tr = document.createElement("tr");
      if (row.error) {
        tr.innerHTML = `<td>${row.symbol}</td><td colspan="4" class="err">${row.error}</td>`;
      } else {
        const trendCls = row.trend === "bullish" ? "up" : row.trend === "bearish" ? "down" : "neutral";
        const scoreColor = row.signal_score >= 60 ? "var(--up)" : row.signal_score <= 40 ? "var(--down)" : "var(--warn)";
        tr.innerHTML = `
          <td><b>${row.label}</b></td>
          <td class="v ${trendCls}" style="font-weight:700">${row.trend[0].toUpperCase()+row.trend.slice(1)}</td>
          <td>${row.rsi != null ? row.rsi.toFixed(0) : '—'}</td>
          <td>${row.momentum[0].toUpperCase()+row.momentum.slice(1)}</td>
          <td><span class="scorepill" style="background:${scoreColor}22;color:${scoreColor}">${row.signal_score}</span></td>
        `;
      }
      body.appendChild(tr);
    });
  } catch (e) { /* non-fatal */ }
}

async function loadCorrelation(){
  const table = $("corrTable");
  try {
    const j = await fetchJSON(`/market/api/correlation?tf=${state.tf}&market=${state.market}`);
    const { symbols, matrix, bars_used } = j.result;
    const labels = symbols.map(s => symbolLabelMap[s] || s);
    let html = "<thead><tr><th></th>" + labels.map(l => `<th>${l}</th>`).join("") + "</tr></thead><tbody>";
    symbols.forEach((s1, i) => {
      html += `<tr><td><b>${labels[i]}</b></td>` + symbols.map(s2 => {
        const v = matrix[s1][s2];
        const color = s1 === s2 ? "var(--sub)" : v >= 0.5 ? "var(--up)" : v <= -0.5 ? "var(--down)" : "var(--warn)";
        return `<td style="color:${color}">${v.toFixed(2)}</td>`;
      }).join("") + "</tr>";
    });
    html += "</tbody>";
    table.innerHTML = html;
  } catch (e) {
    table.innerHTML = "";
  }
}

// ───────────────────────── Strategy Lab ─────────────────────
const STRAT_NUMERIC_FIELDS = ["price","rsi","macd_line","macd_signal_line","macd_histogram",
  "ema20","ema50","ema200","vwap","atr","bollinger_upper","bollinger_mid","bollinger_lower",
  "bollinger_position_pct","volume_strength","momentum_pct","signal_score","confluence_strength",
  "funding_rate_pct"];
const STRAT_STRING_FIELDS = ["regime","trend","macd"];
const STRAT_STRING_VALUES = {
  regime: ["trend","range","breakout","breakdown"],
  trend: ["bullish","bearish","neutral"],
  macd: ["bullish","bearish","neutral"],
};
const STRAT_COMPARATORS = [">","<",">=","<=","==","crosses_above","crosses_below"];

function stratFieldOptions(selected){
  const groups = `<optgroup label="Field">${STRAT_NUMERIC_FIELDS.concat(STRAT_STRING_FIELDS).map(f =>
    `<option value="field:${f}" ${selected===('field:'+f)?'selected':''}>${f}</option>`).join('')}</optgroup>`;
  return groups;
}

function addStrategyEntryRow(prefill){
  const rows = $("stratEntryRows");
  const row = document.createElement("div");
  row.className = "traderow stratcondrow";
  const leftSel = `field:${(prefill && prefill.left) || 'rsi'}`;
  const rightVal = prefill ? prefill.right : 70;
  row.innerHTML = `
    <select class="stratLeft" style="background:var(--panel);color:var(--txt);border:1px solid var(--line);border-radius:8px">${stratFieldOptions(leftSel)}</select>
    <select class="stratOp" style="background:var(--panel);color:var(--txt);border:1px solid var(--line);border-radius:8px">
      ${STRAT_COMPARATORS.map(op => `<option value="${op}" ${prefill && prefill.op===op ? 'selected':''}>${op}</option>`).join('')}
    </select>
    <input type="text" class="stratRight" placeholder="field name, number, or literal" value="${rightVal != null ? rightVal : ''}">
    <button class="clearbtn stratRemoveRow" style="width:auto;padding:2px 10px">✕</button>
  `;
  row.querySelector(".stratRemoveRow").onclick = () => row.remove();
  rows.appendChild(row);
}

function collectStrategyRules(){
  const rows = [...document.querySelectorAll("#stratEntryRows .stratcondrow")];
  if (!rows.length) throw new Error("add at least one entry condition");
  const conds = rows.map(row => {
    const left = row.querySelector(".stratLeft").value.replace("field:", "");
    const op = row.querySelector(".stratOp").value;
    let right = row.querySelector(".stratRight").value.trim();
    if (STRAT_NUMERIC_FIELDS.includes(right) || STRAT_STRING_FIELDS.includes(right)) {
      // treated as a field reference by the backend if it's a known field name
    } else if (right !== "" && !isNaN(Number(right))) {
      right = Number(right);
    }
    return { left, op, right };
  });
  const mode = $("stratEntryMode").value;
  const exit = {};
  const sl = parseFloat($("stratSlPct").value), tp = parseFloat($("stratTpPct").value),
        trail = parseFloat($("stratTrailPct").value), mhb = parseInt($("stratMaxHold").value);
  if (!isNaN(sl)) exit.stop_loss_pct = sl;
  if (!isNaN(tp)) exit.take_profit_pct = tp;
  if (!isNaN(trail)) exit.trailing_stop_pct = trail;
  if (!isNaN(mhb)) exit.max_hold_bars = mhb;
  return {
    side: $("stratSide").value,
    entry: { [mode]: conds },
    exit,
  };
}

function fmtMetrics(m){
  if (!m) return "<span class='sub2'>—</span>";
  return `<table class="cmp"><tbody>
    <tr><td>Trades</td><td>${m.n_trades}</td></tr>
    <tr><td>Win rate</td><td>${(m.win_rate*100).toFixed(1)}%</td></tr>
    <tr><td>Profit factor</td><td>${m.profit_factor != null ? m.profit_factor.toFixed(2) : '—'}</td></tr>
    <tr><td>Total return</td><td class="v ${m.total_return_pct>=0?'up':'down'}">${m.total_return_pct.toFixed(2)}%</td></tr>
    <tr><td>Buy &amp; hold</td><td>${m.buy_hold_return_pct != null ? m.buy_hold_return_pct.toFixed(2)+'%' : '—'}</td></tr>
    <tr><td>Max drawdown</td><td class="v down">${m.max_drawdown_pct.toFixed(2)}%</td></tr>
    <tr><td>Sharpe (per-trade)*</td><td>${m.sharpe != null ? m.sharpe.toFixed(2) : '—'}</td></tr>
    <tr><td>Avg hold (bars)</td><td>${m.avg_hold_bars != null ? m.avg_hold_bars.toFixed(1) : '—'}</td></tr>
  </tbody></table>`;
}

async function runStrategyBacktest(){
  const box = $("strategyResultBox");
  box.innerHTML = `<div class="sub2">Running walk-forward backtest…</div>`;
  try {
    const rules = collectStrategyRules();
    const symbol = ($("stratSymbol").value || state.symbol).toUpperCase();
    const tf = $("stratTf").value;
    const lookback_days = parseInt($("stratLookback").value) || 90;
    const j = await fetchJSON("/market/api/strategy/backtest", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ symbol, tf, lookback_days, rules }) });
    const r = j.result;
    box.innerHTML = `
      <div class="sechead" style="margin-top:10px">Train</div>${fmtMetrics(r.train)}
      <div class="sechead">Validation</div>${fmtMetrics(r.validation)}
      <div class="sechead">Test (held out)</div>${fmtMetrics(r.test)}
      <div class="sub2" style="margin-top:6px">*Sharpe/Sortino here are computed across per-trade returns, not the standard annualized time-series Sharpe — not directly comparable to externally published figures.</div>
    `;
  } catch (e) {
    box.innerHTML = `<div class="sub2 err">${e.message}</div>`;
  }
}

async function loadStrategyList(){
  const box = $("strategyListBox");
  try {
    const j = await fetchJSON("/market/api/strategy/list");
    const list = j.strategies || [];
    if (!list.length) { box.innerHTML = "None saved yet."; return; }
    const eligible = s => (s.rules && s.rules.side === "long");
    box.innerHTML = list.map(s => `
      <div class="balrow"><span>${s.name} <span class="sub2">(${s.symbol||'—'} / ${s.timeframe||'—'})</span></span>
      <span style="display:flex;align-items:center;gap:8px">
        <label style="display:flex;align-items:center;gap:4px;font-size:12px;white-space:nowrap${eligible(s) ? '' : ';opacity:.4'}" title="${eligible(s) ? 'Suggest a paper BUY when the entry condition fires — never executes automatically' : 'Autotrade suggestions need a long/crypto strategy'}">
          <input type="checkbox" class="stratAutotradeChk" data-id="${s.id}" style="width:auto" ${s.autotrade_enabled ? 'checked' : ''} ${eligible(s) ? '' : 'disabled'}> Autotrade
        </label>
        <button class="clearbtn stratDeleteBtn" data-id="${s.id}" style="width:auto;padding:2px 8px">Delete</button>
      </span></div>
    `).join("");
    box.querySelectorAll(".stratDeleteBtn").forEach(btn => {
      btn.onclick = async () => {
        await fetchJSON(`/market/api/strategy/${btn.dataset.id}`, { method: "DELETE" });
        loadStrategyList();
      };
    });
    box.querySelectorAll(".stratAutotradeChk").forEach(chk => {
      chk.onchange = async () => {
        try {
          await fetchJSON(`/market/api/strategy/${chk.dataset.id}/autotrade`, {
            method: "POST", headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ enabled: chk.checked }) });
        } catch (e) { alert(e.message); chk.checked = !chk.checked; }
      };
    });
  } catch (e) { box.innerHTML = ""; }
}

async function saveStrategy(){
  try {
    const rules = collectStrategyRules();
    const name = $("stratName").value.trim();
    if (!name) { alert("Name the strategy first"); return; }
    const symbol = ($("stratSymbol").value || state.symbol).toUpperCase();
    const tf = $("stratTf").value;
    await fetchJSON("/market/api/strategy/save", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ name, symbol, tf, rules }) });
    loadStrategyList();
  } catch (e) { alert(e.message); }
}

// ───────────────────────── Risk Guard ─────────────────────
async function loadRisk(){
  const box = $("riskBox");
  try {
    const [snapJ, cfgJ] = await Promise.all([
      fetchJSON("/market/api/risk/snapshot"),
      fetchJSON("/market/api/risk/config"),
    ]);
    const s = snapJ.snapshot, c = cfgJ.config;
    $("riskEnabled").checked = !!c.enabled;
    $("riskMaxLossPct").value = c.max_daily_loss_pct;
    $("riskAutoClose").checked = !!c.close_positions_on_trigger;
    $("riskPerSymbolMaxPct").value = c.per_symbol_max_pct != null ? c.per_symbol_max_pct : "";
    $("riskCorrelationGuard").checked = !!c.correlation_guard_enabled;
    const ks = s.kill_switch || {};
    const halted = ks.halted;
    const notes = (s.correlation_notes || []).map(n => `<div class="sub2">${(n && n.note) || n}</div>`).join("");
    box.innerHTML = `
      <div class="balrow"><span class="k">Gross exposure</span><span>$${s.gross_exposure_usdt.toFixed(2)}</span></div>
      <div class="balrow"><span class="k">Net exposure</span><span>$${s.net_exposure_usdt.toFixed(2)}</span></div>
      <div class="balrow"><span class="k">Total leverage</span><span>${s.total_leverage != null ? s.total_leverage.toFixed(2)+'x' : '—'}</span></div>
      <div class="balrow"><span class="k">Concentration</span><span class="${s.concentration_warning?'v down':''}">${s.concentration_pct != null ? s.concentration_pct.toFixed(1)+'%' : '—'} ${s.concentration_symbol||''}</span></div>
      <div class="balrow"><span class="k">Daily P&amp;L</span><span class="${(s.daily_pnl_pct||0)>=0?'v up':'v down'}">${s.daily_pnl_pct != null ? s.daily_pnl_pct.toFixed(2)+'%' : '—'}</span></div>
      ${notes}
      <div class="balrow" style="margin-top:6px;border-top:1px dashed var(--line);padding-top:6px">
        <span class="k">Kill switch</span><span class="${halted?'v down':''}">${halted ? 'HALTED — ' + (ks.halted_reason||'') : 'OK'}</span>
      </div>
    `;
  } catch (e) {
    box.innerHTML = `<div class="sub2">${e.message}</div>`;
  }
}

async function saveRiskConfig(){
  try {
    const perSym = $("riskPerSymbolMaxPct").value;
    await fetchJSON("/market/api/risk/config", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({
      enabled: $("riskEnabled").checked,
      max_daily_loss_pct: parseFloat($("riskMaxLossPct").value) || 5.0,
      close_positions_on_trigger: $("riskAutoClose").checked,
      per_symbol_max_pct: perSym === "" ? null : parseFloat(perSym),
      correlation_guard_enabled: $("riskCorrelationGuard").checked,
    }) });
    loadRisk();
  } catch (e) { alert(e.message); }
}

async function resetKillSwitch(){
  try {
    await fetchJSON("/market/api/risk/reset_kill_switch", { method: "POST" });
    loadRisk();
  } catch (e) { alert(e.message); }
}

// ───────────────────────── Performance report ─────────────────────
async function loadPerformance(){
  const box = $("perfBox");
  try {
    const j = await fetchJSON("/market/api/performance/report");
    const r = j.report;
    if (!r.trade_count) { box.innerHTML = "No closed trades yet."; return; }
    box.innerHTML = `
      <div class="balrow"><span class="k">Trades</span><span>${r.trade_count}</span></div>
      <div class="balrow"><span class="k">Win rate</span><span>${(r.win_rate*100).toFixed(1)}%</span></div>
      <div class="balrow"><span class="k">Profit factor</span><span>${r.profit_factor != null ? r.profit_factor.toFixed(2) : '—'}</span></div>
      <div class="balrow"><span class="k">Total realized P&amp;L</span><span class="${r.total_realized_pnl_usdt>=0?'v up':'v down'}">$${r.total_realized_pnl_usdt.toFixed(2)}</span></div>
      <div class="balrow"><span class="k">Avg trade</span><span>${r.avg_trade_pnl_pct.toFixed(2)}%</span></div>
      <div class="balrow"><span class="k">Max drawdown (equity)</span><span class="v down">${r.max_drawdown_pct.toFixed(2)}%</span></div>
    `;
  } catch (e) {
    box.innerHTML = `<div class="sub2">${e.message}</div>`;
  }
}

// ───────────────────────── Trading / Settings / Chat ─────────────────────

let pendingOrder = null;

function openModal(id){ $(id).classList.add("open"); }
function closeModal(id){ $(id).classList.remove("open"); }

async function loadKeyStatus(){
  try {
    const j = await fetchJSON("/market/api/keys/status");
    $("notifyStatus").textContent = j.notify.configured
      ? (j.notify.enabled ? "Enabled → " + j.notify.to_number : "Saved but disabled")
      : "Not configured";
  } catch (e) { /* non-fatal */ }
}

async function loadAutotradeConfig(){
  try {
    const j = await fetchJSON("/market/api/autotrade/config");
    $("autotradeEnabled").checked = !!j.config.enabled;
    $("autotradeOrderUsdt").value = j.config.order_usdt;
    $("autotradeStatus").textContent = j.config.enabled
      ? `Enabled — suggesting ~$${j.config.order_usdt} per trade` : "Disabled";
  } catch (e) { /* non-fatal */ }
}

async function loadSuggestions(){
  const box = $("suggestionsBox");
  try {
    const j = await fetchJSON("/market/api/autotrade/suggestions");
    const pending = (j.suggestions || []).filter(s => s.status === "pending");
    if (!pending.length) { box.innerHTML = ""; return; }
    box.innerHTML = pending.map(s => `
      <div class="orderrow" style="flex-direction:column;align-items:stretch;gap:6px">
        <span><b>${s.side} ${market_LABELS[s.symbol] || s.symbol}</b> (~$${s.suggested_usdt.toFixed(0)}, ${s.timeframe}) — ${s.reason}</span>
        <div style="display:flex;gap:8px">
          <button class="tradebtn buy" data-confirm-id="${s.id}" style="flex:1">Confirm</button>
          <button class="tradebtn sell" data-reject-id="${s.id}" style="flex:1">Reject</button>
        </div>
      </div>`).join("");
    box.querySelectorAll("[data-confirm-id]").forEach(btn => {
      btn.onclick = async () => {
        btn.disabled = true;
        try {
          await fetchJSON(`/market/api/autotrade/suggestions/${btn.dataset.confirmId}/confirm`, { method: "POST" });
          loadSuggestions(); loadAccount(); loadOrders();
        } catch (e) { alert("Could not confirm: " + e.message); btn.disabled = false; }
      };
    });
    box.querySelectorAll("[data-reject-id]").forEach(btn => {
      btn.onclick = async () => {
        await fetch(`/market/api/autotrade/suggestions/${btn.dataset.rejectId}/reject`, { method: "POST" });
        loadSuggestions();
      };
    });
  } catch (e) {
    box.innerHTML = "";
  }
}

async function loadAccount(){
  const box = $("acctBox");
  try {
    const j = await fetchJSON("/market/api/account");
    const acct = j.account;
    const holdingRows = Object.entries(acct.holdings || {}).map(([asset, h]) =>
      `<div class="balrow"><span class="k">${asset}</span><span>${h.qty.toFixed(6)}${h.value_usdt != null ? ' ($'+h.value_usdt.toFixed(2)+')' : ''}</span></div>`
    ).join("");
    box.innerHTML = `
      <div class="balrow"><span class="k">Cash (USDT)</span><span>$${acct.cash_usdt.toFixed(2)}</span></div>
      ${holdingRows}
      <div class="balrow" style="margin-top:6px;border-top:1px dashed var(--line);padding-top:6px">
        <span class="k">Equity</span><span><b>$${acct.equity_usdt.toFixed(2)}</b></span>
      </div>
    `;
  } catch (e) {
    box.innerHTML = `<div class="sub2">${e.message}</div>`;
  }
  loadEquityHistory();
}

async function loadEquityHistory(){
  const svg = $("equitySpark");
  try {
    const j = await fetchJSON("/market/api/account/equity_history");
    const pts = j.points || [];
    if (pts.length < 2) { svg.style.display = "none"; return; }
    const vals = pts.map(p => p.eq);
    const min = Math.min(...vals), max = Math.max(...vals);
    const range = (max - min) || 1;
    const w = 300, h = 60, pad = 4;
    const stepX = (w - pad*2) / (pts.length - 1);
    const coords = vals.map((v, i) => {
      const x = pad + i * stepX;
      const y = h - pad - ((v - min) / range) * (h - pad*2);
      return `${x.toFixed(1)},${y.toFixed(1)}`;
    });
    const up = vals[vals.length-1] >= vals[0];
    svg.innerHTML = `<polyline points="${coords.join(' ')}" fill="none" stroke="${up ? '#4fd1a5' : '#ff6b6b'}" stroke-width="2"/>`;
    svg.style.display = "block";
  } catch (e) {
    svg.style.display = "none";
  }
}

async function loadAlerts(){
  const box = $("alertsListBox");
  try {
    const j = await fetchJSON("/market/api/alerts");
    const alerts = (j.alerts || []).filter(a => a.symbol === state.symbol);
    if (!alerts.length) { box.innerHTML = ""; return; }
    box.innerHTML = alerts.map(a => {
      const status = a.active
        ? `waiting (${a.direction} $${a.target_price})`
        : `fired at $${a.fired_price != null ? a.fired_price.toFixed(2) : '?'}`;
      return `<div class="orderrow">
        <span>${a.symbol} ${status}</span>
        <button class="clearbtn" style="padding:2px 8px;font-size:11px" data-alert-id="${a.id}">✕</button>
      </div>`;
    }).join("");
    box.querySelectorAll("[data-alert-id]").forEach(btn => {
      btn.onclick = async () => {
        await fetch(`/market/api/alerts/${btn.dataset.alertId}`, { method: "DELETE" });
        loadAlerts();
      };
    });
  } catch (e) {
    box.innerHTML = "";
  }
}

async function loadOrders(){
  const box = $("ordersBox");
  try {
    const j = await fetchJSON(`/market/api/orders`);
    if (!j.orders.length) { box.innerHTML = ""; return; }
    box.innerHTML = j.orders.slice(0, 15).map(o => {
      const dt = new Date(o.ts * 1000);
      return `<div class="orderrow"><span>${o.side} ${o.symbol} — $${o.quote_qty} @ $${fmtPrice(o.price)}</span><span style="color:var(--sub);font-size:11px">${dt.toLocaleString()}</span></div>`;
    }).join("");
  } catch (e) { box.innerHTML = ""; }
}

async function updateLiqPreview(){
  const el = $("levLiqPreview");
  const leverage = parseInt($("levLeverageInput").value, 10);
  if (!leverage || leverage < 1 || leverage > 100) { el.textContent = "—"; return; }
  if (!state.lastPrice) { el.textContent = "—"; return; }
  try {
    const j = await fetchJSON(`/market/api/leverage/liquidation_price?entry_price=${encodeURIComponent(state.lastPrice)}&leverage=${leverage}&side=LONG`);
    const jShort = await fetchJSON(`/market/api/leverage/liquidation_price?entry_price=${encodeURIComponent(state.lastPrice)}&leverage=${leverage}&side=SHORT`);
    el.innerHTML = `At ${leverage}x from ~$${fmtPrice(state.lastPrice)}: LONG liquidates ≈ $${fmtPrice(j.liquidation_price)} · SHORT liquidates ≈ $${fmtPrice(jShort.liquidation_price)}`;
  } catch (e) {
    el.textContent = "—";
  }
}

let lastLeveragePositions = [];
let leveragePriceLines = [];

async function loadLeveragePositions(){
  const box = $("levPositionsBox");
  try {
    const j = await fetchJSON("/market/api/leverage/positions");
    const positions = j.positions || [];
    lastLeveragePositions = positions;
    renderLeveragePriceLines(positions);
    if (!positions.length) { box.innerHTML = ""; return; }
    box.innerHTML = positions.map(p => {
      const pnl = p.unrealized_pnl;
      const pnlColor = pnl == null ? "var(--sub)" : (pnl >= 0 ? "#4fd1a5" : "#ff6b6b");
      const pnlText = pnl == null ? "—" : `${pnl >= 0 ? "+" : ""}$${pnl.toFixed(2)} (${p.roi_pct >= 0 ? "+" : ""}${p.roi_pct}%)`;
      const slText = p.stop_loss != null ? `stop-loss $${fmtPrice(p.stop_loss)}` : "no stop-loss";
      const tpText = p.take_profit != null ? `take-profit $${fmtPrice(p.take_profit)}` : "no take-profit";
      return `<div class="orderrow">
        <span>${p.side} ${p.symbol} ${p.leverage}x — margin $${p.margin_usdt}
          <br><span class="sub2">entry $${fmtPrice(p.entry_price)} · liq $${fmtPrice(p.liq_price)} · <span style="color:${pnlColor}">${pnlText}</span></span>
          <br><span class="sub2">${slText} · ${tpText}</span>
        </span>
        <button class="clearbtn" style="padding:2px 8px;font-size:11px" data-close-id="${p.id}">Close</button>
      </div>`;
    }).join("");
    box.querySelectorAll("[data-close-id]").forEach(btn => {
      btn.onclick = async () => {
        if (!confirm("Close this leveraged position at the current market price?")) return;
        try {
          await fetchJSON(`/market/api/leverage/positions/${btn.dataset.closeId}/close`, { method: "POST" });
          loadLeveragePositions(); loadAccount();
        } catch (e) { alert("Close failed: " + e.message); }
      };
    });
  } catch (e) {
    box.innerHTML = "";
  }
}

function renderLeveragePriceLines(positions){
  // Draws entry/stop-loss/take-profit/liquidation as horizontal price
  // lines directly on the main price chart, for every OPEN leveraged
  // position on the currently selected symbol — only makes sense while
  // the main panel is showing price (candles), not a swapped-in indicator.
  leveragePriceLines.forEach(pl => { try { candleSeries.removePriceLine(pl); } catch (e) {} });
  leveragePriceLines = [];
  if (state.mainIndicator !== "price") return;
  const relevant = (positions || []).filter(p => p.status === "OPEN" && p.symbol === state.symbol);
  relevant.forEach(p => {
    const sideColor = p.side === "LONG" ? "#4fd1a5" : "#ff6b6b";
    leveragePriceLines.push(candleSeries.createPriceLine({
      price: p.entry_price, color: sideColor, lineWidth: 1, lineStyle: 0,
      axisLabelVisible: true, title: `${p.side} entry ${p.leverage}x`,
    }));
    leveragePriceLines.push(candleSeries.createPriceLine({
      price: p.liq_price, color: "#ff3b3b", lineWidth: 1, lineStyle: 2,
      axisLabelVisible: true, title: "liquidation",
    }));
    if (p.stop_loss != null) {
      leveragePriceLines.push(candleSeries.createPriceLine({
        price: p.stop_loss, color: "#ff9f0a", lineWidth: 1, lineStyle: 3,
        axisLabelVisible: true, title: "stop-loss",
      }));
    }
    if (p.take_profit != null) {
      leveragePriceLines.push(candleSeries.createPriceLine({
        price: p.take_profit, color: "#4fd1a5", lineWidth: 1, lineStyle: 3,
        axisLabelVisible: true, title: "take-profit",
      }));
    }
  });
}

async function openLeveragePosition(side){
  const margin = parseFloat($("levMarginInput").value);
  const leverage = parseInt($("levLeverageInput").value, 10);
  const sl = $("levSlInput").value ? parseFloat($("levSlInput").value) : null;
  const tp = $("levTpInput").value ? parseFloat($("levTpInput").value) : null;
  if (!margin || margin < 5) { alert("Enter a margin amount of at least 5 USDT."); return; }
  if (!leverage || leverage < 1 || leverage > 100) { alert("Leverage must be between 1x and 100x."); return; }
  if (!confirm(`Open a ${leverage}x ${side} on ${state.symbol} with $${margin} margin? This can be liquidated (losing the margin) if price moves against it.`)) return;
  try {
    await fetchJSON("/market/api/leverage/open", {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ symbol: state.symbol, side, leverage, margin_usdt: margin, stop_loss: sl, take_profit: tp }),
    });
    $("levMarginInput").value = ""; $("levSlInput").value = ""; $("levTpInput").value = "";
    loadLeveragePositions(); loadAccount();
  } catch (e) {
    alert("Could not open position: " + e.message);
  }
}

async function startOrder(side){
  const qty = parseFloat($("qtyInput").value);
  if (!qty || qty <= 0) { alert("Enter a USDT amount first."); return; }
  try {
    const j = await fetchJSON("/market/api/order/preview", {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ symbol: state.symbol, side, quote_qty: qty }),
    });
    const p = j.preview;
    // The intent_id (not symbol/side/qty) is what /order/place will
    // actually consume — those values are locked in server-side the
    // moment this preview was created, and expire in expires_in_s.
    pendingOrder = { intent_id: p.intent_id, expires_at: Date.now() + p.expires_in_s * 1000 };
    $("orderPreviewBox").innerHTML = `
      <div class="levelrow"><span class="k">Venue</span><span class="v">${p.venue}</span></div>
      <div class="levelrow"><span class="k">Side</span><span class="v">${p.side}</span></div>
      <div class="levelrow"><span class="k">Symbol</span><span class="v">${p.symbol}</span></div>
      <div class="levelrow"><span class="k">Spend</span><span class="v">$${p.quote_qty}</span></div>
      <div class="levelrow"><span class="k">Est. price</span><span class="v">$${fmtPrice(p.est_price)}</span></div>
      <div class="levelrow"><span class="k">Est. quantity</span><span class="v">${p.est_base_qty}</span></div>
      <div class="sub2">This preview is locked in and expires in ${p.expires_in_s}s — confirm before then or preview again.</div>
    `;
    openModal("orderModal");
  } catch (e) {
    alert("Preview failed: " + e.message);
  }
}

async function confirmOrder(){
  if (!pendingOrder) return;
  if (Date.now() > pendingOrder.expires_at) {
    alert("This preview expired — please preview again.");
    closeModal("orderModal");
    return;
  }
  $("confirmOrderBtn").disabled = true;
  try {
    await fetchJSON("/market/api/order/place", {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ intent_id: pendingOrder.intent_id, confirm: true }),
    });
    closeModal("orderModal");
    $("qtyInput").value = "";
    pendingOrder = null;
    loadAccount();
    loadOrders();
  } catch (e) {
    alert("Order failed: " + e.message);
  } finally {
    $("confirmOrderBtn").disabled = false;
  }
}

let chatHistory = [];
function renderChatLog(){
  const log = $("chatLog");
  log.innerHTML = chatHistory.map(m =>
    `<div class="chatmsg ${m.role}">${m.content.replace(/</g,'&lt;')}</div>`
  ).join("");
  log.scrollTop = log.scrollHeight;
}

async function sendChat(){
  const input = $("chatInput");
  const text = input.value.trim();
  if (!text) return;
  input.value = "";
  chatHistory.push({ role: "user", content: text });
  renderChatLog();
  chatHistory.push({ role: "assistant", content: "…thinking" });
  renderChatLog();
  try {
    const j = await fetchJSON("/market/api/chat", {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ symbol: state.symbol, tf: state.tf, message: text, history: chatHistory.slice(0, -1) }),
    });
    chatHistory[chatHistory.length - 1] = { role: "assistant", content: j.text };
  } catch (e) {
    chatHistory[chatHistory.length - 1] = { role: "assistant", content: "Sorry — " + e.message };
  }
  renderChatLog();
}

function wireTradingAndSettings(){
  $("settingsBtn").onclick = () => { loadKeyStatus(); loadAutotradeConfig(); openModal("settingsModal"); };
  $("closeSettings").onclick = () => closeModal("settingsModal");
  $("closeOrder").onclick = () => closeModal("orderModal");
  $("cancelOrderBtn").onclick = () => closeModal("orderModal");
  $("confirmOrderBtn").onclick = confirmOrder;

  $("resetAcctBtn").onclick = async () => {
    if (!confirm("Reset your paper trading account back to $10,000 virtual USDT? This clears all holdings and order history.")) return;
    await fetch("/market/api/account/reset", { method: "POST" });
    loadAccount(); loadOrders();
  };

  $("saveNotify").onclick = async () => {
    try {
      await fetchJSON("/market/api/notify/config", {
        method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          account_sid: $("twSid").value, auth_token: $("twToken").value,
          from_number: $("twFrom").value, to_number: $("twTo").value, enabled: true,
        }),
      });
      $("twSid").value = ""; $("twToken").value = "";
      loadKeyStatus();
    } catch (e) { alert("Save failed: " + e.message); }
  };
  $("clearNotify").onclick = async () => {
    await fetch("/market/api/notify/config", { method: "DELETE" });
    loadKeyStatus();
  };
  $("testNotify").onclick = async () => {
    try { await fetchJSON("/market/api/notify/test", { method: "POST" }); alert("Test message sent — check WhatsApp."); }
    catch (e) { alert("Send failed: " + e.message); }
  };

  $("saveAutotrade").onclick = async () => {
    try {
      await fetchJSON("/market/api/autotrade/config", {
        method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          enabled: $("autotradeEnabled").checked,
          order_usdt: $("autotradeOrderUsdt").value || 100,
        }),
      });
      loadAutotradeConfig();
      loadSuggestions();
    } catch (e) { alert("Save failed: " + e.message); }
  };

  $("buyBtn").onclick = () => startOrder("BUY");
  $("sellBtn").onclick = () => startOrder("SELL");

  $("mainChartSelect").onchange = () => {
    state.mainIndicator = $("mainChartSelect").value;
    $("mainChartHint").textContent = state.mainIndicator === "price"
      ? ""
      : "— historical + projected range for this indicator, replacing candles until you switch back to Price.";
    applyMainChartDisplay();
  };

  $("levLeverageSlider").addEventListener("input", () => {
    $("levLeverageInput").value = $("levLeverageSlider").value;
    $("levXLabel").textContent = $("levLeverageSlider").value + "x";
    updateLiqPreview();
  });
  $("levLeverageInput").addEventListener("input", () => {
    let v = Math.max(1, Math.min(100, parseInt($("levLeverageInput").value, 10) || 1));
    $("levLeverageSlider").value = v;
    $("levXLabel").textContent = v + "x";
    updateLiqPreview();
  });
  $("levLongBtn").onclick = () => openLeveragePosition("LONG");
  $("levShortBtn").onclick = () => openLeveragePosition("SHORT");

  $("addAlertBtn").onclick = async () => {
    const price = $("alertPriceInput").value;
    const dir = $("alertDirInput").value;
    if (!price || Number(price) <= 0) { alert("Enter a target price."); return; }
    try {
      await fetchJSON("/market/api/alerts", {
        method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ symbol: state.symbol, target_price: price, direction: dir }),
      });
      $("alertPriceInput").value = "";
      loadAlerts();
    } catch (e) { alert("Could not set alert: " + e.message); }
  };

  $("chatFab").onclick = () => { $("chatPanel").classList.toggle("open"); };
  $("closeChat").onclick = () => $("chatPanel").classList.remove("open");
  $("chatSendBtn").onclick = sendChat;
  $("chatInput").addEventListener("keydown", e => { if (e.key === "Enter") sendChat(); });
}

function renderBacktest(result){
  const box = $("backtestBox");
  if (!result) {
    box.textContent = "Not run yet for this symbol/timeframe. Click Run backtest — first run can take a while.";
    candleSeries.setMarkers([]);
    renderSuggestedThresholds(null);
    return;
  }
  renderSignalMarkers(result.markers);
  renderSuggestedThresholds(result.suggested_thresholds);
  const bullets = result.buckets.filter(b => b.direction !== "neutral");
  if (!bullets.length) {
    box.textContent = `Ran over ${result.candles_used} candles (${result.lookback_days}d), but no bullish/bearish bars found in this window.`;
    return;
  }
  const rows = bullets.map(b => `
    <div class="levelrow">
      <span class="k">${b.regime} · ${b.direction} · ${b.horizon_bars} bars</span>
      <span class="v">n=${b.sample_size}, win ${Math.round(b.win_rate*100)}%, avg ${b.mean_return_pct >= 0 ? '+' : ''}${b.mean_return_pct}%</span>
    </div>`).join("");
  box.innerHTML = `
    <div class="sub2">${result.candles_used} candles over ${result.lookback_days}d, ${result.fee_bps_assumed}bps fee assumed. Historical only — not a guarantee of future behavior, and small sample sizes (n&lt;20) are noisy. Arrows on the chart mark where the signal crossed historically.</div>
    ${rows}
    ${renderScoreCalibration(result.score_calibration)}
  `;
}

function renderSuggestedThresholds(sug){
  const el = $("suggestedThresholds");
  if (!el) return;
  if (!sug || (sug.suggested_bullish_enter == null && sug.suggested_bearish_enter == null)) {
    el.innerHTML = "";
    return;
  }
  const bull = sug.suggested_bullish_enter != null
    ? `${sug.suggested_bullish_enter} (currently ${sug.current_bullish_enter})` : "not enough evidence";
  const bear = sug.suggested_bearish_enter != null
    ? `${sug.suggested_bearish_enter} (currently ${sug.current_bearish_enter})` : "not enough evidence";
  el.innerHTML = `
    <div class="sub2" style="margin-top:10px;">Suggested thresholds from this history (${sug.horizon_bars}-bar horizon) — informational only, nothing below changes automatically:</div>
    <div class="levelrow"><span class="k">Bullish enter</span><span class="v">${bull}</span></div>
    <div class="levelrow"><span class="k">Bearish enter</span><span class="v">${bear}</span></div>
  `;
}

function renderScoreCalibration(calib){
  if (!calib || !calib.length) return "";
  // one horizon only, to keep the table short — prefer the longer horizon
  // since it's less noisy bar-to-bar
  const horizons = [...new Set(calib.map(b => b.horizon_bars))];
  const h = Math.max(...horizons);
  const rows = calib.filter(b => b.horizon_bars === h && b.sample_size >= 5);
  if (!rows.length) return "";
  const cells = rows.map(b => `
    <div class="levelrow">
      <span class="k">score ${b.score_low}-${b.score_high}</span>
      <span class="v">n=${b.sample_size}, price up ${Math.round(b.win_rate*100)}% of the time, avg ${b.mean_return_pct >= 0 ? '+' : ''}${b.mean_return_pct}%</span>
    </div>`).join("");
  return `
    <div class="sub2" style="margin-top:10px;">
      Score calibration (${h}-bar horizon, long view — did price simply rise, regardless of the current 70/30 bullish/bearish cutoff). Informational only: this does not change how the live score works, but it's evidence you can use to judge whether 70/30 is a good cutoff for this symbol/timeframe.
    </div>
    ${cells}
  `;
}

async function loadBacktestCached(){
  try {
    const j = await fetchJSON(`/market/api/backtest/cached?symbol=${state.symbol}&tf=${state.tf}`);
    renderBacktest(j.result);
  } catch (e) { renderBacktest(null); }
}

async function runBacktest(){
  const btn = $("runBacktestBtn");
  btn.disabled = true;
  $("backtestBox").textContent = "Running walk-forward backtest — this can take a while on a cold cache…";
  try {
    const j = await fetchJSON(`/market/api/backtest?symbol=${state.symbol}&tf=${state.tf}`);
    renderBacktest(j.result);
  } catch (e) {
    $("backtestBox").textContent = "Backtest failed: " + e.message;
  } finally {
    btn.disabled = false;
  }
}

function onSelectionChanged(){
  buildTabs();
  buildTfRow();
  loadChart();
  loadSnapshot();
  resetAiView();
  loadCompare();
  loadCorrelation();
  loadAccount();
  loadOrders();
  loadAlerts();
  loadSuggestions();
  loadBacktestCached();
  loadLeveragePositions();
  updateLiqPreview();
  loadMultiTf();
}

function resetAiView(){
  // AI View only ever calls the LLM when the user explicitly clicks
  // "Refresh AI" — switching symbol/timeframe must never auto-trigger a
  // paid completion, so this just shows the cached read for the new
  // selection (if any) without fetching a fresh one.
  const key = state.symbol + "|" + state.tf;
  const box = $("aiView");
  if (aiCache[key]) {
    box.innerHTML = mdLite(aiCache[key]);
    box.className = "aiview";
  } else {
    box.textContent = 'Click "Refresh AI" for a read on this chart.';
    box.className = "aiview";
  }
}

document.addEventListener("DOMContentLoaded", () => {
  initCharts();
  buildTabs();
  buildTfRow();
  toggleCryptoOnlyPanels();
  wireTradingAndSettings();
  $("refreshAiBtn").onclick = () => loadAI(true);
  $("runBacktestBtn").onclick = runBacktest;

  $("openStrategyLabBtn").onclick = () => {
    if (!document.querySelectorAll("#stratEntryRows .stratcondrow").length) addStrategyEntryRow();
    $("stratSymbol").value = state.symbol;
    loadStrategyList();
    openModal("strategyModal");
  };
  $("closeStrategyModal").onclick = () => closeModal("strategyModal");
  $("addEntryRowBtn").onclick = () => addStrategyEntryRow();
  $("runStrategyBacktestBtn").onclick = runStrategyBacktest;
  $("saveStrategyBtn").onclick = saveStrategy;

  $("saveRiskConfigBtn").onclick = saveRiskConfig;
  $("resetKillSwitchBtn").onclick = resetKillSwitch;
  loadRisk();
  loadPerformance();

  loadMarkets();
  loadMainIndicatorList();
  loadChart();
  loadSnapshot();
  resetAiView();
  loadCompare();
  loadCorrelation();
  loadKeyStatus();
  loadAccount();
  loadOrders();
  loadAlerts();
  loadSuggestions();
  loadBacktestCached();
  loadLeveragePositions();
  updateLiqPreview();
  loadMultiTf();

  // gentle periodic refresh of chart+snapshot+compare (not AI, not backtest — both on-demand)
  setInterval(() => { loadChart(); loadSnapshot(); loadCompare(); loadOrders(); loadAccount(); loadAlerts(); loadSuggestions(); loadLeveragePositions(); loadRisk(); loadPerformance(); }, 20000);
});
</script>
</body>
</html>
"""
