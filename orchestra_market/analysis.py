# -*- coding: utf-8 -*-
"""
orchestra_market/analysis.py — assembles the full per-symbol/timeframe
snapshot (all computed numbers, matching the schema the dashboard and the
AI narrative both consume), and builds the strict, numbers-only prompt
that feeds the AI Orchestra router for the plain-language explanation.

Hard rule enforced by construction: the LLM never sees raw candles and
never sees a request to "predict" anything. It only ever sees a JSON
object of numbers we already computed, and is asked to describe what
those numbers show — not to guess a price.
"""

import json
import time

from . import data as market_data
from . import indicators as ind
from . import structure as struct
from . import regime as regime_mod
from . import signals as sig


def build_snapshot(symbol, timeframe):
    """Live path: fetches current candles, then hands off to
    compute_snapshot_from_candles() — the same function the backtest
    engine calls on historical slices, so live and backtested numbers can
    never silently drift apart from duplicated logic."""
    symbol = symbol.upper()
    candles = market_data.get_klines(symbol, timeframe)
    snap = compute_snapshot_from_candles(symbol, timeframe, candles)

    # Live-only supplementary context: current futures funding rate, open
    # interest, and spot order-book imbalance. These describe RIGHT NOW,
    # not a historical bar, so there's no clean way to include them in the
    # walk-forward backtest the way indicators are — and therefore no
    # backtested evidence yet for whether/how much they should move
    # signal_score. Deliberately kept OUT of compute_score and
    # compute_confluence_strength for that reason; they're attached here
    # only as extra context for the dashboard and the AI narrative to
    # mention alongside the score, never silently folded into it. Each
    # getter fails soft (returns None) if Binance futures data is
    # unavailable, so a hiccup here never breaks the rest of the snapshot.
    snap["funding_rate"] = market_data.get_funding_rate(symbol)
    snap["open_interest"] = market_data.get_open_interest(symbol)
    snap["order_book"] = market_data.get_order_book_imbalance(symbol)

    # Open interest TREND (real historical data — see data.py's
    # get_open_interest_history), not just the single live point above:
    # a rising/falling OI over the last day is what actually makes OI
    # informative ("fresh positioning" vs. "unwinding"), a snapshot alone
    # can't say that. Fails soft to None, same discipline as everything
    # else in this block.
    try:
        oi_hist = market_data.get_open_interest_history(symbol, period="1h", limit=25)
        if len(oi_hist) >= 2 and oi_hist[0]["value"]:
            change_pct = (oi_hist[-1]["value"] - oi_hist[0]["value"]) / oi_hist[0]["value"] * 100
            snap["open_interest_trend_pct_24h"] = round(change_pct, 2)
        else:
            snap["open_interest_trend_pct_24h"] = None
    except Exception:
        snap["open_interest_trend_pct_24h"] = None

    return snap


def compute_snapshot_from_candles(symbol, timeframe, candles):
    """Pure function: no network calls, no globals — just candles in,
    snapshot out. `candles` must already be the exact window the caller
    wants analyzed (for backtesting: candles[:i+1], nothing after i, or
    the walk-forward test isn't real)."""
    symbol = symbol.upper()
    if len(candles) < 30:
        raise market_data.DataError(f"not enough candle history for {symbol} {timeframe}")

    closes = [c["close"] for c in candles]
    highs = [c["high"] for c in candles]
    lows = [c["low"] for c in candles]
    volumes = [c["volume"] for c in candles]
    current_price = closes[-1]

    ema20 = ind.ema_last(closes, 20)
    ema50 = ind.ema_last(closes, 50)
    ema200 = ind.ema_last(closes, 200)

    rsi_all = ind.rsi_series(closes, 14)
    rsi_last = rsi_all[-1] if rsi_all else None

    macd_line, signal_line, hist = ind.macd(closes)
    macd_hist_last = hist[-1] if hist else None
    macd_hist_prev = hist[-2] if len(hist) > 1 else None
    macd_state = "bullish" if (macd_hist_last or 0) > 0 else "bearish" if macd_hist_last is not None else "unknown"

    bb_upper, bb_mid, bb_lower = ind.bollinger_bands(closes, 20, 2)
    bb_upper_last = bb_upper[-1] if bb_upper else None
    bb_mid_last = bb_mid[-1] if bb_mid else None
    bb_lower_last = bb_lower[-1] if bb_lower else None
    # Where price currently sits inside the band, 0 = lower band, 100 =
    # upper band (can go <0 or >100 if price has pushed outside the band
    # entirely) — gives the narrative a concrete number instead of just
    # "upper"/"lower" figures with no sense of proximity.
    bb_position_pct = None
    if bb_upper_last is not None and bb_lower_last is not None and (bb_upper_last - bb_lower_last):
        bb_position_pct = (current_price - bb_lower_last) / (bb_upper_last - bb_lower_last) * 100

    macd_line_last = macd_line[-1] if macd_line else None
    macd_signal_last = signal_line[-1] if signal_line else None

    atr_all = ind.atr_series(highs, lows, closes, 14)
    atr_last = atr_all[-1] if atr_all else None
    atr_recent = atr_all[-20:] if atr_all else []

    vwap_all = ind.vwap_session(highs, lows, closes, volumes)
    vwap_last = vwap_all[-1] if vwap_all else None

    vol_strength = ind.volume_strength(volumes)
    momentum = ind.momentum_pct(closes)

    swing_highs, swing_lows = struct.find_swings(highs, lows)
    trend_struct = struct.trend_structure(swing_highs, swing_lows)
    sr = struct.support_resistance(swing_highs, swing_lows, current_price)

    bb_width_pct = None
    if bb_upper_last and bb_lower_last and current_price:
        bb_width_pct = (bb_upper_last - bb_lower_last) / current_price * 100
    volatility_label = sig._label_volatility(bb_width_pct)

    regime_name, regime_reasons = regime_mod.classify_regime(
        closes, atr_last, atr_recent, bb_upper_last, bb_lower_last,
        trend_struct, ema20, ema50, ema200, current_price,
    )

    flags = sig.build_signal_flags(
        ema20, ema50, ema200, macd_hist_last, macd_hist_prev,
        rsi_last, vol_strength, current_price, sr["resistance"], sr["support"],
    )
    score = sig.compute_score(ema20, ema50, ema200, macd_hist_last, rsi_last,
                               vol_strength, regime_name, trend_struct)
    confluence_strength = sig.compute_confluence_strength(score, flags, regime_name)
    trend = sig.trend_label(trend_struct, ema20, ema50, ema200)
    momentum_lbl = sig.momentum_label(momentum)

    ema_alignment = sig._ema_alignment_str(ema20, ema50, ema200)

    def r(v, nd=6):
        return round(v, nd) if isinstance(v, (int, float)) else v

    snapshot = {
        "symbol": symbol,
        "label": market_data.SYMBOL_LABELS.get(symbol, symbol),
        "timeframe": timeframe,
        "price": r(current_price, 4),
        "trend": trend,
        "regime": regime_name,
        "regime_reasons": regime_reasons,
        "trend_structure": trend_struct,
        "rsi": r(rsi_last, 1) if rsi_last is not None else None,
        "rsi_zone": ("overbought" if (rsi_last or 0) >= 70 else
                     "oversold" if rsi_last is not None and rsi_last <= 30 else
                     "neutral" if rsi_last is not None else None),
        "macd": macd_state,
        "macd_line": r(macd_line_last, 6),
        "macd_signal_line": r(macd_signal_last, 6),
        "macd_histogram": r(macd_hist_last, 6),
        "ema20": r(ema20, 4),
        "ema50": r(ema50, 4),
        "ema200": r(ema200, 4),
        "ema_alignment": ema_alignment,
        "vwap": r(vwap_last, 4),
        "atr": r(atr_last, 4),
        "bollinger_upper": r(bb_upper_last, 4),
        "bollinger_mid": r(bb_mid_last, 4),
        "bollinger_lower": r(bb_lower_last, 4),
        "bollinger_position_pct": r(bb_position_pct, 1),
        "volume_strength": r(vol_strength, 2),
        "volatility": volatility_label,
        "momentum_pct": r(momentum, 2),
        "momentum": momentum_lbl,
        "support": r(sr["support"], 4),
        "resistance": r(sr["resistance"], 4),
        "support_levels": sr["support_levels"],
        "resistance_levels": sr["resistance_levels"],
        "signal_score": score,
        "confluence_strength": confluence_strength,
        "signals": flags,
    }
    return snapshot


def build_compare(timeframe, market="crypto"):
    """Scoped to ONE market group (crypto, us, europe, china, japan) —
    the compare table is meant to size up symbols the user is actively
    choosing between, which only makes sense within a market/session,
    not BTC vs. a Tokyo stock in the same table."""
    out = []
    symbols = market_data.MARKET_GROUPS.get(market)
    if not symbols:
        raise market_data.DataError(f"unknown market group {market}")
    for symbol in symbols:
        try:
            snap = build_snapshot(symbol, timeframe)
            ticker = market_data.get_ticker_24h(symbol)
            out.append({
                "symbol": symbol,
                "label": snap["label"],
                "price": snap["price"],
                "price_change_pct_24h": round(ticker["price_change_pct"], 2),
                "trend": snap["trend"],
                "rsi": snap["rsi"],
                "momentum": snap["momentum"],
                "signal_score": snap["signal_score"],
                "regime": snap["regime"],
            })
        except market_data.DataError as e:
            out.append({"symbol": symbol, "error": str(e)})
    return out


MULTI_TF_TIMEFRAMES = ["5m", "15m", "1h", "4h", "1d"]
_MULTI_TF_MIN_ALIGNED = 4  # out of 5 — how many timeframes must agree for a "strong" verdict


def build_multi_tf(symbol):
    """One symbol, read across every timeframe at once — the whole point
    being that a single-timeframe read can be misleading (e.g. bullish on
    4h while actually range-bound on 1h). 'alignment' is a plain-language
    verdict (strong_bullish / strong_bearish / mixed), not a new score —
    it's just a count of how many of the 5 timeframes' OWN trend labels
    agree, computed from the exact same build_snapshot() every other
    panel uses, so it can never silently drift from what's shown
    elsewhere for a given timeframe."""
    symbol = symbol.upper()
    rows = []
    bullish = 0
    bearish = 0
    ok_count = 0
    for tf in MULTI_TF_TIMEFRAMES:
        try:
            snap = build_snapshot(symbol, tf)
            rows.append({
                "timeframe": tf,
                "regime": snap["regime"],
                "trend": snap["trend"],
                "rsi": snap["rsi"],
                "macd": snap["macd"],
                "signal_score": snap["signal_score"],
                "updated_at": round(time.time()),
            })
            ok_count += 1
            if snap["trend"] == "bullish":
                bullish += 1
            elif snap["trend"] == "bearish":
                bearish += 1
        except market_data.DataError as e:
            rows.append({"timeframe": tf, "error": str(e)})

    if ok_count == 0:
        alignment = "unknown"
    elif bullish >= _MULTI_TF_MIN_ALIGNED:
        alignment = "strong_bullish"
    elif bearish >= _MULTI_TF_MIN_ALIGNED:
        alignment = "strong_bearish"
    else:
        alignment = "mixed"

    return {
        "symbol": symbol,
        "label": market_data.SYMBOL_LABELS.get(symbol, symbol),
        "rows": rows,
        "alignment": alignment,
        "bullish_count": bullish, "bearish_count": bearish, "timeframes_ok": ok_count,
    }


_ANALYSIS_SYSTEM = (
    "You are a market-data narrator for a technical-analysis dashboard. "
    "You will be given ONE JSON object of numbers already computed by a "
    "deterministic indicator engine (EMA, RSI, MACD, Bollinger Bands, ATR, "
    "VWAP, swing-based support/resistance, a regime classifier, and a "
    "confluence_strength — NOT a probability, just a count of how many "
    "indicators currently agree). Your job is to give a READ ON EVERY "
    "INDICATOR GROUP below, not just price/trend — aim for 5-8 sentences "
    "total, roughly one per group:\n"
    "  1) Trend/EMA stack (ema20/ema50/ema200, ema_alignment)\n"
    "  2) RSI (rsi, rsi_zone — say overbought/oversold/neutral explicitly)\n"
    "  3) MACD (macd_line vs macd_signal_line, macd_histogram direction — "
    "rising or fading)\n"
    "  4) Bollinger Bands (bollinger_position_pct — near 0 = at the lower "
    "band, near 100 = at the upper band, >100 or <0 = price has pushed "
    "outside the band)\n"
    "  5) Volume/volatility (volume_strength, volatility, atr)\n"
    "  6) Positioning/liquidity context IF present (funding_rate, "
    "open_interest + open_interest_trend_pct_24h, order_book) — skip this "
    "sentence if these are null/missing rather than inventing a value\n\n"
    "Hard rules:\n"
    "- Never invent a number that is not in the JSON. Use the exact support/"
    "resistance/price figures given.\n"
    "- Never predict a future price or give a BUY/SELL instruction.\n"
    "- Frame the read as a scenario: what the current structure suggests, "
    "what level would confirm it, and what level would invalidate it.\n"
    "- Mention the regime (trend/range/high_volatility/breakout/breakdown) "
    "because it changes how the other numbers should be read.\n"
    "- If a 'historical_backtest' object is present, cite its actual "
    "numbers (sample size, win rate, mean return) instead of treating the "
    "signal_score alone as if it were meaningful on its own — the backtest "
    "numbers are what give the score any real-world grounding. If sample "
    "size is small (under ~20), say so explicitly rather than treating the "
    "stats as reliable.\n"
    "- The JSON may include 'funding_rate' (perpetual futures funding, "
    "positive = leveraged longs paying shorts = crowded-long positioning; "
    "negative = crowded-short), 'open_interest' (total leveraged futures "
    "positioning size), and 'order_book' (top-of-book bid/ask volume "
    "imbalance, -1 to +1, a snapshot of standing limit orders that can "
    "flip in seconds). These are extra positioning/liquidity context, NOT "
    "part of signal_score — mention them only as separate context (e.g. "
    "'funding is mildly positive, suggesting longs are a bit crowded'), "
    "never as if they were folded into the score or as a prediction.\n"
    "- Keep it tight and professional, no hype language, no emoji.\n"
    "- Format as plain prose paragraphs. Do not use markdown headers (#, "
    "##) — this renders in a small side panel, not a document. You may "
    "use **bold** sparingly for a key number or level, and a short '- ' "
    "list only if you have 3+ genuinely separate points.\n"
    "- Respond in English unless the JSON itself indicates otherwise."
)


def build_analysis_prompt(snapshot, backtest_stats=None):
    payload = dict(snapshot)
    if backtest_stats:
        payload["historical_backtest"] = backtest_stats
    return json.dumps(payload, ensure_ascii=False)


def get_ai_narrative(snapshot, router, task="fast", backtest_stats=None):
    """Stateless call to the app's own LLMRouter — same pattern as the
    Game Vision AI Jam feature: no session, no chat history, just a single
    completion over data we already computed. `backtest_stats`, when
    available, is the same-regime/same-direction bucket from backtest.py —
    this is what lets the model say something like "in 41 similar
    historical setups, median forward return was 0.8%" instead of just
    repeating the bare score."""
    if router is None:
        raise RuntimeError("no router configured for market analysis")
    messages = [
        {"role": "system", "content": _ANALYSIS_SYSTEM},
        {"role": "user", "content": build_analysis_prompt(snapshot, backtest_stats)},
    ]
    resp = router.complete(messages, task=task)
    return resp.text.strip()
