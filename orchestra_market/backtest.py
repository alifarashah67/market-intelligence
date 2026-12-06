# -*- coding: utf-8 -*-
"""
orchestra_market/backtest.py — walk-forward validation of the signal
engine itself.

The whole point of this module: `signal_score` and `confluence_strength`
are just arithmetic over indicators until someone checks whether they
actually correlate with what price does afterward. This runs that check.

Method:
  - Fetch extended historical candles (data.get_klines_range).
  - Walk forward one CLOSED candle at a time. At bar i, only
    candles[:i+1] are visible — never anything after i (no look-ahead).
  - Reuse the exact same snapshot computation the live dashboard uses
    (analysis.compute_snapshot_from_candles), so a backtested score means
    the same thing a live score means.
  - At each bar, bucket by (regime, direction) where direction is
    "bullish" (score >= BULLISH_ENTER), "bearish" (score <= BEARISH_ENTER),
    or "neutral" otherwise, and record the forward return at each horizon
    in HORIZONS_BARS, net of an assumed round-trip fee/slippage cost.
  - Aggregate per bucket: sample size, win rate, mean/median forward
    return, expectancy, mean MFE/MAE, and a simple (non-compounding,
    overlapping-trades-allowed) drawdown of the cumulative return curve.

Explicitly NOT a full portfolio simulator: trades overlap (every bullish
bar counts, whether or not a "previous" bullish trade would still be
open), there's no compounding, no capital allocation model, no walk-
forward re-optimization of the score's own thresholds. It answers one
narrow question well — "historically, when the score looked like X in
regime Y, what actually happened next" — and should be read as exactly
that, not as a strategy equity curve.
"""

import statistics
import threading
import time

from . import data as market_data
from . import indicators as ind
from . import structure as struct
from . import regime as regime_mod
from . import signals as sig
from . import analysis as market_analysis

FEE_BPS = 10  # assumed round-trip cost: 0.10% (2x ~0.05% taker), conservative for testnet-grade validation
HORIZONS_BARS = [5, 20]  # "short" and "long" horizon, in bars of whatever timeframe is being tested

BULLISH_ENTER = 70
BEARISH_ENTER = 30

WARMUP_BARS = 210  # EMA200 needs 200, plus a little buffer for swing/structure lookback

# Historical window per timeframe — long enough for a meaningful sample,
# short enough that pagination stays reasonable (a handful of requests).
DEFAULT_LOOKBACK_DAYS = {
    "5m": 14, "15m": 30, "1h": 180, "4h": 365, "1d": 730,
}

_cache = {}  # (symbol, timeframe) -> (fetched_at, result)
_cache_lock = threading.Lock()
_CACHE_TTL_S = 3600


class BacktestError(Exception):
    pass


def _direction_for(score):
    if score >= BULLISH_ENTER:
        return "bullish"
    if score <= BEARISH_ENTER:
        return "bearish"
    return "neutral"


def _bucket_stats(samples):
    """samples: list of dicts with keys ret (net forward return, fraction),
    mfe, mae. Returns the aggregated stats dict, or None if empty."""
    if not samples:
        return None
    rets = [s["ret"] for s in samples]
    wins = [r for r in rets if r > 0]
    n = len(rets)

    # simple, non-compounding cumulative curve for a rough drawdown read
    cum = 0.0
    peak = 0.0
    max_dd = 0.0
    for r in rets:
        cum += r
        peak = max(peak, cum)
        max_dd = min(max_dd, cum - peak)

    return {
        "sample_size": n,
        "win_rate": round(len(wins) / n, 3),
        "mean_return_pct": round(statistics.mean(rets) * 100, 3),
        "median_return_pct": round(statistics.median(rets) * 100, 3),
        "expectancy_pct": round(statistics.mean(rets) * 100, 3),  # same as mean net return per trade
        "mean_mfe_pct": round(statistics.mean(s["mfe"] for s in samples) * 100, 3),
        "mean_mae_pct": round(statistics.mean(s["mae"] for s in samples) * 100, 3),
        "max_drawdown_pct": round(max_dd * 100, 3),
    }


def _run(symbol, timeframe, lookback_days):
    symbol = symbol.upper()
    if symbol not in market_data.CRYPTO_SYMBOLS:
        # get_klines_range()'s startTime/endTime pagination is Binance-
        # specific; Yahoo's chart API doesn't support that shape the same
        # way, so backtesting stock/index symbols isn't wired yet — an
        # honest "not yet" rather than a silently wrong result.
        raise BacktestError(f"backtest is crypto-only for now — {symbol} isn't supported yet")
    end_ms = int(time.time() * 1000)
    start_ms = end_ms - lookback_days * 24 * 3600 * 1000
    candles = market_data.get_klines_range(symbol, timeframe, start_ms, end_ms)

    if len(candles) < WARMUP_BARS + max(HORIZONS_BARS) + 20:
        raise BacktestError(
            f"not enough history for {symbol} {timeframe} "
            f"({len(candles)} candles, need at least {WARMUP_BARS + max(HORIZONS_BARS) + 20})")

    closes = [c["close"] for c in candles]
    highs = [c["high"] for c in candles]
    lows = [c["low"] for c in candles]

    fee = FEE_BPS / 10000.0
    max_h = max(HORIZONS_BARS)

    # buckets[(regime, direction, horizon)] -> list of sample dicts
    buckets = {}
    # decile_buckets[(decile, horizon)] -> list of sample dicts, using a
    # single consistent "long view" convention (win = price rose over the
    # horizon) regardless of the current 70/30 bullish/bearish cutoff — this
    # is what makes it possible to see the whole 0-100 score range as one
    # comparable curve, instead of only ever looking at the two buckets the
    # live thresholds already carve out. Informational only: nothing here
    # feeds back into live scoring automatically.
    decile_buckets = {}
    # Chart markers: only the CROSSING points (direction changed vs the
    # previous bar), not every directional bar — otherwise a long trend
    # would paint a solid wall of markers instead of the handful of
    # moments the signal actually flipped.
    markers = []
    prev_direction = None

    # Cap the lookback window the same way the live dashboard does
    # (data.get_klines() default limit) — both for speed (this loop would
    # otherwise be O(n^2), recomputing indicators over an ever-growing
    # window) and for faithfulness: a backtested score should be computed
    # from the same amount of context the live score actually gets.
    max_window = market_data._KLINE_LIMIT

    last_i = len(candles) - max_h - 1
    for i in range(WARMUP_BARS, last_i + 1):
        window = candles[max(0, i + 1 - max_window):i + 1]
        try:
            snap = market_analysis.compute_snapshot_from_candles(symbol, timeframe, window)
        except Exception:
            continue

        direction = _direction_for(snap["signal_score"])
        regime_name = snap["regime"]
        entry = closes[i]
        if entry <= 0:
            continue

        if direction != prev_direction and direction != "neutral":
            markers.append({
                "time": candles[i]["t"] // 1000, "direction": direction,
                "score": snap["signal_score"], "price": entry,
            })
        prev_direction = direction

        for h in HORIZONS_BARS:
            exit_price = closes[i + h]
            raw_ret = (exit_price - entry) / entry

            fwd_highs = highs[i + 1:i + h + 1]
            fwd_lows = lows[i + 1:i + h + 1]
            if not fwd_highs or not fwd_lows:
                continue

            if direction == "bearish":
                net_ret = -raw_ret - fee     # "being right" means price fell
                mfe = (entry - min(fwd_lows)) / entry
                mae = (max(fwd_highs) - entry) / entry
            else:
                net_ret = raw_ret - fee      # bullish AND neutral read as a long view
                mfe = (max(fwd_highs) - entry) / entry
                mae = (entry - min(fwd_lows)) / entry

            key = (regime_name, direction, h)
            buckets.setdefault(key, []).append({"ret": net_ret, "mfe": mfe, "mae": mae})

            # long-view sample, independent of direction/regime: did price
            # simply rise over this horizon, net of fee, given this score?
            long_ret = raw_ret - fee
            long_mfe = (max(fwd_highs) - entry) / entry
            long_mae = (entry - min(fwd_lows)) / entry
            decile = min(9, max(0, int(snap["signal_score"]) // 10))
            dkey = (decile, h)
            decile_buckets.setdefault(dkey, []).append(
                {"ret": long_ret, "mfe": long_mfe, "mae": long_mae})

    out = {
        "symbol": symbol, "timeframe": timeframe, "lookback_days": lookback_days,
        "candles_used": len(candles), "fee_bps_assumed": FEE_BPS,
        "bars_tested": max(0, last_i - WARMUP_BARS + 1),
        "buckets": [],
        "markers": markers,
        "score_calibration": [],
    }
    for (regime_name, direction, h), samples in buckets.items():
        stats = _bucket_stats(samples)
        if stats:
            out["buckets"].append({
                "regime": regime_name, "direction": direction, "horizon_bars": h,
                **stats,
            })
    out["buckets"].sort(key=lambda b: (b["regime"], b["direction"], b["horizon_bars"]))

    for (decile, h), samples in decile_buckets.items():
        stats = _bucket_stats(samples)
        if stats:
            out["score_calibration"].append({
                "score_low": decile * 10, "score_high": decile * 10 + 9,
                "horizon_bars": h, **stats,
            })
    out["score_calibration"].sort(key=lambda b: (b["horizon_bars"], b["score_low"]))
    out["suggested_thresholds"] = _suggest_thresholds(out["score_calibration"])
    return out


# Minimum evidence bar before a decile counts toward a threshold suggestion
# at all — small-sample deciles are noise, not signal.
_MIN_DECILE_SAMPLES = 20
_SUGGEST_WIN_RATE = 0.55   # bullish candidate: long-view win rate at/above this
_SUGGEST_LOSE_RATE = 0.45  # bearish candidate: long-view win rate at/below this


def _suggest_thresholds(score_calibration):
    """Purely informational: looks at the score_calibration curve (long
    horizon only, for stability) and reports the lowest score where
    "price went up" held up well enough, and the highest score where it
    consistently didn't — i.e. what 70/30 WOULD be if it were fit to this
    symbol/timeframe's own history instead of picked as a round number.

    This NEVER changes BULLISH_ENTER/BEARISH_ENTER automatically. It's
    surfaced in the UI as a suggestion for a human to look at and decide
    whether to act on — see the module docstring's stance on not silently
    altering live scoring behavior without independently verifiable
    evidence."""
    if not score_calibration:
        return None
    horizon = max(b["horizon_bars"] for b in score_calibration)
    deciles = sorted(
        (b for b in score_calibration if b["horizon_bars"] == horizon),
        key=lambda b: b["score_low"])
    if not deciles:
        return None

    # bullish: scan from the top decile downward; keep extending the
    # suggested threshold down as long as every decile from there up still
    # clears the win-rate bar (with enough samples to trust it).
    bullish_threshold = None
    for b in reversed(deciles):
        if b["sample_size"] < _MIN_DECILE_SAMPLES or b["win_rate"] < _SUGGEST_WIN_RATE:
            break
        bullish_threshold = b["score_low"]

    # bearish: scan from the bottom decile upward, same idea in reverse.
    bearish_threshold = None
    for b in deciles:
        if b["sample_size"] < _MIN_DECILE_SAMPLES or b["win_rate"] > _SUGGEST_LOSE_RATE:
            break
        bearish_threshold = b["score_high"]

    return {
        "horizon_bars": horizon,
        "current_bullish_enter": BULLISH_ENTER,
        "current_bearish_enter": BEARISH_ENTER,
        "suggested_bullish_enter": bullish_threshold,
        "suggested_bearish_enter": bearish_threshold,
        "note": ("Based on this run's history only, min "
                 f"{_MIN_DECILE_SAMPLES} samples/decile required. "
                 "Informational — does not change live scoring."),
    }


def run_backtest(symbol, timeframe, lookback_days=None, force=False):
    lookback_days = lookback_days or DEFAULT_LOOKBACK_DAYS.get(timeframe, 90)
    key = (symbol.upper(), timeframe, lookback_days)
    if not force:
        with _cache_lock:
            hit = _cache.get(key)
        if hit and time.time() - hit[0] < _CACHE_TTL_S:
            return hit[1]

    result = _run(symbol, timeframe, lookback_days)
    with _cache_lock:
        _cache[key] = (time.time(), result)
    return result


def get_cached_result(symbol, timeframe):
    """Peek-only: returns a cached backtest result for this symbol/
    timeframe if one exists, without ever triggering a fresh (slow) run.
    Used by the dashboard to show "not run yet" vs the real numbers
    without silently kicking off an expensive computation on page load."""
    key_prefix = symbol.upper()
    with _cache_lock:
        for (s, tf, _ld), (fetched_at, result) in _cache.items():
            if s == key_prefix and tf == timeframe:
                if time.time() - fetched_at < _CACHE_TTL_S:
                    return result
    return None


def cached_stats_for(symbol, timeframe, regime_name, direction, horizon_bars=None):
    """Like stats_for(), but NEVER triggers a fresh (slow) backtest run —
    only returns something if this symbol/timeframe is already cached.
    Used by the AI narrative/chat routes so a cache-miss can't turn a
    normal analysis request into a multi-second backtest run."""
    key_prefix = symbol.upper()
    with _cache_lock:
        match = next((v for (s, tf, _ld), v in _cache.items() if s == key_prefix and tf == timeframe), None)
    if not match:
        return None
    result = match[1]
    candidates = [b for b in result["buckets"]
                  if b["regime"] == regime_name and b["direction"] == direction]
    if not candidates:
        return None
    if horizon_bars is not None:
        for b in candidates:
            if b["horizon_bars"] == horizon_bars:
                return b
    return candidates[0]


def stats_for(symbol, timeframe, regime_name, direction, horizon_bars=None):
    """Convenience lookup used by market.py to pull "here's what happened
    historically in situations like this" for the CURRENT regime/direction,
    to show alongside the live score instead of the score standing alone."""
    try:
        result = run_backtest(symbol, timeframe)
    except BacktestError:
        return None
    candidates = [b for b in result["buckets"]
                  if b["regime"] == regime_name and b["direction"] == direction]
    if not candidates:
        return None
    if horizon_bars is not None:
        for b in candidates:
            if b["horizon_bars"] == horizon_bars:
                return b
    return candidates[0]
