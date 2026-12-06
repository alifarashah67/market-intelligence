# -*- coding: utf-8 -*-
"""
orchestra_market/projection.py — a forward-looking VOLATILITY RANGE, not
a price prediction.

The user explicitly asked for something drawn past the last candle. The
honest version of that is a standard random-walk-with-drift volatility
projection: the center path extrapolates the recent drift (average
per-bar return), and the band around it widens with sqrt(time) scaled by
ATR — the same math behind "expected move" bands options traders use.
It answers "how far might price realistically wander, statistically,
given how it's been moving" — NOT "here is where price will be."

This is deliberately kept separate from analysis.py/backtest.py: it
never touches the LLM, never claims to know direction with certainty,
and every caller (market.py) is expected to render it with an explicit
on-screen disclaimer — see PROJECTION_DISCLAIMER below, reused verbatim
in the UI so the wording can't drift out of sync.
"""

import math
import random
from statistics import pstdev

from . import data as market_data
from . import indicators as ind

DEFAULT_HORIZON_BARS = 20
DRIFT_LOOKBACK_BARS = 20
_MIN_SERIES_POINTS = 15  # below this, a projection is more noise than signal

MC_PATHS = 2000            # Monte Carlo sample paths for the envelope
MC_BAND_LOW_PCTL = 10      # envelope = 10th..90th percentile across paths at each bar
MC_BAND_HIGH_PCTL = 90

PROJECTION_DISCLAIMER = (
    "Statistical volatility range, not a prediction. The shaded band is the "
    "10th-90th percentile of 2,000 simulated random-walk paths (same drift/ATR "
    "as before); the jagged center line is ONE of those simulated paths shown "
    "for texture, not the expected path — the actual expected value is the "
    "smooth midpoint of the band. Actual price regularly moves outside the "
    "band, especially around news events."
)

GENERIC_PROJECTION_DISCLAIMER = (
    "Statistical range, not a prediction. The shaded band is the "
    "10th-90th percentile of 2,000 simulated random-walk paths from this "
    "indicator's own recent drift/volatility (not from price); the jagged "
    "center line is ONE of those simulated paths, shown for texture, not "
    "the expected value. Actual values regularly move outside this band."
)

# Every indicator the UI can swap into the main chart. "source":"candle"
# ones are derived from the same klines the price chart already uses;
# the other three have genuinely separate history sources (see data.py /
# ob_history.py) because they don't exist per-candle.
INDICATOR_META = {
    "price":          {"label": "Price",              "source": "candle", "bounds": None},
    "ema20":          {"label": "EMA 20",              "source": "candle", "bounds": None},
    "ema50":          {"label": "EMA 50",              "source": "candle", "bounds": None},
    "ema200":         {"label": "EMA 200",             "source": "candle", "bounds": None},
    "volume":         {"label": "Volume",              "source": "candle", "bounds": (0, None)},
    "rsi":            {"label": "RSI (14)",            "source": "candle", "bounds": (0, 100)},
    "macd_line":      {"label": "MACD line",           "source": "candle", "bounds": None},
    "macd_signal":    {"label": "MACD signal",         "source": "candle", "bounds": None},
    "macd_hist":      {"label": "MACD histogram",      "source": "candle", "bounds": None},
    "bb_upper":       {"label": "Bollinger upper",     "source": "candle", "bounds": None},
    "bb_mid":         {"label": "Bollinger mid",       "source": "candle", "bounds": None},
    "bb_lower":       {"label": "Bollinger lower",     "source": "candle", "bounds": None},
    "funding_rate":   {"label": "Funding rate (%)",    "source": "funding", "bounds": None},
    "open_interest":  {"label": "Open interest",       "source": "oi", "bounds": (0, None)},
    "order_book_imbalance": {"label": "Order book imbalance", "source": "ob", "bounds": (-1, 1)},
}

_TF_INTERVAL_S = {"5m": 300, "15m": 900, "1h": 3600, "4h": 14400, "1d": 86400}


class ProjectionError(Exception):
    pass


def compute_projection(symbol, timeframe, horizon_bars=DEFAULT_HORIZON_BARS):
    symbol = symbol.upper()
    candles = market_data.get_klines(symbol, timeframe)
    if len(candles) < DRIFT_LOOKBACK_BARS + 15:
        raise ProjectionError(f"not enough history for {symbol} {timeframe}")

    closes = [c["close"] for c in candles]
    highs = [c["high"] for c in candles]
    lows = [c["low"] for c in candles]
    last_close = closes[-1]
    last_time = candles[-1]["t"] // 1000

    # bar interval in seconds, so future timestamps line up on the chart
    interval_s = {"5m": 300, "15m": 900, "1h": 3600, "4h": 14400, "1d": 86400}.get(timeframe, 3600)

    # drift: average per-bar return over the recent lookback window —
    # simple and transparent, deliberately not a fitted/optimized model
    recent = closes[-DRIFT_LOOKBACK_BARS - 1:]
    per_bar_returns = [(recent[i] - recent[i - 1]) / recent[i - 1] for i in range(1, len(recent)) if recent[i - 1]]
    drift_per_bar = sum(per_bar_returns) / len(per_bar_returns) if per_bar_returns else 0.0
    # damp extreme drift so a short violent run doesn't extrapolate into
    # something absurd over 20 bars — cap at +/-1% per bar
    drift_per_bar = max(-0.01, min(0.01, drift_per_bar))

    atr_series = ind.atr_series(highs, lows, closes, 14)
    atr_last = next((a for a in reversed(atr_series) if a is not None), None)
    atr_pct = (atr_last / last_close) if (atr_last and last_close) else 0.02  # sane fallback

    # Monte Carlo: simulate MC_PATHS independent random-walk-with-drift
    # paths, each bar's per-bar return drawn as drift_per_bar + gaussian
    # noise scaled by atr_pct (ATR-as-typical-bar-move is the same
    # volatility input the old closed-form band used — this just samples
    # the distribution instead of computing its formula directly, so the
    # statistics are unchanged, only how they're rendered). One of the
    # paths (path index 0) is kept as-is to plot as a textured "sample
    # path" line — real price series look jagged because they ARE one
    # realization of a noisy process, not the smooth mean of many.
    rng = random.Random()
    all_paths = []  # all_paths[p][h-1] = price at horizon step h for path p
    for _p in range(MC_PATHS):
        price = last_close
        path = []
        for _h in range(horizon_bars):
            step_return = drift_per_bar + rng.gauss(0.0, atr_pct)
            price = max(0.0, price * (1 + step_return))
            path.append(price)
        all_paths.append(path)

    sample_path = all_paths[0]

    def _percentile(values, pct):
        s = sorted(values)
        idx = min(len(s) - 1, max(0, int(round((pct / 100.0) * (len(s) - 1)))))
        return s[idx]

    points = []
    for h in range(1, horizon_bars + 1):
        step_prices = [p[h - 1] for p in all_paths]
        low = _percentile(step_prices, MC_BAND_LOW_PCTL)
        high = _percentile(step_prices, MC_BAND_HIGH_PCTL)
        mean = sum(step_prices) / len(step_prices)
        points.append({
            "t": last_time + h * interval_s,
            "center": round(sample_path[h - 1], 6),   # one simulated path — jagged, for texture
            "mean": round(mean, 6),                    # expected value — smooth, this is the actual statistic
            "upper": round(high, 6),
            "lower": round(low, 6),
        })

    return {
        "symbol": symbol, "timeframe": timeframe,
        "last_price": last_close, "last_time": last_time,
        "horizon_bars": horizon_bars, "drift_per_bar_pct": round(drift_per_bar * 100, 4),
        "atr_pct": round(atr_pct * 100, 3),
        "method": f"monte_carlo ({MC_PATHS} paths, {MC_BAND_LOW_PCTL}-{MC_BAND_HIGH_PCTL}th pctl band)",
        "points": points,
        "disclaimer": PROJECTION_DISCLAIMER,
    }


def _candle_indicator_series(symbol, timeframe, indicator):
    candles = market_data.get_klines(symbol, timeframe)
    closes = [c["close"] for c in candles]
    highs = [c["high"] for c in candles]
    lows = [c["low"] for c in candles]
    volumes = [c["volume"] for c in candles]
    times = [c["t"] // 1000 for c in candles]

    if indicator == "price":
        values = closes
    elif indicator == "ema20":
        values = ind.ema_series(closes, 20)
    elif indicator == "ema50":
        values = ind.ema_series(closes, 50)
    elif indicator == "ema200":
        values = ind.ema_series(closes, 200)
    elif indicator == "volume":
        values = volumes
    elif indicator == "rsi":
        values = ind.rsi_series(closes, 14)
    elif indicator in ("macd_line", "macd_signal", "macd_hist"):
        macd_line, macd_signal, macd_hist = ind.macd(closes)
        values = {"macd_line": macd_line, "macd_signal": macd_signal, "macd_hist": macd_hist}[indicator]
    elif indicator in ("bb_upper", "bb_mid", "bb_lower"):
        bb_upper, bb_mid, bb_lower = ind.bollinger_bands(closes)
        values = {"bb_upper": bb_upper, "bb_mid": bb_mid, "bb_lower": bb_lower}[indicator]
    else:
        raise ProjectionError(f"unknown indicator {indicator}")

    series = [{"t": t, "value": v} for t, v in zip(times, values) if v is not None]
    return series


def compute_indicator_series(symbol, timeframe, indicator):
    """Historical (t, value) pairs for any swappable main-chart indicator —
    used by the frontend to draw it in the big panel. Raises
    ProjectionError on an unknown indicator or on a data fetch failure."""
    symbol = symbol.upper()
    meta = INDICATOR_META.get(indicator)
    if not meta:
        raise ProjectionError(f"unknown indicator {indicator}")

    if meta["source"] == "candle":
        series = _candle_indicator_series(symbol, timeframe, indicator)
    elif meta["source"] == "funding":
        series = [{"t": p["t"], "value": p["value"]} for p in market_data.get_funding_rate_history(symbol)]
    elif meta["source"] == "oi":
        series = [{"t": p["t"], "value": p["value"]} for p in market_data.get_open_interest_history(symbol)]
    elif meta["source"] == "ob":
        from . import ob_history as market_ob_history
        series = [{"t": p["t"], "value": p["value"]} for p in market_ob_history.get_history(symbol)]
    else:
        raise ProjectionError(f"unknown indicator source for {indicator}")

    return {"symbol": symbol, "indicator": indicator, "label": meta["label"], "series": series}


def compute_generic_projection(symbol, timeframe, indicator, horizon_bars=DEFAULT_HORIZON_BARS):
    """The same random-walk-with-drift idea as compute_projection(), but
    generalized to any series instead of price+ATR specifically: drift is
    the recent average per-bar CHANGE (not %, since indicators like MACD
    cross zero and RSI is bounded — a percent-return model breaks on
    both), and the band width is that same window's own volatility
    (population stdev of per-bar changes) scaled by sqrt(h). Bounded
    indicators (RSI 0-100, etc.) get their band clamped to stay honest
    about what's actually possible."""
    symbol = symbol.upper()
    meta = INDICATOR_META.get(indicator)
    if not meta:
        raise ProjectionError(f"unknown indicator {indicator}")

    data = compute_indicator_series(symbol, timeframe, indicator)
    series = data["series"]
    if len(series) < _MIN_SERIES_POINTS:
        raise ProjectionError(
            f"not enough history yet for {meta['label']} — "
            f"only {len(series)} point(s) recorded so far"
        )

    times = [p["t"] for p in series]
    values = [p["value"] for p in series]
    last_value = values[-1]
    last_time = times[-1]

    if meta["source"] == "candle":
        interval_s = _TF_INTERVAL_S.get(timeframe, 3600)
    else:
        # irregular natural sampling (funding settlements, OI snapshots,
        # our own OB poll) — use the median actual gap between the most
        # recent points instead of assuming a fixed candle interval
        gaps = [times[i] - times[i - 1] for i in range(max(1, len(times) - DRIFT_LOOKBACK_BARS), len(times))]
        gaps = sorted(g for g in gaps if g > 0)
        interval_s = gaps[len(gaps) // 2] if gaps else 3600

    recent = values[-DRIFT_LOOKBACK_BARS - 1:]
    deltas = [recent[i] - recent[i - 1] for i in range(1, len(recent))]
    drift_per_bar = sum(deltas) / len(deltas) if deltas else 0.0
    volatility = pstdev(deltas) if len(deltas) > 1 else abs(drift_per_bar) or (abs(last_value) * 0.01) or 1.0
    # damp extreme drift the same way price projection does — cap at 3x
    # this window's own volatility so one outlier bar can't run away
    if volatility:
        drift_per_bar = max(-3 * volatility, min(3 * volatility, drift_per_bar))

    bounds = meta["bounds"]

    def _clamp(v):
        if not bounds:
            return v
        lo, hi = bounds
        if lo is not None:
            v = max(lo, v)
        if hi is not None:
            v = min(hi, v)
        return v

    # Same Monte Carlo approach as compute_projection(): sample many
    # additive random-walk paths (indicator deltas, not % returns — RSI/
    # MACD/etc. don't compound multiplicatively), keep one path's own
    # jagged trajectory as "center" for visual texture, and take the
    # cross-path percentile at each step as the honest statistical band.
    rng = random.Random()
    all_paths = []
    for _p in range(MC_PATHS):
        v = last_value
        path = []
        for _h in range(horizon_bars):
            v = _clamp(v + drift_per_bar + (rng.gauss(0.0, volatility) if volatility else 0.0))
            path.append(v)
        all_paths.append(path)
    sample_path = all_paths[0]

    def _percentile(values, pct):
        s = sorted(values)
        idx = min(len(s) - 1, max(0, int(round((pct / 100.0) * (len(s) - 1)))))
        return s[idx]

    points = []
    for h in range(1, horizon_bars + 1):
        step_vals = [p[h - 1] for p in all_paths]
        points.append({
            "t": last_time + h * interval_s,
            "center": round(sample_path[h - 1], 6),
            "mean": round(sum(step_vals) / len(step_vals), 6),
            "upper": round(_percentile(step_vals, MC_BAND_HIGH_PCTL), 6),
            "lower": round(_percentile(step_vals, MC_BAND_LOW_PCTL), 6),
        })

    return {
        "symbol": symbol, "indicator": indicator, "label": meta["label"], "timeframe": timeframe,
        "last_value": last_value, "last_time": last_time,
        "horizon_bars": horizon_bars, "drift_per_bar": round(drift_per_bar, 6),
        "volatility": round(volatility, 6),
        "method": f"monte_carlo ({MC_PATHS} paths, {MC_BAND_LOW_PCTL}-{MC_BAND_HIGH_PCTL}th pctl band)",
        "points": points,
        "disclaimer": GENERIC_PROJECTION_DISCLAIMER,
    }
