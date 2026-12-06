# -*- coding: utf-8 -*-
"""
orchestra_core/market/indicators.py — pure-python technical indicators.

Deliberately dependency-free (no numpy/pandas) so this drops into the
existing container with zero extra pip installs. Every function takes
plain lists of floats and returns plain lists/floats — nothing here talks
to the network or to the LLM.
"""

from statistics import mean


def ema_series(values, period):
    """Full EMA series, same length as `values` (leading Nones where the
    seed window hasn't filled yet)."""
    if len(values) < period:
        return [None] * len(values)
    k = 2 / (period + 1)
    out = [None] * (period - 1)
    seed = mean(values[:period])
    out.append(seed)
    prev = seed
    for v in values[period:]:
        cur = v * k + prev * (1 - k)
        out.append(cur)
        prev = cur
    return out


def ema_last(values, period):
    s = ema_series(values, period)
    return s[-1] if s else None


def rsi_series(closes, period=14):
    n = len(closes)
    if n < period + 1:
        return [None] * n
    out = [None] * period
    gains, losses = [], []
    for i in range(1, period + 1):
        d = closes[i] - closes[i - 1]
        gains.append(max(d, 0))
        losses.append(max(-d, 0))
    avg_gain = mean(gains)
    avg_loss = mean(losses)
    rs = (avg_gain / avg_loss) if avg_loss > 0 else float("inf")
    out.append(100 - (100 / (1 + rs)) if avg_loss > 0 else 100.0)
    for i in range(period + 1, n):
        d = closes[i] - closes[i - 1]
        gain = max(d, 0)
        loss = max(-d, 0)
        avg_gain = (avg_gain * (period - 1) + gain) / period
        avg_loss = (avg_loss * (period - 1) + loss) / period
        rs = (avg_gain / avg_loss) if avg_loss > 0 else float("inf")
        rsi = 100 - (100 / (1 + rs)) if avg_loss > 0 else 100.0
        out.append(rsi)
    return out


def macd(closes, fast=12, slow=26, signal=9):
    """Returns (macd_line[], signal_line[], histogram[]) aligned to `closes`."""
    ema_fast = ema_series(closes, fast)
    ema_slow = ema_series(closes, slow)
    macd_line = []
    for a, b in zip(ema_fast, ema_slow):
        macd_line.append(a - b if (a is not None and b is not None) else None)

    valid = [v for v in macd_line if v is not None]
    sig_valid = ema_series(valid, signal) if len(valid) >= signal else [None] * len(valid)
    signal_line = [None] * (len(macd_line) - len(valid)) + sig_valid

    hist = []
    for m, s in zip(macd_line, signal_line):
        hist.append(m - s if (m is not None and s is not None) else None)
    return macd_line, signal_line, hist


def bollinger_bands(closes, period=20, mult=2):
    n = len(closes)
    if n < period:
        return [None] * n, [None] * n, [None] * n
    mid = [None] * (period - 1)
    upper = [None] * (period - 1)
    lower = [None] * (period - 1)
    for i in range(period - 1, n):
        window = closes[i - period + 1:i + 1]
        m = mean(window)
        var = mean([(x - m) ** 2 for x in window])
        sd = var ** 0.5
        mid.append(m)
        upper.append(m + mult * sd)
        lower.append(m - mult * sd)
    return upper, mid, lower


def atr_series(highs, lows, closes, period=14):
    n = len(closes)
    if n < 2:
        return [None] * n
    trs = [highs[0] - lows[0]]
    for i in range(1, n):
        tr = max(
            highs[i] - lows[i],
            abs(highs[i] - closes[i - 1]),
            abs(lows[i] - closes[i - 1]),
        )
        trs.append(tr)
    if n < period:
        return [None] * n
    out = [None] * (period - 1)
    seed = mean(trs[:period])
    out.append(seed)
    prev = seed
    for i in range(period, n):
        cur = (prev * (period - 1) + trs[i]) / period
        out.append(cur)
        prev = cur
    return out


def vwap_session(highs, lows, closes, volumes):
    """Rolling/session VWAP over the whole provided window (typical price
    weighted by volume) — good enough for a "is price above/below its own
    volume-weighted average" read without needing exchange session resets."""
    n = len(closes)
    if n == 0:
        return []
    out = []
    cum_pv = 0.0
    cum_v = 0.0
    for i in range(n):
        tp = (highs[i] + lows[i] + closes[i]) / 3
        cum_pv += tp * volumes[i]
        cum_v += volumes[i]
        out.append(cum_pv / cum_v if cum_v > 0 else None)
    return out


def volume_strength(volumes, lookback=20):
    """Current volume vs its own recent average, 0..~2+ (1.0 = average)."""
    if len(volumes) < lookback + 1:
        lookback = max(1, len(volumes) - 1)
    if lookback < 1:
        return 1.0
    recent_avg = mean(volumes[-lookback - 1:-1]) if len(volumes) > lookback else mean(volumes[:-1] or [volumes[-1]])
    if recent_avg <= 0:
        return 1.0
    return volumes[-1] / recent_avg


def momentum_pct(closes, lookback=10):
    if len(closes) <= lookback or closes[-lookback - 1] == 0:
        return 0.0
    return (closes[-1] - closes[-lookback - 1]) / closes[-lookback - 1] * 100
