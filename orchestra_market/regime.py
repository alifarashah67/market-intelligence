# -*- coding: utf-8 -*-
"""
orchestra_core/market/regime.py — market regime classification.

The same RSI/MACD reading means different things in a trend vs a range,
so we classify the regime first and let signals.py interpret indicators
in that context. Five regimes: trend, range, high_volatility, breakout,
breakdown.
"""


def classify_regime(closes, atr_last, atr_series_recent, bb_upper_last, bb_lower_last,
                     trend_struct, ema20, ema50, ema200, current_price):
    """
    closes: list of recent closes (for range detection)
    atr_last: current ATR value
    atr_series_recent: last ~20 ATR values (for volatility percentile)
    bb_upper_last / bb_lower_last: current Bollinger band edges
    trend_struct: 'uptrend' | 'downtrend' | 'mixed' | 'undefined' (from structure.py)
    ema20/50/200: current EMA values (None if not enough history)
    current_price: last close
    """
    reasons = []

    # Volatility percentile: is current ATR unusually high vs its own recent history?
    valid_atr = [a for a in atr_series_recent if a is not None]
    vol_pct = None
    if len(valid_atr) >= 5 and atr_last:
        below = sum(1 for a in valid_atr if a <= atr_last)
        vol_pct = below / len(valid_atr)

    bb_width_pct = None
    if bb_upper_last and bb_lower_last and current_price:
        bb_width_pct = (bb_upper_last - bb_lower_last) / current_price * 100

    # Breakout / breakdown: price just pushed outside its own Bollinger band
    # with room, AND EMAs are aligned in that direction.
    ema_bull_aligned = ema20 and ema50 and ema200 and ema20 > ema50 > ema200
    ema_bear_aligned = ema20 and ema50 and ema200 and ema20 < ema50 < ema200

    if bb_upper_last and current_price and current_price > bb_upper_last and ema_bull_aligned:
        reasons.append("price above upper Bollinger band with bullish EMA stack")
        return "breakout", reasons
    if bb_lower_last and current_price and current_price < bb_lower_last and ema_bear_aligned:
        reasons.append("price below lower Bollinger band with bearish EMA stack")
        return "breakdown", reasons

    if vol_pct is not None and vol_pct >= 0.85:
        reasons.append("ATR at the high end of its recent range")
        return "high_volatility", reasons

    if trend_struct in ("uptrend", "downtrend") and (ema_bull_aligned or ema_bear_aligned):
        reasons.append(f"structure is {trend_struct}, EMAs aligned in the same direction")
        return "trend", reasons

    reasons.append("no clear directional structure or EMA alignment")
    return "range", reasons
