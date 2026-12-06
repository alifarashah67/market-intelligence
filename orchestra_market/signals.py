# -*- coding: utf-8 -*-
"""
orchestra_core/market/signals.py — turns indicators + structure + regime
into the compact scored snapshot the dashboard and the AI narrative both
read from. Everything here is arithmetic on numbers already computed
upstream — no guessing, no LLM calls.
"""


def _label_volatility(bb_width_pct):
    if bb_width_pct is None:
        return "unknown"
    if bb_width_pct < 2.5:
        return "low"
    if bb_width_pct < 6:
        return "medium"
    return "high"


def _ema_alignment_str(ema20, ema50, ema200):
    if not (ema20 and ema50 and ema200):
        return "insufficient history"
    vals = [("20", ema20), ("50", ema50), ("200", ema200)]
    ordered = sorted(vals, key=lambda x: -x[1])
    return " > ".join(v[0] for v in ordered)


def build_signal_flags(ema20, ema50, ema200, macd_hist_last, macd_hist_prev,
                        rsi_last, vol_strength, current_price, resistance, support):
    """List of {label, positive} booleans the UI renders as checkmarks."""
    flags = []

    if ema20 and ema50 and ema200:
        if ema20 > ema50 > ema200:
            flags.append({"label": "EMA stack bullish (20 > 50 > 200)", "positive": True})
        elif ema20 < ema50 < ema200:
            flags.append({"label": "EMA stack bearish (20 < 50 < 200)", "positive": False})
        else:
            flags.append({"label": "EMAs mixed / no clean stack", "positive": None})

    if macd_hist_last is not None and macd_hist_prev is not None:
        if macd_hist_last > 0 and macd_hist_last > macd_hist_prev:
            flags.append({"label": "MACD bullish and rising", "positive": True})
        elif macd_hist_last > 0:
            flags.append({"label": "MACD bullish but fading", "positive": None})
        elif macd_hist_last < 0 and macd_hist_last < macd_hist_prev:
            flags.append({"label": "MACD bearish and falling", "positive": False})
        else:
            flags.append({"label": "MACD bearish but fading", "positive": None})

    if rsi_last is not None:
        if rsi_last >= 70:
            flags.append({"label": f"RSI overbought ({rsi_last:.0f})", "positive": False})
        elif rsi_last <= 30:
            flags.append({"label": f"RSI oversold ({rsi_last:.0f})", "positive": True})
        else:
            flags.append({"label": f"RSI neutral ({rsi_last:.0f})", "positive": None})

    if vol_strength is not None:
        if vol_strength >= 1.3:
            flags.append({"label": "Volume increasing vs recent average", "positive": True})
        elif vol_strength <= 0.7:
            flags.append({"label": "Volume drying up vs recent average", "positive": False})

    if resistance and current_price:
        dist_pct = (resistance - current_price) / current_price * 100
        if 0 < dist_pct <= 1.5:
            flags.append({"label": f"Price near resistance ({dist_pct:.1f}% away)", "positive": None})
    if support and current_price:
        dist_pct = (current_price - support) / current_price * 100
        if 0 < dist_pct <= 1.5:
            flags.append({"label": f"Price near support ({dist_pct:.1f}% away)", "positive": None})

    return flags


def compute_score(ema20, ema50, ema200, macd_hist_last, rsi_last, vol_strength,
                   regime, trend_struct):
    """0-100 composite score, roughly: 50 = neutral, higher = more bullish
    confluence, lower = more bearish confluence. This is a confluence
    counter, not a prediction — it just tallies how many computed signals
    agree with each other."""
    score = 50.0

    if ema20 and ema50 and ema200:
        if ema20 > ema50 > ema200:
            score += 12
        elif ema20 < ema50 < ema200:
            score -= 12

    if macd_hist_last is not None:
        score += max(-10, min(10, macd_hist_last * 1000)) if abs(macd_hist_last) < 0.05 else (10 if macd_hist_last > 0 else -10)

    if rsi_last is not None:
        if rsi_last >= 70:
            score -= 6
        elif rsi_last <= 30:
            score += 6
        elif rsi_last > 55:
            score += 4
        elif rsi_last < 45:
            score -= 4

    if trend_struct == "uptrend":
        score += 10
    elif trend_struct == "downtrend":
        score -= 10

    if vol_strength is not None and vol_strength >= 1.3:
        # volume increasing amplifies whatever direction we already leaned
        score += 5 if score >= 50 else -5

    if regime == "high_volatility":
        # in chop/high-vol regimes, pull the score back toward neutral —
        # confluence means less when the range itself is unstable
        score = 50 + (score - 50) * 0.6

    return max(0, min(100, round(score, 1)))


def compute_confluence_strength(score, flags, regime):
    """0..1 — how much the individual flags actually agree with the
    composite score's direction, discounted in choppy regimes.

    Deliberately NOT called "confidence": this is a count of how many
    already-computed indicators point the same way, not a calibrated
    probability that the score's direction will play out. Until it's
    been checked against actual forward returns (see backtest.py), a
    number like 0.82 here means "82% of the directional signals agree",
    not "82% chance of being right" — those are very different claims,
    and the field name shouldn't imply the second one."""
    if not flags:
        return 0.4
    directional = [f for f in flags if f["positive"] is not None]
    if not directional:
        return 0.4
    bullish_score = score >= 50
    agree = sum(1 for f in directional if f["positive"] == bullish_score)
    agreement_ratio = agree / len(directional)
    base = 0.4 + agreement_ratio * 0.5
    if regime == "high_volatility":
        base *= 0.85
    if regime == "range":
        base *= 0.9
    return round(max(0.1, min(0.95, base)), 2)


def trend_label(trend_struct, ema20, ema50, ema200):
    if ema20 and ema50 and ema200:
        if ema20 > ema50 > ema200 and trend_struct != "downtrend":
            return "bullish"
        if ema20 < ema50 < ema200 and trend_struct != "uptrend":
            return "bearish"
    if trend_struct == "uptrend":
        return "bullish"
    if trend_struct == "downtrend":
        return "bearish"
    return "neutral"


def momentum_label(momentum_pct_val):
    if momentum_pct_val is None:
        return "unknown"
    a = abs(momentum_pct_val)
    if a >= 4:
        return "strong"
    if a >= 1.2:
        return "medium"
    return "weak"
