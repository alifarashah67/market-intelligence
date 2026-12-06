# -*- coding: utf-8 -*-
"""
orchestra_core/market/structure.py — price structure: swing points,
support/resistance clusters, and trend structure (HH/HL vs LH/LL).

Pure math over OHLC lists, no external calls.
"""


def find_swings(highs, lows, left=3, right=3):
    """Fractal-style swing high/low detection: a bar is a swing high if
    its high is the max within [i-left, i+right], swing low similarly."""
    n = len(highs)
    swing_highs = []  # list of (index, price)
    swing_lows = []
    for i in range(left, n - right):
        window_h = highs[i - left:i + right + 1]
        window_l = lows[i - left:i + right + 1]
        if highs[i] == max(window_h):
            swing_highs.append((i, highs[i]))
        if lows[i] == min(window_l):
            swing_lows.append((i, lows[i]))
    return swing_highs, swing_lows


def trend_structure(swing_highs, swing_lows):
    """Looks at the last two swing highs and last two swing lows to
    classify structure as higher-highs/higher-lows (uptrend), lower-highs/
    lower-lows (downtrend), or mixed (range/transition)."""
    if len(swing_highs) < 2 or len(swing_lows) < 2:
        return "undefined"
    hh = swing_highs[-1][1] > swing_highs[-2][1]
    hl = swing_lows[-1][1] > swing_lows[-2][1]
    lh = swing_highs[-1][1] < swing_highs[-2][1]
    ll = swing_lows[-1][1] < swing_lows[-2][1]
    if hh and hl:
        return "uptrend"
    if lh and ll:
        return "downtrend"
    return "mixed"


def _cluster_levels(points, tolerance_pct=0.4):
    """Groups nearby swing prices into levels, returns [(price, touches)]
    sorted by touch count desc. `points` is a list of raw prices."""
    if not points:
        return []
    pts = sorted(points)
    clusters = []
    cur = [pts[0]]
    for p in pts[1:]:
        ref = sum(cur) / len(cur)
        if abs(p - ref) / ref * 100 <= tolerance_pct:
            cur.append(p)
        else:
            clusters.append(cur)
            cur = [p]
    clusters.append(cur)
    out = [(sum(c) / len(c), len(c)) for c in clusters]
    out.sort(key=lambda x: -x[1])
    return out


def support_resistance(swing_highs, swing_lows, current_price, max_levels=3):
    """Clusters recent swing highs into resistance candidates and swing
    lows into support candidates, keeps the ones nearest current price
    (that's what a trader actually cares about, not the strongest cluster
    from six months ago)."""
    res_clusters = _cluster_levels([p for _, p in swing_highs])
    sup_clusters = _cluster_levels([p for _, p in swing_lows])

    resistances = sorted(
        [c for c in res_clusters if c[0] > current_price],
        key=lambda c: c[0] - current_price,
    )[:max_levels]
    supports = sorted(
        [c for c in sup_clusters if c[0] < current_price],
        key=lambda c: current_price - c[0],
    )[:max_levels]

    nearest_resistance = resistances[0][0] if resistances else None
    nearest_support = supports[0][0] if supports else None
    return {
        "support": nearest_support,
        "resistance": nearest_resistance,
        "support_levels": [round(p, 6) for p, _ in supports],
        "resistance_levels": [round(p, 6) for p, _ in resistances],
    }
