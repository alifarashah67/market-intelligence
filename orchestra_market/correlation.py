# -*- coding: utf-8 -*-
"""
orchestra_market/correlation.py — rolling Pearson correlation of returns
across BTC/ETH/SOL.

Pure arithmetic on the same candles the rest of the dashboard already
pulls — no separate data source, no LLM. Answers "how much have these
three actually been moving together recently", which is useful context
for reading a single-symbol signal (e.g. a lone BTC breakout carries
different weight if ETH/SOL are moving in lockstep vs. diverging) but is
NOT folded into signal_score for the same reason funding rate/order book
aren't: no backtested evidence yet on how much it should matter.
"""

from . import data as market_data

LOOKBACK_BARS = 100


def _pearson(x, y):
    n = len(x)
    if n < 2:
        return 0.0
    mx = sum(x) / n
    my = sum(y) / n
    cov = sum((x[i] - mx) * (y[i] - my) for i in range(n))
    varx = sum((v - mx) ** 2 for v in x)
    vary = sum((v - my) ** 2 for v in y)
    denom = (varx * vary) ** 0.5
    if denom <= 0:
        return 0.0
    return max(-1.0, min(1.0, cov / denom))


def _returns(closes):
    return [(closes[i] - closes[i - 1]) / closes[i - 1]
            for i in range(1, len(closes)) if closes[i - 1]]


def compute_correlation(timeframe, lookback_bars=LOOKBACK_BARS, market="crypto"):
    """Scoped to ONE market group at a time (crypto, us, europe, china,
    japan) — correlating e.g. a Tokyo-session stock against a 24/7 crypto
    pair or a US-session stock isn't a meaningful comparison the way
    same-session symbols are, so this deliberately never mixes groups."""
    symbols = market_data.MARKET_GROUPS.get(market)
    if not symbols:
        raise market_data.DataError(f"unknown market group {market}")
    returns = {}
    for symbol in symbols:
        candles = market_data.get_klines(symbol, timeframe)
        closes = [c["close"] for c in candles[-(lookback_bars + 1):]]
        returns[symbol] = _returns(closes)

    min_len = min((len(r) for r in returns.values()), default=0)
    if min_len < 5:
        raise market_data.DataError("not enough overlapping history to compute correlation")
    for s in returns:
        returns[s] = returns[s][-min_len:]

    matrix = {}
    for s1 in symbols:
        matrix[s1] = {}
        for s2 in symbols:
            matrix[s1][s2] = round(1.0 if s1 == s2 else _pearson(returns[s1], returns[s2]), 3)

    return {"timeframe": timeframe, "bars_used": min_len, "symbols": symbols, "matrix": matrix}
