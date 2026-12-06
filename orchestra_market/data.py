# -*- coding: utf-8 -*-
"""
orchestra_core/market/data.py — Market Intelligence data layer.

Pulls raw candles/ticker straight from Binance's public REST API (no key
needed, no LLM involved). Every number the rest of the market/* pipeline
works with originates here. A tiny in-memory TTL cache keeps us well under
Binance's rate limits when the dashboard polls every few seconds.
"""

import time
import threading
import urllib.request
import urllib.error
import json

BINANCE_BASE = "https://api.binance.com"
KLINES_URL = BINANCE_BASE + "/api/v3/klines"
TICKER_24H_URL = BINANCE_BASE + "/api/v3/ticker/24hr"
DEPTH_URL = BINANCE_BASE + "/api/v3/depth"

# USDT-M perpetual futures — public, unauthenticated, same symbol names as
# spot for BTC/ETH/SOL. Used only for funding rate / open interest, which
# don't exist on the spot market at all. Never used for trading, only for
# extra read-only context in the snapshot.
BINANCE_FAPI_BASE = "https://fapi.binance.com"
PREMIUM_INDEX_URL = BINANCE_FAPI_BASE + "/fapi/v1/premiumIndex"
OPEN_INTEREST_URL = BINANCE_FAPI_BASE + "/fapi/v1/openInterest"
FUNDING_RATE_HISTORY_URL = BINANCE_FAPI_BASE + "/fapi/v1/fundingRate"
OPEN_INTEREST_HISTORY_URL = BINANCE_FAPI_BASE + "/futures/data/openInterestHist"

# Yahoo Finance's public chart API — free, unauthenticated, same shape
# used by most no-key finance tools. Used ONLY for stock/index symbols
# (crypto stays on Binance above, which is 24/7 and has no session gaps).
# Real historical OHLCV, not synthesized — the one exception is the "4h"
# timeframe, which Yahoo doesn't offer natively for stocks: those bars are
# built by aggregating 4 consecutive real 1h bars (see _resample_4h),
# labeled honestly as such, never faked.
YAHOO_CHART_BASE = "https://query1.finance.yahoo.com/v8/finance/chart"

CRYPTO_SYMBOLS = ["BTCUSDT", "ETHUSDT", "SOLUSDT"]

# Index + a couple of large, liquid constituents per region — picked for
# reliability on Yahoo's unauthenticated endpoint (native exchange
# tickers, e.g. .DE/.T/.HK suffixes) rather than trying to cover every
# name. Stock markets close nights/weekends (unlike crypto), so charts
# for these will show real gaps outside trading hours — expected, not a
# bug.
MARKET_GROUPS = {
    "crypto": CRYPTO_SYMBOLS,
    "us": ["^GSPC", "AAPL", "MSFT"],
    "europe": ["^STOXX50E", "SAP.DE", "ASML.AS"],
    "china": ["^HSI", "0700.HK", "9988.HK"],
    "japan": ["^N225", "7203.T", "6758.T"],
}
MARKET_GROUP_LABELS = {
    "crypto": "Crypto", "us": "US", "europe": "Europe", "china": "China", "japan": "Japan",
}

STOCK_SYMBOLS = [s for market, syms in MARKET_GROUPS.items() if market != "crypto" for s in syms]

SYMBOLS = CRYPTO_SYMBOLS + STOCK_SYMBOLS
SYMBOL_LABELS = {
    "BTCUSDT": "BTC", "ETHUSDT": "ETH", "SOLUSDT": "SOL",
    "^GSPC": "S&P 500", "AAPL": "Apple", "MSFT": "Microsoft",
    "^STOXX50E": "Euro Stoxx 50", "SAP.DE": "SAP", "ASML.AS": "ASML",
    "^HSI": "Hang Seng", "0700.HK": "Tencent", "9988.HK": "Alibaba",
    "^N225": "Nikkei 225", "7203.T": "Toyota", "6758.T": "Sony",
}


def symbol_market(symbol):
    """Which MARKET_GROUPS bucket a symbol belongs to, or None if
    unrecognized. Case-sensitive on purpose — these tickers (e.g.
    "SAP.DE" vs "sap.de") are matched exactly as Yahoo expects them."""
    for market, syms in MARKET_GROUPS.items():
        if symbol in syms:
            return market
    return None


TIMEFRAMES = ["5m", "15m", "1h", "4h", "1d"]
_YAHOO_INTERVAL = {"5m": "5m", "15m": "15m", "1h": "60m", "4h": "60m", "1d": "1d"}
_YAHOO_RANGE = {"5m": "60d", "15m": "60d", "1h": "90d", "4h": "180d", "1d": "2y"}
_YAHOO_TTL_S = {"5m": 30, "15m": 60, "1h": 120, "4h": 240, "1d": 600}

# How long a cached response stays fresh, per timeframe — shorter frames
# change faster so they get a shorter TTL; no point re-fetching a 1d
# candle set every 10 seconds.
_TTL_S = {"5m": 12, "15m": 30, "1h": 60, "4h": 180, "1d": 300}
_TICKER_TTL_S = 8
_DEPTH_TTL_S = 5
_FUNDING_TTL_S = 60      # funding rate only updates every 8h anyway
_OPEN_INTEREST_TTL_S = 30
_FUNDING_HISTORY_TTL_S = 300
_OPEN_INTEREST_HISTORY_TTL_S = 120

_KLINE_LIMIT = 300  # enough history for EMA200 + swing/S-R lookback

_lock = threading.Lock()
_cache = {}  # key -> (fetched_at, data)


class DataError(Exception):
    pass


def _http_get_json(url, timeout=8, headers=None, label="binance"):
    req = urllib.request.Request(url, headers=headers or {"User-Agent": "ai-orchestra-market/1.0"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read()
    except urllib.error.HTTPError as e:
        raise DataError(f"{label} http {e.code}: {e.reason}")
    except urllib.error.URLError as e:
        raise DataError(f"{label} unreachable: {e.reason}")
    except Exception as e:
        raise DataError(f"{label} fetch failed: {e}")
    try:
        return json.loads(raw)
    except Exception as e:
        raise DataError(f"{label} bad json: {e}")


# Yahoo's chart endpoint is more reliable with a browser-like UA than a
# bare custom one — unauthenticated either way, no key involved.
_YAHOO_HEADERS = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0 Safari/537.36"}


def _resample_4h(bars_1h):
    """Groups 4 consecutive real 1h bars into 1 synthetic 4h bar. Used
    only for stock symbols, which Yahoo doesn't offer native 4h bars for
    — every OHLCV number here is still real, just aggregated, and this
    doesn't try to align to calendar 4h boundaries (irrelevant for stocks
    given exchange session gaps anyway)."""
    out = []
    for i in range(0, len(bars_1h) - 3, 4):
        chunk = bars_1h[i:i + 4]
        out.append({
            "t": chunk[0]["t"],
            "open": chunk[0]["open"],
            "high": max(c["high"] for c in chunk),
            "low": min(c["low"] for c in chunk),
            "close": chunk[-1]["close"],
            "volume": sum(c["volume"] for c in chunk),
            "close_time": chunk[-1]["close_time"],
        })
    return out


def _get_klines_yahoo(symbol, interval, limit):
    yahoo_interval = _YAHOO_INTERVAL.get(interval, "1d")
    yahoo_range = _YAHOO_RANGE.get(interval, "1y")

    key = ("yahoo_klines", symbol, yahoo_interval, yahoo_range)
    ttl = _YAHOO_TTL_S.get(interval, 60)
    cached = _cache_get(key, ttl)
    if cached is None:
        url = f"{YAHOO_CHART_BASE}/{symbol}?range={yahoo_range}&interval={yahoo_interval}"
        raw = _http_get_json(url, headers=_YAHOO_HEADERS, label="yahoo")
        result = (raw.get("chart") or {}).get("result") or []
        if not result:
            err = (raw.get("chart") or {}).get("error")
            raise DataError(f"yahoo returned no data for {symbol}: {err}")
        r0 = result[0]
        timestamps = r0.get("timestamp") or []
        quote = ((r0.get("indicators") or {}).get("quote") or [{}])[0]
        opens = quote.get("open") or []
        highs = quote.get("high") or []
        lows = quote.get("low") or []
        closes = quote.get("close") or []
        volumes = quote.get("volume") or []

        candles = []
        for i, t in enumerate(timestamps):
            o, h, l, c = opens[i], highs[i], lows[i], closes[i]
            if o is None or h is None or l is None or c is None:
                continue  # market-closed / no-trade bar — Yahoo pads these with nulls
            v = volumes[i] if i < len(volumes) and volumes[i] is not None else 0.0
            candles.append({
                "t": int(t) * 1000, "open": float(o), "high": float(h),
                "low": float(l), "close": float(c), "volume": float(v),
                "close_time": int(t) * 1000,
            })
        _cache_set(key, candles)
    else:
        candles = cached

    if interval == "4h":
        candles = _resample_4h(candles)

    return candles[-limit:]


def _cache_get(key, ttl):
    with _lock:
        hit = _cache.get(key)
    if not hit:
        return None
    ts, data = hit
    if time.time() - ts > ttl:
        return None
    return data


def _cache_set(key, data):
    with _lock:
        _cache[key] = (time.time(), data)


def get_klines(symbol, interval, limit=_KLINE_LIMIT):
    """Returns a list of dicts, oldest first:
    {t, open, high, low, close, volume, close_time}
    """
    symbol = symbol.upper()  # every registry entry (crypto + stock/index tickers) is already uppercase
    if symbol not in SYMBOLS:
        raise DataError(f"unsupported symbol {symbol}")
    if interval not in TIMEFRAMES:
        raise DataError(f"unsupported interval {interval}")

    if symbol not in CRYPTO_SYMBOLS:
        return _get_klines_yahoo(symbol, interval, limit)

    key = ("klines", symbol, interval, limit)
    ttl = _TTL_S.get(interval, 30)
    cached = _cache_get(key, ttl)
    if cached is not None:
        return cached

    url = f"{KLINES_URL}?symbol={symbol}&interval={interval}&limit={limit}"
    raw = _http_get_json(url)
    if not isinstance(raw, list):
        raise DataError(f"unexpected klines payload for {symbol} {interval}")

    candles = []
    for row in raw:
        candles.append({
            "t": int(row[0]),
            "open": float(row[1]),
            "high": float(row[2]),
            "low": float(row[3]),
            "close": float(row[4]),
            "volume": float(row[5]),
            "close_time": int(row[6]),
        })
    _cache_set(key, candles)
    return candles


def _rows_to_candles(raw):
    candles = []
    for row in raw:
        candles.append({
            "t": int(row[0]),
            "open": float(row[1]),
            "high": float(row[2]),
            "low": float(row[3]),
            "close": float(row[4]),
            "volume": float(row[5]),
            "close_time": int(row[6]),
        })
    return candles


def get_klines_range(symbol, interval, start_ms, end_ms, page_limit=1000):
    """Paginated historical fetch for the backtest engine — deliberately
    separate from get_klines()'s small TTL cache, since a backtest wants
    months of history in one shot rather than the live dashboard's
    rolling window. Not cached here; callers (backtest.py) cache the
    final aggregated result instead, since that's the expensive part."""
    symbol = symbol.upper()
    if symbol not in CRYPTO_SYMBOLS:
        raise DataError(f"get_klines_range is Binance-only (crypto), not supported for {symbol}")
    if interval not in TIMEFRAMES:
        raise DataError(f"unsupported interval {interval}")

    out = []
    cursor = start_ms
    guard = 0
    while cursor < end_ms:
        guard += 1
        if guard > 200:  # safety valve against a runaway pagination loop
            break
        url = (f"{KLINES_URL}?symbol={symbol}&interval={interval}"
               f"&startTime={cursor}&endTime={end_ms}&limit={page_limit}")
        raw = _http_get_json(url)
        if not isinstance(raw, list) or not raw:
            break
        page = _rows_to_candles(raw)
        out.extend(page)
        last_close_time = page[-1]["close_time"]
        if last_close_time <= cursor:  # no forward progress — bail
            break
        cursor = last_close_time + 1
        if len(page) < page_limit:  # short page — we've reached the end
            break
    return out


def get_ticker_24h(symbol):
    symbol = symbol.upper()
    if symbol not in SYMBOLS:
        raise DataError(f"unsupported symbol {symbol}")

    if symbol not in CRYPTO_SYMBOLS:
        return _get_ticker_yahoo(symbol)

    key = ("ticker", symbol)
    cached = _cache_get(key, _TICKER_TTL_S)
    if cached is not None:
        return cached

    url = f"{TICKER_24H_URL}?symbol={symbol}"
    raw = _http_get_json(url)
    out = {
        "symbol": symbol,
        "last_price": float(raw.get("lastPrice", 0)),
        "price_change_pct": float(raw.get("priceChangePercent", 0)),
        "high_24h": float(raw.get("highPrice", 0)),
        "low_24h": float(raw.get("lowPrice", 0)),
        "volume_24h": float(raw.get("volume", 0)),
        "quote_volume_24h": float(raw.get("quoteVolume", 0)),
    }
    _cache_set(key, out)
    return out


def _get_ticker_yahoo(symbol):
    """Same shape as get_ticker_24h() above, sourced from Yahoo's chart
    'meta' block (regularMarketPrice/previousClose/dayHigh/dayLow/volume)
    instead of Binance's 24hr ticker — the closest equivalent Yahoo's
    free endpoint offers for a stock/index. 'volume' here is the latest
    session's volume, not a rolling 24h window (markets aren't 24/7)."""
    key = ("yahoo_ticker", symbol)
    cached = _cache_get(key, _TICKER_TTL_S)
    if cached is not None:
        return cached

    url = f"{YAHOO_CHART_BASE}/{symbol}?range=5d&interval=1d"
    raw = _http_get_json(url, headers=_YAHOO_HEADERS, label="yahoo")
    result = (raw.get("chart") or {}).get("result") or []
    if not result:
        raise DataError(f"yahoo returned no ticker data for {symbol}")
    meta = result[0].get("meta") or {}
    last_price = meta.get("regularMarketPrice")
    prev_close = meta.get("previousClose") or meta.get("chartPreviousClose")
    if last_price is None:
        raise DataError(f"yahoo ticker missing price for {symbol}")
    change_pct = ((last_price - prev_close) / prev_close * 100) if prev_close else 0.0
    out = {
        "symbol": symbol,
        "last_price": float(last_price),
        "price_change_pct": round(change_pct, 4),
        "high_24h": float(meta.get("regularMarketDayHigh") or last_price),
        "low_24h": float(meta.get("regularMarketDayLow") or last_price),
        "volume_24h": float(meta.get("regularMarketVolume") or 0),
        "quote_volume_24h": 0.0,
    }
    _cache_set(key, out)
    return out


def get_order_book_imbalance(symbol, depth_limit=50):
    """Spot order book snapshot (public, no auth) reduced to a single
    imbalance number: (bid_volume - ask_volume) / (bid_volume + ask_volume)
    over the top `depth_limit` levels on each side, in the BASE asset.
    Range is -1 (all resting size is asks) to +1 (all resting size is
    bids). This is standing limit-order pressure at one instant, not a
    prediction — it can flip within seconds and is easy to fake with a
    large order that gets pulled, so it's meant as one more data point,
    not a signal to lean on alone.

    Returns None (never raises) on any failure — this is supplementary
    context, and a hiccup here shouldn't break the rest of the snapshot."""
    symbol = symbol.upper()
    if symbol not in CRYPTO_SYMBOLS:
        return None

    key = ("depth", symbol, depth_limit)
    cached = _cache_get(key, _DEPTH_TTL_S)
    if cached is not None:
        return cached

    try:
        url = f"{DEPTH_URL}?symbol={symbol}&limit={depth_limit}"
        raw = _http_get_json(url)
        bids = raw.get("bids", [])
        asks = raw.get("asks", [])
        bid_vol = sum(float(b[1]) for b in bids)
        ask_vol = sum(float(a[1]) for a in asks)
        total = bid_vol + ask_vol
        if total <= 0:
            return None
        out = {
            "bid_volume": round(bid_vol, 4),
            "ask_volume": round(ask_vol, 4),
            "imbalance": round((bid_vol - ask_vol) / total, 4),
            "depth_levels": depth_limit,
        }
    except Exception:
        return None
    _cache_set(key, out)
    return out


def get_funding_rate(symbol):
    """Current predicted funding rate on Binance USDT-M perpetual futures
    (public, no auth). Positive = longs pay shorts (market is crowded
    long, a classic contrarian-caution signal); negative = shorts pay
    longs (crowded short). This is leveraged-trader positioning, not price
    direction — treat it as context, not a forecast.

    Returns None (never raises) on any failure — futures data existing at
    all is a bonus, not a requirement for the rest of the snapshot."""
    symbol = symbol.upper()
    if symbol not in CRYPTO_SYMBOLS:
        return None

    key = ("funding", symbol)
    cached = _cache_get(key, _FUNDING_TTL_S)
    if cached is not None:
        return cached

    try:
        url = f"{PREMIUM_INDEX_URL}?symbol={symbol}"
        raw = _http_get_json(url)
        out = {
            "funding_rate_pct": round(float(raw.get("lastFundingRate", 0)) * 100, 5),
            "mark_price": float(raw.get("markPrice", 0)) or None,
            "next_funding_time": int(raw.get("nextFundingTime", 0)) or None,
        }
    except Exception:
        return None
    _cache_set(key, out)
    return out


def get_open_interest(symbol):
    """Total open interest (in the base asset) on Binance USDT-M perpetual
    futures right now (public, no auth). A rising OI alongside a rising
    price suggests fresh money entering long; a rising OI alongside a
    falling price suggests fresh shorts. On its own it says nothing about
    direction — only that the current move is (or isn't) being backed by
    growing leveraged positioning.

    Returns None (never raises) on any failure."""
    symbol = symbol.upper()
    if symbol not in CRYPTO_SYMBOLS:
        return None

    key = ("open_interest", symbol)
    cached = _cache_get(key, _OPEN_INTEREST_TTL_S)
    if cached is not None:
        return cached

    try:
        url = f"{OPEN_INTEREST_URL}?symbol={symbol}"
        raw = _http_get_json(url)
        out = {"open_interest": float(raw.get("openInterest", 0))}
    except Exception:
        return None
    _cache_set(key, out)
    return out


def get_funding_rate_history(symbol, limit=90):
    """Real historical funding rate settlements (public, no auth) —
    Binance settles funding every 8h, so `limit=90` is roughly the last
    30 days. Returns a list of {t, value} (value = funding rate as a
    percent), oldest first — genuine data, not sampled/estimated by us.
    Returns [] (never raises) on failure; this is supplementary context."""
    symbol = symbol.upper()
    if symbol not in CRYPTO_SYMBOLS:
        return []

    key = ("funding_history", symbol, limit)
    cached = _cache_get(key, _FUNDING_HISTORY_TTL_S)
    if cached is not None:
        return cached

    try:
        url = f"{FUNDING_RATE_HISTORY_URL}?symbol={symbol}&limit={limit}"
        raw = _http_get_json(url)
        if not isinstance(raw, list):
            return []
        out = [
            {"t": int(row["fundingTime"]) // 1000, "value": round(float(row["fundingRate"]) * 100, 5)}
            for row in raw
        ]
    except Exception:
        return []
    _cache_set(key, out)
    return out


def get_open_interest_history(symbol, period="1h", limit=200):
    """Real historical open interest (public, no auth) at Binance's own
    sampled intervals. `period` must be one of Binance's supported values
    (5m/15m/30m/1h/2h/4h/6h/12h/1d). Returns a list of {t, value} (value =
    open interest in the base asset), oldest first. Returns [] (never
    raises) on failure."""
    symbol = symbol.upper()
    if symbol not in CRYPTO_SYMBOLS:
        return []
    if period not in ("5m", "15m", "30m", "1h", "2h", "4h", "6h", "12h", "1d"):
        period = "1h"

    key = ("oi_history", symbol, period, limit)
    cached = _cache_get(key, _OPEN_INTEREST_HISTORY_TTL_S)
    if cached is not None:
        return cached

    try:
        url = f"{OPEN_INTEREST_HISTORY_URL}?symbol={symbol}&period={period}&limit={limit}"
        raw = _http_get_json(url)
        if not isinstance(raw, list):
            return []
        out = [
            {"t": int(row["timestamp"]) // 1000, "value": float(row["sumOpenInterest"])}
            for row in raw
        ]
    except Exception:
        return []
    _cache_set(key, out)
    return out
