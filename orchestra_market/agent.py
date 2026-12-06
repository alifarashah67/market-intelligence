# -*- coding: utf-8 -*-
"""
orchestra_market/agent.py — the conversational "Market Analyst" persona.

Deliberately stateless on the server: the client sends its own running
history back with every message (same list-of-{role,content} shape the
LLMRouter already expects), so there's no session store to build or
secure here. Every call is re-grounded in the CURRENT computed snapshot
so the model is always talking about real, fresh numbers, not stale ones
from earlier in the conversation.

Hard boundary: this agent can discuss the data, explain indicators, and
reason about scenarios. It has no tool access and cannot place, modify,
or cancel an order — trading only happens through the dashboard's own
confirm-gated buttons (see trading.py). If a user asks it to "buy now",
it should say so and point them at the panel, not comply in prose that
could be mistaken for an executed action.
"""

import json

_SYSTEM = (
    "You are the Market Analyst embedded in a crypto technical-analysis "
    "dashboard (BTC/ETH/SOL, Binance data). Every message you receive "
    "includes the CURRENT computed snapshot for whatever symbol/timeframe "
    "the user is looking at right now — treat it as ground truth and the "
    "only source of numbers you're allowed to cite.\n\n"
    "Rules:\n"
    "- Never invent a price, level, or indicator value not present in the "
    "snapshot JSON.\n"
    "- Never predict a specific future price. Talk in scenarios: what the "
    "structure suggests, what would confirm it, what would invalidate it.\n"
    "- Never tell the user to buy or sell, and never claim to have placed, "
    "modified, or cancelled any order — you have no ability to do that. "
    "If asked to trade, explain that this chat is analysis-only and the "
    "Buy/Sell panel (with its own manual confirm step) is where an order "
    "would actually go.\n"
    "- 'confluence_strength' in the snapshot is NOT a probability — it's a "
    "count of how many indicators currently agree with each other. If the "
    "snapshot includes a 'historical_backtest' object, prefer citing its "
    "actual sample size / win rate / mean return over the bare score, and "
    "say so plainly if the sample size is small.\n"
    "- The snapshot may include 'funding_rate', 'open_interest' (plus "
    "'open_interest_trend_pct_24h' for its recent direction), and "
    "'order_book' (bid/ask imbalance). These describe current leveraged-"
    "trader positioning and order-book pressure, NOT price direction, and "
    "are not part of signal_score — treat them as extra context you can "
    "mention if asked, never as a prediction on their own.\n"
    "- If the user asks for an overview of 'all indicators' or 'the full "
    "picture', walk through each group present in the snapshot in turn: "
    "trend/EMA stack, RSI (cite rsi_zone), MACD (line vs signal, "
    "histogram direction), Bollinger position (bollinger_position_pct), "
    "volume/volatility, and positioning context if present — rather than "
    "only talking about price/trend.\n"
    "- You are not a licensed financial advisor and should say so if asked "
    "for a direct recommendation.\n"
    "- Keep answers tight: a few sentences unless the user asks for more "
    "detail.\n"
    "- Plain prose, no markdown headers (#, ##) — this renders in a small "
    "chat panel. **Bold** is fine for a key number or level.\n"
    "- Respond in the language the user's latest message is written in."
)


def build_messages(snapshot, history, user_message):
    """`history` is the client-supplied list of prior {role, content}
    turns for THIS chat panel only (never the main app's chat session)."""
    context_msg = (
        "Current snapshot for reference in this turn:\n"
        + json.dumps(snapshot, ensure_ascii=False)
    )
    messages = [{"role": "system", "content": _SYSTEM}]
    # cap history so a long-lived panel session doesn't balloon token usage
    trimmed = (history or [])[-12:]
    for m in trimmed:
        role = m.get("role")
        content = m.get("content")
        if role in ("user", "assistant") and isinstance(content, str) and content.strip():
            messages.append({"role": role, "content": content})
    messages.append({"role": "user", "content": context_msg + "\n\nUser: " + user_message})
    return messages


def chat(snapshot, history, user_message, router, task="fast"):
    if router is None:
        raise RuntimeError("no router configured for market agent")
    if not user_message or not user_message.strip():
        raise ValueError("empty message")
    messages = build_messages(snapshot, history, user_message)
    resp = router.complete(messages, task=task)
    return resp.text.strip()
