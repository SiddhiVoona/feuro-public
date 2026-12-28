"""Point-in-time prices: a price at time t may only come from a candle that ended at or before t.

Reading even one candle from the future makes a useless score look brilliant, so this
rule lives in one small function with its own tests.
"""

from __future__ import annotations


def price_at(candles: list[dict], t: int, lookback: int = 3600) -> float | None:
    """Mid price from the last candle that ended at or before t, or None if it is too old.

    candles: [{"end_ts": unix seconds, "bid": 0-1, "ask": 0-1}, ...] in any order.
    """
    known = [c for c in candles if t - lookback <= c["end_ts"] <= t]
    if not known:
        return None
    last = max(known, key=lambda c: c["end_ts"])
    return (last["bid"] + last["ask"]) / 2


def move(candles: list[dict], before: int, after: int) -> float | None:
    """Price change between two moments, or None when either price is missing."""
    a, b = price_at(candles, before), price_at(candles, after)
    return None if a is None or b is None else b - a
