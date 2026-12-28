"""Made-up events and prices. Nothing here comes from a real market.

`effect` plants a known answer. At 0 the score has nothing to do with prices, so the test
should fail it. Well above 0 it really does move prices, so the test should catch it.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .align import move
from .placeholder import placeholder_score, simple_tone

WORDS = ("calm steady strong weak sharp sudden rates jobs prices growth outlook committee "
         "employment inflation uncertainty is on the of and to").split()
DAY = 86_400
WINDOW = 1_800  # seconds measured after each made-up event


def make_events(n: int = 100, effect: float = 0.0, seed: int = 0) -> pd.DataFrame:
    """One row per event: ts, text, tone (baseline), score (placeholder), move (target)."""
    rng = np.random.default_rng(seed)
    texts = [" ".join(rng.choice(WORDS, 40)) for _ in range(n)]
    score = np.array([placeholder_score(t) for t in texts])
    z = (score - score.mean()) / score.std()
    rows = []
    for i, text in enumerate(texts):
        ts = 1_700_000_000 + i * 7 * DAY
        jump = 0.02 * (effect * z[i] + rng.normal())
        rows.append({"ts": ts, "text": text, "tone": simple_tone(text), "score": score[i],
                     "move": move(_candles(ts, jump, rng), ts, ts + WINDOW)})
    return pd.DataFrame(rows)


def _candles(ts: int, jump: float, rng) -> list[dict]:
    """One-minute candles around an event, drifting to the new price over five minutes."""
    out, start = [], rng.uniform(0.35, 0.65)
    for k in range(-10, 41):
        price = start + jump * min(max(k, 0), 5) / 5
        out.append({"end_ts": ts + 60 * k, "bid": price - 0.005, "ask": price + 0.005})
    return out
