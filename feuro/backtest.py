"""Does a new score predict the price move after an event, beyond a simple baseline?

The rule is fixed before any result is seen. A score passes only if BOTH are true:
  1. its correlation with the move, after removing the baseline, has a 95% interval
     that excludes zero;
  2. adding it to the baseline predicts direction better, using past events only.

The newest 20% of events is the holdout. It stays sealed unless the development events
pass and you ask for it with final=True.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import rankdata

HOLDOUT_FRAC = 0.2


def split(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(development, holdout) by time, never at random: a random split leaks the future."""
    df = df.sort_values("ts").reset_index(drop=True)
    n_hold = int(np.ceil(len(df) * HOLDOUT_FRAC))
    return df.iloc[:len(df) - n_hold], df.iloc[len(df) - n_hold:]


def partial_spearman(x, y, controls) -> float:
    """Rank correlation of x and y after removing the ranked controls from both."""
    X = np.column_stack([np.ones(len(x))] + [rankdata(c) for c in controls])
    rx, ry = rankdata(x), rankdata(y)
    ex = rx - X @ np.linalg.lstsq(X, rx, rcond=None)[0]
    ey = ry - X @ np.linalg.lstsq(X, ry, rcond=None)[0]
    spread = np.sqrt((ex @ ex) * (ey @ ey))
    return float(ex @ ey / spread) if spread > 0 else float("nan")


def bootstrap_interval(x, y, controls, n: int = 2000, seed: int = 0) -> tuple[float, float]:
    """95% interval from redrawing the events with replacement."""
    rng = np.random.default_rng(seed)
    x, y, controls = np.asarray(x), np.asarray(y), [np.asarray(c) for c in controls]
    draws = []
    for _ in range(n):
        i = rng.integers(0, len(x), len(x))
        draws.append(partial_spearman(x[i], y[i], [c[i] for c in controls]))
    low, high = np.nanpercentile(draws, [2.5, 97.5])
    return float(low), float(high)


def walk_forward_hit_rate(df: pd.DataFrame, features: list[str], target: str, min_train: int = 20) -> float:
    """Share of moves whose direction was called right, each by a fit on earlier events only."""
    df = df.sort_values("ts")
    X = np.column_stack([np.ones(len(df))] + [df[f].to_numpy(float) for f in features])
    y = df[target].to_numpy(float)
    hits = []
    for k in range(min_train, len(y)):
        beta = np.linalg.lstsq(X[:k], y[:k], rcond=None)[0]
        hits.append(np.sign(X[k] @ beta) == np.sign(y[k]))
    return float(np.mean(hits)) if hits else float("nan")


def grade(df: pd.DataFrame, baseline: list[str], score: str, target: str, n_boot: int = 2000) -> dict:
    controls = [df[b] for b in baseline]
    low, high = bootstrap_interval(df[score], df[target], controls, n=n_boot)
    base_hit = walk_forward_hit_rate(df, baseline, target)
    full_hit = walk_forward_hit_rate(df, baseline + [score], target)
    up = float((df[target] > 0).mean())
    return {"events": len(df), "correlation": partial_spearman(df[score], df[target], controls),
            "interval": (low, high), "baseline_hit_rate": base_hit, "with_score_hit_rate": full_hit,
            "always_guess_majority": max(up, 1 - up),
            "PASS": bool((low > 0 or high < 0) and full_hit > base_hit)}


def run(df: pd.DataFrame, baseline: list[str], score: str, target: str,
        final: bool = False, n_boot: int = 2000) -> dict:
    df = df.dropna(subset=[target, score, *baseline])
    dev, hold = split(df)
    out = {"development": grade(dev, baseline, score, target, n_boot), "holdout_events": len(hold)}
    if final:
        if not out["development"]["PASS"]:
            raise RuntimeError("Development failed, so the holdout stays sealed.")
        out["holdout"] = grade(hold, baseline, score, target, n_boot)
    return out
