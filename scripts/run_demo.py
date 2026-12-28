"""Grade the placeholder score in two made-up worlds. No downloads, keys or real data."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from feuro.backtest import run  # noqa: E402
from feuro.synthetic import make_events  # noqa: E402

WORLDS = (("Score has nothing to do with prices", 0.0), ("Score really moves prices", 1.0))

if __name__ == "__main__":
    print("MADE-UP DATA, PLACEHOLDER SCORE. These are not FEURO's results.\n")
    for name, effect in WORLDS:
        r = run(make_events(effect=effect), ["tone"], "score", "move")
        d = r["development"]
        print(f"{name}\n"
              f"  events graded          {d['events']} ({r['holdout_events']} more stay sealed)\n"
              f"  correlation            {d['correlation']:+.2f}  (95% interval {d['interval'][0]:+.2f} to {d['interval'][1]:+.2f})\n"
              f"  direction called right {d['baseline_hit_rate']:.0%} with the baseline, {d['with_score_hit_rate']:.0%} with the score added\n"
              f"  verdict                {'PASS' if d['PASS'] else 'FAIL'}\n")
