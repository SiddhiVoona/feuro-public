import numpy as np
import pytest

from feuro.backtest import partial_spearman, run, split, walk_forward_hit_rate
from feuro.synthetic import make_events

ARGS = (["tone"], "score", "move")


def test_holdout_is_the_newest_fifth():
    dev, hold = split(make_events(50).sample(frac=1, random_state=1))
    assert len(hold) == 10 and dev["ts"].max() < hold["ts"].min()


def test_a_planted_signal_passes():
    assert run(make_events(effect=1.0), *ARGS, n_boot=400)["development"]["PASS"]


def test_a_useless_score_rarely_passes():
    passes = sum(run(make_events(effect=0.0, seed=s), *ARGS, n_boot=200)["development"]["PASS"] for s in range(30))
    assert passes <= 4


def test_holdout_stays_sealed():
    failed = make_events(effect=0.0)
    assert "holdout" not in run(failed, *ARGS, n_boot=200)
    with pytest.raises(RuntimeError, match="sealed"):
        run(failed, *ARGS, final=True, n_boot=200)


def test_a_score_that_only_copies_the_baseline_adds_nothing():
    rng = np.random.default_rng(0)
    base = rng.normal(size=300)
    y = base + rng.normal(size=300)
    copy = np.exp(base)  # same ranking as the baseline
    assert not abs(partial_spearman(copy, y, [base])) > 0.01


def test_walk_forward_ignores_later_events():
    # Making the last move 1,000 times bigger keeps its direction. Earlier predictions
    # must not notice; a fit on all the data would swing toward that one event.
    df = make_events(60, effect=0.3)
    changed = df.copy()
    changed.loc[59, "move"] *= 1000
    assert walk_forward_hit_rate(df, ["score"], "move") == walk_forward_hit_rate(changed, ["score"], "move")
