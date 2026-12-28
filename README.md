# FEURO

I tested whether a brain model could predict how crowds react to financial news. **So far it hasn't beaten simple baselines.** This repo shows the testing method with made-up data and a placeholder score. It can't reproduce my actual results.

**This is a cleaned public version.** I removed the private parts: which brain regions I use, how the score is built, the real events and prices, and my research notes.

## Why I built it
News moves prices because people react to it. Meta's TRIBE v2 predicts how an average brain responds to text, audio and video. I wanted to know whether that predicted response says anything about what traders do next.

## What I found

The main test used Federal Reserve statements, press conferences, minutes and Beige Books since 2023. The question was whether the brain score predicted how interest rate expectations moved on Kalshi, a prediction market, beyond what plain text sentiment already said.

| Measured on 81 development events | Result |
| --- | --- |
| Correlation after removing the baseline | -0.08 (95% interval -0.29 to +0.11) |
| Direction called right, baseline alone | 42% |
| Direction called right, brain score added | 29% |
| Verdict under the rule I wrote first | **Fail** |

The interval includes zero and the score made predictions worse. The sample is small, and only 30 of the 81 price moves were big enough to count in the direction check, so this can't rule out a small effect. Because the development test failed, I never opened the 21 held-out events.

Two side studies taught me more:

- **The brain score reacted more to color than to a crash.** I scored 44 short clips of price charts. Recoloring a crash moved the score 40% more than swapping the crash for a rally did. The model was responding to how a chart looks, not what it means, so I stopped the chart tests.
- **I reproduced a published brain-scan study of stock moves.** Using the authors' public data on 274 trials, I matched all four of their accuracy results (up to 66%). That study measured real people in a scanner, not a brain model, and its edge over price data alone wasn't reliable in my rerun.

A test on movie trailers is ready but hasn't been run.

## How it works

```
event ──► text ──► score ─────────────┐
                   baseline sentiment ├─► pass or fail, by a rule fixed in advance
prices known at the time ──► move ────┘
```

| File | What it does |
| --- | --- |
| `feuro/align.py` | Reads prices using only what was known at that moment |
| `feuro/backtest.py` | The pass rule, the walk-forward check and the sealed holdout |
| `feuro/placeholder.py` | **A stand-in score with no meaning.** It measures word length |
| `feuro/synthetic.py` | Made-up events and prices with a known answer planted in them |
| `feuro/tribefix.py` | My fix for a word-timing bug I hit in TRIBE v2 |
| `tests/` | Checks for all of the above |

A score passes only if both are true:

1. Its link to the price move still holds after removing the baseline, with a 95% interval that excludes zero.
2. Adding it to the baseline calls direction better, using only past events.

## What broke
- **The brain model heard long speeches several times over.** On audio longer than a minute, every chunk got the full transcript. One 1,000-word text turned into 8,008 words. `feuro/tribefix.py` attaches each word once, at the right time.
- **Tiny price moves were noise.** Most measured moves were smaller than one price step, so they were flattering or punishing scores at random. I stopped counting them in the direction check and logged that I made the change after seeing early results.
- **One signal passed, then failed.** A crowd-attention measure looked good on Bitcoin. I wrote down a new test for it on Ethereum, ran it once, and it failed.

## What I learned
- Write the pass rule before looking. It's the only reason I trust the "no".
- Check the baseline first. Text sentiment didn't work here either, which tells you how noisy the target is.
- Plant a fake signal in fake data. If the test can't find it, a "fail" on real data means nothing.

## How to run it
You need Python 3.10 or newer. There is no key, model or data to download.

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python scripts/run_demo.py   # grade the placeholder score in two made-up worlds
.venv/bin/python -m pytest             # run the tests
```

The demo prints a fail when the score is useless and a pass when a real effect is planted. **Those numbers come from made-up data, not from my research.**

`tribefix.py` is tested on a small imitation of the bug. Using it for real needs the `tribev2` package and a large GPU.

## Licenses and limits
TRIBE v2 belongs to Meta and is licensed for non-commercial use only (CC BY-NC 4.0). None of its code or weights are in this repo. This is a research project, not investment advice.

I built FEURO with Claude Code, which wrote much of the code and text under my direction.
