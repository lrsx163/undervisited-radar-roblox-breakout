# Undervisited Radar — Rank the Next Roblox Breakout

[![make.fun](https://img.shields.io/badge/make.fun-task-ff5c8a)](https://make.fun/competitions/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue)](LICENSE)
[![Python 3.13](https://img.shields.io/badge/python-3.13-3776ab)](https://www.python.org/downloads/release/python-3130/)

A forecaster for the make.fun bounty *Undervisited Radar: Rank the Next Roblox
Breakout*. Given one snapshot of games, it ranks the eligible games (under
25,000 total visits) by their probability of reaching 100,000 visits within the
next 30 days, and writes at most 10 ids as `{"ranked": [...]}`.

## How it works

**Sustainable level.** Each game's recent level is a spike-capped weighted mean
of its last 3 active days (pre-release zeros are dropped). A sudden jump of
more than ~3.3x in the last few days after a flat baseline marks a one-day
spike that fades within days; for those games the level falls back to the
pre-spike baseline, so a spike never masquerades as growth.

**Robust growth and staying power.** Growth comes from Theil–Sen log slopes
over 7 and 14 days, first-half vs second-half consistency, and median ratios.
Short histories are shrunk toward the platform drift, and growth is clipped to
non-positive for games that peaked and faded. Staying power combines the
favorites share and average session length through saturating transforms.

**Projection and probability.** Two damped-growth projections (growth held for
H days, then flat, with H rising with staying power) feed a ridge regression
fitted on the 12 public practice snapshots against
`log(actual 30-day visits / (30 * level))`. The predicted margin over the
visits still needed becomes a probability through a normal CDF whose width
grows for short histories and extreme growth.

**Week kind and list length.** The platform drift — the median log slope of
established games — separates viral, normal, quiet, and empty weeks. A
posterior over the four week kinds (Gaussian drift likelihood × Poisson
likelihood of the summed probabilities over each kind's breakout range) gives
a distribution for the number of breakouts. The program then picks the list
length k in 0..10 that maximises the expected DCG score, so weeks where
nothing is likely to break out produce an empty list.

On the public examples the entry passes all 13 cases (score 1 on the brief's
example and on all three empty weeks), and leave-one-snapshot-out validation
on the 12 practice snapshots passes every case at the 0.4 bar.

## Running it

Pure Python 3.13 standard library, deterministic, no network:

- Reads every `*.in` under `$MAKEFUN_INPUT_DIR` (default `/input`) and writes
  the matching `*.out` under `$MAKEFUN_OUTPUT_DIR` (default `/output`).
- With two arguments, `python3 main.py <input> <output>` processes one file.
