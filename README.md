# Undervisited Radar — Rank the Next Roblox Breakout

[![make.fun task](https://img.shields.io/badge/make.fun-task-blue)](https://make.fun/competitions/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)
[![Python 3.13](https://img.shields.io/badge/python-3.13-yellow)](https://www.python.org/)

Given one snapshot of Roblox game records, rank the small games (under
25,000 visits) most likely to pass 100,000 total visits within the next
30 days, likeliest first, at most ten of them.

## How it works

**Per-game features (~85).** Each eligible game's 14 daily counts are
trimmed to its post-release days and summarized by:

- a *sustainable base* level — the recent 3-day mean, capped at the
  pre-jump level when a >3.3× spike in the last four days stalls
  (spike games almost never break out);
- *growth* — Theil–Sen log slopes over 4/7/14-day windows and both
  halves, shrunk toward the platform drift for short histories and
  truncated at zero for spiking or fading games, plus shape terms
  (acceleration, half-to-half consistency, up-day fraction, noise,
  last-step, endpoint growth);
- *staying power* — `0.55·fav/(fav+0.05) + 0.45·sess/(sess+10)` from
  the favorites rate and average session length, which noisily reflects
  how long growth lasts;
- *damped-growth projections* — the 30-day visit multiplier if growth
  continues for a staying-power-dependent horizon and then flattens,
  under two horizons.

**Projection model.** A ridge regression (λ = 5, weights
`base/(base+150)`, target clipped to ±3.5) fitted on the twelve public
practice snapshots predicts `log(future30 / (30·base))`. The prediction
is recalibrated (`1.6·ŷ + 0.05`, plus a small platform-drift offset) and
converted to a breakout probability with a normal CDF on the log margin
over the visits still needed, with σ growing for short histories and
steep slopes. Hyperparameters were chosen by leave-one-snapshot-out
cross-validation (total 9.32/12; 11 of 12 snapshots ≥ 0.4, 10 ≥ 0.6,
all three no-breakout weeks answered with an empty list).

**Week-kind posterior and list length.** The platform drift — the
median log slope of established games (≥ 25,000 visits) — is combined
with a Poisson term on the summed breakout probabilities to form a
posterior over the four kinds of week (none / quiet / normal / viral,
hidden-test priors 2/6/3/6 of 17), giving a distribution over the
number of breakouts T. Games are ranked by breakout probability
(ties: margin, then id), and the list length k ∈ 0..10 maximizes the
expected normalized-DCG score
`E[score(k)] = Σ_T P(T) · S(k) / D(max(k, min(T, 10)))`, where `S(k)`
is the discounted sum of the top-k probabilities — so a likely-empty
week yields an empty list, and viral weeks use all ten slots.

## Running

`main.py` (Python 3.13, standard library only) reads every `*.in`
snapshot from `$MAKEFUN_INPUT_DIR` (default `/input`) and writes
`{"ranked": [...]}` to the matching file in `$MAKEFUN_OUTPUT_DIR`
(default `/output`). Inputs may carry a byte-order mark and the
shorter 7-day record form. Output is deterministic — two runs produce
byte-identical files — and a 340-game snapshot processes in about
0.1 s, far inside the 2 s cap.

## License

MIT — see [LICENSE](LICENSE).
