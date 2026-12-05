# Undervisited Radar: Rank the Next Roblox Breakout

[![make.fun bounty](https://img.shields.io/badge/make.fun-bounty-blue)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)
[![Python 3.13](https://img.shields.io/badge/python-3.13-yellow)](https://www.python.org/downloads/release/python-3130/)

A forecaster for the make.fun bounty *Undervisited Radar: Rank the Next Roblox
Breakout*. Given one snapshot of small Roblox games, it ranks the eligible
games (under 25,000 visits) most likely to reach 100,000 total visits within
30 days, likeliest first, and decides how many to name (0–10).

## How it works

1. **Platform drift.** The median log-slope of established games' (25,000+
   visits) daily visits measures whether the whole platform is drifting up
   (viral week), flat (normal), down (quiet), or weaker still (no-breakout
   week). On the practice snapshots this single number separates the four
   week kinds almost perfectly.
2. **Per-game features.** A spike-capped recent level (last 3 days), a
   growth estimate combining the 14-day and 7-day log-slopes with a
   median-ratio term — shrunk toward the platform drift for games with only
   a few days of history — staying power from the favorites share and mean
   session length, launch age, and shape terms that punish a peak left
   behind days ago and a one-day spike that is already fading.
3. **Projection and probability.** A damped projection grows the recent
   level at the estimated rate for a staying-power-dependent horizon, then
   holds it flat. A ridge regression fitted on the 12 public practice
   snapshots predicts `log(future 30-day visits / (30 × level))` from the
   features; the implied margin over the visits still needed, under a
   lognormal noise scale that widens for short histories and fast growers,
   gives each game's breakout probability.
4. **Choosing the list length.** Games are ranked by probability. The list
   length `k ∈ 0..10` maximises the expected normalised-DCG score under a
   posterior over the number of breakouts, which combines the drift-based
   week-type prior with a Poisson likelihood from the summed probabilities.
   In a dead week the posterior mass on zero breakouts makes the empty list
   win; in a viral week the full ten picks win.

Everything is deterministic: ties break by margin, then by game id.

## Running

`main.py` (Python 3.13, standard library only) reads every `/input/<id>.in`
and writes `/output/<id>.out`. For a local check it also accepts
`python3 main.py <input> <output>`.

On the public examples it scores 1.0 on the brief's example and passes 11 of
the 12 practice snapshots at the 0.4 bar (the three no-breakout weeks get the
correct empty list), at roughly 0.12 s per snapshot including interpreter
start-up.

## License

MIT — see [LICENSE](LICENSE).
