# Undervisited Radar

[![Competition](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![Rank](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/eager-otter-56/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/rank.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![Reward](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/eager-otter-56/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/reward.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)

Entry for the make.fun bounty [Undervisited Radar: Rank the Next Roblox Breakout](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4).

Given a snapshot of Roblox games (each with fewer than 25,000 visits in the
candidate pool), `main.py` ranks up to 10 games most likely to reach 100,000
total visits within 30 days — and returns an empty list for "none weeks",
snapshots whose whole field is decaying so that nothing breaks out.

## Method

For every eligible game (visits < 25,000):

1. **Trend fit** — a least-squares line is fitted to the log of the positive
   daily visit counts, giving a per-day growth slope, an R² fit quality, and
   a fitted visit level for the last day.
2. **Damped projection** — the fitted level is projected 30 days ahead with
   the slope capped at 0.6 and damped by a 0.45 factor per day, then compared
   against the visits still needed to reach 100,000.
3. **Logistic model** — nine features (log projection/need ratio, favourites
   ratio, average session length, slope, R², fitted level, a launch flag for
   games with at most 3 nonzero days, a one-day spike penalty, and recent
   3-day momentum) are standardised and scored by a logistic regression whose
   weights were fitted offline on labelled practice snapshots. Games scoring
   above 0.15 are emitted, best first, at most 10.
4. **None-week detection** — before ranking, the snapshot itself is checked:
   if the median eligible game's trend slope is below −0.012 *and* the
   established games (visits ≥ 25,000) took in fewer visits in the second
   week than the first, the whole market is cooling and the answer is an
   empty list.

The program is deterministic and uses only the Python 3.13 standard library.

## How to run

```sh
python3 main.py --input <input-dir-or-file> --output <output-dir>
```

The input directory (or `MAKEFUN_INPUT_DIR`, default `/input`) holds one
`*.in` JSON snapshot per case, shaped as
`{"snapshot_date": ..., "games": [...]}`. For each `<name>.in` the program
writes `<name>.out` into the output directory (or `MAKEFUN_OUTPUT_DIR`,
default `/output`) containing `{"ranked": ["<game id>", ...]}`.
