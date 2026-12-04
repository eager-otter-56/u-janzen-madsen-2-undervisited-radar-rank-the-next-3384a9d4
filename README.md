# Undervisited Radar

[![Competition](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![Rank](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/eager-otter-56/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/rank.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![Reward](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/eager-otter-56/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/reward.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)

An entry for the make.fun bounty
[Undervisited Radar: Rank the Next Roblox Breakout](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4).

## What it does

`main.py` reads one snapshot of game records
(`{"snapshot_date": ..., "games": [...]}`) and writes a ranked shortlist of
up to 10 game ids: the games still under 25,000 total visits that are most
likely to reach 100,000 total visits within the next 30 days.

## Method

For every eligible game (visits < 25,000) the program:

1. Fits a log-linear trend to the game's daily visit counts over the
   snapshot window (nonzero days only) and projects the fitted level 30
   days forward with a damped exponential.
2. Combines that projection — relative to the visits still needed to reach
   100,000 — with engagement signals (favorites-per-visit ratio, average
   session length), trend quality (fit R²), a one-day-spike penalty, a
   recent-momentum ratio, and a just-launched flag in a logistic model.
   The model weights were fitted on the 12 practice snapshots shipped with
   the bounty kit.
3. Lists every game whose breakout probability exceeds 0.15, most likely
   first, up to 10 games.

A week-level detector runs before picking: when the median trend of
eligible games is clearly negative **and** the established games
(≥ 25,000 visits) drifted down across the window, the week is classified
as a "nothing breaks out" week and the program answers with an empty list.

The program is pure Python standard library and fully deterministic: no
randomness, no clock, no network.

## How to run

```sh
python3 main.py --input /input --output /output
```

- `--input` may name a directory (every `*.in` file in it is processed) or
  a single snapshot file. Without the flag, `$MAKEFUN_INPUT_DIR` is used,
  falling back to `/input`.
- For each input `<name>.in`, the answer is written to `<name>.out` in the
  output directory (`--output`, else `$MAKEFUN_OUTPUT_DIR`, else
  `/output`) as JSON: `{"ranked": ["g123", ...]}`.
