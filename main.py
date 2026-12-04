#!/usr/bin/env python3
"""Undervisited Radar: rank under-visited Roblox games by breakout odds.

Reads snapshot JSON files ({"snapshot_date": ..., "games": [...]}) and, for
each snapshot, writes {"ranked": [...]} with up to 10 ids of games that have
fewer than 25,000 visits yet look most likely to reach 100,000 total visits
within 30 days.

Method: for every eligible game we fit a least-squares line to the log of
its positive daily visit counts, project that trend 30 days ahead with a
damping factor, and feed nine hand-built features (projection vs. remaining
need, favourites ratio, session length, slope, fit quality, fitted level,
launch flag, spike penalty, recent momentum) into a logistic model whose
weights were fitted offline on labelled snapshots. A separate week-level
check detects "none weeks" -- snapshots whose whole field is decaying -- in
which case the correct answer is an empty list.

Pure Python 3.13 standard library; deterministic.
"""

import json
import math
import os
import sys

MU = [-3.1911, -0.1178, -0.1051, 0.0763, 0.3848, 0.9446, 0.0955, -0.7115, 0.8488]
SD = [1.8834, 0.5986, 0.6201, 0.4347, 0.3353, 0.3065, 0.2939, 0.9112, 2.0726]
W = [0.5948, 0.4362, 0.2434, 0.3034, 0.3888, 0.6978, 0.2186, 0.4935, -0.0469]
BIAS = -4.618

VISIT_CAP = 25000
TARGET = 100000
THRESHOLD = 0.15
MAX_PICKS = 10


def _mean(xs):
    return sum(xs) / len(xs) if xs else 0.0


def fit_trend(dv):
    """Least-squares fit of log(daily visits) against day index.

    Returns (slope, r2, fitlast): the per-day log growth rate, the fit's
    coefficient of determination, and the fitted visit level on the last
    day of the window. With fewer than 3 positive days there is nothing to
    fit, so the slope is 0 and the level falls back to the last raw count.
    """
    pts = [(i, math.log(x)) for i, x in enumerate(dv) if x > 0]
    if len(pts) < 3:
        return 0.0, 0.0, float(dv[-1]) if dv else 0.0
    n = len(pts)
    mx = sum(p[0] for p in pts) / n
    my = sum(p[1] for p in pts) / n
    sxx = sum((p[0] - mx) ** 2 for p in pts)
    sxy = sum((p[0] - mx) * (p[1] - my) for p in pts)
    slope = sxy / sxx if sxx > 0 else 0.0
    intercept = my - slope * mx
    ss_tot = sum((p[1] - my) ** 2 for p in pts)
    ss_res = sum((p[1] - (intercept + slope * p[0])) ** 2 for p in pts)
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0
    fitlast = math.exp(intercept + slope * (len(dv) - 1))
    return slope, r2, fitlast


def sigmoid(z):
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    e = math.exp(z)
    return e / (1.0 + e)


def breakout_probability(game):
    """Logistic breakout score for one eligible game."""
    visits = game.get("visits", 0)
    dv = game.get("daily_visits") or []
    slope, r2, fitlast = fit_trend(dv)
    nz = sum(1 for x in dv if x > 0)

    last3 = _mean(dv[-3:])
    prev3 = _mean(dv[-6:-3]) if len(dv) >= 6 else _mean(dv[:3])
    ratio3 = last3 / max(prev3, 1.0)
    spike = (max(dv) / max(last3, 1.0)) if dv else 0.0

    fav = game.get("favorites", 0) / max(visits, 1)
    sess = game.get("avg_session_min", 0)
    need = TARGET - visits

    s = min(slope, 0.6)
    growth = sum(math.exp(0.45 * s * t) for t in range(1, 31))
    proj = max(fitlast, 0.0) * growth

    x = [
        math.log(max(proj, 1.0) / need),
        math.log(max(fav, 0.004) / 0.05),
        math.log(max(sess, 1.0) / 13.0),
        slope * 5,
        r2,
        math.log1p(fitlast) / 5,
        1.0 if nz <= 3 else 0.0,
        -spike / 3,
        math.log(max(ratio3, 1e-9)),
    ]
    logit = BIAS + sum(
        w * ((xi - m) / sd) for w, xi, m, sd in zip(W, x, MU, SD)
    )
    return sigmoid(logit)


def _median(xs):
    if not xs:
        return 0.0
    ys = sorted(xs)
    n = len(ys)
    mid = n // 2
    if n % 2:
        return ys[mid]
    return (ys[mid - 1] + ys[mid]) / 2


def is_none_week(games):
    """Detect a "none week": a snapshot in which no game breaks out.

    Two market-wide signals must agree that the field is cooling:

    * the median trend slope of the eligible games (visits < 25,000, at
      least 4 nonzero daily counts) is below -0.012, i.e. the typical
      candidate is shrinking by more than ~1.2% a day; and
    * the established games (visits >= 25,000) collectively took in fewer
      visits in the second half of the window (days 7+) than in the first
      half (days 0-6).

    When both hold, nothing in the snapshot is on a breakout trajectory and
    the correct answer is an empty list.
    """
    slopes = []
    for game in games:
        if game.get("visits", 0) >= VISIT_CAP:
            continue
        dv = game.get("daily_visits") or []
        if sum(1 for x in dv if x > 0) >= 4:
            slopes.append(fit_trend(dv)[0])
    ms = _median(slopes)

    num = 0
    den = 0
    for game in games:
        if game.get("visits", 0) < VISIT_CAP:
            continue
        dv = game.get("daily_visits") or []
        num += sum(dv[7:])
        den += sum(dv[:7])
    de = num / den if den > 0 else 1.0

    return ms < -0.012 and de < 1.0


def rank_snapshot(snapshot):
    games = snapshot.get("games", [])
    if is_none_week(games):
        return []
    scored = []
    for game in games:
        if game.get("visits", 0) >= VISIT_CAP:
            continue
        scored.append((game.get("id"), breakout_probability(game)))
    scored.sort(key=lambda item: (-item[1], item[0]))
    return [gid for gid, p in scored if p > THRESHOLD][:MAX_PICKS]


def resolve_dir(argv, flag, env_name, default):
    if flag in argv:
        return argv[argv.index(flag) + 1]
    return os.environ.get(env_name) or default


def main(argv):
    in_path = resolve_dir(argv, "--input", "MAKEFUN_INPUT_DIR", "/input")
    out_dir = resolve_dir(argv, "--output", "MAKEFUN_OUTPUT_DIR", "/output")
    os.makedirs(out_dir, exist_ok=True)
    if os.path.isdir(in_path):
        names = sorted(f for f in os.listdir(in_path) if f.endswith(".in"))
        paths = [os.path.join(in_path, f) for f in names]
    else:
        paths = [in_path]
    for path in paths:
        with open(path, "r", encoding="utf-8") as fh:
            snapshot = json.load(fh)
        base = os.path.basename(path)
        if base.endswith(".in"):
            base = base[:-3]
        out_path = os.path.join(out_dir, base + ".out")
        with open(out_path, "w", encoding="utf-8") as fh:
            json.dump({"ranked": rank_snapshot(snapshot)}, fh)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
