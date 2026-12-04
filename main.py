#!/usr/bin/env python3
"""Undervisited Radar: rank the games most likely to break out.

Reads one snapshot of game records ({"snapshot_date": ..., "games": [...]})
and writes {"ranked": [...]} with up to 10 ids of games whose total visits
are still under 25,000 but which are most likely to reach 100,000 total
visits within the next 30 days.

Method: for every eligible game we fit a log-linear trend to its daily
visit counts, project that trend (damped) 30 days forward, and combine the
projection with engagement signals (favorites ratio, average session
length, trend quality, spike penalty, launch flag) in a logistic model
whose weights were fitted on the 12 practice snapshots shipped with the
bounty kit. A week-level detector recognises "nothing breaks out" weeks
(median eligible slope falling and established games drifting down) and
answers with an empty list there.

Pure standard library, fully deterministic.
"""

import json
import math
import os
import sys

# Logistic model constants (fitted on the practice snapshots).
MU = [-3.1911, -0.1178, -0.1051, 0.0763, 0.3848, 0.9446, 0.0955, -0.7115, 0.8488]
SD = [1.8834, 0.5986, 0.6201, 0.4347, 0.3353, 0.3065, 0.2939, 0.9112, 2.0726]
W = [0.5948, 0.4362, 0.2434, 0.3034, 0.3888, 0.6978, 0.2186, 0.4935, -0.0469]
BIAS = -4.618

VISIT_CAP = 25000        # eligibility: total visits must stay under this
TARGET = 100000          # breakout threshold on total visits
PICK_THRESHOLD = 0.15    # minimum model probability to be listed
MAX_PICKS = 10

NONE_MS_LIMIT = -0.012   # median eligible slope below this ...
NONE_DE_LIMIT = 1.0      # ... and established drift below this => empty list


def log_linear_fit(dv):
    """Least-squares fit of log(daily) against day index over nonzero days.

    Returns (slope, fitlast, r2, nz) where fitlast is the fitted value on
    the last day of the window and nz is the number of nonzero days.
    With fewer than 3 nonzero days no fit is attempted: slope and r2 are
    0.0 and fitlast falls back to the last observed daily count.
    """
    pts = [(i, math.log(x)) for i, x in enumerate(dv) if x > 0]
    nz = len(pts)
    if nz < 3:
        fitlast = float(dv[-1]) if dv else 0.0
        return 0.0, fitlast, 0.0, nz
    n = float(nz)
    mean_x = sum(p[0] for p in pts) / n
    mean_y = sum(p[1] for p in pts) / n
    sxx = sum((p[0] - mean_x) ** 2 for p in pts)
    sxy = sum((p[0] - mean_x) * (p[1] - mean_y) for p in pts)
    slope = sxy / sxx if sxx > 0.0 else 0.0
    intercept = mean_y - slope * mean_x
    ss_tot = sum((p[1] - mean_y) ** 2 for p in pts)
    if ss_tot == 0.0:
        r2 = 0.0
    else:
        ss_res = sum((p[1] - (intercept + slope * p[0])) ** 2 for p in pts)
        r2 = 1.0 - ss_res / ss_tot
    fitlast = math.exp(intercept + slope * (len(dv) - 1))
    return slope, fitlast, r2, nz


def mean(values):
    if not values:
        return 0.0
    return sum(values) / float(len(values))


def median(values):
    if not values:
        return 0.0
    ordered = sorted(values)
    mid = len(ordered) // 2
    if len(ordered) % 2 == 1:
        return ordered[mid]
    return 0.5 * (ordered[mid - 1] + ordered[mid])


def sigmoid(logit):
    if logit >= 0.0:
        return 1.0 / (1.0 + math.exp(-logit))
    e = math.exp(logit)
    return e / (1.0 + e)


def game_probability(game):
    """Breakout probability for one eligible game."""
    visits = game.get("visits", 0)
    dv = game.get("daily_visits") or []
    slope, fitlast, r2, nz = log_linear_fit(dv)

    last3 = mean(dv[-3:])
    if len(dv) >= 6:
        prev3 = mean(dv[-6:-3])
    else:
        prev3 = mean(dv[:3])
    ratio3 = last3 / max(prev3, 1.0)
    spike = (max(dv) / max(last3, 1.0)) if dv else 0.0

    fav = game.get("favorites", 0) / max(visits, 1)
    sess = float(game.get("avg_session_min", 0) or 0)
    need = TARGET - visits

    # Damped exponential projection of the fitted level over 30 days.
    s = min(slope, 0.6)
    growth = 0.0
    for t in range(1, 31):
        growth += math.exp(min(0.45 * s * t, 60.0))
    proj = max(fitlast, 0.0) * growth

    x = [
        math.log(max(proj, 1.0) / need),
        math.log(max(fav, 0.004) / 0.05),
        math.log(max(sess, 1.0) / 13.0),
        slope * 5.0,
        r2,
        math.log1p(fitlast) / 5.0,
        1.0 if nz <= 3 else 0.0,
        -spike / 3.0,
        math.log(max(ratio3, 1e-9)),
    ]
    logit = BIAS
    for xi, wi, mui, sdi in zip(x, W, MU, SD):
        logit += wi * (xi - mui) / sdi
    return sigmoid(logit)


def is_none_week(games):
    """Detect a week where nothing breaks out.

    Two week-level signals must agree: the median log-linear slope of
    eligible games (with at least 4 observed days) is clearly negative,
    and the established games (>= 25k visits) drifted down from the first
    half of the window to the second half.
    """
    slopes = []
    for game in games:
        if game.get("visits", 0) >= VISIT_CAP:
            continue
        dv = game.get("daily_visits") or []
        nonzero = sum(1 for v in dv if v > 0)
        if nonzero >= 4:
            slope, _, _, _ = log_linear_fit(dv)
            slopes.append(slope)
    ms = median(slopes)

    num = 0
    den = 0
    for game in games:
        if game.get("visits", 0) < VISIT_CAP:
            continue
        dv = game.get("daily_visits") or []
        num += sum(dv[7:])
        den += sum(dv[:7])
    de = (num / float(den)) if den > 0 else 1.0

    return ms < NONE_MS_LIMIT and de < NONE_DE_LIMIT


def rank_snapshot(snapshot):
    games = snapshot.get("games", [])
    if is_none_week(games):
        return []
    scored = []
    for game in games:
        visits = game.get("visits", 0)
        if visits >= VISIT_CAP:
            continue
        p = game_probability(game)
        if p > PICK_THRESHOLD:
            scored.append((game.get("id"), p))
    scored.sort(key=lambda item: (-item[1], item[0]))
    return [gid for gid, _ in scored[:MAX_PICKS]]


def resolve_paths(argv):
    input_path = None
    output_path = None
    i = 0
    while i < len(argv):
        arg = argv[i]
        if arg == "--input" and i + 1 < len(argv):
            input_path = argv[i + 1]
            i += 2
        elif arg == "--output" and i + 1 < len(argv):
            output_path = argv[i + 1]
            i += 2
        else:
            i += 1
    if input_path is None:
        input_path = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    if output_path is None:
        output_path = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    return input_path, output_path


def output_name(input_name):
    if input_name.endswith(".in"):
        return input_name[:-3] + ".out"
    root, _ext = os.path.splitext(input_name)
    return root + ".out"


def process_file(input_file, output_file):
    with open(input_file, "r", encoding="utf-8") as fh:
        snapshot = json.load(fh)
    ranked = rank_snapshot(snapshot)
    with open(output_file, "w", encoding="utf-8") as fh:
        json.dump({"ranked": ranked}, fh)
        fh.write("\n")


def main(argv):
    input_path, output_path = resolve_paths(argv)
    os.makedirs(output_path, exist_ok=True)
    if os.path.isfile(input_path):
        name = output_name(os.path.basename(input_path))
        process_file(input_path, os.path.join(output_path, name))
        return 0
    for name in sorted(os.listdir(input_path)):
        if not name.endswith(".in"):
            continue
        process_file(
            os.path.join(input_path, name),
            os.path.join(output_path, output_name(name)),
        )
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
