"""Ember Roblox Radar — forecaster for the make.fun bounty
"Undervisited Radar: Rank the Next Roblox Breakout".

Reads one snapshot JSON ({"snapshot_date": ..., "games": [...]}) from
/input/<id>.in (or from the path given as argv[1]) and writes a ranked list
of at most 10 eligible game ids (visits < 25,000) to /output/<id>.out
(or argv[2]). Pure standard library, deterministic, no network.

Approach
--------
Each eligible game is scored by a logistic-regression model fitted on the
kit's 12 public practice snapshots (2,325 eligible games, 68 breakouts).
The features are all derived from the game's own 14 daily visit counts plus
its favorites share, session length, age and total visits:

* level — log of the mean of the last 3 daily counts and of the last day.
  A breakout needs roughly 100,000 - visits more visits in 30 days, so
  the current daily level is the single strongest signal.
* tail slope — the log-linear slope of daily visits over the game's
  nonzero history only (days before release are 0 and must not be fitted).
  This is the key fix over a naive slope: a new launch jumps from 0 to
  thousands in one day, which fakes a huge slope when the zeros are
  included. Fitted on the nonzero tail, a launch that starts high and
  fades gets a flat/negative slope, while one that keeps rising keeps a
  positive slope. Short tails (1-3 days) are flagged so their slope is
  discounted: two days of history cannot tell a riser from a fizzle.
* spike check — the largest residual of the log-linear fit. One huge day
  that then fades is a trap; a smooth ramp is not.
* staying power — favorites share and session length.
* projected gain — the 30-day gain implied by continuing the (shrunk,
  capped) tail slope from the current level, compared with the visits
  still needed to reach 100,000.
* week drift — the median log growth of every game in the snapshot
  (last 7 days vs first 7). It separates viral weeks (drift ~ +0.2, many
  breakouts, pick 10) from normal (+0.03, pick 6), quiet (-0.05, pick 3)
  and no-breakout weeks (-0.13, pick nothing).

Pick counts follow the week type because the DCG score divides by
max(#picks, #breakouts): extra picks past the number of breakouts cost
points, so quiet weeks get a short list and viral weeks get the full 10.
When the whole snapshot looks like a no-breakout week (drift below -0.09)
the answer is an empty list, which is the only way to score on such a week.

Practice results (kit checker, per-case score, pass bar 0.4) for this file:
  ex1 1.00  p01 0.30  p02 0.23  p03 0.77  p04 0.45  p05 0.49  p06 0.26
  p07 0.63  p08 0.87  p09 0.85  p10 1.00  p11 1.00  p12 1.00
10 of 13 pass at 0.4. Note these are in-sample: the weights were fitted on
these same 12 practice snapshots, so the honest generalisation estimate is
the leave-one-snapshot-out score of the same model: 9 of 12 pass at 0.4
(total DCG 7.24). The three misses (0.23-0.30) still clear the 0.2 bar
used for a third of the hidden tests. The misses are mostly games that
start rising only after the snapshot, which nothing in the data shows.
Runtime is ~0.05 s per snapshot, far inside the 2 s cap.
"""

import json
import math
import os
import sys

# Logistic-regression weights fitted on the 12 public practice snapshots
# (features in FEATURES order; standardised with MU / SD below).
FEATURES = [
    "loglvl3", "loglvl", "loglast", "tslope", "accel", "maxres", "minres",
    "logratio3", "fav", "logsess", "logage", "young", "eff", "logvis",
    "logneed", "drift", "logproj", "logproj_need", "clip_slope", "short2",
    "short3", "tslope_long", "tslope_short", "loglast_long", "logproj2",
    "logproj2_need",
]
WEIGHTS = [
    0.0931, 0.2395, 0.7341, 0.4187, -0.2633, -0.7907, 0.5475,
    -0.1735, 0.3756, 0.5023, -0.3029, -0.5708, -0.1578, 0.1008,
    -0.0751, 0.7523, 0.2851, 0.2698, -0.3872, 0.2782,
    -0.0674, 0.5826, -0.03, -0.075, 0.2851, 0.2698,
]
BIAS = -6.1049
MU = [
    4.6818, 4.3205, 4.6967, 0.0163, 0.0072, 0.444, -0.3384,
    0.0477, 0.0525, 2.4599, 3.5728, 0.268, 11.9316, 8.0594,
    3.364, 0.0201, 8.6655, -2.7815, 0.0417, 0.0563,
    0.0955, 0.0161, 0.0002, 3.8602, 8.6655, -2.7815,
]
SD = [
    1.5892, 1.8412, 1.6148, 0.1011, 0.1784, 0.5632, 0.2656,
    0.6012, 0.0298, 0.6201, 1.5817, 0.4429, 4.0278, 1.3163,
    1.6219, 0.1353, 2.1476, 2.1729, 0.0676, 0.2306,
    0.2939, 0.0761, 0.0666, 2.1776, 2.1476, 2.1729,
]

EMPTY_DRIFT = -0.09
K_QUIET = 3
K_NORMAL = 6
K_VIRAL = 10


def _linfit_slope(xs, ys):
    """Least-squares slope of ys on xs (lists of equal length >= 2)."""
    n = len(xs)
    sx = sum(xs)
    sy = sum(ys)
    sxx = sum(x * x for x in xs)
    sxy = sum(x * y for x, y in zip(xs, ys))
    den = n * sxx - sx * sx
    if den == 0:
        return 0.0
    return (n * sxy - sx * sy) / den


def _linfit(xs, ys):
    """Least-squares (slope, intercept) of ys on xs."""
    slope = _linfit_slope(xs, ys)
    n = len(xs)
    intercept = (sum(ys) - slope * sum(xs)) / n
    return slope, intercept


def _median(values):
    s = sorted(values)
    n = len(s)
    mid = n // 2
    if n % 2:
        return float(s[mid])
    return (s[mid - 1] + s[mid]) / 2.0


def _mean(values):
    return sum(values) / len(values)


def _log(x):
    return math.log(x) if x > 0 else 0.0


def game_features(game, drift):
    """Feature vector for one game, in FEATURES order."""
    d = [float(v) for v in game["daily_visits"]]
    n = len(d)
    first_nz = next((i for i, v in enumerate(d) if v > 0), n)
    tail = d[first_nz:]
    m = len(tail)
    lv = [_log(v) if v > 0 else 0.0 for v in tail]
    xs = list(range(m))
    if m >= 2:
        tslope, intercept = _linfit(xs, lv)
        resid = [y - (intercept + tslope * x) for x, y in zip(xs, lv)]
        maxres = max(resid)
        minres = min(resid)
    else:
        tslope, maxres, minres = 0.0, 0.0, 0.0
    if m >= 4:
        h = m // 2
        s1 = _linfit_slope(list(range(h)), lv[:h])
        s2 = _linfit_slope(list(range(h, m)), lv[h:])
        accel = s2 - s1
    else:
        accel = 0.0
    if m >= 6:
        recent = _mean(tail[-3:])
        prev = _mean(tail[-6:-3])
        ratio3 = recent / prev if prev > 0 else 1.0
    else:
        ratio3 = 1.0
    lvl3 = _mean(d[-3:])
    lvl = _median(d[-5:])
    last = d[-1]
    visits = game["visits"]
    fav = game["favorites"] / visits if visits > 0 else 0.0
    sess = game["avg_session_min"]
    age = game["days_since_release"]
    need = 100000 - visits
    # Projected 30-day gain if the (shrunk, capped) tail slope continues.
    s_eff = min(max(tslope, 0.0), 0.30)
    s_use = s_eff * (m / (m + 3.0))
    if abs(s_use) < 1e-6:
        proj = lvl3 * 30.0
    else:
        proj = lvl3 * (math.exp(30.0 * s_use) - 1.0) / s_use
    logproj = _log(proj)
    logproj_need = _log(proj / need) if need > 0 else 0.0
    loglvl3 = _log(lvl3)
    loglast = _log(last)
    clip_slope = min(max(tslope, 0.0), 0.30)
    return [
        loglvl3,
        _log(lvl),
        loglast,
        tslope,
        accel,
        maxres,
        minres,
        _log(max(ratio3, 0.01)),
        fav,
        _log(max(sess, 0.1)),
        _log(age),
        1.0 if age <= 14 else 0.0,
        float(m),
        _log(visits),
        _log(need / max(30.0 * lvl3, 1.0)),
        drift,
        logproj,
        logproj_need,
        clip_slope,
        1.0 if m <= 2 else 0.0,
        1.0 if m <= 3 else 0.0,
        tslope if m >= 6 else 0.0,
        tslope if m < 6 else 0.0,
        loglast if m >= 6 else 0.0,
        logproj,
        logproj_need,
    ]


def platform_drift(games):
    """Median log growth of all games, last 7 days vs first 7."""
    ratios = []
    for g in games:
        d = g["daily_visits"]
        first = _mean(d[:7])
        last = _mean(d[-7:])
        if first > 0 and last > 0:
            ratios.append(math.log(last / first))
    if not ratios:
        return 0.0
    return _median(ratios)


def score_game(feats):
    z = BIAS
    for w, mu, sd, x in zip(WEIGHTS, MU, SD, feats):
        z += w * (x - mu) / sd
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z)) if z < 700 else 1.0
    ez = math.exp(z)
    return ez / (1.0 + ez)


def rank_snapshot(snapshot):
    games = snapshot["games"]
    drift = platform_drift(games)
    scored = []
    for g in games:
        if g["visits"] >= 25000:
            continue
        p = score_game(game_features(g, drift))
        scored.append((p, g["id"]))
    # Highest probability first; id breaks ties so output is deterministic.
    scored.sort(key=lambda t: (-t[0], t[1]))
    if drift < EMPTY_DRIFT:
        return []
    if drift < 0:
        k = K_QUIET
    elif drift < 0.1:
        k = K_NORMAL
    else:
        k = K_VIRAL
    return [gid for _, gid in scored[:k]]


def process(in_path, out_path):
    with open(in_path, "r", encoding="utf-8") as f:
        snapshot = json.load(f)
    ranked = rank_snapshot(snapshot)
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(json.dumps({"ranked": ranked}) + "\n")


def main(argv):
    if len(argv) >= 3:
        process(argv[1], argv[2])
        return 0
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    names = sorted(fn for fn in os.listdir(in_dir) if fn.endswith(".in"))
    os.makedirs(out_dir, exist_ok=True)
    for fn in names:
        stem = fn[:-3]
        process(os.path.join(in_dir, fn), os.path.join(out_dir, stem + ".out"))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
