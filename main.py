"""Undervisited Radar: rank eligible games by breakout probability.

Method: for each game fit a log-linear trend to its daily visit counts,
shrink the slope by how much history backs it (a 2-day slope is mostly
noise, a 14-day slope is solid), project the next 30 days with that slope
decaying, and score the game with a logistic model fitted on the 12 public
practice snapshots. Features: log projected-gain / visits-still-needed,
shrunk slope, favorites share, session length, age, last-day jump vs the
fitted trend, worst log residual, days of history, recent level, and the
platform-wide drift of the week. The favorites/session coefficients are
downweighted 4x from the raw fit: leave-one-case-out checks showed the
full fit overweights them (a 35-minute session or a 0.11 favorites share
alone could outrank a much stronger trend). The week's drift also sets how
many breakouts to expect, which drives how many picks to emit: fewer in
quiet weeks, up to 10 in viral weeks, and an empty list when the week
looks like a no-breakout week. Deterministic, standard library only, no
network, no wall-clock use.
"""

import json
import math
import os

# Logistic model fitted on the 12 public practice snapshots (features in
# this order: log projected gain / need, shrunk slope, log favorites ratio,
# log session length, log days since release, last-day jump, max |log
# residual|, nonzero days, week drift, log recent level). The favorites
# and session coefficients below are the fitted values downweighted 4x.
MEAN = (-3.1713, 0.0154, -3.1124, 2.4599, 3.5728, 1.0712, 0.4599, 11.9316, 1.0299, 4.7122)
SD = (1.9613, 0.0761, 0.6081, 0.6201, 1.5817, 0.5866, 0.491, 4.0278, 0.1439, 1.5461)
W = (1.4515, 0.4653, 0.1444, 0.1042, -0.2564, -0.2014,
     -1.2860, 0.1263, 0.7005, 0.5807)
BIAS = -6.1785

# Empirical-Bayes slope shrinkage, fitted on the practice snapshots:
# log daily counts carry ~0.174 residual noise and true daily growth rates
# vary with sd ~0.079, so a slope's standard error is 0.174 / sqrt(Sxx)
# and the slope is shrunk by TAU^2 / (TAU^2 + SE^2).
SIGMA = 0.174
TAU = 0.079
DECAY = 0.95

# A week whose platform drift is below this looks like a no-breakout week:
# on such a week any pick scores 0 while an empty list scores 1.
NO_BREAKOUT_DRIFT = 0.92


def trend(daily):
    """Log-linear fit over nonzero days.

    Returns (shrunk slope, fitted level at the last day, max |log residual|,
    nonzero days). The slope is shrunk toward 0 by its standard error, so
    a slope from 2 days of history barely counts while one from 14 does.
    """
    pts = [(t, v) for t, v in enumerate(daily) if v > 0]
    if not pts:
        return 0.0, 0.0, 0.0, 0
    if len(pts) == 1:
        return 0.0, float(pts[0][1]), 0.0, 1
    n = float(len(pts))
    mt = sum(t for t, _ in pts) / n
    my = sum(math.log(v) for _, v in pts) / n
    sxx = sum((t - mt) ** 2 for t, _ in pts)
    slope = 0.0
    if sxx:
        slope = sum((t - mt) * (math.log(v) - my) for t, v in pts) / sxx
    level = math.exp(my + slope * (len(daily) - 1 - mt))
    worst = 0.0
    for t, v in pts:
        r = abs(math.log(v) - (my + slope * (t - mt)))
        if r > worst:
            worst = r
    se = SIGMA / math.sqrt(sxx) if sxx else 9.9
    shrink = TAU * TAU / (TAU * TAU + se * se)
    return slope * shrink, level, worst, len(pts)


def project_gain(level, slope):
    """Sum of the next 30 days at the fitted level, growth decaying daily."""
    g = slope
    if g > 0.3:
        g = 0.3
    elif g < -0.2:
        g = -0.2
    total = 0.0
    v = level
    for _ in range(30):
        v *= 1.0 + g
        total += v
        g *= DECAY
    return total


def week_drift(games):
    """Median per-game ratio of late-half to early-half daily visits."""
    ratios = []
    for g in games:
        dv = g["daily_visits"]
        h = len(dv) // 2
        if h == 0:
            continue
        early = sum(dv[:h])
        late = sum(dv[h:])
        if early > 0:
            ratios.append(late / early)
    if not ratios:
        return 1.0
    ratios.sort()
    m = len(ratios)
    if m % 2:
        return ratios[m // 2]
    return 0.5 * (ratios[m // 2 - 1] + ratios[m // 2])


def breakout_prob(game, drift):
    dv = game["daily_visits"]
    level3 = sum(dv[-3:]) / 3.0
    slope, level, worst, n = trend(dv)
    jump = dv[-1] / level if level > 0 else 0.0
    if jump > 5.0:
        jump = 5.0
    if worst > 2.0:
        worst = 2.0
    if drift > 1.4:
        drift = 1.4
    elif drift < 0.7:
        drift = 0.7
    need = max(1, 100000 - game["visits"])
    gain = project_gain(level, slope)
    if gain <= 0.0:
        gain = 1e-6
    ratio = math.log(gain / need)
    feats = (
        ratio,
        slope,
        math.log(game["favorites"] / max(1, game["visits"]) + 1e-4),
        math.log(max(0.1, game["avg_session_min"])),
        math.log(max(1, game["days_since_release"])),
        jump,
        worst,
        float(n),
        drift,
        math.log(level3 + 1.0),
    )
    z = BIAS
    for f, mu, sd, w in zip(feats, MEAN, SD, W):
        s = (f - mu) / sd
        if s > 3.5:
            s = 3.5
        elif s < -3.5:
            s = -3.5
        z += w * s
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    ez = math.exp(z)
    return ez / (1.0 + ez)


def rank_weight(i):
    """1 / log2(i + 1) for 1-based rank i."""
    return 1.0 / math.log2(i + 1)


def pick(games, drift):
    """Return the ranked list of game ids to emit."""
    if drift < NO_BREAKOUT_DRIFT:
        return []
    if drift < 1.00:
        expected_breakouts = 3
    elif drift < 1.15:
        expected_breakouts = 6
    else:
        expected_breakouts = 12
    scored = []
    for g in games:
        if g["visits"] < 25000:
            scored.append((breakout_prob(g, drift), g["id"]))
    scored.sort(key=lambda p: (-p[0], p[1]))
    scored = scored[:10]
    cap = min(expected_breakouts, 10)
    weights = [rank_weight(i + 1) for i in range(10)]
    denom_cap = sum(weights[:cap])
    best_k = 0
    best_score = 0.0
    num = 0.0
    for k in range(1, len(scored) + 1):
        num += scored[k - 1][0] * weights[k - 1]
        den = denom_cap if k <= cap else sum(weights[:k])
        score = num / den
        if score > best_score:
            best_score = score
            best_k = k
    return [gid for _, gid in scored[:best_k]]


def main():
    names = sorted(n for n in os.listdir("/input") if n.endswith(".in"))
    if not names:
        raise SystemExit("no input file in /input")
    name = names[0]
    case_id = name[:-3]
    with open(os.path.join("/input", name), "r", encoding="utf-8") as fh:
        snap = json.load(fh)
    games = snap["games"]
    drift = week_drift(games)
    ranked = pick(games, drift)
    os.makedirs("/output", exist_ok=True)
    with open(os.path.join("/output", case_id + ".out"), "w",
              encoding="utf-8") as fh:
        json.dump({"ranked": ranked}, fh)
        fh.write("\n")


if __name__ == "__main__":
    main()
