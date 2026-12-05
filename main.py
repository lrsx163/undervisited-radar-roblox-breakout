#!/usr/bin/env python3
"""Undervisited Radar: rank small Roblox games by breakout probability.

For each snapshot in /input/<id>.in, writes /output/<id>.out with
{"ranked": [...]}: up to 10 eligible games (visits < 25,000) most likely to
reach 100,000 total visits within 30 days, likeliest first.

Method (fitted on the 12 public practice snapshots):
  1. Platform drift: median log-slope of established games' daily visits.
     It separates quiet / normal / viral / no-breakout weeks cleanly.
  2. Per-game features: robust recent level, shrunk growth estimate,
     staying power (favorites share + session length), launch age, and
     spike/fade shape terms (a one-day spike that is already fading and a
     peak left behind days ago both predict decay).
  3. A ridge regression predicts log(future 30-day visits / (30 * level));
     the implied margin over the visits still needed, with a lognormal
     noise scale that grows for short histories and fast growers, gives
     P(breakout) per game.
  4. The list length k in 0..10 maximises the expected DCG score under a
     posterior over the number of breakouts T, combining the drift-based
     week-type prior with a Poisson likelihood from the summed
     probabilities. The T = 0 mass makes the empty list win in dead weeks.

Pure standard library, fully deterministic.
"""

import json
import math
import os
import statistics
import sys

# --- fitted constants (ridge regression on the practice snapshots) ---
REG_INTERCEPT = -0.446546168129242
REG_COEF = {
    "g": 6.752673,
    "proj": 0.052735,
    "fav": -0.993144,
    "sess": -0.004347,
    "stay": 0.439032,
    "logage": -0.078081,
    "new": 0.497269,
    "age14": 0.666122,
    "drift": 0.337128,
    "faded": -0.361928,
    "jump3": -0.635171,
    "jump_dec": -0.436855,
    "spike_excess": -0.575814,
    "base_ratio": -0.957432,
    "accel": -1.457693,
    "g_stay": 1.617251,
    "g_drift": 6.405951,
    "new_excess": -0.936666,
    "loglevel": -0.009677,
    "g_age": -1.924965,
    "nactf": 0.120826,
    "stay_drift": 0.670362,
    "new_stay": 0.656223,
    "new_drift": 0.307962,
    "new_level": -0.099057,
    "g2": -1.803655,
}
CAL_SHIFT = 0.30
CAL_SCALE = 1.7

WEEK_CENTERS = {"none": -0.0235, "quiet": -0.009, "normal": 0.0015, "viral": 0.027}
WEEK_RANGES = {
    "none": [0],
    "quiet": [2, 3, 4],
    "normal": [4, 5, 6, 7, 8],
    "viral": [11, 12, 13, 14, 15, 16, 17, 18],
}
DRIFT_SIGMA = 0.0045

# D[m] = sum_{i=1..m} 1/log2(i+1)
D = [0.0] + [sum(1.0 / math.log2(i + 1) for i in range(1, m + 1)) for m in range(1, 11)]


def mean(xs):
    return sum(xs) / len(xs) if xs else 0.0


def median(xs):
    return statistics.median(xs) if xs else 0.0


def slope_log(seg):
    if len(seg) < 2:
        return 0.0
    xs = list(range(len(seg)))
    ys = [math.log(v + 1) for v in seg]
    mx = mean(xs)
    my = mean(ys)
    den = sum((x - mx) ** 2 for x in xs)
    if den == 0:
        return 0.0
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / den


def active_days(game):
    """Daily visits since release (leading pre-release zeros removed)."""
    daily = game.get("daily_visits") or []
    daily = [float(v) for v in daily]
    n = len(daily)
    age = game.get("days_since_release")
    try:
        age = int(age)
    except (TypeError, ValueError):
        age = n
    if age < 1:
        age = 1
    start = max(0, n - age) if age < n else 0
    act = daily[start:]
    return act if act else [0.0], age


def platform_drift(games):
    slopes = []
    for game in games:
        try:
            visits = float(game.get("visits", 0))
        except (TypeError, ValueError):
            continue
        if visits >= 25000:
            act, _ = active_days(game)
            if mean(act[-7:]) > 50:
                slopes.append(slope_log(act))
    return median(slopes) if slopes else 0.0


def game_features(game, drift):
    act, age = active_days(game)
    try:
        visits = float(game.get("visits", 0))
    except (TypeError, ValueError):
        visits = 0.0
    need = 100000.0 - visits

    last3 = act[-3:]
    level = 0.5 * mean(last3) + 0.5 * median(last3)
    if len(last3) == 3:
        s = sorted(last3)
        if s[2] > 2.2 * s[1] + 20:
            capped = mean([s[0], s[1], min(s[2], 1.6 * s[1] + 10)])
            level = 0.5 * capped + 0.5 * median(last3)

    g7 = slope_log(act[-7:])
    gall = slope_log(act)
    gfirst = slope_log(act[:7]) if len(act) >= 7 else gall
    prev_seg = act[-7:-3] if len(act) >= 7 else act[:-3]
    med_prev = median(prev_seg) if prev_seg else act[0]
    gratio = math.log((median(last3) + 1) / (med_prev + 1)) / 3.5 if len(act) > 3 else 0.0

    base_seg = act[-10:-3] if len(act) >= 6 else act[:-3]
    baseline = median(base_seg) if base_seg else act[0]
    jump3 = math.log((median(last3) + 1) / (baseline + 1)) if len(act) >= 6 else 0.0
    declining = 1.0 if (len(last3) >= 2 and last3[-1] < max(last3) * 0.85) else 0.0

    try:
        favorites = float(game.get("favorites", 0))
    except (TypeError, ValueError):
        favorites = 0.0
    try:
        sess = float(game.get("avg_session_min", 0))
    except (TypeError, ValueError):
        sess = 0.0
    fav = favorites / max(visits, 1.0)
    stay = 0.5 * min(fav / 0.10, 1.5) + 0.5 * min(sess / 25.0, 1.5)

    nact = len(act)
    peak = max(act)
    since_peak = nact - 1 - act.index(peak)
    faded = max(math.log((peak + 1) / (level + 1)), 0.0) if since_peak >= 3 else 0.0

    g_raw = 0.5 * gall + 0.3 * g7 + 0.2 * gratio
    w = nact / (nact + 3.0)
    g_est = w * g_raw + (1 - w) * (drift + 0.02)
    if since_peak >= 3 and level < 0.6 * peak:
        g_est = min(g_est, 0.0)
    g_est = max(min(g_est, 0.35), -0.15)

    # Damped projection: grow at g_est for H days (H from staying power), then flat.
    horizon = 4 + 14 * min(max(stay, 0.0), 1.2) / 1.2
    total = 0.0
    cur = max(level, 0.0)
    for t in range(30):
        if t < horizon:
            cur *= math.exp(g_est)
        total += cur
    proj = math.log(max(total, 1.0) / max(30 * level, 1.0))

    new = 1.0 if age <= 4 else 0.0
    new_excess = max(0.0, math.log(max(level, 1.0) / 1100.0)) if age <= 6 else 0.0
    jump3_c = max(min(jump3, 2.2), -1.6)
    base_ratio = max(min(math.log((baseline + 1) / (level + 1)), 1.6), -1.6) if len(act) >= 6 else 0.0

    return {
        "level": level,
        "need": need,
        "nact": nact,
        "g": g_est,
        "proj": proj,
        "fav": fav,
        "sess": sess / 10.0,
        "stay": stay,
        "logage": math.log(age + 1),
        "new": new,
        "age14": min(age, 20) / 20.0,
        "drift": drift,
        "faded": faded,
        "jump3": jump3_c,
        "jump_dec": jump3_c * declining,
        "spike_excess": max(0.0, jump3 - 1.0) * declining,
        "base_ratio": base_ratio,
        "accel": g7 - gfirst,
        "g_stay": g_est * stay,
        "g_drift": g_est * drift * 10,
        "new_excess": new_excess,
        "loglevel": math.log(level + 1),
        "g_age": g_est * min(age, 20) / 20.0,
        "nactf": nact / 14.0,
        "stay_drift": stay * drift * 10,
        "new_stay": new * stay,
        "new_drift": new * drift * 10,
        "new_level": new * math.log(level + 1),
        "g2": g_est * abs(g_est) * 10,
    }


def phi(z):
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def breakout_prob(feat):
    yhat = REG_INTERCEPT + sum(REG_COEF[name] * feat[name] for name in REG_COEF)
    pred_future = (30 * feat["level"] + 5) * math.exp(yhat) - 5
    margin = pred_future / max(feat["need"], 1.0)
    sigma = 0.55 + 0.35 * math.exp(-(feat["nact"] - 1) / 3.0) + 2.2 * max(feat["g"], 0.0)
    p = phi((math.log(max(margin, 1e-9)) - CAL_SHIFT) / (CAL_SCALE * sigma))
    return p, margin


def poisson_pmf(t, lam):
    if lam <= 0:
        return 1.0 if t == 0 else 0.0
    return math.exp(-lam + t * math.log(lam) - math.lgamma(t + 1))


def breakout_count_posterior(drift, sump):
    weights = {}
    for kind, center in WEEK_CENTERS.items():
        w = math.exp(-0.5 * ((drift - center) / DRIFT_SIGMA) ** 2)
        lik = sum(poisson_pmf(t, sump) for t in WEEK_RANGES[kind])
        weights[kind] = w * max(lik, 1e-9)
    total_w = sum(weights.values()) or 1.0
    dist = {}
    for kind, w in weights.items():
        liks = {t: poisson_pmf(t, sump) for t in WEEK_RANGES[kind]}
        lik_total = sum(liks.values()) or 1.0
        for t in WEEK_RANGES[kind]:
            dist[t] = dist.get(t, 0.0) + (w / total_w) * liks[t] / lik_total
    return dist


def choose_k(probs, dist):
    best_k, best_e = 0, -1.0
    for k in range(0, min(10, len(probs)) + 1):
        expected = 0.0
        for t, pr in dist.items():
            if t == 0:
                expected += pr * (1.0 if k == 0 else 0.0)
            else:
                num = sum(probs[i] / math.log2(i + 2) for i in range(k))
                expected += pr * num / D[max(k, min(t, 10))]
        if expected > best_e + 1e-12:
            best_e, best_k = expected, k
    return best_k


def rank_snapshot(snapshot):
    games = snapshot.get("games") or []
    drift = platform_drift(games)
    scored = []
    for game in games:
        try:
            visits = float(game.get("visits", 0))
        except (TypeError, ValueError):
            continue
        gid = game.get("id")
        if visits >= 25000 or not isinstance(gid, str):
            continue
        feat = game_features(game, drift)
        p, margin = breakout_prob(feat)
        scored.append((gid, p, margin))
    # Deterministic order: probability desc, margin desc, id asc.
    scored.sort(key=lambda item: (-item[1], -item[2], item[0]))
    probs = [item[1] for item in scored]
    dist = breakout_count_posterior(drift, sum(probs))
    k = choose_k(probs, dist)
    return [item[0] for item in scored[:k]]


def process_file(in_path, out_path):
    with open(in_path, "r", encoding="utf-8-sig") as fh:
        snapshot = json.load(fh)
    ranked = rank_snapshot(snapshot)
    out_dir = os.path.dirname(out_path)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as fh:
        fh.write(json.dumps({"ranked": ranked}) + "\n")
    os.chmod(out_path, 0o644)


def main(argv):
    if len(argv) >= 3:
        process_file(argv[1], argv[2])
        return 0
    # The grader mounts the case at /input and collects /output; the local
    # process driver stands in for those mounts with environment variables.
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR") or "/input"
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR") or "/output"
    names = []
    if os.path.isdir(in_dir):
        names = sorted(name for name in os.listdir(in_dir) if name.endswith(".in"))
    os.makedirs(out_dir, exist_ok=True)
    for name in names:
        stem = name[: -len(".in")]
        process_file(os.path.join(in_dir, name), os.path.join(out_dir, stem + ".out"))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
