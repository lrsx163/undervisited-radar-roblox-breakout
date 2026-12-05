#!/usr/bin/env python3
"""Undervisited Radar: rank under-25k-visit games likeliest to pass 100k visits in 30 days.

Method (fitted on the 12 public practice snapshots, leave-one-snapshot-out validated):
  1. Per game, build a sustainable recent level ("base"): a spike-capped weighted
     level of the last 3 active days, replaced by the pre-spike level when a sudden
     >3.3x jump in the last few days marks a fading one-day spike.
  2. Robust growth from Theil-Sen log slopes (7d / 14d / first-half / median ratios),
     shrunk toward the platform drift for short histories and clipped to <= 0 for
     faded or spiked games. Staying power combines favorites share and session
     length through smooth saturating transforms.
  3. A ridge regression (coefficients below, fitted against log(actual 30-day
     visits / (30 * base))) predicts the 30-day total; two damped-growth
     projections (growth held for H days, H growing with staying power) enter as
     features. P(breakout) = Phi((log margin - mu) / sigma), sigma widening for
     short histories and extreme growth.
  4. The week kind (none / quiet / normal / viral) gets a posterior from the
     established games' median log drift (Gaussian) times a Poisson likelihood of
     the summed breakout probabilities over each kind's breakout range. The list
     length k in 0..10 maximises the expected DCG score under the implied
     distribution of the breakout count, so empty weeks yield an empty list.

Pure standard library, fully deterministic (stable tie-breaks: probability,
then log margin, then id).
"""

import json
import math
import os
import sys

# --------------------------------------------------------------------------
# Fitted constants (ridge on the 12 practice snapshots, lambda = 15,
# target log(actual30 / (30 * base)) clipped to [-3, 3],
# sample weight base / (base + 150); features standardised by MEANS/SDS).
# --------------------------------------------------------------------------
YBAR = -0.018283
MEANS = [-0.001266, 0.013332, 0.014533, 0.013797, -0.018522, 0.020784, 0.478661,
         0.052842, 0.476038, 0.539109, 2.464328, 0.504420, -0.000146, 0.000173,
         2.998482, 0.214281, -0.000321, 1.317289, 0.428802, 0.293457, 0.219687,
         0.059742, 0.228285, -0.002966, -0.001307, -0.049733, 0.041072, 0.003227,
         0.031380, -0.000372, 0.015543, 0.189112, 5.532769, 0.004563, 0.683181,
         0.165447, 0.107383, 0.046284, 0.050484, 0.002049, 0.307932, 0.030140,
         0.007508]
SDS = [0.068020, 0.148434, 0.109406, 0.184144, 0.124525, 0.115492, 0.222307,
       0.029647, 0.138372, 0.144993, 0.624983, 0.131004, 0.035247, 0.020058,
       1.437749, 0.410323, 0.029388, 2.560677, 0.591964, 0.455346, 0.676600,
       0.237008, 0.461729, 0.318064, 0.018228, 0.780224, 0.931120, 0.279779,
       0.174343, 0.027857, 0.090002, 1.065864, 1.114859, 0.012871, 0.906440,
       0.543198, 0.214266, 0.082272, 0.218942, 0.063002, 1.351593, 0.502052,
       0.113658]
BETA = [-0.004201, -0.315498, 0.255011, 0.020771, -0.097298, -0.067953, 0.065097,
        -0.028287, 0.058080, 0.025140, 0.012765, 0.046262, 0.099521, 0.133111,
        0.024095, 0.061647, -0.063378, -0.245028, 0.047674, -0.077666, -0.158646,
        0.170444, -0.025332, -0.021501, 0.068928, 0.109164, 0.114661, -0.031783,
        -0.040132, 0.056639, 0.220049, -0.070336, -0.047753, 0.075770, -0.010116,
        0.017249, 0.138319, 0.007117, 0.024226, -0.081336, -0.037979, 0.039723,
        0.225494]
MU = 0.2
SIG0, SIG1, SIG2 = 0.7, 0.3, 0.5  # sigma = SIG0 + SIG1/sqrt(m) + SIG2*|g|

# Week-kind model: drift centres from the practice snapshots, hidden-test priors.
WEEK_CENTERS = {"none": -0.0232, "quiet": -0.0084, "normal": 0.0010, "viral": 0.0259}
WEEK_SD = 0.0045
WEEK_PRIORS = {"none": 2.0 / 17.0, "quiet": 6.0 / 17.0, "normal": 3.0 / 17.0, "viral": 6.0 / 17.0}
WEEK_RANGES = {"none": (0, 0), "quiet": (2, 4), "normal": (4, 8), "viral": (11, 18)}

DISCOUNTS = [1.0 / math.log2(i + 1) for i in range(1, 12)]  # rank i -> index i-1
D_CUM = [0.0]
for _v in DISCOUNTS:
    D_CUM.append(D_CUM[-1] + _v)


def median(xs):
    if not xs:
        return 0.0
    s = sorted(xs)
    n = len(s)
    mid = n // 2
    if n % 2:
        return float(s[mid])
    return (s[mid - 1] + s[mid]) / 2.0


def ols_slope(ys):
    n = len(ys)
    if n < 2:
        return 0.0
    mx = (n - 1) / 2.0
    my = sum(ys) / n
    den = 0.0
    num = 0.0
    for x, y in enumerate(ys):
        den += (x - mx) ** 2
        num += (x - mx) * (y - my)
    return num / den if den else 0.0


def theil_sen(ys):
    n = len(ys)
    if n < 2:
        return 0.0
    slopes = []
    for i in range(n):
        yi = ys[i]
        for j in range(i + 1, n):
            slopes.append((ys[j] - yi) / (j - i))
    return median(slopes)


def capped_series(active):
    m = len(active)
    out = []
    for i, v in enumerate(active):
        neigh = [active[j] for j in range(max(0, i - 2), min(m, i + 3)) if j != i]
        if neigh:
            med = median(neigh)
            if med > 0 and v > 3.0 * med + 50.0:
                v = 2.0 * med
        out.append(float(v))
    return out


def active_days(game):
    raw = game.get("daily_visits") or []
    d = []
    for x in raw:
        try:
            d.append(float(x))
        except (TypeError, ValueError):
            d.append(0.0)
    n = len(d)
    if n == 0:
        return [0.0], 1
    try:
        age = int(game.get("days_since_release") or n)
    except (TypeError, ValueError):
        age = n
    if age < 1:
        age = 1
    if age < n:
        return d[n - age:], age
    return d, age


def platform_drift(games):
    slopes = []
    for g in games:
        try:
            visits = float(g.get("visits"))
        except (TypeError, ValueError):
            continue
        if visits < 25000:
            continue
        active, _age = active_days(g)
        if len(active) >= 7:
            cap = capped_series(active)
            slopes.append(ols_slope([math.log(v + 1.0) for v in cap]))
    return median(slopes) if slopes else 0.0


def game_features(game, drift):
    active, age = active_days(game)
    m = len(active)
    cap = capped_series(active)
    last3 = cap[-3:]
    if len(last3) == 3:
        recent = 0.2 * last3[0] + 0.3 * last3[1] + 0.5 * last3[2]
    elif last3:
        recent = sum(last3) / len(last3)
    else:
        recent = 0.0
    tail7 = cap[-7:]
    level7 = sum(tail7) / len(tail7) if tail7 else 0.0
    logs = [math.log(v + 1.0) for v in cap]
    rawlogs = [math.log(v + 1.0) for v in active]
    g7 = theil_sen(logs[-7:])
    g14 = theil_sen(logs)
    g3 = ols_slope(rawlogs[-3:])
    g_first = theil_sen(logs[:7]) if m >= 8 else g14
    g_min_half = min(g_first, g7) if m >= 8 else g7
    if m >= 6:
        g_ratio = math.log((median(cap[-3:]) + 1.0) / (median(cap[-6:-3]) + 1.0)) / 3.0
    else:
        g_ratio = g7
    if m >= 10:
        ratio_half = math.log((median(cap[-7:]) + 1.0) / (median(cap[:7]) + 1.0)) / 7.0
    else:
        ratio_half = g14
    diffs = [rawlogs[i] - rawlogs[i - 1] for i in range(1, m)]
    if diffs:
        recent_diffs = diffs[-7:]
        up_frac = sum(1 for x in recent_diffs if x > 0) / len(recent_diffs)
        slope_last = diffs[-1]
    else:
        up_frac = 0.5
        slope_last = 0.0

    jump_max = 0.0
    jump_idx = -1
    for i in range(1, m):
        r = math.log((active[i] + 1.0) / (active[i - 1] + 1.0))
        if r > jump_max:
            jump_max = r
            jump_idx = i
    pre_level = 0.0
    post_decline = 0.0
    spike = 0.0
    if jump_idx >= 3 and jump_max > 1.2:
        pre_level = median(active[:jump_idx])
        post_decline = ols_slope(rawlogs[jump_idx:])
        spike = jump_max * max(0.0, -post_decline + 0.15)
    is_spike = 1.0 if (jump_idx >= 3 and jump_max > 1.2 and jump_idx >= m - 4
                       and post_decline < 0.30) else 0.0
    jump_recency = jump_max / (1.0 + max(0, (m - 1 - jump_idx))) if jump_idx >= 0 else 0.0
    if is_spike and pre_level > 0:
        base = pre_level * 1.15 + 0.12 * max(0.0, recent - pre_level)
    else:
        base = recent

    g_raw = 0.5 * g7 + 0.3 * g14 + 0.2 * g_ratio
    peak = max(active) if active else 0.0
    peak_idx = active.index(peak) if active else 0
    rec_med = median(active[-3:]) if active else 0.0
    fade = 0.0
    if peak > 0 and peak_idx <= m - 3:
        fade = max(0.0, math.log((peak + 1.0) / (rec_med + 1.0)))
    faded = 1.0 if (peak > 0 and peak_idx <= m - 3 and rec_med < 0.6 * peak) else 0.0
    gr = g_raw
    if faded or is_spike:
        gr = min(gr, 0.0)
    shrink = m / (m + 5.0)
    g_shrunk = shrink * gr + (1.0 - shrink) * drift
    if faded or is_spike:
        g_shrunk = min(g_shrunk, 0.0)
    g_shrunk = max(-0.25, min(0.30, g_shrunk))

    try:
        visits = float(game.get("visits"))
    except (TypeError, ValueError):
        visits = 0.0
    try:
        fav = float(game.get("favorites") or 0)
    except (TypeError, ValueError):
        fav = 0.0
    try:
        sess = float(game.get("avg_session_min") or 0)
    except (TypeError, ValueError):
        sess = 0.0
    fav_ratio = fav / max(visits, 1.0)
    fav_t = fav_ratio / (fav_ratio + 0.05)
    sess_t = sess / (sess + 10.0)
    stay_norm = 0.55 * fav_t + 0.45 * sess_t
    accel = g3 - g7
    is_new = 1.0 if age <= 5 else 0.0
    is_new1 = 1.0 if age == 1 else 0.0
    is_age2 = 1.0 if age == 2 else 0.0

    def damped_y(horizon):
        proj = 0.0
        for t in range(1, 31):
            if g_shrunk >= 0:
                proj += base * math.exp(g_shrunk * min(t, horizon))
            else:
                proj += base * math.exp(g_shrunk * t)
        if base > 0 and proj > 0:
            return math.log(proj / (30.0 * base))
        return -1.0

    y_damped = damped_y(5.0 + 16.0 * stay_norm)
    y_damped2 = damped_y(8.0 + 22.0 * stay_norm)
    need = 100000.0 - visits
    return {
        "m": m, "age": age, "recent": recent, "base": base, "level7": level7,
        "g7": g7, "g14": g14, "g_first": g_first, "g_min_half": g_min_half,
        "ratio_half": ratio_half, "up_frac": up_frac, "slope_last": slope_last,
        "g_ratio": g_ratio, "g_shrunk": g_shrunk, "fav_ratio": fav_ratio,
        "sess": sess, "fav_t": fav_t, "sess_t": sess_t, "stay_norm": stay_norm,
        "fade": fade, "faded": faded, "jump_max": jump_max,
        "post_decline": post_decline, "spike": spike, "is_spike": is_spike,
        "jump_recency": jump_recency, "accel": accel, "is_new": is_new,
        "is_new1": is_new1, "is_age2": is_age2, "y_damped": y_damped,
        "y_damped2": y_damped2, "need": need,
    }


def feat_vector(f, drift):
    lb = math.log(max(f["base"], 1.0))
    return [
        f["g_shrunk"],
        f["g7"],
        f["g14"],
        f["g_ratio"],
        f["g_min_half"],
        f["ratio_half"],
        f["up_frac"],
        f["fav_ratio"],
        f["fav_t"],
        f["sess_t"],
        math.log(max(f["sess"], 0.1)),
        f["stay_norm"],
        f["g_shrunk"] * f["stay_norm"],
        f["g_shrunk"] * f["stay_norm"] * f["stay_norm"],
        math.log(max(f["age"], 1)),
        f["is_new"],
        f["is_new"] * f["g_shrunk"],
        f["is_new"] * lb,
        f["fade"],
        f["faded"],
        f["spike"],
        f["is_spike"],
        f["jump_recency"],
        f["accel"],
        drift,
        f["y_damped"],
        f["y_damped2"],
        math.log((f["level7"] + 1.0) / (f["recent"] + 1.0)),
        f["is_new1"],
        f["is_new1"] * drift * 10.0,
        f["is_new1"] * f["stay_norm"],
        f["is_new1"] * lb,
        lb,
        f["g_shrunk"] * drift * 10.0,
        f["jump_max"],
        max(0.0, -f["post_decline"]) * f["jump_max"],
        f["is_new"] * f["stay_norm"],
        f["g_shrunk"] * f["g_shrunk"] * 10.0,
        f["is_age2"],
        f["is_age2"] * f["slope_last"],
        f["is_age2"] * lb,
        f["slope_last"],
        f["g_first"],
    ]


def phi(z):
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def breakout_prob(f, drift):
    x = feat_vector(f, drift)
    yhat = YBAR
    for j in range(len(x)):
        yhat += BETA[j] * (x[j] - MEANS[j]) / SDS[j]
    base = max(f["base"], 2.0)
    logmargin = math.log(30.0 * base) + yhat - math.log(max(f["need"], 1.0))
    sigma = SIG0 + SIG1 / math.sqrt(max(f["m"], 1)) + SIG2 * abs(f["g_shrunk"])
    p = phi((logmargin - MU) / sigma)
    if p < 1e-6:
        p = 1e-6
    elif p > 1.0 - 1e-6:
        p = 1.0 - 1e-6
    return p, logmargin


def poisson(k, lam):
    if lam <= 0:
        return 1.0 if k == 0 else 0.0
    return math.exp(-lam + k * math.log(lam) - math.lgamma(k + 1))


def breakout_count_dist(drift, s):
    post = {}
    for kind, center in WEEK_CENTERS.items():
        gauss = math.exp(-0.5 * ((drift - center) / WEEK_SD) ** 2) / WEEK_SD
        lo, hi = WEEK_RANGES[kind]
        like = sum(poisson(t, s) for t in range(lo, hi + 1))
        post[kind] = WEEK_PRIORS[kind] * gauss * like
    total = sum(post.values())
    if total <= 0:
        post = {kind: 0.25 for kind in WEEK_CENTERS}
    else:
        post = {kind: v / total for kind, v in post.items()}
    dist = {}
    for kind, pw in post.items():
        lo, hi = WEEK_RANGES[kind]
        like = sum(poisson(t, s) for t in range(lo, hi + 1))
        if like <= 0:
            continue
        for t in range(lo, hi + 1):
            dist[t] = dist.get(t, 0.0) + pw * poisson(t, s) / like
    return dist


def choose_k(ps, drift):
    s = sum(ps)
    dist = breakout_count_dist(drift, s)
    best_k = 0
    best_e = -1.0
    max_k = min(10, len(ps))
    for k in range(max_k + 1):
        num = 0.0
        for i in range(k):
            num += ps[i] * DISCOUNTS[i]
        e = 0.0
        for t, pt in dist.items():
            if t == 0:
                e += pt * (1.0 if k == 0 else 0.0)
            else:
                e += pt * num / D_CUM[max(k, min(t, 10))]
        if e > best_e:
            best_e = e
            best_k = k
    return best_k


def rank_snapshot(snapshot):
    games = snapshot.get("games") or []
    drift = platform_drift(games)
    scored = []
    for g in games:
        gid = g.get("id")
        if not isinstance(gid, str):
            continue
        try:
            visits = float(g.get("visits"))
        except (TypeError, ValueError):
            continue
        if visits >= 25000:
            continue
        f = game_features(g, drift)
        p, logmargin = breakout_prob(f, drift)
        scored.append((p, logmargin, gid))
    scored.sort(key=lambda item: (-item[0], -item[1], item[2]))
    ps = [item[0] for item in scored]
    k = choose_k(ps, drift)
    return [item[2] for item in scored[:k]]


def process_file(in_path, out_path):
    try:
        with open(in_path, "r", encoding="utf-8-sig") as fh:
            snapshot = json.load(fh)
        ranked = rank_snapshot(snapshot)
    except Exception:
        ranked = []
    out_dir = os.path.dirname(out_path)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as fh:
        fh.write(json.dumps({"ranked": ranked}) + "\n")
    try:
        os.chmod(out_path, 0o644)
    except OSError:
        pass


def main():
    if len(sys.argv) >= 3:
        process_file(sys.argv[1], sys.argv[2])
        return
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR") or "/input"
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR") or "/output"
    os.makedirs(out_dir, exist_ok=True)
    names = []
    if os.path.isdir(in_dir):
        names = sorted(name for name in os.listdir(in_dir) if name.endswith(".in"))
    for name in names:
        stem = name[:-3]
        process_file(os.path.join(in_dir, name), os.path.join(out_dir, stem + ".out"))


if __name__ == "__main__":
    main()
