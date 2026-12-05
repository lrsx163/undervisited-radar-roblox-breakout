#!/usr/bin/env python3
"""Undervisited Radar: rank small Roblox games by their chance of passing
100,000 total visits within 30 days of a snapshot.

Method
------
For every eligible game (visits < 25,000) we build ~85 features from its
14-day visit history: a spike-capped sustainable base level, Theil-Sen
log-growth slopes over several windows shrunk toward the platform drift,
shape terms (acceleration, consistency, up-day fraction, fade/spike flags),
staying power from the favorites rate and session length, and damped-growth
projections of the next 30 days under two horizons tied to staying power.

A ridge regression fitted on the twelve public practice snapshots predicts
log(future30 / (30 * base)); the prediction is recalibrated and turned into
a breakout probability through a normal CDF on the log margin over the
visits still needed. The platform drift (median slope of established
games) plus a Poisson term on the summed probabilities give a posterior
over the four kinds of week (none / quiet / normal / viral) and hence a
distribution over the number of breakouts. Games are ranked by breakout
probability and the list length is chosen to maximize the expected
normalized-DCG score under that distribution.

Everything is deterministic: fixed weights, stable tie-breaking
(probability desc, margin desc, id asc), standard library only.
"""

import json
import math
import os
import statistics as st
import sys

# --------------------------------------------------------------------------
# Fitted constants (ridge weights from the 12 practice snapshots, LOSO-tuned)
# --------------------------------------------------------------------------
W = [
    -0.331701, -0.119558, -0.142970, -0.013621, 0.015024, -0.408144,
    -0.270472, -0.122350, -0.070887, -0.159504, 0.170477, -0.050587,
    0.105771, 0.180280, 0.012668, 0.089017, 0.136542, 0.030930,
    0.010660, 0.077954, 0.003016, 0.294343, -0.058261, 0.159694,
    0.206641, 0.186485, 0.338062, 0.238601, -0.390499, -0.058191,
    0.406533, -0.163768, -0.027291, 0.044116, -0.026723, 0.090687,
    -0.025991, 0.067084, -0.090620, 0.000000, 0.316038, -0.057274,
    -0.096389, 0.008962, 0.003235, 0.029356, 0.006673, -0.008784,
    0.005279, 0.075745, -0.031800, 0.074508, 0.157431, 0.068794,
    -0.023412, -0.013786, 0.060722, 0.065865, -0.005143, 0.137672,
    -0.423168, -0.339721, 0.124743, -0.235226, 0.123375, 0.039530,
    0.019966, 0.016493, -0.060428, 0.158954, -0.164886, 0.039947,
    0.245456, 0.428161, 0.166778, -0.099676, -0.002344, -0.050061,
    -0.097123, -0.002048, 0.328111, -0.038776, 0.016828, 0.044204,
    -0.025835,
]
RECAL_A = 1.6        # recalibration scale on the ridge prediction
RECAL_B = 0.05       # recalibration offset
GAMMA = 0.2          # extra drift offset (times drift*10)
C_OFF = 0.1          # log-margin offset in the probability CDF
SIG_A, SIG_B, SIG_C = 0.5, 0.4, 0.3

KINDS = ("none", "quiet", "normal", "viral")
CENTERS = {"none": -0.0243, "quiet": -0.0073, "normal": 0.0018, "viral": 0.0259}
PRIOR = {"none": 2 / 17, "quiet": 6 / 17, "normal": 3 / 17, "viral": 6 / 17}
RANGES = {"none": (0, 0), "quiet": (2, 4), "normal": (4, 8), "viral": (11, 18)}
SD_KIND = 0.005

DISC = [1.0 / math.log2(i + 2) for i in range(10)]


def disc_sum(m):
    return sum(DISC[:m])


def phi(x):
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def med(vals):
    return st.median(vals) if vals else 0.0


def mean(vals):
    return sum(vals) / len(vals) if vals else 0.0


def ts_slope(vals):
    """Theil-Sen slope of log(vals) against the day index."""
    pts = [(i, math.log(max(v, 0.5))) for i, v in enumerate(vals)]
    if len(pts) < 2:
        return 0.0
    slopes = []
    for i in range(len(pts)):
        for j in range(i + 1, len(pts)):
            slopes.append((pts[j][1] - pts[i][1]) / (pts[j][0] - pts[i][0]))
    return st.median(slopes)


def post_release(game):
    daily = []
    for x in game.get("daily_visits") or []:
        try:
            daily.append(float(x))
        except (TypeError, ValueError):
            daily.append(0.0)
    n = len(daily)
    try:
        dsr = int(game.get("days_since_release", n))
    except (TypeError, ValueError):
        dsr = n
    if 0 < dsr < n:
        return daily[n - dsr:]
    return daily


def snapshot_drift(games):
    """Median log-slope of established games, with a standard error."""
    slopes = []
    for g in games:
        try:
            if float(g.get("visits", 0)) >= 25000:
                slopes.append(ts_slope(post_release(g)))
        except (TypeError, ValueError):
            continue
    if not slopes:
        return 0.0, 0.05
    drift = st.median(slopes)
    mad = st.median([abs(s - drift) for s in slopes]) * 1.4826
    se = 1.2533 * max(mad, 0.005) / math.sqrt(len(slopes))
    return drift, se


def analyze(game, drift):
    """Feature vector and summary quantities for one eligible game."""
    d = post_release(game)
    m = len(d)
    if m == 0:
        d = [0.0]
        m = 1
    v0 = float(game["visits"])
    try:
        fav = float(game.get("favorites", 0)) / max(v0, 1.0)
    except (TypeError, ValueError):
        fav = 0.0
    try:
        sess = float(game.get("avg_session_min", 0.0))
    except (TypeError, ValueError):
        sess = 0.0
    try:
        age = float(game.get("days_since_release", m))
    except (TypeError, ValueError):
        age = float(m)

    # --- spike detection: a >3.3x jump in the last 4 days that then stalls
    spike = 0.0
    spike_ratio = 1.0
    pre_level = None
    if m >= 3:
        best = None
        for j in range(1, m):
            if j < m - 4:
                continue
            before = d[max(0, j - 3):j]
            lvl = med(before) if before else d[j - 1]
            if lvl <= 0:
                continue
            ratio = d[j] / lvl
            if best is None or ratio > best[0]:
                best = (ratio, j, lvl)
        if best and best[0] > 3.3:
            ratio, j, lvl = best
            post_slope = ts_slope(d[j:]) if m - j >= 2 else 0.0
            if post_slope < 0.10:
                spike = 1.0
                spike_ratio = ratio
                pre_level = lvl

    # --- sustainable base: recent 3-day level, capped at the pre-spike level
    if spike and pre_level is not None:
        base = max(pre_level, 1.0)
    else:
        base = mean(d[-3:])
        if m >= 4:
            prior = med(d[-4:-1])
            if prior > 0 and d[-1] > 3.3 * prior:
                base = mean(d[-3:-1])
                spike = 1.0
                spike_ratio = d[-1] / prior
    base = max(base, 0.5)

    # --- growth estimates
    g_all = ts_slope(d)
    g7 = ts_slope(d[-7:]) if m >= 2 else 0.0
    g4 = ts_slope(d[-4:]) if m >= 2 else 0.0
    half = m // 2
    g_first = ts_slope(d[:half]) if half >= 2 else g_all
    g_second = ts_slope(d[half:]) if m - half >= 2 else g_all
    ratios = [math.log(max(d[i], 0.5) / max(d[i - 1], 0.5)) for i in range(1, m)]
    med_ratio = med(ratios)
    up_frac = (sum(1 for r in ratios if r > 0) / len(ratios)) if ratios else 0.0
    last_step = max(-1.0, min(1.0, ratios[-1])) if ratios else 0.0
    logs = [math.log(max(v, 0.5)) for v in d]
    if m >= 3:
        b0 = med([logs[i] - g_all * i for i in range(m)])
        noise = med([abs(logs[i] - (b0 + g_all * i)) for i in range(m)]) * 1.4826
    else:
        noise = 0.3
    peak = max(d)
    peak_pos = d.index(peak)
    fade = 1.0 if (m >= 4 and peak_pos <= m - 3 and d[-1] < 0.6 * peak) else 0.0
    peak_ratio = (d[-1] / peak) if peak > 0 else 1.0

    g_raw = 0.5 * g_all + 0.5 * g7 if m >= 7 else g_all
    shrink = m / (m + 5.0)
    g = drift + shrink * (g_raw - drift)
    if spike or fade:
        g = min(g, 0.0)
    g = max(-0.35, min(0.45, g))

    # --- staying power
    fav_t = fav / (fav + 0.05)
    sess_t = sess / (sess + 10.0)
    stay = 0.55 * fav_t + 0.45 * sess_t

    need = 100000.0 - v0
    log_r0 = math.log(max(30.0 * base / max(need, 1.0), 1e-4))

    def proj_log_mult(gg, horizon):
        s = 0.0
        for t in range(1, 31):
            s += math.exp(gg * min(t, horizon))
        return math.log(s / 30.0)

    pm1 = proj_log_mult(g, 5 + 16 * stay)
    pm2 = proj_log_mult(g, 8 + 22 * stay)
    pm_drift = proj_log_mult(drift, 30.0)

    last1 = d[-1]
    last3m = mean(d[-3:])
    last7m = mean(d[-7:])
    zero_frac = sum(1 for v in d if v <= 0) / m
    lb = math.log(base)
    logm1 = log_r0 + pm1
    logm2 = log_r0 + pm2
    flat = 1.0 if (g < 0.03 and not spike and not fade) else 0.0
    m2r = 0.0
    if m == 2:
        m2r = max(-1.0, min(1.0, math.log(max(d[1], 0.5) / max(d[0], 0.5))))
    g3 = ts_slope(d[-3:]) if m >= 3 else g_all
    endpt = (math.log(max(last3m, 0.5) / max(mean(d[:3]), 0.5)) / max(m - 3, 1)
             if m >= 4 else g_all)
    days_above = sum(1 for v in d if v > 0.8 * base) / m
    l3_cv = st.pstdev([math.log(max(v, 0.5)) for v in d[-3:]]) if m >= 2 else 0.0
    new = 1.0 if m <= 4 else 0.0
    mle2 = 1.0 if m <= 2 else 0.0
    day1 = 1.0 if m == 1 else 0.0

    feats = [
        1.0, log_r0, lb, g, g_all, g7, g4,
        g_second - g_first, min(g_first, g_second), med_ratio, up_frac,
        last_step, pm1, pm2, pm1 - pm_drift, stay, fav_t, sess_t, fav,
        math.log1p(sess), g * stay, g * lb, stay * log_r0, pm1 * stay,
        m / 14.0, math.log1p(m), new, day1, 1.0 if m == 2 else 0.0,
        new * lb, new * stay, new * g, math.log1p(age), v0 / 25000.0,
        spike, math.log(min(spike_ratio, 50.0)), fade, peak_ratio, noise,
        zero_frac, math.log(max(last1, 0.5) / base),
        math.log(max(last3m, 0.5) / max(last7m, 0.5)),
        math.log(max(peak, 0.5) / base), drift, drift * g, drift * new,
        g * g, max(g - 0.15, 0.0), max(0.05 - g, 0.0), stay * stay,
        log_r0 * log_r0, pm2 - pm1, shrink * g_all,
        1.0 if m >= 14 else 0.0, math.log(max(need, 1.0) / 100000.0),
        logm1, logm2, max(logm2, 0.0), min(logm2, 0.0), g4 - g7,
        g7 - g_all, m2r, mle2 * stay, mle2 * max(lb - 7.2, 0.0),
        mle2 * stay * lb, flat * stay, flat * stay * lb,
        flat * stay * drift * 40.0, g3, endpt, min(g7, g_second),
        stay * g_all, stay * pm2, drift * pm1 * 10.0, drift * stay * 10.0,
        drift * log_r0 * 10.0, noise * g, days_above, l3_cv,
        max(g - 0.08, 0.0) * lb, day1 * stay * stay,
        day1 * max(lb - 7.2, 0.0), g * shrink * stay,
        math.log(max(last3m, 0.5) /
                 max(mean(d[-7:-3]) if m >= 7 else last3m, 0.5)),
        up_frac * g,
    ]
    return feats, base, g, m, need


def breakout_prob(feats, base, g, m, need, drift):
    yh = sum(w * f for w, f in zip(W, feats))
    yh = RECAL_A * yh + RECAL_B + GAMMA * drift * 10.0
    fut_hat = 30.0 * base * math.exp(max(-4.5, min(4.5, yh)))
    margin = fut_hat / max(need, 1.0)
    sigma = SIG_A + SIG_B / math.sqrt(max(m, 1)) + SIG_C * abs(g)
    p = phi((math.log(max(margin, 1e-9)) - C_OFF) / sigma)
    return p, margin


def pois_pmf(k, lam):
    if lam <= 0:
        return 1.0 if k == 0 else 0.0
    return math.exp(-lam + k * math.log(lam) - math.lgamma(k + 1))


def breakout_count_dist(drift, se, lam_p):
    """Posterior over week kinds -> distribution of the breakout count T."""
    post = {}
    for kind in KINDS:
        sd = math.sqrt(SD_KIND * SD_KIND + se * se)
        like_d = math.exp(-0.5 * ((drift - CENTERS[kind]) / sd) ** 2)
        lo, hi = RANGES[kind]
        like_t = pois_pmf(0, lam_p) if kind == "none" else sum(
            pois_pmf(t, lam_p) for t in range(lo, hi + 1))
        post[kind] = PRIOR[kind] * like_d * max(like_t, 1e-12)
    tot = sum(post.values())
    post = {k: v / tot for k, v in post.items()}
    T = [0.0] * 31
    for kind in KINDS:
        lo, hi = RANGES[kind]
        if kind == "none":
            T[0] += post[kind]
        else:
            wsum = sum(pois_pmf(t, lam_p) for t in range(lo, hi + 1))
            for t in range(lo, hi + 1):
                T[t] += post[kind] * (pois_pmf(t, lam_p) / wsum
                                       if wsum > 0 else 1.0 / (hi - lo + 1))
    return T


def choose_k(ps, T):
    """List length maximizing the expected normalized-DCG score."""
    S = [0.0]
    for i, p in enumerate(ps[:10]):
        S.append(S[-1] + p * DISC[i])
    best_k, best_e = 0, -1.0
    for k in range(0, min(10, len(ps)) + 1):
        e = 0.0
        for t in range(31):
            if T[t] <= 0:
                continue
            if t == 0:
                e += T[t] * (1.0 if k == 0 else 0.0)
            else:
                e += T[t] * S[k] / disc_sum(max(k, min(t, 10)))
        if e > best_e + 1e-12:
            best_e, best_k = e, k
    return best_k


def rank_snapshot(snapshot):
    games = snapshot.get("games") or []
    drift, se = snapshot_drift(games)
    scored = []
    for game in games:
        try:
            gid = game.get("id")
            visits = float(game.get("visits"))
        except (TypeError, ValueError, AttributeError):
            continue
        if not isinstance(gid, str) or not (visits < 25000):
            continue
        try:
            feats, base, g, m, need = analyze(game, drift)
            p, margin = breakout_prob(feats, base, g, m, need, drift)
        except Exception:
            continue
        scored.append((p, margin, gid))
    scored.sort(key=lambda z: (-z[0], -z[1], z[2]))
    # Defensive: an id must never appear twice in the answer.
    seen = set()
    unique = []
    for s in scored:
        if s[2] not in seen:
            seen.add(s[2])
            unique.append(s)
    scored = unique
    ps = [s[0] for s in scored]
    T = breakout_count_dist(drift, se, sum(ps))
    k = choose_k(ps, T)
    return [s[2] for s in scored[:k]]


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
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR") or "/input"
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR") or "/output"
    if os.path.isdir(in_dir):
        os.makedirs(out_dir, exist_ok=True)
        for name in sorted(os.listdir(in_dir)):
            if name.endswith(".in"):
                stem = name[:-3]
                try:
                    process_file(os.path.join(in_dir, name),
                                 os.path.join(out_dir, stem + ".out"))
                except Exception:
                    # Never leave a case without an answer file.
                    try:
                        fallback = os.path.join(out_dir, stem + ".out")
                        with open(fallback, "w", encoding="utf-8") as fh:
                            fh.write('{"ranked": []}\n')
                        os.chmod(fallback, 0o644)
                    except Exception:
                        pass
        return 0
    if len(argv) >= 3:
        process_file(argv[1], argv[2])
        return 0
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
