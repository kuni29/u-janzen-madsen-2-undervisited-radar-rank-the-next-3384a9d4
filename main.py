"""Undervisited Radar v2 — rank the next Roblox breakout.

Method (fitted ONLY from the kit's 12 public practice snapshots):
per eligible game (visits < 25,000) we compute robust shape features from its
14 daily visit counts — a median-based recent level, a winsorized log-linear
slope (shrunk toward 0 when few days are nonzero, so young launches are not
judged on 3 noisy days), a spike detector (max day vs. median of the last 7
days excluding the max) and a fade detector (last day / max day) — plus
favorites share, session length, age, and a capped 30-day projection.
Two models score each game:
  (A) ridge regression predicting log 30-day gain; P(breakout) is the normal
      tail above log(100,000 - visits);
  (B) logistic regression predicting P(breakout) directly.
Games are ranked by the average of the two probabilities. The pick count is
the rounded sum of the probabilities (the estimated number of breakouts),
capped by the estimated week kind from the platform drift of established
games (quiet -> at most 4, normal -> at most 8, viral -> 10), with at least
one pick when the top game looks real. A conjunctive empty-week gate outputs
[] when the platform drifts down, established games' median slope is
negative, and no game looks strong. Pure stdlib, deterministic, no network.
"""
import json
import math
import os
import sys

# --- fitted parameters (12 practice snapshots; see README for the fit) ---
# feature order
FEATS = ["log_level", "slope", "slope_hi", "fav", "sess", "log_age", "age60",
         "young", "nz_frac", "log_proj", "reach", "log_first", "log_spike2",
         "spike_bad", "log_lastmax", "slope_x_level", "fav_x_slope", "drift",
         "drift_x_young", "drift_x_slope", "young_level", "young_fav",
         "fav_hi", "fav_lo", "low_fav", "high_fav"]
RIDGE_W = [0.7292746447787707, 0.21831875013213684, -0.011584864390400044,
           0.027662980689246303, 0.0768139766824556, -0.1672264196667806,
           0.0001863795413282829, 0.09596332170644127, 0.1117843596484658,
           -0.11862723034349121, 0.8224808124223307, -0.1389956657677463,
           0.2031757982348783, -0.19420948454049974, 0.37526267751249187,
           0.22358191428813143, 0.04808717439577408, 0.0556475607407974,
           0.0869361282041588, 0.10489847645761124, -0.2053538761216687,
           0.1723062949909792, 0.0034571747933510263, -0.09095781995623375,
           0.0052618156123502595, -0.029176052771647962]
RIDGE_B = 8.008203278504409
SIGMA = 0.626423961160873
LOGIT_W = [0.26303167638276603, -0.18866601577669603, 0.2722969389223378,
           0.1602727927888853, 0.34987992206719354, -0.0912120622178888,
           -0.27931494260762507, -0.06796078665729394, -0.06575330968484255,
           0.6672700841207845, 0.2574963239644254, -0.28835627100223254,
           -0.06559131825305656, -0.3979867440186571, 0.5664759356152569,
           0.6606659528794058, -0.20323470053840734, 0.3964228680619166,
           0.2664092615575478, -0.1317822616033301, -0.002510399537860585,
           0.2839922637223669, 0.14783232643462274, -0.32613854284849275,
           -0.02905316877332689, 0.012349936343634748]
LOGIT_B = -5.243929453136109
MEANS = [4.647747949940239, 0.010247569120531751, 0.004188091396163827,
         0.05246721000601697, 1.341058064516129, 3.5727746340272715,
         0.3750537634408602, 0.14365591397849461, 0.8522580645161291,
         -2.0546006699734414, -3.39835807103682, 1.5380391147627537,
         0.6601683741916514, 0.1032258064516129, -0.49220118828619114,
         0.055249585345204806, 0.0014176855357934004, 0.006491150410021109,
         -0.0012849452732113526, 0.0047488591498356806, 0.8402882441855388,
         0.0075303363881024585, 0.03225806451612903, 0.028817204301075268,
         0.2567741935483871, 0.3466666666666667]
SDS = [1.4910999587763283, 0.062413053085080904, 0.016696769438851632,
       0.029846974926636682, 0.6651694576430882, 1.581743115502804,
       0.4841367967524339, 0.3507404914712557, 0.2876971381497694,
       0.9710352753650732, 1.52081864701728, 2.6227668534452038,
       0.6885333649561682, 0.3042535773561702, 0.6328722361896608,
       0.3314721713848905, 0.0028197171965934063, 0.2124031213591199,
       0.07781910166883037, 0.014834786643629649, 2.0888861117738062,
       0.021821008098649397, 0.17668469596940845, 0.16729247752766818,
       0.43685375937029836, 0.4759084879353266]
LOG100K = math.log(100000.0)


def clip(x, lo, hi):
    return lo if x < lo else hi if x > hi else x


def med(xs):
    xs = sorted(xs)
    n = len(xs)
    if n == 0:
        return 0.0
    return xs[n // 2] if n % 2 else 0.5 * (xs[n // 2 - 1] + xs[n // 2])


def log_slope(d):
    ys = [math.log(v + 1) for v in d]
    n = len(d)
    mx = (n - 1) / 2.0
    my = sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in range(n))
    sxy = sum((x - mx) * (y - my) for x, y in enumerate(ys))
    return sxy / sxx if sxx else 0.0


def week_context(games):
    """Platform drift + median established slope (established = visits >= 25k)."""
    estab = [g for g in games if g["visits"] >= 25000]
    ratios = []
    slopes = []
    for g in estab:
        d = g["daily_visits"]
        first3 = sum(d[:3]) / 3.0
        last3 = sum(d[-3:]) / 3.0
        if first3 > 0:
            ratios.append(last3 / first3)
        slopes.append(log_slope(d))
    drift_gate = med(ratios) if ratios else 1.0
    med_slope = med(slopes) if slopes else 0.0
    # feature drift: upper median of the same ratios
    drift_feat = sorted(ratios)[len(ratios) // 2] if ratios else 1.0
    return drift_gate, med_slope, drift_feat


def game_features(g, drift_feat):
    d = g["daily_visits"]
    visits = g["visits"]
    age = g["days_since_release"]
    nz_idx = [i for i, v in enumerate(d) if v > 0]
    n = len(nz_idx)
    tot = sum(d)
    mean_nz = tot / n if n else 0.0
    nzvals = [d[i] for i in nz_idx]
    med_nz = med(nzvals)
    # winsorized log-linear slope (caps 1-2 day spikes before fitting)
    cap = 3.0 * med_nz if med_nz > 0 else 0.0
    dw = [min(v, cap) if cap > 0 else v for v in d]
    widx = [i for i, v in enumerate(dw) if v > 0]
    slope = 0.0
    if len(widx) >= 2:
        xs = widx
        ys = [math.log(dw[i] + 1) for i in widx]
        mx = sum(xs) / len(xs)
        my = sum(ys) / len(ys)
        sxx = sum((x - mx) ** 2 for x in xs)
        sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
        slope = sxy / sxx if sxx else 0.0
    first_nz = d[nz_idx[0]] if n else 0
    mx_day = max(d) if d else 0
    fav = g["favorites"] / visits if visits else 0.0
    # robust recent level: median of nonzero days in the last 7 days
    last7nz = [v for v in d[-7:] if v > 0]
    level = med(last7nz) if last7nz else 0.0
    # spike detector: max day vs median of last-7 nonzero days excluding the max
    spike2 = 1.0
    if last7nz and len(last7nz) >= 2:
        excl = sorted(last7nz)[:-1]
        m_ex = med(excl)
        spike2 = mx_day / m_ex if m_ex > 0 else 0.0
    spike2 = min(spike2, 60.0)
    last_over_max = (d[-1] / mx_day) if mx_day > 0 else 1.0

    lvl = level if level > 0 else mean_nz
    # slope reliability: few nonzero days -> fitted slope is mostly noise
    rel = min(1.0, max(0.0, (n - 2) / 10.0))
    slope_e = slope * rel
    # capped 30-day projection from the robust level and damped slope
    b = clip(slope_e, -0.1, 0.15) * 0.85
    base = max(lvl, 1.0)
    fut = 0.0
    for t in range(1, 31):
        fut += base * math.exp(b * t)
    proj = visits + fut
    need_day = (100000 - visits) / 30.0
    dc = drift_feat - 1.0
    young = 1.0 if age <= 5 else 0.0
    log_level = math.log(lvl + 1)
    fav_c = clip(fav, 0.0, 0.25)
    s = clip(slope_e, -0.2, 0.35)
    f = [0.0] * 26
    f[0] = log_level
    f[1] = s
    f[2] = max(0.0, slope_e - 0.10)
    f[3] = fav_c
    f[4] = clip(g["avg_session_min"], 0.0, 25.0) / 10.0
    f[5] = math.log(age)
    f[6] = 1.0 if age >= 60 else 0.0
    f[7] = young
    f[8] = n / 14.0
    f[9] = clip(math.log(proj + 1) - LOG100K, -3.0, 1.5)
    f[10] = math.log((lvl + 1) / (need_day + 1))
    f[11] = math.log(first_nz + 1) if age <= 14 else 0.0
    f[12] = clip(math.log(spike2), 0.0, 4.0)
    f[13] = 1.0 if spike2 >= 4.0 else 0.0
    f[14] = clip(math.log(max(last_over_max, 0.02)), -4.0, 0.0) * rel
    f[15] = s * log_level
    f[16] = fav_c * max(0.0, s)
    f[17] = dc
    f[18] = dc * young
    f[19] = dc * s
    f[20] = log_level * young
    f[21] = fav_c * young
    f[22] = 1.0 if slope_e > 0.10 and fav_c >= 0.06 else 0.0
    f[23] = 1.0 if slope_e > 0.10 and fav_c < 0.03 else 0.0
    f[24] = 1.0 if fav_c < 0.03 else 0.0
    f[25] = 1.0 if fav_c >= 0.06 else 0.0
    return f


def predict(g, drift_feat):
    f = game_features(g, drift_feat)
    xs = [(f[j] - MEANS[j]) / SDS[j] for j in range(26)]
    mu = RIDGE_B + sum(w * x for w, x in zip(RIDGE_W, xs))
    need = math.log(max(1.0, 100000 - g["visits"]))
    z = clip((mu - need) / SIGMA, -6.0, 6.0)
    pa = 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))
    zl = LOGIT_B + sum(w * x for w, x in zip(LOGIT_W, xs))
    pb = 1.0 / (1.0 + math.exp(-clip(zl, -30.0, 30.0)))
    return (pa + pb) / 2.0


def rank_snapshot(snap):
    games = snap["games"]
    drift_gate, med_slope, drift_feat = week_context(games)
    scored = []
    for g in games:
        if g["visits"] >= 25000:
            continue
        scored.append((predict(g, drift_feat), g["id"]))
    scored.sort(key=lambda t: (-t[0], t[1]))
    if not scored:
        return []
    top = scored[0][0]
    # conjunctive empty-week gate: all three weak signals must agree
    if drift_gate < 0.84 and med_slope < -0.016 and top < 0.8:
        return []
    total = sum(p for p, _ in scored)
    if drift_gate >= 1.2:
        n = 10
    else:
        cap = 4 if drift_gate < 0.95 else 8
        n = int(round(total))
        n = max(0, min(cap, n))
        if n == 0 and top >= 0.20:
            n = 1
    return [gid for _, gid in scored[:n]]


def run(in_path, out_path):
    with open(in_path, "r", encoding="utf-8") as fh:
        snap = json.load(fh)
    ranked = rank_snapshot(snap)
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump({"ranked": ranked}, fh)
        fh.write("\n")


def main(argv):
    if len(argv) >= 3:
        run(argv[1], argv[2])
        return
    in_dir = "/input"
    out_dir = "/output"
    os.makedirs(out_dir, exist_ok=True)
    for name in sorted(os.listdir(in_dir)):
        if name.endswith(".in"):
            run(os.path.join(in_dir, name),
                os.path.join(out_dir, name[:-3] + ".out"))


if __name__ == "__main__":
    main(sys.argv)
