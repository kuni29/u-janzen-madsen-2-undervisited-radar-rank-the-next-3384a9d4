# Undervisited Radar v2

Rank the eligible Roblox games (`visits < 25,000`) most likely to pass
100,000 visits within 30 days, likeliest first (at most 10 picks).

## Usage

```
python3 main.py <snapshot.in> <answer.out>
```

With no arguments it processes every `*.in` in `/input` to `/output`.
Pure Python standard library, deterministic, ~0.1 s per case.

## Method

Fitted only from the kit's 12 public practice snapshots (3 quiet, 3 normal,
3 viral, 3 empty weeks; breakouts and 30-day outcomes in `examples/reference/`).

**Features (per game).** Robust shape statistics of the 14 daily visit
counts, so one-day spikes cannot fool the level or the trend:

- recent level: median of the nonzero days in the last 7 days;
- trend: log-linear slope of the daily counts after winsorizing each day at
  3× the median nonzero day, shrunk toward 0 when few days are nonzero
  (a 3-day launch's slope is mostly noise);
- spike detector: max day / median of the last 7 nonzero days excluding the
  max (a ratio ≥ 4 never broke out in practice: 0/240);
- fade detector: last day / max day (a ratio < 0.6 almost never broke out);
- favorites share, session length, age (age ≥ 60 never broke out: 0/872),
  first-day visits for young games, and a capped 30-day projection from the
  robust level and damped slope.

**Two models, averaged.** (A) A ridge regression predicting log 30-day gain,
turned into P(breakout) with a normal tail above log(100,000 − visits).
(B) A logistic regression predicting P(breakout) directly. Games are ranked
by the mean of the two probabilities. Both models also see the week's
platform drift (established games' last-3 / first-3 visit ratio) and its
interactions with age and slope, so young launches are rated higher in viral
weeks and lower in quiet weeks.

**Pick count and empty-week gate.** The pick count is the rounded sum of the
probabilities (the estimated number of breakouts), capped by the estimated
week kind from the drift (quiet ≤ 4, normal ≤ 8, viral = 10), with at least
one pick when the top game looks real (top P ≥ 0.20). A conjunctive gate
outputs `[]` only when all three weak signals agree the week is empty:
drift < 0.84, median established slope < −0.016, and top P < 0.8.

## Validation (house checker, 2026-12-05)

| case | ex1 | p01 | p02 | p03 | p04 | p05 | p06 | p07 | p08 | p09 | p10 | p11 | p12 |
|------|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| v2   | 1.0 | 0.6131 | 0.6131 | 0.7654 | 0.7227 | 0.6367 | 0.5667 | 0.7066 | 0.9364 | 0.8522 | 1.0 | 1.0 | 1.0 |
| v1   | 1.0 | 0.3869 | 0.1681 | 0.7654 | 0.5407 | 0.6367 | 0.3128 | 0.6371 | 0.6618 | 0.8604 | 1.0 | 1.0 | 1.0 |

- Practice total (p01–p12): **9.4129 / 12** (v1: 7.97). All 13 pass their bars.
- Leave-one-snapshot-out total: **9.2190 / 12** (v1 LOSO: 7.82).
- The three weak cases all improve (p01 0.39→0.61, p02 0.17→0.61,
  p06 0.31→0.57). One case is 0.008 below v1: p09 0.8522 vs 0.8604.
- The gate fires on all 3 empty weeks and never on the 9 breakout weeks
  (drift: empty ≤ 0.792 vs breakout ≥ 0.888; median slope: empty ≤ −0.0218
  vs breakout ≥ −0.0118).
- Byte-identical re-runs on all 13 cases; 64–106 ms per case (cap 2 s).
