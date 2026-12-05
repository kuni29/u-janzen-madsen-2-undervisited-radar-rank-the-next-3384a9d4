# Undervisited Radar — Roblox Breakout Forecaster

Predicts which undervisited Roblox games (under 25,000 visits) will pass
100,000 visits within the next 30 days, ranked likeliest first.

## How it works

For each eligible game the program fits a log-linear trend to its 14 daily
visit counts (level + growth slope) and adds shape features that separate
real growers from one-day spikes and fading launches (spike ratio,
recent-vs-early slope acceleration, residual scatter), plus staying-power
signals (favorites share, session length) and week-level context (how the
whole platform, established games included, is drifting).

Two models score each game — a ridge regression predicting log future
30-day visits (turned into a breakout probability) and a logistic
regression predicting the breakout probability directly — and games are
ranked by the average of the two models' ranks. Only games with average
probability ≥ 0.15 are picked (at most 10). When established games are
drifting down and no candidate looks strong, it outputs the empty list:
on a week where nothing breaks out that scores 1.0, while any pick
scores 0.

Both models were fitted on the competition's 12 public practice
snapshots and validated leave-one-snapshot-out (7.38/12 total checker
score; 9/12 cases pass the 0.4 bar).

## Running

```sh
python3.13 -P -s main.py
```

Reads the single `<id>.in` file from `/input`, writes `/output/<id>.out`
as `{"ranked": ["g123", ...]}`. Standard library only, deterministic,
well under the 2-second per-case cap.

## Bounty

Built for the make.fun bounty
[Undervisited Radar: Rank the Next Roblox Breakout](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4).
