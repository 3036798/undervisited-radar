# Undervisited Radar

A forecaster that ranks the Roblox games under 25,000 visits most likely to
pass 100,000 visits within the next 30 days.

Approach: for each game it fits a log-linear trend to the 14 daily visit
counts, shrinks the slope by how much history backs it (a 2-day slope is
mostly noise, a 14-day slope is solid), projects the next 30 days with that
growth decaying, and scores the game with a logistic model fitted on the 12
public practice snapshots. The week's platform-wide drift sets how many
breakouts to expect, which decides how many picks to emit: fewer in quiet
weeks, up to 10 in viral weeks, and an empty list when the week looks like
a no-breakout week. One-day spikers are penalised via the last-day jump
against the fitted trend and the worst log residual.

Bounty: https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4

## Run locally

The grader mounts one case at `/input/<id>.in` and reads `/output/<id>.out`.
To try it on a practice case:

```sh
mkdir -p /input /output
cp <kit>/examples/input/p07.in /input/p07.in
python3 main.py
cat /output/p07.out
```

Python 3.13, standard library only. Deterministic: no randomness, no clock,
no network. Runs in ~0.1 s per case.
