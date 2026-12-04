# Ember Roblox Radar

[![make.fun · u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![Rank](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/pranatakripto95/ember-roblox-radar/rank.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![Reward](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/pranatakripto95/ember-roblox-radar/reward.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)

A forecaster for the make.fun bounty **Undervisited Radar: Rank the Next Roblox Breakout**.
Given one snapshot of Roblox games, it ranks the under-visited games
(total visits under 25,000) most likely to pass 100,000 visits within the
next 30 days.

## How it works

`main.py` (Python 3.13, standard library only) reads one snapshot JSON from
`/input/<id>.in` and writes a ranked list of at most 10 game ids to
`/output/<id>.out`. It is deterministic and runs in well under the 2-second
cap per test.

The score for each eligible game combines:

- **Sustained growth** — the log-linear slope of its 14 daily visit counts,
  fitted robustly so a single spike day cannot fake a trend.
- **Current level** — recent daily visits (median of the last days), because
  a breakout needs roughly 100,000 − visits more visits in 30 days.
- **Spike penalty** — a game whose volume comes from one huge day that then
  fades is a trap; steady ramps outrank one-day spikes.
- **Staying power** — favorites share and session length, which the practice
  data shows separate growers that keep growing from ones that fade.
- **Week type** — the platform-wide drift (median growth across all games in
  the snapshot) tells a viral week from a quiet one, and scales how many
  games are picked. When the whole snapshot looks weak, it answers with an
  empty list instead of guessing.

## Practice results

Tuned and graded on the kit's 12 public practice snapshots with the kit's
own checker (pass bar 0.4, plus the ex1 example at bar 1.0):

| case | score | case | score | case | score |
|------|-------|------|-------|------|-------|
| ex1  | 1.00  | p05  | 0.49  | p09  | 0.85  |
| p01  | 0.30  | p06  | 0.26  | p10  | 1.00  |
| p02  | 0.23  | p07  | 0.63  | p11  | 1.00  |
| p03  | 0.77  | p08  | 0.87  | p12  | 1.00  |
| p04  | 0.45  |      |       |      |       |

10 of 13 pass. Leave-one-snapshot-out cross-validation of the same model
gives 9 of 12, so the model generalises rather than memorising the
practice set. The three misses (0.23–0.30) still clear the 0.2 bar used
for a third of the hidden tests; they are mostly games that start rising
only after the snapshot, which nothing in the data can show. Runtime is
~0.05 s per snapshot, far inside the 2 s cap.

## License

MIT — see `LICENSE`.
