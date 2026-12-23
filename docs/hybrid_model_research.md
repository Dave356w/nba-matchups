# Hybrid model research: Composite + Sleeper

Research only. Terms fixed before any candidate below was fitted or scored.
No production model, lock, rule, record or page changes.

## Question

Does a model that combines Composite's inputs (team strength, talent, NBA
injury report) with Sleeper's projected team points predict winners better
than either parent, and than the DraftKings close?

## Already known (disclosed)

- `diagnostics/sleeper_signal`: Sleeper's archived margin improved v6's log
  loss by about 0.013 on 2024-25 and 2025-26 and added nothing to the close.
- On 332 games of 2026-27 the two published models tied, and a 50/50 average
  of their probabilities scored best of the ones compared. So 2026-27 is a
  previously inspected season, not pristine evidence.

## Data

- Composite inputs: `model/avail_train.csv`, games 1+ of 2022-23 .. 2025-26,
  report at least 30 minutes before tip.
- Sleeper: the public archive for the same seasons. When each archived value
  was set is unknown, so it may hold later news than a live snapshot.
  2026-27 instead uses the last live snapshot saved before tip
  (`data/nba_sleeper.csv`, kind `pre`).
- Sleeper team points are scaled down to 240 minutes when above it. A game
  with either team outside 200-280 projected minutes is dropped for all arms.
- `s_adj`: Sleeper margin plus team offense/defense terms, ridge-fitted on
  strictly earlier dates of the season (25-day half-life; priors 20/20, 100
  global, 100 venue: the published Sleeper model's constants).
- `s_tal`: Sleeper projected minutes x last-season BPM value, home - away.

## Arms (least squares on margin; P = Phi(margin / residual sigma))

| Arm | Inputs |
|---|---|
| C0 | Composite's eight report-route inputs |
| S0 | Sleeper raw margin |
| S1 | `s_adj` |
| H1 | 50/50 mean of the C0 and S1 margins, sigma refitted |
| H2 | fitted stack of the C0 and S1 margins |
| H3 | Composite's eight + `s_adj` |
| H4 | Composite's team strength and rest (delta, b2b_net, d_phase, luck_def, ft_diff) + `s_adj`; Sleeper replaces talent and availability |
| H5 | Composite's strength and rest + `s_tal`; Sleeper supplies minutes only |
| H6 | delta + b2b_net + `s_adj` |
| H7 | Composite's eight + `s_adj` + `s_tal` |

## Selection

Rolling origin: test 2023-24, 2024-25 and 2025-26, each fitted on earlier
seasons only. Metric: log loss, games 1+, pooled over the three tests. The
pick is the hybrid with the fewest fitted coefficients whose paired
difference from the best hybrid is within one standard error.

## Confirmation

The pick alone, fitted on 2022-23 .. 2025-26, is scored once on 2026-27
games 1+. It **passes** if its log loss beats both C0 and S1 with 95%
intervals (clustered by date) below zero. The difference from the close is
reported and does not decide the pass. Other arms' 2026-27 scores are printed
for information and cannot replace the pick.

## Checks

- Timing: on 2026-27, archive against live snapshot, the same arms.
- Lead: the pick with inputs from five hours before tip.
