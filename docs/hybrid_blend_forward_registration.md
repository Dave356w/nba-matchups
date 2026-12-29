# H7 and lock price blend: shadow forward record

**DRAFT, not registered.** Written 2026-12-29 for the owner's review. Saving
or merging this draft registers nothing. It takes effect only when the owner
approves it and a separate commit, before any code, removes this notice and fills
in the three blanks below.

- Registered: `____` (UTC time of approval)
- Native ledger at registration: commit `____`, rows, last five-hour lock
- **Start slate: `____`**, the first slate whose first lock window opens after
  the registration commit

Algorithm version: `blend_h7_40_v1`.

## Question

Does a fixed blend of H7's lock probability and the DraftKings lock price
predict winners better than the lock price alone? Shadow research only: no
model, lock, price, grade, rule, tracked record or page changes.

## Evidence before registration (none of it is forward evidence)

Log loss, blend at w = 0.40 minus the **closing** price, 95% intervals clustered
by slate date. Exploratory, on seasons already used many times:

| Sample | Games | Blend minus close |
|---|---:|---|
| 2024-25 (ESPN BET close) | 1,203 | -0.0002 [-0.0025, +0.0021] |
| 2025-26 (DraftKings close) | 1,209 | +0.0006 [-0.0018, +0.0029] |
| Both seasons | 2,412 | +0.0002 [-0.0015, +0.0018] |
| 2026-27 to 2026-12-28 | 465 | -0.0024 [-0.0078, +0.0030] |

- **At the close the blend has shown no gain.** The case for testing it at the
  lock is that the price is five hours younger there. That is a hope, not a
  finding: no historical lock prices exist.
- At the lock, the 43 graded H7 captures give -0.0063 [-0.0326, +0.0199]. They
  were seen before this draft and are excluded.
- Weights fitted with an intercept were 0.41 on 2024-25, and 0.32 on 2024-25
  and 2025-26 together.
- A model on all five forecasts (H7, H1, Composite, Sleeper, price) did not beat
  the close either. H1 is the average of two of the others, and the forecasts
  correlate at 0.92 to 0.98.

## Estimate (fixed)

    P_blend(home) = sigma( logit q_lock + 0.40 x (logit P_H7 - logit q_lock) )

- `P_H7`: `p_h7` in `data/hybrid_forward_<season>.csv` (version
  `hybrid_h7_h1_v1`).
- `q_lock`: `lock_q_home` in the same row, the no-vig DraftKings price at the
  five-hour lock.
- The weight is the existing `analysis.SHRINK_W`, set before this season for
  another purpose. It is used so that no weight is picked from the samples above
  and so this record compares directly with `blend_shrink40_v1`. The code pins
  0.40 itself, so a later change to `SHRINK_W` cannot move this record.
- No intercept, refit, stage weight or update during the record.

## Population (fixed)

- The hybrid record's population: captured native regular-season games with a
  valid five-hour lock and both DraftKings lock moneylines. Voided locks and
  neutral-site games are out. A game with no H7 capture is missed, not filled.
- Slates from the start slate on. **No backfill**: earlier captures never enter.
- Games 10+ decide. Games 1-9 are reported apart. Openers are out.
- 2026-27 and 2027-28 are shown apart. The decision reading pools their games
  10+; this is the explicit pooling amendment for this record only.
- Never pooled with the hybrid record, `blend_shrink40_v1` or any other record.

Every input is already saved write-once at the lock, so there is no new capture,
data file, ledger column or workflow. The later tip lock and the close never
replace a value.

## Scoring (fixed)

On identical games: log loss, Brier and winner accuracy for the blend, the lock
price, H7 and `blend_shrink40_v1`. Differences are paired, with intervals
clustered by slate date.

Also reported, deciding nothing:

- blend minus H7, and blend minus `blend_shrink40_v1` (is H7 a better partner for
  the price than Composite?);
- calibration slope of each;
- **price movement**: the slope of logit q_close - logit q_lock on
  logit P_H7 - logit q_lock, where above 0 means the market moves toward H7;
- the closing price, as context.

No ROI or paper bets: a betting test needs its own registration.

## Reading (fixed before any forward result)

One decision reading, after the 2027-28 regular season is graded, together with
the hybrid record's. Primary: **blend minus lock price**, log loss, games 10+,
95% interval.

- **Supports the blend** if the upper bound is below 0.
- **Contradicts it** if the lower bound is above 0.
- **Inconclusive** otherwise.

Interim figures are visible in the internal report and decide nothing. No weight
or term changes because of them; a change needs a new version and a new record.
This record runs beside two other shadow tests of the same idea (H7 and H1, and
the Composite blend), so a lone narrow pass should be read with that in mind.
Support would allow a proposal for adoption. It is not evidence of profit, which
would also have to cover the bookmaker's margin.

## What this can detect

About 1,800 games 10+ are expected over both seasons before misses. The
per-game spread of the difference was 0.041 to 0.059 against the close and
0.088 on the 43 lock games.

| Spread per game | 95% half-width at 1,850 games | Chance of support if the true gain is 0.002 | if 0.003 |
|---|---:|---:|---:|
| 0.05 | 0.0023 | 41% | 73% |
| 0.06 | 0.0027 | 30% | 58% |
| 0.07 | 0.0032 | 23% | 45% |

An inconclusive result is the most likely outcome, and would not show that the
blend fails.

## Implementation (after registration, in its own PR)

- `research/hybrid_blend_forward.py` reads the saved hybrid rows and the ledger's
  results, and writes `diagnostics/hybrid_blend_forward/RESULTS.md` and one
  block in `data/ledger_report.txt`. A failure never stops a build.
- Tests: the estimate matches the formula at 0.40; the start slate excludes every
  earlier capture; voided and neutral-site games are out; stages stay separate;
  no later price or forecast replaces a lock value.
- Internal only. The Hybrid test page keeps showing only its own record.

## Amendment to CLAUDE.md on approval

H7 reads Sleeper's projections, which CLAUDE.md limits to the DFS page and the
hybrid record. Approval adds one entry: this internal shadow record may read the
saved H7 probability. Sleeper still feeds no production forecast, tracked test,
public record or page.
