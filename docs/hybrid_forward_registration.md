# Hybrid shadow forward record (H7 and H1)

Registered 2026-12-23T00:45:55Z on the owner's approval (as written, including the
two-season pooling and the Sleeper exception), committed before any capture
code. The native ledger at `cc99453` has 438 rows, the last five-hour lock at
2026-12-22T22:32:42Z, and no hybrid value anywhere.
Algorithm version: `hybrid_h7_h1_v1`.

## Question

Does combining Composite's inputs with Sleeper's projections predict winners
better than Composite alone, using only what is known at the five-hour lock?
Shadow research only: no model, lock, price, grade, rule, record, card or
public page changes.

## Evidence before registration (none of it is forward evidence)

From `diagnostics/hybrid_model/RESULTS.txt`; log loss, 95% intervals:

- Walk-forward, 2023-24 .. 2025-26, 3,609 games. H7 minus Composite -0.0072
  [-0.0103, -0.0041]; H1 minus Composite -0.0047 [-0.0076, -0.0018].
- 2026-27 confirmation, 418 games: H7 **failed** its fixed rule (beat both
  parents at 95%). Minus Composite -0.0122 [-0.0280, +0.0036]; minus Sleeper
  -0.0051 [-0.0145, +0.0043].
- H7 did not beat the DraftKings close in either sample.
- H1 was not the pick of that research. It is registered beside H7 because
  it is simpler and its difference from Composite varies less per game.

## Estimates (fixed)

All terms are home minus away. Constants were fitted on 2022-23 .. 2025-26
(4,802 games) and are never refitted during the record.

| Term | C0 | S1 | H7 |
|---|---:|---:|---:|
| constant | 2.057086 | 0.452364 | 0.850051 |
| delta | 0.141060 | | -0.021804 |
| b2b_net | 2.211550 | | 1.399681 |
| av_min | 1.037377 | | 0.833858 |
| av_bpm | 0.303507 | | 0.011821 |
| d_phase | 0.167362 | | 0.083622 |
| luck_def | 0.109585 | | 0.105874 |
| talent_diff | 0.305242 | | 0.026182 |
| ft_diff | 0.148855 | | 0.056043 |
| s_adj | | 1.070473 | 0.757370 |
| s_tal | | | 0.281019 |
| sigma | 13.620581 | 13.604425 | 13.464044 |

- **H7**: P(home) = Phi(margin / sigma) from the H7 column.
- **H1**: P(home) = Phi(((C0 margin + S1 margin) / 2) / 13.518555).
- C0 and S1 are recorded as the fixed parents.

## Inputs (fixed)

- **Composite's eight**: the report-route inputs computed by the build that
  takes the lock, from game logs strictly before the slate and the NBA report
  at the lock, with v11's Questionable weighting (the inp2 inputs).
  Rating weights and play rates stay at their present values even if
  production refits them: `model/weights.json` SHA-256
  `8d7022b58d9a651c98616c9dcde6b28ec56464ba8c36f5111b2d5e1ce5eed5a1`;
  `q_rates` (JSON, sorted keys) SHA-256
  `691cee2057205ec4752efc8421aa2e597fed12155dff1041a50792a66cf63a4c`.
  Player values follow the existing rule with each season's own prior-season BPM.
- **Sleeper**: player projections fetched by that same build. Team points and
  `s_tal` are scaled down to 240 minutes when a team is above it, never up.
- **s_adj**: raw Sleeper margin plus the walk-forward team terms of
  `research/hybrid_model.py` (`adjusted`): ridge on the margin residual,
  home term 200, each team 20, 25-day half-life. History is the season's
  finished games on strictly earlier slates, each at its last pregame Sleeper
  snapshot (`data/nba_sleeper.csv`, kind `pre`).
- **s_tal**: Sleeper minutes / 48 x prior-season value above replacement
  (`player_worth`), summed by team.

No price enters any estimate.

## Capture (fixed)

- Saved once, in the build that takes a game's five-hour lock (`lock_*`,
  the first valid snapshot within five hours of tip), and before tip. The later
  tip lock never replaces it.
- Each row holds the ten inputs, the four margins and probabilities, lock and
  fetch times, the lock P, prices, tag and code revision, and a hash of the
  saved Sleeper player rows. Those rows are saved beside it so every value can
  be recomputed.
- If any input is missing, Sleeper fails, a team is outside 200-280 projected
  minutes, or the game takes the base route, no row is saved. The game counts
  as missed with its reason. No retry after the lock and **no backfill**.

## Population (fixed)

- Native regular-season games with a valid five-hour lock, both DraftKings
  lock moneylines and a capture. Voided locks and neutral-site games are out.
- Starts with the first slate after the capture code merges. That PR writes
  the date here before any game of that slate locks.
  **Start slate: 2026-12-23** (its first lock window opens at 19:00Z that day).
  If the code merges after that, this date moves to the next slate first.
- **Games 10+** (both teams) decide the reading. Games 1-9 are captured and
  reported separately. Openers are out.
- 2026-27 and 2027-28 are shown separately; the decision reading pools their
  games 10+. This is the explicit pooling amendment for this record only.
- Never pooled with the research above or any other record.

## Scoring (fixed)

On identical games: log loss, Brier, margin error and winner accuracy for H7,
H1, C0, S1, the live lock P and the no-vig lock price. The closing price is
context only. Differences are paired, with intervals clustered by slate date.

Flat 1 unit at the lock moneyline on each arm's predicted winner (home at
exactly 50%) is reported with its no-vig null and the same-game favourite.
It is descriptive and decides nothing.

## Reading (fixed before any forward result)

One decision reading, after the 2027-28 regular season is graded. Two
co-primary comparisons, each with a 97.5% interval so that the pair keeps a
5% error rate: **H7 minus C0** and **H1 minus C0**, log loss, games 10+.

- **Supports the arm** if its upper bound is below 0.
- **Contradicts it** if its lower bound is above 0.
- **Inconclusive** otherwise.

If both are supported, H1 is preferred unless H7 minus H1 is also below 0 at
95%. A supported arm may be proposed for adoption only if its log loss is also
below the live lock P's on the same games. Beating C0 is **not** evidence of
betting profit: that would need the arm to beat the lock price, which is
reported at 95% as a secondary comparison, as is each arm against S1.

Results are visible in the internal report throughout, including at the end
of 2026-27. Those looks decide nothing, and no arm is changed, dropped or
added because of them. A change needs a new version and a new record.

## What this can detect

About 790 games remain in 2026-27 and about 1,900 games 10+ are expected over
both seasons before misses. Per-game spread of the difference from C0 is taken
from the walk-forward seasons and from this season's five-hour locks (257 games;
that sample measured it against the live P, which tracks C0 closely).

| Arm | Spread per game | 97.5% half-width at 1,900 games | Chance of support if the past gain is real |
|---|---:|---:|---:|
| H7 (gain 0.0072) | 0.096 to 0.171 | 0.005 to 0.009 | about 85% to 35% |
| H1 (gain 0.0047) | 0.089 to 0.101 | 0.005 | about 50% to 40% |

An inconclusive result is therefore quite possible, and would not show that
the hybrids fail. One season alone would be weaker still.

## Implementation (after approval, in its own PR)

- `hybrid_forward.py`: capture, validation and report. Data in
  `data/hybrid_forward_<season>.csv` and
  `data/hybrid_forward_players_<season>.csv`; report in
  `diagnostics/hybrid_forward/RESULTS.md` and one block in
  `data/ledger_report.txt`.
- Added with the code: games not captured, and why, in
  `data/hybrid_forward_missed_<season>.csv`; the frozen rating weights and play
  rates as `model/hybrid_weights.json` and `model/hybrid_q_rates.json`, copies
  checked against the hashes above, so a production refit cannot change them.
- A failure never stops a build, a lock or publication. No new workflow.
- Tests: constants match this file; rows are write-once and before tip; the
  tip lock cannot replace a capture; no input reads the slate or later; no
  price enters an estimate; missing inputs save no row; stages stay separate;
  saved rows recompute exactly.
- Checks before merge: data validation, full tests, and one completed slate
  replayed to show the capture code matches `research/hybrid_model.py`.

## Amendment to CLAUDE.md on approval

CLAUDE.md now keeps Sleeper out of the model, the tests and the records, apart
from the DFS page. Approval adds one exception: this internal shadow record
may read Sleeper's projections. They still feed no production forecast,
tracked test, public record or page.

## Public tab amendment (owner's decision, registered 2026-12-23T01:03:20Z)

Committed on its own before any page code and before any capture: no
`data/hybrid_forward_*` file exists. It replaces "never displayed" and "no
public page change" above for one page only. Everything else is unchanged:
estimates, inputs, capture, population, scoring, the one decision reading.

- A sixth public page, `hybrid.html` ("Hybrid test"), shows this record and
  nothing else. No other public page shows a hybrid number.
- **Label.** The page opens by saying the test is experimental and that nothing
  is decided until after the 2027-28 season. It says the hybrids are not the
  site's forecast or a betting pick, and that they did not beat the closing
  price in the research.
- **Progress.** Games captured, graded, waiting and missed, with the reasons.
- **Scoreboard.** H7, H1, Composite (C0), Sleeper (S1) and the no-vig lock
  price on the same graded games: winners and log loss. Seasons and stages stay
  separate; games 1-9 never join games 10+. The registered decision pool shows
  only once both seasons have games.
- **Comparisons.** H7 and H1 minus C0 at 97.5%, and minus the lock price at
  95%, each with its interval. An interval is shown from 10 slates on; before
  that the page says there are too few. This limit is for the page only.
- **Game list.** Each captured game's five win probabilities at the lock and
  its result. Voided locks are left out.
- No ROI, units or betting record, and no Sleeper player projection.
- The page reads the saved record and writes nothing. If it cannot be read, the
  page says so and the build carries on.
- Seeing results early changes no term. A change still needs a new version.
