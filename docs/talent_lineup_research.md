# Talent from tonight's expected lineup (research only)

Terms fixed and committed before the first run. Owner request, 2026-12-29.
No model, tag, lock, rule, grade, record or page changes. A production change
would need its own registered amendment and a new tag.

## Question

`talent_diff` sums role x value over the players who logged minutes in each
team's **previous** game (`player_availability.talent_fn`). A star out tonight
still counts, and one back tonight does not. Does reading tonight's expected
lineup from the NBA injury report predict better?

## Already seen (this is not a blind test)

An exploratory version on the same seasons used Sleeper's archived projected
players as the lineup: log loss -0.0020 [-0.0042, +0.0002], better in each of
2023-24, 2024-25 and 2025-26. Sleeper may not enter the model, so that version
cannot be adopted. The arms below were chosen knowing that result, and no
injury-report version had been run.

## Arms

Role, player values, rookies, inp2 fixes and every other input are production's.
"Previous game" is the team's last game strictly before the slate date.

- **BASE**: current `talent_diff`.
- **T (primary)**: sum of p x role x value over
  1. players with minutes in the previous game: p from tonight's report,
     1 when not listed;
  2. players who have played for the team this season, whose latest game was for
     this team, and who did not play in the previous game: p from tonight's
     report when listed; else 1 if the report used for the previous game had
     them Out or Doubtful (cleared and dropped from the report); else 0
     (healthy scratch).
- **OUT**: rule 1 only (drops players missing tonight).
- **BACK**: production's previous-game sum plus rule 2 (adds returners).

p is the production rule: when fitting, Out/Doubtful 0 and others 1 at the
30-minute lead; when scoring, Out 0, Available 1, Doubtful / Questionable /
Probable the saved play rate at the report's lead. av_min and av_bpm are
unchanged. A missing talent value contributes zero, as in production.

## Samples and fits

- **Walk-forward**: injury-report route, games 1+, covered games. 2023-24,
  2024-25 and 2025-26, each fitted by least squares on the earlier report
  seasons (from 2022-23).
- **2026-27**: covered games to date, fitted on 2022-23 .. 2025-26. Reported
  apart, never pooled with the walk-forward.
- Scored at **30 minutes** (close to the tip lock; primary) and **300 minutes**
  (the five-hour lock).
- Every arm on identical games. The rebuilt BASE inputs must first match
  `model/avail_train.csv`.
- Known leak, equal in all arms: the play rates and the composite's rating
  weights were fitted on all of these seasons.

## Reading

Log loss, T minus BASE, 95% interval clustered by slate date. T **passes** if:

1. at 30 minutes, pooled walk-forward, the upper bound is below 0;
2. at 30 minutes it is better in at least 2 of the 3 seasons;
3. at 300 minutes the pooled estimate is not above 0; and
4. on 2026-27 at 30 minutes the estimate is not above 0.

Otherwise it fails. OUT and BACK, Brier, squared margin error, games 1-9 and
10+, games where the talent terms differ by 1+ points of margin, and the close
are descriptive and decide nothing. No arm is changed after the first run; a
bug fix is disclosed. A pass supports proposing an amendment, not activation.
