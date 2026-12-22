# Realized WP shadow forward research

Current version realized_wp_shrunk200_drift_v4: this game's no-vig WP + (cell win rate − cell mean no-vig WP) × n/(n+200) over the latest 200 cell results + pooled drift (half-life 100 picks, 200 pseudo-games, latest 600), clipped to 0–100%.
realized_wp_rolling200_bandadj_v3 (the unshrunk cell adjustment over the latest 200, no drift), realized_wp_rolling50_bandadj_v2 (the same over the latest 50) and realized_wp_rolling50_v1 (raw cell win rate) are closed; their captures stay graded under their own versions, never pooled.

First valid saved forecast within five hours of tip. No backfill. Each source forecast must also be within that window.
Flat 1u only at positive expected return; either side; at most one position per estimator per game.
All probability scores use the same official graded games, including abstentions. Saved prices are paper quotes.
Build-time saves do not prove publication, viewing or executable prices. Public records and picks are unchanged.

Saved distinct pre-tip captures: 3443.

## realized_wp_rolling200_bandadj_v3

Official games: 5; graded: 5; pending: 0.

### pooled

| Estimator | Brier | Log loss | Winner accuracy | Bets | Net units | ROI |
| --- | --- | --- | --- | --- | --- | --- |
| model | 0.2598 | 0.7101 | 0.4000 | 5 | 3.5973 | 0.7195 |
| market | 0.2937 | 0.7916 | 0.6000 | 0 | 0.0000 | — |
| realized | 0.3148 | 0.8319 | 0.4000 | 2 | -2.0000 | -1.0000 |

Same-game market favorite: {"bets":5,"net_units":-0.38881075167995005,"roi":-0.07776215033599002}

### opener

| Estimator | Brier | Log loss | Winner accuracy | Bets | Net units | ROI |
| --- | --- | --- | --- | --- | --- | --- |
| model | — | — | — | 0 | 0.0000 | — |
| market | — | — | — | 0 | 0.0000 | — |
| realized | — | — | — | 0 | 0.0000 | — |

Same-game market favorite: {"bets":0,"net_units":0,"roi":null}

### early

| Estimator | Brier | Log loss | Winner accuracy | Bets | Net units | ROI |
| --- | --- | --- | --- | --- | --- | --- |
| model | — | — | — | 0 | 0.0000 | — |
| market | — | — | — | 0 | 0.0000 | — |
| realized | — | — | — | 0 | 0.0000 | — |

Same-game market favorite: {"bets":0,"net_units":0,"roi":null}

### established

| Estimator | Brier | Log loss | Winner accuracy | Bets | Net units | ROI |
| --- | --- | --- | --- | --- | --- | --- |
| model | 0.2598 | 0.7101 | 0.4000 | 5 | 3.5973 | 0.7195 |
| market | 0.2937 | 0.7916 | 0.6000 | 0 | 0.0000 | — |
| realized | 0.3148 | 0.8319 | 0.4000 | 2 | -2.0000 | -1.0000 |

Same-game market favorite: {"bets":5,"net_units":-0.38881075167995005,"roi":-0.07776215033599002}

## realized_wp_rolling50_bandadj_v2

Official games: 4; graded: 4; pending: 0.

### pooled

| Estimator | Brier | Log loss | Winner accuracy | Bets | Net units | ROI |
| --- | --- | --- | --- | --- | --- | --- |
| model | 0.0926 | 0.3583 | 1.0000 | 4 | -2.5633 | -0.6408 |
| market | 0.0901 | 0.3536 | 1.0000 | 0 | 0.0000 | — |
| realized | 0.0655 | 0.2851 | 1.0000 | 3 | -0.1812 | -0.0604 |

Same-game market favorite: {"bets":4,"net_units":1.4837925886344416,"roi":0.3709481471586104}

### opener

| Estimator | Brier | Log loss | Winner accuracy | Bets | Net units | ROI |
| --- | --- | --- | --- | --- | --- | --- |
| model | — | — | — | 0 | 0.0000 | — |
| market | — | — | — | 0 | 0.0000 | — |
| realized | — | — | — | 0 | 0.0000 | — |

Same-game market favorite: {"bets":0,"net_units":0,"roi":null}

### early

| Estimator | Brier | Log loss | Winner accuracy | Bets | Net units | ROI |
| --- | --- | --- | --- | --- | --- | --- |
| model | — | — | — | 0 | 0.0000 | — |
| market | — | — | — | 0 | 0.0000 | — |
| realized | — | — | — | 0 | 0.0000 | — |

Same-game market favorite: {"bets":0,"net_units":0,"roi":null}

### established

| Estimator | Brier | Log loss | Winner accuracy | Bets | Net units | ROI |
| --- | --- | --- | --- | --- | --- | --- |
| model | 0.0926 | 0.3583 | 1.0000 | 4 | -2.5633 | -0.6408 |
| market | 0.0901 | 0.3536 | 1.0000 | 0 | 0.0000 | — |
| realized | 0.0655 | 0.2851 | 1.0000 | 3 | -0.1812 | -0.0604 |

Same-game market favorite: {"bets":4,"net_units":1.4837925886344416,"roi":0.3709481471586104}

## realized_wp_rolling50_v1

Official games: 4; graded: 4; pending: 0.

### pooled

| Estimator | Brier | Log loss | Winner accuracy | Bets | Net units | ROI |
| --- | --- | --- | --- | --- | --- | --- |
| model | 0.0926 | 0.3583 | 1.0000 | 4 | -2.5633 | -0.6408 |
| market | 0.0901 | 0.3536 | 1.0000 | 0 | 0.0000 | — |
| realized | 0.0672 | 0.2873 | 1.0000 | 3 | -0.1812 | -0.0604 |

Same-game market favorite: {"bets":4,"net_units":1.4837925886344416,"roi":0.3709481471586104}

### opener

| Estimator | Brier | Log loss | Winner accuracy | Bets | Net units | ROI |
| --- | --- | --- | --- | --- | --- | --- |
| model | — | — | — | 0 | 0.0000 | — |
| market | — | — | — | 0 | 0.0000 | — |
| realized | — | — | — | 0 | 0.0000 | — |

Same-game market favorite: {"bets":0,"net_units":0,"roi":null}

### early

| Estimator | Brier | Log loss | Winner accuracy | Bets | Net units | ROI |
| --- | --- | --- | --- | --- | --- | --- |
| model | — | — | — | 0 | 0.0000 | — |
| market | — | — | — | 0 | 0.0000 | — |
| realized | — | — | — | 0 | 0.0000 | — |

Same-game market favorite: {"bets":0,"net_units":0,"roi":null}

### established

| Estimator | Brier | Log loss | Winner accuracy | Bets | Net units | ROI |
| --- | --- | --- | --- | --- | --- | --- |
| model | 0.0926 | 0.3583 | 1.0000 | 4 | -2.5633 | -0.6408 |
| market | 0.0901 | 0.3536 | 1.0000 | 0 | 0.0000 | — |
| realized | 0.0672 | 0.2873 | 1.0000 | 3 | -0.1812 | -0.0604 |

Same-game market favorite: {"bets":4,"net_units":1.4837925886344416,"roi":0.3709481471586104}

## realized_wp_shrunk200_drift_v4

Official games: 261; graded: 251; pending: 10.

### pooled

| Estimator | Brier | Log loss | Winner accuracy | Bets | Net units | ROI |
| --- | --- | --- | --- | --- | --- | --- |
| model | 0.2285 | 0.6492 | 0.6215 | 200 | 18.4466 | 0.0922 |
| market | 0.2303 | 0.6526 | 0.6215 | 0 | 0.0000 | — |
| realized | 0.2332 | 0.6601 | 0.6175 | 100 | -11.8524 | -0.1185 |

Same-game market favorite: {"bets":251,"net_units":-24.731623766619016,"roi":-0.09853236560405983}

### opener

| Estimator | Brier | Log loss | Winner accuracy | Bets | Net units | ROI |
| --- | --- | --- | --- | --- | --- | --- |
| model | — | — | — | 0 | 0.0000 | — |
| market | — | — | — | 0 | 0.0000 | — |
| realized | — | — | — | 0 | 0.0000 | — |

Same-game market favorite: {"bets":0,"net_units":0,"roi":null}

### early

| Estimator | Brier | Log loss | Winner accuracy | Bets | Net units | ROI |
| --- | --- | --- | --- | --- | --- | --- |
| model | — | — | — | 0 | 0.0000 | — |
| market | — | — | — | 0 | 0.0000 | — |
| realized | — | — | — | 0 | 0.0000 | — |

Same-game market favorite: {"bets":0,"net_units":0,"roi":null}

### established

| Estimator | Brier | Log loss | Winner accuracy | Bets | Net units | ROI |
| --- | --- | --- | --- | --- | --- | --- |
| model | 0.2285 | 0.6492 | 0.6215 | 200 | 18.4466 | 0.0922 |
| market | 0.2303 | 0.6526 | 0.6215 | 0 | 0.0000 | — |
| realized | 0.2332 | 0.6601 | 0.6175 | 100 | -11.8524 | -0.1185 |

Same-game market favorite: {"bets":251,"net_units":-24.731623766619016,"roi":-0.09853236560405983}

