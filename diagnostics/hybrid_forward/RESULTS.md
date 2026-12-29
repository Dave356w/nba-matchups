# Hybrid shadow record: H7 and H1

Version hybrid_h7_h1_v1; fixed terms in `docs/hybrid_forward_registration.md`. Research only. The one decision reading comes after the 2027-28 regular season; everything before it is interim and decides nothing.

Captured 46; graded 43; pending 3.

| Not captured | Games |
| --- | ---: |
| route base | 1 |
| locked with no capture attempt | 0 |

## 2026-27 · Games 10+

43 games. Log loss, Brier and margin error: lower is better.

| Forecast | Log loss | Brier | Winners | Margin error |
| --- | ---: | ---: | ---: | ---: |
| H7 | 0.6282 | 0.2159 | 69.8% | 12.93 |
| H1 | 0.6318 | 0.2197 | 65.1% | 13.05 |
| C0 Composite | 0.6359 | 0.2215 | 65.1% | 12.80 |
| S1 Sleeper | 0.6421 | 0.2246 | 65.1% | 13.67 |
| Live Composite lock | 0.6368 | 0.2218 | 65.1% | — |
| Lock price | 0.6363 | 0.2198 | 69.8% | — |
| Close (context) | 0.6503 | 0.2254 | 69.8% | — |

| Log loss difference | Mean | Interval | Level |
| --- | ---: | --- | ---: |
| H7 − C0 (co-primary) | -0.0078 | -0.0575 to +0.0420 | 97.5% |
| H1 − C0 (co-primary) | -0.0041 | -0.0227 to +0.0145 | 97.5% |
| H7 − H1 | -0.0037 | -0.0336 to +0.0263 | 95% |
| H7 − S1 | -0.0140 | -0.0323 to +0.0044 | 95% |
| H1 − S1 | -0.0103 | -0.0281 to +0.0075 | 95% |
| H7 − lock price | -0.0081 | -0.0742 to +0.0579 | 95% |
| H1 − lock price | -0.0045 | -0.0573 to +0.0484 | 95% |
| H7 − live lock | -0.0086 | -0.0527 to +0.0356 | 95% |
| H1 − live lock | -0.0049 | -0.0211 to +0.0113 | 95% |

Flat 1u at the lock on each predicted winner (descriptive, ± 1 SE):

| Pick | Units | ROI | No-vig null |
| --- | ---: | ---: | ---: |
| H7 | +2.27 | +5.3% ± 11.3 | -4.0% |
| H1 | -2.21 | -5.1% ± 11.0 | -4.0% |
| C0 Composite | -2.21 | -5.1% ± 11.0 | -4.0% |
| S1 Sleeper | -1.42 | -3.3% ± 11.5 | -4.0% |
| Live Composite lock | -2.21 | -5.1% ± 11.0 | -4.0% |
| Lock favorite | +1.41 | +3.3% ± 10.9 | -4.0% |
