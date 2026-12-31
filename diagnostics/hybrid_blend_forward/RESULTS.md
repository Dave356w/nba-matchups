# H7 and lock price blend: shadow record

Version blend_h7_40_v1, registered 2026-12-29T21:17:59Z; fixed terms in `docs/hybrid_blend_forward_registration.md`. Internal research only.

P_blend = σ(logit q_lock + 0.40 · (logit P_H7 − logit q_lock)), from the 2026-12-30 slate.

**Interim: these figures decide nothing.** The one decision reading (blend − lock price, games 10+, 2026-27 and 2027-28 pooled, 95%) comes after the 2027-28 regular season.

Captured 12; graded 6; pending 6; locked without an H7 capture 0.

## 2026-27 · Games 10+

6 games. Log loss and Brier: lower is better. Calibration slope: 1 is ideal, above 1 too cautious.

| Forecast | Log loss | Brier | Winners | Calibration slope (95%) |
| --- | ---: | ---: | ---: | ---: |
| H7 + price blend | 0.4335 | 0.1327 | 83.3% | needs 30+ games |
| Lock price | 0.4411 | 0.1347 | 83.3% | needs 30+ games |
| H7 | 0.4252 | 0.1315 | 83.3% | needs 30+ games |
| Composite + price blend | 0.4596 | 0.1419 | 83.3% | needs 30+ games |
| Close (context) | 0.4603 | 0.1439 | 83.3% | needs 30+ games |

| Log loss difference | Mean | 95% interval |
| --- | ---: | --- |
| blend − lock price (primary) | -0.0076 | needs two slates |
| blend − H7 | +0.0083 | needs two slates |
| blend − Composite blend | -0.0262 | needs two slates |

Price movement toward H7, lock to close (slope, 95%, 6 games with a close): needs 30+ games. Noise in the lock price alone pushes this above 0.
