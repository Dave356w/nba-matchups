# H7 and lock price blend: shadow record

Version blend_h7_40_v1, registered 2026-12-29T21:17:59Z; fixed terms in `docs/hybrid_blend_forward_registration.md`. Internal research only.

P_blend = σ(logit q_lock + 0.40 · (logit P_H7 − logit q_lock)), from the 2026-12-30 slate.

**Interim: these figures decide nothing.** The one decision reading (blend − lock price, games 10+, 2026-27 and 2027-28 pooled, 95%) comes after the 2027-28 regular season.

Captured 20; graded 20; pending 0; locked without an H7 capture 1.

## 2026-27 · Games 10+

20 games. Log loss and Brier: lower is better. Calibration slope: 1 is ideal, above 1 too cautious.

| Forecast | Log loss | Brier | Winners | Calibration slope (95%) |
| --- | ---: | ---: | ---: | ---: |
| H7 + price blend | 0.4676 | 0.1450 | 85.0% | needs 30+ games |
| Lock price | 0.4857 | 0.1515 | 85.0% | needs 30+ games |
| H7 | 0.4442 | 0.1370 | 85.0% | needs 30+ games |
| Composite + price blend | 0.4800 | 0.1506 | 85.0% | needs 30+ games |
| Close (context) | 0.4893 | 0.1533 | 80.0% | needs 30+ games |

| Log loss difference | Mean | 95% interval |
| --- | ---: | --- |
| blend − lock price (primary) | -0.0181 | -0.0297 to -0.0066 |
| blend − H7 | +0.0234 | +0.0055 to +0.0413 |
| blend − Composite blend | -0.0124 | -0.0361 to +0.0112 |

Price movement toward H7, lock to close (slope, 95%, 20 games with a close): needs 30+ games. Noise in the lock price alone pushes this above 0.
