# H7 and lock price blend: shadow record

Version blend_h7_40_v1, registered 2026-12-29T21:17:59Z; fixed terms in `docs/hybrid_blend_forward_registration.md`. Internal research only.

P_blend = σ(logit q_lock + 0.40 · (logit P_H7 − logit q_lock)), from the 2026-12-30 slate.

**Interim: these figures decide nothing.** The one decision reading (blend − lock price, games 10+, 2026-27 and 2027-28 pooled, 95%) comes after the 2027-28 regular season.

Captured 20; graded 15; pending 5; locked without an H7 capture 1.

## 2026-27 · Games 10+

15 games. Log loss and Brier: lower is better. Calibration slope: 1 is ideal, above 1 too cautious.

| Forecast | Log loss | Brier | Winners | Calibration slope (95%) |
| --- | ---: | ---: | ---: | ---: |
| H7 + price blend | 0.4325 | 0.1316 | 86.7% | needs 30+ games |
| Lock price | 0.4459 | 0.1370 | 86.7% | needs 30+ games |
| H7 | 0.4168 | 0.1260 | 86.7% | needs 30+ games |
| Composite + price blend | 0.4557 | 0.1408 | 86.7% | needs 30+ games |
| Close (context) | 0.4518 | 0.1402 | 80.0% | needs 30+ games |

| Log loss difference | Mean | 95% interval |
| --- | ---: | --- |
| blend − lock price (primary) | -0.0133 | -0.0223 to -0.0043 |
| blend − H7 | +0.0157 | +0.0041 to +0.0274 |
| blend − Composite blend | -0.0232 | -0.0278 to -0.0185 |

Price movement toward H7, lock to close (slope, 95%, 15 games with a close): needs 30+ games. Noise in the lock price alone pushes this above 0.
