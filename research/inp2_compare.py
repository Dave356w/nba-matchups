#!/usr/bin/env python3
"""Input fixes inp2: the base route's walk-forward comparison (post-change check).

  python research/inp2_compare.py --run [--seasons 2017 ... 2027]
  python research/inp2_compare.py --report

CLAUDE.md, input fixes inp2 (registered 2026-11-28). The returning-player
fix changes talent_diff on every season: a player with no row in last
season's BBR advanced table reads the season before (same shrink), plus the
ESPN "Ronald Holland II" = BBR "Ron Holland" alias. This script measures it
on the margin model's base route, walk-forward, on identical games.

Arms, fixed before the run (production v11 base route: ORB% composite
weights, drafted rookies by pick, faded rating, half-life 25, V6 features,
least squares on the margin, sigma its residual SD):
  cur   talent from last season's BPM only (the routes before inp2).
  inp2  talent with the fallback and alias (player_availability.last_bpm).
Each test season Y is scored by a fit on the game seasons strictly before Y
(composite weights included); both arms use the same games and weights, so
the difference isolates the talent input.

The report route's two fixes (av_bpm and report names) need the full injury-
report archive; they are measured by the post-change rescore of the
reconstructed rows (data/nba_reconstructed.csv before and after the inp2
fit, identical games), not here. Neutral-site games are outside every
replay (Basketball-Reference has no home row for them).

Readings (no pass rule; registered gate: reviewed by the owner): inp2 minus
cur on identical games, ± 95%, paired, log loss, Brier and margin squared
error against outcomes, games 1+, by season and stage, and on the games
whose talent_diff changed; against the close per basis x book x season,
games 10+.

Research only: nothing here touches the ledgers, the pages or model/*.json.
Writes diagnostics/inp2_compare/RESULTS.txt. ± is 95%.
"""
from __future__ import annotations

import argparse
import glob
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "research"))
import backfill_history as bf                     # noqa: E402
import nba_composite as nc                        # noqa: E402
import player_availability as pav                 # noqa: E402
import dynamic_fit as dyn                         # noqa: E402

OUT = os.path.join(ROOT, "diagnostics", "inp2_compare")
ARMS = ("cur", "inp2")
GAME_YEARS = list(bf.PHASE_YEARS) + [2027]       # 2016-19, 2021-26, this season
SEASONS = [2017, 2018, 2019, 2021, 2022, 2023, 2024, 2025, 2026, 2027]
FEATS = list(nc.V6_FEATURES)
KEY = ["slate_date", "home", "away"]
_talent, _weights = {}, {}


def talents(t, inp2):
    k = (t, inp2)
    if k not in _talent:
        _talent[k] = (pav.season_talent(t, rookies=True, inp2=inp2),
                      pav.preseason_talent(t, inp2=inp2))
    return _talent[k]


def weights(Y):
    if Y not in _weights:
        _weights[Y] = nc.fit_weights(bf.training_years(bf.WEIGHT_YEARS, Y, True), orb_pct=True)
    return _weights[Y]


def games(t, wts, inp2):
    tal, tal0 = talents(t, inp2)
    g = nc.fade_v8_games(t, wts, talent=tal, talent0=tal0)
    g["date"] = pd.to_datetime(g["date"])
    g["slate_date"] = g["date"].dt.strftime("%Y-%m-%d")
    return g


def fold(Y):
    wts = weights(Y)
    out = None
    for arm in ARMS:
        inp2 = arm == "inp2"
        past = pd.concat([games(t, wts, inp2) for t in GAME_YEARS if t < Y], ignore_index=True)
        past = past[np.isfinite(past[FEATS + ["margin"]].to_numpy(float)).all(axis=1)]
        cur = games(Y, wts, inp2)
        cur = cur[np.isfinite(cur[dyn.CORE].to_numpy(float)).all(axis=1)].copy()
        b, s = dyn.wls(past, feats=FEATS)
        cur[f"m_{arm}"], cur[f"p_{arm}"] = dyn.predict(b, s, cur, FEATS)
        cur[f"talent_{arm}"] = cur["talent_diff"]
        dyn.log(f"fold {Y} {arm}: {len(cur)} games, {len(past)} train, intercept {b[0]:+.3f}, "
                f"talent coef {b[1 + FEATS.index('talent_diff')]:+.4f}, sigma {s:.2f}")
        keep = KEY + [f"m_{arm}", f"p_{arm}", f"talent_{arm}"]
        if out is None:
            out = cur[KEY + ["gp_home", "gp_away", "margin"] + keep[3:]]
        else:
            out = out.merge(cur[keep], on=KEY, how="inner")
    mn = np.fmin(out["gp_home"], out["gp_away"])
    out["stage"] = np.where(mn == 0, "game 0", np.where(mn < 10, "games 1-9", "games 10+"))
    out["season"] = Y
    return out


def run(seasons):
    os.makedirs(OUT, exist_ok=True)
    for Y in seasons:
        fold(Y).to_csv(os.path.join(OUT, f"predictions_{Y}.csv"), index=False,
                       float_format="%.6g")


# ---------------------------------------------------------------- report --
def load():
    return pd.concat([pd.read_csv(f) for f in sorted(glob.glob(os.path.join(OUT,
                                                                         "predictions_*.csv")))],
                     ignore_index=True)


def paired(g):
    y = (g["margin"] > 0).to_numpy(float)
    return (dyn.ci(dyn.ll(g["p_inp2"], y) - dyn.ll(g["p_cur"], y)),
            dyn.ci((g["p_inp2"] - y) ** 2 - (g["p_cur"] - y) ** 2),
            dyn.ci((g["margin"] - g["m_inp2"]) ** 2 - (g["margin"] - g["m_cur"]) ** 2))


def fmt(c):
    (m, e, _), (bm, be, _), (mm, me, _) = c
    return f"{m:+.4f} ± {e:.4f}  Brier {bm:+.4f} ± {be:.4f}  MSE {mm:+.2f} ± {me:.2f}"


def report():
    P = load()
    G = P[P["stage"] != "game 0"]
    moved = (G["talent_inp2"] - G["talent_cur"]).abs() > 1e-9
    y = (G["margin"] > 0).to_numpy(float)
    L = [__doc__.strip().splitlines()[0], "",
         "== 1. Against outcomes, games 1+: inp2 minus cur (± 95%; negative = better)",
         f"  n {len(G)}  talent_diff changed on {int(moved.sum())} games  "
         f"cur log loss {dyn.ll(G['p_cur'], y).mean():.4f}  "
         f"|dP| > 0.01 on {int(((G['p_inp2'] - G['p_cur']).abs() > 0.01).sum())}, "
         f"max {(G['p_inp2'] - G['p_cur']).abs().max():.3f}",
         f"    all          {fmt(paired(G))}",
         f"    changed      {fmt(paired(G[moved]))}" if moved.sum() > 10 else
         "    changed      (fewer than 10 games)"]
    for s, h in G.groupby("season"):
        L.append(f"    {s - 1}-{str(s)[2:]}      {fmt(paired(h))}")
    for st, h in G.groupby("stage"):
        L.append(f"    {st:12s} {fmt(paired(h))}")
    L += ["", "== 2. Against the close, games 10+: arm - close log loss (± 95%); "
              "[inp2 - cur]"]
    J = P.merge(dyn.market_rows(), on=["season"] + KEY, how="inner")
    for (basis, book, s), g in J.groupby(["basis", "close_book", "season"]):
        h = g[g["stage"] == "games 10+"]
        if len(h) < 100:
            continue
        yy = (h["margin"] > 0).to_numpy(float)
        lc = dyn.ll(h["close_q_home"].to_numpy(float), yy)
        a, b = dyn.ci(dyn.ll(h["p_cur"], yy) - lc), dyn.ci(dyn.ll(h["p_inp2"], yy) - lc)
        (dm, de, _), (bm, be, _), _ = paired(h)
        L.append(f"  {basis:13s} {book:7s} {s} n {len(h):4d}  cur {a[0]:+.4f} ± {a[1]:.4f}  "
                 f"inp2 {b[0]:+.4f} ± {b[1]:.4f}  [{dm:+.4f} ± {de:.4f}, "
                 f"Brier {bm:+.4f} ± {be:.4f}]")
    with open(os.path.join(OUT, "RESULTS.txt"), "w") as f:
        f.write("\n".join(L) + "\n")
    print("\n".join(L))


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--report", action="store_true")
    ap.add_argument("--seasons", nargs="+", type=int, default=SEASONS)
    a = ap.parse_args()
    if a.run:
        run(a.seasons)
    if a.report or a.run:
        report()


if __name__ == "__main__":
    main()
