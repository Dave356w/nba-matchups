"""2026-27 confirmation of the hybrid pick (docs/hybrid_model_research.md).

Run through `python research/hybrid_model.py confirm <sleeper repo>`; the
other repository's saved five-hour forecasts supply the lead-300 projections.
"""
from __future__ import annotations

import glob
import json
import sys

import numpy as np
import pandas as pd

import hybrid_model as hm
import market
import nba_composite as nc

PICK, Y = "H7", 2027


def live(p):
    """2026-27 games with Sleeper inputs from player rows (game_id, team, name, minutes, pts)."""
    t = hm.team_rows(p, ["game_id", "team"], hm.player_worth(Y))
    return hm.adjusted(hm.join_sleeper(hm.results(Y).astype({"game_id": str}), t, ["game_id"]))


def snapshots(kind):
    s = pd.read_csv(hm.ROOT / "data" / "nba_sleeper.csv", dtype={"game_id": str})
    s = s[s["kind"].eq(kind)]
    assert (pd.to_datetime(s["snapshot_utc"], utc=True) < pd.to_datetime(s["tip_utc"], utc=True)).all()
    return live(s)


def five_hour(repo):
    rows = []
    for f in glob.glob(f"{repo}/data/transactions/*.json"):
        d = json.load(open(f))
        for r in d.get("records") or [d]:
            if r.get("kind") == "forecast" and r.get("stage") == "lock" and r["lead_hours"] >= 3:
                rows += [dict(game_id=str(r["game"]["game_id"]), team=p["team"], name=p["name"],
                              minutes=p["minutes"], pts=p["points"], at=r["captured_at"])
                         for p in r["raw"]["players"] if p["projection_status"] == "projected"]
    d = pd.DataFrame(rows)
    d["team"] = d["team"].replace({"BKN": "BRK", "CHA": "CHO", "PHX": "PHO"})
    return live(d[d["at"].eq(d.groupby("game_id")["at"].transform("max"))])


def features(lead):
    f = pd.read_csv(hm.CACHE / f"features_{Y}_{lead}.csv", dtype={"game_id": str})
    return f[np.isfinite(f[hm.FULL].to_numpy(float)).all(axis=1)]


def run(train, f, s, title):
    cols = ["game_id", "s_raw", "s_adj", "s_tal"]
    test = f.merge(s[cols], on="game_id")
    d = hm.score(test, hm.fit_predict(train, test)[0])
    hm.table(d, title)
    return d


def roi(d, col, led, ml):
    x = d.merge(led[["game_id", f"{ml}_home_ml", f"{ml}_away_ml"]], on="game_id").dropna(
        subset=[f"{ml}_home_ml", f"{ml}_away_ml"])
    home = x[col] >= .5
    odds = np.where(home, x[f"{ml}_home_ml"], x[f"{ml}_away_ml"]).astype(float)
    u = np.array([market.unit_profit(m, w) for m, w in zip(odds, home == x["y"].eq(1))], float)
    m, se = hm.clustered(u, x["slate_date"])
    return f"{100 * m:+.1f}% ± {196 * se:.1f} ({u.sum():+.1f}u, {len(u)} games)"


def main():
    train = hm.history()
    f30, pre = features(30), snapshots("pre")
    d = run(train, f30, pre, "PRIMARY 2026-27: report 30 min, last live Sleeper snapshot before tip")
    a, b = (hm.clustered(d[f"l_{PICK}"] - d[f"l_{p}"], d["slate_date"]) for p in ("C0", "S1"))
    ok = all(m + 1.96 * se < 0 for m, se in (a, b))
    print(f"\n{PICK} against both parents: {'PASS' if ok else 'FAIL'}")

    led = pd.read_csv(hm.ROOT / "data" / "nba_ledger.csv", dtype={"game_id": str}, low_memory=False)
    q = hm.closes()
    c = d.merge(q, on="game_id")
    c["p_close"] = c["q"]
    c["l_close"] = hm.loss(c["q"].to_numpy(), c["y"].to_numpy())
    hm.table(c, "Games with a DraftKings close", ("close",))
    print("  minus close:", {k: hm.ci(c[f"l_{k}"] - c.l_close, c.slate_date) for k in ("C0", "S1", PICK)})
    c["fav"] = c["q"]
    for k in ("p_C0", "p_S1", f"p_{PICK}", "fav"):
        print(f"  ROI at the last pregame price, {k}: {roi(c, k, led, 'pre')}")

    arch = hm.archive_games(Y, fresh=True).astype({"game_id": str})
    keep = set(d["game_id"]) & set(arch["game_id"])
    e = run(train, f30[f30.game_id.isin(keep)], arch, "TIMING: same games, Sleeper archive")
    m = d.merge(e[["game_id", "s_raw", "l_S0", "l_S1", f"l_{PICK}"]], on="game_id", suffixes=("", "_arch"))
    print("  archive minus live snapshot, log loss:",
          {k: hm.ci(m[f"l_{k}_arch"] - m[f"l_{k}"], m.slate_date) for k in ("S0", "S1", PICK)},
          f"| mean abs margin change {(m.s_raw_arch - m.s_raw).abs().mean():.2f}")

    first = snapshots("first")
    run(train, features(300), first, "LEAD: report 5 h, Sleeper about 18 h before tip")
    g = run(train, features(300), five_hour(sys.argv[2]), "LEAD: report 5 h, Sleeper 5 h")
    g = g.merge(led[["game_id", "lock_q_home"]], on="game_id")
    g = g[g["lock_q_home"].between(.001, .999)]
    lq = hm.loss(g["lock_q_home"].to_numpy(float), g["y"].to_numpy())
    print("  minus DraftKings 5 h lock price:",
          {k: hm.ci(g[f"l_{k}"] - lq, g.slate_date) for k in ("C0", "S1", PICK)}, f"n={len(g)}")
    print("  ROI at the 5 h lock:", {k: roi(g, f"p_{k}", led, "lock") for k in ("C0", "S1", PICK)})
