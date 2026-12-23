#!/usr/bin/env python3
"""Hybrid of Composite's inputs and Sleeper's projections (research only).

  python sleeper.py history --seasons 2023 2024 2025 2026
  python research/hybrid_features.py logs; ... 30; ... 300
  python research/hybrid_model.py select | confirm <NBA-Sleeper-Model checkout>

Terms fixed before the first run: docs/hybrid_model_research.md. `select`
reads 2022-23 .. 2025-26 only; `confirm` scores 2026-27.
Intervals are 95%, clustered by date.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import nba_composite as nc                        # noqa: E402
import player_availability as pav                 # noqa: E402
import sleeper as sl                              # noqa: E402

CACHE = ROOT / "research" / "output" / "hybrid"
OUT = ROOT / "diagnostics" / "hybrid_model"
CAP, TEAM_MINUTES = 240.0, (200.0, 280.0)
HALF_LIFE, PRIOR_TEAM, PRIOR_GLOBAL = 25.0, 20.0, 100.0
STRENGTH = ["delta", "b2b_net", "d_phase", "luck_def", "ft_diff"]
FULL = ["delta", "b2b_net", "av_min", "av_bpm", "d_phase", "luck_def", "talent_diff", "ft_diff"]
ARMS = {"C0": FULL, "S0": ["s_raw"], "S1": ["s_adj"], "H1": None, "H2": None,
        "H3": FULL + ["s_adj"], "H4": STRENGTH + ["s_adj"], "H5": STRENGTH + ["s_tal"],
        "H6": ["delta", "b2b_net", "s_adj"], "H7": FULL + ["s_adj", "s_tal"]}
HYBRIDS = [a for a in ARMS if a.startswith("H")]
# fitted coefficients, for the parsimony rule (H1, H2 include their parents')
SIZE = {"H1": 9, "H2": 11, **{a: len(ARMS[a]) for a in ("H3", "H4", "H5", "H6", "H7")}}
TESTS = (2024, 2025, 2026)
SEASONS = (2023, 2024, 2025, 2026)


# ------------------------------------------------------------------ inputs
def player_worth(season):
    """norm name -> last-season value per 48 above replacement."""
    r, k = pav.REPLACEMENT_BPM, pav.BPM_SHRINK_MP
    return {n: (b - r) * mp / (mp + k) for n, (b, mp, _) in pav.last_bpm(season, True).items()}


def team_rows(p, keys, worth):
    """Projected team points (capped at 240 minutes), minutes and value."""
    p = p[p["minutes"].gt(0)].copy()
    p["v"] = p["minutes"] / 48 * p["name"].map(lambda n: worth.get(pav.norm_name(n), 0.0))
    t = p.groupby(keys).agg(minutes=("minutes", "sum"), pts=("pts", "sum"), v=("v", "sum"))
    t = t[t["minutes"].between(*TEAM_MINUTES)].reset_index()
    scale = np.minimum(1.0, CAP / t["minutes"])
    t["pts"] *= scale
    t["v"] *= scale
    return t


def results(season):
    """One row per finished game: date, home, away and home margin."""
    b = pav.read_box(str(ROOT / "data" / f"nba_box_{season}.csv"))
    b["slate_date"] = pd.to_datetime(b["date"]).dt.strftime("%Y-%m-%d")
    h = b[b["home"].astype(bool)].drop_duplicates("game_id")
    return h[["game_id", "slate_date", "team", "opp", "margin"]].rename(
        columns={"team": "home", "opp": "away"})


def adjusted(g):
    """s_adj: margin residual of Sleeper's team terms from strictly earlier
    dates. Fitted on the margin residual (home term, team ratings): the
    difference of the points form's own-offense and opponent-defense terms, so
    each team's rating is its offense minus defense effect."""
    g = g.sort_values("slate_date").reset_index(drop=True)
    teams = sorted(set(g["home"]) | set(g["away"]))
    ix = {t: i + 1 for i, t in enumerate(teams)}
    X = np.zeros((len(g), len(teams) + 1))
    X[:, 0] = 1.0
    X[np.arange(len(g)), g["home"].map(ix)] = 1.0
    X[np.arange(len(g)), g["away"].map(ix)] = -1.0
    day = pd.to_datetime(g["slate_date"]).to_numpy()
    res = (g["margin"] - g["s_raw"]).to_numpy(float)
    # A margin has twice a team score's noise variance. A team's rating here is
    # its offense minus its defense effect, whose prior variance also doubles,
    # so that ridge stays 20; the single venue effect's ridge becomes 200.
    R = np.diag([PRIOR_GLOBAL * 2] + [PRIOR_TEAM] * len(teams))
    out = np.zeros(len(g))
    for d in np.unique(day):
        past, now = day < d, day == d
        if past.any():
            w = 0.5 ** ((d - day[past]) / np.timedelta64(1, "D") / HALF_LIFE)
            A = X[past]
            out[now] = X[now] @ np.linalg.solve(A.T @ (A * w[:, None]) + R, A.T @ (w * res[past]))
    g["s_adj"] = g["s_raw"] + out
    return g


def join_sleeper(games, t, keys):
    for side in ("home", "away"):
        r = t.rename(columns={"team": side, "pts": f"pts_{side}", "v": f"v_{side}"})
        games = games.merge(r[[*keys, side, f"pts_{side}", f"v_{side}"]], on=[*keys, side])
    games["s_raw"] = games["pts_home"] - games["pts_away"]
    games["s_tal"] = games["v_home"] - games["v_away"]
    return games


def archive_games(season, fresh=False):
    path = CACHE / f"proj_{season}.csv"
    if fresh and not path.exists():
        sl.fetch_season(season, CACHE, completed=True)
    p = sl.fetch_season(season, CACHE if fresh else sl.CACHE_DIR)
    p = p[p["projected"].astype(bool)].rename(columns={"date": "slate_date"})
    p = p.drop_duplicates(["slate_date", "team", "sleeper_id"])
    t = team_rows(p, ["slate_date", "team"], player_worth(season))
    return adjusted(join_sleeper(results(season), t, ["slate_date"]))


def history():
    a = pd.read_csv(ROOT / "model" / "avail_train.csv")
    s = pd.concat([archive_games(y) for y in SEASONS])
    f = a.merge(s[["game_id", "slate_date", "home", "away", "s_raw", "s_adj", "s_tal"]],
                on=["slate_date", "home", "away"])
    print(f"history: {len(a)} Composite rows, {len(f)} with Sleeper: "
          f"{f.groupby('season').size().to_dict()}")
    return f


# ------------------------------------------------------------------ models
def ols(X, y):
    X = np.column_stack([np.ones(len(X)), X])
    b = np.linalg.lstsq(X, y, rcond=None)[0]
    r = y - X @ b
    return b, float(np.sqrt(r @ r / (len(y) - X.shape[1])))


def fit_predict(train, test):
    """{arm: (margin, P)} on `test`, every constant from `train`."""
    y = train["margin"].to_numpy(float)
    out, tr, coefs = {}, {}, {}
    for a, feats in ARMS.items():
        if feats is None:
            continue
        b, s = ols(train[feats].to_numpy(float), y)
        m = lambda d: b[0] + d[feats].to_numpy(float) @ b[1:]  # noqa: E731
        tr[a], out[a] = m(train), (m(test), s)
        coefs[a] = dict(zip(["const", *feats, "sigma"], [*b.round(3), round(s, 2)]))
    mix, te = (tr["C0"] + tr["S1"]) / 2, (out["C0"][0] + out["S1"][0]) / 2
    out["H1"] = te, float(np.sqrt(np.mean((y - mix) ** 2)))
    b, s = ols(np.column_stack([tr["C0"], tr["S1"]]), y)
    out["H2"] = b[0] + b[1] * out["C0"][0] + b[2] * out["S1"][0], s
    coefs["H2"] = dict(zip(["const", "C0", "S1", "sigma"], [*b.round(3), round(s, 2)]))
    return {a: (m, nc.norm_cdf(m / s)) for a, (m, s) in out.items()}, coefs


def loss(p, y):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return -np.log(np.where(y == 1, p, 1 - p))


def clustered(x, g):
    x = np.asarray(x, float)
    u = pd.Series(x - x.mean()).groupby(np.asarray(g)).sum()
    return x.mean(), float(np.sqrt((u ** 2).sum() * len(u) / (len(u) - 1)) / len(x))


def ci(x, g):
    m, se = clustered(x, g)
    return f"{m:+.4f} [{m - 1.96 * se:+.4f}, {m + 1.96 * se:+.4f}]"


def score(test, preds):
    d = test.copy()
    d["y"] = (d["margin"] > 0).astype(int)
    for a, (m, p) in preds.items():
        d[f"m_{a}"], d[f"p_{a}"], d[f"l_{a}"] = m, p, loss(p, d["y"].to_numpy())
    return d


def table(d, title, extra=()):
    print(f"\n{title}  n={len(d)}")
    print("  arm   log loss  Brier   margin MAE  winners   minus C0 (log loss)          minus S1")
    for a in [*ARMS, *extra]:
        p, y = d[f"p_{a}"], d["y"]
        mae = f"{(d['margin'] - d[f'm_{a}']).abs().mean():6.2f}" if f"m_{a}" in d else "     -"
        print(f"  {a:6}{d[f'l_{a}'].mean():.4f}    {((p - y) ** 2).mean():.4f}  {mae}      "
              f"{((p >= .5) == (y == 1)).mean():.1%}   {ci(d[f'l_{a}'] - d.l_C0, d.slate_date)}   "
              f"{ci(d[f'l_{a}'] - d.l_S1, d.slate_date)}")


def closes():
    r = pd.concat([pd.read_csv(ROOT / "data" / f, low_memory=False)
                   for f in ("nba_reconstructed.csv", "nba_ledger.csv")])
    r["q"] = pd.to_numeric(r["close_q_home"], errors="coerce")
    r["game_id"] = r["game_id"].astype(str)
    return r[r["q"].between(0.001, 0.999)].drop_duplicates("game_id")[["game_id", "q", "close_book"]]


def pick(d):
    best = min(HYBRIDS, key=lambda a: d[f"l_{a}"].mean())
    near = []
    for a in HYBRIDS:
        m, se = clustered(d[f"l_{a}"] - d[f"l_{best}"], d["slate_date"])
        if m <= (se if a != best else 0):
            near.append(a)
    return best, near, min(near, key=lambda a: SIZE[a])


def select():
    h = history()
    parts = []
    for y in TESTS:
        test = h[h["season"].eq(y)]
        pr, coefs = fit_predict(h[h["season"].lt(y)], test)
        parts.append(score(test, pr))
        table(parts[-1], f"Test {y - 1}-{y % 100} (fitted on earlier seasons)")
    d = pd.concat(parts)
    table(d, "POOLED 2023-24 .. 2025-26")
    best, near, chosen = pick(d)
    print(f"\nbest {best}; within 1 SE {near}; pick (fewest coefficients) {chosen}")
    print("coefficients of the last fold:", {a: coefs[a] for a in ("S1", "H2", "H3", "H4", "H6")})
    q = closes()
    c = d.assign(game_id=d["game_id"].astype(str)).merge(q, on="game_id")
    c["p_close"], c["l_close"] = c["q"], loss(c["q"].to_numpy(), c["y"].to_numpy())
    table(c, "Games with a saved close", ("close",))
    print("  minus close:", {a: ci(c[f"l_{a}"] - c.l_close, c.slate_date) for a in ("C0", "S1", chosen, best)})
    return chosen


if __name__ == "__main__":
    if sys.argv[1] == "select":
        select()
    else:
        import hybrid_confirm
        hybrid_confirm.main()
