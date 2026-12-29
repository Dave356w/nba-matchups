#!/usr/bin/env python3
"""talent_diff from tonight's expected lineup (research only).

  python research/talent_lineup.py fetch 2023   # tips and reports of one season
  python research/talent_lineup.py build 2023   # inputs of one season
  python research/talent_lineup.py score        # the fixed reading

Terms fixed before the first run: docs/talent_lineup_research.md. Writes
research/output/talent_lineup/ and diagnostics/talent_lineup/RESULTS.txt.
"""
from __future__ import annotations

import bisect
import sys
from datetime import timedelta
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import ledger                                     # noqa: E402
import nba_composite as nc                        # noqa: E402
import player_availability as pav                 # noqa: E402

CACHE = ROOT / "research" / "output" / "talent_lineup"
OUT = ROOT / "diagnostics" / "talent_lineup"
LIVE = 2027
SEASONS, TESTS, LEADS = (2023, 2024, 2025, 2026), (2024, 2025, 2026), (30, 300)
FEATS = ["delta", "b2b_net", "av_min", "av_bpm", "d_phase", "luck_def", "talent_diff", "ft_diff"]
ARMS = ("BASE", "T", "OUT", "BACK")
OD_OUT = ("Out", "Doubtful")


def expected_talent(prev_played, others, listed, prev_out, worth):
    """(T, OUT, BACK) of one team. prev_played: players with minutes in the
    previous game. others: players of this team who missed it. listed: {player:
    P(plays)} from tonight's report. prev_out: players Out or Doubtful on the
    previous game's report. worth: player -> role x value."""
    base = sum(worth(p) for p in prev_played)
    out = sum(listed.get(p, 1.0) * worth(p) for p in prev_played)
    back = sum(listed.get(p, 1.0 if p in prev_out else 0.0) * worth(p) for p in others)
    return out + back, out, base + back


def roster(box):
    """team -> f(date): (previous game id, players with minutes in it, other
    players whose latest game this season was for the team)."""
    b = box[box["minutes"] > 0].sort_values("date")
    hist = {p: (list(g["date"]), list(g["team"])) for p, g in b.groupby("player_id")}
    made = {}
    for tm, g in b.groupby("team"):
        games = [(d, x["game_id"].iloc[0], set(x["player_id"])) for d, x in g.groupby("date")]
        made[tm] = [x[0] for x in games], games

    def f(tm, date):
        if tm not in made:
            return None
        days, games = made[tm]
        k = bisect.bisect_left(days, date)
        if k == 0:
            return None
        _, gid, last = games[k - 1]
        others = set()
        for p in set().union(*(x[2] for x in games[:k])) - last:
            d, t = hist[p]
            if t[bisect.bisect_left(d, date) - 1] == tm:
                others.add(p)
        return gid, last, others
    return f


def tips_of(y):
    if y != LIVE:
        return pav.fetch_tips(y, str(CACHE))
    led = ledger.load(ledger.NATIVE_PATH)
    return dict(zip(led["game_id"].astype(str), led["tip_utc"].astype(str)))


def box_of(y):
    return pav.read_box(str(ROOT / "data" / f"nba_box_{y}.csv"))


def fetch(y):
    CACHE.mkdir(parents=True, exist_ok=True)
    tips, gids = tips_of(y), set(box_of(y)["game_id"])
    local = [ledger.parse_utc(t).astimezone(pav.ET).replace(tzinfo=None)
             for g, t in tips.items() if g in gids and ledger.parse_utc(t)]
    arc = pav.ReportArchive(str(CACHE / f"reports_{y}"))
    cuts = {pav.floor_slot(t - timedelta(minutes=m)) for t in local for m in LEADS}
    n = arc.prefetch(cuts, workers=4)
    arc.save()
    print(f"{y}: {len(gids & set(tips))} of {len(gids)} games with a tip; {n} of {len(cuts)} cutoffs with a report")


def build(y):
    box, tips = box_of(y), tips_of(y)
    model = nc.load_json("logit_avail.json")
    bpm = pav.last_bpm(y, True)
    value, _, _ = pav.player_values(box, bpm, pav.rookies_for(y, model["rookies"] if y == LIVE else None))
    role = pav.arrival_roles(box, bpm)
    games = nc.fade_v8_games(y, nc.load_json("weights.json"), talent=pav.talent_fn(box, value, role))
    arc, who, played_ids = pav.ReportArchive(str(CACHE / f"reports_{y}")), roster(box), {}
    for r in box.drop_duplicates(["game_id", "team"]).itertuples(index=False):
        played_ids[(r.team, r.date.strftime("%Y-%m-%d"))] = r.game_id
    for lead in LEADS:
        st, s = pav.game_statuses(box, tips, arc, lead, split=True, loose=True)
        prev_out = st[st["status"].isin(OD_OUT)].groupby("game_id")["player_id"].agg(set).to_dict()
        rates = pav.lead_rates(model["q_rates"], lead)
        for rule in (("od", "q") if lead == 30 else ("q",)):
            present = pav.present_map(st, rule, rates)
            av = pav.game_availability(box, value, present=present)
            f = pav.with_terms(games, av[av["game_id"].isin(s["covered"])]
                               [["game_id", "slate_date", "home", "away", "av_min", "av_bpm"]])
            f = f[np.minimum(f["gp_home"], f["gp_away"]) >= 1].copy()
            by_game = {}
            for (g, p), v in present.items():
                by_game.setdefault(g, {})[p] = v
            vals = []
            for r in f.itertuples(index=False):
                side = []
                for tm in (r.home, r.away):
                    x = who(tm, r.date)
                    if x is None:
                        side.append((np.nan,) * 3)
                        continue
                    memo = lambda p, d=r.date: role(p, d) * value.get(p, 0.0)  # noqa: E731
                    side.append(expected_talent(x[1], x[2], by_game.get(r.game_id, {}),
                                                prev_out.get(x[0], set()), memo))
                vals.append(np.subtract(*side))
            f[["t_T", "t_OUT", "t_BACK"]] = np.array(vals)
            f["t_BASE"], f["season"] = f["talent_diff"], y
            f.to_csv(CACHE / f"inputs_{y}_{lead}_{rule}.csv", index=False)
            print(y, lead, rule, len(f), "games; covered", len(s["covered"]), "of", s["games"],
                  "parse failed", s["parse_failed"])


def load(y, lead, rule):
    return pd.read_csv(CACHE / f"inputs_{y}_{lead}_{rule}.csv", dtype={"game_id": str})


def matrix(d, arm):
    return d.assign(talent_diff=d[f"t_{arm}"]).reindex(columns=FEATS).fillna(
        {f: 0.0 for f in nc.NEUTRAL_FEATURES}).to_numpy(float)


def predict(train, test):
    d = test.copy()
    y = (d["margin"] > 0).to_numpy()
    for a in ARMS:
        m = nc.fit_margin(matrix(train, a), train["margin"], FEATS)
        x = nc.predict_margin(m, matrix(d, a))
        p = np.clip(nc.norm_cdf(x / m["sigma"]), 1e-6, 1 - 1e-6)
        d[f"m_{a}"], d[f"p_{a}"] = x, p
        d[f"l_{a}"], d[f"b_{a}"] = -np.log(np.where(y, p, 1 - p)), (p - y) ** 2
        d[f"s_{a}"] = (d["margin"] - x) ** 2
    return d


def ci(x, g):
    x = np.asarray(x, float)
    u = pd.Series(x - x.mean()).groupby(np.asarray(g)).sum()
    se = np.sqrt((u ** 2).sum() * len(u) / (len(u) - 1)) / len(x)
    return x.mean(), x.mean() - 1.96 * se, x.mean() + 1.96 * se


def line(d, a, k="l"):
    return "{:+.4f} [{:+.4f}, {:+.4f}]".format(*ci(d[f"{k}_{a}"] - d[f"{k}_BASE"], d["slate_date"]))


def table(d, title):
    out = [f"\n{title}  n={len(d)}",
           "  arm   log loss  winners  log loss minus BASE          Brier minus BASE             squared margin error"]
    for a in ARMS:
        w = ((d[f"p_{a}"] >= .5) == (d["margin"] > 0)).mean()
        out.append(f"  {a:5} {d[f'l_{a}'].mean():.4f}    {w:.1%}    {line(d, a)}   {line(d, a, 'b')}   {line(d, a, 's')}")
    return out


def score():
    saved = pd.read_csv(ROOT / "model" / "avail_train.csv")
    train = pd.concat([load(y, 30, "od") for y in SEASONS])
    c = train.merge(saved, on=["season", "slate_date", "home", "away"], suffixes=("", "_s"))
    gap = {f: float(np.nanmax((c[f] - c[f + "_s"]).abs())) for f in FEATS}
    out = ["Talent from tonight's expected lineup (research only)",
           "Terms: docs/talent_lineup_research.md. Intervals 95%, clustered by slate date.",
           f"\nREPRODUCTION: {len(train)} rebuilt rows, {len(saved)} saved, {len(c)} matched; largest gap "
           + ", ".join(f"{k} {v:.4f}" for k, v in gap.items())]
    got = {}
    for lead in LEADS:
        d = pd.concat([predict(train[train["season"] < y], load(y, lead, "q")) for y in TESTS])
        live = predict(train, load(LIVE, lead, "q"))
        got[lead] = d, live
        out += table(d, f"WALK-FORWARD 2023-24 .. 2025-26, {lead} min")
        out += [f"  T minus BASE, {y - 1}-{y % 100}: {line(g, 'T')}  n={len(g)}" for y, g in d.groupby("season")]
        e = np.minimum(d["gp_home"], d["gp_away"]) < 10
        big = (d["m_T"] - d["m_BASE"]).abs() >= 1
        out += [f"  T minus BASE, {n}: {line(d[k], 'T')}  n={int(k.sum())}" for n, k in
                (("games 1-9", e), ("games 10+", ~e), ("margin moved 1+ point", big))]
        out += table(live, f"2026-27 to date, {lead} min")
    d, live = got[30]
    better = [ci(g["l_T"] - g["l_BASE"], g["slate_date"])[0] < 0 for _, g in d.groupby("season")]
    rules = [ci(d["l_T"] - d["l_BASE"], d["slate_date"])[2] < 0, sum(better) >= 2,
             (got[300][0]["l_T"] - got[300][0]["l_BASE"]).mean() <= 0,
             (live["l_T"] - live["l_BASE"]).mean() <= 0]
    out += ["\nREADING: rules 1-4 " + ", ".join("met" if r else "not met" for r in rules)
            + ": " + ("PASS" if all(rules) else "FAIL")]
    m = nc.fit_margin(matrix(train, "T"), train["margin"], FEATS)
    b = nc.fit_margin(matrix(train, "BASE"), train["margin"], FEATS)
    out += ["coefficients, all report seasons (BASE -> T): "
            + ", ".join(f"{f} {x:.3f} -> {z:.3f}" for f, x, z in zip(FEATS, b["coef"], m["coef"]))
            + f", sigma {b['sigma']:.3f} -> {m['sigma']:.3f}"]
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "RESULTS.txt").write_text("\n".join(out) + "\n")
    print("\n".join(out))


if __name__ == "__main__":
    {"fetch": lambda: fetch(int(sys.argv[2])), "build": lambda: build(int(sys.argv[2])),
     "score": score}[sys.argv[1]]()
