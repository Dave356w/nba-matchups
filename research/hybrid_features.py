#!/usr/bin/env python3
"""2026-27 Composite report-route inputs at a fixed lead before tip.

  python research/hybrid_features.py logs            # fetch game logs once
  python research/hybrid_features.py 30 | 300        # one lead -> csv

Feature code is the production model's (nba_composite, player_availability);
box scores and game logs strictly before each game. Lead 30 uses the od rule
(as model/avail_train.csv); lead 300 uses v11's Questionable play rates.
Writes research/output/hybrid/features_2027_<lead>.csv. Research only; terms
in docs/hybrid_model_research.md.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import ledger                                     # noqa: E402
import nba_composite as nc                        # noqa: E402
import player_availability as pav                 # noqa: E402

OUT = ROOT / "research" / "output" / "hybrid"
Y = 2027


def main(arg):
    OUT.mkdir(parents=True, exist_ok=True)
    if arg == "logs":
        print({y: len(nc.load_logs(y)) for y in (Y - 1, Y)})
        return
    lead = int(arg)
    model = nc.load_json("logit_avail.json")
    weights = nc.load_json("weights.json")
    box = pav.read_box(str(ROOT / "data" / f"nba_box_{Y}.csv"))
    bpm = pav.last_bpm(Y, True)
    value, _, _ = pav.player_values(box, bpm, pav.rookies_for(Y, model.get("rookies")))
    talent = pav.season_talent(Y, rookies=True, inp2=True)
    talent0 = pav.preseason_talent(Y, inp2=True)
    led = ledger.load(ledger.NATIVE_PATH)
    tips = dict(zip(led["game_id"].astype(str), led["tip_utc"].astype(str)))
    archive = pav.ReportArchive(str(OUT / f"reports_{lead}"))
    g = nc.fade_v8_games(Y, weights, talent=talent, talent0=talent0)
    st, s = pav.game_statuses(box, tips, archive, lead, split=True, loose=True)
    archive.save()
    if lead == 30:
        present = pav.present_map(st, "od")
    else:
        present = pav.present_map(st, "q", pav.lead_rates(model["q_rates"], lead))
    av = pav.game_availability(box, value, present=present)
    av = av[av["game_id"].isin(s["covered"])]
    f = pav.with_terms(g, av[["game_id", "slate_date", "home", "away", "av_min", "av_bpm"]])
    f = f[np.minimum(f["gp_home"], f["gp_away"]) >= 1]
    f.to_csv(OUT / f"features_{Y}_{lead}.csv", index=False)
    print(lead, len(f), "games; covered", len(s["covered"]), "with report", s["with_report"],
          "listed", s["listed"], "matched", s["matched"], "parse failed", s["parse_failed"])


if __name__ == "__main__":
    main(sys.argv[1])
