#!/usr/bin/env python3
"""Pre-merge check: hybrid_forward.py against research/hybrid_model.py.

  python research/hybrid_replay_check.py <replay.csv>

<replay.csv> is research/suffix_lock_replay.py's output for completed slates,
run on this tree: build_site.score_slate at each recorded lock time. Compares
the build's eight inputs with research/hybrid_features.py's five-hour inputs,
and the Sleeper terms and estimates on every completed 2026-27 slate. Needs the
research caches (hybrid_model.py). Nothing here is forward evidence.
"""
import ast
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "research")]
import hybrid_confirm as hc  # noqa: E402
import hybrid_forward as hf  # noqa: E402
import hybrid_model as hm    # noqa: E402
import ledger                # noqa: E402

native = ledger.load(ledger.NATIVE_PATH)
native["game_id"] = native["game_id"].astype(str)

r = pd.read_csv(sys.argv[1], dtype={"game_id": str})
got = pd.DataFrame([dict(game_id=g, **ast.literal_eval(h)) for g, h in zip(r["game_id"], r["hybrid"])])
want = pd.read_csv(hm.CACHE / "features_2027_300.csv", dtype={"game_id": str})
m = got.merge(want, on="game_id", suffixes=("", "_research"))
lock = r.merge(native[["game_id", "lock_p_home"]], on="game_id")
print(f"replayed {len(got)} games; replayed lock P against the frozen one, largest gap "
      f"{(lock.p_home - lock.lock_p_home.astype(float)).abs().max():.5f}")
print(f"Composite inputs, {len(m)} games, largest gap:",
      {k: round(float((m[k] - m[k + '_research']).abs().max()), 6) for k in hf.COMPOSITE})

ref = hc.snapshots("pre").set_index("game_id")
saved, value = ledger.load_sleeper(), hf.worth(2027)
pre = saved[saved["kind"].eq("pre")]
gap = []
for slate, games in ref.groupby("slate_date"):
    hist = hf.history(native, saved, 2027, slate)
    for gid, g in games.iterrows():
        p = hf.player_rows(gid, pre[pre["game_id"].astype(str).eq(gid)].to_dict("records"), value)
        h, a = (hf.team_line([x for x in p if x["team"] == t]) for t in (g.home, g.away))
        gap.append((h[0] - a[0] + hf.team_term(hist, g.home, g.away, slate) - g.s_adj, h[1] - a[1] - g.s_tal))
gap = np.abs(gap)
print(f"Sleeper terms, {len(gap)} games on {ref.slate_date.nunique()} slates, largest gap: "
      f"s_adj {gap[:, 0].max():.2e}, s_tal {gap[:, 1].max():.2e}")

t = want.merge(ref.reset_index()[["game_id", "s_raw", "s_adj", "s_tal"]], on="game_id")
preds = hm.fit_predict(hm.history(), t)[0]
for arm in hf.ARMS:
    mine = [hf.estimate(x)[arm][1] for x in t.to_dict("records")]
    print(f"{arm} probability against the research fit, {len(t)} games, largest gap "
          f"{np.abs(preds[arm.upper()][1] - mine).max():.2e}")
