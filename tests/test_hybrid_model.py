"""research/hybrid_model.py: no lookahead in the walk-forward Sleeper terms."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "research"))
import hybrid_model as hm  # noqa: E402


def games():
    rng = np.random.default_rng(1)
    days = pd.date_range("2025-11-01", periods=12).strftime("%Y-%m-%d")
    rows = [(d, h, a, rng.normal(0, 12), rng.normal(0, 6))
            for d in days for h, a in (("BOS", "NYK"), ("LAL", "DEN"))]
    return pd.DataFrame(rows, columns=["slate_date", "home", "away", "margin", "s_raw"])


def test_adjustment_reads_strictly_earlier_dates():
    g = games()
    base = hm.adjusted(g)
    day = g["slate_date"].unique()[6]
    changed = g.copy()
    changed.loc[changed["slate_date"] >= day, "margin"] += 40
    got = hm.adjusted(changed)
    upto = base["slate_date"] <= day
    assert np.allclose(base.loc[upto, "s_adj"], got.loc[upto, "s_adj"])
    assert not np.allclose(base.loc[~upto, "s_adj"], got.loc[~upto, "s_adj"])


def test_first_date_has_no_adjustment():
    r = hm.adjusted(games())
    first = r["slate_date"].eq(r["slate_date"].min())
    assert np.allclose(r.loc[first, "s_adj"], r.loc[first, "s_raw"])


def test_team_points_only_scale_down():
    p = pd.DataFrame({"k": ["a"] * 6 + ["b"] * 6, "name": ["x"] * 12,
                      "minutes": [44.0] * 6 + [38.0] * 6, "pts": [20.0] * 12})
    t = hm.team_rows(p, ["k"], {}).set_index("k")["pts"]
    assert np.isclose(t["a"], 120 * 240 / 264) and np.isclose(t["b"], 120)
