"""research/talent_lineup.py: tonight's lineup rules (docs/talent_lineup_research.md)."""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "research"))
import talent_lineup as tl  # noqa: E402

WORTH = {"star": 8.0, "mate": 2.0, "bench": 1.0}.get


def test_star_out_tonight_leaves_the_sum():
    t, out, back = tl.expected_talent({"star", "mate"}, set(), {"star": 0.0}, set(), WORTH)
    assert (t, out, back) == (2.0, 2.0, 10.0)


def test_returning_star_counts_at_his_play_rate_or_when_cleared():
    assert tl.expected_talent({"mate"}, {"star"}, {"star": 0.5}, {"star"}, WORTH) == (6.0, 2.0, 6.0)
    assert tl.expected_talent({"mate"}, {"star"}, {}, {"star"}, WORTH)[0] == 10.0
    assert tl.expected_talent({"mate"}, {"star"}, {"star": 0.0}, {"star"}, WORTH)[0] == 2.0


def test_healthy_scratch_stays_out():
    assert tl.expected_talent({"star"}, {"bench"}, {}, set(), WORTH)[0] == 8.0


def test_roster_reads_strictly_earlier_games_and_the_latest_team():
    rows = [("g1", "2026-01-01", "AAA", "star", 30), ("g1", "2026-01-01", "AAA", "mate", 30),
            ("g1", "2026-01-01", "AAA", "traded", 30), ("g2", "2026-01-03", "AAA", "mate", 30),
            ("g2", "2026-01-03", "AAA", "bench", 0), ("x1", "2026-01-03", "BBB", "traded", 20),
            ("g3", "2026-01-05", "AAA", "star", 33)]
    box = pd.DataFrame(rows, columns=["game_id", "date", "team", "player_id", "minutes"])
    box["date"] = pd.to_datetime(box["date"])
    f = tl.roster(box)
    assert f("AAA", pd.Timestamp("2026-01-05")) == ("g2", {"mate"}, {"star"})
    assert f("AAA", pd.Timestamp("2026-01-01")) is None
    assert f("AAA", pd.Timestamp("2026-01-02"))[2] == set()
