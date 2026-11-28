"""Data cross-checks (input fixes inp2 amendment, CLAUDE.md 2026-11-28)."""
import pandas as pd

import validate_data_files as vdf


def _box(tmp_path, margins=(5.0, -5.0), homes=(True, False), mins=(240.0, 240.0)):
    p = tmp_path / "nba_box_2027.csv"
    pd.DataFrame(dict(game_id="g1", date="2026-11-01", team=["A", "B"], opp=["B", "A"],
                      home=list(homes), margin=list(margins), player_id=["1", "2"],
                      name=["x", "y"], minutes=list(mins), pm=0.0)).to_csv(p, index=False)
    return str(p)


def test_box_mirror_and_one_home_team(tmp_path):
    assert vdf.box_cross_errors(_box(tmp_path)) == ([], [])
    assert vdf.box_cross_errors(_box(tmp_path, margins=(5.0, -4.0)))[0]
    assert vdf.box_cross_errors(_box(tmp_path, homes=(True, True)))[0]
    errs, notes = vdf.box_cross_errors(_box(tmp_path, mins=(0.0, 240.0)))
    assert not errs and "1 team-game" in notes[0]


def _ledger(tmp_path, **over):
    row = dict(game_id="g1", tip_utc="2026-11-02T00:00Z", home_pts=110, away_pts=100,
               home_won=1.0, lock_snapshot_utc="2026-11-01T20:00:00Z",
               lock_home_ml=-150, lock_away_ml=130, lock_q_home=0.57983,
               lock_spread=-3.5, close_home_ml=-150, close_away_ml=130,
               close_q_home=0.57983, close_spread=-3.5)
    row.update(over)
    p = tmp_path / "ledger.csv"
    pd.DataFrame([row]).to_csv(p, index=False)
    return str(p)


def test_clean_ledger_passes(tmp_path):
    assert vdf.ledger_cross_errors(_ledger(tmp_path)) == ([], [])


def test_each_ledger_invariant_is_caught(tmp_path):
    for over in (dict(lock_q_home=0.6), dict(home_won=0.0),
                 dict(lock_snapshot_utc="2026-11-02T00:30:00Z"),
                 dict(lock_snapshot_utc="2026-11-01T18:00:00Z"),
                 dict(close_spread=4.5)):
        errs, _ = vdf.ledger_cross_errors(_ledger(tmp_path, **over))
        assert errs, over


def test_pickem_spread_and_odd_overround_are_notes_only(tmp_path):
    errs, notes = vdf.ledger_cross_errors(_ledger(tmp_path, close_spread=1.5))
    assert errs == [] and notes == []
    errs, notes = vdf.ledger_cross_errors(_ledger(tmp_path, open_home_ml=-305,
                                                  open_away_ml=-305))
    assert errs == [] and "open overround" in notes[0]


def test_build_mode_only_warns(monkeypatch, capsys):
    monkeypatch.setattr(vdf, "cross_check_errors", lambda: (["bad thing"], []))
    monkeypatch.setattr(vdf, "shadow_errors", lambda: [])
    monkeypatch.setattr(vdf, "cell_forward_errors", lambda: [])
    for name in ("check", "check_injuries", "check_ou_rescore", "check_ou3_rescore",
                 "check_sleeper", "check_yahoo", "check_box", "check_pre_box"):
        monkeypatch.setattr(vdf, name, lambda *a, **k: [])
    monkeypatch.setattr(vdf.os.path, "exists", lambda p: False)
    assert vdf.main(["--shadow-warn"]) == 0
    assert "::warning::CROSS bad thing" in capsys.readouterr().out
    assert vdf.main([]) == 1
