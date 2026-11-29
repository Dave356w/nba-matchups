"""Tip lock (CLAUDE.md amendment, registered 2026-11-29): the tracked pick is
the last valid snapshot within 2 h of tip, with the 5 h lock as fallback."""
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd

import analysis
import build_site
import cell_forward
import ledger

TIP = "2026-12-01T00:30Z"
TIP_DT = datetime(2026, 12, 1, 0, 30, tzinfo=timezone.utc)
TAG = build_site.MODEL_TAG_V11_INP2_AVAIL


def row(**kw):
    r = dict(game_id="501", slate_date="2026-11-30", season=2027, tip_utc=TIP,
             model_tag=TAG, home="GSW", away="UTA", gp_home=20, gp_away=20, delta=5.0,
             p_home=0.62, lean="GSW", p_lean=0.62, pre_book="dk", pre_home_ml=-150,
             pre_away_ml=130, pre_q_home=0.57983, pre_spread=-3.5,
             pre_home_spread_odds=-110, pre_away_spread_odds=-110)
    r.update(kw)
    return r


def at(hours):
    return TIP_DT - timedelta(hours=hours)


def snapshots():
    led, _, _ = ledger.upsert_pregame(ledger.empty(), [row(p_home=0.60)], now=at(6))
    led, _, _ = ledger.upsert_pregame(led, [row(p_home=0.62)], now=at(4.5))     # 5 h lock
    led, _, _ = ledger.upsert_pregame(led, [row(p_home=0.64)], now=at(1.5))     # tip lock
    led, _, _ = ledger.upsert_pregame(led, [row(p_home=0.40, pre_home_ml=140,
                                                pre_away_ml=-160, pre_q_home=0.40323)],
                                      now=at(0.3))                              # rewrites it
    return led


# ---------------------------------------------------------------- ledger --
def test_tip_lock_is_the_last_valid_snapshot_within_two_hours():
    led = snapshots()
    r = led.iloc[0]
    assert r["lock_p_home"] == 0.62                       # the 5 h lock, write-once
    assert r["tlock_p_home"] == 0.40 and r["tlock_home_ml"] == 140
    assert r["tlock_snapshot_utc"] == ledger.fmt_utc(at(0.3))
    assert r["tlock_model_tag"] == TAG and r["tlock_book"] == "dk"
    assert r["tlock_spread"] == -3.5


def test_tip_lock_waits_for_the_window_and_skips_stale_or_unpriced_snapshots():
    led, _, _ = ledger.upsert_pregame(ledger.empty(), [row()], now=at(3))
    assert pd.isna(led["tlock_snapshot_utc"].iloc[0])          # outside the 2 h window
    led, _, _ = ledger.upsert_pregame(led, [row(p_home=0.66)], now=at(1.0))
    led, _, _ = ledger.upsert_pregame(led, [row(p_home=0.30, stale_logs="UTA")], now=at(0.5))
    led, _, _ = ledger.upsert_pregame(led, [row(p_home=0.31, pre_q_home=np.nan)], now=at(0.4))
    assert led["tlock_p_home"].iloc[0] == 0.66                # neither replaced it
    # a row first seen inside the window gets both locks at once
    new, _, _ = ledger.upsert_pregame(ledger.empty(), [row()], now=at(1))
    assert new["lock_p_home"].iloc[0] == new["tlock_p_home"].iloc[0] == 0.62


def test_tip_lock_freezes_at_tip_and_grading_never_writes_it():
    led = snapshots()
    after, acc, rej = ledger.upsert_pregame(led, [row(p_home=0.9)], now=TIP_DT)
    assert not acc and after["tlock_p_home"].iloc[0] == 0.40
    assert not set(ledger.TLOCK_COLUMNS) & set(ledger.GRADE_COLUMNS)
    assert not set(ledger.TLOCK_COLUMNS) & set(ledger.PREGAME_COLUMNS)
    assert ledger.COLUMNS[-len(ledger.TLOCK_COLUMNS):] == ledger.TLOCK_COLUMNS
    assert ledger.PRE_TLOCK_COLUMNS + ledger.TLOCK_COLUMNS == ledger.COLUMNS


# ---------------------------------------------------------------- records --
def test_tracked_view_reads_the_tip_lock_from_the_switch_slate():
    led = snapshots()
    old = led.assign(slate_date="2026-11-29")
    gone = led.copy()
    gone[ledger.TLOCK_COLUMNS] = np.nan
    T = analysis.tracked_locks(pd.concat([led, old.assign(game_id="502"),
                                          gone.assign(game_id="503")], ignore_index=True))
    by = T.set_index("game_id")
    assert by.loc["501", "lock_timing"] == "tip" and by.loc["501", "lock_p_home"] == 0.40
    assert by.loc["501", "lock5_p_home"] == 0.62               # the 5 h lock kept beside it
    assert by.loc["502", "lock_timing"] == "5 h" and by.loc["502", "lock_p_home"] == 0.62
    assert by.loc["503", "lock_timing"] == "5 h fallback" and by.loc["503", "lock_p_home"] == 0.62
    assert analysis.tracked_locks(T) is T                      # idempotent
    assert led["lock_p_home"].iloc[0] == 0.62                  # nothing written back
    counts = analysis.lock_timing_counts(pd.concat([led, gone.assign(game_id="503")],
                                                   ignore_index=True))
    assert counts == {"tip": 1, "5 h fallback": 1}


def test_ml_prediction_reads_the_tracked_lock_and_the_cell_record_the_five_hour_one():
    T = analysis.tracked_locks(snapshots())
    pred = analysis.model_predictions(T)
    assert len(pred) == 1 and pred["prediction"].iloc[0] == "UTA"    # tip lock: 40% home
    # the cell ROI log and the card's cell record stay on the 5 h lock
    view = cell_forward.lock_view(T.iloc[0])
    assert view is not None and view["p_home"] == 0.62
    assert cell_forward.five_hour(T.iloc[0], "lock_snapshot_utc") == ledger.fmt_utc(at(4.5))
    # the raw ledger reads the same 5 h values
    assert cell_forward.lock_view(snapshots().iloc[0])["p_home"] == 0.62


def test_validator_accepts_the_tip_lock_and_flags_one_outside_its_window(tmp_path):
    import validate_data_files as vdf
    led = snapshots()
    p = tmp_path / "led.csv"
    led.to_csv(p, index=False)
    assert vdf.ledger_cross_errors(str(p))[0] == []
    led.loc[0, "tlock_snapshot_utc"] = ledger.fmt_utc(at(2.5))
    led.to_csv(p, index=False)
    assert any("tip lock outside" in e for e in vdf.ledger_cross_errors(str(p))[0])


# ---------------------------------------------------------------- pages ---
def _card(led, built):
    from public_site import PublicSite
    site = PublicSite(build_site, led, "2026-11-30", "built")
    site.built_utc = pd.Timestamp(built)
    tracked = site.native.set_index("game_id")
    return site.card(tracked.loc["501"].rename("501").to_frame().T.reset_index(names="game_id").iloc[0])


def test_cards_say_the_pick_moves_until_tip_then_lock():
    led = snapshots()
    before = _card(led, at(0.2))
    assert "Current pick, freezes at tip: UTA" in before and "updates until tip" in before
    assert "data-lock-timing='tip'" in before
    # the cell record stays on the 5-hour lock
    assert "At the 5-hour lock" in before
    gone = led.copy()
    gone[ledger.TLOCK_COLUMNS] = np.nan
    waiting = _card(gone, at(3))
    assert "Pick so far: GSW" in waiting and "replaced by the last snapshot within 2 hours" in waiting
    done = _card(gone, TIP_DT + timedelta(minutes=5))
    assert "Locked pick: GSW" in done and "no snapshot within 2 hours of tip" in done



def test_guide_and_today_state_the_tip_lock_once_dated():
    from public_site import PublicSite
    site = PublicSite(build_site, snapshots(), "2026-11-30", "built")
    guide = site.guide_page()
    assert "last valid priced snapshot taken within 2 hours of tip" in guide
    assert "from November 30, 2026 picks lock at tip" in guide
    assert "Picks freeze at tip" in site.today_page()
