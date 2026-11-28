"""Input fixes inp2 (CLAUDE.md, registered 2026-11-28).

Returning players read season y - 2's BPM, report names get a loose match on
the same team, and a neutral-site game is scored without the home intercept.
Model files without "inputs": "inp2" score exactly as before.
"""
import numpy as np
import pandas as pd
import pytest

import build_site as bs
import market
import player_availability as pav
from test_v8 import teams
from test_v9 import MBASE, MAVAIL

V11 = {**MBASE, "version": 11}
V11_INP2 = {**V11, "inputs": pav.INP2}
AV11_INP2 = {**MAVAIL, "version": 11, "report_names": pav.SPLIT_SUFFIX,
             "inputs": pav.INP2}


# ------------------------------------------------- returning players ----
def test_fallback_fills_only_players_missing_last_season():
    last = {"a": (1.0, 2000.0, 70.0)}
    before = {"a": (9.0, 2000.0, 70.0), "damian lillard": (4.0, 2093.0, 58.0)}
    out = pav.with_fallback(last, before, aliases={})
    assert out["a"] == (1.0, 2000.0, 70.0)            # last season wins
    assert out["damian lillard"] == (4.0, 2093.0, 58.0)
    assert pav.with_fallback(last, None, aliases={}) == last


def test_alias_maps_the_espn_name_to_the_bbr_row():
    out = pav.with_fallback({"ron holland": (-3.0, 1500.0, 80.0)}, {})
    assert out["ronald holland"] == out["ron holland"]
    assert pav.norm_name("Ronald Holland II") == "ronald holland"


def test_returning_player_has_value_and_role():
    box = pd.DataFrame(dict(game_id="g", date=pd.Timestamp("2026-10-22"), team="POR",
                            player_id=["1"], name=["Damian Lillard"], minutes=[30.0]))
    old, _, _ = pav.player_values(box, {})
    new, _, _ = pav.player_values(box, pav.with_fallback({}, {"damian lillard":
                                                              (4.0, 2093.0, 58.0)}))
    assert old["1"] == 0.0                              # replacement level before
    assert new["1"] == pytest.approx(-2 + 6.0 * 2093 / 2593 + 2)


def test_last_bpm_reads_two_seasons_only_with_inp2(monkeypatch):
    seen = []

    def load(y):
        seen.append(y)
        return {"p": (float(y), 1.0, 1.0)} if y == 2025 else {"q": (0.0, 1.0, 1.0)}
    monkeypatch.setattr(pav, "load_bpm", load)
    assert pav.last_bpm(2027) == {"q": (0.0, 1.0, 1.0)} and seen == [2026]
    seen.clear()
    out = pav.last_bpm(2027, inp2=True)
    assert seen == [2026, 2025] and set(out) == {"p", "q"}


# ---------------------------------------------------- report names ------
BOX = pd.DataFrame(dict(
    team=["LAC", "POR", "BOS", "BOS", "MIL"], player_id=["1", "2", "3", "4", "5"],
    name=["Yanic Konan Niederhauser", "Yang Hansen", "Chris Cenac Jr.", "Jaylen Brown",
          "Kevin Porter Jr."]))


def test_loose_match_recovers_the_three_2026_27_misses():
    names = pav.report_index(BOX)
    cases = [("LAC", "Niederhauser,YanicKonan", "1"), ("POR", "Yang,Hansen", "2"),
             ("BOS", "CenacJr.,Christopher", "3")]
    for code, raw, pid in cases:
        assert pav.report_pid(names, code, raw, split=True) is None
        assert pav.report_pid(names, code, raw, split=True, loose=True) == pid


def test_loose_match_stays_on_the_team_and_needs_one_candidate():
    names = pav.report_index(BOX)
    # same name on another team: no match
    assert pav.report_pid(names, "ORL", "PorterJr.,Kevin", True, True) is None
    two = pav.report_index(pd.DataFrame(dict(team="BOS", player_id=["1", "2"],
                                             name=["Chris Smith", "Christian Smith"])))
    assert pav.report_pid(two, "BOS", "Smith,Chris", True, True) == "1"   # exact
    assert pav.report_pid(two, "BOS", "Smith,Ch", True, True) is None     # ambiguous
    # an exact match is never replaced
    assert pav.report_pid(names, "BOS", "Brown,Jaylen", True, True) == "4"


def test_od_present_loose_counts_a_listed_out_player():
    rep = pd.DataFrame(dict(game_date="11/13/2026", matchup="LAC@POR",
                            team="LA Clippers", player=["Niederhauser,YanicKonan"],
                            status=["Out"]))
    old = pav.od_present(rep, BOX, "g", {"LAC", "POR"}, "2026-11-13", split=True)
    new = pav.od_present(rep, BOX, "g", {"LAC", "POR"}, "2026-11-13", split=True,
                         loose=True)
    assert old == {} and new == {("g", "1"): 0.0}


# ---------------------------------------------------- tags ---------------
def test_inp2_tags_continue_the_v11_family():
    assert bs.model_tag(V11) == bs.MODEL_TAG_V11                      # unchanged
    assert bs.model_tag(V11_INP2) == bs.MODEL_TAG_V11_INP2
    assert bs.model_tag(AV11_INP2, avail=True) == bs.MODEL_TAG_V11_INP2_AVAIL
    assert bs.MODEL_TAG_V11_INP2 == \
        "fourfactors_hl25_b2b_fade10_phase_luck_talent_ft_orbpct_rookies_inp2_margin_v11"
    assert bs.MODEL_TAG_V11_INP2_AVAIL == ("fourfactors_hl25_b2b_fade10_phase_luck_talent_"
                                           "ft_orbpct_rookies_qweight_sfx_inp2_margin_avail_v11")
    tags = (bs.INP2_BASE_TAGS + bs.INP2_NEUTRAL_TAGS + bs.INP2_AVAIL_TAGS)
    assert all(t.endswith("_v11") and "_inp2_" in t for t in tags)
    assert bs.active_tags(V11_INP2, AV11_INP2) == [
        bs.MODEL_TAG_V11_INP2, bs.MODEL_TAG_V11_INP2_AVAIL,
        bs.MODEL_TAG_V11_INP2_NEUTRAL, bs.MODEL_TAG_V11_INP2_NEUTRAL_AVAIL]
    for tag, want in ((bs.MODEL_TAG_V11_INP2, "base"),
                      (bs.nsite_tag(bs.MODEL_TAG_V11_INP2), "base"),
                      (bs.MODEL_TAG_V11_INP2_AVAIL, "avail"),
                      (bs.nsite_tag(bs.MODEL_TAG_V11_INP2_AVAIL), "avail"),
                      (bs.MODEL_TAG_V11_INP2_NEUTRAL, "neutral"),
                      (bs.MODEL_TAG_V11_INP2_NEUTRAL_AVAIL, "neutral")):
        assert bs.route(dict(p_home=0.6, model_tag=tag), V11_INP2) == want


# ---------------------------------------------------- neutral sites -----
def test_scoreboard_reads_the_neutral_site_flag():
    js = {"events": [{"id": "1", "date": "2026-12-12T22:00Z", "competitions": [{
        "neutralSite": True, "competitors": [
            {"homeAway": "home", "team": {"abbreviation": "NY"}, "score": "0"},
            {"homeAway": "away", "team": {"abbreviation": "ORL"}, "score": "0"}]}]}]}
    assert market.parse_scoreboard(js)[0]["neutral_site"] is True
    del js["events"][0]["competitions"][0]["neutralSite"]
    assert market.parse_scoreboard(js)[0]["neutral_site"] is False


def test_neutral_site_drops_the_home_edge_only_for_inp2_files(weights):
    cur, prior = teams(30)
    kw = dict(prior_logs=prior, opening="2026-10-21", talent=lambda t, d: 0.0)
    home = bs.score_game(cur, "A", "B", "2026-12-12", weights, V11_INP2, **kw)
    ns = bs.score_game(cur, "A", "B", "2026-12-12", weights, V11_INP2, neutral_site=True, **kw)
    old = bs.score_game(cur, "A", "B", "2026-12-12", weights, V11, neutral_site=True, **kw)
    assert home["model_tag"] == bs.MODEL_TAG_V11_INP2
    assert ns["model_tag"] == bs.nsite_tag(bs.MODEL_TAG_V11_INP2)
    assert ns["margin_home"] == np.round(home["margin_home"] - V11_INP2["intercept"], 2)
    assert ns["p_home"] < home["p_home"]
    # a file fitted before inp2 ignores the flag
    assert old["model_tag"] == bs.MODEL_TAG_V11 and old["margin_home"] == home["margin_home"]
    # swapping the teams at a neutral site mirrors the margin
    sw = bs.score_game(cur, "B", "A", "2026-12-12", weights, V11_INP2, neutral_site=True, **kw)
    assert abs(sw["margin_home"] + ns["margin_home"]) <= 0.011


def test_flag_survives_the_per_slate_refit():
    assert pav.is_inp2(pav.refit(AV11_INP2, None)) and not pav.is_inp2(MAVAIL)
