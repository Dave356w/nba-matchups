"""Hybrid shadow record (docs/hybrid_forward_registration.md)."""
import re
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import build_site
import hybrid_forward as hf
import ledger

ROOT = Path(__file__).resolve().parents[1]
TIP = datetime(2027, 1, 11, 0, 0, tzinfo=timezone.utc)
DAY = '2027-01-10'
X = dict(zip(hf.COMPOSITE, (5.0, 1.0, .5, -1.0, 2.0, .3, 1.5, -.7)))
VALUE = {'home a': 4.0, 'away b': 2.0}


def scored(gid='g1', **kw):
    return {**dict(game_id=gid, slate_date=DAY, season=2027, tip_utc=ledger.fmt_utc(TIP), home='BOS', away='NYK',
                   gp_home=30, gp_away=31, model_tag='x_margin_avail_v11', p_home=.61, delta=5.0, pre_book='dk',
                   pre_home_ml=-150.0, pre_away_ml=130.0, pre_q_home=.58, stale_logs='', hybrid=dict(X)), **kw}


def projections(minutes=30.0):
    rows = [dict(sleeper_id=f'{t}{i}', name=f'{n} {"abcdefgh"[i]}', date=DAY, team=t, opp=o, sleeper_game_id='s', minutes=minutes,
                 pts=14.0 + (t == 'BOS'), injury_status='', injury_body_part='')
            for t, o, n in (('BOS', 'NYK', 'home'), ('NYK', 'BOS', 'away')) for i in range(8)]
    p = pd.DataFrame(rows)
    for c in ('reb', 'ast', 'stl', 'blk', 'to', 'tpm', 'dd', 'td'):
        p[c] = 0.0
    return p


def past():
    """One graded earlier game and its last pregame Sleeper snapshot."""
    row = {c: np.nan for c in ledger.COLUMNS}
    row.update(game_id='old', slate_date='2027-01-05', season=2027, basis='native', home='NYK', away='BOS',
               home_pts=120.0, away_pts=100.0, home_won=1.0)
    saved = pd.DataFrame([dict(game_id='old', kind=k, team=t, minutes='240', pts=p)
                          for k, p in (('pre', '110'), ('first', '90')) for t in ('NYK', 'BOS')])
    return pd.DataFrame([row])[ledger.COLUMNS], saved


def run(tmp_path, hours=4.9, native=None, rows=None, proj='default', delay=1):
    old, saved = past()
    at = TIP - timedelta(hours=hours)
    rows = rows or [scored()]
    led, _, _ = ledger.upsert_pregame(old if native is None else native, rows, now=at)
    proj = projections() if isinstance(proj, str) else proj
    if proj is not None:
        proj.attrs['fetched_utc'] = (at + timedelta(seconds=5)).isoformat()
    out = hf.capture(led, rows, proj, tmp_path, now=at + timedelta(minutes=delay), code_revision='c',
                     value=VALUE, saved=saved)
    return led, out


def test_constants_are_the_registered_ones():
    text = (ROOT / 'docs' / 'hybrid_forward_registration.md').read_text()
    label = {'constant': 'const'}
    seen = 0
    for name, *cells in re.findall(r'^\| (\w+) \| ([-\d.]*) ?\| ([-\d.]*) ?\| ([-\d.]*) ?\|$', text, re.M):
        for arm, cell in zip(('c0', 's1', 'h7'), cells):
            have = hf.SIGMA[arm] if name == 'sigma' else hf.COEF[arm].get(label.get(name, name))
            assert (float(cell) if cell else None) == have, (name, arm)
            seen += bool(cell)
    assert seen == 9 + 2 + 11 + 3
    assert str(hf.SIGMA['h1']) in text and hf.VERSION in text and hf.REGISTERED in text
    assert all(h in text for h in hf.PINNED.values())


def test_pinned_files_match_and_a_change_is_refused(monkeypatch):
    assert set(hf.pinned('hybrid_weights.json')) and set(hf.pinned('hybrid_q_rates.json'))
    monkeypatch.setitem(hf.PINNED, 'hybrid_weights.json', '0' * 64)
    with pytest.raises(ValueError):
        hf.pinned('hybrid_weights.json')


def test_capture_recomputes_and_validates(tmp_path):
    _, out = run(tmp_path)
    assert out == (1, 0) and hf.validate(tmp_path) == []
    r = hf.read_all('rows', tmp_path).iloc[0]
    assert r.stage == 'established' and float(r.s_raw) == 8.0 and int(r.history_games) == 1
    assert float(r.s_tal) == pytest.approx(30 / 48 * (4 - 2))
    # NYK beat its projection by 20 at home on the earlier slate, so NYK is marked up
    assert float(r.s_adj) < float(r.s_raw)
    assert float(r.margin_h1) == pytest.approx((float(r.margin_c0) + float(r.margin_s1)) / 2)


def test_write_once_and_the_tip_lock_never_replaces_it(tmp_path):
    led, _ = run(tmp_path)
    before = {p.name: p.read_bytes() for p in tmp_path.iterdir()}
    led, out = run(tmp_path, hours=1, native=led, rows=[scored(p_home=.9, hybrid={k: 0.0 for k in X})])
    assert pd.notna(led[led.game_id.eq('g1')].iloc[0].tlock_snapshot_utc)
    assert out == (0, 0) and before == {p.name: p.read_bytes() for p in tmp_path.iterdir()}


def test_no_capture_before_the_lock_or_after_its_build(tmp_path):
    led, out = run(tmp_path, hours=6)
    assert out == (0, 0) and not list(tmp_path.iterdir())
    _, out = run(tmp_path, delay=30)
    assert out == (0, 1) and 'build that took the lock' in hf.read_all('missed', tmp_path).reason[0]


@pytest.mark.parametrize('kw, proj, reason', [
    ({}, None, 'Sleeper'),
    ({}, projections(20.0), '200-280'),
    (dict(hybrid={'missed': 'route base'}), 'default', 'route base'),
    (dict(hybrid={**X, 'talent_diff': float('nan')}), 'default', 'talent_diff')])
def test_missing_input_saves_no_row_and_is_never_backfilled(tmp_path, kw, proj, reason):
    _, out = run(tmp_path, rows=[scored(**kw)], proj=proj)
    assert out == (0, 1) and not len(hf.read_all('rows', tmp_path))
    assert reason in hf.read_all('missed', tmp_path).reason[0]
    assert run(tmp_path)[1] == (0, 0)


def test_nothing_before_the_start_slate(tmp_path, monkeypatch):
    monkeypatch.setattr(hf, 'START_SLATE', '2027-01-11')
    assert run(tmp_path)[1] == (0, 0)


def test_no_price_enters_an_estimate(tmp_path):
    run(tmp_path / 'a')
    run(tmp_path / 'b', rows=[scored(pre_home_ml=300.0, pre_away_ml=-400.0, pre_q_home=.24, p_home=.2)])
    a, b = (hf.read_all('rows', tmp_path / k).iloc[0] for k in 'ab')
    same = [c for c in hf.COLUMNS if c in hf.INPUTS or c.startswith(('margin_', 'p_'))]
    assert (a[same] == b[same]).all() and a.lock_q_home != b.lock_q_home


def test_history_reads_only_earlier_slates_and_the_last_pregame_snapshot():
    native, saved = past()
    later = native.assign(game_id='new', slate_date=DAY)
    saved = pd.concat([saved, saved.assign(game_id='new')])
    h = hf.history(pd.concat([native, later]), saved, 2027, DAY)
    assert list(h.slate_date) == ['2027-01-05'] and h.residual[0] == 20.0
    with pytest.raises(ValueError):
        hf.team_term(h, 'BOS', 'NYK', '2027-01-05')


def test_validation_catches_edits(tmp_path):
    run(tmp_path)
    path = hf.path_for('rows', 2027, tmp_path)
    text = path.read_text()
    p = hf.read_all('rows', tmp_path).p_h7[0]
    path.write_text(text.replace(p, '0.5'))
    assert any('estimates' in e for e in hf.validate(tmp_path))
    path.write_text(text)
    players = hf.path_for('players', 2027, tmp_path)
    players.write_text(players.read_text().replace('home a,30.0', 'home a,31.0'))
    assert any('player rows' in e for e in hf.validate(tmp_path))


def test_inputs_match_the_production_scorer(monkeypatch):
    """The hybrid's eight inputs, put through the report-route model, give the
    production margin: same features, computed the same way."""
    rng = np.random.default_rng(3)
    logs = {}
    for t, o in (('BOS', 'NYK'), ('NYK', 'BOS')):
        d = pd.DataFrame({c: rng.integers(20, 45, 14).astype(float) for c in build_site.nc.COLS + build_site.nc.X3})
        d['date'], d['opp'], d['home'] = pd.date_range('2026-12-10', periods=14, freq='2D'), o, t == 'BOS'
        logs[t] = d
    weights, model = build_site.load_model()
    avail = build_site.load_avail()
    terms = dict(av_min=.4, av_bpm=-1.2)
    talent = lambda tm, date: 3.0 if tm == 'BOS' else 1.0  # noqa: E731
    opening = pd.Timestamp('2026-10-20')
    row = build_site.score_game(logs, 'BOS', 'NYK', DAY, weights, model, avail_model=avail, avail=terms,
                                opening=opening, talent=talent)
    x = hf.composite_inputs(logs, 'BOS', 'NYK', DAY, weights, None, opening, talent, terms)
    margin = avail['intercept'] + sum(c * x[f] for f, c in zip(avail['features'], avail['coef']))
    assert row['margin_home'] == round(margin, 2)


def test_slate_inputs_never_raise():
    game = dict(neutral_site=False)
    row = dict(scored(), route='avail')
    assert 'failed' in hf.slate_inputs(row, game, object(), {}, None, None)['missed']
    assert hf.slate_inputs(row, dict(neutral_site=True), None, {}, None, None) == {'missed': 'neutral site'}
    assert hf.slate_inputs(dict(row, route='base'), game, object(), {}, None, None) == {'missed': 'route base'}
    assert hf.slate_inputs(dict(row, gp_home=0), game, object(), {}, None, None) == {'missed': 'opening game'}


def test_report_keeps_stages_apart_and_pools_only_the_decision_games(tmp_path):
    def games(season, stage, n):
        return pd.DataFrame([dict(season=season, stage=stage, slate_date=f'{season}-01-{1 + i % 5:02d}') for i in range(n)])
    one = pd.concat([games(2027, 'established', 6), games(2027, 'early', 3)])
    assert [(k, len(v)) for k, v in hf.groups(one)] == [('2026-27 · Games 10+', 6), ('2026-27 · Games 1–9', 3)]
    both = pd.concat([one, games(2028, 'established', 4), games(2029, 'established', 9)])
    assert len(dict(hf.groups(both))['Decision pool · games 10+, 2026-27 and 2027-28']) == 10


def test_report_grades_from_the_ledger(tmp_path):
    led, _ = run(tmp_path)
    assert hf.report(led, tmp_path, tmp_path / 'out') == 0
    i = led.index[led.game_id.eq('g1')][0]
    for c, v in dict(home_won=1.0, home_pts=110.0, away_pts=100.0, close_q_home=.6).items():
        led.loc[i, c] = v
    assert hf.report(led, tmp_path, tmp_path / 'out') == 1
    text = (tmp_path / 'out' / 'RESULTS.md').read_text()
    assert 'H7 − C0 (co-primary)' in text and 'decides nothing' in text
    assert any('graded 1' in line for line in hf.summary_lines(led, tmp_path))


def test_update_never_raises(tmp_path, monkeypatch):
    said = []
    monkeypatch.setattr(hf, 'capture', lambda *a, **k: 1 / 0)
    hf.update(pd.DataFrame(), [], None, said.append, tmp_path, tmp_path)
    assert '::warning::' in said[0]
