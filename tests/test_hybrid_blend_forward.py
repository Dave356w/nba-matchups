"""H7 + lock price blend shadow record (docs/hybrid_blend_forward_registration.md)."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import analysis
import hybrid_forward as hf
import ledger
import report
from research import hybrid_blend_forward as bf

ROOT = Path(__file__).resolve().parents[1]


def games(n=60, start='2026-12-30', season=2027, stage='established', seed=1, prefix='g'):
    """Matching hybrid rows and ledger rows, five games a slate."""
    rng = np.random.default_rng(seed)
    day = [(pd.Timestamp(start) + pd.Timedelta(days=i // 5)).strftime('%Y-%m-%d') for i in range(n)]
    q = rng.uniform(.25, .75, n)
    rows = pd.DataFrame({c: [np.nan] * n for c in hf.COLUMNS}).astype(object).assign(
        game_id=[f'{prefix}{i}' for i in range(n)], version=hf.VERSION, slate_date=day, season=season, stage=stage,
        lock_snapshot_utc=[f'{d}T19:30:00Z' for d in day], home='BOS', away='NYK',
        p_h7=np.clip(q + rng.normal(0, .06, n), .05, .95), lock_p_home=np.clip(q + rng.normal(0, .06, n), .05, .95),
        lock_q_home=q, lock_home_ml=-120.0, lock_away_ml=100.0)
    native = pd.DataFrame({c: [np.nan] * n for c in ledger.COLUMNS}).astype(object).assign(
        game_id=rows.game_id, basis='native', season=season, slate_date=day, lock_snapshot_utc=rows.lock_snapshot_utc,
        home_won=(rng.random(n) < q).astype(float), home_pts=110.0, away_pts=100.0,
        close_q_home=np.clip(q + .01, .01, .99))
    return rows, native


def save(tmp_path, rows):
    for season, part in rows.groupby('season'):
        part[hf.COLUMNS].to_csv(hf.path_for('rows', int(season), tmp_path), index=False)


def test_terms_match_the_registration():
    text = (ROOT / 'docs' / 'hybrid_blend_forward_registration.md').read_text()
    assert bf.VERSION in text and f'Registered {bf.REGISTERED}' in text
    assert f'**Start slate: {bf.START_SLATE}**' in text and '+ 0.40 x' in text and bf.W == 0.40


def test_estimate_is_the_registered_formula_and_ignores_shrink_w(monkeypatch):
    rows, native = games(5)
    monkeypatch.setattr(analysis, 'SHRINK_W', 0.9)
    d = bf.graded(bf.population(rows), native)
    p, q = d.p_h7.to_numpy(float), d.lock_q_home.to_numpy(float)
    z = np.log(q / (1 - q)) + .4 * (np.log(p / (1 - p)) - np.log(q / (1 - q)))
    assert np.allclose(d.p_blend, 1 / (1 + np.exp(-z)))


def test_population_leaves_out_earlier_captures_voids_openers_and_unpriced():
    rows, _ = games(12)
    rows.loc[0, 'slate_date'] = '2026-12-29'
    rows.loc[1, 'lock_snapshot_utc'] = bf.REGISTERED
    rows.loc[2, 'game_id'] = next(iter(analysis.VOID_LOCKS))
    rows.loc[3, 'stage'] = 'opening'
    rows.loc[4, 'lock_away_ml'] = np.nan
    rows.loc[5, 'lock_q_home'] = np.nan
    rows.loc[6, 'version'] = 'other'
    assert list(bf.population(rows).game_id) == [f'g{i}' for i in range(7, 12)]


def test_missing_capture_is_counted_and_neutral_site_is_not():
    rows, native = games(6)
    missed = pd.DataFrame([dict(game_id='g0', reason='neutral site'), dict(game_id='g1', reason='no projections')])
    assert bf.not_captured(native, rows.iloc[2:-1], missed) == 2     # g1 and the silent g5


def test_later_prices_and_forecasts_never_replace_a_lock_value():
    rows, native = games(20)
    a = bf.graded(bf.population(rows), native)
    later = native.assign(close_q_home=.9, lock_q_home=.9, lock_p_home=.9, tlock_q_home=.9, tlock_p_home=.9)
    b = bf.graded(bf.population(rows), later)
    assert np.array_equal(a.p_blend, b.p_blend) and np.array_equal(a.lock_q_home, b.lock_q_home)


def test_stages_and_seasons_stay_apart_and_only_the_decision_pool_joins_seasons(tmp_path):
    a, na = games(40)
    b, nb = games(40, stage='early', prefix='e')
    c, nc_ = games(40, start='2027-12-01', season=2028, prefix='n')
    save(tmp_path, pd.concat([a, b, c]))
    native = pd.concat([na, nb, nc_], ignore_index=True)
    assert bf.report(native, tmp_path, tmp_path / 'out') == 120
    text = (tmp_path / 'out' / 'RESULTS.md').read_text()
    heads = [x[3:] for x in text.splitlines() if x.startswith('## ')]
    assert heads == ['2026-27 · Games 10+', '2026-27 · Games 1–9', '2027-28 · Games 10+',
                     'Decision pool · games 10+, 2026-27 and 2027-28']
    assert '80 games.' in text.split('## Decision pool')[1]
    assert 'decide nothing' in text and 'supports' not in text and 'ROI' not in text


def test_decision_waits_for_both_seasons_and_all_grades(monkeypatch):
    a, na = games(40)
    assert bf.decision(bf.population(a), na).startswith('not due')
    b, nb = games(40, start='2027-12-01', season=2028, prefix='n')
    early, ne = games(5, start='2027-12-01', season=2028, stage='early', prefix='e')
    pop, native = bf.population(pd.concat([a, b, early])), pd.concat([na, nb, ne], ignore_index=True)
    pending = native.assign(home_won=native.home_won.where(native.game_id.ne('n3')))
    assert '1 captured games are ungraded' in bf.decision(pop, pending)
    for ci, word in (((-.01, -.02, -.001), 'supports'), ((.01, .001, .02), 'contradicts'), ((0, -.1, .1), 'inconclusive')):
        monkeypatch.setattr(hf, 'paired', lambda *a, ci=ci: ci)
        got = bf.decision(pop, native)
        assert got.startswith(word) and got.endswith('80 games')


def test_movement_recovers_a_known_slope():
    rows, native = games(200)
    d = bf.graded(bf.population(rows), native)
    logit = lambda p: np.log(p / (1 - p))   # noqa: E731
    noise = np.random.default_rng(0).normal(0, .001, len(d))
    d['close_q_home'] = 1 / (1 + np.exp(-(logit(d.lock_q_home) + .3 * (logit(d.p_h7) - logit(d.lock_q_home)) + noise)))
    b, se, n = bf.movement(d)
    assert b == pytest.approx(.3, abs=.002) and 0 < se < .001 and n == 200
    assert np.isnan(bf.movement(d.head(10))[0])


def test_empty_record_and_failures_never_stop_the_build(tmp_path, monkeypatch):
    _, native = games(3)
    assert bf.report(native, tmp_path, tmp_path) == 0
    assert 'No graded games yet' in (tmp_path / 'RESULTS.md').read_text()
    assert len(bf.summary_lines(native, tmp_path)) == 2
    monkeypatch.setattr(hf, 'read_all', lambda *a: 1 / 0)
    said = []
    bf.update(native, said.append, tmp_path, tmp_path)
    assert said[0].startswith('::warning::')
    assert 'unavailable (ZeroDivisionError' in report.hybrid_blend_block(native)[0]
