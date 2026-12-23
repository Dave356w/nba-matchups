"""Public Hybrid test page (docs/hybrid_forward_registration.md, public tab amendment)."""
import re

import numpy as np
import pandas as pd
import pytest

import analysis
import build_site
import hybrid_forward as hf
import hybrid_page
import ledger


def record(tmp_path, n, graded=None, season=2027, gp=30, start='2026-12-23'):
    """n saved games, one a day, and the ledger rows that grade the first `graded`."""
    rng = np.random.default_rng(1)
    rows, native = [], []
    for i in range(n):
        day = str((pd.Timestamp(start) + pd.Timedelta(days=i)).date())
        gid = f'{season}{gp}{i:03d}'
        r = {c: '0' for c in hf.COLUMNS}
        r.update(game_id=gid, slate_date=day, tip_utc=f'{day}T23:00:00+00:00', season=str(season), home='BOS',
                 away='NYK', stage='established' if gp >= 10 else 'early', gp_home=gp, gp_away=gp,
                 lock_home_ml='-150', lock_away_ml='130')
        r.update({c: repr(float(rng.uniform(.3, .7))) for _, c in hybrid_page.FORECASTS})
        rows.append(r)
        g = {c: np.nan for c in ledger.COLUMNS}
        g.update(game_id=gid, slate_date=day, season=season, basis='native', home='BOS', away='NYK')
        if i < (n if graded is None else graded):
            g.update(home_won=float(i % 2), home_pts=100.0 + i % 2, away_pts=100.5)
        native.append(g)
    hf.rf.append(hf.path_for('rows', season, tmp_path), rows, hf.COLUMNS)
    return pd.DataFrame(native)[ledger.COLUMNS]


def show(tmp_path, native):
    return hybrid_page.page(build_site, 'built', native, data_dir=tmp_path)


def content(html):
    return html.split("id='main-content'")[1]


def test_empty_record_says_when_it_starts(tmp_path):
    html = show(tmp_path, ledger.empty())
    assert 'No games captured yet' in html and 'December 23, 2026' in html
    assert 'Nothing is decided until after the 2027-28 season' in html
    assert html.count("aria-current='page'") == 1


def test_pending_and_graded_games_are_listed(tmp_path):
    html = show(tmp_path, record(tmp_path, 3, graded=2))
    assert html.count("data-label='Game'") == 3 and html.count('Waiting</td>') == 1
    assert 'BOS won' in html and 'NYK won' in html
    assert 'Too few game days' in html and '% range' not in html


def test_intervals_from_ten_slates_match_the_record(tmp_path):
    native = record(tmp_path, 12)
    html = show(tmp_path, native)
    d = hf.graded(hf.read_all('rows', tmp_path), native)
    for _, a, b, level in hybrid_page.COMPARISONS:
        m, lo, hi = hf.paired(d, a, b, level)
        assert f'{m:+.4f}<small>{lo:+.4f} to {hi:+.4f}' in html
    assert html.count('97.5% range') == 2 and html.count('95% range') == 2


def test_stages_and_seasons_stay_separate(tmp_path):
    native = pd.concat([record(tmp_path, 4), record(tmp_path, 2, gp=5)])
    html = show(tmp_path, native)
    assert re.findall(r'data-hybrid-group><h2>([^<]+)', html) == ['2026-27 · Games 10+', '2026-27 · Games 1–9']
    assert '4 graded games' in html and '2 graded games' in html


def test_missed_reasons_and_games_outside_the_test(tmp_path):
    hf.rf.append(hf.path_for('missed', 2027, tmp_path), [
        dict(game_id=g, version=hf.VERSION, captured_utc='x', lock_snapshot_utc='x', slate_date='2026-12-23',
             season=2027, reason=r) for g, r in (('a', 'route <base>'), ('b', 'neutral site'))], hf.MISSED_COLUMNS)
    html = show(tmp_path, ledger.empty())
    assert 'route &lt;base&gt;: 1' in html and 'neutral site' not in html
    assert '<small>Missed</small><strong>1</strong>' in html


def test_void_locks_are_left_out(tmp_path, monkeypatch):
    native = record(tmp_path, 3)
    monkeypatch.setattr(analysis, 'VOID_LOCKS', {native.game_id.iloc[0]})
    assert show(tmp_path, native).count("data-label='Game'") == 2


def test_no_roi_and_long_lists_fold(tmp_path):
    html = content(show(tmp_path, record(tmp_path, hybrid_page.RECENT + 5)))
    assert 'Earlier games (5)' in html
    for word in ('ROI', 'units', '-150', '+130'):
        assert word not in html


def test_unreadable_record_never_stops_the_page(tmp_path, capsys):
    (tmp_path / 'hybrid_forward_2027.csv').write_text('wrong\n1\n')
    assert 'Results unavailable' in show(tmp_path, ledger.empty())
    assert '::warning::' in capsys.readouterr().out


def test_only_this_page_shows_the_record():
    pages = build_site.public_site.PublicSite(build_site, ledger.empty(), '2026-12-23', 'built').render()
    assert set(pages) | {'.nojekyll'} == build_site.PUBLIC_FILES
    for name, html in pages.items():
        assert ('H7' in content(html)) == (name == 'hybrid.html'), name


@pytest.mark.parametrize('p, text', [(.5, 'BOS 50%'), (.31, 'NYK 69%')])
def test_pick_names_the_favored_side(p, text):
    assert hybrid_page.pick({'home': 'BOS', 'away': 'NYK', 'x': p}, 'x') == text
