"""Hybrid shadow forward record, H7 and H1 (docs/hybrid_forward_registration.md).

In the build that takes a game's five-hour lock, save once, before tip, the ten
fixed inputs and the four fixed estimates (Composite C0, Sleeper S1, H7, H1).
Research only: nothing here enters a forecast, lock, rule, grade or other
record. hybrid_page.py shows it on its own public page. A game that cannot be captured is logged with its reason
and never backfilled.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

import analysis
import ledger
import market
import nba_composite as nc
import player_availability as pav
import realized_forward as rf
import sleeper

VERSION = 'hybrid_h7_h1_v1'
REGISTERED = '2026-12-23T00:45:55Z'
START_SLATE = '2026-12-23'          # first slate after the capture code merges
DECISION_SEASONS = (2027, 2028)     # pooled for the one decision reading
OUT_DIR = Path('diagnostics/hybrid_forward')
ROOT = Path(__file__).resolve().parent

# Fixed at registration; never refitted during the record.
COMPOSITE = ['delta', 'b2b_net', 'av_min', 'av_bpm', 'd_phase', 'luck_def', 'talent_diff', 'ft_diff']
INPUTS = COMPOSITE + ['s_adj', 's_tal']
COEF = {
    'c0': dict(const=2.057086, delta=0.141060, b2b_net=2.211550, av_min=1.037377, av_bpm=0.303507,
               d_phase=0.167362, luck_def=0.109585, talent_diff=0.305242, ft_diff=0.148855),
    's1': dict(const=0.452364, s_adj=1.070473),
    'h7': dict(const=0.850051, delta=-0.021804, b2b_net=1.399681, av_min=0.833858, av_bpm=0.011821,
               d_phase=0.083622, luck_def=0.105874, talent_diff=0.026182, ft_diff=0.056043,
               s_adj=0.757370, s_tal=0.281019)}
SIGMA = dict(c0=13.620581, s1=13.604425, h7=13.464044, h1=13.518555)
ARMS = ('h7', 'h1', 'c0', 's1')
HALF_LIFE, TEAM_RIDGE, HOME_RIDGE = 25.0, 20.0, 200.0
SAME_BUILD = pd.Timedelta(minutes=20)    # the build job's own time limit
CAP, TEAM_MINUTES = 240.0, (200.0, 280.0)
PINNED = {  # production may refit its own copies; these two may not change
    'hybrid_weights.json': '8d7022b58d9a651c98616c9dcde6b28ec56464ba8c36f5111b2d5e1ce5eed5a1',
    'hybrid_q_rates.json': '691cee2057205ec4752efc8421aa2e597fed12155dff1041a50792a66cf63a4c'}

COLUMNS = (['game_id', 'version', 'captured_utc', 'sleeper_fetched_utc', 'lock_snapshot_utc', 'tip_utc',
            'slate_date', 'season', 'stage', 'home', 'away', 'gp_home', 'gp_away'] + INPUTS
           + ['s_raw', 'history_games'] + [f'margin_{a}' for a in ARMS] + [f'p_{a}' for a in ARMS]
           + ['lock_p_home', 'lock_q_home', 'lock_home_ml', 'lock_away_ml', 'lock_model_tag',
              'players_sha256', 'code_revision'])
PLAYER_COLUMNS = ['row_id', 'game_id', 'team', 'sleeper_id', 'name', 'minutes', 'pts', 'worth']
MISSED_COLUMNS = ['game_id', 'version', 'captured_utc', 'lock_snapshot_utc', 'slate_date', 'season', 'reason']
OUT_OF_POPULATION = ('neutral site', 'opening game')


class Missed(Exception):
    """This game gets no row; the message is the logged reason."""


# --------------------------------------------------------------- estimates
def estimate(x):
    """{arm: (home margin, P(home))} from the ten inputs."""
    m = {a: c['const'] + sum(v * float(x[k]) for k, v in c.items() if k != 'const')
         for a, c in COEF.items()}
    m['h1'] = (m['c0'] + m['s1']) / 2
    return {a: (m[a], float(nc.norm_cdf(m[a] / SIGMA[a]))) for a in ARMS}


def pinned(name):
    """A pinned production constant file; refuses one that has changed."""
    raw = (ROOT / 'model' / name).read_bytes()
    body = raw if name == 'hybrid_weights.json' else json.dumps(json.loads(raw), sort_keys=True).encode()
    if hashlib.sha256(body).hexdigest() != PINNED[name]:
        raise ValueError(f'model/{name} does not match its registered hash')
    return json.loads(raw)


def composite_inputs(logs, home, away, date, weights, prior_logs, opening, talent, terms):
    """Composite's eight report-route inputs, as build_site.score_game_v8
    computes them, from game logs strictly before `date`."""
    date = pd.Timestamp(date)
    lh, la = logs[home], logs[away]
    ih, ia = (int((pd.to_datetime(g['date']) < date).sum()) for g in (lh, la))
    prior_logs = prior_logs or {}
    pct = nc.league_3p_before(logs, date)
    if not np.isfinite(pct):
        pct = nc.last_season_3p(prior_logs)
    x = nc.fade_inputs(lh, ih, prior_logs.get(home), la, ia, prior_logs.get(away), pct, weights, 25.0)
    if x is None:
        raise Missed('no team rating')
    out = {**nc.logit_inputs(x['delta'], nc.rest_days(lh, ih, date), nc.rest_days(la, ia, date), date, opening),
           'luck_def': x['luck_def'], 'ft_diff': x['ft_diff'],
           'talent_diff': talent(home, date) - talent(away, date),
           'av_min': terms['av_min'], 'av_bpm': terms['av_bpm']}
    return {k: float(out[k]) for k in COMPOSITE}


def slate_inputs(row, game, live, logs, prior, opening):
    """Called by build_site.score_slate for each game: the eight inputs, or
    {'missed': reason}. Never raises: the forecast row does not depend on it."""
    try:
        if game.get('neutral_site'):
            raise Missed('neutral site')
        if min(row['gp_home'], row['gp_away']) < 1:
            raise Missed('opening game')
        if live is None:
            raise Missed('no availability inputs')
        if row.get('route') != 'avail':
            raise Missed(f"route {row.get('route')}")
        terms = live.terms(row['game_id'], row['home'], row['away'], row['slate_date'], tip_utc=row['tip_utc'],
                           q_rates=pinned('hybrid_q_rates.json'), split=True, loose=True)
        if terms is None:
            raise Missed('injury report does not cover the game')
        return composite_inputs(logs, row['home'], row['away'], row['slate_date'],
                                pinned('hybrid_weights.json'), prior, opening, live.talent, terms)
    except Missed as exc:
        return {'missed': str(exc)}
    except Exception as exc:  # noqa: BLE001
        return {'missed': f'composite inputs failed: {exc!r}'}


# ----------------------------------------------------------------- Sleeper
def worth(season):
    """norm name -> last-season value per 48 minutes above replacement."""
    r, k = pav.REPLACEMENT_BPM, pav.BPM_SHRINK_MP
    return {n: (b - r) * mp / (mp + k) for n, (b, mp, _) in pav.last_bpm(season, True).items()}


def team_line(rows):
    """(points, value) of one team's saved player rows, scaled down to 240
    minutes; None outside the 200-280 minute window."""
    minutes = sum(float(r['minutes']) for r in rows)
    if not TEAM_MINUTES[0] <= minutes <= TEAM_MINUTES[1]:
        return None
    scale = min(1.0, CAP / minutes)
    return (scale * sum(float(r['pts'] or 0) for r in rows),
            scale * sum(float(r['minutes']) / 48 * float(r.get('worth') or 0) for r in rows))


def history(native, saved, season, slate):
    """The season's graded games on strictly earlier slates with the raw margin
    of their last pregame Sleeper snapshot."""
    g = native[pd.to_numeric(native['season'], errors='coerce').eq(int(season))
               & native['slate_date'].astype(str).lt(str(slate)) & native['basis'].eq('native')]
    pts = g[['home_pts', 'away_pts']].apply(pd.to_numeric, errors='coerce')
    g = g[pts.notna().all(axis=1)]
    s = saved[saved['kind'].eq('pre') & saved['game_id'].astype(str).isin(set(g['game_id'].astype(str)))]
    s = s.assign(m=pd.to_numeric(s['minutes'], errors='coerce').fillna(0),
                 p=pd.to_numeric(s['pts'], errors='coerce').fillna(0))
    t = s[s['m'].gt(0)].groupby([s['game_id'].astype(str), 'team'])[['m', 'p']].sum()
    t = t[t['m'].between(*TEAM_MINUTES)]
    pts_of = (t['p'] * np.minimum(1.0, CAP / t['m'])).to_dict()
    out = []
    for r in g.itertuples():
        h, a = pts_of.get((str(r.game_id), r.home)), pts_of.get((str(r.game_id), r.away))
        if h is not None and a is not None:
            out.append(dict(slate_date=str(r.slate_date), home=r.home, away=r.away,
                            residual=float(r.home_pts) - float(r.away_pts) - (h - a)))
    return pd.DataFrame(out, columns=['slate_date', 'home', 'away', 'residual'])


def team_term(hist, home, away, slate):
    """Sleeper's walk-forward margin correction for home v away on `slate`."""
    if not len(hist):
        return 0.0
    if not hist['slate_date'].lt(str(slate)).all():
        raise ValueError('Sleeper history reads the slate or later')
    teams = sorted({*hist['home'], *hist['away'], home, away})
    ix = {t: i + 1 for i, t in enumerate(teams)}
    n = np.arange(len(hist))
    X = np.zeros((len(hist), len(teams) + 1))
    X[:, 0], X[n, hist['home'].map(ix)], X[n, hist['away'].map(ix)] = 1.0, 1.0, -1.0
    age = (pd.Timestamp(slate) - pd.to_datetime(hist['slate_date'])).dt.days.to_numpy(float)
    w = 0.5 ** (age / HALF_LIFE)
    A = X.T @ (X * w[:, None]) + np.diag([HOME_RIDGE] + [TEAM_RIDGE] * len(teams))
    b = np.linalg.solve(A, X.T @ (w * hist['residual'].to_numpy(float)))
    return float(b[0] + b[ix[home]] - b[ix[away]])


def player_rows(gid, projections, value):
    """The saved Sleeper rows of one game: every player projected to play."""
    return [dict(row_id=f"{gid}:{r['sleeper_id']}", game_id=gid, team=r['team'], sleeper_id=r['sleeper_id'],
                 name=r['name'], minutes=r['minutes'], pts=r['pts'],
                 worth=repr(float(value.get(pav.norm_name(r['name']), 0.0))))
            for r in projections if float(r['minutes'] or 0) > 0]


def players_hash(rows):
    body = sorted([str(r[c]) for c in PLAYER_COLUMNS] for r in rows)
    return hashlib.sha256(json.dumps(body).encode()).hexdigest()


# ----------------------------------------------------------------- capture
def path_for(kind, season, data_dir='data'):
    name = {'rows': 'hybrid_forward', 'players': 'hybrid_forward_players', 'missed': 'hybrid_forward_missed'}
    return Path(data_dir) / f'{name[kind]}_{int(season)}.csv'


def entry(led, inputs, proj, fetched, hist, value, now, code_revision):
    """(row, player rows) for one newly locked game; raises Missed."""
    gid = str(led['game_id'])
    if inputs is None or 'missed' in inputs:
        raise Missed(inputs['missed'] if inputs else 'no composite inputs')
    tip, lock = (pd.to_datetime(led[c], utc=True) for c in ('tip_utc', 'lock_snapshot_utc'))
    if not lock <= now < tip or now - lock > SAME_BUILD:
        raise Missed('not captured in the build that took the lock')
    ml = [float(pd.to_numeric(led[c], errors='coerce')) for c in ('lock_home_ml', 'lock_away_ml')]
    q = market.devig(*ml)
    if led['lock_book'] != 'dk' or not np.isfinite(q):
        raise Missed('no DraftKings lock price')
    if proj is None or fetched is None:
        raise Missed('Sleeper projections unavailable')
    players = player_rows(gid, sleeper.snapshot_rows(proj, led['home'], led['away']), value)
    lines = [team_line([p for p in players if p['team'] == t]) for t in (led['home'], led['away'])]
    if None in lines:
        raise Missed('projected team minutes outside 200-280')
    raw = lines[0][0] - lines[1][0]
    x = {**{k: float(inputs[k]) for k in COMPOSITE}, 's_tal': lines[0][1] - lines[1][1],
         's_adj': raw + team_term(hist, led['home'], led['away'], led['slate_date'])}
    if not all(math.isfinite(v) for v in x.values()):
        raise Missed('missing input: ' + ', '.join(k for k, v in x.items() if not math.isfinite(v)))
    est = estimate(x)
    gp = [int(float(led[c])) for c in ('gp_home', 'gp_away')]
    row = dict(game_id=gid, version=VERSION, captured_utc=now.isoformat(), sleeper_fetched_utc=fetched,
               lock_snapshot_utc=lock.isoformat(), tip_utc=tip.isoformat(), slate_date=str(led['slate_date']),
               season=str(int(led['season'])), stage='established' if min(gp) >= 10 else 'early',
               home=led['home'], away=led['away'], gp_home=gp[0], gp_away=gp[1],
               **{k: repr(x[k]) for k in INPUTS}, s_raw=repr(raw), history_games=len(hist),
               **{f'margin_{a}': repr(float(est[a][0])) for a in ARMS},
               **{f'p_{a}': repr(est[a][1]) for a in ARMS},
               lock_p_home=repr(float(led['lock_p_home'])), lock_q_home=repr(float(q)),
               lock_home_ml=repr(ml[0]), lock_away_ml=repr(ml[1]), lock_model_tag=str(led['lock_model_tag']),
               players_sha256=players_hash(players), code_revision=code_revision)
    return row, players


def new_locks(native, scored):
    """Ledger rows whose five-hour lock this build's snapshot just took."""
    ids = {str(r['game_id']) for r in scored}
    g = native[native['game_id'].astype(str).isin(ids) & native['basis'].eq('native')
               & native['lock_snapshot_utc'].notna() & native['slate_date'].astype(str).ge(START_SLATE)]
    return g[g['lock_snapshot_utc'].astype(str).eq(g['snapshot_utc'].astype(str)) & g['home_won'].isna()
             & ~g['game_id'].astype(str).isin(analysis.VOID_LOCKS)]


def capture(native, scored, proj, data_dir='data', now=None, code_revision=None, value=None, saved=None):
    """Save each newly locked game once. Returns (captured, missed)."""
    locks = new_locks(native, scored)
    if not len(locks):
        return 0, 0
    now = pd.Timestamp(now if now is not None else ledger.utc_now()).tz_convert('UTC')
    code_revision = code_revision or rf.revision()
    fetched = None if proj is None else proj.attrs.get('fetched_utc')
    inputs = {str(r['game_id']): r.get('hybrid') for r in scored}
    done = [0, 0]
    for (season, slate), games in locks.groupby(['season', 'slate_date']):
        paths = {k: path_for(k, season, data_dir) for k in ('rows', 'players', 'missed')}
        seen = set(rf.load(paths['rows'], COLUMNS).game_id) | set(rf.load(paths['missed'], MISSED_COLUMNS).game_id)
        failed = hist = names = None
        try:
            hist = history(native, ledger.load_sleeper() if saved is None else saved, season, slate)
            names = worth(season) if value is None else value
        except Exception as exc:  # noqa: BLE001 - every game of the slate is logged missed
            failed = f'slate inputs failed: {exc!r}'
        for led in games.to_dict('records'):
            gid = str(led['game_id'])
            if gid in seen:
                continue
            try:
                if failed:
                    raise Missed(failed)
                row, players = entry(led, inputs.get(gid), proj, fetched, hist, names, now, code_revision)
                rf.append(paths['players'], players, PLAYER_COLUMNS)
                done[0] += rf.append(paths['rows'], [row], COLUMNS)
            except Exception as exc:  # noqa: BLE001
                reason = str(exc) if isinstance(exc, Missed) else f'capture failed: {exc!r}'
                done[1] += rf.append(paths['missed'], [dict(
                    game_id=gid, version=VERSION, captured_utc=now.isoformat(),
                    lock_snapshot_utc=led['lock_snapshot_utc'], slate_date=slate, season=int(season),
                    reason=reason)], MISSED_COLUMNS)
    return tuple(done)


def update(native, scored, proj, log, data_dir='data', out_dir=OUT_DIR):
    """The build's one call: capture, validate, report. Never raises."""
    try:
        n, missed = capture(native, scored, proj, data_dir)
        log(f'hybrid shadow record: {n} captured, {missed} missed')
        errors = validate(data_dir)
        if errors:
            raise ValueError('; '.join(errors))
        report(native, data_dir, out_dir)
    except Exception as exc:  # noqa: BLE001
        log(f'::warning::hybrid shadow record failed, build continues: {exc!r}')


# -------------------------------------------------------------- validation
def read_all(kind, data_dir='data'):
    cols = {'rows': COLUMNS, 'players': PLAYER_COLUMNS, 'missed': MISSED_COLUMNS}[kind]
    stem = path_for(kind, 0, data_dir).name[:-len('0.csv')]
    files = sorted(p for p in Path(data_dir).glob(f'{stem}*.csv') if p.stem[len(stem):].isdigit())
    frames = [rf.load(p, cols) for p in files]
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=cols)


def validate(data_dir='data'):
    """Problems in the record: identity, timing, and every value recomputed
    from the saved inputs and player rows."""
    try:
        rows, players, missed = (read_all(k, data_dir) for k in ('rows', 'players', 'missed'))
    except ValueError as exc:
        return [str(exc)]
    errors = []
    if rows.game_id.duplicated().any() or missed.game_id.duplicated().any() or players.row_id.duplicated().any():
        errors.append('hybrid record: duplicate ID')
    if set(rows.game_id) & set(missed.game_id):
        errors.append('hybrid record: a game is both captured and missed')
    by_game = {g: p.to_dict('records') for g, p in players.groupby('game_id')}
    near = lambda a, b: math.isclose(float(a), float(b), abs_tol=1e-9)  # noqa: E731
    for r in rows.to_dict('records'):
        where = f"hybrid record {r['game_id']}"
        try:
            lock, fetched, cap, tip = (pd.Timestamp(r[c]) for c in (
                'lock_snapshot_utc', 'sleeper_fetched_utc', 'captured_utc', 'tip_utc'))
            if r['version'] != VERSION or r['slate_date'] < START_SLATE:
                errors.append(f'{where}: wrong version or before the start slate')
            if not (lock <= cap < tip and lock <= fetched <= cap and tip - lock <= pd.Timedelta(hours=5)
                    and cap - lock <= SAME_BUILD):
                errors.append(f'{where}: not captured with its five-hour lock')
            gp = min(int(r['gp_home']), int(r['gp_away']))
            if gp < 1 or r['stage'] != ('established' if gp >= 10 else 'early'):
                errors.append(f'{where}: wrong stage')
            est = estimate(r)
            if not all(near(est[a][0], r[f'margin_{a}']) and near(est[a][1], r[f'p_{a}']) for a in ARMS):
                errors.append(f'{where}: estimates do not match the inputs')
            mine = by_game.get(r['game_id'], [])
            h, a = (team_line([p for p in mine if p['team'] == r[s]]) for s in ('home', 'away'))
            if players_hash(mine) != r['players_sha256'] or not (
                    h and a and near(h[0] - a[0], r['s_raw']) and near(h[1] - a[1], r['s_tal'])):
                errors.append(f'{where}: Sleeper values do not match the player rows')
            if not near(market.devig(float(r['lock_home_ml']), float(r['lock_away_ml'])), r['lock_q_home']):
                errors.append(f'{where}: lock price mismatch')
        except (ValueError, TypeError) as exc:
            errors.append(f'{where}: unreadable ({exc})')
    return errors


# ----------------------------------------------------------------- reading
def graded(rows, native):
    """Captured games with a result, numeric, voided locks out."""
    n = native[native['basis'].eq('native')]
    res = n.assign(game_id=n['game_id'].astype(str))[['game_id', 'home_won', 'home_pts', 'away_pts', 'close_q_home']]
    d = rows[~rows.game_id.isin(analysis.VOID_LOCKS)].merge(res, on='game_id')
    text = {'game_id', 'slate_date', 'stage', 'home', 'away'}
    for c in d.columns:
        if c.startswith(('p_', 'margin_', 'lock_', 'home_', 'away_', 'close_', 'season')) and c not in text \
                and c not in ('lock_model_tag', 'lock_snapshot_utc'):
            d[c] = pd.to_numeric(d[c], errors='coerce')
    return d[d.home_won.isin((0, 1))].reset_index(drop=True)


def _loss(p, y):
    p = np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6)
    return -np.log(np.where(np.asarray(y) == 1, p, 1 - p))


def paired(d, a, b, level=.95):
    """(mean, low, high) of log loss a - b, clustered by slate date."""
    from statistics import NormalDist
    x = _loss(d[a], d.home_won) - _loss(d[b], d.home_won)
    u = pd.Series(x - x.mean()).groupby(d.slate_date.to_numpy()).sum()
    if len(u) < 2:
        return float(x.mean()), float('nan'), float('nan')
    half = NormalDist().inv_cdf((1 + level) / 2) * math.sqrt((u ** 2).sum() * len(u) / (len(u) - 1)) / len(x)
    return float(x.mean()), float(x.mean() - half), float(x.mean() + half)


def _interval(lo, hi):
    return f'{lo:+.4f} to {hi:+.4f}' if math.isfinite(lo) else 'needs two slates'


FORECASTS = (('H7', 'p_h7'), ('H1', 'p_h1'), ('C0 Composite', 'p_c0'), ('S1 Sleeper', 'p_s1'),
             ('Live Composite lock', 'lock_p_home'), ('Lock price', 'lock_q_home'))
COMPARISONS = (('H7 − C0 (co-primary)', 'p_h7', 'p_c0', .975), ('H1 − C0 (co-primary)', 'p_h1', 'p_c0', .975),
               ('H7 − H1', 'p_h7', 'p_h1', .95), ('H7 − S1', 'p_h7', 'p_s1', .95), ('H1 − S1', 'p_h1', 'p_s1', .95),
               ('H7 − lock price', 'p_h7', 'lock_q_home', .95), ('H1 − lock price', 'p_h1', 'lock_q_home', .95),
               ('H7 − live lock', 'p_h7', 'lock_p_home', .95), ('H1 − live lock', 'p_h1', 'lock_p_home', .95))


def groups(d):
    """(label, games): season x stage apart, then the one registered pool."""
    out = []
    for season in sorted(d.season.unique()):
        for stage, name in (('established', 'Games 10+'), ('early', 'Games 1–9')):
            part = d[d.season.eq(season) & d.stage.eq(stage)]
            if len(part):
                out.append((f'{int(season) - 1}-{int(season) % 100:02d} · {name}', part))
    pool = d[d.season.isin(DECISION_SEASONS) & d.stage.eq('established')]
    if pool.season.nunique() > 1:
        out.append(('Decision pool · games 10+, 2026-27 and 2027-28', pool))
    return out


def _returns(d, p):
    """Flat 1u at the lock on the higher-probability side (home at 50%)."""
    home = d[p].ge(.5).to_numpy()
    ml = np.where(home, d.lock_home_ml, d.lock_away_ml)
    q = np.where(home, d.lock_q_home, 1 - d.lock_q_home)
    won = home == d.home_won.eq(1).to_numpy()
    u = np.array([market.unit_profit(m, w) for m, w in zip(ml, won)], float)
    null = np.array([qq * market.decimal_payout(m) - 1 for m, qq in zip(ml, q)], float)
    se = u.std(ddof=1) / math.sqrt(len(u)) if len(u) > 1 else float('nan')
    return u.sum(), u.mean(), se, null.mean()


def summary_lines(native, data_dir='data'):
    """Short block for data/ledger_report.txt."""
    rows, missed = read_all('rows', data_dir), read_all('missed', data_dir)
    d = graded(rows, native)
    lines = [f'== HYBRID SHADOW ({VERSION}; registered {REGISTERED}): research shown only on its own page, never a rule or record',
             f'  Captured {len(rows)}, graded {len(d)}, missed {sum(~missed.reason.isin(OUT_OF_POPULATION))}. '
             'One decision reading, after 2027-28; anything earlier decides nothing.']
    for label, part in groups(d):
        lines.append(f'  {label}  n={len(part)}  log loss ' + '  '.join(
            f'{n} {_loss(part[c], part.home_won).mean():.4f}' for n, c in FORECASTS))
        for name, a, b, level in COMPARISONS[:2]:
            m, lo, hi = paired(part, a, b, level)
            lines.append(f'    {name} {m:+.4f} [{_interval(lo, hi)}] ({100 * level:g}%)')
    return lines


def report(native, data_dir='data', out_dir=OUT_DIR):
    """diagnostics/hybrid_forward/RESULTS.md."""
    rows, missed = read_all('rows', data_dir), read_all('missed', data_dir)
    d = graded(rows, native)
    n = native[native['basis'].eq('native') & native['slate_date'].astype(str).ge(START_SLATE)
               & native['lock_snapshot_utc'].notna()]
    silent = set(n['game_id'].astype(str)) - set(rows.game_id) - set(missed.game_id)
    lines = ['# Hybrid shadow record: H7 and H1', '',
             f'Version {VERSION}; fixed terms in `docs/hybrid_forward_registration.md`. Research only. '
             'The one decision reading comes after the 2027-28 regular season; everything before it is '
             'interim and decides nothing.', '',
             f'Captured {len(rows)}; graded {len(d)}; pending {len(rows) - len(d)}.', '',
             '| Not captured | Games |', '| --- | ---: |']
    lines += [f'| {k} | {v} |' for k, v in missed.reason.value_counts().items()]
    lines += [f'| locked with no capture attempt | {len(silent)} |', '']
    if not len(d):
        lines += ['No graded games yet.', '']
    for label, part in groups(d):
        y = part.home_won
        lines += [f'## {label}', '', f'{len(part)} games. Log loss, Brier and margin error: lower is better.', '',
                  '| Forecast | Log loss | Brier | Winners | Margin error |', '| --- | ---: | ---: | ---: | ---: |']
        close = part.close_q_home.between(.001, .999)
        for name, c in FORECASTS + ((('Close (context)', 'close_q_home'),) if close.all() else ()):
            m = 'margin_' + c[2:]
            mae = f'{(part.home_pts - part.away_pts - part[m]).abs().mean():.2f}' if m in part else '—'
            lines.append(f'| {name} | {_loss(part[c], y).mean():.4f} | {((part[c] - y) ** 2).mean():.4f} | '
                         f'{(part[c].ge(.5) == y.eq(1)).mean():.1%} | {mae} |')
        lines += ['', '| Log loss difference | Mean | Interval | Level |', '| --- | ---: | --- | ---: |']
        for name, a, b, level in COMPARISONS:
            m, lo, hi = paired(part, a, b, level)
            lines.append(f'| {name} | {m:+.4f} | {_interval(lo, hi)} | {100 * level:g}% |')
        lines += ['', 'Flat 1u at the lock on each predicted winner (descriptive, ± 1 SE):', '',
                  '| Pick | Units | ROI | No-vig null |', '| --- | ---: | ---: | ---: |']
        for name, c in FORECASTS:
            tot, roi, se, null = _returns(part, c)
            name = 'Lock favorite' if c == 'lock_q_home' else name
            lines.append(f'| {name} | {tot:+.2f} | {100 * roi:+.1f}% ± {100 * se:.1f} | {100 * null:+.1f}% |')
        lines.append('')
    rf.atomic_text(Path(out_dir) / 'RESULTS.md', '\n'.join(lines))
    return len(d)
