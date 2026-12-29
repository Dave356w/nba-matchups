#!/usr/bin/env python3
"""H7 and lock price blend, shadow forward record (blend_h7_40_v1).

  python research/hybrid_blend_forward.py              interim figures
  python research/hybrid_blend_forward.py --decision   the one registered reading

Implements docs/hybrid_blend_forward_registration.md, committed before this
code. Internal shadow research only: it reads the hybrid record's write-once
rows and the ledger's results and writes only
diagnostics/hybrid_blend_forward/RESULTS.md. It captures nothing.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import analysis                 # noqa: E402
import hybrid_forward as hf     # noqa: E402
import ledger                   # noqa: E402
import realized_forward as rf   # noqa: E402

VERSION = 'blend_h7_40_v1'
REGISTERED = '2026-12-29T21:17:59Z'
START_SLATE = '2026-12-30'
W = 0.40                        # fixed at registration, apart from analysis.SHRINK_W
OUT_DIR = Path('diagnostics/hybrid_blend_forward')
MIN_FIT = 30                    # games before a slope is shown, as calibration_slope

FORECASTS = (('H7 + price blend', 'p_blend'), ('Lock price', 'lock_q_home'), ('H7', 'p_h7'),
             ('Composite + price blend', 'p_blend_c'))
COMPARISONS = (('blend − lock price (primary)', 'p_blend', 'lock_q_home'),
               ('blend − H7', 'p_blend', 'p_h7'),
               ('blend − Composite blend', 'p_blend', 'p_blend_c'))


def population(rows):
    """Captured games in the record, graded or not. Openers and neutral sites
    are never captured by the hybrid record; voided locks leave here."""
    if not len(rows):
        return rows.copy()
    q = pd.to_numeric(rows.lock_q_home, errors='coerce')
    keep = (rows.slate_date.astype(str).ge(START_SLATE)
            & pd.to_datetime(rows.lock_snapshot_utc, utc=True, errors='coerce').gt(pd.Timestamp(REGISTERED))
            & rows.version.eq(hf.VERSION) & rows.stage.isin(('early', 'established'))
            & ~rows.game_id.astype(str).isin(analysis.VOID_LOCKS)
            & q.between(0, 1, inclusive='neither')
            & pd.to_numeric(rows.lock_home_ml, errors='coerce').notna()
            & pd.to_numeric(rows.lock_away_ml, errors='coerce').notna())
    return rows[keep].reset_index(drop=True)


def graded(pop, native):
    """Games with a result, with both blends from the saved lock values."""
    if not len(pop):
        return pop
    d = hf.graded(pop, native)
    d['p_blend'] = analysis.shrink_p(d.p_h7, d.lock_q_home, W)
    d['p_blend_c'] = analysis.shrink_p(d.lock_p_home, d.lock_q_home, W)
    return d


def not_captured(native, rows, missed):
    """Games of the record's slates with a valid-window lock but no H7 row."""
    n = native[native['basis'].eq('native') & native['slate_date'].astype(str).ge(START_SLATE)
               & native['lock_snapshot_utc'].notna()]
    out = set(missed.game_id[missed.reason.isin(hf.OUT_OF_POPULATION)])
    return len(set(n['game_id'].astype(str)) - set(rows.game_id) - out)


def movement(d):
    """(slope, se, n): how far the price moved from lock to close per unit of
    H7's disagreement at the lock, in log odds; SE clustered by slate date."""
    c = pd.to_numeric(d.close_q_home, errors='coerce')
    d = d[c.between(0, 1, inclusive='neither')]
    nan = float('nan')
    if len(d) < MIN_FIT or d.slate_date.nunique() < 2:
        return nan, nan, len(d)
    logit = lambda p: np.log(p / (1 - p))   # noqa: E731
    x = (logit(d.p_h7) - logit(d.lock_q_home)).to_numpy(float)
    y = (logit(d.close_q_home) - logit(d.lock_q_home)).to_numpy(float)
    x = x - x.mean()
    sxx = (x ** 2).sum()
    if not sxx:
        return nan, nan, len(d)
    b = float((x * y).sum() / sxx)
    u = pd.Series(x * (y - y.mean() - b * x)).groupby(d.slate_date.to_numpy()).sum()
    return b, float(math.sqrt((u ** 2).sum() * len(u) / (len(u) - 1)) / sxx), len(d)


def decision(pop, native):
    """The one registered reading: games 10+, both seasons, 95%. Refuses while
    a season is absent or a captured game is ungraded. Whoever runs it confirms
    that the 2027-28 regular season is over; the data cannot say so."""
    want = pop[pop.stage.eq('established')
               & pd.to_numeric(pop.season, errors='coerce').isin(hf.DECISION_SEASONS)] if len(pop) else pop
    d = graded(want, native)
    seasons = set(d.season) if len(d) else set()
    if seasons != set(hf.DECISION_SEASONS):
        return 'not due: it needs graded games 10+ of both 2026-27 and 2027-28'
    if len(d) < len(want):
        return f'not due: {len(want) - len(d)} captured games are ungraded'
    m, lo, hi = hf.paired(d, 'p_blend', 'lock_q_home')
    verdict = 'supports the blend' if hi < 0 else 'contradicts the blend' if lo > 0 else 'inconclusive'
    return f'{verdict}: blend − lock price {m:+.4f} (95% {lo:+.4f} to {hi:+.4f}), {len(d)} games'


def _pm(v, se):
    return f'{v:.2f} ± {1.96 * se:.2f}' if math.isfinite(v) else f'needs {MIN_FIT}+ games'


def report(native, data_dir='data', out_dir=OUT_DIR):
    """diagnostics/hybrid_blend_forward/RESULTS.md. Interim figures only."""
    rows, missed = hf.read_all('rows', data_dir), hf.read_all('missed', data_dir)
    pop = population(rows)
    d = graded(pop, native)
    lines = ['# H7 and lock price blend: shadow record', '',
             f'Version {VERSION}, registered {REGISTERED}; fixed terms in '
             '`docs/hybrid_blend_forward_registration.md`. Internal research only.', '',
             f'P_blend = σ(logit q_lock + {W:.2f} · (logit P_H7 − logit q_lock)), from the {START_SLATE} slate.', '',
             '**Interim: these figures decide nothing.** The one decision reading (blend − lock price, games 10+, '
             '2026-27 and 2027-28 pooled, 95%) comes after the 2027-28 regular season.', '',
             f'Captured {len(pop)}; graded {len(d)}; pending {len(pop) - len(d)}; '
             f'locked without an H7 capture {not_captured(native, rows, missed)}.', '']
    if not len(d):
        lines += ['No graded games yet.', '']
    for label, part in hf.groups(d) if len(d) else ():
        y = part.home_won
        close = part.close_q_home.between(0, 1, inclusive='neither')
        shown = FORECASTS + ((('Close (context)', 'close_q_home'),) if close.all() else ())
        lines += [f'## {label}', '', f'{len(part)} games. Log loss and Brier: lower is better. '
                  'Calibration slope: 1 is ideal, above 1 too cautious.', '',
                  '| Forecast | Log loss | Brier | Winners | Calibration slope (95%) |',
                  '| --- | ---: | ---: | ---: | ---: |']
        for name, c in shown:
            slope = analysis.calibration_slope(part[c], y, MIN_FIT)
            lines.append(f'| {name} | {hf._loss(part[c], y).mean():.4f} | {((part[c] - y) ** 2).mean():.4f} | '
                         f'{(part[c].ge(.5) == y.eq(1)).mean():.1%} | {_pm(*slope[:2])} |')
        lines += ['', '| Log loss difference | Mean | 95% interval |', '| --- | ---: | --- |']
        for name, a, b in COMPARISONS:
            m, lo, hi = hf.paired(part, a, b)
            lines.append(f'| {name} | {m:+.4f} | {hf._interval(lo, hi)} |')
        b, se, n = movement(part)
        lines += ['', f'Price movement toward H7, lock to close (slope, 95%, {n} games with a close): {_pm(b, se)}. '
                  'Noise in the lock price alone pushes this above 0.', '']
    rf.atomic_text(Path(out_dir) / 'RESULTS.md', '\n'.join(lines))
    return len(d)


def summary_lines(native, data_dir='data'):
    """Short block for data/ledger_report.txt."""
    pop = population(hf.read_all('rows', data_dir))
    d = graded(pop, native)
    lines = [f'== H7 + PRICE BLEND SHADOW ({VERSION}; registered {REGISTERED}): internal research, never a rule, '
             'page or record',
             f'  Captured {len(pop)}, graded {len(d)}, from the {START_SLATE} slate. '
             'One decision reading, after 2027-28; anything earlier decides nothing.']
    for label, part in hf.groups(d) if len(d) else ():
        lines.append(f'  {label}  n={len(part)}  log loss ' + '  '.join(
            f'{n} {hf._loss(part[c], part.home_won).mean():.4f}' for n, c in FORECASTS))
        m, lo, hi = hf.paired(part, 'p_blend', 'lock_q_home')
        lines.append(f'    blend − lock price {m:+.4f} [{hf._interval(lo, hi)}] (95%)')
    return lines


def update(native, log, data_dir='data', out_dir=OUT_DIR):
    """The build's one call, after the hybrid capture. Never raises."""
    try:
        log(f'H7 + price blend shadow record: {report(native, data_dir, out_dir)} graded')
    except Exception as exc:  # noqa: BLE001
        log(f'::warning::H7 + price blend shadow record failed, build continues: {exc!r}')


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    native = ledger.load(str(ROOT / ledger.NATIVE_PATH))
    if '--decision' in argv:
        print('Decision reading:', decision(population(hf.read_all('rows', ROOT / 'data')), native))
        return
    report(native, ROOT / 'data', ROOT / OUT_DIR)
    print((ROOT / OUT_DIR / 'RESULTS.md').read_text())


if __name__ == '__main__':
    main()
