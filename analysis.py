"""Calibration and market comparisons, shared by the site and the report.

Every function takes graded ledger rows (ledger.graded) and uses ONLY rows
with a valid closing pair, so the model and the market are always compared on
identical games. Callers pass one basis (native or reconstructed) and one
closing book (`book_split`) at a time; nothing here pools either.
"""
from __future__ import annotations

import os
import json
from contextlib import contextmanager
from pathlib import Path
from statistics import NormalDist

import numpy as np
import pandas as pd

import market

PROB_BINS = (0.0, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 1.0)


def lean_is_home(g):
    """The recorded lean (the `lean` column) as a home/away mask.

    Every grade of "the lean" reads this one definition, so the record in the
    tiles, the ROI tables, the accuracy and the ATS lean always agree (a game
    at exactly p_home = 0.5 is the side the row recorded). Rows without a
    recorded lean fall back to p_home >= 0.5.
    """
    lean = g["lean"].astype(str)
    ph = pd.to_numeric(g["p_home"], errors="coerce")
    home = (lean == g["home"].astype(str)).to_numpy()
    known = (home | (lean == g["away"].astype(str)).to_numpy())
    return np.where(known, home, (ph >= 0.5).to_numpy())


def price_q_home(g, price):
    """No-vig home probability at one price ("pre", "open" or "close")."""
    col = f"{price}_q_home"
    if col in g.columns:
        return pd.to_numeric(g[col], errors="coerce")
    return pd.Series([market.devig(h, a) for h, a in
                      zip(g[f"{price}_home_ml"], g[f"{price}_away_ml"])],
                     index=g.index, dtype=float)


# Frozen snapshot prices: the model P and tag recorded with them (first_* /
# lock_*); every other price reads the row's latest p_home and model_tag.
SNAPSHOT_PRICES = ("first", "lock")


def p_col(price):
    """The model P column a price is graded with."""
    return f"{price}_p_home" if price in SNAPSHOT_PRICES else "p_home"


def tag_col(price):
    """The model tag column recorded with that P."""
    return f"{price}_model_tag" if price in SNAPSHOT_PRICES else "model_tag"


def with_close(g):
    """Graded rows with a usable close; adds q/ml/won for the lean side."""
    if not len(g):
        return g
    q = pd.to_numeric(g["close_q_home"], errors="coerce")
    hml = pd.to_numeric(g["close_home_ml"], errors="coerce")
    aml = pd.to_numeric(g["close_away_ml"], errors="coerce")
    ok = q.between(0, 1, inclusive="neither") & hml.notna() & aml.notna() \
        & pd.to_numeric(g["p_home"], errors="coerce").notna()
    h = g.loc[ok].copy()
    lean_home = lean_is_home(h)
    h["lean_home"] = lean_home
    h["lean_q"] = np.where(lean_home, h["close_q_home"], 1 - h["close_q_home"])
    h["lean_ml"] = np.where(lean_home, h["close_home_ml"], h["close_away_ml"])
    h["lean_p"] = np.where(lean_home, h["p_home"], 1 - h["p_home"])
    h["lean_won"] = np.where(lean_home, h["home_won"], 1 - h["home_won"])
    return h


def market_view(g):
    """Production keeps the sportsbook prices recorded on each row."""
    return g


# Books the pages and the report leave out (owner's decisions, 2026-10-21):
# ESPN BET is no longer offered. The data keep its rows and prices; only what
# is shown is filtered (shown()).
HIDDEN_BOOKS = ("espnbet",)


def shown(items, key="book"):
    """Sections, season rows or (book, ...) tuples whose book is shown (not
    in HIDDEN_BOOKS)."""
    return [x for x in items
            if (x[0] if isinstance(x, tuple) else x[key]) not in HIDDEN_BOOKS]


def book_split(h):
    """[(book label, rows)] by closing book, in market.BOOKS order."""
    if h is None or not len(h):
        return []
    labels = [b for _, b in market.BOOKS] + list(market.EXCHANGES)
    return [(b, h[h["close_book"] == b]) for b in labels
            if (h["close_book"] == b).any()]


def _agg(p, won):
    p = np.asarray(p, float)
    won = np.asarray(won, float)
    n = len(p)
    if not n:
        return None
    act = float(won.mean())
    imp = float(p.mean())
    return dict(n=n, w=int(won.sum()), implied=imp, actual=act,
                diff=act - imp, se=market.excess_se(p))


def market_calibration(h):
    """Devigged close vs realised, per side and price rung. Grades the MARKET.

    Each game gives two observations (home at its close, away at its close).
    No pooled both-sides total: the two devigged sides sum to 1 and exactly
    one wins, so that total is 50% vs 50% by construction. The favourite pool
    asks once per game instead (pick'ems excluded).
    """
    if h is None or not len(h):
        return [], {}
    obs = []
    for _, r in h.iterrows():
        for side, ml, p, w in (
                ("home", r["close_home_ml"], r["close_q_home"], r["home_won"]),
                ("away", r["close_away_ml"], 1 - r["close_q_home"],
                 1 - r["home_won"])):
            rung = market.ladder_rung(ml)
            if rung is not None:
                obs.append((rung, side, float(p), int(w)))
    rows = []
    for _lo, _hi, label in market.ODDS_LADDER:
        at = [o for o in obs if o[0] == label]
        if not at:
            continue
        rows.append(dict(
            rung=label,
            home=_agg(*zip(*[(o[2], o[3]) for o in at if o[1] == "home"]))
            if any(o[1] == "home" for o in at) else None,
            away=_agg(*zip(*[(o[2], o[3]) for o in at if o[1] == "away"]))
            if any(o[1] == "away" for o in at) else None,
            all=_agg([o[2] for o in at], [o[3] for o in at]),
        ))
    home = [o for o in obs if o[1] == "home"]
    fav = [o for o in obs if o[2] > 0.5]
    totals = dict(
        home=_agg([o[2] for o in home], [o[3] for o in home]),
        favourite=_agg([o[2] for o in fav], [o[3] for o in fav]),
    )
    return rows, totals


def model_calibration(h, bins=PROB_BINS):
    """Model P(home win) bins vs realised, with the market's q on the same rows."""
    if h is None or not len(h):
        return []
    p = h["p_home"].to_numpy(float)
    q = h["close_q_home"].to_numpy(float)
    y = h["home_won"].to_numpy(float)
    idx = np.clip(np.digitize(p, bins[1:-1]), 0, len(bins) - 2)
    out = []
    for j in range(len(bins) - 1):
        m = idx == j
        if not m.any():
            continue
        out.append(dict(
            lo=bins[j], hi=bins[j + 1], n=int(m.sum()),
            model=float(p[m].mean()), market=float(q[m].mean()),
            actual=float(y[m].mean()), se=market.excess_se(p[m]),
        ))
    return out


def reliability(p, y, bins=PROB_BINS):
    """Stated probability vs realised rate, binned on p. `se` is the spread
    of the realised rate if p were right (market.excess_se), so a point more
    than ~2 se off the diagonal is a calibration miss, not noise."""
    p, y = np.asarray(p, float), np.asarray(y, float)
    idx = np.clip(np.digitize(p, bins[1:-1]), 0, len(bins) - 2)
    out = []
    for j in range(len(bins) - 1):
        m = idx == j
        if m.any():
            out.append(dict(lo=bins[j], hi=bins[j + 1], n=int(m.sum()),
                            stated=float(p[m].mean()), actual=float(y[m].mean()),
                            se=market.excess_se(p[m])))
    return out


def scoring(h):
    """Brier, log loss and accuracy for model and market on identical rows.

    The paired differences (model - market; negative = model better) carry a
    per-game SE. With few games this is the honest summary of whether the
    composite adds anything the close did not already price.
    """
    if h is None or not len(h):
        return None
    p = h["p_home"].to_numpy(float)
    q = h["close_q_home"].to_numpy(float)
    y = h["home_won"].to_numpy(float)
    n = len(y)
    lean_home = lean_is_home(h)
    bm, bq = market.brier(p, y), market.brier(q, y)
    lm, lq = market.logloss(p, y), market.logloss(q, y)

    def se(d):
        return float(d.std(ddof=1) / np.sqrt(n)) if n > 1 else float("nan")
    return dict(
        n=n,
        model=dict(brier=float(bm.mean()), logloss=float(lm.mean()),
                   acc=float((lean_home == (y == 1)).mean())),
        market=dict(brier=float(bq.mean()), logloss=float(lq.mean()),
                    acc=float(((q >= 0.5) == (y == 1)).mean())),
        d_brier=float((bm - bq).mean()), d_brier_se=se(bm - bq),
        d_logloss=float((lm - lq).mean()), d_logloss_se=se(lm - lq),
    )


# Tip lock (CLAUDE.md amendment, 2026-11-29): from this slate the tracked
# records read the last valid snapshot within 2 h of tip (ledger tlock_*),
# with the game's 5 h lock as fallback. The 5 h lock columns stay as written.
TIP_LOCK_FROM = "2026-11-30"
LOCK_TIMINGS = ("5 h", "tip", "5 h fallback")


def tracked_locks(native):
    """The records' view of a ledger: a copy whose lock_* columns hold each
    game's tracked lock. Slates from TIP_LOCK_FROM read tlock_* when the game
    has one, else keep the 5 h lock (fallback); earlier slates keep the 5 h
    lock. lock5_* keep the 5 h lock's own values for the records registered
    on it (cell record, calibration cells, shadow records), and lock_timing
    names each row's source: "5 h", "tip", "5 h fallback" or "" (no lock).
    Idempotent; nothing is written back to the ledger."""
    import ledger
    if native is None or "lock_timing" in native.columns:
        return native
    g = native.copy()
    for c in ledger.LOCK_COLUMNS:
        g["lock5_" + c[len("lock_"):]] = g[c]
    has5 = g["lock_snapshot_utc"].notna()
    g["lock_timing"] = np.where(has5, "5 h", "")
    if not len(g) or "tlock_snapshot_utc" not in g.columns:
        return g
    after = g["slate_date"].astype(str).ge(TIP_LOCK_FROM)
    tip = after & g["tlock_snapshot_utc"].notna()
    text = ("lock_snapshot_utc", "lock_model_tag", "lock_book", "lock_report_utc",
            "lock_route")
    for c in ledger.LOCK_COLUMNS:
        g[c] = g[c].astype(object)
        g.loc[tip, c] = g.loc[tip, "t" + c].to_numpy()
        if c not in text:
            g[c] = pd.to_numeric(g[c], errors="coerce")
    g.loc[tip, "lock_timing"] = "tip"
    g.loc[after & ~tip & has5, "lock_timing"] = "5 h fallback"
    return g


def lock_timing_counts(native):
    """{timing: games} for the native v11-family locks from TIP_LOCK_FROM:
    the internal split the tip-lock amendment keeps (tip vs 5 h fallback)."""
    g = tracked_locks(native)
    if g is None or not len(g):
        return {}
    g = g[g["slate_date"].astype(str).ge(TIP_LOCK_FROM) & g["basis"].eq("native")]
    return {k: int(v) for k, v in g["lock_timing"].replace("", "missed").value_counts().items()}


def model_predictions(native):
    """Every native v11 winner forecast at its frozen five-hour lock.

    No betting threshold or market-price requirement. Both model routes and
    neutral-input tags count; later probabilities/tags never replace the lock.
    Opening games and unknown stages remain separate from games 1-9 and 10+.
    """
    if native is None or not len(native):
        return pd.DataFrame()
    g = drop_void_locks(native).copy()          # stale game-log locks: void
    p = pd.to_numeric(g['lock_p_home'], errors='coerce')
    at = pd.to_datetime(g['lock_snapshot_utc'], utc=True, errors='coerce')
    tip = pd.to_datetime(g['tip_utc'], utc=True, errors='coerce')
    keep = (g['basis'].eq('native') & g['slate_date'].astype(str).ge(FAMILY_SLATE)
            & g['lock_model_tag'].astype(str).str.endswith(FAMILY_TAGS)
            & p.between(0, 1)
            & at.ge(tip - pd.Timedelta(hours=5)) & at.lt(tip))
    g, p = g.loc[keep].copy(), p.loc[keep]
    if not len(g):
        return g
    home = p.ge(.5)
    g['prediction'] = np.where(home, g['home'], g['away'])
    g['prediction_p'] = np.where(home, p, 1 - p)
    result = pd.to_numeric(g['home_won'], errors='coerce')
    g['prediction_won'] = np.where(result.isin([0, 1]),
                                   np.where(home, result, 1 - result), np.nan)
    hp = pd.to_numeric(g['gp_home'], errors='coerce')
    ap = pd.to_numeric(g['gp_away'], errors='coerce')
    gp = np.minimum(hp, ap)
    g['prediction_stage'] = np.select(
        [gp.eq(0), gp.between(1, 9), gp.ge(10)],
        ['opener', 'early', 'established'], default='unknown')
    return g


PREDICTION_ML_COLUMNS = ("ml", "ml_units", "ml_units_null", "ml_run_n", "ml_run_units", "ml_run_roi")

# Owner's ML-focus amendment, 2026-11-10. Same v11 family, one unit on
# every winner pick, no edge or price-band filter; games 10+ are primary.
ML_RULE_REGISTRATION_UTC = "2026-11-10T19:37:57Z"


def moneyline_model_predictions(native, replay=None):
    """Saved v11 locks plus explicitly identified v11 historical replays.

    Owner-authorized mixed record: replay prices are DraftKings closes;
    live prices remain five-hour locks. No synthetic locks are created.
    Native game IDs take precedence even when a lock is missing/void, so
    a replay cannot fill a missed lock or undo an exclusion. Replays must
    be graded, tagged v11 and have a usable DraftKings closing pair.
    """
    live = model_predictions(native)
    live['prediction_source'] = 'live'
    if replay is None or not len(replay):
        return live
    g = replay.copy()
    ids = set(native.game_id.astype(str)) if native is not None and len(native) else set()
    p = pd.to_numeric(g['p_home'], errors='coerce')
    y = pd.to_numeric(g['home_won'], errors='coerce')
    hm = pd.to_numeric(g['close_home_ml'], errors='coerce')
    am = pd.to_numeric(g['close_away_ml'], errors='coerce')
    keep = (g.basis.isin(('reconstructed', 'rebuilt'))
            & g.model_tag.astype(str).str.endswith(FAMILY_TAGS)
            & p.between(0, 1) & y.isin((0, 1))
            & g.close_book.eq(HYPOTHESIS_BOOK)
            & np.isfinite(hm) & np.isfinite(am) & hm.ne(0) & am.ne(0)
            & ~g.game_id.astype(str).isin(ids | set(VOID_LOCKS)))
    g = g.loc[keep].copy()
    # A current-season rebuild supersedes a reconstructed copy of the game.
    g['_priority'] = g.basis.map({'reconstructed': 0, 'rebuilt': 1})
    g = g.sort_values('_priority', kind='stable').drop_duplicates('game_id', keep='last').drop(columns='_priority')
    if not len(g):
        return live
    p = pd.to_numeric(g.p_home)
    home = p.ge(.5)
    g['prediction'] = np.where(home, g.home, g.away)
    g['prediction_p'] = np.where(home, p, 1-p)
    g['prediction_won'] = np.where(home, pd.to_numeric(g.home_won), 1-pd.to_numeric(g.home_won))
    gp = np.minimum(pd.to_numeric(g.gp_home, errors='coerce'), pd.to_numeric(g.gp_away, errors='coerce'))
    g['prediction_stage'] = np.select([gp.eq(0), gp.between(1, 9), gp.ge(10)],
                                      ['opener', 'early', 'established'], default='unknown')
    g['prediction_source'] = 'replay'
    return pd.concat([live, g], ignore_index=True)


# Public games 1+ record (owner approval, 2026-11-13): early and established
# predictions together; openers and unknown stages stay out. The frozen 10+
# ML rule and every internal record keep their own stages.
PUBLIC_STAGES = ("early", "established")


def public_predictions(predictions):
    """The public pages' games 1+ rows of moneyline_model_predictions."""
    if predictions is None or not len(predictions):
        return predictions
    return predictions[predictions["prediction_stage"].isin(PUBLIC_STAGES)]


def model_prediction_moneyline(predictions, by="stage"):
    """`predictions` (model_predictions) with a flat 1-unit moneyline return
    on each winner pick. Live uses its frozen DraftKings lock price; the
    owner-approved mixed record also accepts identified v11 replays at the
    historical DraftKings close. Rule selection followed historical outcomes.

    ml: the source's moneyline (NaN unless its book is DraftKings with both
    nonzero prices). ml_units: +profit / -1 once graded. ml_units_null: the
    return expected if the lock's no-vig probability is right. ml_run_*: the
    graded, priced picks to date within the same season x stage in tip
    order (n, units, ROI = units / n); never pooled across either. With
    by="source" (the public games 1+ record) the running figures are per
    season x source instead. A pick without a price keeps its W/L and has
    no return.
    """
    d = predictions.copy() if predictions is not None else pd.DataFrame()
    for c in PREDICTION_ML_COLUMNS:
        d[c] = np.nan
    if not len(d):
        return d
    home = d['prediction'].eq(d['home'])
    replay = d['basis'].isin(('reconstructed', 'rebuilt'))
    hml = pd.to_numeric(d['lock_home_ml'].where(~replay, d['close_home_ml']), errors='coerce')
    aml = pd.to_numeric(d['lock_away_ml'].where(~replay, d['close_away_ml']), errors='coerce')
    book = d['lock_book'].where(~replay, d['close_book'])
    priced = book.astype(str).eq(HYPOTHESIS_BOOK) & hml.notna() & aml.notna() & hml.ne(0) & aml.ne(0)
    ml = np.where(home, hml, aml)
    d.loc[priced, 'ml'] = ml[priced]
    won = pd.to_numeric(d['prediction_won'], errors='coerce')
    done = priced & won.isin([0, 1])
    d.loc[done, 'ml_units'] = [market.unit_profit(m, w == 1)
                               for m, w in zip(d.loc[done, 'ml'], won[done])]
    qh = pd.to_numeric(d['lock_q_home'].where(~replay, d['close_q_home']), errors='coerce')
    q = pd.Series(np.where(home, qh, 1 - qh), index=d.index)
    ok = done & q.between(0, 1, inclusive='neither')
    d.loc[ok, 'ml_units_null'] = q[ok] * [market.decimal_payout(m) for m in d.loc[ok, 'ml']] - 1
    order = d[done].sort_values(['tip_utc', 'game_id'])
    key = order['prediction_source'] if by == "source" else order['prediction_stage']
    for _, part in order.groupby([order['season'].astype(int), key], sort=False):
        units = part['ml_units'].cumsum()
        n = np.arange(1, len(part) + 1)
        d.loc[part.index, 'ml_run_n'] = n
        d.loc[part.index, 'ml_run_units'] = units
        d.loc[part.index, 'ml_run_roi'] = units / n
    return d


def model_prediction_moneyline_summary(part):
    """One season x stage of model_prediction_moneyline: dict(n, w, l,
    units, roi, roi_se, roi_null) over graded, priced picks, or None."""
    d = part[part['ml_units'].notna()] if part is not None and len(part) else None
    if d is None or not len(d):
        return None
    u = d['ml_units'].to_numpy(float)
    n, w = len(u), int((u > 0).sum())
    null = d['ml_units_null'].to_numpy(float)
    replay = d['basis'].isin(('reconstructed', 'rebuilt'))
    qh = pd.to_numeric(d['lock_q_home'].where(~replay, d['close_q_home']), errors='coerce')
    hml = pd.to_numeric(d['lock_home_ml'].where(~replay, d['close_home_ml']), errors='coerce')
    aml = pd.to_numeric(d['lock_away_ml'].where(~replay, d['close_away_ml']), errors='coerce')
    bench = qh.between(0, 1, inclusive='neither')
    fav_home = qh[bench].ge(.5)
    fav_ml = np.where(fav_home, hml[bench], aml[bench])
    fav_won = fav_home.to_numpy() == pd.to_numeric(d.loc[bench, 'home_won']).eq(1).to_numpy()
    fav_units = [market.unit_profit(m, won) for m, won in zip(fav_ml, fav_won)]
    return dict(n=n, w=w, l=n - w, units=float(u.sum()), roi=float(u.mean()),
                roi_se=float(u.std(ddof=1) / np.sqrt(n)) if n > 1 else float('nan'),
                roi_null=float(np.nanmean(null)) if np.isfinite(null).any() else float('nan'),
                fav_roi=float(np.mean(fav_units)) if fav_units else float('nan'), fav_n=len(fav_units))


def model_vs_chalk(part, rule_ids=None):
    """The model's pick against always betting the market favourite ("chalk")
    on the same graded games at the same saved price (owner request,
    2026-11-20): live at its DraftKings lock, replay at its DraftKings close;
    the favourite is the higher no-vig side, home at exactly 50%.
    dict(n, model / chalk / differ records, diff, diff_se) or None.
    diff is the paired mean of (model 1u return − chalk 1u return), ± 1 SE;
    `differ` holds the games where the model backs the underdog, the only
    games where the two differ; `rule`, when `rule_ids` is given, the games
    in it (the cell ΔROI both-positive picks). Descriptive only: never a
    rule or filter."""
    d = part[part['ml_units'].notna()] if part is not None and len(part) else None
    if d is None or not len(d):
        return None
    replay = d['basis'].isin(('reconstructed', 'rebuilt'))
    qh = pd.to_numeric(d['lock_q_home'].where(~replay, d['close_q_home']), errors='coerce')
    hml = pd.to_numeric(d['lock_home_ml'].where(~replay, d['close_home_ml']), errors='coerce')
    aml = pd.to_numeric(d['lock_away_ml'].where(~replay, d['close_away_ml']), errors='coerce')
    ok = qh.between(0, 1, inclusive='neither')
    d, qh, hml, aml = d[ok], qh[ok], hml[ok], aml[ok]
    if not len(d):
        return None
    fav_home = qh.ge(.5).to_numpy()
    home_won = pd.to_numeric(d['home_won']).eq(1).to_numpy()
    chalk_won = fav_home == home_won
    chalk = np.array([market.unit_profit(m, w) for m, w in
                      zip(np.where(fav_home, hml, aml), chalk_won)], dtype=float)
    model = d['ml_units'].to_numpy(float)
    model_won = pd.to_numeric(d['prediction_won']).eq(1).to_numpy()
    differ = d['prediction'].eq(d['home']).to_numpy() != fav_home

    def rec(units, won):
        n = len(units)
        return dict(n=n, w=int(won.sum()), units=float(units.sum()),
                    roi=float(units.mean()) if n else float('nan'),
                    se=float(units.std(ddof=1) / np.sqrt(n)) if n > 1 else float('nan'))
    gap = model - chalk
    group = lambda m: dict(n=int(m.sum()), model=rec(model[m], model_won[m]), chalk=rec(chalk[m], chalk_won[m]))  # noqa: E731
    rule = (group(d['game_id'].astype(str).isin(rule_ids).to_numpy()) if rule_ids is not None else None)
    return dict(n=len(d), model=rec(model, model_won), chalk=rec(chalk, chalk_won),
                differ=group(differ), rule=rule,
                diff=float(gap.mean()),
                diff_se=float(gap.std(ddof=1) / np.sqrt(len(gap))) if len(gap) > 1 else float('nan'))


def model_prediction_summary(predictions):
    """W/L for one season/stage, plus a same-game closing-market comparison.

    Wilson 95% intervals remain meaningful for all-win/all-loss samples.
    Market scores use only matched, graded DraftKings closing pairs; missing
    closes never remove a game from the model's full W/L record.
    """
    d = predictions
    if d is None or not len(d):
        return dict(n=0, w=0, l=0, pending=0, accuracy=np.nan,
                    low=np.nan, high=np.nan, comparison=None)
    graded = d[d['prediction_won'].notna()]
    n = len(graded)
    w = int(graded['prediction_won'].sum())
    acc = w / n if n else np.nan
    z = NormalDist().inv_cdf(.975)
    if n:
        denom = 1 + z*z/n
        centre = (acc + z*z/(2*n))/denom
        radius = z*np.sqrt(acc*(1-acc)/n + z*z/(4*n*n))/denom
        low, high = max(0., centre-radius), min(1., centre+radius)
    else:
        low = high = np.nan
    replay = graded['basis'].isin(('reconstructed', 'rebuilt'))
    frozen = graded.assign(p_home=graded['lock_p_home'].where(~replay, graded['p_home']), lean=graded['prediction'])
    paired = with_close(frozen)
    paired = paired[paired['close_book'].eq(HYPOTHESIS_BOOK)]
    return dict(n=n, w=w, l=n-w, pending=len(d)-n, accuracy=acc,
                low=low, high=high, comparison=scoring(paired))


# Winner accuracy by stated probability (owner request, 2026-11-12). Fixed
# before the table was drawn: 5-point bands to 80%, then 80-90% and 90%+.
# Descriptive monitoring dimensions, never a filter or a rule.
CONFIDENCE_BANDS = (0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.90, 1.0)


def prediction_confidence_bands(predictions, bands=CONFIDENCE_BANDS):
    """Model picks by the model's probability beside closing favourites by
    the market's no-vig probability, on identical games.

    The games are model_prediction_summary's matched set: graded, with a
    usable DraftKings closing pair. Each game enters once per side, in the
    band of that side's own probability: the model's pick at its saved P
    (live lock P, replay P), the favourite at the closing no-vig q (home at
    exactly 50%). So one row's two halves hold different games; the totals
    hold the same ones. Returns (rows, total): rows of dict(lo, hi, model,
    market), each half dict(n, w, l, accuracy, stated, se) or None when
    empty, se the spread of the win rate if the stated probability were
    right. ([], None) without matched games.
    """
    d = predictions
    if d is None or not len(d):
        return [], None
    graded = d[d['prediction_won'].notna()]
    replay = graded['basis'].isin(('reconstructed', 'rebuilt'))
    paired = with_close(graded.assign(
        p_home=graded['lock_p_home'].where(~replay, graded['p_home']), lean=graded['prediction']))
    paired = paired[paired['close_book'].eq(HYPOTHESIS_BOOK)]
    if not len(paired):
        return [], None
    y = pd.to_numeric(paired['home_won']).to_numpy(float)
    q = pd.to_numeric(paired['close_q_home']).to_numpy(float)
    fav_home = q >= 0.5
    sides = dict(
        model=(pd.to_numeric(paired['prediction_p']).to_numpy(float),
               pd.to_numeric(paired['prediction_won']).to_numpy(float)),
        market=(np.where(fav_home, q, 1 - q), np.where(fav_home, y, 1 - y)))

    def half(p, won):
        n = len(p)
        if not n:
            return None
        w = int(won.sum())
        return dict(n=n, w=w, l=n - w, accuracy=w / n, stated=float(p.mean()),
                    se=market.excess_se(p))

    edges = np.asarray(bands[1:-1], float)
    rows = []
    for j in range(len(bands) - 1):
        row = dict(lo=bands[j], hi=bands[j + 1])
        for key, (p, won) in sides.items():
            m = np.digitize(p, edges) == j
            row[key] = half(p[m], won[m])
        if row['model'] or row['market']:
            rows.append(row)
    return rows, {key: half(p, won) for key, (p, won) in sides.items()}


def calibration_slope(p, y, min_n=30, iters=50):
    """(slope, se, intercept, se) of the outcome on logit(p): 1 / 0 for a
    calibrated forecast (slope < 1: too confident, > 1: too timid). NaNs
    below min_n rows, without both outcomes, or if the fit separates."""
    p = np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6)
    y = np.asarray(y, float)
    k = np.isfinite(p) & np.isfinite(y)
    p, y = p[k], y[k]
    nan = (float("nan"),) * 4
    if len(y) < min_n or y.min() == y.max():
        return nan
    X = np.column_stack([np.ones(len(p)), np.log(p / (1 - p))])
    b = np.zeros(2)
    try:
        for _ in range(iters):
            mu = 1 / (1 + np.exp(-X @ b))
            H = X.T @ (X * (mu * (1 - mu))[:, None])
            step = np.linalg.solve(H, X.T @ (y - mu))
            b += step
            if np.abs(step).max() < 1e-10:
                break
        cov = np.linalg.inv(H)
    except np.linalg.LinAlgError:
        return nan
    if not np.isfinite(b).all() or abs(b[1]) > 50:
        return nan
    return float(b[1]), float(np.sqrt(cov[1, 1])), float(b[0]), float(np.sqrt(cov[0, 0]))


def lean_calibration(h):
    """The lean's mean model P against its win rate on graded rows:
    dict(n, predicted, actual, diff, se) with se = sqrt(sum p(1-p)) / n,
    the spread of the win rate if the model were right. None without rows."""
    if h is None or not len(h):
        return None
    p = h["p_home"].to_numpy(float)
    y = h["home_won"].to_numpy(float)
    home = lean_is_home(h)
    pl = np.where(home, p, 1 - p)
    won = np.where(home, y == 1, y == 0).astype(float)
    n = len(pl)
    return dict(n=n, predicted=float(pl.mean()), actual=float(won.mean()),
                diff=float(won.mean() - pl.mean()),
                se=float(np.sqrt((pl * (1 - pl)).sum()) / n))


def _lean_row(label, s):
    n = len(s)
    q = s["lean_q"].to_numpy(float)
    ml = s["lean_ml"].to_numpy(float)
    won = s["lean_won"].to_numpy(float)
    be = market.breakeven_prob(ml)
    units = np.array([market.unit_profit(m, w) for m, w in zip(ml, won)])
    wins = int(won.sum())
    return dict(
        band=label, n=n, w=wins, l=n - wins, win=wins / n,
        q=float(q.mean()), excess=float(won.mean() - q.mean()),
        se=market.excess_se(q), ev=float(won.mean() - be.mean()),
        ev_null=market.ev_null(q, be), units=float(np.nansum(units)),
        roi=float(np.nansum(units) / n), model_p=float(s["lean_p"].mean()),
    )


def lean_by_price(h):
    """The model's lean graded at the lean side's closing price, by rung.

    excess = win% - mean no-vig q (calibration vs the market);
    ev     = win% - mean break-even (at the posted price) and is centred on
             `ev_null` (= q - break-even, minus the hold), NOT on zero.
    Descriptive only: the bands are monitoring dimensions, not a filter.
    """
    if h is None or not len(h):
        return [], None
    rung = h["lean_ml"].map(market.ladder_rung)
    rows = []
    for _lo, _hi, label in market.ODDS_LADDER:
        s = h[rung == label]
        if len(s):
            rows.append(_lean_row(label, s))
    return rows, _lean_row("Pooled", h)


PICK_RULES = (
    ("lean", "Lean — the model's favourite"),
    ("value", "Value — side where model P > no-vig market P"),
)
# Rules graded on the pages and in the report. The generic value side is
# retired from display (owner's decision, 2026-10-06): on the reconstructed
# rows its claimed EV at the close was +11 to +16% in every book-season while
# it returned -6 to -11% (null about -4%), and it is picked against the close
# itself. picks() still builds it: the pre-registered HYPOTHESES are
# value-side rules at bettable prices and stay on the scoreboard.
SHOWN_RULES = ("lean",)
EARLY_BELOW = 10     # nba_composite.MIN_GAMES: below it v2 uses the carryover model


def stage(g):
    """(opener, early) masks by the fewer games either team has played:
    opener = game 0 (scored from model v8 on; no rule covers it), early =
    games 1-9, neither = games 10+. Unknown games played
    count as games 10+, as before v8."""
    mn = np.fmin(pd.to_numeric(g["gp_home"], errors="coerce"),
                 pd.to_numeric(g["gp_away"], errors="coerce")).to_numpy()
    return mn == 0, (mn >= 1) & (mn < EARLY_BELOW)


def on_stage(d, hyp):
    """The rows of picks / ats_sides output `d` whose stage a hypothesis
    covers: games 1-9 for an early rule, games 10+ otherwise; game 0 never.
    New early segments require a v9 or v10 tag at the price's own snapshot
    (v10 amendment, 2026-10-28); older tags never enter them."""
    keep = d["early"] if hyp["early"] else ~d["early"] & ~d["opener"]
    if hyp.get("requires_v9"):
        keep = keep & d["model_tag"].astype(str).str.endswith(EARLY_TAG_SUFFIXES)
    return keep


# Snapshot model tags the games 1-9 rows accept (CLAUDE.md amendments of
# 2026-10-23, the v10 and the v11 amendments of 2026-10-28).
EARLY_TAG_SUFFIXES = ("_v9", "_v10", "_v11")
V10_REGISTRATION_UTC = "2026-10-28T18:16:46Z"
# The share of the model's disagreement with the price that outcomes bore out
# at the opening line, games 10+ (research/open_shrinkage.py, 2026-10-22: w
# fitted on the other priced season +0.43 / +0.36; at the close it is ~0).
# Display only: the Picks card's edge and EV read the lean's probability
# pulled toward the market by it (shrink_p); p_home, the lean and the
# hypotheses are never changed.
SHRINK_W = 0.40


def shrink_p(p, q, w=SHRINK_W):
    """sigma(logit q + w (logit p - logit q)): the model's probability with
    only the share w of its disagreement with the no-vig price q kept. Same
    side of q as p; w = 1 gives p, w = 0 gives q. NaN where p or q is."""
    p, q = np.asarray(p, float), np.asarray(q, float)
    with np.errstate(divide="ignore", invalid="ignore"):
        lq = np.log(q / (1 - q))
        x = lq + w * (np.log(p / (1 - p)) - lq)
    return 1 / (1 + np.exp(-x))


def picks(g, price="close"):
    """One flat 1-unit bet per game per pick rule, graded at one price.

    price="open": the opening pair (graded rows; q devigged from it).
    price="first": the first pregame snapshot with a model P and a price
      (native rows, `first_*`), with the model P written at that snapshot:
      what an early bettor had. Its lean is that P's side. price="lock": the
      five-hour lock (`lock_*`), read the same way.
    price="close": the closing pair (every basis; for reconstructed rows the
      value side is chosen against the close itself, i.e. with hindsight on
      the price). price="pre": the pregame snapshot pair -- the price that
      could actually be bet when the row was written (native rows only).

    Returns rows with, per rule and game: the picked side's model P, no-vig
    market P (q), break-even at the posted price, result, and unit P/L, plus
    `fav_units`: 1u on the market favourite of the same game at the same
    price (q > 0.5; exactly 0.5 ties to home), the same-row baseline, and
    `home_units`: 1u on the home side at the same price.
    """
    if g is None or not len(g):
        return pd.DataFrame()
    hml = pd.to_numeric(g[f"{price}_home_ml"], errors="coerce")
    aml = pd.to_numeric(g[f"{price}_away_ml"], errors="coerce")
    qh = price_q_home(g, price)
    ph = pd.to_numeric(g[p_col(price)], errors="coerce")
    won = pd.to_numeric(g["home_won"], errors="coerce")
    ok = (qh.between(0, 1, inclusive="neither") & hml.notna() & aml.notna()
          & ph.notna() & won.isin([0, 1])).to_numpy()
    g, hml, aml, qh, ph, won = (x[ok] for x in (g, hml, aml, qh, ph, won))
    opener, early = stage(g)
    fav_home = (qh >= 0.5).to_numpy()
    fav_units = [market.unit_profit(m, w) for m, w in
                 zip(np.where(fav_home, hml, aml),
                     np.where(fav_home, won, 1 - won))]
    home_units = [market.unit_profit(m, w) for m, w in zip(hml, won)]
    out = []
    for rule, _label in PICK_RULES:
        if rule == "lean":
            home = (ph >= 0.5).to_numpy() if price in SNAPSHOT_PRICES else lean_is_home(g)
            keep = np.ones(len(ph), bool)
        else:
            home = (ph > qh).to_numpy()
            keep = (ph != qh).to_numpy()
        ml = np.where(home, hml, aml)
        d = pd.DataFrame(dict(
            rule=rule, game_id=g["game_id"].to_numpy(), opener=opener, early=early,
            side=np.where(home, g["home"], g["away"]),
            model_p=np.where(home, ph, 1 - ph), q=np.where(home, qh, 1 - qh),
            ml=ml, won=np.where(home, won, 1 - won),
            model_tag=g[tag_col(price)].astype(str).to_numpy(),
            fav_units=fav_units, home_units=home_units))
        d = d[keep]
        d["breakeven"] = market.breakeven_prob(d["ml"])
        d["units"] = [market.unit_profit(m, w) for m, w in zip(d["ml"], d["won"])]
        d["units_null"] = d["q"] * [market.decimal_payout(m) for m in d["ml"]] - 1
        d["edge"] = d["model_p"] - d["q"]
        out.append(d)
    return pd.concat(out, ignore_index=True)


def roi_row(label, d):
    """Flat-stake summary. roi_null is the ROI if the no-vig market is right
    (about minus the hold, ~-4%); an ROI is judged against it, not zero.
    fav_roi is the market favourite on the same games at the same price."""
    n = len(d)
    if not n:
        return None
    u = d["units"].to_numpy(float)
    fav = (d["fav_units"].to_numpy(float) if "fav_units" in d
           else np.full(n, np.nan))
    return dict(
        label=label, n=n, w=int(d["won"].sum()), l=n - int(d["won"].sum()),
        model_p=float(d["model_p"].mean()), q=float(d["q"].mean()),
        breakeven=float(d["breakeven"].mean()), actual=float(d["won"].mean()),
        units=float(u.sum()), roi=float(u.mean()),
        roi_se=float(u.std(ddof=1) / np.sqrt(n)) if n > 1 else float("nan"),
        roi_null=float(d["units_null"].mean()),
        fav_units=float(fav.sum()), fav_roi=float(fav.mean()),
    )


def z_vs_null(r):
    """(ROI - ROI null) / SE; NaN when the SE is undefined."""
    se = r.get("roi_se", float("nan"))
    return ((r["roi"] - r["roi_null"]) / se if np.isfinite(se) and se > 0
            else float("nan"))


def roi_summary(g, price="close"):
    """[(rule label, [roi rows])] for SHOWN_RULES: all picks, and games 10+,
    1-9 and 0 (opening night, from v8) when they mix. Descriptive, not
    filters."""
    p = picks(g, price)
    if not len(p):
        return []
    out = []
    for rule, label in PICK_RULES:
        if rule not in SHOWN_RULES:
            continue
        d = p[p["rule"] == rule]
        rows = [roi_row("All picks", d)]
        late = ~d["early"] & ~d["opener"]
        if (d["early"] | d["opener"]).any() and late.any():
            rows += [roi_row("Games 10+", d[late]), roi_row("Games 1–9", d[d["early"]]),
                     roi_row("Game 0", d[d["opener"]])]
        out.append((label, [r for r in rows if r]))
    return out


def roi_by_band(g, price="close", tags=None):
    """[(rule label, [roi rows])] by the picked side's price rung.

    Each row adds ev = actual - break-even, its null (q - break-even, about
    minus the hold, not zero) and z = (roi - roi_null) / roi_se. `tags`
    keeps only rows with those model tags (e.g. the v3 rows alone).
    Descriptive monitoring dimensions, not a filter: a band that looks good
    in-sample is a hypothesis to test forward.
    """
    p = picks(g, price)
    if not len(p):
        return []
    if tags is not None:
        p = p[p["model_tag"].isin(list(tags))]
        if not len(p):
            return []
    rung = p["ml"].map(market.ladder_rung)
    out = []
    for rule, label in PICK_RULES:
        if rule not in SHOWN_RULES:
            continue
        rows = []
        for _lo, _hi, band in market.ODDS_LADDER:
            d = p[(p["rule"] == rule) & (rung == band)]
            r = roi_row(band, d)
            if r:
                r["ev"] = r["actual"] - r["breakeven"]
                r["ev_null"] = r["q"] - r["breakeven"]
                r["z"] = z_vs_null(r)
                rows.append(r)
        if rows:
            out.append((label, rows))
    return out



def season_rows(g, price="close"):
    """One summary per closing book x season of graded rows `g` (one basis).

    Each: book, season, n, scoring (model vs the close, analysis.scoring)
    and a roi row per SHOWN_RULES rule at `price` (with the same-row favourite). The
    shared source of the Model page's season table and ledger_report.txt.
    """
    h = with_close(g)
    out = []
    for book, hb in book_split(h):
        for season in sorted(hb["season"].dropna().unique(), reverse=True):
            hs = hb[hb["season"] == season]
            p = picks(hs, price)
            rows = {rule: (roi_row(rule, p[p["rule"] == rule]) if len(p) else None)
                    for rule, _label in PICK_RULES if rule in SHOWN_RULES}
            out.append(dict(book=book, season=season, n=len(hs),
                            scoring=scoring(hs), **rows))
    return out

# Pre-registered forward hypotheses (CLAUDE.md; H1-H3 fixed 2026-09-30, H4
# 2026-10-01, amendment A1 (H2-first) 2026-10-01, all before any native rows). The thresholds are frozen: never
# tune them on native data. `hindsight` is the price the reconstructed scan
# found them at; `native` is the price natives are graded at: the latest
# pregame snapshot ("pre", near the close) or the first one ("first", the
# early price, with the model P written then).
HYPOTHESES = (
    dict(key="H1", rule="Games 1–9 · value side · model P − no-vig q ≥ 0.08",
         early=True, favourite=False, min_edge=0.08, hindsight="close",
         native="pre"),
    dict(key="H2", rule="Games 10+ · value side that is the favourite",
         early=False, favourite=True, min_edge=0.0, hindsight="open",
         native="pre"),
    dict(key="H3", rule="Games 10+ · value side · model P − no-vig q ≥ 0.12",
         early=False, favourite=False, min_edge=0.12, hindsight="open",
         native="pre"),
    dict(key="H4", rule="Games 10+ · value side · model P − no-vig q ≥ 0.12",
         early=False, favourite=False, min_edge=0.12, hindsight="open",
         native="first"),
    # Amendment A1 (v5 audit Task A): H2-H4 also scored at the decision-time
    # (first-snapshot) price. H3 there is H4; H2 there is this row. H2 and H3
    # themselves are unchanged.
    dict(key="H2·F", rule="Games 10+ · value side that is the favourite",
         early=False, favourite=True, min_edge=0.0, hindsight="open",
         native="first"),
    # H5 (owner's request, fixed 2026-10-20, before any native row had a model
    # P; research/ats_signal.py): against the spread. The model's home margin
    # sigma * Phi^-1(P), sigma frozen at 13.5; bet its side when |margin +
    # home line| >= 1 pt, main-line prices only (ATS_MAIN_LINE). Native at
    # the first snapshot (first_spread, its prices, first_p_home); hindsight
    # at the same book's open (OPEN_SPREADS).
    dict(key="H5", rule="Games 10+ · ATS: model margin vs the line ≥ 1 pt",
         market="ats", early=False, favourite=False, min_edge=1.0, sigma=13.5,
         hindsight="open", native="first"),
    # H6 (owner's request, fixed 2026-10-20 with H5, before any native row had
    # a model P): H5's rule unchanged, on games 1-9 (the carryover model, no
    # injury-report terms). Same sigma, threshold, price filter and prices.
    dict(key="H6", rule="Games 1–9 · ATS: model margin vs the line ≥ 1 pt",
         market="ats", early=True, favourite=False, min_edge=1.0, sigma=13.5,
         hindsight="open", native="first"),
)
# Amendment registered independently in CLAUDE.md before implementation.
# Keep the original keys and maths available for archival reproduction.
REGISTRATION_UTC = "2026-10-23T19:46:58Z"
RETIRED_KEYS = ("H1", "H2", "H3", "H6")
HYPOTHESES = tuple(dict(h, retired=h["key"] in RETIRED_KEYS,
                        carry=h["key"] in ("H1", "H6")) for h in HYPOTHESES)
HYPOTHESES += tuple(dict(h, key=h["key"] + "·E", early=True,
                         requires_v9=True,
                         rule=h["rule"].replace("Games 10+", "Games 1–9"),
                         registered_utc=REGISTRATION_UTC, parent=h["key"])
                    for h in HYPOTHESES if h["key"] in ("H4", "H2·F", "H5"))
# Five-hour lock amendment (CLAUDE.md, registered before any lock code or
# snapshot): each active test gets new rows at the lock snapshot (lock_*,
# ledger.LOCK_COLUMNS), same rule, thresholds, prices and stages. The
# first-snapshot rows close with the last slate before the first slate with a
# lock snapshot (lock_activation_slate); the two are never pooled.
LOCK_REGISTRATION_UTC = "2026-10-28T21:30:29Z"
HYPOTHESES += tuple(dict(h, key=h["key"] + "·L", native="lock", lock=True,
                         rule=h["rule"] + " · 5 h lock",
                         registered_utc=LOCK_REGISTRATION_UTC, parent=h["key"])
                    for h in HYPOTHESES if not h.get("retired"))
# Model-family reset amendment (CLAUDE.md, registered before any reset code
# or v11 lock): v11 starts a new model family. From FAMILY_SLATE each lock
# row has a v11-family row (·L·v11), same rule, thresholds, prices and
# stages, that also requires a lock tag ending FAMILY_TAGS on both stages;
# the ·L rows close with the slate before. The public pages read only the
# family rows; the closed rows stay internal. Never pooled.
FAMILY_REGISTRATION_UTC = "2026-10-29T13:58:40Z"
FAMILY_SLATE = "2026-10-29"
FAMILY_TAGS = ("_v11",)
HYPOTHESES = tuple(dict(h, until_slate=FAMILY_SLATE) if h.get("lock") else h
                   for h in HYPOTHESES)
HYPOTHESES += tuple(dict(h, key=h["key"] + "·v11", family="v11", tags=FAMILY_TAGS,
                         from_slate=FAMILY_SLATE, until_slate=None,
                         rule=h["rule"] + " · v11 family",
                         registered_utc=FAMILY_REGISTRATION_UTC, parent=h["key"])
                    for h in HYPOTHESES if h.get("lock"))


# Edge floors and O/U amendment (CLAUDE.md, registered before any floor or
# O/U code and before any v11 lock): the public spread and value-favourite
# tests are the v11-family rows with floors, H5·3 (edge >= 3 points) and
# H2·F·5 (P - q >= 0.05); H4's family rows were public unchanged until
# their retirement (GAP_RETIREMENT_UTC below). The
# old-floor family rows (H5·L·v11, H2·F·L·v11) continue internally as their
# supersets. The O/U test is OU_TESTS below. Never pooled.
FLOOR_REGISTRATION_UTC = "2026-10-29T16:13:38Z"
# Stale game-log locks amendment (CLAUDE.md, registered 2026-11-03T07:12:59Z):
# these 5 h locks were taken while a team's saved game log was behind its
# graded finals (research/stale_log_audit.py; outcome-blind). They are void:
# no tracked test, CLV or model-prediction record reads them. Their frozen
# first and lock values stay in the ledger; void_lock_bets lists the bets they
# made, internally only. From the next slate a stale-log snapshot never locks
# (ledger.upsert_pregame), so this list is closed.
VOID_REGISTRATION_UTC = "2026-11-03T07:12:59Z"
VOID_LOCKS = {
    "401909897": "2026-10-31 PHI @ CHO (CHO, PHI logs behind)",
    "401909909": "2026-11-02 ATL @ IND (IND log behind)",
    "401909910": "2026-11-02 BRK @ NYK (BRK log behind)",
    "401909911": "2026-11-02 WAS @ ORL (ORL log behind)",
    "401909916": "2026-11-02 BOS @ HOU (BOS log behind)",
    "401909919": "2026-11-02 PHO @ GSW (GSW log behind)",
    "401909920": "2026-11-02 TOR @ LAC (TOR, LAC logs behind)",
    "401909921": "2026-11-02 MIA @ LAL (LAL log behind)",
}
_READ_VOID = [False]     # True only inside including_void_locks()


def drop_void_locks(g):
    """Rows of `g` without the void locks (VOID_LOCKS): what every record
    reads at the lock. Unchanged inside including_void_locks()."""
    if _READ_VOID[0] or g is None or not len(g) or "game_id" not in g.columns:
        return g
    return g[~g["game_id"].astype(str).isin(VOID_LOCKS)]


@contextmanager
def including_void_locks():
    """Internal listings only: the rules read the void locks too, so the bets
    they made can be shown beside the records that exclude them."""
    _READ_VOID[0] = True
    try:
        yield
    finally:
        _READ_VOID[0] = False


FLOORS = {"H5": ("H5·3", 3.0, "≥ 3 pts"), "H2·F": ("H2·F·5", 0.05, "P − q ≥ 0.05")}


def _floor_row(h):
    """A family row's floored twin: the same rule, stage, price and tags."""
    k = h["key"].replace("·L·v11", "")
    early = k.endswith("·E")
    root = k[:-2] if early else k
    new, floor, txt = FLOORS[root]
    rule = (h["rule"].replace("≥ 1 pt", txt) if h.get("market") == "ats"
            else h["rule"].replace("the favourite", f"the favourite · {txt}"))
    return dict(h, key=new + ("·E" if early else "") + "·L·v11", min_edge=floor, rule=rule,
                registered_utc=FLOOR_REGISTRATION_UTC, parent=h["key"], public=True)


HYPOTHESES = tuple(dict(h, public=True) if h.get("family") and h["key"].startswith("H4")
                   else h for h in HYPOTHESES)
HYPOTHESES += tuple(_floor_row(h) for h in HYPOTHESES
                    if h.get("family") and h["key"].split("·L")[0].replace("·E", "") in FLOORS)

# Large probability gap (H4) retirement (CLAUDE.md, registered before any
# retirement code; owner's decision after its forward record, not a pre-set
# stopping rule): H4's v11-family rows close with the slate before
# GAP_CLOSE_SLATE and leave the public pages. Like H4's earlier closed rows
# they keep their bets, grades and CLV internally; nothing is rescored.
GAP_RETIREMENT_UTC = "2026-11-10T05:55:00Z"
GAP_CLOSE_SLATE = "2026-11-10"
HYPOTHESES = tuple(dict(h, public=False, until_slate=GAP_CLOSE_SLATE,
                        closed_utc=GAP_RETIREMENT_UTC)
                   if h.get("family") and h["key"].startswith("H4") else h
                   for h in HYPOTHESES)


def active_hypotheses():
    """Three tests, with distinct early/established rows, at the first
    snapshot (closed at the lock's activation), the 5 h lock (closed at the
    v11-family reset), the v11 family's 5 h lock and its floored public
    rows; never pooled. The O/U test is separate (OU_TESTS)."""
    return tuple(h for h in HYPOTHESES if not h.get("retired"))


def family_hypotheses():
    """The live v11-family rows (old floors and floored)."""
    return tuple(h for h in active_hypotheses() if h.get("family"))


# The fields that decide a hypothesis's bets at its hindsight price. The lock
# and family rows change only native-side fields (price, slates, tags;
# native_scope applies them at the native price alone), so in hindsight
# they make their parent's bets.
HINDSIGHT_FIELDS = ("market", "sigma", "early", "favourite", "min_edge",
                    "requires_v9", "hindsight")


def hindsight_twin(hyp):
    """The key of the earliest ancestor (along `parent`) whose hindsight
    bets are hyp's own, or None: e.g. H4·L·v11 -> H4, H4·E·L -> H4·E,
    H5·3·L·v11 -> None (its floor differs)."""
    by_key = {h["key"]: h for h in HYPOTHESES}
    sig = lambda h: tuple(h.get(f) for f in HINDSIGHT_FIELDS)  # noqa: E731
    twin, h = None, hyp
    while h.get("parent") in by_key:
        p = by_key[h["parent"]]
        if p.get("retired") or sig(p) != sig(hyp) or p["hindsight"] == p["native"]:
            break
        twin, h = p["key"], p
    return twin if hyp["hindsight"] != hyp["native"] else None


def public_hypotheses():
    """The tracked rows the public pages show: H5·3 and H2·F·5, each by
    stage, v11 family at the 5 h lock (the O/U test is OU_TESTS). H4's rows
    closed at its retirement (GAP_RETIREMENT_UTC) and are internal."""
    return tuple(h for h in active_hypotheses() if h.get("public"))


def registered_scope(g, hyp):
    """Rows of native `g` a hypothesis registers at its native price: its
    slates (from_slate inclusive, until_slate exclusive; a frame without
    slate dates is not cut) and, for a model family, a tag at that price
    ending one of its `tags`, on both stages. `g` when it has neither."""
    lo, hi, tags = hyp.get("from_slate"), hyp.get("until_slate"), hyp.get("tags")
    if g is None or not len(g) or not (lo or hi or tags):
        return g
    keep = pd.Series(True, index=g.index)
    if "slate_date" in g:
        s = g["slate_date"].astype(str)
        if lo:
            keep &= s >= lo
        if hi:
            keep &= s < hi
    if tags:
        tag = g.get(tag_col(hyp["native"]))
        keep &= tag.astype(str).str.endswith(tags) if tag is not None else False
    return g[keep]


def lock_activation_slate(g):
    """The first slate with a lock snapshot in `g` (ET date string), or None.
    The first-snapshot rows keep only games from earlier slates. Pass the
    whole native ledger: the graders drop ungraded games themselves."""
    if g is None or not len(g) or "lock_snapshot_utc" not in g.columns:
        return None
    s = g.loc[g["lock_snapshot_utc"].notna(), "slate_date"].astype(str)
    return s.min() if len(s) else None


def native_scope(g, hyp, price):
    """The rows a hypothesis may read at `price`: an active first-snapshot
    row stops at the lock's activation slate; at its native price a row
    reads only its registered scope (registered_scope: the ·L rows close at
    the v11-family reset; the family rows start there with v11 lock tags).
    Hindsight prices and retired rows are unchanged."""
    if g is None or not len(g) or hyp.get("retired"):
        return g
    if price == "lock":
        g = drop_void_locks(g)                  # stale game-log locks: void
    if price == hyp["native"]:
        g = registered_scope(g, hyp)
    if not len(g) or price != "first" or hyp.get("lock"):
        return g
    cut = lock_activation_slate(g)
    return g if cut is None else g[g["slate_date"].astype(str) < cut]


def retired_registration():
    """Frozen figures and ungraded native bets at retirement, not live grades."""
    path = Path(__file__).parent / "diagnostics/first_snapshot_registration/retired.json"
    return json.loads(path.read_text())["rules"]


def early_hindsight(recon):
    """Early v9 segments on ESPN BET only; information, never forward evidence."""
    g = on_book(recon, "close", "espnbet")
    out = []
    for hyp in active_hypotheses():
        if not hyp["early"] or hyp.get("lock"):
            continue
        ats = hyp.get("market") == "ats"
        rows = with_open_spreads(g) if ats else g
        d = hypothesis_picks(rows, hyp, hyp["hindsight"])
        r = (ats_row if ats else roi_row)("early hindsight", d) if len(d) else None
        out.append((hyp, r))
    return out

PRICE_NAMES = {"pre": "pregame", "first": "first snapshot", "lock": "5 h lock",
               "lock2": "5 h lock", "lock3": "5 h lock", "open": "open", "close": "close"}


def _hypothesis_members(d, hyp):
    """One membership filter for pending signals and completed grades."""
    if not len(d):
        return d
    keep = on_stage(d, hyp) & (d["edge"] >= hyp["min_edge"])
    if hyp.get("market") != "ats":
        keep &= d["rule"] == "value"
        if hyp["favourite"]:
            keep &= d["q"] > 0.5
    return d[keep]


def hypothesis_signals(g, hyp, price="first"):
    """Registered selections without requiring or fabricating an outcome.

    Reads the probability/tag at the selected price. No prices, thresholds
    or model probabilities are changed; pending selections have no grades.
    """
    if hyp.get("retired") or g is None or not len(g):
        return pd.DataFrame()
    g = native_scope(g, hyp, price)
    if not len(g):
        return pd.DataFrame()
    if hyp.get("market") == "ats":
        return _hypothesis_members(ats_sides(g, price, hyp["sigma"]), hyp)
    ph = pd.to_numeric(g[p_col(price)], errors="coerce")
    qh = price_q_home(g, price)
    hml = pd.to_numeric(g[f"{price}_home_ml"], errors="coerce")
    aml = pd.to_numeric(g[f"{price}_away_ml"], errors="coerce")
    ok = ph.notna() & qh.between(0, 1, inclusive="neither") & hml.notna() & aml.notna() & ph.ne(qh)
    g, ph, qh, hml, aml = (x[ok] for x in (g, ph, qh, hml, aml))
    home = ph > qh
    opener, early = stage(g)
    d = pd.DataFrame(dict(rule="value", game_id=g["game_id"].to_numpy(),
        opener=opener, early=early, side=np.where(home, g["home"], g["away"]),
        model_p=np.where(home, ph, 1 - ph), q=np.where(home, qh, 1 - qh),
        ml=np.where(home, hml, aml), model_tag=g[tag_col(price)].astype(str).to_numpy()))
    d["edge"] = d["model_p"] - d["q"]
    return _hypothesis_members(d, hyp)


def hypothesis_picks(g, hyp, price):
    """The value-side bets one pre-registered rule makes, graded at `price`.
    The edge and "favourite" (q > 0.5) are read at that same price. An ATS
    rule (market "ats") bets the model's side against that price's spread,
    its edge in points (ats_side_picks). Retired rules return no live grades;
    their original figures and bets are read from the immutable archive."""
    if hyp.get("retired"):
        return pd.DataFrame()
    g = native_scope(g, hyp, price)
    if g is None or not len(g):
        return pd.DataFrame()
    if hyp.get("market") == "ats":
        p = ats_side_picks(g, price, hyp["sigma"])
        if not len(p):
            return p
        return _hypothesis_members(p, hyp)
    p = picks(g, price)
    if not len(p):
        return p
    return _hypothesis_members(p, hyp)


# The book behind each graded price (the hypotheses read raw rows: sportsbooks).
PRICE_BOOK = {"first": "first_book", "lock": "lock_book", "pre": "pre_book",
              "open": "close_book", "close": "close_book"}
# The book the pages grade the hypotheses on (owner's decision, 2026-10-21):
# DraftKings only, as ESPN BET is no longer offered. The rules are unchanged;
# a basis keeps the bets whose graded price came from this book (PRICE_BOOK).
# The reconstructed DraftKings rows are 2025-26 from 2025-11-25 (ESPN lists
# DraftKings from then), all games 10+, so H1 and H6 have no hindsight there.
# The registered pooled figures are in CLAUDE.md and research/dk_hypotheses.py.
HYPOTHESIS_BOOK = "dk"


def on_book(g, price, book):
    """Rows of `g` whose `price` came from `book` (every row if book is None)."""
    if book is None or g is None or not len(g):
        return g
    if PRICE_BOOK[price] not in g.columns:      # a frame without that price
        return g.iloc[:0]
    return g[g[PRICE_BOOK[price]].astype(str) == book]


def hypothesis_rows(native, recon, book=None):
    """[(hypothesis, hindsight roi row | None, native roi row | None)].

    Hindsight: reconstructed rows at the price the scan used (pooled over
    seasons and books, as pre-registered, unless `book` keeps one book's
    prices). Native: pregame-locked rows at the hypothesis's native price.
    Never pooled with each other.
    """
    out = []
    for hyp in HYPOTHESES:
        if hyp.get("retired"):
            frozen = retired_registration()[hyp["key"]]
            out.append((hyp, frozen["hindsight_at_retirement"], None))
            continue
        ats = hyp.get("market") == "ats"
        hind = with_open_spreads(recon) if ats and hyp["hindsight"] == "open" else recon
        rows = []
        for g, price, label in ((hind, hyp["hindsight"], "hindsight"),
                                (native, hyp["native"], "native")):
            g = on_book(g, price, book)
            d = hypothesis_picks(g, hyp, price) if g is not None and len(g) else None
            r = ((ats_row if ats else roi_row)(label, d)
                 if d is not None and len(d) else None)
            if r:
                r["z"] = z_vs_null(r)
            rows.append(r)
        out.append((hyp, *rows))
    return out


def hypothesis_by_season(native, recon, keys=("H5", "H5·E", "H5·L", "H5·E·L", "H5·L·v11",
                                              "H5·E·L·v11"), book=None):
    """[(hypothesis, [part])] for the hypotheses in `keys`: the same bets as
    hypothesis_rows (with the same `book`), split by basis x the graded
    price's book x season and never pooled (native first, newest season
    first). part = dict(basis, book, season, price, row); a basis with no
    bets gives one part with book, season and row None."""
    order = {b: i for i, (_, b) in enumerate(market.BOOKS)}
    out = []
    for hyp in active_hypotheses():
        if hyp["key"] not in keys:
            continue
        ats = hyp.get("market") == "ats"
        hind = with_open_spreads(recon) if ats and hyp["hindsight"] == "open" else recon
        parts = []
        for basis, g, price in (("native", native, hyp["native"]),
                                ("reconstructed", hind, hyp["hindsight"])):
            g = on_book(g, price, book)
            d = hypothesis_picks(g, hyp, price) if g is not None and len(g) else None
            if d is None or not len(d):
                parts.append(dict(basis=basis, book=None, season=None, price=price,
                                  row=None))
                continue
            meta = pd.DataFrame(dict(game_id=g["game_id"].astype(str).to_numpy(),
                                     book=g[PRICE_BOOK[price]].to_numpy(),
                                     season=pd.to_numeric(g["season"],
                                                          errors="coerce").to_numpy()))
            d = d.assign(game_id=d["game_id"].astype(str)).merge(meta, on="game_id",
                                                                 how="left")
            groups = sorted(d.groupby(["book", "season"], dropna=False),
                            key=lambda t: (-t[0][1], order.get(t[0][0], 99)))
            for (bk, season), x in groups:      # bk: never shadow `book`
                r = (ats_row if ats else roi_row)(
                    "", x.drop(columns=["book", "season"]).reset_index(drop=True))
                r["z"] = z_vs_null(r)
                parts.append(dict(basis=basis, book=bk, season=season,
                                  price=price, row=r))
        out.append((hyp, parts))
    return out


def hypothesis_groups():
    """HYPOTHESES as distinct bets in hindsight: H4 and H2·F are H3 and H2 at
    the first snapshot, which reconstructed rows lack, so each pair is one
    set of bets there. [(label, hypothesis)], e.g. ("H3 / H4", H3), in
    registration order."""
    out = {}
    for h in active_hypotheses():
        if h.get("lock"):          # the same rule as its parent in hindsight
            continue
        k = (h.get("market"), h["early"], h["favourite"], h["min_edge"],
             h.get("sigma"), h.get("carry", False))
        out.setdefault(k, []).append(h)
    return [(" / ".join(h["key"] for h in hs), hs[0]) for hs in out.values()]


def reprice_at_close(g, d, hyp):
    """Bets `d` (hypothesis_picks at the open, rows of `g`) re-priced at the
    close: same side, the close's price (and, for ATS, its line and the
    cover at that line). `move` is how far the market moved toward each
    bet from open to close: no-vig pp (moneyline) or points (ATS). Drops
    the open's favourite baseline (it priced the open)."""
    if not len(d):
        return d
    m = g.assign(game_id=g["game_id"].astype(str)).set_index("game_id")
    gid = d["game_id"].astype(str)
    home = (d["side"].to_numpy() == m.loc[gid, "home"].to_numpy())
    num = lambda c: pd.to_numeric(m.loc[gid, c], errors="coerce").to_numpy()  # noqa: E731
    out = d.drop(columns=["fav_units"], errors="ignore")
    if hyp.get("market") == "ats":
        line, hso, aso = (num(c) for c in ("close_spread", "close_home_spread_odds",
                                            "close_away_spread_odds"))
        res = np.array([market.ats_result(x, s) for x, s in
                        zip(num("home_pts") - num("away_pts"), line)])
        out["move"] = d["line"].to_numpy() - np.where(home, line, -line)
        out["ml"] = np.where(home, hso, aso)
        qh = np.array([market.devig(h, a) for h, a in zip(hso, aso)])
        out["q"] = np.where(home, qh, 1 - qh)
        out["result"] = np.where(home, res, 1 - res)
        out["units"] = [0.0 if r == 0.5 else market.unit_profit(x, r == 1)
                        for x, r in zip(out["ml"], out["result"])]
    else:
        qh = num("close_q_home")
        q_side = np.where(home, qh, 1 - qh)
        out["move"] = 100 * (q_side - d["q"].to_numpy())
        out["ml"] = np.where(home, num("close_home_ml"), num("close_away_ml"))
        out["q"] = q_side
        out["units"] = [market.unit_profit(x, w) for x, w in zip(out["ml"], out["won"])]
    out = out[np.isfinite(out["q"]) & out["ml"].notna()]
    out["breakeven"] = market.breakeven_prob(out["ml"])
    out["units_null"] = out["q"] * [market.decimal_payout(x) for x in out["ml"]] - 1
    return out


def hypothesis_clv(native, hyp, book=HYPOTHESIS_BOOK):
    """Closing-line value of one hypothesis's graded native bets: how far the
    same book's close moved toward each bet from its registered price (no-vig
    pp, or points for ATS; reprice_at_close). dict(n, mean, se, toward) or
    None. The lock rows' CLV is the lock price against the close."""
    if native is None or not len(native) or hyp.get("retired"):
        return None
    g = native[native["close_book"].astype(str) == book] if book else native
    g = on_book(g, hyp["native"], book)
    d = hypothesis_picks(g, hyp, hyp["native"]) if len(g) else pd.DataFrame()
    if not len(d):
        return None
    c = reprice_at_close(g, d, hyp)
    v = c["move"].to_numpy(float) if len(c) else np.array([])
    v = v[np.isfinite(v)]
    if not v.size:
        return None
    return dict(n=int(v.size), mean=float(v.mean()),
                se=float(v.std(ddof=1) / np.sqrt(v.size)) if v.size > 1 else float("nan"),
                toward=float((v > 0).mean()), unit="pts" if hyp.get("market") == "ats" else "pp")


# The O/U test (CLAUDE.md edge floors and O/U amendment, 2026-10-29): at the
# 5 h lock (ledger lock_ou_*), the totals model's side when |P(over) - q| >=
# OU_FLOOR, q the no-vig P(over) of the book's main-line total; games 10+ and
# 1-9 separate, game 0 never; DraftKings; the totals model's tags only.
OU_FLOOR = 0.05
OU_TAG_SUFFIX = "_ou1"
# The first O/U rows (totals model ou1): closed by the ou2 amendment with the
# last slate before ou2's first native lock; internal workbench and report only.
OU_TESTS = tuple(dict(key=key, early=early, market="ou", native="lock", min_edge=OU_FLOOR,
                      rule=f"Games {'1–9' if early else '10+'} · O/U: model side, "
                           f"|P(over) − q| ≥ {OU_FLOOR:.2f} · 5 h lock · ou1",
                      registered_utc=FLOOR_REGISTRATION_UTC, public=False,
                      tag_suffix=OU_TAG_SUFFIX, closes="ou2")
                 for key, early in (("OU·L", False), ("OU·E·L", True)))
# ou2 (CLAUDE.md O/U model ou2 amendment, registered 2026-11-03T23:05:00Z):
# the totals model with injury-report terms, the same rule at the 5 h lock, in
# new rows from the 2026-10-29 slate. Locks before activation read their
# one-time lock-time rescore (data/nba_ou_rescore.csv; price "lock2", with_ou2),
# later locks their native ou2 values.
OU2_REGISTRATION_UTC = "2026-11-03T23:05:00Z"
OU2_TAG_SUFFIX = "_ou2"
OU_RESCORE_PATH = Path(__file__).resolve().parent / "data" / "nba_ou_rescore.csv"
# The ou2 rows close with the last slate before ou3's first native lock
# (closes="ou3"); public until ou3 is active (public_ou_tests).
OU2_TESTS = tuple(dict(key=key, early=early, market="ou", native="lock2", min_edge=OU_FLOOR,
                       rule=f"Games {'1–9' if early else '10+'} · O/U: model side, "
                            f"|P(over) − q| ≥ {OU_FLOOR:.2f} · 5 h lock · ou2",
                       registered_utc=OU2_REGISTRATION_UTC, public=True,
                       tag_suffix=OU2_TAG_SUFFIX, closes="ou3")
                  for key, early in (("OU·L·ou2", False), ("OU·E·L·ou2", True)))
# ou3 (CLAUDE.md O/U model ou3 amendment, registered 2026-11-06T21:10:26Z): ou2
# plus both teams' days of rest, the same rule at the 5 h lock, in new rows
# from the 2026-10-29 slate. Locks before activation (ou1 / ou2 tags) read
# their one-time lock-time rescore (data/nba_ou3_rescore.csv; price "lock3",
# with_ou3), later locks their native ou3 values.
OU3_REGISTRATION_UTC = "2026-11-06T21:10:26Z"
OU3_TAG_SUFFIX = "_ou3"
OU3_RESCORE_PATH = Path(__file__).resolve().parent / "data" / "nba_ou3_rescore.csv"
OU3_TESTS = tuple(dict(key=key, early=early, market="ou", native="lock3", min_edge=OU_FLOOR,
                       rule=f"Games {'1–9' if early else '10+'} · O/U: model side, "
                            f"|P(over) − q| ≥ {OU_FLOOR:.2f} · 5 h lock · ou3",
                       registered_utc=OU3_REGISTRATION_UTC, public=True,
                       tag_suffix=OU3_TAG_SUFFIX)
                  for key, early in (("OU·L·ou3", False), ("OU·E·L·ou3", True)))
ALL_OU_TESTS = OU3_TESTS + OU2_TESTS + OU_TESTS
OU_PRICE_COLUMNS = {"lock": ("lock_ou_line", "lock_ou_over", "lock_ou_under", "lock_ou_p_over",
                             "lock_ou_tag", "lock_ou_book", "lock_ou_total"),
                    "lock2": ("ou2_line", "ou2_over", "ou2_under", "ou2_p_over",
                              "ou2_tag", "ou2_book", "ou2_total"),
                    "lock3": ("ou3_line", "ou3_over", "ou3_under", "ou3_p_over",
                              "ou3_tag", "ou3_book", "ou3_total"),
                    "first": ("first_ou_line", "first_ou_over", "first_ou_under",
                              "first_ou_p_over", "first_ou_tag", "first_ou_book",
                              "first_ou_total"),
                    "pre": ("pre_ou_line", "pre_ou_over", "pre_ou_under", "ou_p_over",
                            "ou_tag", "pre_book", "ou_total")}


def load_ou_rescore(path=None):
    """The one-time ou2 rescore of earlier locks (ou_rescore.py), or empty."""
    try:
        return pd.read_csv(path or OU_RESCORE_PATH, dtype={"game_id": str})
    except (OSError, ValueError):
        return pd.DataFrame(columns=["game_id", "rescore_ou_tag", "rescore_ou_total",
                                     "rescore_ou_p_over"])


def ou2_activation_slate(g, suffix=OU2_TAG_SUFFIX):
    """The first slate with a native O/U lock whose tag ends `suffix` (ou2 by
    default), or None before that model's activation."""
    if g is None or not len(g) or "lock_ou_tag" not in g:
        return None
    on = g["lock_ou_tag"].astype(str).str.endswith(suffix)
    return str(g.loc[on, "slate_date"].astype(str).min()) if on.any() else None


def ou3_activation_slate(g):
    """The first slate with a native ou3 O/U lock, or None before activation."""
    return ou2_activation_slate(g, OU3_TAG_SUFFIX)


ACTIVATION_SUFFIX = {"ou2": OU2_TAG_SUFFIX, "ou3": OU3_TAG_SUFFIX}


def ou3_active(native=None, model=None):
    """ou3 is live once model/totals.json is an ou3 file (Fit model) or a
    native lock carries an ou3 tag."""
    if ou3_activation_slate(native) is not None:
        return True
    if model is None:
        try:
            import totals
            model = totals.load()
        except Exception:  # noqa: BLE001
            model = None
    if not model:
        return False
    import totals
    return model.get("report") is not None and totals.model_tags(model)[0] == totals.TAG


def public_ou_tests(native=None, model=None):
    """The O/U rows the public pages show: ou3's once active, else ou2's."""
    return OU3_TESTS if ou3_active(native, model) else OU2_TESTS


def load_ou3_rescore(path=None):
    """The one-time ou3 rescore of earlier locks (ou3_rescore.py), or empty."""
    try:
        return pd.read_csv(path or OU3_RESCORE_PATH, dtype={"game_id": str})
    except (OSError, ValueError):
        return pd.DataFrame(columns=["game_id", "rescore_ou_tag", "rescore_ou_total",
                                     "rescore_ou_p_over"])


def with_ou3(g, rescore=None):
    """g with the ou3 lock columns (OU_PRICE_COLUMNS["lock3"]): a native lock
    whose tag ends _ou3 as recorded; an earlier (ou1 / ou2) lock with its
    book, line and prices from lock_ou_* and its model total, P(over) and tag
    from the one-time ou3 rescore; blank otherwise. Native columns are not
    changed."""
    if g is None or not len(g) or "ou3_line" in g.columns or "lock_ou_tag" not in g:
        return g
    rs = load_ou3_rescore() if rescore is None else rescore
    g = g.copy()
    lock, new = OU_PRICE_COLUMNS["lock"], OU_PRICE_COLUMNS["lock3"]
    tag = g["lock_ou_tag"].astype(str)
    native = tag.str.endswith(OU3_TAG_SUFFIX).to_numpy()
    rs = rs.drop_duplicates("game_id").set_index(rs["game_id"].astype(str)) if len(rs) else rs
    gid = g["game_id"].astype(str)
    have = (gid.isin(rs.index) if len(rs) else pd.Series(False, index=g.index)).to_numpy() \
        & ~native & tag.str.endswith((OU_TAG_SUFFIX, OU2_TAG_SUFFIX)).to_numpy()
    for src, dst in zip(lock, new):
        g[dst] = g[src].where(native | have) if src not in ("lock_ou_p_over", "lock_ou_tag",
                                                              "lock_ou_total") else g[src].where(native)
    if have.any():
        r = rs.loc[gid[have]]
        g.loc[have, "ou3_p_over"] = r["rescore_ou_p_over"].to_numpy()
        g.loc[have, "ou3_tag"] = r["rescore_ou_tag"].astype(str).to_numpy()
        g.loc[have, "ou3_total"] = r["rescore_ou_total"].to_numpy()
    return g


def with_ou2(g, rescore=None):
    """g with the ou2 lock columns (OU_PRICE_COLUMNS["lock2"]): a native lock
    whose tag ends _ou2 as recorded; an earlier (ou1) lock with its book,
    line and prices from lock_ou_* and its model total, P(over) and tag from
    the one-time rescore; blank otherwise. Native columns are not changed."""
    if g is None or not len(g) or "ou2_line" in g.columns or "lock_ou_tag" not in g:
        return g
    rs = load_ou_rescore() if rescore is None else rescore
    g = g.copy()
    lock = OU_PRICE_COLUMNS["lock"]
    new = OU_PRICE_COLUMNS["lock2"]
    native = g["lock_ou_tag"].astype(str).str.endswith(OU2_TAG_SUFFIX).to_numpy()
    rs = rs.drop_duplicates("game_id").set_index(rs["game_id"].astype(str)) if len(rs) else rs
    gid = g["game_id"].astype(str)
    have = (gid.isin(rs.index) if len(rs) else pd.Series(False, index=g.index)).to_numpy() \
        & ~native & g["lock_ou_tag"].astype(str).str.endswith(OU_TAG_SUFFIX).to_numpy()
    for src, dst in zip(lock, new):
        g[dst] = g[src].where(native | have) if src not in ("lock_ou_p_over", "lock_ou_tag",
                                                              "lock_ou_total") else g[src].where(native)
    if have.any():
        r = rs.loc[gid[have]]
        g.loc[have, "ou2_p_over"] = r["rescore_ou_p_over"].to_numpy()
        g.loc[have, "ou2_tag"] = r["rescore_ou_tag"].astype(str).to_numpy()
        g.loc[have, "ou2_total"] = r["rescore_ou_total"].to_numpy()
    return g


def ou_sides(g, price="lock"):
    """The totals model's O/U side per game at one snapshot (no result
    needed): line, side ('over' / 'under'), its price (ml), no-vig q and
    model P for that side, edge |P(over) - q(over)|, the model total, tag,
    book, opener / early flags. Main lines only (market.main_line_pair)."""
    if g is None or not len(g) or OU_PRICE_COLUMNS[price][0] not in g.columns:
        return pd.DataFrame()
    lc, oc, uc, pc, tc, bc, Tc = OU_PRICE_COLUMNS[price]
    num = lambda c: pd.to_numeric(g[c], errors="coerce")  # noqa: E731
    line, o, u, p = num(lc), num(oc), num(uc), num(pc)
    ok = (line.notna() & p.between(0, 1)
          & pd.Series([market.main_line_pair(a, b) for a, b in zip(o, u)], index=g.index, dtype=bool))
    if not ok.any():
        return pd.DataFrame()
    g, line, o, u, p = (x[ok] for x in (g, line, o, u, p))
    q = pd.Series([market.devig(a, b) for a, b in zip(o, u)], index=g.index)
    over = (p > q).to_numpy()
    opener, early = stage(g)
    return pd.DataFrame(dict(
        game_id=g["game_id"].to_numpy(), opener=opener, early=early,
        side=np.where(over, "over", "under"), line=line.to_numpy(),
        ml=np.where(over, o, u), q=np.where(over, q, 1 - q),
        model_p=np.where(over, p, 1 - p), edge=(p - q).abs().to_numpy(),
        total=pd.to_numeric(g[Tc], errors="coerce").to_numpy(),
        model_tag=g[tc].astype(str).to_numpy(), book=g[bc].astype(str).to_numpy(),
        slate_date=g["slate_date"].astype(str).to_numpy()), index=g.index)


def _ou_members(d, test, closed_from=None):
    if not len(d):
        return d
    keep = (d["early"] if test["early"] else ~d["early"] & ~d["opener"])
    keep &= (d["model_tag"].str.endswith(test.get("tag_suffix", OU_TAG_SUFFIX))
             & (d["edge"] >= test["min_edge"]))
    keep &= (d["book"] == HYPOTHESIS_BOOK) & (d["slate_date"] >= FAMILY_SLATE)
    if closed_from is not None:                 # a closed row: slates before its successor
        keep &= d["slate_date"] < closed_from
    return d[keep]


def ou_signals(g, test, price=None):
    """The O/U test's selections at `price` (default: the test's own),
    graded or not."""
    price = price or test["native"]
    if price in ("lock", "lock2", "lock3"):
        g = drop_void_locks(g)                  # stale game-log locks: void
    closes = test.get("closes")
    closed_from = ou2_activation_slate(g, ACTIVATION_SUFFIX[closes]) if closes else None
    if price == "lock2":
        g = with_ou2(g)
    elif price == "lock3":
        g = with_ou3(g)
    return _ou_members(ou_sides(g, price), test, closed_from)


def ou_picks(g, test, price=None):
    """The O/U test's bets on finished games: result (1 win, 0 loss, 0.5
    push), units (a push returns the stake), its no-vig null, break-even and
    over_units, 1u on the over of the same game at the same price."""
    price = price or test["native"]
    if price == "lock2":
        g = with_ou2(g)
    elif price == "lock3":
        g = with_ou3(g)
    d = ou_signals(g, test, price)
    if not len(d):
        return d
    pts = (pd.to_numeric(g.loc[d.index, "home_pts"], errors="coerce")
           + pd.to_numeric(g.loc[d.index, "away_pts"], errors="coerce")).to_numpy()
    d = d[np.isfinite(pts)].copy()
    pts = pts[np.isfinite(pts)]
    if not len(d):
        return d
    over_hit = np.where(pts == d["line"], 0.5, (pts > d["line"]).astype(float))
    d["final_total"] = pts
    d["result"] = np.where(d["side"] == "over", over_hit, np.where(over_hit == 0.5, 0.5, 1 - over_hit))
    d["units"] = [0.0 if r == 0.5 else market.unit_profit(m, r == 1)
                  for m, r in zip(d["ml"], d["result"])]
    d["breakeven"] = market.breakeven_prob(d["ml"])
    d["units_null"] = d["q"] * [market.decimal_payout(m) for m in d["ml"]] - 1
    oc = OU_PRICE_COLUMNS[price][1]
    over_ml = pd.to_numeric(g.loc[d.index, oc], errors="coerce").to_numpy()
    d["over_units"] = [0.0 if h == 0.5 else market.unit_profit(m, h == 1)
                       for m, h in zip(over_ml, over_hit)]
    return d


def void_lock_bets(native, book=HYPOTHESIS_BOOK):
    """The bets the void locks (VOID_LOCKS) made: [(test key, picks)] for each
    active 5 h lock row and O/U test with any, read through the unchanged
    rules at the frozen lock. Internal listing only; no record counts them."""
    if native is None or not len(native):
        return []
    g = native[native["game_id"].astype(str).isin(VOID_LOCKS)]
    out = []
    with including_void_locks():
        for hyp in active_hypotheses():
            if hyp.get("native") == "lock" and not hyp.get("retired"):
                out.append((hyp["key"], hypothesis_picks(on_book(g, "lock", book), hyp, "lock")))
        for test in ALL_OU_TESTS:
            out.append((test["key"], ou_picks(g, test)))
    return [(k, d) for k, d in out if d is not None and len(d)]


def ou_row(label, d):
    """Flat-stake O/U summary (ats_row's fields: w-l-push, ROI, its null)
    plus over_roi, the over on the same games at the same price."""
    r = ats_row(label, d)
    if r:
        r["over_roi"] = float(d["over_units"].mean())
    return r


def ou_clv(g, test):
    """Closing-line value of the O/U test's graded bets: the closing total's
    move from the lock line toward each bet, in points (same book).
    dict(n, mean, se, toward, unit) or None."""
    d = ou_picks(g, test)
    if not len(d):
        return None
    close = pd.to_numeric(g.loc[d.index, "close_ou_line"], errors="coerce").to_numpy()
    book = g.loc[d.index, "close_book"].astype(str).to_numpy()
    mv = np.where(d["side"] == "over", close - d["line"], d["line"] - close)
    v = mv[np.isfinite(mv) & (book == d["book"].to_numpy())]
    if not v.size:
        return None
    return dict(n=int(v.size), mean=float(v.mean()),
                se=float(v.std(ddof=1) / np.sqrt(v.size)) if v.size > 1 else float("nan"),
                toward=float((v > 0).mean()), unit="pts")


def lock_status(native, now=None):
    """The five-hour lock's coverage on the native ledger: dict(activation,
    locked, missed, void, lead_median_h, family_locked, off_family) or None before
    activation. `missed` counts games from the activation slate on whose tip
    has passed without a lock; from FAMILY_SLATE on, `family_locked` counts
    locks with a v11-family tag and `off_family` the locks without one (no
    tracked bet, reset amendment)."""
    cut = lock_activation_slate(native)
    if cut is None:
        return None
    g = native[native["slate_date"].astype(str) >= cut]
    tip = pd.to_datetime(g["tip_utc"], utc=True, errors="coerce")
    lock = pd.to_datetime(g["lock_snapshot_utc"], utc=True, errors="coerce")
    now = pd.Timestamp(now) if now is not None else pd.Timestamp.now(tz="UTC")
    now = now.tz_localize("UTC") if now.tzinfo is None else now
    lead = ((tip - lock).dt.total_seconds() / 3600).dropna()
    fam = (g["slate_date"].astype(str) >= FAMILY_SLATE) & lock.notna()
    tag = g["lock_model_tag"] if "lock_model_tag" in g else pd.Series("", index=g.index)
    in_family = tag.astype(str).str.endswith(FAMILY_TAGS)
    return dict(activation=cut, locked=int(lock.notna().sum()),
                missed=int((lock.isna() & (tip <= now)).sum()),
                void=int((lock.notna() & g["game_id"].astype(str).isin(VOID_LOCKS)).sum()),
                lead_median_h=float(lead.median()) if len(lead) else float("nan"),
                family_locked=int((fam & in_family).sum()),
                off_family=int((fam & ~in_family).sum()))


HALF_SEASON = "-02-01"   # the backtest's split: before / from 1 Feb of the end year


def hypothesis_backtest(recon, book):
    """The hypotheses' hindsight on one book's reconstructed rows (the
    Ledger's DraftKings backtest; research/dk_hypotheses.py). Per distinct
    rule (hypothesis_groups): dict(label, hyp, open, close, open_at_close,
    move, halves). open / close: roi rows of its bets at that price;
    open_at_close: the open bets re-priced at the close (reprice_at_close),
    move = dict(mean, se, toward, unit) of the market's move toward them;
    halves: [(name, roi row)] at the registered hindsight price, split at
    1 Feb. Rows are None without bets. Hindsight: these games were in the
    scans that chose the rules."""
    base = on_book(recon, "close", book)
    out = []
    for label, hyp in hypothesis_groups():
        ats = hyp.get("market") == "ats"
        g = with_open_spreads(base) if ats else base
        row_fn = ats_row if ats else roi_row

        def grade(x, price):
            d = hypothesis_picks(x, hyp, price) if x is not None and len(x) else None
            if d is None or not len(d):
                return None, None
            r = row_fn("", d)
            r["z"] = z_vs_null(r)
            return d, r
        d_open, r_open = grade(g, "open")
        r_moved = move = None
        if r_open:
            c = reprice_at_close(g, d_open, hyp)
            if len(c):
                r_moved = row_fn("", c)
                r_moved["z"] = z_vs_null(r_moved)
                v = c["move"].to_numpy(float)
                move = dict(mean=float(v.mean()),
                            se=float(v.std(ddof=1) / np.sqrt(len(v))) if len(v) > 1
                            else float("nan"),
                            toward=float((v > 0).mean()), unit="pts" if ats else "pp")
        halves = []
        if g is not None and len(g):
            end = pd.to_numeric(g["season"], errors="coerce").astype("Int64").astype(str)
            first = (g["slate_date"].astype(str) < end + HALF_SEASON).to_numpy()
            halves = [(name, grade(g[m], hyp["hindsight"])[1])
                      for name, m in (("to 31 Jan", first), ("from 1 Feb", ~first))]
        out.append(dict(label=label, hyp=hyp, open=r_open, close=grade(g, "close")[1],
                        open_at_close=r_moved, move=move, halves=halves))
    return out


# --------------------------------------------------------- against the spread
ATS_SIGMA = 13.5     # pts: SD of margin about the market's expectation. Maps a
                     # stored p_home to a margin for the model's cover %; it
                     # does not change any prediction (p_home is as written).
# The ATS value side (the side the model's margin favours against the line)
# is retired with the moneyline value side (SHOWN_RULES, 2026-10-06): -6.1%,
# -7.4% and -2.7% at the close against a -4.5% null, never above it.
ATS_RULES = (
    ("lean", "Lean ATS — the model's moneyline favourite against the spread"),
)


def ats_picks(g, sigma=ATS_SIGMA):
    """One flat 1-unit spread bet per game per rule at the closing spread.

    Rows need the closing spread line and both spread prices (one book, the
    same as the moneyline close). The model's implied home margin is
    sigma * Phi^-1(p_home); its cover probability for a side is
    Phi((margin + line) / sigma). q is the no-vig cover probability from the
    two spread prices. A push refunds the stake (0 units) and is left out of
    the cover rate.
    """
    if g is None or not len(g):
        return pd.DataFrame()
    line = pd.to_numeric(g["close_spread"], errors="coerce")
    hso = pd.to_numeric(g["close_home_spread_odds"], errors="coerce")
    aso = pd.to_numeric(g["close_away_spread_odds"], errors="coerce")
    ph = pd.to_numeric(g["p_home"], errors="coerce")
    margin = (pd.to_numeric(g["home_pts"], errors="coerce")
              - pd.to_numeric(g["away_pts"], errors="coerce"))
    ok = (line.notna() & hso.notna() & aso.notna() & margin.notna()
          & ph.between(0, 1, inclusive="neither")).to_numpy()
    if not ok.any():
        return pd.DataFrame()
    g, line, hso, aso, ph, margin = (x[ok] for x in (g, line, hso, aso, ph, margin))
    nd = NormalDist()
    mdl_margin = np.array([sigma * nd.inv_cdf(p) for p in ph])
    p_cover_home = np.array([nd.cdf(z) for z in (mdl_margin + line) / sigma])
    q_home = np.array([market.devig(h, a) for h, a in zip(hso, aso)])
    res_home = np.array([market.ats_result(m, s) for m, s in zip(margin, line)])
    out = []
    for rule, _label in ATS_RULES:
        home = lean_is_home(g)
        d = pd.DataFrame(dict(
            rule=rule, game_id=g["game_id"].to_numpy(),
            side=np.where(home, g["home"], g["away"]),
            line=np.where(home, line, -line),
            model_p=np.where(home, p_cover_home, 1 - p_cover_home),
            q=np.where(home, q_home, 1 - q_home),
            ml=np.where(home, hso, aso),
            result=np.where(home, res_home, 1 - res_home)))
        d = d[np.isfinite(d["q"])]
        d["breakeven"] = market.breakeven_prob(d["ml"])
        d["units"] = [0.0 if r == 0.5 else market.unit_profit(m, r == 1)
                      for m, r in zip(d["ml"], d["result"])]
        d["units_null"] = d["q"] * [market.decimal_payout(m) for m in d["ml"]] - 1
        out.append(d)
    return pd.concat(out, ignore_index=True)


def ats_row(label, d):
    """Flat-stake ATS summary. `actual` is covers / (covers + misses), judged
    against break-even at the posted spread price (~52.4% at -110); roi_null
    is the ROI if the no-vig spread is right (minus the hold, ~-4.5%)."""
    n = len(d)
    if not n:
        return None
    r = d["result"].to_numpy(float)
    w, l = int((r == 1).sum()), int((r == 0).sum())
    u = d["units"].to_numpy(float)
    return dict(
        label=label, n=n, w=w, l=l, push=n - w - l,
        model_p=float(d["model_p"].mean()), q=float(d["q"].mean()),
        breakeven=float(d["breakeven"].mean()),
        actual=w / (w + l) if w + l else float("nan"),
        units=float(u.sum()), roi=float(u.mean()),
        roi_se=float(u.std(ddof=1) / np.sqrt(n)) if n > 1 else float("nan"),
        roi_null=float(d["units_null"].mean()),
        **({"fav_roi": float(d["fav_units"].mean())} if "fav_units" in d else {}),
    )


ATS_PRICES = ("first", "lock", "pre", "open", "close")   # *_spread, *_home/away_spread_odds
# A main-line spread price sits in this band (99.96% of the reconstructed
# closes); ESPN's "open" is sometimes an alternate line (-20.5 at +320 for
# a game that closed -11.5 at -110), which is no main-line bet.
ATS_MAIN_LINE = (-135, 115)
# The same book's opening spreads for the reconstructed rows (research/
# ats_signal.py), read only to show H5's hindsight at the open.
OPEN_SPREADS = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                            "diagnostics", "ats_signal", "open_spreads.csv")


def with_open_spreads(g, path=None):
    """`g` with open_spread and its prices from the research cache
    (OPEN_SPREADS), or None without the cache (rows that already carry them
    are returned as is)."""
    if g is None or not len(g) or "open_spread" in g.columns:
        return g
    path = path or OPEN_SPREADS
    if not os.path.exists(path):
        return None
    o = pd.read_csv(path, dtype={"game_id": str})
    cols = ["open_spread", "open_home_spread_odds", "open_away_spread_odds"]
    return g.assign(game_id=g["game_id"].astype(str)).merge(
        o[["game_id"] + cols], on="game_id", how="left")


def ats_sides(g, price, sigma=ATS_SIGMA, own_margin=False):
    """The model's side against one price's spread, per game; no result
    needed (ats_side_picks grades it, ats_card shows it on the Today page).

    price "first": the first snapshot's spread, prices and first_p_home;
    "pre", "open", "close": that spread with p_home. The model's home margin
    is sigma * Phi^-1(P); edge = margin + home line (points): home if
    edge > 0, else away; `edge` is |edge|. Only main-line prices (both sides
    in ATS_MAIN_LINE) and a model P. Per game: opener (game 0), early
    (games 1-9; stage), side,
    home, edge, line (the side's), model_line (the model's line for that
    side, -its margin), ml, q (no-vig cover probability), model_p, own
    (the margin is the model's own), and the home line and prices; indexed
    like `g`.

    own_margin=True (display only, never a registered rule): where a row
    records the model's own margin (margin_home, model v9) it is used in
    place of sigma * Phi^-1(P), with that row's sigma = margin / Phi^-1(P)
    for the cover probability. H5 / H6 keep the frozen conversion.
    """
    if g is None or not len(g) or f"{price}_spread" not in g.columns:
        return pd.DataFrame()
    num = lambda c: pd.to_numeric(g[c], errors="coerce")  # noqa: E731
    line, hso, aso = (num(f"{price}_{c}") for c in
                      ("spread", "home_spread_odds", "away_spread_odds"))
    ph = num(p_col(price))
    ok = (line.notna() & hso.between(*ATS_MAIN_LINE) & aso.between(*ATS_MAIN_LINE)
          & ph.between(0, 1, inclusive="neither")).to_numpy()
    if not ok.any():
        return pd.DataFrame()
    g, line, hso, aso, ph = (x[ok] for x in (g, line, hso, aso, ph))
    nd = NormalDist()
    z = np.array([nd.inv_cdf(p) for p in ph])
    m = sigma * z                                              # model home margin
    sig = np.full(len(m), float(sigma))
    own = np.zeros(len(m), bool)
    if own_margin and price not in SNAPSHOT_PRICES and "margin_home" in g.columns:
        mo = pd.to_numeric(g["margin_home"], errors="coerce").to_numpy(float)
        own = np.isfinite(mo) & (np.abs(z) > 1e-6) & (mo * z > 0)
        m = np.where(own, mo, m)
        sig = np.where(own, mo / np.where(own, z, 1.0), sig)
    edge = m + line.to_numpy()
    home = edge > 0
    q_home = np.array([market.devig(h, a) for h, a in zip(hso, aso)])
    opener, early = stage(g)
    return pd.DataFrame(dict(
        game_id=g["game_id"].to_numpy(), opener=opener, early=early,
        model_tag=g.get(tag_col(price),
                        pd.Series("", index=g.index)).astype(str).to_numpy(),
        side=np.where(home, g["home"], g["away"]), home=home, edge=np.abs(edge),
        line=np.where(home, line, -line), model_line=np.where(home, -m, m),
        model_p=[nd.cdf(abs(e) / s) for e, s in zip(edge, sig)], own=own,
        q=np.where(home, q_home, 1 - q_home), ml=np.where(home, hso, aso),
        home_line=line.to_numpy(), hso=hso.to_numpy(), aso=aso.to_numpy()),
        index=g.index)


def ats_side_picks(g, price, sigma=ATS_SIGMA, own_margin=False):
    """Flat 1u spread bets on the model's side at one price (ats_sides),
    graded: result, units, its no-vig null and break-even, and fav_units,
    1u on the spread favourite of the same game at the same price (pick'em:
    the shorter price; tie: home). Finished games only. own_margin: the
    model's recorded margin where there is one (display only)."""
    if g is None or not len(g):
        return pd.DataFrame()
    margin = (pd.to_numeric(g["home_pts"], errors="coerce")
              - pd.to_numeric(g["away_pts"], errors="coerce"))
    done = margin.notna() & pd.to_numeric(g["home_won"], errors="coerce").isin([0, 1])
    s = ats_sides(g[done], price, sigma, own_margin)
    if not len(s):
        return pd.DataFrame()
    margin, line = margin[s.index], s["home_line"]
    res_home = np.array([market.ats_result(m, x) for m, x in zip(margin, line)])
    fav_home = np.where(line < 0, True, np.where(line > 0, False, s["hso"] <= s["aso"]))

    def units(mls, res):
        return [0.0 if r == 0.5 else market.unit_profit(m, r == 1)
                for m, r in zip(mls, res)]
    d = s[["game_id", "opener", "early", "model_tag", "side", "line", "edge", "model_p", "q", "ml"]].assign(
        result=np.where(s["home"], res_home, 1 - res_home),
        fav_units=units(np.where(fav_home, s["hso"], s["aso"]),
                        np.where(fav_home, res_home, 1 - res_home)))
    d = d[(d["edge"] > 0) & np.isfinite(d["q"])].reset_index(drop=True)
    d["breakeven"] = market.breakeven_prob(d["ml"])
    d["units"] = units(d["ml"], d["result"])
    d["units_null"] = d["q"] * [market.decimal_payout(m) for m in d["ml"]] - 1
    return d


def ats_card(row):
    """The ATS hypothesis (H5 or H5·E) that applies to one ledger row, at its
    native price, exactly as the Ledger grades it: dict(hyp, bet, side,
    line, model_line, ml, edge, model_p, q), bet = edge >= the rule's
    threshold. None when the row has no first snapshot with a main-line
    spread, or no ATS rule covers its games played. A locked row reads its
    public floored rule (H5·3·L·v11 / H5·3·E·L·v11) from the reset slate,
    else its 5 h-lock rule (H5·L / H5·E·L), before the first-snapshot
    rules."""
    g = pd.DataFrame([row])
    hyps = sorted(active_hypotheses(),
                  key=lambda h: (not h.get("public"), not h.get("family"), not h.get("lock")))
    for hyp in hyps:
        if hyp.get("market") != "ats" or not len(registered_scope(g, hyp)):
            continue
        s = ats_sides(g, hyp["native"], hyp["sigma"])
        if not len(s) or not bool(on_stage(s, hyp).iloc[0]):
            continue
        r = s.iloc[0]
        return dict(hyp=hyp, bet=bool(r["edge"] >= hyp["min_edge"]),
                    **{k: r[k] for k in ("side", "line", "model_line", "ml",
                                         "edge", "model_p", "q")})
    return None


def spread_lean(row, sigma=ATS_SIGMA):
    """The model's side against one row's latest pregame spread (pre_spread,
    its prices and p_home, as ats_sides reads them): dict(side, line,
    model_line, ml, edge, model_p, q), or None without a main-line spread or
    a model P. Display only, the Picks card's spread lean, refreshed with the
    pregame row; the graded spread picks are H5 / H5·E (ats_card). A v9 row
    uses the model's own margin (margin_home; own True)."""
    s = ats_sides(pd.DataFrame([row]), "pre", sigma, own_margin=True)
    if not len(s):
        return None
    r = s.iloc[0]
    return {k: r[k] for k in ("side", "line", "model_line", "ml", "edge", "model_p", "q",
                              "own")}


def ats_summary(g, sigma=ATS_SIGMA):
    """[(rule label, [ats rows])] at the closing spread; [] without spreads."""
    p = ats_picks(g, sigma)
    if not len(p):
        return []
    out = []
    for rule, label in ATS_RULES:
        row = ats_row("All picks", p[p["rule"] == rule])
        if row:
            out.append((label, [row]))
    return out


# ATS bands (owner's request, 2026-10-21): the picked side's line (negative =
# laying points) and its spread price, inclusive (lo, hi, label). Descriptive
# monitoring dimensions, not filters (evidence rule 4); every main-line price
# (ATS_MAIN_LINE) and every half-point line falls in exactly one band. Plus
# prices are rare at the main line (under 2% of bets), so they share a band.
ATS_LINE_BANDS = ((-99, -10, "Fav −10 or more"), (-9.5, -6, "Fav −6 to −9.5"),
                  (-5.5, -3, "Fav −3 to −5.5"), (-2.5, 2.5, "Pick'em −2.5 to +2.5"),
                  (3, 5.5, "Dog +3 to +5.5"), (6, 9.5, "Dog +6 to +9.5"),
                  (10, 99, "Dog +10 or more"))
ATS_PRICE_BANDS = ((-1000, -116, "−116 or shorter"), (-115, -111, "−115 to −111"),
                   (-110, -110, "−110"), (-109, 1000, "−109 or longer"))
# Below this many bets a band's SE and z are not shown: a few bets with the
# same result give a near-zero spread and a meaningless z.
BAND_MIN_N = 10


def ats_by_band(d):
    """ATS bets `d` (ats_picks or ats_side_picks rows) by the picked side's
    line and by its spread price: {"line": [row], "price": [row]}, each an
    ats_row labelled with its band plus z vs the ROI null (SE and z left
    out below BAND_MIN_N bets); empty bands are left out. Descriptive,
    never a filter."""
    out = {"line": [], "price": []}
    if d is None or not len(d):
        return out
    for key, col, bands in (("line", "line", ATS_LINE_BANDS),
                            ("price", "ml", ATS_PRICE_BANDS)):
        v = pd.to_numeric(d[col], errors="coerce").to_numpy()
        for lo, hi, label in bands:
            r = ats_row(label, d[(v >= lo) & (v <= hi)])
            if r:
                if r["n"] < BAND_MIN_N:
                    r["roi_se"] = float("nan")
                r["z"] = z_vs_null(r)
                out[key].append(r)
    return out


def ats_lean_by_band(g, sigma=ATS_SIGMA):
    """The lean ATS bets at the closing spread (ats_picks) by band."""
    p = ats_picks(g, sigma)
    return ats_by_band(p[p["rule"] == "lean"] if len(p) else p)


def hypothesis_ats_bands(native, recon, book=None):
    """[(hypothesis, {"native": bands, "hindsight": bands})] for the ATS
    hypotheses: the same bets as hypothesis_rows (with `book`) by the
    picked side's line and spread price (ats_by_band). Descriptive: the
    rules themselves stay as registered."""
    out = []
    for hyp in active_hypotheses():
        if hyp.get("market") != "ats":
            continue
        hind = with_open_spreads(recon) if hyp["hindsight"] == "open" else recon
        parts = {}
        for basis, g, price in (("native", native, hyp["native"]),
                                ("hindsight", hind, hyp["hindsight"])):
            g = on_book(g, price, book)
            d = hypothesis_picks(g, hyp, price) if g is not None and len(g) else None
            parts[basis] = ats_by_band(d)
        out.append((hyp, parts))
    return out


# ------------------------------------------------------ market performance --
# The market alone (owner's request, 2026-10-22; build_site's Performance
# page): how the closing prices themselves did, read from the graded rows'
# prices and results only, never a model column. Favourite = the side the
# no-vig close makes more likely (a 50/50 close has none); the spread
# favourite is the side giving points (a pick'em line falls back to the
# moneyline favourite).
FAV_LINE_BANDS = ATS_LINE_BANDS[:4]   # the favourite's line: −10+ ... pick'em


def _se_mean(x):
    x = np.asarray(x, float)
    return float(x.std(ddof=1) / np.sqrt(len(x))) if len(x) > 1 else float("nan")


def market_games(g):
    """One row per graded game with a usable close: the moneyline favourite
    (fav_home, fav_ml, fav_q, fav_won), flat 1-unit P/L at the close for the
    favourite and the underdog with their nulls (q x decimal - 1), and,
    where the closing spread and both its prices are recorded from the same
    book as the moneyline, the spread favourite's line (fav_line <= 0), its
    cover (1 / 0 / 0.5 push), units and null at its spread price, the home
    side's cover, and the line's error (home margin + home line: > 0 means
    home beat the line). Empty frame without rows."""
    if g is None or not len(g):
        return pd.DataFrame()
    num = lambda c: pd.to_numeric(g[c], errors="coerce").to_numpy(float)  # noqa: E731
    q, y = num("close_q_home"), num("home_won")
    hml, aml = num("close_home_ml"), num("close_away_ml")
    margin = num("home_pts") - num("away_pts")
    ok = np.isfinite(q) & np.isfinite(y) & np.isfinite(hml) & np.isfinite(aml) & (q != 0.5)
    fav_home = q > 0.5
    fav_ml = np.where(fav_home, hml, aml)
    dog_ml = np.where(fav_home, aml, hml)
    fav_q = np.where(fav_home, q, 1 - q)
    fav_won = np.where(fav_home, y, 1 - y)
    dec = np.array([market.decimal_payout(m) for m in fav_ml])
    ddec = np.array([market.decimal_payout(m) for m in dog_ml])
    out = pd.DataFrame(dict(
        game_id=g["game_id"].astype(str).to_numpy(),
        slate_date=g["slate_date"].astype(str).to_numpy(),
        fav_home=fav_home, fav_ml=fav_ml, fav_q=fav_q, fav_won=fav_won,
        fav_units=[market.unit_profit(m, w == 1) for m, w in zip(fav_ml, fav_won)],
        fav_null=fav_q * dec - 1,
        dog_units=[market.unit_profit(m, w == 0) for m, w in zip(dog_ml, fav_won)],
        dog_null=(1 - fav_q) * ddec - 1,
        home_won=y))
    hs = num("close_spread") if "close_spread" in g else np.full(len(g), np.nan)
    hso = num("close_home_spread_odds") if "close_home_spread_odds" in g else hs * np.nan
    aso = num("close_away_spread_odds") if "close_away_spread_odds" in g else hs * np.nan
    same = np.ones(len(g), bool)
    if "spread_book" in g and "close_book" in g:
        same = (g["spread_book"].astype(str) == g["close_book"].astype(str)).to_numpy()
    has = np.isfinite(hs) & np.isfinite(hso) & np.isfinite(aso) & np.isfinite(margin) & same
    home_cover = np.array([market.ats_result(mg, s) if h else np.nan
                           for mg, s, h in zip(margin, hs, has)])
    sfav_home = np.where(hs != 0, hs < 0, fav_home)
    sml = np.where(sfav_home, hso, aso)
    sq = np.array([market.devig(h_, a_) if h else np.nan
                   for h_, a_, h in zip(hso, aso, has)])
    sq_fav = np.where(sfav_home, sq, 1 - sq)
    cover = np.where(sfav_home, home_cover, 1 - home_cover)
    out["has_spread"] = has
    out["fav_line"] = np.where(has, -np.abs(hs), np.nan)
    out["fav_cover"] = np.where(has, cover, np.nan)
    out["home_cover"] = home_cover
    out["fav_margin_vs_line"] = np.where(
        has, np.where(sfav_home, margin + hs, -margin - hs), np.nan)
    out["ats_units"] = [0.0 if c == 0.5 else market.unit_profit(m, c == 1) if h else np.nan
                        for c, m, h in zip(cover, sml, has)]
    out["ats_null"] = np.where(has, sq_fav * np.array(
        [market.decimal_payout(m) if h else np.nan for m, h in zip(sml, has)]) - 1, np.nan)
    out["line_error"] = np.where(has, margin + hs, np.nan)
    return out[ok].reset_index(drop=True)


def _su_row(m):
    n = len(m)
    p, w = m["fav_q"].to_numpy(float), m["fav_won"].to_numpy(float)
    return dict(n=n, w=int(w.sum()), l=n - int(w.sum()), actual=float(w.mean()),
                implied=float(p.mean()), diff=float(w.mean() - p.mean()),
                se=float(np.sqrt((p * (1 - p)).sum()) / n),
                fav_roi=float(m["fav_units"].mean()), fav_se=_se_mean(m["fav_units"]),
                fav_null=float(m["fav_null"].mean()),
                dog_roi=float(m["dog_units"].mean()), dog_se=_se_mean(m["dog_units"]),
                dog_null=float(m["dog_null"].mean()))


def _ats_row(m, col="fav_cover"):
    s = m[m["has_spread"]]
    c = s[col].to_numpy(float)
    w, l = int((c == 1).sum()), int((c == 0).sum())
    out = dict(n=len(s), w=w, l=l, push=len(s) - w - l,
               rate=w / (w + l) if w + l else float("nan"),
               se=float(np.sqrt(0.25 / (w + l))) if w + l else float("nan"))
    if col == "fav_cover" and len(s):
        out.update(roi=float(s["ats_units"].mean()), roi_se=_se_mean(s["ats_units"]),
                   null=float(s["ats_null"].mean()),
                   margin=float(s["fav_margin_vs_line"].mean()),
                   margin_se=_se_mean(s["fav_margin_vs_line"]))
    return out


def market_summary(m):
    """The market's season in one dict (market_games rows): su (favourites
    straight up and at the moneyline, underdogs at the moneyline), ats
    (spread favourites), home_ats (home sides) and line (closing line vs the
    final margin: mae, rmse, bias = mean home margin + home line, its se).
    None without rows."""
    if m is None or not len(m):
        return None
    s = m[m["has_spread"]]
    e = s["line_error"].to_numpy(float)
    line = (dict(n=len(e), mae=float(np.abs(e).mean()), rmse=float(np.sqrt((e ** 2).mean())),
                 bias=float(e.mean()), bias_se=_se_mean(e)) if len(e) else None)
    return dict(su=_su_row(m), ats=_ats_row(m) if len(s) else None,
                home_ats=_ats_row(m, "home_cover") if len(s) else None, line=line)


def market_ml_bands(m):
    """[(rung, su row)] by the favourite's closing price (market.ODDS_LADDER),
    empty rungs left out. Descriptive, never a filter."""
    if m is None or not len(m):
        return []
    rung = np.array([market.ladder_rung(x) for x in m["fav_ml"]], dtype=object)
    return [(label, _su_row(m[rung == label])) for _lo, _hi, label in market.ODDS_LADDER
            if (rung == label).any()]


def market_ats_bands(m):
    """[(band, ats row)] by the spread favourite's closing line
    (FAV_LINE_BANDS), empty bands left out."""
    if m is None or not len(m):
        return []
    s = m[m["has_spread"]]
    out = []
    for lo, hi, label in FAV_LINE_BANDS:
        x = s[(s["fav_line"] >= lo) & (s["fav_line"] <= hi)]
        if len(x):
            out.append((label, _ats_row(x)))
    return out


def market_by_side(m):
    """[(label, su row, ats row)] for home and road moneyline favourites."""
    if m is None or not len(m):
        return []
    out = []
    for label, k in (("Home favourites", m["fav_home"]), ("Road favourites", ~m["fav_home"])):
        x = m[k.to_numpy(bool)]
        if len(x):
            out.append((label, _su_row(x),
                        _ats_row(x) if x["has_spread"].any() else None))
    return out


# --------------------------------------------- per-card price context
# The Picks card's "price context" panels (owner's request, 2026-10-23,
# after the XwOBA site's market cards; owner's decision the same day to
# replace the 8 equal-count bands): how sides priced like this card's did.
# A window centred on the card's own key, the price's break-even probability
# (moneyline) or the side's line (spread), so the comparison is always at
# this price: equal-count bands were wide where the model rarely picks (its
# cheapest eighth ran from +600 to -115, and the market there averaged a
# 34% price beside a -115 card). The window starts at CARD_WINDOW and widens
# by half again up to CARD_WINDOW_MAX until CARD_MIN_SIDES market sides fall
# in it. Descriptive only, never a forecast for the game or a filter.
CARD_WINDOW = {"ml": 0.025, "ats": 1.0}        # break-even points / line points
CARD_WINDOW_MAX = {"ml": 0.08, "ats": 3.0}
CARD_MIN_SIDES = 60


def _band_rec(key, won, q, take):
    """Record of one set of picks in one band: n, W-L(-P), realised and implied."""
    n = int(take.sum())
    if not n:
        return None
    r = won[take]
    w, lo = int((r == 1).sum()), int((r == 0).sum())
    decided = w + lo
    return dict(n=n, w=w, l=lo, p=n - decided,
                actual=w / decided if decided else float("nan"),
                implied=float(np.nanmean(q[take])))


def _market_sides(g, kind):
    """Both sides of every graded game at its DraftKings close: (key, won, q),
    the key being the price's break-even probability (moneyline) or the
    side's line (spread; result 1 / 0 / 0.5 push)."""
    num = lambda c: pd.to_numeric(g[c], errors="coerce").to_numpy(float)  # noqa: E731
    if kind == "ml":
        hml, aml, y = num("close_home_ml"), num("close_away_ml"), num("home_won")
        q = num("close_q_home") if "close_q_home" in g else np.array(
            [market.devig(h, a) for h, a in zip(hml, aml)])
        key = np.r_[market.breakeven_prob(hml), market.breakeven_prob(aml)]
        return key, np.r_[y, 1 - y], np.r_[q, 1 - q]
    if "close_spread" not in g:
        return np.array([]), np.array([]), np.array([])
    line, hso, aso = num("close_spread"), num("close_home_spread_odds"), num("close_away_spread_odds")
    if "spread_book" in g:
        same = (g["spread_book"].astype(str) == g["close_book"].astype(str)).to_numpy()
        line = np.where(same, line, np.nan)
    margin = num("home_pts") - num("away_pts")
    cover = np.array([market.ats_result(m, s) for m, s in zip(margin, line)])
    q = np.array([market.devig(h, a) for h, a in zip(hso, aso)])
    return np.r_[line, -line], np.r_[cover, 1 - cover], np.r_[q, 1 - q]


def _model_sides(g, kind, price):
    """The model's picks graded at `price`: (key, won, q, price shown). The
    moneyline lean (picks) or the spread lean (ats_side_picks)."""
    if g is None or not len(g):
        return (np.array([]),) * 4
    if kind == "ml":
        p = picks(g, price)
        p = p[p["rule"] == "lean"] if len(p) else p
        if not len(p):
            return (np.array([]),) * 4
        ml = p["ml"].to_numpy(float)
        return market.breakeven_prob(ml), p["won"].to_numpy(float), p["q"].to_numpy(float), ml
    p = ats_side_picks(g, price)
    if not len(p):
        return (np.array([]),) * 4
    line = p["line"].to_numpy(float)
    return line, p["result"].to_numpy(float), p["q"].to_numpy(float), line


def card_bands(gn, gr, book=HYPOTHESIS_BOOK):
    """{"ml": pool, "ats": pool} for the Picks card panels, from graded native
    (gn) and reconstructed (gr) rows priced by `book` (DraftKings): every
    side the card's window can draw on, by key. Each pool: market (both
    sides of every graded game at the close, native and reconstructed games,
    counted apart in n_market_games), live (native leans at the pregame
    price, as the public record grades them) and rebuilt (reconstructed
    leans at the close; hindsight), never pooled; each (key, won, q). None
    for a pool with fewer than CARD_MIN_SIDES market sides. card_band reads
    one card's window from it."""
    out = {}
    for kind in ("ml", "ats"):
        books = [on_book(g, "close", book) for g in (gn, gr)]
        mk = [_market_sides(g, kind) for g in books if g is not None and len(g)]
        if not mk:
            out[kind] = None
            continue
        m = tuple(np.concatenate([x[i] for x in mk]) for i in range(3))
        ok = np.isfinite(m[0]) & np.isfinite(m[1]) & np.isfinite(m[2])
        if ok.sum() < CARD_MIN_SIDES:
            out[kind] = None
            continue
        live = _model_sides(on_book(gn, "pre", book), kind, "pre")[:3]
        reb = _model_sides(on_book(gr, "close", book), kind, "close")[:3]
        out[kind] = dict(
            market=tuple(x[ok] for x in m), live=live, rebuilt=reb,
            n_market_games=tuple(int(len(g)) if g is not None else 0 for g in books),
            rebuilt_seasons=sorted({int(x) for x in pd.to_numeric(
                books[1]["season"], errors="coerce").dropna()})
            if books[1] is not None and len(books[1]) else [])
    return out


def card_band(pool, key, kind="ml"):
    """One card's price context: the window around its key (the break-even
    probability of its price, or its side's line) and the market, live and
    rebuilt records inside it, each from _band_rec. The window is
    CARD_WINDOW[kind] either side, widened by half again (to at most
    CARD_WINDOW_MAX) until CARD_MIN_SIDES market sides fall in it; None when
    the key is missing or even the widest window holds fewer than
    BAND_MIN_N market sides. dict(lo, hi, width, widened, market, live,
    rebuilt)."""
    if not pool or key is None or not np.isfinite(key):
        return None
    mkey = pool["market"][0]
    w, top = CARD_WINDOW[kind], CARD_WINDOW_MAX[kind]
    while True:
        n = int(((mkey >= key - w) & (mkey <= key + w)).sum())
        if n >= CARD_MIN_SIDES or w >= top:
            break
        w = min(top, w * 1.5)
    if n < BAND_MIN_N:
        return None

    def rec(sides):
        k = np.asarray(sides[0], float)
        if not len(k):
            return None
        return _band_rec(k, np.asarray(sides[1], float), np.asarray(sides[2], float),
                         (k >= key - w) & (k <= key + w))
    return dict(lo=key - w, hi=key + w, width=w, widened=w > CARD_WINDOW[kind] + 1e-12,
                market=rec(pool["market"]), live=rec(pool["live"]),
                rebuilt=rec(pool["rebuilt"]))
