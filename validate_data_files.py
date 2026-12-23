#!/usr/bin/env python3
"""Fail fast on a broken committed CSV (conflict markers, bad schema, dup ids)."""
import glob
import os
import re
import sys

import numpy as np
import pandas as pd

import dfs
import ledger
import market
import player_availability as pav


def ou_errors(df, path):
    """The O/U columns (CLAUDE.md amendment 2026-10-29): first_ou_* and
    lock_ou_* carry a model total, a P(over) in [0, 1], a known book and a
    main-line total; both are before tip, the lock within LOCK_LEAD_HOURS of
    it and not before the first; a close total only on a graded row."""
    errs = []
    tip = pd.to_datetime(df["tip_utc"], utc=True, errors="coerce")
    books = {b for _, b in market.BOOKS}
    num = lambda c: pd.to_numeric(df[c], errors="coerce")  # noqa: E731
    for kind in ("first", "lock"):
        at = pd.to_datetime(df[f"{kind}_ou_snapshot_utc"], utc=True, errors="coerce")
        has = df[f"{kind}_ou_snapshot_utc"].notna()
        if (has & (at.isna() | ~(at < tip))).any():
            errs.append(f"{path}: {kind}_ou snapshot missing a time or not before tip")
        if not df.loc[has, f"{kind}_ou_book"].isin(books).all():
            errs.append(f"{path}: {kind}_ou_book missing or unknown")
        p = num(f"{kind}_ou_p_over")
        if (has & (~p.between(0, 1) | num(f"{kind}_ou_total").isna()
                   | num(f"{kind}_ou_line").isna())).any():
            errs.append(f"{path}: {kind}_ou snapshot without a total, a line or P(over) in [0,1]")
        main = pd.Series([market.main_line_pair(o, u) for o, u in
                          zip(num(f"{kind}_ou_over"), num(f"{kind}_ou_under"))],
                         index=df.index, dtype=bool)
        if (has & ~main).any():
            errs.append(f"{path}: {kind}_ou snapshot on a non-main line")
        if kind == "lock":
            window = pd.Timedelta(hours=ledger.LOCK_LEAD_HOURS, minutes=1)
            if (has & (at < tip - window)).any():
                errs.append(f"{path}: lock_ou snapshot outside its window")
            first = pd.to_datetime(df["first_ou_snapshot_utc"], utc=True, errors="coerce")
            if (has & (first.isna() | (at < first))).any():
                errs.append(f"{path}: lock_ou snapshot without or before first_ou")
    if (num("close_ou_line").notna() & num("home_won").isna()).any():
        errs.append(f"{path}: close total on a pending row")
    return errs


def check(path):
    if not os.path.exists(path):
        return []
    errs = []
    text = open(path, encoding="utf-8").read()
    if any(m in text for m in ("<<<<<<<", ">>>>>>>", "\n=======\n")):
        errs.append(f"{path}: merge-conflict marker")
        return errs
    df = pd.read_csv(path, dtype={"game_id": str})
    if list(df.columns) == ledger.LEGACY_COLUMNS:
        print(f"note {path}: pre-book schema (all prices DraftKings); "
              "rewritten with book columns on the next bot write")
    elif list(df.columns) == ledger.PRE_SPREAD_COLUMNS:
        print(f"note {path}: pre-spread schema; spread columns added on the "
              "next bot write")
    elif list(df.columns) == ledger.PRE_SEEN_COLUMNS:
        print(f"note {path}: pre-decision-time schema; first_report_utc, "
              "first_route and seen_* added (blank) on the next bot write")
    elif list(df.columns) == ledger.PRE_KALSHI_COLUMNS:
        print(f"note {path}: pre-Kalshi schema; kalshi_* columns added "
              "(blank) on the next bot write")
    elif list(df.columns) == ledger.PRE_FIRST_COLUMNS:
        print(f"note {path}: pre-first-snapshot schema; first_* columns added "
              "(blank) on the next bot write")
    elif list(df.columns) == ledger.PRE_PREGAME_SPREAD_COLUMNS:
        print(f"note {path}: pre-pregame-spread schema; pre_spread / "
              "first_spread columns added (blank) on the next write")
    elif list(df.columns) == ledger.PRE_CARRY_COLUMNS:
        print(f"note {path}: pre-v7 schema; carry_p_home / first_carry_p_home "
              "added (blank) on the next write")
    elif list(df.columns) == ledger.PRE_MARGIN_COLUMNS:
        print(f"note {path}: pre-v9 schema; margin_home added (blank) on the "
              "next write")
    elif list(df.columns) == ledger.PRE_LOCK_COLUMNS:
        print(f"note {path}: pre-lock schema; lock_* columns added (blank) on "
              "the next write")
    elif list(df.columns) == ledger.PRE_TLOCK_COLUMNS:
        print(f"note {path}: pre-tip-lock schema; tlock_* columns added (blank) on "
              "the next write")
    elif list(df.columns) == ledger.PRE_OU_COLUMNS:
        print(f"note {path}: pre-O/U schema; the O/U columns are added (blank) on "
              "the next write")
    elif list(df.columns) != ledger.COLUMNS:
        errs.append(f"{path}: columns differ from ledger.COLUMNS")
    if list(df.columns) in (ledger.COLUMNS, ledger.PRE_TLOCK_COLUMNS, ledger.PRE_OU_COLUMNS,
                            ledger.PRE_LOCK_COLUMNS,
                            ledger.PRE_MARGIN_COLUMNS,
                            ledger.PRE_CARRY_COLUMNS,
                            ledger.PRE_PREGAME_SPREAD_COLUMNS,
                            ledger.PRE_KALSHI_COLUMNS, ledger.PRE_SEEN_COLUMNS,
                            ledger.PRE_FIRST_COLUMNS, ledger.PRE_SPREAD_COLUMNS):
        books = {b for _, b in market.BOOKS} | set(market.EXCHANGES)
        for col, q in (("pre_book", "pre_q_home"), ("close_book", "close_q_home")):
            priced = pd.to_numeric(df[q], errors="coerce").notna()
            if not df.loc[priced, col].isin(books).all():
                errs.append(f"{path}: {col} missing or unknown on a priced row")
    # Retired price columns and the preseason CSV remain validated as history.
    if "kalshi_close_q_home" in df.columns:
        kq = pd.to_numeric(df["kalshi_close_q_home"], errors="coerce")
        if (kq.notna() & ~kq.between(0, 1, inclusive="neither")).any():
            errs.append(f"{path}: kalshi_close_q_home outside (0, 1)")
        if (kq.notna() & pd.to_numeric(df["home_won"], errors="coerce").isna()).any():
            errs.append(f"{path}: Kalshi close on a pending row")
    if "close_spread" in df.columns:
        spread = pd.to_numeric(df["close_spread"], errors="coerce")
        if (spread.notna() & pd.to_numeric(df["close_q_home"],
                                           errors="coerce").isna()).any():
            errs.append(f"{path}: close_spread on a row without a moneyline close")
    # a pregame spread comes only with its book's pregame moneyline
    for line, q in (("pre_spread", "pre_q_home"), ("first_spread", "first_q_home"),
                    ("lock_spread", "lock_q_home")):
        if line in df.columns:
            if (pd.to_numeric(df[line], errors="coerce").notna()
                    & pd.to_numeric(df[q], errors="coerce").isna()).any():
                errs.append(f"{path}: {line} on a row without {q}")
    if "first_snapshot_utc" in df.columns:
        first = pd.to_datetime(df["first_snapshot_utc"], utc=True, errors="coerce")
        tip = pd.to_datetime(df["tip_utc"], utc=True, errors="coerce")
        snap = pd.to_datetime(df["snapshot_utc"], utc=True, errors="coerce")
        has = df["first_snapshot_utc"].notna()
        if (has & (first.isna() | ~(first < tip))).any():
            errs.append(f"{path}: first snapshot missing a time or not before tip")
        if (has & snap.notna() & (first > snap)).any():
            errs.append(f"{path}: first snapshot later than the latest snapshot")
        books = {b for _, b in market.BOOKS} | set(market.EXCHANGES)
        if not df.loc[has, "first_book"].isin(books).all():
            errs.append(f"{path}: first_book missing or unknown on a first snapshot")
        if "seen_utc" in df.columns:
            seen = pd.to_datetime(df["seen_utc"], utc=True, errors="coerce")
            hs = df["seen_utc"].notna()
            if (hs & (seen.isna() | ~(seen < tip))).any():
                errs.append(f"{path}: seen_utc missing a time or not before tip")
            if (hs & has & (seen > first)).any():
                errs.append(f"{path}: first snapshot earlier than the row's first sight")
    if "lock_snapshot_utc" in df.columns:
        # the five-hour lock: written once, within LOCK_LEAD_HOURS of tip, with
        # a model P and a known book, never before the first snapshot
        lock = pd.to_datetime(df["lock_snapshot_utc"], utc=True, errors="coerce")
        tip = pd.to_datetime(df["tip_utc"], utc=True, errors="coerce")
        hl = df["lock_snapshot_utc"].notna()
        window = pd.Timedelta(hours=ledger.LOCK_LEAD_HOURS, minutes=1)
        if (hl & (lock.isna() | ~(lock < tip) | (lock < tip - window))).any():
            errs.append(f"{path}: lock snapshot missing a time or outside its window")
        first = pd.to_datetime(df["first_snapshot_utc"], utc=True, errors="coerce")
        if (hl & (first.isna() | (lock < first))).any():
            errs.append(f"{path}: lock snapshot without or before the first snapshot")
        books = {b for _, b in market.BOOKS} | set(market.EXCHANGES)
        if not df.loc[hl, "lock_book"].isin(books).all():
            errs.append(f"{path}: lock_book missing or unknown on a lock snapshot")
        lp = pd.to_numeric(df["lock_p_home"], errors="coerce")
        if (hl & ~lp.between(0, 1)).any():
            errs.append(f"{path}: lock_p_home missing or outside [0,1]")
    if "lock_ou_snapshot_utc" in df.columns:
        errs += ou_errors(df, path)
    if df["game_id"].duplicated().any():
        errs.append(f"{path}: duplicate game_id")
    won = pd.to_numeric(df["home_won"], errors="coerce").dropna()
    if not won.isin([0, 1]).all():
        errs.append(f"{path}: home_won outside {{0,1}}")
    p = pd.to_numeric(df["p_home"], errors="coerce").dropna()
    if not p.between(0, 1).all():
        errs.append(f"{path}: p_home outside [0,1]")
    # Blank carryover columns are valid for the primary-only scorer; existing
    # historical values retain the original probability and stage checks.
    for c in ledger.CARRY_COLUMNS + ledger.FIRST_CARRY_COLUMNS:
        if c in df.columns:
            cp = pd.to_numeric(df[c], errors="coerce")
            if not cp.dropna().between(0, 1).all():
                errs.append(f"{path}: {c} outside [0,1]")
            gp = np.fmin(pd.to_numeric(df["gp_home"], errors="coerce"),
                         pd.to_numeric(df["gp_away"], errors="coerce"))
            if (cp.notna() & ~(gp < 10)).any():
                errs.append(f"{path}: {c} on a game outside games 1-9")
    if "margin_home" in df.columns:
        # a model margin only beside its P, on the same side of 50%
        m = pd.to_numeric(df["margin_home"], errors="coerce")
        pp = pd.to_numeric(df["p_home"], errors="coerce")
        if (m.notna() & pp.isna()).any():
            errs.append(f"{path}: margin_home on a row without p_home")
        if (m.notna() & ~m.between(-60, 60)).any():
            errs.append(f"{path}: margin_home outside +-60")
        if (m.notna() & (m != 0) & ((m > 0) != (pp > 0.5))).any():
            errs.append(f"{path}: margin_home and p_home disagree on the favourite")
    return errs


def check_injuries(path=ledger.INJURY_PATH):
    if not os.path.exists(path):
        return []
    text = open(path, encoding="utf-8").read()
    if any(m in text for m in ("<<<<<<<", ">>>>>>>", "\n=======\n")):
        return [f"{path}: merge-conflict marker"]
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    if list(df.columns) != ledger.INJURY_COLUMNS:
        return [f"{path}: columns differ from ledger.INJURY_COLUMNS"]
    errs = []
    snap = pd.to_datetime(df["snapshot_utc"], utc=True, errors="coerce")
    tip = pd.to_datetime(df["tip_utc"], utc=True, errors="coerce")
    if snap.isna().any() or tip.isna().any():
        errs.append(f"{path}: unparseable snapshot_utc or tip_utc")
    elif (snap >= tip).any():
        errs.append(f"{path}: injury snapshot at or after tip")
    if (df.groupby("game_id")["snapshot_utc"].nunique() > 1).any():
        errs.append(f"{path}: a game mixes injury snapshots")
    return errs


def check_sleeper(path=ledger.SLEEPER_PATH):
    if not os.path.exists(path):
        return []
    text = open(path, encoding="utf-8").read()
    if any(m in text for m in ("<<<<<<<", ">>>>>>>", "\n=======\n")):
        return [f"{path}: merge-conflict marker"]
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    if list(df.columns) != ledger.SLEEPER_COLUMNS:
        return [f"{path}: columns differ from ledger.SLEEPER_COLUMNS"]
    errs = []
    snap = pd.to_datetime(df["snapshot_utc"], utc=True, errors="coerce")
    tip = pd.to_datetime(df["tip_utc"], utc=True, errors="coerce")
    if snap.isna().any() or tip.isna().any():
        errs.append(f"{path}: unparseable snapshot_utc or tip_utc")
    elif (snap >= tip).any():
        errs.append(f"{path}: Sleeper snapshot at or after tip")
    if not df["kind"].isin(ledger.SLEEPER_KINDS).all():
        errs.append(f"{path}: kind other than {ledger.SLEEPER_KINDS}")
    if (df.groupby(["game_id", "kind"])["snapshot_utc"].nunique() > 1).any():
        errs.append(f"{path}: a game's snapshot mixes snapshot times")
    if df.duplicated(["game_id", "kind", "team", "sleeper_id"]).any():
        errs.append(f"{path}: a player twice in one snapshot")
    if not snap.isna().any():
        t = df.assign(_s=snap).groupby(["game_id", "kind"])["_s"].first().unstack()
        if {"first", "pre"} <= set(t.columns) and (t["first"] > t["pre"]).any():
            errs.append(f"{path}: a first snapshot later than the latest one")
    return errs


def check_yahoo(path=dfs.YAHOO_PATH):
    """The DFS page's Yahoo salary snapshot: its columns, one row per slate
    and player, a known position and a positive whole salary and cap."""
    if not os.path.exists(path):
        return []
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    if list(df.columns) != dfs.YAHOO_COLUMNS:
        return [f"{path}: columns differ from dfs.YAHOO_COLUMNS"]
    errs = []
    if df.duplicated(["slate_date", "player_code"]).any():
        errs.append(f"{path}: a player twice on one slate")
    if not df["position"].isin(dfs.POSITIONS).all():
        errs.append(f"{path}: position other than {dfs.POSITIONS}")
    for c in ("salary", "cap"):
        v = pd.to_numeric(df[c], errors="coerce")
        if v.isna().any() or (v <= 0).any() or (v % 1 != 0).any():
            errs.append(f"{path}: {c} missing, non-positive or fractional")
    if any(ledger.parse_utc(t) is None for t in df["start_utc"]):
        errs.append(f"{path}: an unreadable start_utc")
    return errs


def check_box(path):
    """data/nba_box_<y>.csv: past seasons (Box-score history) and this
    season's (the daily build)."""
    text = open(path, encoding="utf-8").read()
    if any(m in text for m in ("<<<<<<<", ">>>>>>>", "\n=======\n")):
        return [f"{path}: merge-conflict marker"]
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    if list(df.columns) != pav.BOX_COLUMNS:
        return [f"{path}: columns differ from player_availability.BOX_COLUMNS"]
    errs = []
    if df["player_id"].str.strip().isin(["", "None", "nan", "NaN"]).any():
        errs.append(f"{path}: a row without a player id")
    if df.duplicated(["game_id", "player_id"]).any():
        errs.append(f"{path}: a player twice in one game")
    y = int(re.search(r"nba_box_(\d{4})\.csv$", path).group(1))
    d = pd.to_datetime(df["date"], errors="coerce")
    if d.isna().any() or (d < pd.Timestamp(f"{y - 1}-10-01")).any() \
            or (d > pd.Timestamp(f"{y}-08-31")).any():
        errs.append(f"{path}: a date outside the {y - 1}-{y % 100:02d} season")
    return errs


def check_pre_box(path):
    """data/nba_box_pre_<y>.csv: preseason box scores (model v8's game-0
    rosters), written once per season."""
    text = open(path, encoding="utf-8").read()
    if any(m in text for m in ("<<<<<<<", ">>>>>>>", "\n=======\n")):
        return [f"{path}: merge-conflict marker"]
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    if list(df.columns) != pav.PRE_COLUMNS:
        return [f"{path}: columns differ from player_availability.PRE_COLUMNS"]
    errs = []
    if df["player_id"].str.strip().isin(["", "None", "nan", "NaN"]).any():
        errs.append(f"{path}: a row without a player id")
    if df.duplicated(["game_id", "player_id"]).any():
        errs.append(f"{path}: a player twice in one game")
    y = int(re.search(r"nba_box_pre_(\d{4})\.csv$", path).group(1))
    d = pd.to_datetime(df["date"], errors="coerce")
    if d.isna().any() or (d < pd.Timestamp(f"{y - 1}-09-01")).any() \
            or (d > pd.Timestamp(f"{y - 1}-12-31")).any():
        errs.append(f"{path}: a date outside the {y - 1}-{y % 100:02d} preseason")
    return errs


def check_ou_rescore(path=None, native_path=ledger.NATIVE_PATH):
    """data/nba_ou_rescore.csv (O/U model ou2 amendment, 2026-11-03): one row
    per native ou1 O/U lock from 2026-10-29, at that lock's own snapshot, an
    ou2 tag, P(over) in [0, 1], a total, and no report later than the lock."""
    import ou_rescore
    path = path or str(ou_rescore.PATH)
    if not os.path.exists(path):
        return []
    errs = []
    r = pd.read_csv(path, dtype={"game_id": str})
    if list(r.columns) != ou_rescore.COLUMNS:
        return [f"{path}: columns differ from ou_rescore.COLUMNS"]
    if r["game_id"].duplicated().any():
        errs.append(f"{path}: duplicate game_id")
    if not r["rescore_ou_tag"].astype(str).str.endswith("_ou2").all():
        errs.append(f"{path}: a tag not ending _ou2")
    p = pd.to_numeric(r["rescore_ou_p_over"], errors="coerce")
    if (~p.between(0, 1) | pd.to_numeric(r["rescore_ou_total"], errors="coerce").isna()).any():
        errs.append(f"{path}: P(over) outside [0,1] or a missing total")
    if (r["slate_date"].astype(str) < ou_rescore.FIRST_SLATE).any():
        errs.append(f"{path}: a slate before {ou_rescore.FIRST_SLATE}")
    lock = pd.to_datetime(r["lock_ou_snapshot_utc"], utc=True, errors="coerce")
    rep = pd.to_datetime(r["rescore_ou_report_utc"], utc=True, errors="coerce")
    if (rep.notna() & (rep > lock)).any():
        errs.append(f"{path}: a report later than its lock")
    if os.path.exists(native_path):
        n = pd.read_csv(native_path, dtype={"game_id": str}).set_index("game_id")
        missing = ~r["game_id"].isin(n.index)
        if missing.any():
            errs.append(f"{path}: a game not in the native ledger")
        ok = r[~missing]
        nl = n.loc[ok["game_id"]]
        same = (pd.to_datetime(nl["lock_ou_snapshot_utc"], utc=True).to_numpy()
                == pd.to_datetime(ok["lock_ou_snapshot_utc"], utc=True).to_numpy())
        if not (nl["lock_ou_tag"].astype(str).str.endswith("_ou1").to_numpy() & same).all():
            errs.append(f"{path}: a row not at its game's native ou1 lock")
    return errs


def check_ou3_rescore(path=None, native_path=ledger.NATIVE_PATH):
    """data/nba_ou3_rescore.csv (O/U model ou3 amendment, 2026-11-06): one row
    per native ou1 / ou2 O/U lock from 2026-10-29 (voided locks excluded), at
    that lock's own snapshot, an ou3 tag, P(over) in [0, 1], a total, days of
    rest in 0..6, and no report later than the lock."""
    import analysis
    import ou3_rescore
    path = path or str(ou3_rescore.PATH)
    if not os.path.exists(path):
        return []
    errs = []
    r = pd.read_csv(path, dtype={"game_id": str})
    if list(r.columns) != ou3_rescore.COLUMNS:
        return [f"{path}: columns differ from ou3_rescore.COLUMNS"]
    if r["game_id"].duplicated().any():
        errs.append(f"{path}: duplicate game_id")
    if not r["rescore_ou_tag"].astype(str).str.endswith("_ou3").all():
        errs.append(f"{path}: a tag not ending _ou3")
    p = pd.to_numeric(r["rescore_ou_p_over"], errors="coerce")
    if (~p.between(0, 1) | pd.to_numeric(r["rescore_ou_total"], errors="coerce").isna()).any():
        errs.append(f"{path}: P(over) outside [0,1] or a missing total")
    rest = pd.to_numeric(r["rescore_ou_rest_tot"], errors="coerce")
    if (~rest.between(0, 2 * ou3_rescore.totals.REST_CAP)).any():
        errs.append(f"{path}: days of rest outside 0..{2 * ou3_rescore.totals.REST_CAP}")
    if (r["slate_date"].astype(str) < ou3_rescore.FIRST_SLATE).any():
        errs.append(f"{path}: a slate before {ou3_rescore.FIRST_SLATE}")
    if r["game_id"].isin(analysis.VOID_LOCKS).any():
        errs.append(f"{path}: a voided lock")
    lock = pd.to_datetime(r["lock_ou_snapshot_utc"], utc=True, errors="coerce")
    rep = pd.to_datetime(r["rescore_ou_report_utc"], utc=True, errors="coerce")
    if (rep.notna() & (rep > lock)).any():
        errs.append(f"{path}: a report later than its lock")
    if os.path.exists(native_path):
        n = pd.read_csv(native_path, dtype={"game_id": str}).set_index("game_id")
        missing = ~r["game_id"].isin(n.index)
        if missing.any():
            errs.append(f"{path}: a game not in the native ledger")
        ok = r[~missing]
        nl = n.loc[ok["game_id"]]
        same = (pd.to_datetime(nl["lock_ou_snapshot_utc"], utc=True).to_numpy()
                == pd.to_datetime(ok["lock_ou_snapshot_utc"], utc=True).to_numpy())
        if not (nl["lock_ou_tag"].astype(str).str.endswith(ou3_rescore.EARLIER).to_numpy()
                & same).all():
            errs.append(f"{path}: a row not at its game's native ou1 / ou2 lock")
    return errs


def shadow_errors():
    """Problems in the shadow Realized WP files (research only)."""
    try:
        import realized_forward
        return list(realized_forward.validate())
    except Exception as exc:
        return [f"shadow Realized WP validation crashed: {exc!r}"]


def cell_forward_errors():
    """Problems in the cell ROI forward log (research only)."""
    try:
        import cell_forward
        return list(cell_forward.validate())
    except Exception as exc:
        return [f"cell ROI forward log validation crashed: {exc!r}"]


def hybrid_forward_errors():
    """Problems in the hybrid shadow record (research only)."""
    try:
        import hybrid_forward
        return list(hybrid_forward.validate())
    except Exception as exc:
        return [f"hybrid shadow record validation crashed: {exc!r}"]


# Cross-checks (input fixes inp2 amendment, CLAUDE.md 2026-11-28): invariants
# the 2026-11-28 sanity check found clean, kept so a regression is caught.
Q_TOL = 5e-4               # saved q are rounded to 5 decimals; real errors are larger
OVERROUND = (1.0, 1.10)    # outside: reported as a note, never a failure
SPREAD_SIGN_MIN = 3.0      # |spread| from which the favourites must agree


def _implied(ml):
    ml = pd.to_numeric(ml, errors="coerce")
    return np.where(ml < 0, -ml / (100 - ml), 100 / (ml + 100))


def box_cross_errors(path):
    """(errors, notes) for a box file: two teams and one home team per game,
    the two margins mirror; a note counts team-games with no minutes."""
    df = pd.read_csv(path, dtype={"game_id": str})
    g = df.groupby(["game_id", "team"]).agg(home=("home", "first"), margin=("margin", "first"),
                                            mins=("minutes", "sum")).reset_index()
    errs, notes = [], []
    per = g.groupby("game_id").agg(n=("team", "size"),
                                   homes=("home", lambda h: int(h.astype(str).eq("True").sum())),
                                   msum=("margin", "sum"))
    bad = per[(per["n"] != 2) | (per["homes"] != 1) | (per["msum"].abs() > 1e-6)]
    if len(bad):
        errs.append(f"{path}: {len(bad)} game(s) without two teams, one home team and "
                    f"mirrored margins (e.g. {', '.join(bad.index[:3])})")
    zero = int((g["mins"] < 1).sum())
    if zero:
        notes.append(f"{path}: {zero} team-game(s) with no minutes recorded")
    return errs, notes


def ledger_cross_errors(path):
    """(errors, notes) for a ledger file: each saved no-vig q recomputes from
    its moneylines, results agree with the scores, locks lie in the 5 h
    window before tip, and lock/close favourites agree between spread and
    moneyline from |spread| >= SPREAD_SIGN_MIN; a note lists implausible
    overrounds."""
    if not os.path.exists(path):
        return [], []
    df = pd.read_csv(path, dtype={"game_id": str})
    errs, notes = [], []
    for p in ("pre", "first", "lock", "tlock", "close"):
        h, a, q = (f"{p}_home_ml", f"{p}_away_ml", f"{p}_q_home")
        if not {h, a, q} <= set(df):
            continue
        ih, ia = _implied(df[h]), _implied(df[a])
        qq = pd.to_numeric(df[q], errors="coerce")
        ok = np.isfinite(ih) & np.isfinite(ia) & qq.notna().to_numpy()
        off = ok & (np.abs(ih / (ih + ia) - qq.to_numpy()) > Q_TOL)
        if off.any():
            errs.append(f"{path}: {p}_q_home differs from its moneylines "
                        f"({', '.join(df.loc[off, 'game_id'][:3])})")
    for p in ("pre", "first", "lock", "open", "close"):
        h, a = f"{p}_home_ml", f"{p}_away_ml"
        if not {h, a} <= set(df):
            continue
        ov = _implied(df[h]) + _implied(df[a])
        odd = np.isfinite(ov) & ((ov < OVERROUND[0]) | (ov > OVERROUND[1]))
        if odd.any():
            notes.append(f"{path}: {p} overround outside {OVERROUND[0]:.2f}-{OVERROUND[1]:.2f} "
                         f"({', '.join(df.loc[odd, 'game_id'][:5])})")
    hp, ap, won = (pd.to_numeric(df[c], errors="coerce") for c in ("home_pts", "away_pts",
                                                                     "home_won"))
    graded = hp.notna() & ap.notna() & won.notna()
    if (graded & ((hp > ap).astype(float) != won)).any():
        errs.append(f"{path}: home_won disagrees with the score")
    tip = pd.to_datetime(df["tip_utc"], utc=True, errors="coerce")
    if "lock_snapshot_utc" in df:
        lock = pd.to_datetime(df["lock_snapshot_utc"], utc=True, errors="coerce")
        lead = (tip - lock).dt.total_seconds() / 3600
        out = lead.notna() & ((lead < 0) | (lead > 5.0 + 1e-6))
        if out.any():
            errs.append(f"{path}: a lock outside the 5 h before tip "
                        f"({', '.join(df.loc[out, 'game_id'][:3])})")
    if "tlock_snapshot_utc" in df:
        tl = pd.to_datetime(df["tlock_snapshot_utc"], utc=True, errors="coerce")
        lead = (tip - tl).dt.total_seconds() / 3600
        out = lead.notna() & ((lead < 0) | (lead > ledger.TIP_LOCK_LEAD_HOURS + 1e-6))
        if out.any():
            errs.append(f"{path}: a tip lock outside the {ledger.TIP_LOCK_LEAD_HOURS} h "
                        f"before tip ({', '.join(df.loc[out, 'game_id'][:3])})")
    for p in ("lock", "close"):
        sp, q = f"{p}_spread", f"{p}_q_home"
        if not {sp, q} <= set(df):
            continue
        s_, q_ = pd.to_numeric(df[sp], errors="coerce"), pd.to_numeric(df[q], errors="coerce")
        bad = (s_.abs() >= SPREAD_SIGN_MIN) & (((s_ < 0) & (q_ < 0.5)) | ((s_ > 0) & (q_ > 0.5)))
        if bad.any():
            errs.append(f"{path}: {p} spread and moneyline favourites disagree "
                        f"({', '.join(df.loc[bad, 'game_id'][:3])})")
    return errs, notes


def cross_check_errors():
    """(errors, notes) over the box files and the native, reconstructed and
    rebuilt ledgers."""
    errs, notes = [], []
    for path in sorted(glob.glob(os.path.join("data", "nba_box_[0-9][0-9][0-9][0-9].csv"))):
        e, n = box_cross_errors(path)
        errs, notes = errs + e, notes + n
    for path in (ledger.NATIVE_PATH, ledger.RECON_PATH, ledger.REBUILT_PATH):
        e, n = ledger_cross_errors(path)
        errs, notes = errs + e, notes + n
    return errs, notes


def main(argv=None):
    # The build passes --shadow-warn: a bad shadow research file is reported
    # but never holds back the ledger commit (pregame snapshots cannot be
    # re-derived after tip). Without the flag (PRs, manual runs) it fails.
    shadow_warn = "--shadow-warn" in (sys.argv[1:] if argv is None else argv)
    shadow = shadow_errors() + cell_forward_errors() + hybrid_forward_errors()
    if shadow_warn:
        for e in shadow:
            print(f"::warning::SHADOW {e}")
        shadow = []
    # cross-checks: warnings in the build (they never hold back a snapshot
    # commit), errors on PRs and manual runs
    cross, notes = cross_check_errors()
    for n in notes:
        print(f"note {n}")
    if shadow_warn:
        for e in cross:
            print(f"::warning::CROSS {e}")
        cross = []
    shadow = shadow + cross
    errs = shadow + check(ledger.NATIVE_PATH) + check(ledger.RECON_PATH) + check_injuries()
    errs += check_ou_rescore() + check_ou3_rescore()
    errs += check_sleeper()
    errs += check_yahoo()
    for path in sorted(glob.glob(os.path.join("data", "nba_box_[0-9][0-9][0-9][0-9].csv"))):
        errs += check_box(path)
    for path in sorted(glob.glob(os.path.join("data", "nba_box_pre_[0-9][0-9][0-9][0-9].csv"))):
        errs += check_pre_box(path)
    errs += check(ledger.PRESEASON_PATH)
    errs += check(ledger.REBUILT_PATH)
    if os.path.exists(ledger.REBUILT_PATH):
        rb = pd.read_csv(ledger.REBUILT_PATH, dtype={"game_id": str})
        if not rb["basis"].eq("rebuilt").all():
            errs.append(f"{ledger.REBUILT_PATH}: basis other than rebuilt")
        if (rb["first_snapshot_utc"].notna().any() or rb["pre_q_home"].notna().any()
                or ("lock_snapshot_utc" in rb and rb["lock_snapshot_utc"].notna().any())):
            errs.append(f"{ledger.REBUILT_PATH}: a pregame price on a rebuilt row")
        if pd.to_numeric(rb["home_won"], errors="coerce").isna().any():
            errs.append(f"{ledger.REBUILT_PATH}: an ungraded rebuilt row")
    for path in (ledger.NATIVE_PATH, ledger.RECON_PATH, ledger.REBUILT_PATH):
        # exchanges: preseason only
        if os.path.exists(path):
            df = pd.read_csv(path, dtype={"game_id": str})
            cols = [c for c in ("pre_book", "close_book", "first_book", "lock_book") if c in df]
            if df[cols].isin(market.EXCHANGES).any().any():
                errs.append(f"{path}: an exchange price outside the preseason ledger")
    if os.path.exists(ledger.PRESEASON_PATH):
        b = pd.read_csv(ledger.PRESEASON_PATH, dtype={"game_id": str})["basis"]
        if not b.eq("preseason").all():
            errs.append(f"{ledger.PRESEASON_PATH}: basis other than preseason")
    if os.path.exists(ledger.PRESEASON_PATH) and os.path.exists(ledger.NATIVE_PATH):
        ids = set(pd.read_csv(ledger.PRESEASON_PATH, dtype={"game_id": str})["game_id"])
        if ids & set(pd.read_csv(ledger.NATIVE_PATH, dtype={"game_id": str})["game_id"]):
            errs.append("a preseason game_id is also in the native ledger")
    for e in errs:
        print("ERROR", e)
    print("data files OK" if not errs else f"{len(errs)} problem(s)")
    return 1 if errs else 0


if __name__ == "__main__":
    sys.exit(main())
