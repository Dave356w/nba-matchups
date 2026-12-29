"""Plain-text ledger report: data/ledger_report.txt and internal workbench copy.

The sibling projects (XWOBA MLB Matchups, NFL composite) each commit a
plain-text readout of the graded ledger, so live numbers can be quoted from
one current file rather than from old PRs. This is the NBA one. Every figure
comes from `analysis` -- the same functions the pages call -- so the report
and the pages agree on the same rows.

Bases are never pooled: native (pregame-locked, forward), the pre-registered
hypotheses and reconstructed rows (hindsight)
each get their own block, split by closing book and season.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import analysis
import ledger
import market

REPORT_NAME = "ledger_report.txt"


def _f(x, fmt):
    return "--" if x is None or not np.isfinite(x) else format(x, fmt)


def _pct(x, d=1):
    return "--" if x is None or not np.isfinite(x) else f"{100 * x:+.{d}f}%"


def _season(season):
    try:
        y = int(float(season))
    except (TypeError, ValueError):
        return "season ?"
    return f"{y - 1}-{y % 100:02d}"


def roi_line(label, r, width=24):
    """One flat-1u line: record, units, ROI +/- SE, its null, z, win vs q,
    and the market favourite on the same games."""
    if not r:
        return f"{label:<{width}} no bets"
    z = analysis.z_vs_null(r)
    rec = f"{r['w']}-{r['l']}"
    return (f"{label:<{width}} n={r['n']:<5} {rec:<9} "
            f"{r['units']:+8.2f}u  ROI {_pct(r['roi']):>7} +/- {_f(100 * r['roi_se'], '.1f'):>4}"
            f"  (null {_pct(r['roi_null'])}, z {_f(z, '+.1f')})"
            f"  win {100 * r['actual']:.1f}% vs q {100 * r['q']:.1f}%"
            f"  | fav {_pct(r.get('fav_roi', np.nan))}")


def scoring_lines(s, indent="    "):
    if not s:
        return [f"{indent}No rows with a closing line."]
    se = s["d_logloss_se"]
    z = s["d_logloss"] / se if np.isfinite(se) and se > 0 else float("nan")
    return [f"{indent}Log loss  model {s['model']['logloss']:.4f}  close "
            f"{s['market']['logloss']:.4f}  model - close {s['d_logloss']:+.4f}"
            f" +/- {_f(se, '.4f')} (1 SE; negative = model better; z {_f(z, '+.1f')})",
            f"{indent}Brier     model {s['model']['brier']:.4f}  close "
            f"{s['market']['brier']:.4f}  model - close {s['d_brier']:+.4f}"
            f" +/- {_f(s['d_brier_se'], '.4f')}",
            f"{indent}Lean accuracy {100 * s['model']['acc']:.1f}%  vs close "
            f"favourite {100 * s['market']['acc']:.1f}%  (accuracy is not "
            "calibration)"]


def _summary_block(h, price, indent="    "):
    out = []
    for label, rows in analysis.roi_summary(h, price):
        out.append(f"{indent}{label}")
        out += [indent + "  " + roi_line(r["label"], r) for r in rows]
    return out


def _sections(g):
    h = analysis.with_close(ledger.graded(g)) if g is not None and len(g) else g
    out = []
    for book, hb in analysis.shown(analysis.book_split(h)):
        for season in sorted(hb["season"].dropna().unique(), reverse=True):
            out.append((book, season, hb[hb["season"] == season]))
    return out


def native_block(native):
    n = len(native)
    graded = ledger.graded(native) if n else native
    pending = n - len(graded)
    lines = [f"== NATIVE (pregame-locked, forward): {n} rows, {len(graded)} "
             f"graded, {pending} pending"]
    secs = _sections(native)
    if not secs:
        lines.append("  No graded native rows with a closing line yet.")
        return lines
    for book, season, h in secs:
        lines.append(f"-- {market.BOOK_NAMES.get(book, book)} close, "
                     f"{_season(season)}: {len(h)} graded on "
                     f"{h['slate_date'].nunique()} slates")
        for price, what in (("first", "first snapshot (earliest priced; model P "
                                      "written then)"),
                            ("lock", "5 h lock (first snapshot within 5 h of tip with current game logs)"),
                            ("pre", "pregame snapshot (last before tip)"),
                            ("close", "close")):
            block = _summary_block(h, price)
            if block:
                lines.append(f"  at the {what}:")
                lines += block
        lines += scoring_lines(analysis.scoring(h), "  ")
    return lines


def void_lines(native, indent="  "):
    """The void locks (stale game-log locks amendment): each game and the bets
    it made at its frozen lock, which no record, CLV or prediction counts."""
    if native is None or not len(native):
        return []
    have = set(native["game_id"].astype(str)) & set(analysis.VOID_LOCKS)
    if not have:
        return []
    out = [f"{indent}VOID (stale game-log locks amendment, registered {analysis.VOID_REGISTRATION_UTC}): "
           f"{len(have)} locks taken with a team's game log behind its graded finals; no record, "
           "CLV or model prediction reads them. Frozen values stay in the ledger."]
    out += [f"{indent}  {gid}  {analysis.VOID_LOCKS[gid]}" for gid in sorted(have)]
    bets = analysis.void_lock_bets(native)
    if not bets:
        return out + [f"{indent}  bets they made: none"]
    out.append(f"{indent}  bets they made at the frozen lock (not in any record):")
    names = native.assign(game_id=native["game_id"].astype(str)).set_index("game_id")
    for key, d in bets:
        res = d["result"] if "result" in d else d["won"]
        for (_, r), x in zip(d.iterrows(), res):
            n = names.loc[str(r.game_id)]
            line = r.get("line")
            line = "" if line is None or pd.isna(line) else f" {line:g}"
            grade = "pending" if pd.isna(x) else {1.0: "W", 0.5: "P", 0.0: "L"}.get(float(x), "?")
            units = "" if pd.isna(r.get("units")) else f"  {r.units:+.2f}u"
            out.append(f"{indent}    {key:<15} {n.slate_date} {n.away} @ {n.home}  {r.side}{line} "
                       f"{r.ml:+.0f}  {grade}{units}")
    return out


def hypotheses_block(native, recon):
    book = analysis.HYPOTHESIS_BOOK
    name = market.BOOK_NAMES.get(book, book)
    lines = ["== PRE-REGISTERED HYPOTHESES (frozen; analysis.HYPOTHESES)",
             "  Native at the registered price beside the hindsight rule on the "
             "reconstructed rows. Never pooled; one season is not a verdict.",
             f"  {name} prices only, as on the Ledger page (ESPN BET is no longer "
             "offered); the registered pooled figures are in CLAUDE.md."]
    lines.append("  ACTIVE: three tests; games 1–9 (·E) and 10+ never pooled. First-snapshot "
                 "rows close at the 5 h lock's activation; the lock rows (·L) start there.")
    lines.append(f"  MODEL-FAMILY RESET (registered {analysis.FAMILY_REGISTRATION_UTC}): the ·L rows "
                 f"close with the slate before {analysis.FAMILY_SLATE}; the v11-family rows (·L·v11, "
                 f"lock tag {'/'.join(analysis.FAMILY_TAGS)}) start there and alone are public.")
    lines.append(f"  EDGE FLOORS (registered {analysis.FLOOR_REGISTRATION_UTC}): the public spread "
                 "and value-favourite tests are H5·3 (edge ≥ 3 pts) and H2·F·5 (P − q ≥ 0.05), "
                 "with H4; the old-floor v11 rows are their internal supersets.")
    lines.append(f"  H4 RETIRED (registered {analysis.GAP_RETIREMENT_UTC}; owner's decision after its "
                 f"forward record): its v11-family rows close with the slate before "
                 f"{analysis.GAP_CLOSE_SLATE} and are internal only; never pooled.")
    st = analysis.lock_status(native) if native is not None and len(native) else None
    if st:
        lines.append(f"  5 h lock active from slate {st['activation']}: {st['locked']} games "
                     f"locked (median {st['lead_median_h']:.1f} h before tip), "
                     f"{st['missed']} missed (no snapshot in the window).")
        lines.append(f"  v11 family from slate {analysis.FAMILY_SLATE}: {st['family_locked']} "
                     f"locked with a family tag, {st['off_family']} locked off-family "
                     "(no tracked bet).")
    else:
        lines.append("  5 h lock: no lock snapshot yet; the first-snapshot rows stay open.")
    lines += void_lines(native)
    for hyp, hind, nat in analysis.hypothesis_rows(native, recon, book=book):
        if hyp.get("retired"):
            continue
        lines.append(f"  {hyp['key']:<12} {hyp['rule']}")
        lines.append("    " + roi_line(f"native @ {analysis.PRICE_NAMES[hyp['native']]}", nat, 26))
        c = analysis.hypothesis_clv(native, hyp, book)
        if c:
            lines.append(f"    {'CLV vs close':<26} {c['mean']:+.2f} {c['unit']} +/- "
                         f"{_f(c['se'], '.2f')} (1 SE), toward the bet {100 * c['toward']:.0f}% "
                         f"of {c['n']}")
        twin = analysis.hindsight_twin(hyp)
        lines.append(f"    {'hindsight @ open':<26} same bets as {twin} above" if twin and hind
                     else "    " + roi_line("hindsight @ open", hind, 26))
    lines += ou_block(native, book)
    lines.append("  EARLY HINDSIGHT ONLY: 276 ESPN BET early games, v9 primary P; "
                 "injury-timing caveat; never native evidence.")
    for hyp, r in analysis.early_hindsight(recon):
        lines.append(f"    {hyp['key']:<7} " + roi_line("ESPN BET @ open", r, 26))
    lines.append("  RETIRED: registered figures and native bets frozen at 2026-10-23T19:46:58Z.")
    for key, r in analysis.retired_registration().items():
        lines.append(f"    {key}: {r['registered_hindsight_text']}; "
                     f"native bets {len(r['native_bets'])}, graded 0 (ungraded at retirement).")
    bt = [b for b in analysis.hypothesis_backtest(recon, book) if b["open"] or b["close"]]
    if bt:
        lines.append(f"  {name} backtest (hindsight; the open bets re-priced at the "
                     "close, and the market's move toward them):")
    for b in bt:
        for label, r in (("@ open", b["open"]), ("@ close", b["close"]),
                         ("open bets @ close", b["open_at_close"])):
            if r:
                lines.append(f"    {b['label']:<10} " + roi_line(label, r, 18))
        m = b["move"]
        if m:
            lines.append(f"    {'':<10} line moved toward the open bets "
                         f"{m['mean']:+.2f} {m['unit']} +/- {m['se']:.2f}")
    bands = [(hyp, parts) for hyp, parts in
             analysis.hypothesis_ats_bands(native, recon, book=book)
             if any(parts[b][k] for b in parts for k in ("line", "price"))]
    if bands:
        lines.append("  H5 games 1–9 / 10+ by the picked side's spread and spread price "
                     "(descriptive, not filters; win = cover rate):")
    for hyp, parts in bands:
        twin = analysis.hindsight_twin(hyp)
        for basis, price in (("native", hyp["native"]),
                             ("hindsight", hyp["hindsight"])):
            if basis == "hindsight" and twin:
                if any(parts[basis][k] for k in ("line", "price")):
                    lines.append(f"    {hyp['key']:<4} hindsight @ "
                                 f"{analysis.PRICE_NAMES[price]}: same bets as {twin} above")
                continue
            for key in ("line", "price"):
                for r in parts[basis][key]:
                    lines.append(f"    {hyp['key']:<4} " + roi_line(
                        f"{basis} @ {analysis.PRICE_NAMES[price]} · {r['label']}",
                        r, 46))
    by = analysis.hypothesis_by_season(native, recon, book=book)
    if by:
        lines.append("  By season, never pooled (basis · the graded price's book · "
                     "season; win = cover rate):")
    for hyp, parts in by:
        twin = analysis.hindsight_twin(hyp)
        for p in parts:
            at = analysis.PRICE_NAMES[p["price"]]
            if p["basis"] == "reconstructed" and twin and p["row"] is not None:
                if p is next(q for q in parts if q["basis"] == "reconstructed"):
                    lines.append(f"    {hyp['key']:<4} reconstructed @ {at}: "
                                 f"same bets as {twin} above")
                continue
            if p["row"] is None:
                label = f"{p['basis']} @ {at}"
            else:
                label = (f"{market.BOOK_NAMES.get(p['book'], p['book'])} "
                         f"{_season(p['season'])} @ {at}")
            lines.append(f"    {hyp['key']:<4} " + roi_line(label, p["row"], 30))
    return lines


def ou_block(native, book):
    """The O/U test's rows (analysis.ALL_OU_TESTS): the ou3 rows and the ou2
    rows (earlier locks at their one-time lock-time rescore), and the closed
    ou1 rows; record, ROI beside its null and CLV, games 10+ and 1-9 apart."""
    act = analysis.ou2_activation_slate(native)
    act3 = analysis.ou3_activation_slate(native)
    lines = [f"  O/U TEST (registered {analysis.FLOOR_REGISTRATION_UTC}): the totals model's side at "
             f"the 5 h lock when |P(over) − q| ≥ {analysis.OU_FLOOR:.2f}; never pooled with the "
             "moneyline and spread tests.",
             f"  ou2 (registered {analysis.OU2_REGISTRATION_UTC}): OU·L·ou2 / OU·E·L·ou2 from "
             f"{analysis.FAMILY_SLATE}; locks before ou2's first native lock "
             f"({act or 'none yet'}) read their one-time lock-time rescore "
             "(data/nba_ou_rescore.csv). ou1 rows OU·L / OU·E·L close before it; never pooled.",
             f"  ou3 (registered {analysis.OU3_REGISTRATION_UTC}; ou2 plus both teams' days of "
             f"rest): OU·L·ou3 / OU·E·L·ou3 from {analysis.FAMILY_SLATE}; locks before ou3's "
             f"first native lock ({act3 or 'none yet'}) read their one-time lock-time rescore "
             "(data/nba_ou3_rescore.csv). The ou2 rows close before it; never pooled."]
    for test in analysis.ALL_OU_TESTS:
        d = analysis.ou_picks(native, test) if native is not None and len(native) else None
        r = analysis.ou_row("", d) if d is not None and len(d) else None
        if r:
            r["z"] = analysis.z_vs_null(r)
        pending = analysis.ou_signals(native, test) if native is not None and len(native) else []
        lines.append(f"  {test['key']:<12} {test['rule']}")
        where = {"lock2": "ou2 @ 5 h lock (rescore/native)",
                 "lock3": "ou3 @ 5 h lock (rescore/native)"}.get(test["native"], "native @ 5 h lock")
        lines.append("    " + roi_line(where, r, 26)
                     + f"  ({len(pending) - (r['n'] if r else 0)} pending)")
        c = analysis.ou_clv(native, test) if native is not None and len(native) else None
        if c:
            lines.append(f"    {'CLV vs close':<26} {c['mean']:+.2f} {c['unit']} +/- "
                         f"{_f(c['se'], '.2f')} (1 SE), toward the bet {100 * c['toward']:.0f}% "
                         f"of {c['n']}")
    return lines


def reconstructed_block(recon):
    lines = ["== RECONSTRUCTED (leave-one-season-out, closing price: HINDSIGHT, "
             "never forward evidence)"]
    secs = _sections(recon)
    if not secs:
        return lines + ["  No reconstructed rows."]
    lines.append("  Season table (lean at the close):")
    lines.append(f"    {'book · season':<24}{'n':>6}{'W-L':>11}{'units':>9}"
                 f"{'ROI':>8}{'+/-':>6}{'null':>8}{'fav ROI':>9}{'LL model-close':>17}")
    for row in analysis.shown(analysis.season_rows(ledger.graded(recon))):
        r, s = row["lean"], row["scoring"]
        if not r:
            continue
        lab = f"{market.BOOK_NAMES.get(row['book'], row['book'])} {_season(row['season'])}"
        lines.append(f"    {lab:<24}{r['n']:>6}{str(r['w']) + '-' + str(r['l']):>11}"
                     f"{r['units']:>+9.2f}{_pct(r['roi']):>8}"
                     f"{_f(100 * r['roi_se'], '.1f'):>6}{_pct(r['roi_null']):>8}"
                     f"{_pct(r['fav_roi']):>9}"
                     f"{s['d_logloss']:>+10.4f} +/- {s['d_logloss_se']:.4f}")
    for book, season, h in secs:
        lines.append(f"-- {market.BOOK_NAMES.get(book, book)} close, "
                     f"{_season(season)}: {len(h)} games")
        lines += _summary_block(h, "close", "  ")
        lines += scoring_lines(analysis.scoring(h), "  ")
    return lines


def as_of(*frames):
    """The newest snapshot time and graded slate in the ledgers. The report is
    stamped from its data, not the clock, so an hourly build that changes no
    row changes no byte and makes no commit."""
    snaps, slates = [], []
    for g in frames:
        if g is None or not len(g):
            continue
        snaps += [str(x) for x in g["snapshot_utc"].dropna() if str(x)]
        gr = ledger.graded(g)
        slates += [str(x) for x in gr["slate_date"].dropna()] if len(gr) else []
    return (max(snaps) if snaps else "none", max(slates) if slates else "none")


def tip_lock_block(native):
    """Tip-lock amendment (CLAUDE.md, 2026-11-29): how the tracked locks
    split by timing from analysis.TIP_LOCK_FROM (internal split)."""
    counts = analysis.lock_timing_counts(native)
    if not counts:
        return [f"== TIP LOCK: tracked picks from the {analysis.TIP_LOCK_FROM} slate read the "
                "last valid snapshot within 2 h of tip, else the 5 h lock; no game yet"]
    parts = ", ".join(f"{k} {v}" for k, v in sorted(counts.items()))
    return [f"== TIP LOCK: tracked picks from the {analysis.TIP_LOCK_FROM} slate read the "
            f"last valid snapshot within 2 h of tip, else the 5 h lock: {parts}"]


def blend_block(native):
    """The blend shadow record (docs/blend_wp_forward_registration.md):
    internal research beside the records, never pooled with them. +/- 1 SE
    as elsewhere in the report; the registered reading is at 95%. A failure
    here leaves one line and never stops the report or the build."""
    try:
        from research import blend_forward as bf
        pop = bf.population(native)
        g = bf.graded(pop)
        lines = [f"== BLEND SHADOW ({bf.VERSION}; registered {bf.REGISTERED_UTC}): internal research, "
                 "never a rule, display or record; not pooled with anything above",
                 f"  P_blend = sigma(logit q_lock + {bf.W:.2f} x (logit P_lock - logit q_lock)); native v11 "
                 f"5 h locks from the {bf.START_SLATE} slate, voids out. +/- is 1 SE.",
                 f"  {len(pop)} locked, {len(g)} graded, {len(pop) - len(g)} pending."]
        primary = None
        for season in sorted(g["season"].unique()) if len(g) else []:
            for key, name in bf.STAGES:
                cell = g[(g["season"] == season) & (g["prediction_stage"] == key)]
                if not len(cell):
                    continue
                s = bf.scores(cell)
                if (key, int(season)) == bf.PRIMARY:
                    primary = s
                r, d, m = s["rows"], s["diffs"]["blend − lock price"], s["diffs"]["blend − model"]
                lines.append(f"  {_season(season)} {name:<10} n={s['n']:<4} log loss blend {r['blend']['ll']:.4f}"
                             f"  lock price {r['lock price']['ll']:.4f}  model {r['model']['ll']:.4f}")
                lines.append(f"    blend - lock price {_f(d['ll'], '+.4f')} +/- {_f(d['ll_se'], '.4f')}"
                             f"   blend - model {_f(m['ll'], '+.4f')} +/- {_f(m['ll_se'], '.4f')}"
                             f"   accuracy blend {100 * r['blend']['acc']:.1f}% lock {100 * r['lock price']['acc']:.1f}%")
                b = bf.paper_bets(cell)
                lines.append("    " + roi_line("paper, flat 1u at lock",
                                              analysis.roi_row("paper", b) if len(b) else None))
        lines.append(f"  Primary (games 10+ 2026-27, 95%, fixed at registration): {bf.reading(primary)}.")
        return lines
    except Exception as exc:          # shadow research never stops the report
        return [f"== BLEND SHADOW: unavailable ({type(exc).__name__}: {exc})"]


def hybrid_block(native):
    """The H7 and H1 shadow record (docs/hybrid_forward_registration.md):
    internal, never pooled with the records. A failure leaves one line."""
    try:
        import hybrid_forward
        return hybrid_forward.summary_lines(native)
    except Exception as exc:          # shadow research never stops the report
        return [f"== HYBRID SHADOW: unavailable ({type(exc).__name__}: {exc})"]


def hybrid_blend_block(native):
    """The H7 + lock price blend (docs/hybrid_blend_forward_registration.md):
    internal, never pooled with the records. A failure leaves one line."""
    try:
        from research import hybrid_blend_forward
        return hybrid_blend_forward.summary_lines(native)
    except Exception as exc:          # shadow research never stops the report
        return [f"== H7 + PRICE BLEND SHADOW: unavailable ({type(exc).__name__}: {exc})"]


def report_text(native, recon, pre=None, tags=()):
    snap, slate = as_of(native)
    lines = [f"NBA ledger report -- latest pregame snapshot {snap}; latest graded "
             f"slate {slate} (native rows)",
             "Model tags: " + (" / ".join(tags) if tags else "(none loaded)"),
             "Sources: data/nba_ledger.csv (native, pregame-locked); "
             "data/nba_reconstructed.csv (reconstructed, hindsight).",
             "Headline: flat 1u on the LEAN (model's side), at the price named. "
             "Value-side bets are graded only as the pre-registered hypotheses "
             "(the blanket value bet was retired 2026-10-06).",
             "Read every ROI against its null (q x payout - 1: the ROI if the "
             "no-vig market is right, about minus the hold), NOT zero.",
             "+/- is 1 SE; z = (ROI - null) / SE. fav = 1u on the market favourite "
             "of the same games at the same price (same-row baseline).",
             "Bases, books and seasons are never pooled. Price bands are "
             "descriptive, not filters.",
             "Market: DraftKings, native and reconstructed rows alike. Historical "
             "Kalshi columns remain without new writes. The hypotheses stay on the sportsbook "
             "prices they were registered on.",
             "Nothing priced by ESPN BET (no longer offered) is shown, as on the "
             "pages: all of 2024-25 and 2025-26 before 25 Nov are left out; their "
             "rows stay in data/nba_reconstructed.csv.",
             ""]
    # tip lock (CLAUDE.md, 2026-11-29): the tracked tests read the tracked
    # lock; the blend shadow stays on the 5 h lock it was registered on
    tracked = analysis.tracked_locks(native)
    nv, rv = analysis.market_view(tracked), analysis.market_view(recon)
    for block in (native_block(nv), hypotheses_block(tracked, recon),
                  tip_lock_block(native), blend_block(native), hybrid_block(native), hybrid_blend_block(native),
                  reconstructed_block(rv)):
        lines += block + [""]
    return "\n".join(lines)


if __name__ == "__main__":
    print(report_text(ledger.load(ledger.NATIVE_PATH),
                      ledger.load(ledger.RECON_PATH)))
