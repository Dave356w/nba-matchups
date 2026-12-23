"""Public "Hybrid test" page: the H7 and H1 shadow record, read-only.

Terms: the public tab amendment in docs/hybrid_forward_registration.md. Shows
what hybrid_forward saved and graded; computes no forecast and writes nothing.
No ROI and no Sleeper player projection.
"""
from __future__ import annotations

import math

import pandas as pd

import analysis
import hybrid_forward as hf

MIN_SLATES = 10      # an interval needs at least this many slates to be shown
RECENT = 30          # games listed before the "Earlier games" fold
# (label, saved home probability). The live model is not shown: "Composite" is
# the record's own fixed copy.
FORECASTS = (("H7", "p_h7"), ("H1", "p_h1"), ("Composite", "p_c0"), ("Sleeper", "p_s1"),
             ("Lock price", "lock_q_home"))
COMPARISONS = (("H7 vs Composite", "p_h7", "p_c0", .975), ("H1 vs Composite", "p_h1", "p_c0", .975),
               ("H7 vs lock price", "p_h7", "lock_q_home", .95), ("H1 vs lock price", "p_h1", "lock_q_home", .95))

CSS = """
.hy-table{width:100%;max-width:680px;border-collapse:collapse;font-size:13px;font-variant-numeric:tabular-nums;margin:10px 0}
.hy-table th,.hy-table td{padding:9px 6px;border-bottom:1px solid var(--line-2);text-align:right}
.hy-table td{font-family:var(--sans)}
.hy-table th:first-child,.hy-table td:first-child{text-align:left}.hy-table thead th{font-size:11px;color:var(--muted)}
.hy-table small{display:block;color:var(--muted);font-size:11px;margin-top:2px}
"""


def pct(p):
    return f"{100 * float(p):.0f}%"


def pick(row, column):
    """'BOS 61%': the side this forecast favours (home at exactly 50%)."""
    p = float(row[column])
    return f"{row['home']} {pct(p)}" if p >= .5 else f"{row['away']} {pct(1 - p)}"


def scoreboard(part):
    body = "".join(
        f"<tr><td>{name}</td><td>{int((part[c].ge(.5) == part.home_won.eq(1)).sum())} of {len(part)}"
        f"<small>{(part[c].ge(.5) == part.home_won.eq(1)).mean():.1%}</small></td>"
        f"<td>{hf._loss(part[c], part.home_won).mean():.4f}</td></tr>" for name, c in FORECASTS)
    return ("<table class='hy-table'><thead><tr><th>Forecast</th><th>Winners</th>"
            f"<th>Log loss</th></tr></thead><tbody>{body}</tbody></table>")


def comparisons(part):
    slates = part.slate_date.nunique()
    if slates < MIN_SLATES:
        return (f"<p class='public-note'>Too few game days to compare the forecasts: {slates} so far, "
                f"{MIN_SLATES} needed.</p>")
    body = ""
    for name, a, b, level in COMPARISONS:
        m, lo, hi = hf.paired(part, a, b, level)
        read = "Ahead so far" if hi < 0 else "Behind so far" if lo > 0 else "Could be chance"
        body += (f"<tr><td>{name}<small>{read}</small></td><td>{m:+.4f}<small>{lo:+.4f} to {hi:+.4f} "
                 f"({100 * level:g}% range)</small></td></tr>")
    return ("<table class='hy-table'><thead><tr><th>Comparison</th><th>Log loss difference</th></tr></thead>"
            f"<tbody>{body}</tbody></table><p class='public-note'>Below zero favors the first forecast.</p>")


def panels(d):
    out = ""
    for label, part in hf.groups(d):
        n = len(part)
        out += (f"<section class='ml-hero' data-hybrid-group><h2>{label}</h2>"
                f"<p class='public-note'>{n} graded game{'' if n == 1 else 's'}, the same games for every forecast. "
                "For log loss, lower is better.</p>"
                f"{scoreboard(part)}{comparisons(part)}</section>")
    return out


def game_table(rows, results, esc):
    body = ""
    for r in rows.to_dict("records"):
        res = results.get(r["game_id"])
        result = "Waiting"
        if res is not None:
            home, away = float(res["home_pts"]), float(res["away_pts"])
            result = (f"{esc(r['home'] if res['home_won'] == 1 else r['away'])} won"
                      + (f"<small>{max(home, away):.0f}–{min(home, away):.0f}</small>"
                         if math.isfinite(home) and math.isfinite(away) else ""))
        day = pd.Timestamp(r["slate_date"])
        stage = "games 10+" if r["stage"] == "established" else "games 1–9"
        body += (f"<tr><td data-label='Game'>{esc(r['away'])} @ {esc(r['home'])}"
                 f"<small>{day:%b} {day.day}, {day.year} · {stage}</small></td>"
                 + "".join(f"<td data-label='{n}'>{esc(pick(r, c))}</td>" for n, c in FORECASTS)
                 + f"<td data-label='Result'>{result}</td></tr>")
    head = "".join(f"<th>{n}</th>" for n in ("Game", *(n for n, _ in FORECASTS), "Result"))
    return f"<table class='public-table'><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>"


def body(native, data_dir, esc):
    rows, missed = hf.read_all("rows", data_dir), hf.read_all("missed", data_dir)
    rows = rows[~rows.game_id.isin(analysis.VOID_LOCKS)]
    for _, c in FORECASTS:
        rows[c] = pd.to_numeric(rows[c])
    missed = missed[~missed.reason.isin(hf.OUT_OF_POPULATION)]
    d = hf.graded(rows, native)
    metrics = "".join(f"<div><small>{k}</small><strong>{v}</strong></div>" for k, v in (
        ("Captured", len(rows)), ("Graded", len(d)), ("Waiting", len(rows) - len(d)), ("Missed", len(missed))))
    out = f"<section class='ml-hero'><h2>Progress</h2><div class='ml-metrics'>{metrics}</div>"
    if len(missed):
        out += ("<details><summary>Why games were missed</summary><ul>" + "".join(
            f"<li>{esc(k)}: {v}</li>" for k, v in missed.reason.value_counts().items()) + "</ul></details>")
    out += ("<p class='public-note'>Each game is saved once, at its five-hour lock. A missed game is never filled "
            "in later.</p></section>")
    out += panels(d)
    if not len(rows):
        start = pd.Timestamp(hf.START_SLATE)
        return out + (f"<div class='public-empty'><h2>No games captured yet</h2><p>The test starts with the "
                      f"{start:%B} {start.day}, {start.year} games. Each one appears here after its five-hour "
                      "lock.</p></div>")
    if not len(d):
        out += "<div class='public-empty'><h2>No results yet</h2><p>Scores appear once captured games finish.</p></div>"
    results = d.set_index("game_id")[["home_won", "home_pts", "away_pts"]].to_dict("index")
    rows = rows.sort_values(["slate_date", "tip_utc", "game_id"], ascending=[False, False, True])
    out += ("<h2>Games</h2><p class='public-note'>The team each forecast favored at the five-hour lock, with its "
            "win probability.</p>" + game_table(rows.head(RECENT), results, esc))
    if len(rows) > RECENT:
        out += (f"<details class='public-note'><summary>Earlier games ({len(rows) - RECENT})</summary>"
                f"{game_table(rows.iloc[RECENT:], results, esc)}</details>")
    return out


INTRO = """<section class='ml-hero'><h2>What is being tested</h2>
<p class='public-note'>Whether combining two models predicts games better than this site's model does alone.</p>
<ul class='public-note'><li><b>H7</b> blends the inputs of both models in one formula.</li>
<li><b>H1</b> is the plain average of the two models' predicted margins.</li>
<li><b>Composite</b> is a fixed copy of this site's model, so it can differ slightly from the Today page.</li>
<li><b>Sleeper</b> is built from Sleeper's player projections and team results.</li>
<li><b>Lock price</b> is DraftKings' win probability at the lock, with the bookmaker's margin removed.</li></ul>
<p class='public-note'>In past seasons both blends beat Composite, but this season's check of H7 was not conclusive,
and H7 did not beat the closing price. Games where both teams have played at least 10 decide the test. Games 1–9 are
shown separately.</p></section>"""


def page(ui, built, native, css="", data_dir="data"):
    """The rendered hybrid.html. A bad file leaves a message, never an error."""
    head = ("<div class='public-head'><div><div class='eyebrow'>Experimental · NBA</div><h1>Hybrid test</h1>"
            "<p>Experimental. Nothing is decided until after the 2027-28 season. These are not the site's forecasts "
            f"or betting picks.</p></div><div class='update'>Page updated<time>{ui.esc(built)}</time></div></div>")
    try:
        main = body(native, data_dir, ui.esc)
    except Exception as exc:  # noqa: BLE001 - shadow research never stops publication
        print(f"::warning::hybrid test page has no data: {exc!r}", flush=True)
        main = ("<div class='public-empty'><h2>Results unavailable</h2><p>The saved record could not be read for "
                "this update.</p></div>")
    return ui.page("Hybrid test · NBA Composite", "hybrid.html", head + INTRO + main, built, extra_css=css + CSS)
