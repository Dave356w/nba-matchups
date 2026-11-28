#!/usr/bin/env python3
"""inp2 post-change check: rescored reconstructed / rebuilt rows before vs after, identical games.

Run from the repository root; revisions are the commits around the 2026-11-28 rescore.
Writes nothing; diagnostics/inp2_compare/RESCORE.txt holds its output."""
import io, subprocess, numpy as np, pandas as pd
def at(rev, path):
    return pd.read_csv(io.StringIO(subprocess.check_output(["git", "show", f"{rev}:{path}"], text=True)), dtype={"game_id": str})
def ll(p, y):
    p = np.clip(p, 1e-12, 1 - 1e-12); return -(y*np.log(p) + (1-y)*np.log(1-p))
def ci(d):
    d = np.asarray(d, float); d = d[np.isfinite(d)]; return d.mean(), 1.96*d.std(ddof=1)/np.sqrt(len(d)), len(d)
out = []
for path, old_rev, new_rev in (("data/nba_reconstructed.csv", "402fa78", "97c134d"), ("data/nba_rebuilt.csv", "97c134d", "cbb1963")):
    o, n = at(old_rev, path), at(new_rev, path)
    m = o.merge(n, on="game_id", suffixes=("_o", "_n"))
    m = m[m.p_home_o.notna() & m.p_home_n.notna() & m.home_won_n.notna()]
    out.append(f"{path}: {len(m)} identical games; new tags: {n.model_tag.value_counts().to_dict()}")
    y = m.home_won_n.to_numpy(float)
    mn = np.fmin(m.gp_home_n, m.gp_away_n)
    m["stage"] = np.where(mn < 10, "games 0-9", "games 10+")
    dP = (m.p_home_n - m.p_home_o).abs()
    out.append(f"  |dP| > 0.01: {(dP > 0.01).sum()}, > 0.02: {(dP > 0.02).sum()}, max {dP.max():.3f}; winner changed {((m.p_home_n >= .5) != (m.p_home_o >= .5)).sum()}")
    for key, g in [("all", m)] + list(m.groupby("season_n")) + list(m.groupby("stage")):
        yy = g.home_won_n.to_numpy(float)
        a = ci(ll(g.p_home_n.to_numpy(float), yy) - ll(g.p_home_o.to_numpy(float), yy))
        b = ci((g.p_home_n - yy)**2 - (g.p_home_o - yy)**2)
        out.append(f"    {str(key):10s} n {a[2]:5d}  new - old log loss {a[0]:+.4f} ± {a[1]:.4f}  Brier {b[0]:+.4f} ± {b[1]:.4f}")
    c = m[m.close_q_home_n.notna()]
    for (book, s), g in c[c.stage == "games 10+"].groupby(["close_book_n", "season_n"]):
        if len(g) < 100: continue
        yy = g.home_won_n.to_numpy(float); lc = ll(g.close_q_home_n.to_numpy(float), yy)
        a, b = ci(ll(g.p_home_o.to_numpy(float), yy) - lc), ci(ll(g.p_home_n.to_numpy(float), yy) - lc)
        out.append(f"    vs close {book} {s} games 10+ n {len(g)}: old {a[0]:+.4f} ± {a[1]:.4f}  new {b[0]:+.4f} ± {b[1]:.4f}")
print("\n".join(out))
