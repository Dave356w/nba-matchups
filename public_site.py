"""Public ML forecasts and the owner-approved mixed v11 record.

Replay is explicitly identified and never replaces a native game.
All selections and grades come from analysis; this module never scores a game.
"""
from __future__ import annotations

import math
import re
from statistics import NormalDist

import numpy as np
import pandas as pd

import analysis
import cell_forward
import dfs
import hybrid_page
import ledger
import live_wp
import market
import wp_calibration
from matchup_context import MatchupContext

PAGES = (("index.html", "Today"), ("results.html", "Results"),
         ("performance.html", "ML stats"), ("how-it-works.html", "How it works"),
         ("dfs.html", "DFS"), ("hybrid.html", "Hybrid test"))
RULES = (("H5·3", "Spread", "spread"), ("H2·F·5", "Value favorite", "favorite"),
         ("OU", "Total (over/under)", "total"))
PREDICTION_STAGES = (("established", "Established · games 10+"),
                     ("early", "Early · games 1–9"),
                     ("opener", "Opening games · game 0"), ("unknown", "Stage unavailable"))


def rule_key(root, early, ou="ou2"):
    """The archived row of a test and stage (CLAUDE.md amendments of
    2026-10-29): the floored v11-family rows (H5·3, H2·F·5) at the
    5 h lock, e.g. H5·3·E·L·v11 (H4 retired 2026-11-10, internal only), and the O/U test's rows of the live totals
    model `ou`: OU·L·ou2 / OU·E·L·ou2 (ou2 amendment, 2026-11-03), OU·L·ou3 /
    OU·E·L·ou3 once ou3 is active (ou3 amendment, 2026-11-06)."""
    if root == "OU":
        return "OU" + ("·E" if early else "") + "·L·" + ou
    return root + ("·E" if early else "") + "·L·v11"

CSS = """
.sr-only{position:absolute;width:1px;height:1px;padding:0;margin:-1px;overflow:hidden;clip:rect(0,0,0,0);white-space:nowrap;border:0}
.public-head{display:flex;justify-content:space-between;gap:24px;align-items:end;margin:30px 0 24px}
.public-head h1{font-size:clamp(28px,4vw,40px);line-height:1.1;letter-spacing:-.04em;margin:8px 0}
.public-head p{color:var(--muted);max-width:650px;margin:8px 0 0;font-size:15px}
.update{color:var(--muted);font-size:12px;text-align:right;white-space:nowrap}
.update time{display:block;font-family:var(--mono);margin-top:4px;font-size:11px}
.public-intro{display:flex;justify-content:space-between;align-items:center;gap:16px;margin:20px 0}
.public-intro p{margin:0;color:var(--muted);font-size:13px}.public-intro a{font-size:13px;font-weight:650}
.public-note{font-size:13px;color:var(--muted);max-width:780px;margin:18px 0}
.tool-grid{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:16px;align-items:start}
.tool-card{border:1px solid var(--line);border-radius:16px;background:var(--surface);box-shadow:var(--shadow);overflow:hidden}
.tool-card[open]{border-color:rgba(var(--accent),.5)}
.tool-card summary{list-style:none;cursor:pointer;padding:16px}.tool-card summary::-webkit-details-marker{display:none}
.tool-card .g-meta{display:flex;justify-content:space-between;align-items:center;margin-bottom:14px;font-size:12px}
.pub-team{display:grid;grid-template-columns:30px minmax(0,1fr) 52px 28px;gap:9px;align-items:center;padding:8px 0}
.pub-team .tchip{width:28px;height:28px}.pub-team .tn{font-weight:700;font-size:15px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
.pub-team small{display:block;font-size:10px;color:var(--muted)}.pub-team .px{text-align:right;font:600 12px var(--mono)}
.pub-team .sc{text-align:right;font:700 16px var(--mono)}
.team-record{font-weight:400;white-space:nowrap;margin-left:5px}
.factor-table{width:100%;border-collapse:collapse;font-size:11px;font-variant-numeric:tabular-nums}
.factor-table th,.factor-table td{padding:7px 3px;border-bottom:1px solid var(--line-2);text-align:right}
.factor-table th:first-child,.factor-table td:first-child{text-align:left}
.factor-table thead th{font-size:10px;color:var(--muted)}.factor-table .factor-group th{padding-top:12px;color:var(--muted);font-size:10px;text-align:left}
.factor-best{font-weight:750;color:rgb(var(--accent-tx));background:rgba(var(--accent),.07)}
.tool-card .context-note{font-size:11px;line-height:1.5}.inj-team{margin-top:12px}
.inj-team h4{font-size:12px;margin:0 0 4px}.inj-team ul{list-style:none;margin:0;padding:0}
.inj-team li{padding:7px 0;border-bottom:1px solid var(--line-2)}.inj-player{display:flex;justify-content:space-between;align-items:start;gap:8px}
.inj-team small{display:block;color:var(--muted);font-size:11px;margin-top:3px;overflow-wrap:anywhere}.inj-team .badge{white-space:normal;text-align:right}
.forecast-readout{display:grid;grid-template-columns:1fr 1fr;gap:8px;padding:14px 0 8px;margin-top:8px;border-top:1px solid var(--line-2)}
.forecast-readout small,.tracked-label{display:block;font-size:10px;font-weight:700;letter-spacing:.05em;text-transform:uppercase;color:var(--muted)}
.forecast-readout strong{display:block;font:750 24px/1.35 var(--sans);letter-spacing:-.03em}.forecast-readout span{font-size:12px;color:var(--muted)}
.ou-readout{display:flex;justify-content:space-between;gap:8px;flex-wrap:wrap;padding:0 0 12px;font-size:12px;color:var(--muted)}
.ou-readout b{color:var(--ink);font-family:var(--mono)}
.tracked-box{border-radius:9px;background:rgba(var(--accent),.07);padding:12px;border:1px solid rgba(var(--accent),.18)}
.tracked-box .tracked-label{color:rgb(var(--accent-tx));margin-bottom:7px}.tracked-line{font-size:12px;display:flex;justify-content:space-between;gap:8px;margin:5px 0}
.tracked-line b{font-family:var(--mono);font-size:12px;white-space:nowrap}.forecast-only{padding:10px 0 0;font-size:12px;color:var(--muted);border-top:1px solid var(--line-2)}
.forecast-only b{display:inline-block;color:var(--ink);font-size:10px;font-weight:700;letter-spacing:.05em;text-transform:uppercase;margin-bottom:2px}.forecast-only span{display:block}
.live-wp{padding:12px 0 4px;margin-top:8px;border-top:1px solid var(--line-2)}[data-live-wp][hidden]{display:none!important}
.live-wp .lwp-head{display:flex;justify-content:space-between;align-items:baseline;gap:8px;margin-bottom:8px}
.live-wp .lwp-head small{font-size:10px;font-weight:700;letter-spacing:.05em;text-transform:uppercase;color:rgb(var(--bad))}
.live-wp .lwp-head span{font-size:11px;color:var(--muted);text-align:right}
.live-wp .lwp-row{display:flex;align-items:center;gap:10px;font-size:13px}.live-wp .lwp-row>span{white-space:nowrap}
.live-wp .lwp-row em{font:750 18px var(--sans);font-style:normal;letter-spacing:-.02em}.live-wp .lwp-row b{font-size:12px;color:var(--muted)}
.lwp-bar{flex:1;min-width:40px;height:6px;border-radius:3px;background:rgb(var(--accent));overflow:hidden}
.lwp-bar i{display:block;height:100%;width:50%;background:var(--faint);transition:width .3s}
.details-cue{display:flex;justify-content:space-between;margin-top:14px;padding-top:10px;border-top:1px solid var(--line-2);font-size:11px;color:var(--muted)}
.details-cue i{font-style:normal;transition:transform .15s}.tool-card[open] .details-cue i{transform:rotate(180deg)}
.tool-card .g-detail{padding:0 16px 16px;border-top:1px solid var(--line-2);font-size:13px}.tool-card .g-detail p{color:var(--muted)}
.tool-card .g-detail h3{font-size:12px;margin:16px 0 8px}.public-filters{display:flex;gap:8px;flex-wrap:wrap;margin:20px 0}
.public-filters label{font-size:11px;color:var(--muted);font-weight:650}.public-filters select{display:block;min-height:42px;margin-top:4px;border:1px solid var(--line);border-radius:8px;padding:8px 30px 8px 10px;background:var(--surface);color:var(--ink);font:inherit;font-size:13px}
.seg{flex-wrap:wrap}.seg button{min-height:42px}.rule-grid{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:16px;margin:24px 0}
.rule-panel{border:1px solid var(--line);border-radius:16px;background:var(--surface);padding:20px;min-width:0}
.rule-panel h2{font-size:18px;margin:0 0 6px;letter-spacing:-.02em;text-transform:none}.rule-panel>p{font-size:12px;color:var(--muted);margin:0 0 18px;min-height:38px}
.stage-panel{padding:16px 0;border-top:1px solid var(--line-2)}.stage-panel h3{font-size:12px;margin:0 0 10px;color:var(--muted);text-transform:none;letter-spacing:0}
.stage-panel .record{font:750 28px var(--sans);letter-spacing:-.03em}.stage-panel .sample{font-size:12px;color:var(--muted);margin-left:8px}
.stage-panel .empty-stage{font-size:14px;font-weight:600;margin:6px 0}.stage-panel .empty-help{font-size:12px;color:var(--muted)}
.stage-stats{display:grid;grid-template-columns:1fr 1fr;gap:12px;margin-top:12px;font-size:11px;color:var(--muted)}
.stage-stats b{display:block;font:600 16px var(--mono);color:var(--ink);margin:3px 0}.stage-panel .null{font-size:11px;color:var(--muted);margin:12px 0 0}
.stage-panel details{font-size:12px;margin-top:12px}.stage-panel summary{cursor:pointer;color:rgb(var(--accent-tx));padding:6px 0}
.stage-panel .uchart{margin-top:12px;padding:8px}.stage-panel .uchart .head{font-size:10px}.stage-panel .uchart .v{font-size:12px}
.public-table{width:100%;table-layout:fixed;border-collapse:collapse;font-size:13px;background:var(--surface)}
.public-table th,.public-table td{white-space:normal;overflow-wrap:anywhere}
.public-table th{text-align:left;color:var(--muted);font-size:10px;letter-spacing:.04em;text-transform:uppercase;padding:14px 12px;background:var(--surface-2)}
.public-table td{text-align:left;padding:14px 12px;border-top:1px solid var(--line-2)}.public-table small{display:block;color:var(--muted);font-size:11px;margin-top:3px}
.result-badge,.prediction-badge{display:inline-block;border:1px solid var(--line);border-radius:6px;padding:3px 7px;font-size:11px;font-weight:700}
.model-pick{display:flex;justify-content:space-between;gap:8px;padding:10px 0;border-top:1px solid var(--line-2);font-size:12px}
.model-pick small{display:block;font-size:10px;color:var(--muted);margin-top:3px}.model-pick>b{text-align:right;white-space:nowrap}
.prediction-grid .stage-panel{border:0;padding:0}.prediction-grid .stage-panel .sample{display:block;margin:6px 0 0}
.prediction-grid .rule-panel>p{min-height:0}.prediction-comparison{width:100%;font-size:12px;border-collapse:collapse;margin-top:14px}
.prediction-comparison th,.prediction-comparison td{text-align:right;padding:8px 4px;border-bottom:1px solid var(--line-2)}
.prediction-comparison th:first-child,.prediction-comparison td:first-child{text-align:left}.chalk-table{width:100%;max-width:560px;table-layout:fixed;border-collapse:collapse;font:12px/1.35 var(--sans);font-variant-numeric:tabular-nums;margin-top:10px}.chalk-table caption{text-align:left;font-size:11px;color:var(--muted);padding-bottom:4px}.chalk-table th,.chalk-table td{padding:5px 4px;text-align:right;border-bottom:1px solid var(--line-2);white-space:nowrap}.chalk-table th:first-child,.chalk-table td:first-child{text-align:left;width:26%}.chalk-table thead th{font-size:10px;color:var(--muted);font-weight:700}.chalk-table tr.grp th{text-align:left;font-size:11px;font-weight:650;color:var(--ink);padding-top:10px;white-space:normal}.prediction-comparison th{font-size:10px;color:var(--muted)}
[data-record-panel][hidden],[data-prediction-row][hidden]{display:none!important}
.public-empty{padding:32px;border:1px dashed var(--line);border-radius:14px;margin:24px 0;background:var(--surface);color:var(--muted)}
.public-empty h2{color:var(--ink);font-size:18px;margin:0 0 8px}.public-empty p{font-size:14px;margin:0;max-width:600px}
.guide{max-width:760px}.guide section{margin:28px 0;padding:22px;border:1px solid var(--line);border-radius:14px;background:var(--surface)}
.guide h2{font-size:19px;margin:0 0 12px;letter-spacing:-.02em}.guide h3{font-size:15px;margin:22px 0 6px}.guide p,.guide li{font-size:14px;color:var(--muted);line-height:1.65}
.guide p:last-child{margin-bottom:0}.guide .rule-number{font:600 11px var(--mono);color:rgb(var(--accent-tx));margin-right:8px}
.ml-hero{padding:24px;border:1px solid var(--line);border-radius:16px;background:var(--surface);margin:20px 0}
.ml-hero h2{margin:0 0 8px;font-size:20px}.ml-metrics{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:20px;margin:24px 0}
.ml-metrics small{display:block;color:var(--muted);font-size:12px}.ml-metrics strong{display:block;font:700 clamp(24px,3vw,36px) var(--sans);letter-spacing:-.04em;margin-top:6px}
.ml-hero .prediction-comparison{max-width:650px}.ml-hero .public-note{margin-bottom:0}
.roi-matrix-wrap{margin-top:22px;max-width:100%}.roi-matrix{width:100%;table-layout:fixed;border-collapse:separate;border-spacing:3px;font-size:12px;text-align:center}.roi-matrix caption{font-weight:700;text-align:left;margin-bottom:10px;font-size:15px}.roi-matrix th{white-space:normal;text-align:center;font-size:11px;color:var(--muted);padding:8px 3px}.roi-matrix td{white-space:normal;text-align:center;padding:12px 3px;background:var(--surface-2);border:1px solid var(--line-2);border-radius:7px;vertical-align:middle}.roi-matrix strong{display:block;font:700 16px var(--mono);overflow-wrap:anywhere}.roi-matrix small{display:block;color:var(--muted);font-size:10px;margin-top:5px}.roi-matrix .positive{background:rgba(var(--good),.1)}.roi-matrix .negative{background:rgba(var(--bad),.1)}.roi-matrix .positive strong{color:rgb(var(--good))}.roi-matrix .negative strong{color:rgb(var(--bad))}@media(max-width:640px){.roi-matrix{border-spacing:2px}.roi-matrix th{font-size:9px;padding:6px 1px;overflow-wrap:anywhere}.roi-matrix td{padding:9px 1px}.roi-matrix strong{font-size:10px}.roi-matrix small{font-size:8px;overflow-wrap:anywhere}}
.record-label{color:var(--muted);font-size:12px}
.intro-links{display:flex;gap:18px;flex-wrap:wrap}
@media(max-width:640px){.intro-extra{display:none}.game-filters .filter-group>span{display:none}.today-intro.public-intro{align-items:center}.intro-links{gap:12px;flex-wrap:nowrap}.intro-links a{font-size:12px}}
.table-more{display:flex;justify-content:space-between;align-items:center;gap:12px;margin:14px 0 0;font-size:13px;color:var(--muted)}
.table-more button{min-height:42px;padding:8px 16px;border:1px solid var(--line);border-radius:8px;background:var(--surface);color:var(--ink);font:inherit;font-weight:650;cursor:pointer}
.table-more[hidden]{display:none}
.matrix-head{display:flex;justify-content:space-between;align-items:center;gap:12px;flex-wrap:wrap}.matrix-head .public-note{margin:6px 0}
.matrix-tabs{display:flex}.matrix-tabs button{font-size:13px;padding:6px 12px}[data-matrix-window][hidden]{display:none!important}
@media(max-width:640px){.public-filters{display:grid;grid-template-columns:1fr 1fr;gap:10px}.public-filters select{width:100%;font-size:14px;padding-right:24px}.table-more{flex-direction:column;align-items:stretch;text-align:center}}
.prediction-table td{vertical-align:top}.prediction-table td:first-child{font-weight:650}
details.public-note summary{cursor:pointer;color:rgb(var(--accent-tx));font-weight:650}details.public-note p{margin:10px 0}
.panel-facts{display:flex;flex-wrap:wrap;gap:6px 18px;margin:0 0 6px;padding:0;list-style:none;font-size:13px;color:var(--muted)}.panel-facts b{color:var(--ink);font-weight:650}
.ml-hero details{margin-top:14px;font-size:13px}.ml-hero details>summary{cursor:pointer;color:rgb(var(--accent-tx));font-weight:650;padding:4px 0}
.ml-hero details>p{color:var(--muted);max-width:780px}
.ml-section{margin-top:28px;padding-top:20px;border-top:1px solid var(--line-2)}.ml-section>h3{font-size:15px;margin:0 0 6px}
.stage-label{font-size:11px;color:var(--muted)}
[data-source-summary][hidden],[data-ml-panel][hidden],.gcard[hidden]{display:none!important}
.game-filters{display:flex;flex-wrap:wrap;gap:8px 16px;margin:16px 0 12px}.filter-group>span{display:block;font-size:11px;color:var(--muted);margin-bottom:4px}.filter-group .seg{display:flex;margin:0}
.forecast-outcome{display:grid;grid-template-columns:1fr 1fr;gap:8px;margin:0 0 12px}.calibration-evidence,.actual-result{grid-column:1/-1}.actual-result{order:2}.calibration-evidence{order:3}.metric,.break-even{display:flex;flex-direction:column;padding:10px 12px;border-radius:10px;background:var(--surface-2);border:1px solid var(--line-2);min-width:0}.metric small,.break-even small{display:block;font-size:10px;font-weight:700;letter-spacing:.05em;text-transform:uppercase;color:var(--muted)}.metric strong,.break-even strong{display:block;margin-top:auto!important;font:750 24px/1.3 var(--sans);letter-spacing:-.03em;color:var(--ink);padding-top:2px;font-variant-numeric:tabular-nums}.metric span,.break-even span{display:block;font-size:12px;color:var(--muted)}.metric-primary{background:rgba(var(--accent),.07);border-color:rgba(var(--accent),.22)}.metric-primary strong{color:rgb(var(--accent-tx))}.actual-result{display:flex;justify-content:space-between;align-items:center;gap:8px;padding:2px 2px 0;font-size:12px}.actual-result small{color:var(--muted);font-size:12px}.actual-result strong{font-size:12px;font-weight:700;padding:3px 10px;border-radius:999px;border:1px solid var(--line);background:var(--surface)}.calibration-evidence{font-size:11px;color:var(--muted);padding:10px 12px;border-radius:10px;border:1px dashed var(--line)}.calibration-evidence .cell-head{margin:0 0 6px;font-size:12px;font-weight:650;color:var(--ink)}.calibration-evidence dl{display:grid;grid-template-columns:auto 1fr;gap:4px 12px;margin:0}.calibration-evidence dt{white-space:nowrap}.calibration-evidence dd{margin:0;color:var(--ink);font-variant-numeric:tabular-nums}.lock-summary{margin-top:4px}.lock-summary strong{display:block;font-size:13px;text-transform:none;letter-spacing:0}.lock-summary small{display:block;font-size:11px;color:var(--muted);margin-top:5px}
.source-summary{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:12px;margin:16px 0}.source-summary article{padding:16px;background:var(--surface);border:1px solid var(--line);border-radius:12px}.source-summary h3{margin:0 0 6px;font-size:15px}.source-summary p{font-size:12px;color:var(--muted);margin:6px 0}.source-summary strong{color:var(--ink)}
.public-empty button{margin-top:14px;min-height:44px;padding:8px 14px;border:1px solid var(--line);border-radius:8px;background:var(--surface-2);color:var(--ink);font:inherit;cursor:pointer}
@media(max-width:640px){.today-head.public-head{margin:12px 0}.today-head .eyebrow{display:none}.today-head h1{font-size:26px}.today-head.public-head p{font-size:12px;margin-top:4px}.today-head .update{margin-top:8px}.today-intro.public-intro{margin:12px 0}.game-filters{margin:12px 0;gap:8px}.filter-group{width:100%}.filter-group .seg{width:100%}.filter-group .seg button{flex:1;padding:8px 6px}.source-summary{grid-template-columns:1fr}.forecast-readout{padding:10px 0 8px}.metric strong,.break-even strong{font-size:22px}.tool-card .g-meta{margin-bottom:8px}.lock-summary{padding:10px}}
@media(max-width:640px){.ml-metrics{grid-template-columns:repeat(2,minmax(0,1fr));gap:18px}.ml-hero{padding:18px}}
@media(max-width:1000px){.tool-grid,.rule-grid{grid-template-columns:repeat(2,minmax(0,1fr))}}
@media(max-width:640px){.public-head{display:block;margin:20px 0 18px}.public-head p{font-size:14px}.update{text-align:left;margin-top:12px;white-space:normal}.update time{display:inline;margin-left:6px}
.tool-grid,.rule-grid{grid-template-columns:1fr}.public-intro{align-items:start}.public-intro a{white-space:nowrap}.public-intro p{font-size:12px}
.tool-card summary{padding:16px}.public-table thead{display:none}.public-table,.public-table tbody{display:block;background:none}
.public-table tr{display:grid;grid-template-columns:1fr 1fr;gap:12px;border:1px solid var(--line);border-radius:12px;background:var(--surface);padding:16px;margin-bottom:12px}
.public-table td{display:block;padding:0;border:0;min-width:0}.public-table td:before{content:attr(data-label);display:block;font-size:10px;text-transform:uppercase;color:var(--muted);margin-bottom:5px}
.public-table td:first-child{grid-column:1/-1;font-size:16px;font-weight:700}.public-empty{padding:22px}.guide section{padding:18px}.nav a{min-height:42px;display:grid;place-items:center;padding:9px 2px;font-size:12px;line-height:1.15}}
@media(max-width:360px){.nav{gap:0}.nav a{font-size:11px}}
"""

# Today's filter bar and card order (owner request, 2026-11-07): live games
# first, then upcoming, then final, tip order (data-order) within each; it
# re-sorts whenever the live-score overlay changes a card's state
# (window.nbaCount) and moves nothing when the order is unchanged.
FILTER_JS = """<script>(function(){var bar=document.querySelector('[data-filter]');if(!bar)return;bar.hidden=false;
var grid=document.querySelector('.tool-grid[data-slate]'),rank={live:0,upcoming:1,final:2},stage='all',state='all';
function order(){if(!grid)return;var cs=[].slice.call(grid.querySelectorAll(':scope>.gcard')),
s=cs.slice().sort(function(a,b){return(rank[a.dataset.state]-rank[b.dataset.state])||(a.dataset.order-b.dataset.order);});
if(s.some(function(x,i){return x!==cs[i];}))s.forEach(function(x){grid.appendChild(x);});}
function update(){order();var cards=[].slice.call(document.querySelectorAll('.gcard')),n=0;
cards.forEach(function(x){x.hidden=!(stage==='all'||x.dataset.stage===stage)||!(state==='all'||x.dataset.state===state);if(!x.hidden)n++;});
bar.querySelectorAll('button[data-show]').forEach(function(b){var group=b.dataset.group,k=b.dataset.show;
var count=cards.filter(function(x){return group==='stage'?(k==='all'||x.dataset.stage===k)&&(state==='all'||x.dataset.state===state):(k==='all'||x.dataset.state===k)&&(stage==='all'||x.dataset.stage===stage);}).length;
b.querySelector('.ct').textContent=count;b.setAttribute('aria-pressed',k===(group==='stage'?stage:state)?'true':'false');});
var e=document.querySelector('[data-filter-empty]');if(e){e.hidden=n>0;
var scope=stage==='all'?'':stage==='early'?' in games 1–9':' with both teams at 10+ games';
e.querySelector('p').textContent=state==='live'?'No games are live right now'+scope+'.':state==='upcoming'?'No upcoming games'+scope+' right now.':state==='final'?'No final games'+scope+' yet.':'No games'+scope+' today.';}}
window.nbaCount=update;bar.addEventListener('click',function(e){var b=e.target.closest('button[data-show]');if(b){if(b.dataset.group==='stage')stage=b.dataset.show;else state=b.dataset.show;update();}});
var reset=document.querySelector('[data-filter-reset]');if(reset)reset.addEventListener('click',function(){stage='all';state='all';update();});update();})();</script>"""

# Results shows the matching rows a page at a time (newest first); a filter
# change starts again from the first page. Nothing is recalculated.
PREDICTION_PAGE = 50
PREDICTION_PAGE_MOBILE = 20
PREDICTION_FILTER_JS = """<script>(function(){var controls=document.querySelectorAll('[data-prediction-filter]'),
rows=[].slice.call(document.querySelectorAll('[data-prediction-row]')),more=document.querySelector('[data-predictions-more]'),
step=window.matchMedia&&matchMedia('(max-width:640px)').matches?""" + str(PREDICTION_PAGE_MOBILE) + """:""" + str(PREDICTION_PAGE) + """,limit=step;
function update(){var n=0;rows.forEach(function(r){
var show=true;controls.forEach(function(f){if(f.value!=='all'&&r.dataset[f.dataset.predictionFilter]!==f.value)show=false;});
r.hidden=!(show&&n<limit);if(show)n++;});
var empty=document.querySelector('[data-predictions-empty]');if(empty)empty.hidden=n>0;
if(more){more.hidden=n<=limit;more.querySelector('[data-predictions-count]').textContent='Showing '+Math.min(n,limit)+' of '+n;
more.querySelector('button').textContent='Show '+Math.min(step,Math.max(n-limit,0))+' more';}}
controls.forEach(function(c){c.addEventListener('change',function(){limit=step;update();});});
if(more)more.querySelector('button').addEventListener('click',function(){limit+=step;update();});update();
})();</script>"""

# ROI matrix window switch (owner approval, 2026-11-13): one choice for every
# panel, so it survives source and season changes.
MATRIX_WINDOWS = (("50", "Latest 50", 50), ("100", "Latest 100", 100), ("all", "All games", None))
MATRIX_DEFAULT = "50"
MATRIX_JS = """<script>(function(){document.addEventListener('click',function(e){var b=e.target.closest('[data-matrix-show]');if(!b)return;
var k=b.dataset.matrixShow;document.querySelectorAll('[data-matrix-window]').forEach(function(w){w.hidden=w.dataset.matrixWindow!==k;});
document.querySelectorAll('[data-matrix-show]').forEach(function(x){x.setAttribute('aria-pressed',x.dataset.matrixShow===k?'true':'false');});});})();</script>"""

PERFORMANCE_FILTER_JS = """<script>(function(){var cs=document.querySelectorAll('[data-performance-filter]');
function update(){document.querySelectorAll('[data-ml-panel], [data-source-summary]').forEach(function(p){var show=true;cs.forEach(function(c){var key=c.dataset.performanceFilter;if(p.hasAttribute('data-source-summary')&&key==='source')return;if(p.dataset[key]!==c.value)show=false;});p.hidden=!show;});}
cs.forEach(function(c){c.addEventListener('change',update);});update();})();</script>"""


def cell_roi(evidence):
    """A pooled cell's flat 1-unit return on the model pick at each result's
    own saved price (owner request, 2026-11-16): live locks at their lock
    price, previous-season replay at its DraftKings close. Display and
    monitoring only; Realized WP does not read it.

    ΔROI (owner request, 2026-11-20): the ROI minus the ROI the same bets'
    own no-vig prices imply (null = q × decimal payout − 1, proportional
    no-vig, the records' null), with 1 SE of the per-result difference under
    the same blanking rule as the ROI's."""
    pairs = [(u, r['market_probability'] * market.decimal_payout(r['price']) - 1)
             for u, r in ((market.unit_profit(r['price'], r['won']), r) for r in evidence) if np.isfinite(u)]
    profits = [u for u, _ in pairs]
    units = math.fsum(profits)
    n = len(profits)
    null = math.fsum(z for _, z in pairs) / n if n else float('nan')
    se = unit_se(profits)
    diffs = [u - z for u, z in pairs]
    delta_se = float(np.std(diffs, ddof=1) / math.sqrt(n)) if np.isfinite(se) else float('nan')
    roi = units / n if n else float('nan')
    return dict(priced=n, units=units, roi=roi, se=se, null=null,
                delta=roi - null if n else float('nan'), delta_se=delta_se)


def unit_se(units):
    """1 SE of the mean 1-unit return (ROI) over `units`. nan below two
    results, and when every result is a win or every one a loss: the
    results' spread is then near zero and would understate the uncertainty."""
    units = [u for u in units if np.isfinite(u)]
    if len(units) < 2 or all(u > 0 for u in units) or all(u < 0 for u in units):
        return float('nan')
    return float(np.std(units, ddof=1) / math.sqrt(len(units)))


# Tip lock (CLAUDE.md, 2026-11-29): each live pick's lock timing, as labelled.
LOCK_LABEL = {"5 h": "5 h lock", "tip": "tip lock", "5 h fallback": "5 h lock (fallback)"}


class PublicSite:
    def __init__(self, ui, native, today, built, model_ok=True, context=None, injuries=None, replay=None):
        self.ui, self.today, self.built, self.model_ok = ui, today, built, model_ok
        self.built_utc = pd.Timestamp(ledger.utc_now())
        self.native = native.copy() if native is not None else ledger.empty()
        if len(self.native):
            self.native = self.native[self.native["basis"].eq("native")]
        # Tip lock (CLAUDE.md, 2026-11-29): records and picks read the tracked
        # lock; the calibration cells, the card's cell record and the shadow
        # records stay on the 5 h lock they were registered on (raw_native,
        # and lock5_* in the tracked view).
        self.raw_native = self.native
        self.native = analysis.tracked_locks(self.native)
        self.season = ui.season_for(today)
        day = self.native[self.native.slate_date.astype(str).eq(today)]
        self.context = context if context is not None else MatchupContext.saved(day)
        if injuries is None:
            try:
                injuries = ledger.load_injuries()
            except (OSError, ValueError, KeyError):
                injuries = pd.DataFrame(columns=ledger.INJURY_COLUMNS)
        self.injuries = injuries
        # Live win chance (owner request, 2026-11-07): coefficients only; the
        # reader's browser computes it from ESPN's live score (display only)
        self.live_fit = live_wp.load()
        self.predictions = analysis.moneyline_model_predictions(self.native, replay)
        self.calibration = wp_calibration.RollingCalibration(self.raw_native, replay)
        # the O/U rows of the live totals model: ou3's once Fit model has
        # written it (or a native lock carries it), else ou2's
        self.ou = "ou3" if analysis.ou3_active(self.native) else "ou2"
        self.hypotheses = {h["key"]: h for h in analysis.public_hypotheses()
                           + analysis.public_ou_tests(self.native)}
        self.records = []
        # Preserve archival selection/grade parity for the internal tests.
        # Public renders never include these records (ML-only amendment).
        by_id = self.native.set_index("game_id", drop=False)
        for key, name, slug in RULES:
            for early in (True, False):
                hyp = self.hypotheses[rule_key(key, early, self.ou)]
                # the whole ledger: the graders drop ungraded games themselves
                if hyp.get("market") == "ou":
                    signals = analysis.ou_signals(self.native, hyp)
                    grades = analysis.ou_picks(self.native, hyp)
                    at = "lock_ou_snapshot_utc"
                else:
                    src = analysis.on_book(self.native, hyp["native"], analysis.HYPOTHESIS_BOOK)
                    signals = analysis.hypothesis_signals(src, hyp, hyp["native"])
                    grades = analysis.hypothesis_picks(src, hyp, hyp["native"])
                    at = f"{hyp['native']}_snapshot_utc"
                grades = {str(r.game_id): r for _, r in grades.iterrows()} if len(grades) else {}
                for _, s in signals.iterrows():
                    row = by_id.loc[s.game_id]
                    grade = grades.get(str(s.game_id))
                    self.records.append(dict(hyp=hyp, name=name, slug=slug, signal=s,
                        row=row, grade=grade, season=int(row.season), early=hyp["early"],
                        price=hyp["native"], at=row.get(at)))

    def page(self, title, active, body):
        return self.ui.page(title, active, body, self.built, extra_css=CSS)

    def head(self, title, desc, update=False):
        u = self.ui
        return (f"<div class='public-head'><div><div class='eyebrow'>{u.season_txt(self.season)} · NBA forecasts</div>"
                f"<h1>{u.esc(title)}</h1><p>{desc}</p></div>"
                + (f"<div class='update'>Page updated<time>{u.esc(self.built)}</time></div>" if update else "") + "</div>")

    def selection(self, rec):
        u, s = self.ui, rec["signal"]
        if rec["hyp"].get("market") == "ou":
            return f"{u.esc(s.side.title())} {s.line:g} <span class='mono'>{u.ml_txt(s.ml)}</span>"
        line = f" {u.line_txt(s.line)}" if rec["hyp"].get("market") == "ats" else ""
        return f"{u.esc(s.side)}{line} <span class='mono'>{u.ml_txt(s.ml)}</span>"

    def ou_readout(self, row, dk):
        """The game's total: the model's, the book's and the model's lean
        (P(over) against the no-vig over price). Empty without a model total."""
        u = self.ui
        T = pd.to_numeric(row.get("ou_total"), errors="coerce")
        if not np.isfinite(T):
            return ""
        line = pd.to_numeric(row.get("pre_ou_line"), errors="coerce") if dk else np.nan
        p = pd.to_numeric(row.get("ou_p_over"), errors="coerce")
        o, un = (pd.to_numeric(row.get(c), errors="coerce") for c in ("pre_ou_over", "pre_ou_under"))
        q = market.devig(o, un) if dk else np.nan
        if np.isfinite(line) and np.isfinite(p) and np.isfinite(q):
            side, pp = ("Over", p) if p > q else ("Under", 1 - p)
            lean = f"<span>Lean <b>{side} {line:g}</b> · {u.pct(pp, 0)}</span>"
        else:
            lean = "<span>No DraftKings total</span>"
        book = f"DraftKings <b>{line:g}</b>" if np.isfinite(line) else ""
        return (f"<div class='ou-readout'><span>Total · model <b>{T:.1f}</b>"
                + (f" · {book}" if book else "") + f"</span>{lean}</div>")

    def card(self, row, order=None):
        u = self.ui
        number = lambda k: pd.to_numeric(row.get(k), errors="coerce")
        p = number("p_home")
        gp = np.minimum(number("gp_home"), number("gp_away"))
        stage = 'established' if gp >= 10 else 'early' if 1 <= gp <= 9 else 'opener' if gp == 0 else 'unknown'
        # games 1+ share one public record (owner approval, 2026-11-13); only
        # openers and unknown stages carry a label
        stage_text = {'opener': 'Opening game · forecast only, not in the record',
                      'unknown': 'Stage unavailable · not in the record'}.get(stage, '')
        dk = str(row.get("pre_book")) == "dk"
        final = np.isfinite(number("home_won"))
        status = "Final" if final else "Pregame"
        teams = []
        context = {side: self.context.team(row, side) for side in ('away', 'home')}
        for side in ("away", "home"):
            team = row[side]
            pts = number(f"{side}_pts")
            line = number("pre_spread") * (-1 if side == "away" else 1) if dk else np.nan
            record = context[side]['record']
            record_text = f'{record[0]}–{record[1]}' if record is not None else '—'
            record_title = 'Season W/L before this slate' if record is not None else 'Season record unavailable'
            teams.append(f"<div class='pub-team'><div class='tchip'><span>{u.esc(team)}</span>{u.logo_html(team)}</div>"
                f"<div class='tn'>{u.esc(u.TEAM_NAMES.get(team,team))}<small>{'@ ' if side == 'home' else ''}{u.esc(team)}"
                f"<span class='team-record' title='{record_title}' aria-label='{u.esc(team)} {record_title}: {record_text}'>({record_text})</span></small></div>"
                f"<div class='px'>{u.ml_txt(number(f'pre_{side}_ml') if dk else np.nan)}<small>{u.line_txt(line) if np.isfinite(line) else '—'}</small></div>"
                f"<span class='sc' data-side='{side}'>{int(pts) if np.isfinite(pts) else ''}</span></div>")
        if np.isfinite(p):
            team = row.home if p >= .5 else row.away
            prob = max(p, 1-p)
            margin = number("margin_home")
            if not np.isfinite(margin):
                margin = analysis.ATS_SIGMA * NormalDist().inv_cdf(min(max(p,1e-6),1-1e-6))
            margin_team = row.home if margin >= 0 else row.away
            q_home = number('pre_q_home') if dk else np.nan
            q_pick = (q_home if p >= .5 else 1-q_home) if 0 < q_home < 1 else np.nan
            forecast = (f"<div class='forecast-readout ml-focus'><div class='metric metric-primary'><small>Model probability</small><strong>{u.pct(prob)}</strong><span>{u.esc(team)} to win</span></div>"
                        f"<div class='metric' data-market-probability><small>DraftKings no vig</small><strong>{u.pct(q_pick)}</strong><span>{u.esc(team)}</span></div></div>")
            actual = 'Pending' if not final else 'Win' if (p >= .5) == (number('home_won') == 1) else 'Loss'
            forecast += ("<div class='forecast-outcome'>" + self.calibrated_readout(row, team)
                         + f"<div class='actual-result'><small>Actual result · {u.esc(team)}</small>"
                         f"<strong data-forecast-result data-pick-side='{'home' if p >= .5 else 'away'}'>{actual}</strong></div></div>")
        else:
            forecast = ("<div class='forecast-only'><b>Forecast unavailable</b><span>A required model input was unavailable.</span></div>"
                        + "<div class='forecast-outcome'>" + self.calibrated_readout(row, None) + "</div>")
        tracking = ""
        saved = self.predictions[self.predictions.game_id.astype(str).eq(str(row.game_id))] if len(self.predictions) else self.predictions
        if not len(saved):
            tag = str(row.get("lock_model_tag", ""))
            tip = pd.to_datetime(row.get("tip_utc"), utc=True, errors="coerce")
            started = final or (pd.notna(tip) and self.built_utc >= tip)
            tip_era = str(row.get("slate_date")) >= analysis.TIP_LOCK_FROM
            why = ("The lock used an earlier model." if pd.notna(row.get("lock_p_home")) and not tag.endswith(analysis.FAMILY_TAGS) else
                   ("No valid snapshot was saved within 5 hours of tip." if tip_era else
                    "No valid five-hour lock was saved before tip.") if started else
                   "The ML pick freezes at tip: the last valid snapshot within 2 hours of tip, or the 5-hour lock if there is none." if tip_era else
                   "The ML pick freezes at the first valid snapshot within 5 hours of tip.")
            tracking = f"<div class='forecast-only'><b>Forecast only</b><span>{why}</span></div>"
        if len(self.predictions):
            saved = self.predictions[self.predictions.game_id.astype(str).eq(str(row.game_id))]
            if len(saved):
                pick = saved.iloc[0]
                result = self.prediction_result(pick)
                priced = analysis.model_prediction_moneyline(saved).iloc[0]
                lock_price = u.ml_txt(priced.ml) if pd.notna(priced.ml) else 'price unavailable'
                outcome = 'awaiting result' if result == 'Pending' else result
                tip = pd.to_datetime(row.get("tip_utc"), utc=True, errors="coerce")
                started = final or (pd.notna(tip) and self.built_utc >= tip)
                timing = str(pick.get('lock_timing', '5 h'))
                # tip lock (CLAUDE.md, 2026-11-29): the pick moves until tip
                label, when = (("Locked pick", "at lock") if started or timing == '5 h' else
                               ("Current pick, freezes at tip", "now") if timing == 'tip' else
                               ("Pick so far", "at the 5-hour lock"))
                note = ("" if timing == '5 h' else
                        " · last snapshot within 2 hours of tip" if timing == 'tip' and started else
                        " · updates until tip" if timing == 'tip' else
                        " · 5-hour lock (no snapshot within 2 hours of tip)" if started else
                        " · replaced by the last snapshot within 2 hours of tip")
                tracking = (f"<div class='tracked-box lock-summary' data-lock-timing='{u.esc(timing)}'><strong class='tracked-label'>{label}: {u.esc(pick.prediction)} {lock_price} · {outcome}</strong>"
                            f"<small>Saved {u.tip_pt(pick.get('lock_snapshot_utc'))} · {u.pct(pick.prediction_p)} {when}{note} · "
                            f"{'Public record' if stage in analysis.PUBLIC_STAGES else 'Not in the public record'} · 1 unit</small></div>")
        book = "DraftKings" if dk else "DraftKings unavailable; no market"
        q = number("pre_q_home") if dk else np.nan
        live_spread, live = self.live_block(row, dk)
        detail = (f"<h3>Forecast and market</h3><p>{u.esc(row.away)} @ {u.esc(row.home)} · {u.esc(book)} prices. "
                  f"Market home win probability: {u.pct(q)} with the bookmaker margin removed. "
                  f"Forecast saved at {u.tip_pt(row.get('snapshot_utc'))}. Prices and forecasts freeze at tip.</p>")
        if live:
            fitted = self.live_fit.get("games") if isinstance(self.live_fit, dict) else None
            games = f"{fitted:,} past NBA games" if isinstance(fitted, int) and fitted > 0 else "past NBA games"
            detail += ("<p>During the game, <b>live win chance</b> updates every 30 seconds from the current score margin, "
                       "the time left and the last DraftKings spread saved before tip, "
                       f"using a formula fitted on {games}. "
                       "It is not the model’s forecast, is not saved and never changes a saved ML pick.</p>")
        if np.isfinite(p):
            detail += f"<p>Predicted margin: {u.esc(margin_team)} by {abs(margin):.1f} points. This is forecast context.</p>"
        if len(saved):
            detail += ("<h3>Recorded before play</h3><p>The saved ML winner and price stay fixed even if the forecast or market changes later. "
                       "The main record requires both teams to have played at least 10 games.</p>")
        if str(row.get("model_tag", "")) in u.AVAIL_TAGS:
            detail += "<p>The model includes the NBA injury report available when this forecast was saved.</p>"
        detail += self.factor_details(row, context) + self.injury_details(row)
        detail += "<p><a href='how-it-works.html'>How ML forecasts work →</a></p>"
        order_attr = f" data-order='{int(order)}'" if order is not None else ""
        return (f"<details class='gcard tool-card' data-gid='{u.esc(row.game_id)}' data-tracked='{int(bool(len(saved)))}' data-state='{'final' if final else 'upcoming'}'{order_attr} data-stage='{stage}'{live_spread}>"
                f"<summary><div class='g-meta'><span>{u.tip_pt(row.tip_utc)}</span><span class='badge st'>{status}</span></div>"
                + "".join(teams) + (f"<div class='stage-label'>{stage_text}</div>" if stage_text else "") + live + forecast + tracking
                + "<span class='details-cue'>Game details<i aria-hidden='true'>⌄</i></span></summary>"
                + f"<div class='g-detail'>{detail}</div></details>")

    def calibrated_readout(self, row, team):
        """The pooled cell's record, 1u on the model pick, as the card's third
        headline metric (owner request, 2026-11-18), with Realized WP and the
        cell's record as its evidence. Display only.

        Read at the five-hour lock once the game has a valid one (owner
        request, 2026-11-20): the lock's model P and DraftKings prices pick the
        cell, as the cell ROI forward log saves it, so a later price move does
        not swap the record. Before the lock, or without a valid lock, it reads
        the current forecast and price and says so."""
        u = self.ui
        locked = None
        five = cell_forward.five_hour  # the 5 h lock, also on the tracked view
        if pd.notna(pd.to_datetime(five(row, 'lock_snapshot_utc'), utc=True, errors='coerce')):
            locked = cell_forward.lock_view(row)
        view = locked if locked is not None else row
        if locked is not None:
            p_lock = float(locked['p_home'])
            team = locked['home'] if p_lock >= .5 else locked['away']
        estimate = self.calibration.estimate(view)
        # break even (owner request, 2026-11-20): the pick's raw price, read
        # where the cell is (the lock's once locked, else the current price)
        price = pd.to_numeric(view.get('pre_home_ml' if pd.to_numeric(view.get('p_home'), errors='coerce') >= .5 else 'pre_away_ml'), errors='coerce')
        breakeven = market.implied(price) if str(view.get('pre_book')) == 'dk' else float('nan')
        be = (f"<span data-break-even>break even {u.pct(breakeven)} ({u.esc(team or '')} at {u.ml_txt(price)})</span>"
              if np.isfinite(breakeven) else "<span data-break-even>break even unavailable</span>")
        if estimate is None:
            return ("<div class='calibration-evidence' data-season-calibration><p class='cell-head'>Similar model picks</p>"
                    f"<p>Requires a v11 forecast, team experience and valid DraftKings prices.</p><dl><dt>Break even</dt><dd>{be}</dd></dl></div>")
        n, wins, losses = estimate['games'], estimate['wins'], estimate['losses']
        who = f"Model picks like {u.esc(team)}’s" if team else "Similar model picks"
        head = f"{who}, all teams · past results, not a forecast"
        if locked is not None:
            timing = (f"<span data-cell-timing='lock'>At the 5-hour lock · "
                      f"{u.tip_pt(five(row, 'lock_snapshot_utc'))}</span>")
        elif (str(row.get('game_id')) in analysis.VOID_LOCKS
              or pd.notna(pd.to_numeric(row.get('home_won'), errors='coerce'))
              or pd.to_datetime(row.get('tip_utc'), utc=True, errors='coerce') <= self.built_utc):
            timing = (f"<span data-cell-timing='current'>No valid 5-hour lock · last saved price, "
                      f"{u.tip_pt(row.get('snapshot_utc'))}</span>")
        else:
            timing = (f"<span data-cell-timing='provisional'>Provisional until the 5-hour lock · current price, "
                      f"{u.tip_pt(row.get('snapshot_utc'))}</span>")

        def record(results):
            """W–L and ΔROI ± 1 SE (owner request, 2026-11-20): ROI minus
            the ROI the results' own no-vig prices imply."""
            w = sum(r['won'] for r in results)
            c = cell_roi(results)
            cse = f" ± {100 * c['delta_se']:.1f}" if np.isfinite(c['delta_se']) else ''
            return f"{w}–{len(results) - w}" + (f", ΔROI {100 * c['delta']:+.1f}{cse} pp" if c['priced'] else '')

        # season first, then the pooled cell beneath (owner request, 2026-11-20)
        season = pd.to_numeric(view.get('season'), errors='coerce')
        current = [r for r in estimate['evidence'] if r['season'] == season]
        rows = [("This season", f"<span data-cell-season>{record(current) if current else 'No results in this cell yet'}</span>"),
                ("Pooled", f"<span data-cell-pooled>{record(estimate['evidence']) if n else 'No results in this cell yet'}</span>")]
        if n:
            gap = 100 * (estimate['cell_rate'] - estimate['cell_market'])
            rows.append(("Cell vs market", f"<span data-cell-adjustment>Won {u.pct(estimate['cell_rate'])} vs a "
                         f"{u.pct(estimate['cell_market'])} market average ({gap:+.1f} pts, "
                         f"counted as {100 * estimate['cell_adjustment']:+.1f} after shrinkage)</span>"))
            # beside its break even for comparison (owner request, 2026-11-20)
            rows.append(("Realized WP", f"<span data-realized-wp>{u.pct(estimate['public_probability'])} {u.esc(team)}</span> · {be}"))
        if not n:
            rows.append(("Break even", be))
        rows.append(("Sample", f"{estimate['previous_games']} previous season + {estimate['current_games']} current season"))
        rows.append(("Cell", timing))
        body = "".join(f"<dt>{k}</dt><dd>{v}</dd>" for k, v in rows)
        return (f"<div class='calibration-evidence' data-season-calibration data-cell-games='{n}' data-cell-wins='{wins}'>"
                f"<p class='cell-head'>{head}</p><dl>{body}</dl></div>")

    def live_block(self, row, dk):
        """The live win chance (owner request, 2026-11-07; live_wp.py): the
        card's frozen DraftKings home spread as data-live-spread and an empty,
        hidden readout that window.nbaLive fills from ESPN's live score while
        the game is in progress. Nothing without a fit or a DraftKings spread;
        no number is written at build time."""
        u = self.ui
        spread = pd.to_numeric(row.get("pre_spread"), errors="coerce") if dk else np.nan
        if not self.live_fit or not np.isfinite(spread):
            return "", ""
        side = lambda s: f"<b>{u.esc(row[s])}</b>"  # noqa: E731
        block = ("<div class='live-wp' data-live-wp hidden><div class='lwp-head'><small>Live win chance</small>"
                 "<span>Score, time left and last pregame spread</span></div>"
                 f"<div class='lwp-row'><span>{side('away')} <em data-wp='away'>—</em></span>"
                 "<span class='lwp-bar' aria-hidden='true'><i></i></span>"
                 f"<span><em data-wp='home'>—</em> {side('home')}</span></div></div>")
        return f" data-live-spread='{spread:g}'", block

    def factor_details(self, row, context):
        u = self.ui
        heading = '<h3>Four factors · season to date</h3>'
        labels = (('Effective FG% ↑', '%', True), ('Turnovers / 100 poss. ↓', '', False),
                  ('Offensive rebound% ↑', '%', True), ('FTA / FGA ↑', '%', True),
                  ('Effective FG% ↓', '%', False), ('Turnovers / 100 poss. ↑', '', True),
                  ('Offensive rebound% ↓', '%', False), ('FTA / FGA ↓', '%', False))
        if all(context[s]['factors'] is None for s in ('away', 'home')):
            return heading + '<p class="context-note">Season comparison unavailable: no complete prior-game box-score totals were saved.</p>'
        html = (heading + "<table class='factor-table'><caption class='sr-only'>Season four-factor comparison before this slate</caption>"
                f"<thead><tr><th scope='col'>Factor</th><th scope='col'>{u.esc(row.away)}</th><th scope='col'>{u.esc(row.home)}</th></tr></thead><tbody>")
        for i, (label, unit, higher) in enumerate(labels):
            if i in (0, 4):
                html += f"<tr class='factor-group'><th colspan='3' scope='rowgroup'>{'Team offense' if i == 0 else 'Opponent rates allowed'}</th></tr>"
            values = [np.nan if context[s]['factors'] is None else context[s]['factors'][i] for s in ('away', 'home')]
            html += f"<tr><th scope='row'>{label}</th>"
            for j, value in enumerate(values):
                # Do not mark invisible differences between identically rounded values.
                a, b = round(value, 1), round(values[1-j], 1)
                best = np.isfinite(values).all() and ((a > b) if higher else (a < b))
                text = f'{value:.1f}{unit}' if np.isfinite(value) else '—'
                html += f"<td class='{'factor-best' if best else ''}'>{text}</td>"
            html += '</tr>'
        samples = ' · '.join(f"{u.esc(row[s])}: {context[s]['games']} games" for s in ('away', 'home') if context[s]['factors'] is not None)
        before = (pd.Timestamp(row.slate_date) - pd.Timedelta(days=1)).strftime('%b %-d, %Y')
        return (html + '</tbody></table>' + f"<p class='context-note'>Regular season through {before} · {samples}. "
                'Basketball-Reference season totals, without decay or prior-season blending. Arrows show the better direction; shaded values lead this comparison. '
                'eFG% = (FG + 0.5 × 3P) / FGA; rebound% = ORB / (ORB + opponent DRB); FTA / FGA measures free-throw attempts per field-goal attempt.</p>')

    def injury_details(self, row):
        u = self.ui
        html = '<h3>Player injuries</h3>'
        g = self.injuries[self.injuries.game_id.astype(str).eq(str(row.game_id))]
        at = pd.to_datetime(g.snapshot_utc, utc=True, errors='coerce')
        tip = pd.to_datetime(row.tip_utc, utc=True, errors='coerce')
        g = g[at.notna() & (at < tip)]
        if not len(g):
            return html + '<p class="context-note">No pregame injury list was captured for this game.</p>'
        order = {'Out': 0, 'Doubtful': 1, 'Questionable': 2, 'Day-To-Day': 3, 'Probable': 4}
        for side in ('away', 'home'):
            team = row[side]
            t = g[g.team.eq(team)]
            # Keep only this team's latest captured list, never a mixed edition.
            if len(t):
                at = pd.to_datetime(t.snapshot_utc, utc=True)
                t = t[at.eq(at.max())]
            listed = t[~t.status.isin(('NONE', ''))].copy()
            listed['order'] = listed.status.map(order).fillna(len(order))
            items = []
            for _, player in listed.sort_values(['order', 'name'], kind='stable').iterrows():
                detail = f'<small>{u.esc(player.detail)}</small>' if player.detail else ''
                items.append(f"<li><div class='inj-player'><b>{u.esc(player['name'])}</b><span class='badge'>{u.esc(player.status)}</span></div>{detail}</li>")
            if not items:
                items = ['<li>None listed in captured report.</li>' if len(t) else '<li>Injury list unavailable for this team.</li>']
            captured = pd.Timestamp(t.snapshot_utc.iloc[0]).tz_convert(u.PT) if len(t) else None
            stamp = f"<small>Captured {captured.strftime('%b %-d, %Y · %-I:%M %p PT')}</small>" if captured is not None else ''
            html += f"<section class='inj-team'><h4>{u.esc(u.TEAM_NAMES.get(team, team))} · {u.esc(team)}</h4><ul>{''.join(items)}</ul>{stamp}</section>"
        return (html + "<p class='context-note'>Source: ESPN pregame injury list. Display context only; the model uses the NBA’s official injury report separately. "
                'Lists refresh before tip and freeze afterward; the capture time can differ from the model lock.</p>')

    def today_page(self):
        u = self.ui
        day = self.native[self.native.slate_date.astype(str).eq(self.today)]
        title = pd.Timestamp(self.today).strftime("%A, %B %-d")
        body = self.head(title, "Model win chances for each game. Picks freeze at tip, from the last valid snapshot within 2 hours of tip.", True).replace("class='public-head'", "class='public-head today-head'")
        body += ("<div class='public-intro today-intro'><p>DraftKings prices · Pacific time<span class='intro-extra'> · Record: every game after each team’s opener</span>"
                 "<span data-scores-asof hidden> · Scores as of <time></time></span></p>"
                 "<span class='intro-links'><a href='performance.html'>ML performance →</a><a href='how-it-works.html'>How to read →</a></span></div>")
        if not len(day):
            body += "<div class='public-empty'><h2>No games to show</h2><p>There are no saved regular-season forecasts for this slate. Check back for the next update.</p></div>"
        else:
            body += "<div class='game-filters' data-filter hidden>"
            for group, label, default, options in (
                    ('state', 'Game status', 'all', (("all", "All"), ("upcoming", "Upcoming"), ("live", "Live"), ("final", "Final"))),):
                body += f"<div class='filter-group'><span>{label}</span><div class='seg' role='group' aria-label='{label}'>" + "".join(
                    f"<button type='button' data-group='{group}' data-show='{key}' aria-pressed='{'true' if key == default else 'false'}'>{name}<span class='ct'>0</span></button>"
                    for key, name in options) + "</div></div>"
            body += "</div>"
            # tip order, games already final at the bottom (the browser keeps
            # live games first and re-sorts as states change: FILTER_JS)
            rows = list(day.sort_values("tip_utc", kind="stable").iterrows())
            done = [np.isfinite(pd.to_numeric(r.get("home_won"), errors="coerce")) for _, r in rows]
            cards = sorted(((bool(f), i, self.card(r, i)) for i, ((_, r), f) in enumerate(zip(rows, done))),
                           key=lambda t: (t[0], t[1]))
            body += f"<div class='tool-grid' data-slate='{u.esc(self.today)}'>" + "".join(c for *_, c in cards) + "</div>"
            body += ("<div class='public-empty' data-filter-empty role='status' hidden><p>No games match these filters.</p><button type='button' data-filter-reset>Show all games</button></div>"
                     + FILTER_JS + live_wp.script(self.live_fit) + u.SCORES_JS)
        return self.page("Today · NBA Composite", "index.html", body)

    def results_page(self):
        body = self.head("ML results", "Every v11 moneyline pick and how it finished, newest first. Live picks and historical replays are labeled.")
        body += self.prediction_results() + self.void_note() + PREDICTION_FILTER_JS
        return self.page("Results · NBA Composite", "results.html", body)

    @staticmethod
    def prediction_result(row):
        return "Pending" if pd.isna(row.prediction_won) else "Win" if row.prediction_won == 1 else "Loss"

    def prediction_results(self):
        u = self.ui
        d = analysis.model_prediction_moneyline(analysis.public_predictions(self.predictions), by="source")
        body = self.prediction_moneyline_note(d)
        if not len(d):
            return body + "<div class='public-empty'><h3>No locked v11 predictions yet</h3><p>Predictions appear here once a valid locked snapshot is saved.</p></div>"
        options = (("source", "Record source", [("live", "Saved live locks"),("replay", "Historical replay")]),
                   ("season", "Prediction season", [("all", "All seasons")]+[(str(s),u.season_txt(s)) for s in sorted(set(d.season.astype(int)), reverse=True)]),
                   ("outcome", "Prediction outcome", [("all", "All outcomes"),("win", "Win"),("loss", "Loss"),("pending", "Pending")]))
        body += "<div class='public-filters'>" + "".join(
            f"<div><label for='prediction-{key}'>{name}</label><select id='prediction-{key}' data-prediction-filter='{key}'>"
            + "".join(f"<option value='{v}'>{label}</option>" for v,label in opts)+"</select></div>"
            for key,name,opts in options) + "</div>"
        labels = ["Game", "Model vs market", "Source / price", "Actual result", "Closing favorite",
                  "Moneyline return", "Running ROI"]
        widths = (17, 21, 14, 10, 12, 12, 14)
        rows = []
        for _, r in d.sort_values(['tip_utc','game_id'], ascending=False).iterrows():
            result = self.prediction_result(r)
            q = pd.to_numeric(r.get('close_q_home'), errors='coerce')
            done = pd.notna(r.prediction_won)
            close_prices = [pd.to_numeric(r.get(c), errors='coerce') for c in ('close_home_ml','close_away_ml')]
            if done and r.get('close_book') == analysis.HYPOTHESIS_BOOK and 0 < q < 1 and np.isfinite(close_prices).all():
                fav = r.home if q >= .5 else r.away
                won = (q >= .5) == (float(r.home_won) == 1)
                closing = f"{u.esc(fav)}<small>{'Win' if won else 'Loss'} · {u.pct(max(q,1-q))}</small>"
            else:
                closing = '—<small>' + ('Close unavailable' if done else 'Awaiting close') + '</small>'
            replay = r.prediction_source == 'replay'
            lock_label = LOCK_LABEL.get(str(r.get('lock_timing', '5 h')), '5 h lock')
            source_q_home = pd.to_numeric(r.get('close_q_home' if replay else 'lock_q_home'), errors='coerce')
            source_book = r.get('close_book' if replay else 'lock_book')
            same_home = r.prediction == r.home
            source_q = (source_q_home if same_home else 1-source_q_home) if source_book == 'dk' and 0 < source_q_home < 1 else np.nan
            close_q = (q if same_home else 1-q) if r.get('close_book') == 'dk' and 0 < q < 1 else np.nan
            comparison = (f"{u.esc(r.prediction)}<small>Model: {u.pct(r.prediction_p)} · {'replay' if replay else lock_label}</small>"
                          f"<small>Market implied: {u.pct(source_q)} · {'close' if replay else lock_label} · no vig</small>")
            if not replay:
                comparison += f"<small>Market implied: {u.pct(close_q)} · close · no vig</small>"
            provenance = (f"Historical replay<small>{u.esc(r.basis)} · DraftKings close</small>" if replay else
                          f"Saved live lock<small>{u.tip_pt(r.lock_snapshot_utc)} · {u.esc(str(r.lock_snapshot_utc)[:10])}</small>")
            cells = [f"{u.esc(r.away)} @ {u.esc(r.home)}<small>{u.esc(r.slate_date)} · {u.tip_pt(r.tip_utc)}</small>"
                     f"<small>{u.season_txt(int(r.season))}</small>",
                     comparison,
                     provenance,
                     f"<span class='prediction-badge'>{result}</span><small>{u.esc(r.prediction)}</small>", closing,
                     *self.prediction_moneyline_cells(r)]
            rows.append(f"<tr data-prediction-row data-stage='{r.prediction_stage}' data-season='{int(r.season)}' data-outcome='{result.lower()}' data-source='{r.prediction_source}'{' hidden' if r.prediction_source != 'live' else ''}>"
                        + "".join(f"<td data-label='{label}'>{value}</td>" for label,value in zip(labels,cells))+"</tr>")
        return (body + "<table class='public-table prediction-table'><colgroup>" + "".join(f"<col style='width:{w}%'>" for w in widths)
                + "</colgroup><thead><tr>"+"".join(f"<th>{l}</th>" for l in labels)
                + "</tr></thead><tbody>"+"".join(rows)+"</tbody></table>"
                + "<div class='table-more' data-predictions-more hidden><span data-predictions-count></span><button type='button'>Show more</button></div>"
                + "<div class='public-empty' data-predictions-empty hidden><p>No predictions match these filters.</p></div>")

    def prediction_moneyline_cells(self, r):
        """Results' two moneyline cells for one prediction (owner request,
        2026-11-09): its flat 1-unit return at the DraftKings lock price,
        and its season × source's ROI through that game (games 1+)."""
        u = self.ui
        if pd.isna(r.ml):
            return ["—<small>No DraftKings price at the lock</small>", "—"]
        price = f"<small>{u.ml_txt(r.ml)} · {'replay close' if r.prediction_source == 'replay' else LOCK_LABEL.get(str(r.get('lock_timing', '5 h')), '5 h lock')}</small>"
        if pd.isna(r.ml_units):
            return ["—" + price, "—"]
        return [f"{r.ml_units:+.2f}u" + price,
                f"{100 * r.ml_run_roi:+.1f}%<small>{int(r.ml_run_n)} priced · {r.ml_run_units:+.2f}u</small>"]

    def source_note(self):
        """The two public sources and the games 1+ scope (owner approval,
        2026-11-13): never pooled, the replay labelled as hindsight."""
        return ("<p class='public-note' data-source-note><b>Saved live locks</b> are the picks saved before tip, at those prices: five hours before tip until November 29, 2026, and from November 30 the last valid snapshot within 2 hours of tip (the 5-hour lock if there is none). "
                "<b>Historical replay</b> runs the v11 model on past games at DraftKings closing prices: hindsight, shown separately and never added to the live record. "
                "The ML rule was chosen after historical outcomes were known, so neither is a pure forward test. "
                "Both count every game after each team’s opener; the registered rule tracks games with both teams at 10+ separately.</p>")

    def prediction_moneyline_note(self, d):
        return ("<p class='public-note' data-prediction-moneyline><b>v11 moneyline record · flat 1u · games 1+.</b> Saved live locks use their lock prices (5 h until November 29, 2026; the last snapshot within 2 h of tip from November 30); "
                "historical replay uses closing prices and is shown separately. <a href='performance.html'>ML performance →</a></p>"
                "<details class='public-note'><summary>How to read this table</summary>"
                "<p>Model and market probabilities refer to the same selected team; Actual result is that team’s Win or Loss. Market implied probabilities remove the bookmaker’s margin. A realized win rate is measured across games on ML stats.</p>"
                + self.source_note()
                + "<p><b>Moneyline return</b> stakes 1 unit per priced winner. "
                "<b>Running ROI</b> accumulates within each season and source in game order; changing a filter does not recalculate it. "
                "Missing prices keep their forecast W/L but have no return. No edge or confidence filter. "
                "<a href='performance.html'>ROI, uncertainty and market-price baseline →</a></p></details>")

    def prediction_performance(self):
        u = self.ui
        d = analysis.model_prediction_moneyline(analysis.public_predictions(self.predictions), by="source")
        seasons = sorted(set(d.season.astype(int)) if len(d) else {self.season}, reverse=True)
        sources = [('live', 'Saved live locks'), ('replay', 'Historical replay')]
        season_options = [('all', 'All seasons')] + [(str(x), u.season_txt(x)) for x in seasons]
        options = [('source', 'Record source', sources), ('season', 'Season', season_options)]
        body = "<section id='model-predictions'>" + self.source_note()
        body += "<div class='public-filters'>" + ''.join(
            f"<div><label for='performance-{key}'>{name}</label><select id='performance-{key}' data-performance-filter='{key}'>"
            + ''.join(f"<option value='{v}'>{label}</option>" for v, label in opts) + '</select></div>'
            for key, name, opts in options) + '</div>'
        # Live and replay side by side for the selected season; never pooled.
        for season, season_label in season_options:
            part = d
            if len(part) and season != 'all':
                part = part[part.season.astype(int).eq(int(season))]
            hidden = '' if season == 'all' else ' hidden'
            body += f"<section class='source-summary' aria-label='Live and replay comparison' data-source-summary data-season='{season}'{hidden}>"
            for source, name in sources:
                subset = part[part.prediction_source.eq(source)] if len(part) else part
                r = analysis.model_prediction_summary(subset)
                ml = analysis.model_prediction_moneyline_summary(subset)
                record = f"{r['w']}–{r['l']}" if r['n'] else '—'
                roi = f"{100 * ml['roi']:+.1f}%" if ml else '—'
                timing = 'Saved lock prices' if source == 'live' else 'Reconstructed at closing prices'
                body += (f"<article><h3>{name}</h3><p>Games 1+ · {season_label}</p>"
                         f"<p><strong>{record}</strong> W/L · <strong>{roi}</strong> ROI</p>"
                         f"<p>{r['n']} graded · {r['pending']} pending · {ml['n'] if ml else 0} priced</p><p>{timing}</p></article>")
            body += '</section>'
        for source, source_label in sources:
            for season, season_label in season_options:
                part = d
                if len(part):
                    part = part[part.prediction_source.eq(source)]
                    if season != 'all':
                        part = part[part.season.astype(int).eq(int(season))]
                hidden = '' if (source, season) == ('live', 'all') else ' hidden'
                body += (f"<article class='ml-hero' data-ml-panel data-source='{source}' data-season='{season}'{hidden}>"
                         f"<h2>{source_label}</h2><div class='record-label'>Games 1+ · {season_label} · v11</div>"
                         + self.ml_performance_panel(part) + '</article>')
        return body + '</section>' + PERFORMANCE_FILTER_JS + MATRIX_JS

    def ml_performance_panel(self, part):
        u = self.ui
        r = analysis.model_prediction_summary(part)
        ml = analysis.model_prediction_moneyline_summary(part)
        if not len(part):
            return "<div class='public-empty'><h3>No predictions in this view yet</h3><p>Games enter once both teams have played their opener and a valid locked prediction is saved.</p></div>"
        roi = f"{100 * ml['roi']:+.1f}%" if ml else '—'
        units = f"{ml['units']:+.2f}u" if ml else '—'
        record = f"{r['w']}–{r['l']}" if r['n'] else '—'
        body = ("<div class='ml-metrics'>"
                f"<div><small>Moneyline ROI</small><strong>{roi}</strong></div>"
                f"<div><small>Net return · flat 1u</small><strong>{units}</strong></div>"
                f"<div><small>Winner record</small><strong class='record'>{record}</strong></div>"
                f"<div><small>Winner accuracy</small><strong>{u.pct(r['accuracy'])}</strong></div></div>")
        facts = [f"{r['n']} graded · {r['pending']} pending",
                 f"95% Wilson interval: {u.pct(r['low'], 0)}–{u.pct(r['high'], 0)}"]
        if ml:
            error = f"±{u.se_txt(ml['roi_se'])} pp (1 SE)" if np.isfinite(ml['roi_se']) and ml['n'] > 1 else 'not estimable from one pick'
            null = f"{100 * ml['roi_null']:+.1f}%" if np.isfinite(ml['roi_null']) else 'unavailable'
            facts += [f"{ml['n']} priced picks · ROI uncertainty {error}",
                      f"Market-price baseline {null}"]
        body += "<ul class='panel-facts'>" + "".join(f"<li>{f}</li>" for f in facts) + "</ul>"
        if ml:
            ordered = part[part.ml_units.notna()].sort_values(['tip_utc', 'game_id'])
            body += "<details><summary>Return over time</summary>" + u.units_svg(ordered.ml_units.tolist(), 'Cumulative ML return', width=800) + '</details>'
        else:
            body += "<p class='public-note'>No graded, priced ML picks yet. Pending games have no return.</p>"
        if ml and ml['n'] > 1 and np.isfinite(ml['roi_se']) and abs(ml['roi']) <= ml['roi_se']:
            body += "<p class='public-note'>The observed ROI is within one standard error of zero; this sample does not separate the return from break-even at that uncertainty level.</p>"
        body += ("<p class='public-note'>Every result is retained. Accuracy counts winners; ROI includes the price paid, so a high win rate can still lose money. "
                 "Missing-price forecasts stay in winner W/L. Small samples have wide uncertainty; a high win rate alone does not establish profitable betting.</p>")
        body += self.chalk_section(part)
        c = r['comparison']
        body += "<section class='ml-section'><h3>Against the closing market</h3>"
        if c:
            mw, fw = (int(round(c[k]['acc'] * c['n'])) for k in ('model', 'market'))
            losses = [c['model'][k] - c['market'][k] for k in ('logloss', 'brier')]
            quality = 'worse than' if all(x > 0 for x in losses) else 'better than' if all(x < 0 for x in losses) else 'mixed against'
            body += (f"<p class='public-note'>Closing favorite: {fw}–{c['n']-fw} · {u.pct(c['market']['acc'])}. "
                     f"Model on those same {c['n']} games: {mw}–{c['n']-mw}. "
                     f"The model’s probability scores are {quality} the closing market in this view.</p>"
                     "<table class='prediction-comparison'><caption>Probability quality · lower is better</caption>"
                     "<thead><tr><th>Score</th><th>Model</th><th>Market at close</th></tr></thead><tbody>"
                     + ''.join(f"<tr><td>{name}</td><td>{c['model'][key]:.4f}</td><td>{c['market'][key]:.4f}</td></tr>"
                               for key, name in [('logloss', 'Log loss'), ('brier', 'Brier score')]) + '</tbody></table>'
                     "<details><summary>What these scores mean</summary><p>Log loss and Brier score measure how well probabilities match outcomes; lower is better. "
                     "The closing market is a later benchmark than a locked pick: it has seen more news.</p></details>")
        else:
            body += "<p class='public-note'>The market comparison appears when graded games have usable DraftKings closing prices.</p>"
        body += "</section>"
        return body + self.roi_matrix(part)

    def both_positive_ids(self, part):
        """Live picks whose cell ΔROI was > 0 both this season and pooled at
        their lock, as the card read it (earlier slates only). Research
        rule (research/cell_both_positive.py), shown for comparison only."""
        cache = self.__dict__.setdefault('_both_positive', {})
        out = set()
        for _, row in part[part.prediction_source.eq('live')].iterrows():
            gid = str(row.game_id)
            if gid not in cache:
                view = cell_forward.lock_view(row)
                est = self.calibration.estimate(view) if view is not None else None
                ok = False
                if est and est['evidence']:
                    season = pd.to_numeric(view.get('season'), errors='coerce')
                    current = [r for r in est['evidence'] if r['season'] == season]
                    ok = bool(current) and cell_roi(current)['delta'] > 0 and cell_roi(est['evidence'])['delta'] > 0
                cache[gid] = ok
            if cache[gid]:
                out.add(gid)
        return out

    def chalk_section(self, part):
        """The model's pick against always betting the favorite on the same
        games and prices (owner request, 2026-11-20). Descriptive only."""
        u = self.ui
        live = part['prediction_source'].eq('live').all() if len(part) else False
        c = analysis.model_vs_chalk(part, self.both_positive_ids(part) if live else None)
        if not c:
            return ""

        def roi(r):
            if not r['n']:
                return '—'
            se = f" ± {u.se_txt(r['se'])}" if np.isfinite(r['se']) else ''
            return f"{100 * r['roi']:+.1f}%{se}"

        def group(title, g):
            head = f"<tr class='grp'><th colspan='4'>{title} · {g['n']}</th></tr>"
            if not g['n']:
                return head
            return head + ''.join(f"<tr><td>{k}</td><td>{r['w']}–{r['n'] - r['w']}</td><td>{roi(r)}</td>"
                                  f"<td>{r['units']:+.1f}u</td></tr>"
                                  for k, r in (('Model', g['model']), ('Favorite', g['chalk'])))
        rows = (group('All games', c) + group('Model backs the underdog', c['differ'])
                + (group('Cell ΔROI > 0, season and pooled', c['rule']) if c['rule'] else ''))
        gap = (f"{100 * c['diff']:+.1f} ± {u.se_txt(c['diff_se'])} pp per pick"
               if np.isfinite(c['diff_se']) else f"{100 * c['diff']:+.1f} pp per pick")
        note = ("The cell rows use each lock’s card as it stood before tip; a walk-forward found that rule does not beat every pick."
                if c['rule'] else "Cell rows need an earlier DraftKings season, so replay has none. "
                "Replay probabilities come from a model fitted on these seasons, which flatters it.")
        return ("<section class='ml-section' data-chalk><h3>Against always betting the favorite</h3>"
                "<table class='chalk-table'><caption>Same games and saved prices · 1u · ROI ± 1 SE</caption>"
                "<thead><tr><th></th><th>W–L</th><th>ROI</th><th>Units</th></tr></thead><tbody>"
                f"{rows}</tbody></table>"
                f"<p class='public-note'>Model minus favorite: <b data-chalk-diff>{gap}</b> (1 SE). {note}</p></section>")

    def roi_matrix(self, part):
        """Graded, priced model-winner picks per joint WP cell, cut to each
        MATRIX_WINDOWS option (latest 50 by default).

        Part already has the page's stage/source/season filters. Native rows
        use saved lock P/prices; replay rows use saved model P/closing prices.
        """
        if not len(part):
            return ''
        u = self.ui
        d = analysis.model_prediction_moneyline(part)
        cells = {}
        for _, r in d.sort_values(['slate_date', 'game_id'], kind='stable').iterrows():
            if pd.isna(r.ml_units) or pd.isna(r.prediction_won):
                continue
            prefix = 'lock' if r.prediction_source == 'live' else 'close'
            q_home = market.devig(r.get(f'{prefix}_home_ml'), r.get(f'{prefix}_away_ml'))
            if not np.isfinite(q_home):
                continue
            q = q_home if r.prediction == r.home else 1-q_home
            key = (wp_calibration.band(r.prediction_p, wp_calibration.MODEL_BOUNDS),
                   wp_calibration.band(q, wp_calibration.MARKET_BOUNDS))
            cells.setdefault(key, []).append(r)
        model_labels = ['50–60%', '60–70%', '70–80%', '80–100%']
        market_labels = ['<50%', '50–60%', '60–70%', '70–80%', '80–100%']
        # Window switch (owner approval, 2026-11-13): the same cells, cut to
        # the latest N per cell in slate order, or all games in the selection.
        body = ("<section class='ml-section'><h3>ROI by model and market win probability</h3>"
                "<div class='matrix-head'><p class='public-note'>Each square: 1 unit on the model’s pick, by model and market win probability.</p>"
                "<div class='seg matrix-tabs' role='group' aria-label='Results per square'>"
                + ''.join(f"<button type='button' data-matrix-show='{key}' aria-pressed='{'true' if key == MATRIX_DEFAULT else 'false'}'>{name}</button>"
                          for key, name, _ in MATRIX_WINDOWS) + "</div></div>")
        for key, name, window in MATRIX_WINDOWS:
            scope = f"latest {window} per cell" if window else "all games in this selection"
            body += (f"<div class='matrix-window' data-matrix-window='{key}'{'' if key == MATRIX_DEFAULT else ' hidden'}>"
                     "<div class='roi-matrix-wrap'><table class='roi-matrix' data-roi-matrix>"
                     f"<caption class='sr-only'>ROI lookup matrix · {scope}</caption>"
                     "<thead><tr><th scope='col'>Market WP →<br>Model WP ↓</th>"
                     + ''.join(f"<th scope='col'>{label}</th>" for label in market_labels) + '</tr></thead><tbody>')
            retained, units = 0, 0.0
            for pb, label in enumerate(model_labels):
                body += f"<tr><th scope='row'>{label}</th>"
                for qb in range(len(market_labels)):
                    cell = cells.get((pb, qb), [])
                    if window:
                        cell = cell[-window:]
                    n = len(cell)
                    if not n:
                        body += f"<td data-model-band='{pb}' data-market-band='{qb}' data-n='0'>—</td>"
                        continue
                    units_each = [float(r.ml_units) for r in cell]
                    profit = math.fsum(units_each)
                    wins = sum(int(r.prediction_won) for r in cell)
                    roi = profit/n
                    se = unit_se(units_each)
                    se_text = (f"<small data-roi-se>± {100*se:.1f} pp</small>" if np.isfinite(se)
                               else f"<small data-roi-se>{'all wins' if wins == n else 'all losses'} · no SE</small>" if n > 1 else '')
                    color = 'positive' if profit > 0 else 'negative' if profit < 0 else 'neutral'
                    body += (f"<td class='{color}' data-model-band='{pb}' data-market-band='{qb}' data-n='{n}'>"
                             f"<strong>{100*roi:+.1f}%</strong>{se_text}<small>{n} game{'s' if n != 1 else ''} · {wins}–{n-wins}</small>"
                             f"<small>{profit:+.2f}u</small></td>")
                    retained += n
                    units += profit
                body += '</tr>'
            body += ('</tbody></table></div>'
                     f"<p class='public-note'>{scope.capitalize()}: {retained} priced results · {units:+.2f}u. "
                     "± is 1 standard error of the ROI; a square where every result is a win (or every one a loss) shows none, since its spread would understate the uncertainty. Cells are descriptive, not a filter or a betting rule. Small samples can show extreme ROI.</p></div>")
        return body + ("<details><summary>How the matrix works</summary><p>"
                       "Each square stakes 1 unit on the model’s selected team; both WP bands refer to that same team, across all NBA teams. "
                       "Market WP removes the bookmaker’s margin. Below 50% includes model-picked market underdogs. "
                       "Uses the current source and season filters (games 1+), then keeps the latest 50 or 100 graded priced games per cell, ordered by slate date and game ID, or all of them; pending and unpriced games are excluded. "
                       "Live uses lock probabilities and prices; replay uses historical model forecasts and closing prices.</p></details></section>")

    def stage(self, hyp, season):
        u = self.ui
        records = [r for r in self.records if r['hyp']['key'] == hyp['key'] and r['season'] == season]
        grades = [r['grade'] for r in records if r['grade'] is not None]
        pending = len(records)-len(grades)
        label = "Early · games 1–9" if hyp['early'] else "Established · games 10+"
        start = f"<section class='stage-panel'><h3>{label}</h3>"
        if not grades:
            return start+f"<div class='empty-stage'>No graded picks yet</div><div class='empty-help'>{pending} pending · The record begins with the first qualifying result.</div></section>"
        d = pd.DataFrame(grades)
        ou = hyp.get('market') == 'ou'
        r = (analysis.ou_row(hyp['key'], d) if ou else
             analysis.ats_row(hyp['key'], d) if hyp.get('market') == 'ats' else analysis.roi_row(hyp['key'], d))
        pushes = r.get('push',0)
        record = f"{r['w']}–{r['l']}" + (f"–{pushes}" if pushes else "")
        tags = (rec['row'].get(f"{rec['price']}_model_tag") for rec in records)
        models = (["totals model"] if ou else
                  sorted({m.group(0) for t in tags for m in [re.search(r'v\d+$', str(t))] if m}))
        bench = (f"Same-game over ROI {100 * r['over_roi']:+.1f}%." if ou else
                 f"Same-game market favorite ROI {u.fav_txt(r)}.")
        z = analysis.z_vs_null(r)
        c = u.sig_cls(z)
        chart_records = sorted((rec for rec in records if rec['grade'] is not None),key=lambda rec:str(rec['row'].tip_utc))
        chart = u.units_svg([rec['grade']['units'] for rec in chart_records], "Cumulative return",width=560)
        uncertainty = (f"ROI uncertainty ±{u.se_txt(r['roi_se'])} pp (1 SE)."
                       if np.isfinite(r['roi_se']) else "More graded picks are needed to estimate uncertainty.")
        return (start+f"<span class='record'>{record}</span><span class='sample'>{r['n']} graded · {pending} pending</span>"
                f"<div class='stage-stats'><div>Return<b>{r['units']:+.2f}u</b></div><div>ROI<b class='{c}'>{100*r['roi']:+.1f}%</b></div></div>"
                f"<p class='null'>{uncertainty} Market-price baseline {100*r['roi_null']:+.1f}%.</p>"
                f"<details><summary>Benchmarks and return chart</summary><p>Flat 1 unit per pick. {bench} "
                f"Model at the {analysis.PRICE_NAMES[hyp['native']]}: {u.esc(' / '.join(models) or 'recorded model')}. "
                "Color marks a gap of at least two standard errors from the market-price baseline.</p>"+chart+"</details></section>")

    def restart_txt(self):
        """'October 29, 2026': the reset slate, where the v11-family record starts."""
        d = pd.Timestamp(analysis.FAMILY_SLATE)
        return f"{d:%B} {d.day}, {d.year}"

    def restart_note(self):
        """The one dated line (model-family reset amendment): the record
        restarted with the current model; earlier picks are kept apart."""
        return (f"<p class='public-note'>Tracked records restarted with the {self.restart_txt()} games, "
                "when the current model version began. Picks recorded under earlier versions are kept "
                "separately and are not included here.</p>")

    def ou2_txt(self):
        """'November 3, 2026': the last slate whose O/U picks were scored by
        the live totals model's one-time rescore (the slate before its first
        native lock; the latest rescored slate before activation): ou2's, or
        ou3's once active."""
        if self.ou == "ou3":
            act, rs = analysis.ou3_activation_slate(self.native), analysis.load_ou3_rescore()
        else:
            act, rs = analysis.ou2_activation_slate(self.native), analysis.load_ou_rescore()
        dates = rs["slate_date"].astype(str) if len(rs) and "slate_date" in rs else pd.Series(dtype=str)
        if act is not None:
            dates = dates[dates < act]
        if not len(dates):
            return None
        d = pd.Timestamp(dates.max())
        return f"{d:%B} {d.day}, {d.year}"

    def ou2_clause(self):
        """How it works only (owner, 2026-11-03: not on Results or
        Performance): one clause that O/U picks before ou2's activation were
        scored with the current totals model from lock-time information.
        Nothing without any."""
        last = self.ou2_txt()
        if last is None:
            return ""
        return f" Picks through {last} were scored with this model from the information available at each lock."

    def void_note(self):
        """The one dated line (stale game-log locks amendment, 2026-11-03):
        eight locks are void and left out of every record."""
        return ("<p class='public-note'>Picks and predictions for eight games on October 31 and "
                "November 2, 2026 are void and not counted: they locked before the previous "
                "night’s games reached the model’s game data.</p>")

    def gap_note(self):
        """The one dated line (H4 retirement amendment, 2026-11-10): a fourth
        test left the pages; its picks are kept apart. No H4 figure."""
        d = pd.Timestamp(analysis.GAP_CLOSE_SLATE) - pd.Timedelta(days=1)
        return ("<p class='public-note'>A fourth test, large probability gap, was retired after the "
                f"{d:%B} {d.day}, {d.year} games. Its picks are kept separately and are not included here.</p>")

    def performance_page(self):
        body = self.head("ML performance", "The v11 moneyline record. Saved live locks lead; historical replay is shown separately for comparison.")
        body += self.prediction_performance() + self.void_note()
        return self.page("Performance · NBA Composite", "performance.html", body)

    def guide_page(self):
        body = self.head("How it works", "One ML forecast per game. A fixed rule and a visible record.")
        body += """<div class='guide'><section><h2>The ML record</h2>
<p>The public record counts every game after each team’s season opener: early-season games and games with both teams at 10+ together. Opening games (each team’s first game) appear on Today as forecasts only. The registered ML rule, frozen on November 10, 2026, counts only games where both teams have completed at least 10 games; it is tracked separately and unchanged. Since November 13, 2026 the public pages show games 1+.</p>
<p>Pick the team with the higher v11 win probability; at exactly 50%, pick the home team. Track a flat <b>1 unit</b> at its saved DraftKings moneyline, with both prices available. There is no edge, favorite, confidence or price-band filter.</p>
<p>A live pick freezes at tip at the last valid priced snapshot taken within 2 hours of tip whose game data include every completed game; if no such snapshot was saved (scheduled builds can be dropped), the first valid priced snapshot within 5 hours of tip whose game data include every completed game is used instead. Until November 29, 2026 every pick froze at that 5-hour snapshot; from November 30, 2026 picks lock at tip (owner decision, November 29, 2026), and both timings continue in the same record. Later forecasts and closing prices never replace a frozen pick. A missing lock or price means no ML return; a forecast without a price still keeps its winner W/L.</p>
<p>This rule was frozen on November 10, 2026 after reviewing historical results. Future model families need a separate decision. Accuracy is a forecast measure; it does not establish a profitable bet.</p></section>
<section><h2>Reading ML performance</h2>""" + self.source_note() + """
<p>The default is the <b>saved live record across seasons</b>. Live and replay summaries appear side by side and are never added together. Every game counts once: a native game is never replaced by a replay, including when its live lock is missing or void.</p>
<p>Historical replays must carry a v11-family tag and a graded result, and use their saved DraftKings <b>closing</b> prices. They are reconstructed or rebuilt with historical inputs, rather than predictions captured live. Replays do not demonstrate executable five-hour returns. The record never uses another book’s prices.</p>
<p><b>ROI</b> is net return divided by stakes. Uncertainty is ±1 standard error, narrower than a 95% interval. The market-price baseline is the return expected if the no-vig market probability is right, including the bookmaker’s margin. The same-game favorite is a separate betting benchmark: <b>Against always betting the favorite</b> compares the model’s pick with betting the no-vig favorite in every game, on the same games at the same saved prices, and shows the games where they differ.</p>
<p>Winner accuracy has a 95% Wilson interval. Log loss and Brier compare the model with the closing DraftKings market on identical games; lower is better. <b>ROI lookup matrix</b> groups model-selected teams jointly by saved model WP (rows) and no-vig DraftKings WP for the same team (columns). It applies the source and season filters, then retains the latest 50 completed priced picks in each cell by default, ordered by slate date and game ID; a switch shows the latest 100 or all games in the selection instead. Each pick stakes 1 unit at its source price: five-hour locks for live and closing prices for replay. Cells show net ROI ± 1 standard error, count, W/L and units; missing prices and pending games do not enter. Model-picked market underdogs appear below 50% market WP. The filtered matrix can have a different population from the cards’ pooled previous/current-season Realized WP. Cells are descriptive and never select picks. Results keeps each game, source, price and outcome. Its running ROI accumulates within each season and source and does not change with filters.</p>""" + self.void_note() + """</section>
<section><h2>Reading today’s games</h2>
<p><b>Model probability</b> is the chance of the model’s predicted winner winning; <b>DraftKings no vig</b> is that team’s current market-implied win probability with the bookmaker’s margin removed. Posted moneylines remain beside each team. The <b>break-even probability</b>, in the card’s details beside Realized WP, is the win rate needed to cover that price, including the bookmaker’s margin. A predicted winner is not necessarily good value. Model and market probabilities refer to the same team and can update until tip. Actual result is that team’s Win or Loss; realized win rates across games appear in ML performance. A saved <b>locked pick</b> is shown separately at its original price. Times are Pacific.</p>
<p><b>Live win chance</b> updates every 30 seconds while games are in progress, from the current score, the time left and the last DraftKings spread saved before tip. A build runs about 20 minutes before each tip so that spread is close to the closing line; a line that moves in the final minutes is not captured. It is display context, is not saved and never changes a pick or record.</p>
<p>Game details retain the predicted margin, both teams’ season records, four factors from games before the slate, and timestamped ESPN injuries. The model uses the NBA’s official injury report separately.</p></section>
<section id='in-season-calibration'><h2>Model picks like this one and Realized WP</h2>
<p><b>Model picks like this one</b>, in each card’s details, is the past record of the model’s picks in the same cell: every team’s games where the model’s win probability and the no-vig DraftKings probability fell in the same bands, not that team’s own record. <b>This season</b> counts this season’s games in the cell only, which are few and noisy early on; <b>Pooled</b> adds last season, 1 unit on the model pick in each of the cell’s latest 200 past games, each at its own saved price (live picks at their lock price, previous-season replays at their DraftKings close). Each line shows W–L and <b>ΔROI</b>. Even fairly priced bets lose the bookmaker’s margin, so ΔROI subtracts the ROI those same bets’ no-vig DraftKings prices expected (about −4%): <b>ΔROI = ROI − expected ROI</b>, in percentage points, ± 1 standard error. 0 means the picks did exactly as their prices implied; above 0, better. Once a game locks, the cell is the one the 5-hour lock’s model probability and DraftKings price select, so a later price move does not swap the record; before the lock it follows the current forecast and price and is marked provisional. A backtest found that a cell’s past ROI did not predict its next results, so it is a record to monitor, not a forecast, a rule or a recommendation. From November 18, 2026 each lock’s cell and that cell’s record are also saved once before tip, so the cells’ later results can be checked against what was known at the time.</p>
<p><b>Realized WP</b>, in the cell details, is an experimental estimate built from the same lookup of realized model–market interactions for the <b>same team and cell as that record</b> (the lock’s once the game locks). Model WP selects the matrix row and no-vig DraftKings WP selects the column. The cell pools games across <b>all NBA teams</b>; it is not that franchise’s record.</p>
<p><b>Realized WP = this game’s no-vig DraftKings WP + shrunk cell adjustment</b>, limited to 0–100%. The cell adjustment is the cell win rate minus the cell average no-vig market WP: wins ÷ games among the latest 200 actual results in that cell, against those same games’ no-vig DraftKings WP for their model-selected teams. A market band is 10 to 20 points wide, so the cell’s games rarely carry the same price as tonight’s game; the adjustment measures how far the cell beat or missed its own prices rather than its raw win rate.</p>
<p>ΔROI does not enter Realized WP.</p>
<p><b>Shrinkage.</b> The cell adjustment is multiplied by n ÷ (n + 200), where n is the number of results the cell holds. A cell with 200 results counts for half of its measured gap; a cell with 10 counts for about 5%. Unshrunk, a small cell could move a card by tens of points on a handful of games. Use all available results if a cell has fewer than 200; an empty cell has no estimate.</p>
<p>History of this display: the raw cell win rate until November 12, 2026; the cell adjustment over the latest 50 results from November 12; the latest 200, shrunk, from November 13 (until November 18 it also added one pooled recent-results term to every card). A walk-forward backtest on two replay seasons scored the shrunk estimate better than the unshrunk latest-200 estimate and about level with the price itself; it did not predict results better than the price.</p>
<p>The <b>immediately previous season</b> supplies the starting matrix. Current-season evidence uses valid graded native v11 five-hour locks on strictly earlier slates. Same-season replay, older seasons, pending games and void locks do not enter. New results replace the oldest matching observations once the cell reaches 200. Order is slate date, then game ID for ties.</p>
<p>Early games and games 10+ share calibration evidence; opening games remain separate. Each historical game contributes once, oriented to its model’s selected team. Model and market picks can disagree: a model-picked market underdog belongs in a market-WP-below-50% cell. The other side’s implied estimate is the complement; the two sides are not counted as independent results.</p>
<p>Previous-season replay uses its saved v11 model forecast and DraftKings closing prices. Current native evidence uses saved five-hour model probabilities and prices. These price timings differ, and the available previous-season DraftKings seed contains games 10+ only. The card shows how many retained observations come from each season.</p>
<p>Model bands: 50–60%, 60–70%, 70–80%, 80–100%. Market bands: below 50%, 50–60%, 60–70%, 70–80%, 80–100%. Boundaries enter the higher band; 100% enters the final band.</p>
<p>The current forecast and price define the new game’s cell and can update until tip. This display is separate from live win chance and the frozen pick. It does not change the model, tracked selections, grades or performance records. A predictive or betting advantage has not been established.</p></section>
<section><h2>The model</h2>
<p>The same v11 model predicts a points margin and converts it to a win probability. Inputs include recent shooting, turnovers, rebounding and free-throw rates for and against; home court, back-to-backs and season phase; roster value and the NBA injury report. Last season’s team rating fades out over the first 10 games. Market prices are benchmarks, never model inputs.</p>""" + self.model_note() + """</section>
"""
        body += dfs.guide() + "</div>"
        return self.page("How it works · NBA Composite", "how-it-works.html", body)

    def model_note(self):
        """How it works: the live v10 / v11 model in plain words, and the one
        dated line about earlier picks (CLAUDE.md v10 and v11 amendments; for
        v11, the model-family reset's restart line). Nothing when the v9 files
        are live."""
        tags = [str(t) for t in getattr(self.ui, "ACTIVE_TAGS", [])]
        ver = "_v11" if any(t.endswith("_v11") for t in tags) else \
            "_v10" if any(t.endswith("_v10") for t in tags) else None
        if ver is None:
            return ""
        if ver == "_v11":
            dated = (f"<p class='note'>The current model version’s saved live record began with the {self.restart_txt()} games. "
                     "Picks recorded under earlier versions are kept separately from the v11 record. Historical v11 replays are labeled independently.</p>")
        else:
            first = pd.Series(dtype=str)
            if len(self.native) and "first_model_tag" in self.native:
                new = self.native["first_model_tag"].astype(str).str.endswith(ver)
                first = pd.to_datetime(self.native.loc[new, "first_snapshot_utc"], utc=True, errors="coerce").dropna()
            when = first.min().tz_convert(self.ui.PT) if len(first) else pd.Timestamp(self.today)
            dated = (f"<p class='note'>Model updated {when:%B} {when.day}, {when.year}. "
                     "Earlier tracked picks keep the probabilities of the previous version, recorded before their games.</p>")
        questionable = (" Players listed as questionable, doubtful or probable count by how often players with that status have played at that point before tip."
                        if ver == "_v11" else "")
        return ("<p>Drafted rookies are valued by draft position until they have an NBA record, and the injury-report part is re-estimated before each slate with this season’s completed games."
                + questionable + "</p>" + dated)

    def render(self):
        return {"index.html":self.today_page(),"results.html":self.results_page(),
                "performance.html":self.performance_page(),"how-it-works.html":self.guide_page(),
                # a separate tool (CLAUDE.md, DFS lineup page): no record or forecast
                "dfs.html":dfs.page(self.ui, self.today, self.built, native=self.native, css=CSS),
                # the hybrid shadow record alone (CLAUDE.md, Hybrid test tab)
                "hybrid.html":hybrid_page.page(self.ui, self.built, self.native, css=CSS)}
