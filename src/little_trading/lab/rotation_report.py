"""The interactive HTML report of the rotation grid (`rotation-grid`): one self-contained file, no network, no libraries.

`build(results)` embeds the grid's results as JSON in a page whose script draws the charts as SVG: an overview with the optimal
force-swap finder, an explorer table, heatmaps, scatter plots with the Pareto frontier, trend lines, a side-by-side comparison
of equity curves and metrics, a broker league and the method with its caveats. Standard library and the broker presets only.
"""
from __future__ import annotations

import json

from .. import broker as brokers

BROKER_NOTES = {
    "avanza-start-se": "Avanza Start (Stockholm): 0 courtage for the first 500 orders in 12 months while savings are under 50,000 SEK, then Mini for good. Stated on Avanza's own pages (search excerpts).",
    "avanza-mini-se": "Avanza Mini (Stockholm): 0.25 %, 1 SEK minimum. Stated on Avanza's own pages (search excerpt).",
    "avanza-small-se": "Avanza Small (Stockholm): 0.15 %, 39 SEK minimum. From comparison sites, not Avanza's list.",
    "avanza-medium-se": "Avanza Medium (Stockholm): 0.069 %, 69 SEK minimum. From comparison sites, not Avanza's list.",
    "avanza-fast-se": "Avanza Fast Pris (Stockholm): 99 SEK an order whatever its size. From comparison sites; a poor fit for small orders.",
    "nordnet-mini-se": "Nordnet Mini (Stockholm): assumed equal to Avanza Mini. Assumption.",
    "nordnet-small-se": "Nordnet Small (Stockholm): assumed equal to Avanza Small (0.15 %, 39 SEK minimum). Assumption.",
    "nordnet-medium-se": "Nordnet Medium (Stockholm): assumed equal to Avanza Medium (0.069 %, 69 SEK minimum). Assumption.",
    "avanza-mini": "Avanza Mini on US stocks in an ISK: 0.25 %, 1 USD minimum, plus 0.25 % currency fee each way (the live engine's model; not re-verified).",
    "avanza-small": "Avanza Small on US stocks: 0.15 %, 6 USD minimum, 0.25 % currency fee (the live engine's model; not re-verified).",
    "avanza-medium": "Avanza Medium on US stocks: 0.089 %, 8 USD minimum, 0.25 % currency fee (the live engine's model; not re-verified).",
    "avanza-fast": "Avanza Fast Pris on US stocks: 99 SEK an order plus 0.25 % currency fee. Assumption: the US price was not found.",
    "nordnet-mini": "Nordnet Mini on US stocks: 0.25 %, 9 SEK minimum, 0.25 % currency fee (the live engine's model; not re-verified).",
    "nordnet-small": "Nordnet Small on US stocks: 0.15 %, 49 SEK minimum, 0.25 % currency fee (the live engine's model; not re-verified).",
    "nordnet-medium": "Nordnet Medium on US stocks: 0.089 %, 69 SEK minimum, 0.25 % currency fee (the live engine's model; not re-verified).",
}


def _round(x, nd=5):
    if isinstance(x, float):
        return round(x, nd)
    if isinstance(x, dict):
        return {k: _round(v, nd) for k, v in x.items()}
    if isinstance(x, list):
        return [_round(v, nd) for v in x]
    return x


def build(results: dict) -> str:
    table = []
    for name in results.get("dimensions", {}).get("broker", []):
        try:
            b = brokers.get(name)
        except ValueError:
            continue
        table.append({"name": name, "rate": b.rate, "minimum": b.minimum, "currency": b.minimum_currency, "fx_fee": b.conversion_fee,
                      "note": BROKER_NOTES.get(name, "")})
    payload = json.dumps({**_round(results), "broker_table": table}, separators=(",", ":")).replace("</", "<\\/")
    return TEMPLATE.replace("__DATA__", payload)


TEMPLATE = r"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Rotation strategies: force-swap grid report</title>
<style>
:root{--bg:#0f1419;--panel:#171d25;--panel2:#1e2631;--line:#2b3645;--text:#e6edf3;--mute:#8b9bb0;--acc:#4da3ff;--good:#3fb97f;--bad:#e5534b;--warn:#d9a441}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--text);font:14px/1.45 system-ui,Segoe UI,Roboto,sans-serif}
header{padding:18px 24px 6px}h1{margin:0 0 4px;font-size:22px}h2{margin:0 0 10px;font-size:17px}h3{margin:14px 0 6px;font-size:14px;color:var(--mute);text-transform:uppercase;letter-spacing:.04em}
.sub{color:var(--mute)}.desc{color:var(--mute);font-size:12.5px;margin:0 0 8px;max-width:900px}.desc:before{content:'How to read: ';color:var(--acc)}.banner{margin:10px 24px;padding:10px 14px;border:1px solid var(--warn);border-radius:8px;background:#2a2412;color:#f0d9a0}
nav{display:flex;gap:4px;flex-wrap:wrap;padding:0 24px;border-bottom:1px solid var(--line);position:sticky;top:0;background:var(--bg);z-index:20}
nav button{background:none;border:0;color:var(--mute);padding:10px 14px;cursor:pointer;font-size:14px;border-bottom:2px solid transparent}
nav button.on{color:var(--text);border-bottom-color:var(--acc)}
#filters{margin:12px 24px;padding:10px 14px;background:var(--panel);border:1px solid var(--line);border-radius:8px;display:flex;flex-wrap:wrap;gap:6px 22px;align-items:flex-start}
.fg{display:flex;flex-wrap:wrap;gap:4px;align-items:center}.fg>label{color:var(--mute);margin-right:4px;font-size:12px}
.chip{padding:2px 8px;border:1px solid var(--line);border-radius:12px;cursor:pointer;font-size:12px;background:var(--panel2);color:var(--mute);user-select:none}
.chip.on{background:#173a5e;border-color:var(--acc);color:var(--text)}
main{padding:0 24px 40px}section{display:none}section.on{display:block}
.card{background:var(--panel);border:1px solid var(--line);border-radius:10px;padding:14px;margin:12px 0}
.grid{display:grid;gap:12px}.g2{grid-template-columns:repeat(auto-fit,minmax(420px,1fr))}.g4{grid-template-columns:repeat(auto-fit,minmax(190px,1fr))}
.kpi{background:var(--panel2);border-radius:8px;padding:10px 12px}.kpi b{display:block;font-size:20px}.kpi span{color:var(--mute);font-size:12px}
table{border-collapse:collapse;width:100%;font-size:13px}th,td{padding:5px 8px;border-bottom:1px solid var(--line);text-align:right;white-space:nowrap}
th{position:sticky;top:41px;background:var(--panel);cursor:pointer;color:var(--mute);font-weight:600;z-index:5}th.l,td.l{text-align:left}
tr:hover td{background:#1b2431}tr.sel td{background:#14304d}.pos{color:var(--good)}.neg{color:var(--bad)}.mute{color:var(--mute)}
select,input[type=number],input[type=text]{background:var(--panel2);color:var(--text);border:1px solid var(--line);border-radius:6px;padding:4px 6px}
button.b{background:var(--panel2);color:var(--text);border:1px solid var(--line);border-radius:6px;padding:4px 10px;cursor:pointer}button.b:hover{border-color:var(--acc)}
.ctl{display:flex;flex-wrap:wrap;gap:8px 16px;align-items:center;margin-bottom:8px}.ctl label{color:var(--mute);font-size:12px}
svg text{fill:var(--mute);font-size:11px}svg .ax{stroke:var(--line)}svg .gl{stroke:#222c39}
#tip{position:fixed;pointer-events:none;background:#0b0f14;border:1px solid var(--acc);border-radius:6px;padding:6px 9px;font-size:12px;z-index:100;display:none;max-width:340px}
#drawer{position:fixed;right:0;top:0;bottom:0;width:min(560px,96vw);background:var(--panel);border-left:1px solid var(--line);z-index:50;overflow:auto;padding:16px;transform:translateX(100%);transition:transform .2s}
#drawer.on{transform:none}.x{float:right;cursor:pointer;color:var(--mute);font-size:20px}
.legend{display:flex;flex-wrap:wrap;gap:4px 14px;font-size:12px;margin:6px 0}.legend i{display:inline-block;width:10px;height:10px;border-radius:2px;margin-right:4px}
.tag{display:inline-block;padding:0 6px;border-radius:4px;font-size:11px;background:#33280f;color:#e6c46e;margin-left:4px}.small{font-size:12px}
details{margin:6px 0}summary{cursor:pointer;color:var(--acc)}ul{margin:4px 0 4px 18px;padding:0}
</style></head><body>
<header><h1>Rotation strategies: force-swap grid</h1>
<div class="sub" id="subtitle"></div></header>
<div class="banner"><b>Read this first.</b> The scores come from models the engine trained on data up to 2026-11-25, which includes the whole replay, and the companies are today's survivors. Every return here is optimistic and the ranking between variants is more trustworthy than any absolute number. With thousands of variants the best one is partly luck: compare regions of the grid, not single cells. Broker fees marked "assumption" were not read from the broker's own price list.</div>
<nav id="tabs"></nav>
<div id="filters"></div>
<main>
<section id="t-overview"></section><section id="t-explorer"></section><section id="t-heat"></section>
<section id="t-scatter"></section><section id="t-trend"></section><section id="t-compare"></section>
<section id="t-brokers"></section><section id="t-method"></section>
</main>
<div id="tip"></div><div id="drawer"></div>
<script id="data" type="application/json">__DATA__</script>
<script>
"use strict";
const D = JSON.parse(document.getElementById('data').textContent);
const V = D.variants;
const $ = (s, r) => (r || document).querySelector(s);
const el = (tag, attrs, kids) => { const e = document.createElement(tag); for (const k in (attrs || {})) { if (k === 'text') e.textContent = attrs[k]; else if (k === 'html') e.innerHTML = attrs[k]; else if (k.startsWith('on')) e[k] = attrs[k]; else e.setAttribute(k, attrs[k]); } (kids || []).forEach(c => e.appendChild(c)); return e; };
const NS_SVG = 'http://www.w3.org/2000/svg';
const sv = (tag, attrs, parent) => { const e = document.createElementNS(NS_SVG, tag); for (const k in (attrs || {})) { if (k === 'text') e.textContent = attrs[k]; else e.setAttribute(k, attrs[k]); } if (parent) parent.appendChild(e); return e; };
const sum = a => a.reduce((x, y) => x + y, 0);
const mean = a => a.length ? sum(a) / a.length : NaN;
const median = a => { if (!a.length) return NaN; const s = [...a].sort((x, y) => x - y), m = s.length >> 1; return s.length % 2 ? s[m] : (s[m - 1] + s[m]) / 2; };
const quant = (a, q) => { const s = [...a].sort((x, y) => x - y); return s.length ? s[Math.min(s.length - 1, Math.floor(q * s.length))] : NaN; };

// ---- metrics and dimensions -------------------------------------------------------------------------------------
const spyRet = u => D.benchmarks[u]['SPY (SEK)'].metrics.return, ewRet = u => D.benchmarks[u]['Equal weight of the universe'].metrics.return;
V.forEach(v => { const m = v.metrics; m.alpha = m.return - ewRet(v.universe); m.alpha_spy = m.return - spyRet(v.universe); m.profit = m.final - v.cash; m.profit_per_fee = m.fees > 0 ? m.profit / m.fees : null; m.mode = v.adaptive ? 'adaptive' : 'fixed'; v.within = v.period <= D.max_p_recommended; });
const MET = [
 {k:'final', l:'Final value (SEK)', f:'sek', d:1, t:'Cash left after selling every holding at the last close, fees paid: starting cash + sell - buy - fees.'},
 {k:'return', l:'Profit (%)', f:'pct', d:1, t:'(sum of sells - sum of buys - sum of fees) / starting cash, with everything sold at the end. Fees are inside.'},
 {k:'profit_after_tax', l:'Profit after tax (%)', f:'pct', d:1, t:'Profit less 30 % tax on a positive profit, over the starting cash. A loss pays no tax.'},
 {k:'first_year', l:'First-year return', f:'pct', d:1, t:'Return of the first year of the replay (the first fifth of it), after every fee.'},
 {k:'avg_year', l:'Average yearly return', f:'pct', d:1, t:'Mean of the five replay-year returns (each year measured from the equity at its start), after every fee.'},
 {k:'last_year', l:'Last-year return', f:'pct', d:1, t:'Return of the last year of the replay, after every fee.'},
 {k:'cagr', l:'CAGR', f:'pct', d:1, t:'Compound annual growth rate, after every fee.'},
 {k:'alpha', l:'Profit vs the market', f:'pct', d:1, t:'Profit minus what buying and holding the whole market of this universe (equal weight, no fees) made. The Stockholm market is compared with the Stockholm companies, the US one with the US companies.'},
 {k:'alpha_spy', l:'Profit vs SPY (SEK)', f:'pct', d:1, t:'Profit minus SPY converted to SEK, bought on day one, no fees.'},
 {k:'sharpe', l:'Sharpe', f:'num', d:1, t:'Mean daily return over its standard deviation, annualised (risk-free rate 0).'},
 {k:'sortino', l:'Sortino', f:'num', d:1, t:'Like Sharpe but only down days count as risk.'},
 {k:'calmar', l:'Calmar', f:'num', d:1, t:'CAGR over the worst fall from a peak.'},
 {k:'mdd', l:'Max drawdown', f:'pct', d:1, t:'Worst fall from a high (closer to 0 is better).'},
 {k:'vol', l:'Volatility', f:'pct', d:-1, t:'Annualised standard deviation of daily returns.'},
 {k:'under_days', l:'Longest time under water (sessions)', f:'int', d:-1, t:'Longest run of sessions below the previous equity peak.'},
 {k:'worst_year', l:'Worst year', f:'pct', d:1, t:'Return of the worst of the five replay years.'},
 {k:'best_year', l:'Best year', f:'pct', d:1, t:'Return of the best of the five replay years.'},
 {k:'worst_day', l:'Worst day', f:'pct', d:1, t:'Largest one-day fall.'},
 {k:'fees', l:'Fees paid (SEK)', f:'sek', d:-1, t:'Courtage and currency fees over the whole replay.'},
 {k:'fees_pct', l:'Fee drag (% of account a year)', f:'pct', d:-1, t:'Fees paid per year as a share of the average account value, so a large and a small account compare fairly. Every return in this report is already net of fees.'},
 {k:'fee_share', l:'Share of gross profit eaten by fees', f:'pct', d:-1, t:'Fees over the profit before fees. Over 100 % would mean fees turned a gain into a loss; empty when there was no gross profit.'},
 {k:'avg_equity', l:'Average account value (SEK)', f:'sek', d:0, t:'Mean daily value of the account, the base of the fee drag.'},
 {k:'profit_per_fee', l:'Profit per SEK of fees', f:'num', d:1, t:'Net profit (SEK) divided by fees paid.'},
 {k:'orders', l:'Orders (fills)', f:'int', d:-1, t:'Every buy and sell.'},
 {k:'swaps', l:'Swaps made', f:'int', d:0, t:'Sell-one-buy-one events carried out.'},
 {k:'skipped', l:'Swaps skipped', f:'int', d:-1, t:'Events where nothing affordable could be bought, so nothing was sold.'},
 {k:'adapted', l:'Plans adapted', f:'int', d:-1, t:'Times a company that the budget could not buy was replaced by the next candidate.'},
 {k:'swap_win', l:'Swaps won', f:'pct', d:1, t:'Share of swaps where the bought company beat the sold one over the next P days.'},
 {k:'avg_held', l:'Average companies held', f:'num', d:0, t:'Mean number of holdings over the replay.'},
 {k:'avg_cash', l:'Average cash share', f:'pct', d:-1, t:'Mean share of the equity left as cash (the 10 % reserve and what could not buy a whole share).'},
];
const MK = Object.fromEntries(MET.map(m => [m.k, m]));
const DIM = {
 universe:{l:'Market', g:v => v.universe === 'us' ? 'US' : 'Stockholm'},
 signal:{l:'Signal', g:v => v.signal === 'news' ? 'Price + news' : 'Price only'},
 broker:{l:'Broker', g:v => v.broker}, cash:{l:'Starting cash', g:v => v.cash},
 period:{l:'P (days between swaps)', g:v => v.period}, n:{l:'N (companies)', g:v => v.n},
 mode:{l:'N mode', g:v => v.adaptive ? 'adaptive' : 'fixed'}, band:{l:'P region', g:v => v.within ? 'P ≤ ' + D.max_p_recommended : 'P > ' + D.max_p_recommended + ' (benchmark)'},
};
const dimVals = k => { const s = [...new Set(V.map(DIM[k].g))]; return s.sort((a, b) => (typeof a === 'number' && typeof b === 'number') ? a - b : (/^A\d/.test(String(a)) - /^A\d/.test(String(b))) || String(a).localeCompare(String(b), undefined, {numeric: true})); };
const val = (v, k) => k in MK ? v.metrics[k] : DIM[k].g(v);
const fmt = (x, f) => { if (x === null || x === undefined || Number.isNaN(x)) return '–'; if (f === 'pct') return (x * 100).toFixed(1) + '%'; if (f === 'sek') return Math.round(x).toLocaleString('en-US'); if (f === 'int') return Math.round(x).toLocaleString('en-US'); return x.toFixed(2); };
const fm = (k, x) => fmt(x, MK[k].f);
const cls = (k, x) => (MK[k].f === 'pct' && k !== 'vol' && k !== 'fees_pct' && k !== 'avg_cash' && k !== 'swap_win') ? (x > 0 ? 'pos' : x < 0 ? 'neg' : '') : '';
const COLORS = ['#4da3ff','#3fb97f','#e5934b','#c678dd','#e5534b','#56d4dd','#d9c441','#f08fb8','#9ccc65','#8d9cff','#ff7f50','#26a69a'];
const tip = $('#tip');
const showTip = (e, html) => { tip.innerHTML = html; tip.style.display = 'block'; const w = tip.offsetWidth, h = tip.offsetHeight; tip.style.left = Math.min(innerWidth - w - 8, e.clientX + 14) + 'px'; tip.style.top = Math.min(innerHeight - h - 8, e.clientY + 14) + 'px'; };
const hideTip = () => tip.style.display = 'none';
const vlabel = v => `${DIM.universe.g(v)} · ${v.broker} · ${Math.round(v.cash / 1000)}k · P${v.period} · N${v.n}${v.signal === 'news' ? ' · +news' : ''}`;

// ---- state ------------------------------------------------------------------------------------------------------
const F = {universe: new Set([D.dimensions.universe.includes('us') ? 'US' : 'Stockholm']), signal: new Set(['Price only']), broker: new Set(), cash: new Set(), period: new Set(), n: new Set()};   // empty = all, except the market: exactly one, the two markets are never mixed
const market = () => [...F.universe][0];
let SEL = [];                   // compared variant ids
const byId = Object.fromEntries(V.map(v => [v.id, v]));
const filt = () => V.filter(v => Object.keys(F).every(k => !F[k].size || F[k].has(DIM[k].g(v))));
const redraw = {};              // tab name -> function
let TAB = 'overview';
function toggleSel(id) { const i = SEL.indexOf(id); if (i >= 0) SEL.splice(i, 1); else SEL.push(id); if (SEL.length > 12) SEL.shift(); renderSelBadge(); if (TAB === 'compare') redraw.compare(); else if (redraw[TAB]) redraw[TAB](true); }

// ---- chart helpers ----------------------------------------------------------------------------------------------
function niceTicks(lo, hi, n) { if (!(hi > lo)) { hi = lo + 1; } const span = hi - lo, raw = span / n, p = Math.pow(10, Math.floor(Math.log10(raw))), f = raw / p, step = (f < 1.5 ? 1 : f < 3 ? 2 : f < 7 ? 5 : 10) * p; const out = []; for (let x = Math.ceil(lo / step) * step; x <= hi + step * 1e-9; x += step) out.push(+x.toPrecision(12)); return out; }
const desc = (t) => el('div', {class: 'desc', text: t});
function chart(host, w, h, m) { host.innerHTML = ''; const s = sv('svg', {width: w, height: h, viewBox: `0 0 ${w} ${h}`}, host); return {s, w, h, m, iw: w - m.l - m.r, ih: h - m.t - m.b}; }
function axes(c, xs, ys, o) {
  o = o || {}; const g = sv('g', {}, c.s);
  (o.yticks || niceTicks(ys.d0, ys.d1, 6)).forEach(t => { const y = ys(t); if (y < c.m.t - 1 || y > c.m.t + c.ih + 1) return; sv('line', {x1: c.m.l, x2: c.m.l + c.iw, y1: y, y2: y, class: 'gl'}, g); sv('text', {x: c.m.l - 6, y: y + 4, 'text-anchor': 'end', text: o.yfmt ? o.yfmt(t) : t}, g); });
  (o.xticks || niceTicks(xs.d0, xs.d1, 8)).forEach(t => { const x = xs(t); sv('line', {x1: x, x2: x, y1: c.m.t, y2: c.m.t + c.ih, class: 'gl'}, g); sv('text', {x, y: c.m.t + c.ih + 15, 'text-anchor': 'middle', text: o.xfmt ? o.xfmt(t) : t}, g); });
  sv('line', {x1: c.m.l, x2: c.m.l + c.iw, y1: c.m.t + c.ih, y2: c.m.t + c.ih, class: 'ax'}, g); sv('line', {x1: c.m.l, x2: c.m.l, y1: c.m.t, y2: c.m.t + c.ih, class: 'ax'}, g);
  if (o.xl) sv('text', {x: c.m.l + c.iw / 2, y: c.h - 4, 'text-anchor': 'middle', text: o.xl}, g);
  if (o.yl) { const t = sv('text', {x: 12, y: c.m.t + c.ih / 2, 'text-anchor': 'middle', transform: `rotate(-90 12 ${c.m.t + c.ih / 2})`, text: o.yl}, g); }
}
const lin = (d0, d1, r0, r1) => { const f = x => r0 + (x - d0) / ((d1 - d0) || 1) * (r1 - r0); f.d0 = d0; f.d1 = d1; return f; };
const width = host => Math.max(360, host.clientWidth || 800);
const sel = (id, opts, cur, on) => { const s = el('select', {id}); opts.forEach(([v, l]) => { const o = el('option', {value: v, text: l}); if (String(v) === String(cur)) o.selected = true; s.appendChild(o); }); s.onchange = () => on(s.value); return s; };
const lab = (t, node) => el('label', {text: t + ' '}, [node]);
const metOpts = () => MET.map(m => [m.k, m.l]);
const dimOpts = (none) => [...(none ? [['none', 'none']] : []), ...Object.entries(DIM).filter(([k]) => k !== 'universe' && k !== 'signal').map(([k, d]) => [k, d.l])];

// ---- filters ----------------------------------------------------------------------------------------------------
function renderFilters() {
  const box = $('#filters'); box.innerHTML = '';
  Object.keys(F).forEach(k => { const g = el('div', {class: 'fg'}, [el('label', {text: DIM[k].l})]); const vals = k === 'broker' ? dimVals(k).filter(b => V.some(v => v.broker === b && DIM.universe.g(v) === market())) : k === 'signal' ? dimVals(k).filter(x => V.some(v => DIM.signal.g(v) === x && DIM.universe.g(v) === market())) : dimVals(k); vals.forEach(x => { const c = el('span', {class: 'chip' + (F[k].has(x) ? ' on' : ''), text: k === 'cash' ? (x / 1000) + 'k' : x}); c.onclick = () => { if (k === 'universe') { if (F.universe.has(x)) return; F.universe = new Set([x]); F.broker.clear(); F.signal = new Set(['Price only']); SEL = []; renderSelBadge(); } else if (k === 'signal') { if (F.signal.has(x)) return; F.signal = new Set([x]); SEL = []; renderSelBadge(); } else { F[k].has(x) ? F[k].delete(x) : F[k].add(x); } renderFilters(); redrawAll(); }; g.appendChild(c); }); box.appendChild(g); });
  const r = el('div', {class: 'fg'}); r.appendChild(el('button', {class: 'b', text: 'Clear filters', onclick: () => { Object.entries(F).forEach(([k, s]) => { if (k !== 'universe' && k !== 'signal') s.clear(); }); renderFilters(); redrawAll(); }}));
  r.appendChild(el('button', {class: 'b', text: 'Only P ≤ ' + D.max_p_recommended, onclick: () => { F.period.clear(); dimVals('period').filter(p => p <= D.max_p_recommended).forEach(p => F.period.add(p)); renderFilters(); redrawAll(); }}));
  r.appendChild(el('span', {class: 'mute small', id: 'fcount'})); box.appendChild(r); $('#fcount').textContent = filt().length.toLocaleString() + ' of ' + V.length.toLocaleString() + ' variants';
}
function renderSelBadge() { const b = $('#selbadge'); if (b) b.textContent = 'Compare (' + SEL.length + ')'; }
function redrawAll() { if (redraw[TAB]) redraw[TAB](); $('#fcount').textContent = filt().length.toLocaleString() + ' of ' + V.length.toLocaleString() + ' variants'; }

// ---- variant drawer ---------------------------------------------------------------------------------------------
function openDetail(id) {
  const v = byId[id], m = v.metrics, d = $('#drawer'); d.innerHTML = ''; d.classList.add('on');
  d.appendChild(el('span', {class: 'x', text: '×', onclick: () => d.classList.remove('on')}));
  d.appendChild(el('h2', {text: vlabel(v)}));
  d.appendChild(el('div', {class: 'sub', text: `Broker ${v.broker} · ${v.adaptive ? 'adaptive N (' + v.slice + ' SEK per company, at most 10)' : v.n + ' companies'} · swap one company every ${v.period} days${v.within ? '' : ' (benchmark: beyond the ' + D.max_p_recommended + '-day limit)'}`}));
  const b = el('div', {class: 'ctl'}); b.appendChild(el('button', {class: 'b', text: SEL.includes(id) ? 'Remove from comparison' : 'Add to comparison', onclick: () => { toggleSel(id); openDetail(id); }})); b.appendChild(el('button', {class: 'b', text: 'Show siblings in the explorer', onclick: () => { F.broker = new Set([v.broker]); F.cash = new Set([v.cash]); F.period.clear(); F.n.clear(); renderFilters(); d.classList.remove('on'); showTab('explorer'); }})); d.appendChild(b);
  const host = el('div'); d.appendChild(host); d.appendChild(desc('Equity curve: what 1 SEK put in on day one is worth at each month end, after all fees, against SPY (dashed) and the equal-weight universe (dotted). Above 1 is a gain.')); curveChart(host, [id], {h: 220, log: false, mode: 'growth', bench: true, compact: true});
  const rows = MET.map(x => `<tr><td class="l" title="${x.t}">${x.l}</td><td class="${cls(x.k, m[x.k])}">${fm(x.k, m[x.k])}</td><td class="mute small l">${x.t}</td></tr>`).join('');
  d.appendChild(el('table', {html: '<tbody>' + rows + `<tr><td class="l">Start class ended (Avanza Start)</td><td>${m.mini ? 'yes' : 'no'}</td><td></td></tr></tbody>`}));
  d.appendChild(el('h3', {text: 'Return in each year of the replay'})); d.appendChild(desc('One bar per year of the replay (year 1 is the first 12 months). Each bar is the gain or loss over that year, after fees.')); const yh = el('div'); d.appendChild(yh); yearBars(yh, [id], 180);
}

// ---- equity curves ----------------------------------------------------------------------------------------------
function curveChart(host, ids, o) {
  const w = width(host), c = chart(host, w, o.h || 340, {l: 54, r: 12, t: 10, b: 28}), days = D.days.map(d => new Date(d).getTime());
  const series = ids.map((id, i) => ({name: vlabel(byId[id]), id, vals: byId[id].curve, color: COLORS[i % COLORS.length]}));
  if (o.bench) { const u = byId[ids[0]].universe; Object.entries(D.benchmarks[u]).forEach(([n, b], i) => series.push({name: n, vals: b.curve, color: i ? '#8b9bb0' : '#d9d9d9', dash: i ? '2 3' : '5 3'})); }
  const tr = v => o.mode === 'return' ? v - 1 : v;
  let ser = series.map(s => ({...s, y: o.mode === 'dd' ? ddOf(s.vals) : s.vals.map(tr)}));
  const all = ser.flatMap(s => s.y); let lo = Math.min(...all), hi = Math.max(...all);
  const lg = o.log && o.mode === 'growth';
  const ys = lg ? lin(Math.log(Math.max(lo, 0.05)), Math.log(hi), c.m.t + c.ih, c.m.t) : lin(lo, hi, c.m.t + c.ih, c.m.t);
  const yv = lg ? (x => ys(Math.log(Math.max(x, 0.05)))) : ys; yv.d0 = lg ? Math.max(lo, 0.05) : lo; yv.d1 = hi;
  const xs = lin(days[0], days[days.length - 1], c.m.l, c.m.l + c.iw); xs.d0 = days[0]; xs.d1 = days[days.length - 1];
  const yt = lg ? niceTicks(Math.max(lo, 0.05), hi, 6).filter(t => t > 0) : undefined;
  const yrs = []; for (let y = new Date(days[0]).getFullYear() + 1; y <= new Date(days[days.length - 1]).getFullYear(); y++) yrs.push(new Date(y + '-01-01').getTime());
  axes(c, xs, yv, {xticks: yrs, xfmt: t => new Date(t).getFullYear(), yfmt: t => o.mode === 'growth' ? t.toFixed(1) + '×' : (t * 100).toFixed(0) + '%', yticks: yt});
  if (o.mode === 'growth') sv('line', {x1: c.m.l, x2: c.m.l + c.iw, y1: yv(1), y2: yv(1), stroke: '#555', 'stroke-dasharray': '3 3'}, c.s);
  ser.forEach(s => { sv('path', {d: s.y.map((v, i) => (i ? 'L' : 'M') + xs(days[i]).toFixed(1) + ' ' + yv(v).toFixed(1)).join(''), fill: 'none', stroke: s.color, 'stroke-width': s.dash ? 1.3 : 2, 'stroke-dasharray': s.dash || ''}, c.s); });
  const cur = sv('line', {y1: c.m.t, y2: c.m.t + c.ih, stroke: '#888', opacity: 0}, c.s), ov = sv('rect', {x: c.m.l, y: c.m.t, width: c.iw, height: c.ih, fill: 'transparent'}, c.s);
  ov.onmousemove = e => { const r = c.s.getBoundingClientRect(), px = e.clientX - r.left; let i = Math.round((px - c.m.l) / c.iw * (days.length - 1)); i = Math.max(0, Math.min(days.length - 1, i)); cur.setAttribute('x1', xs(days[i])); cur.setAttribute('x2', xs(days[i])); cur.setAttribute('opacity', 1); showTip(e, `<b>${D.days[i]}</b><br>` + ser.map(s => `<span style="color:${s.color}">■</span> ${s.name}: ${o.mode === 'growth' ? s.y[i].toFixed(2) + '×' : (s.y[i] * 100).toFixed(1) + '%'}`).join('<br>')); };
  ov.onmouseleave = () => { cur.setAttribute('opacity', 0); hideTip(); };
  if (!o.compact) { const lg2 = el('div', {class: 'legend'}); ser.forEach(s => lg2.appendChild(el('span', {html: `<i style="background:${s.color}"></i>${s.name}`}))); host.appendChild(lg2); }
}
function ddOf(vals) { let p = 0; return vals.map(v => { p = Math.max(p, v); return v / p - 1; }); }
function yearBars(host, ids, h) {
  const years = [...Array(Math.max(...ids.map(i => byId[i].metrics.year_blocks.length))).keys()].map(k => 'Year ' + (k + 1)), w = width(host), c = chart(host, w, h, {l: 46, r: 10, t: 8, b: 24});
  const all = ids.flatMap(i => years.map((y, yi) => byId[i].metrics.year_blocks[yi] || 0)), lo = Math.min(0, ...all), hi = Math.max(0.01, ...all), ys = lin(lo, hi, c.m.t + c.ih, c.m.t); ys.d0 = lo; ys.d1 = hi;
  axes(c, lin(0, 1, c.m.l, c.m.l + c.iw), ys, {xticks: [], yfmt: t => (t * 100).toFixed(0) + '%'});
  const gw = c.iw / years.length, bw = Math.min(26, (gw - 8) / ids.length);
  years.forEach((y, yi) => { sv('text', {x: c.m.l + gw * (yi + .5), y: c.h - 6, 'text-anchor': 'middle', text: y}, c.s); ids.forEach((id, k) => { const v = byId[id].metrics.year_blocks[yi] || 0, x = c.m.l + gw * yi + (gw - bw * ids.length) / 2 + bw * k; const r = sv('rect', {x, width: bw - 2, y: Math.min(ys(0), ys(v)), height: Math.abs(ys(v) - ys(0)), fill: COLORS[k % COLORS.length]}, c.s); r.onmousemove = e => showTip(e, `${vlabel(byId[id])}<br>${y}: ${(v * 100).toFixed(1)}%`); r.onmouseleave = hideTip; }); });
}

// ---- tab: overview ----------------------------------------------------------------------------------------------
const OBJ = [['sharpe', 'Sharpe'], ['calmar', 'Calmar'], ['sortino', 'Sortino'], ['cagr', 'CAGR'], ['return', 'Profit (%)'], ['profit_after_tax', 'Profit after tax (%)'], ['alpha', 'Profit vs the market'], ['mdd', 'Max drawdown (least bad)'], ['final', 'Final value']];
let OV = {obj: 'sharpe', pmax: D.max_p_recommended, agg: 'mean', top: 15};
function configs(data) {
  const g = new Map(); data.forEach(v => { const k = [v.universe, v.broker, v.n, v.period].join('|'); if (!g.has(k)) g.set(k, []); g.get(k).push(v); });
  return [...g.entries()].map(([k, vs]) => ({key: k, vs, universe: vs[0].universe, broker: vs[0].broker, n: vs[0].n, period: vs[0].period, adaptive: vs[0].adaptive}));
}
function aggr(vs, k, how) { const xs = vs.map(v => v.metrics[k]).filter(x => x !== null && !Number.isNaN(x)); return how === 'min' ? Math.min(...xs) : how === 'median' ? median(xs) : mean(xs); }
function renderOverview() {
  const root = $('#t-overview'); root.innerHTML = '';
  const all = filt(), within = all.filter(v => v.period <= OV.pmax);
  const kp = el('div', {class: 'grid g4'});
  const kpi = (b, s) => el('div', {class: 'kpi'}, [el('b', {text: b}), el('span', {text: s})]);
  kp.appendChild(kpi(filt().length.toLocaleString() + ' / ' + V.length.toLocaleString(), 'variants in this view / simulated in all (' + D.universes[market() === 'US' ? 'us' : 'se'].companies + ' ' + market() + ' companies)'));
  kp.appendChild(kpi(D.window[0] + ' → ' + D.window[1], 'replay window (5 years)'));
  const mu = market() === 'US' ? 'us' : 'se', bm = D.benchmarks[mu]; kp.appendChild(kpi(market(), 'market shown (switch it in the filter bar; the markets are never mixed)')); kp.appendChild(kpi(fmt(bm['SPY (SEK)'].metrics.return, 'pct') + ' / ' + fmt(bm['Equal weight of the universe'].metrics.return, 'pct'), 'SPY in SEK / equal-weight ' + market() + ' universe, total return'));
  root.appendChild(kp);
  const card = el('div', {class: 'card'}); root.appendChild(card);
  card.appendChild(el('h2', {text: 'Optimal force-swap strategy finder'}));
  card.appendChild(el('div', {class: 'sub small', text: 'A strategy is a (universe, broker, N, P) configuration; its score is aggregated over the starting-cash levels selected in the filters, so one lucky cash level cannot win. P above the limit is shown only as a benchmark.'}));
  const ctl = el('div', {class: 'ctl'}); card.appendChild(ctl);
  ctl.appendChild(lab('Objective', sel('ob', OBJ, OV.obj, v => { OV.obj = v; renderOverview(); })));
  ctl.appendChild(lab('Aggregate over cash levels', sel('ag', [['mean', 'mean'], ['median', 'median'], ['min', 'worst case']], OV.agg, v => { OV.agg = v; renderOverview(); })));
  ctl.appendChild(lab('P limit (days)', sel('pm', [100, 60, 45, 30, 400].map(x => [x, x]), OV.pmax, v => { OV.pmax = +v; renderOverview(); })));
  const cf = configs(within).map(c => ({...c, score: aggr(c.vs, OV.obj, OV.agg), ret: aggr(c.vs, 'return', 'mean'), tax: aggr(c.vs, 'profit_after_tax', 'mean'), dd: aggr(c.vs, 'mdd', 'mean'), fees: aggr(c.vs, 'fees_pct', 'mean'), worst: aggr(c.vs, 'return', 'min'), sharpe: aggr(c.vs, 'sharpe', 'mean')})).filter(c => Number.isFinite(c.score)).sort((a, b) => b.score - a.score);
  const tbl = (rows, title) => { const t = el('table'); t.innerHTML = `<thead><tr><th class="l">#</th><th class="l">Universe</th><th class="l">Broker</th><th>N</th><th>P</th><th>${OV.obj} (${OV.agg})</th><th>Mean profit</th><th>Mean profit after tax</th><th>Worst-cash profit</th><th>Mean max DD</th><th>Mean fee drag</th><th>Mean Sharpe</th><th>cash levels</th></tr></thead>`; const tb = el('tbody'); rows.forEach((c, i) => { const tr = el('tr', {html: `<td class="l">${i + 1}</td><td class="l">${c.universe === 'us' ? 'US' : 'Stockholm'}</td><td class="l">${c.broker}</td><td>${c.n}</td><td>${c.period}</td><td><b>${fm(OV.obj, c.score)}</b></td><td class="${cls('return', c.ret)}">${fmt(c.ret, 'pct')}</td><td class="${cls('return', c.tax)}">${fmt(c.tax, 'pct')}</td><td class="${cls('return', c.worst)}">${fmt(c.worst, 'pct')}</td><td>${fmt(c.dd, 'pct')}</td><td>${fmt(c.fees, 'pct')}</td><td>${fmt(c.sharpe, 'num')}</td><td>${c.vs.length}</td>`}); tr.style.cursor = 'pointer'; tr.onclick = () => { SEL = c.vs.slice().sort((a, b) => a.cash - b.cash).map(v => v.id).slice(0, 12); renderSelBadge(); showTab('compare'); }; tb.appendChild(tr); }); t.appendChild(tb); return t; };
  card.appendChild(desc('The ranking: each row is one setup (market, broker, N, P) averaged over the starting-cash levels you filtered, ordered by the chosen objective. The first row is the optimal force-swap strategy under that objective, within the P limit.')); card.appendChild(el('h3', {text: 'Top ' + OV.top + ' configurations (click a row to compare its cash levels)'})); card.appendChild(tbl(cf.slice(0, OV.top)));
  const per = el('div', {class: 'grid g2'}); card.appendChild(el('h3', {text: 'Best configuration per universe and per broker'})); card.appendChild(per);
  const best = (pred, title) => { const x = cf.filter(pred)[0]; return x ? [title, x] : null; };
  const rows = [];
  rows.push(best(c => true, market() + ' best'));
  D.dimensions.broker.filter(b => cf.some(c => c.broker === b)).forEach(b => rows.push(best(c => c.broker === b, b)));
  const bt = el('table'); bt.innerHTML = '<thead><tr><th class="l">Scope</th><th>N</th><th>P</th><th>' + OV.obj + '</th><th>Mean profit</th><th>Mean fee drag</th></tr></thead>'; const bb = el('tbody'); rows.filter(Boolean).forEach(([t, c]) => bb.appendChild(el('tr', {html: `<td class="l">${t}</td><td>${c.n}</td><td>${c.period}</td><td>${fm(OV.obj, c.score)}</td><td class="${cls('return', c.ret)}">${fmt(c.ret, 'pct')}</td><td>${fmt(c.fees, 'pct')}</td>`}))); bt.appendChild(bb); card.appendChild(bt);
  const beyond = configs(all.filter(v => v.period > OV.pmax)).map(c => ({...c, score: aggr(c.vs, OV.obj, OV.agg)})).filter(c => Number.isFinite(c.score)).sort((a, b) => b.score - a.score)[0];
  if (cf[0] && beyond) card.appendChild(el('p', {class: 'small', html: `<b>What the P limit costs or saves:</b> the best configuration up to ${OV.pmax} days scores ${fm(OV.obj, cf[0].score)} (${cf[0].universe}, ${cf[0].broker}, N${cf[0].n}, P${cf[0].period}); the best beyond the limit (benchmark) scores ${fm(OV.obj, beyond.score)} (${beyond.universe}, ${beyond.broker}, N${beyond.n}, P${beyond.period}).`}));
  const grid = el('div', {class: 'grid g2'}); root.appendChild(grid);
  const c1 = el('div', {class: 'card'}, [el('h2', {text: 'Which factor matters most?'}), desc('Each bar is how much of the differences in the chosen metric comes from one setting (broker, starting cash, P, N, fixed or adaptive). A long bar means that setting is worth tuning first.'), el('div', {class: 'sub small', text: 'Share of the variance of the chosen metric explained by each setting (eta squared on the filtered variants). It shows where to refine first, not why.'})]); const fh = el('div'); c1.appendChild(fh);
  const mctl = el('div', {class: 'ctl'}); mctl.appendChild(lab('Metric', sel('fm', metOpts(), OV.fmet || 'sharpe', v => { OV.fmet = v; renderOverview(); }))); c1.insertBefore(mctl, fh); grid.appendChild(c1);
  const c2 = el('div', {class: 'card'}, [el('h2', {text: 'Best Sharpe by P, per broker'}), desc('For each swap period P (days between swaps), the best risk-adjusted result (Sharpe, higher is better) a broker reached. It shows which P suits which broker; the grey zone is the over-100-day benchmark.'), el('div', {class: 'sub small', text: 'Highest value over all other settings. Grey area: beyond the ' + D.max_p_recommended + '-day limit, a benchmark.'})]); const th = el('div'); c2.appendChild(th); grid.appendChild(c2);
  requestAnimationFrame(() => { factorBars(fh, all, OV.fmet || 'sharpe'); trendChart(th, all, {x: 'period', y: 'sharpe', series: 'broker', agg: 'max', band: false, h: 300}); });
}
function eta2(data, dim, k) { const ys = data.map(v => val(v, k)).filter(Number.isFinite), mu = mean(ys), tot = sum(ys.map(y => (y - mu) ** 2)) || 1; const g = new Map(); data.forEach(v => { const y = val(v, k); if (!Number.isFinite(y)) return; const key = DIM[dim].g(v); if (!g.has(key)) g.set(key, []); g.get(key).push(y); }); return sum([...g.values()].map(a => a.length * (mean(a) - mu) ** 2)) / tot; }
function factorBars(host, data, k) {
  const dims = ['broker', 'cash', 'period', 'n', 'mode'], vals = dims.map(d => [d, eta2(data, d, k)]).sort((a, b) => b[1] - a[1]), w = width(host), c = chart(host, w, 220, {l: 150, r: 50, t: 6, b: 18}), mx = Math.max(0.01, vals[0][1]);
  vals.forEach(([d, e], i) => { const y = c.m.t + i * 32 + 4, bw = e / mx * c.iw * .9; sv('text', {x: c.m.l - 6, y: y + 15, 'text-anchor': 'end', text: DIM[d].l}, c.s); const r = sv('rect', {x: c.m.l, y, width: Math.max(1, bw), height: 22, fill: COLORS[i % COLORS.length], rx: 3}, c.s); sv('text', {x: c.m.l + bw + 4, y: y + 15, text: (e * 100).toFixed(1) + '%'}, c.s); r.onmousemove = ev => showTip(ev, `${DIM[d].l}: explains ${(e * 100).toFixed(1)}% of the variance of ${MK[k].l}`); r.onmouseleave = hideTip; });
}

// ---- tab: explorer ----------------------------------------------------------------------------------------------
let EX = {sort: 'sharpe', dir: -1, page: 0, size: 50, cols: ['return', 'profit_after_tax', 'first_year', 'avg_year', 'last_year', 'fees_pct', 'mdd', 'sharpe', 'calmar', 'fees', 'orders', 'swaps'], q: ''};
function renderExplorer() {
  const root = $('#t-explorer'); root.innerHTML = '';
  const card = el('div', {class: 'card'}); root.appendChild(card); card.appendChild(el('h2', {text: 'All variants'}));
  const ctl = el('div', {class: 'ctl'}); card.appendChild(ctl);
  const q = el('input', {type: 'text', placeholder: 'search, e.g. avanza P30 N6', value: EX.q}); q.oninput = () => { EX.q = q.value; EX.page = 0; renderTable(); }; ctl.appendChild(q);
  ctl.appendChild(lab('Rows', sel('sz', [25, 50, 100, 200].map(x => [x, x]), EX.size, v => { EX.size = +v; EX.page = 0; renderTable(); })));
  ctl.appendChild(el('button', {class: 'b', text: 'Export CSV', onclick: exportCsv}));
  ctl.appendChild(el('button', {class: 'b', text: 'Select top 8 of this view', onclick: () => { SEL = rowsNow().slice(0, 8).map(v => v.id); renderSelBadge(); renderTable(); }}));
  const cp = el('details', {}, [el('summary', {text: 'Columns'})]); const cb = el('div', {class: 'fg'}); MET.forEach(m => { const c = el('span', {class: 'chip' + (EX.cols.includes(m.k) ? ' on' : ''), text: m.l, title: m.t}); c.onclick = () => { EX.cols = EX.cols.includes(m.k) ? EX.cols.filter(x => x !== m.k) : [...EX.cols, m.k]; renderTable(); c.classList.toggle('on'); }; cb.appendChild(c); }); cp.appendChild(cb); card.appendChild(cp);
  const host = el('div', {id: 'tbl', style: 'overflow:auto'}); card.appendChild(host); renderTable();
}
function rowsNow() {
  let rows = filt(); const q = EX.q.toLowerCase().split(/\s+/).filter(Boolean);
  if (q.length) rows = rows.filter(v => { const s = (vlabel(v) + ' ' + v.key).toLowerCase(); return q.every(t => s.includes(t)); });
  const k = EX.sort, get = v => k in MK ? v.metrics[k] : k === 'broker' ? v.broker : k === 'universe' ? v.universe : k === 'n' ? (v.adaptive ? 100 + v.slice : +v.n) : v[k];
  return rows.sort((a, b) => { const x = get(a), y = get(b); const xn = x === null || x === undefined || Number.isNaN(x), yn = y === null || y === undefined || Number.isNaN(y); if (xn || yn) return xn - yn; return (typeof x === 'string' ? x.localeCompare(y) : x - y) * EX.dir; });
}
function renderTable() {
  const host = $('#tbl'); if (!host) return; const rows = rowsNow(), pages = Math.max(1, Math.ceil(rows.length / EX.size)); EX.page = Math.min(EX.page, pages - 1);
  const head = [['sel', ''], ['universe', 'Universe'], ['broker', 'Broker'], ['cash', 'Cash'], ['period', 'P'], ['n', 'N'], ...EX.cols.map(k => [k, MK[k].l])];
  const t = el('table'); const tr = el('tr'); head.forEach(([k, l]) => { const th = el('th', {text: l + (EX.sort === k ? (EX.dir < 0 ? ' ▼' : ' ▲') : ''), class: ['universe', 'broker'].includes(k) ? 'l' : ''}); if (k !== 'sel') th.onclick = () => { if (EX.sort === k) EX.dir *= -1; else { EX.sort = k; EX.dir = (MK[k] && MK[k].d < 0) || k === 'broker' ? 1 : -1; } renderTable(); }; if (MK[k]) th.title = MK[k].t; tr.appendChild(th); }); t.appendChild(el('thead', {}, [tr]));
  const tb = el('tbody'); rows.slice(EX.page * EX.size, (EX.page + 1) * EX.size).forEach(v => { const m = v.metrics; const r = el('tr', {class: SEL.includes(v.id) ? 'sel' : ''}); const cbx = el('input', {type: 'checkbox'}); cbx.checked = SEL.includes(v.id); cbx.onclick = e => { e.stopPropagation(); toggleSel(v.id); r.classList.toggle('sel', SEL.includes(v.id)); }; r.appendChild(el('td', {}, [cbx])); r.appendChild(el('td', {class: 'l', text: DIM.universe.g(v)})); r.appendChild(el('td', {class: 'l', text: v.broker})); r.appendChild(el('td', {text: (v.cash / 1000) + 'k'})); r.appendChild(el('td', {html: v.period + (v.within ? '' : '<span class="tag">bench</span>')})); r.appendChild(el('td', {text: v.n})); EX.cols.forEach(k => r.appendChild(el('td', {class: cls(k, m[k]), text: fm(k, m[k])}))); r.style.cursor = 'pointer'; r.onclick = () => openDetail(v.id); tb.appendChild(r); }); t.appendChild(tb);
  host.innerHTML = ''; host.appendChild(t);
  const pg = el('div', {class: 'ctl', style: 'margin-top:8px'}); pg.appendChild(el('button', {class: 'b', text: '‹', onclick: () => { EX.page = Math.max(0, EX.page - 1); renderTable(); }})); pg.appendChild(el('span', {text: `page ${EX.page + 1} of ${pages} · ${rows.length.toLocaleString()} variants`})); pg.appendChild(el('button', {class: 'b', text: '›', onclick: () => { EX.page = Math.min(pages - 1, EX.page + 1); renderTable(); }})); host.appendChild(pg);
}
function exportCsv() {
  const rows = rowsNow(), head = ['universe', 'broker', 'cash', 'period', 'n', ...MET.map(m => m.k)];
  const csv = [head.join(',')].concat(rows.map(v => [v.universe, v.broker, v.cash, v.period, v.n, ...MET.map(m => v.metrics[m.k] ?? '')].join(','))).join('\n');
  const a = el('a', {href: URL.createObjectURL(new Blob([csv], {type: 'text/csv'})), download: 'rotation-variants.csv'}); a.click();
}

// ---- tab: heatmap -----------------------------------------------------------------------------------------------
let HM = {x: 'period', y: 'n', m: 'sharpe', agg: 'median'};
function renderHeat() {
  const root = $('#t-heat'); root.innerHTML = ''; const card = el('div', {class: 'card'}); root.appendChild(card); card.appendChild(el('h2', {text: 'Heatmap: two settings against a metric'}));
  card.appendChild(desc('A colour grid: each cell is the chosen metric for one pair of settings (green is better, red worse). Use it to see where a good region lies, for example which P works with which N.')); card.appendChild(el('div', {class: 'sub small', text: 'Each cell aggregates the filtered variants with those two settings (everything else varies). Hover for the count and the best variant; click a cell to select its best 12 for comparison.'}));
  const ctl = el('div', {class: 'ctl'}); card.appendChild(ctl);
  ctl.appendChild(lab('X', sel('hx', dimOpts(), HM.x, v => { HM.x = v; renderHeat(); }))); ctl.appendChild(lab('Y', sel('hy', dimOpts(), HM.y, v => { HM.y = v; renderHeat(); })));
  ctl.appendChild(lab('Metric', sel('hm', metOpts(), HM.m, v => { HM.m = v; renderHeat(); }))); ctl.appendChild(lab('Aggregate', sel('ha', ['mean', 'median', 'max', 'min'].map(x => [x, x]), HM.agg, v => { HM.agg = v; renderHeat(); })));
  const host = el('div'); card.appendChild(host); drawHeat(host);
}
function colorScale(lo, hi, dir, zero) { return x => { if (!Number.isFinite(x)) return '#222'; let t = (x - lo) / ((hi - lo) || 1); if (dir < 0) t = 1 - t; t = Math.max(0, Math.min(1, t)); const h = 8 + t * 112; return `hsl(${h},55%,${28 + 10 * Math.abs(t - .5)}%)`; }; }
function drawHeat(host) {
  const data = filt(), xs = dimVals(HM.x).filter(x => data.some(v => DIM[HM.x].g(v) === x)), ys = dimVals(HM.y).filter(y => data.some(v => DIM[HM.y].g(v) === y));
  const cells = new Map(); data.forEach(v => { const k = DIM[HM.x].g(v) + '||' + DIM[HM.y].g(v); if (!cells.has(k)) cells.set(k, []); cells.get(k).push(v); });
  const f = {mean, median, max: a => Math.max(...a), min: a => Math.min(...a)}[HM.agg], cv = new Map(); cells.forEach((vs, k) => cv.set(k, f(vs.map(v => v.metrics[HM.m]).filter(Number.isFinite))));
  const vals = [...cv.values()].filter(Number.isFinite), cs = colorScale(quant(vals, .02), quant(vals, .98), MK[HM.m].d);
  const w = width(host), cw = Math.min(90, (w - 120) / xs.length), ch = Math.min(40, 420 / ys.length), c = chart(host, 120 + cw * xs.length + 10, 40 + ch * ys.length + 40, {l: 110, r: 4, t: 22, b: 20});
  xs.forEach((x, i) => sv('text', {x: c.m.l + cw * (i + .5), y: 14, 'text-anchor': 'middle', text: HM.x === 'cash' ? x / 1000 + 'k' : x}, c.s)); ys.forEach((y, j) => sv('text', {x: c.m.l - 6, y: c.m.t + ch * (j + .6), 'text-anchor': 'end', text: HM.y === 'cash' ? y / 1000 + 'k' : y}, c.s));
  ys.forEach((y, j) => xs.forEach((x, i) => { const k = x + '||' + y, vs = cells.get(k); if (!vs) return; const v = cv.get(k), r = sv('rect', {x: c.m.l + cw * i + 1, y: c.m.t + ch * j + 1, width: cw - 2, height: ch - 2, fill: cs(v), rx: 3, style: 'cursor:pointer'}, c.s); if (cw > 44 && ch > 16) sv('text', {x: c.m.l + cw * (i + .5), y: c.m.t + ch * (j + .62), 'text-anchor': 'middle', text: fm(HM.m, v), style: 'fill:#fff;font-size:11px;pointer-events:none'}, c.s); r.onmousemove = e => { const b = vs.slice().sort((p, q) => (q.metrics[HM.m] - p.metrics[HM.m]) * MK[HM.m].d)[0]; showTip(e, `<b>${DIM[HM.x].l} ${x}, ${DIM[HM.y].l} ${y}</b><br>${HM.agg} ${MK[HM.m].l}: <b>${fm(HM.m, v)}</b><br>${vs.length} variants<br>best: ${vlabel(b)} (${fm(HM.m, b.metrics[HM.m])})`); }; r.onmouseleave = hideTip; r.onclick = () => { SEL = vs.slice().sort((p, q) => (q.metrics[HM.m] - p.metrics[HM.m]) * (MK[HM.m].d || 1)).slice(0, 12).map(v => v.id); renderSelBadge(); showTab('compare'); }; }));
  const leg = el('div', {class: 'legend', html: `<span>Colour: ${MK[HM.m].l} (${MK[HM.m].d < 0 ? 'lower' : 'higher'} is better), 2nd to 98th percentile</span>`}); host.appendChild(leg);
}

// ---- tab: scatter -----------------------------------------------------------------------------------------------
let SC = {x: 'vol', y: 'cagr', color: 'broker', front: true, size: false};
function renderScatter() {
  const root = $('#t-scatter'); root.innerHTML = ''; const card = el('div', {class: 'card'}); root.appendChild(card); card.appendChild(el('h2', {text: 'Scatter: any metric against any metric'}));
  card.appendChild(desc('Each dot is one strategy variant placed by two metrics, for example risk (volatility) across and return up. Dots up and to the left of the others are better; the frontier line joins those that nothing else beats on both.')); card.appendChild(el('div', {class: 'sub small', text: 'One dot per filtered variant. The line is the Pareto frontier: variants no other variant beats on both axes. Click a dot to open it; shift-click to add it to the comparison.'}));
  const ctl = el('div', {class: 'ctl'}); card.appendChild(ctl);
  ctl.appendChild(lab('X', sel('sx', metOpts(), SC.x, v => { SC.x = v; renderScatter(); }))); ctl.appendChild(lab('Y', sel('sy', metOpts(), SC.y, v => { SC.y = v; renderScatter(); }))); ctl.appendChild(lab('Colour', sel('sc', dimOpts(), SC.color, v => { SC.color = v; renderScatter(); })));
  const fr = el('input', {type: 'checkbox'}); fr.checked = SC.front; fr.onchange = () => { SC.front = fr.checked; renderScatter(); }; ctl.appendChild(lab('Frontier', fr));
  const host = el('div'); card.appendChild(host); drawScatter(host);
}
function drawScatter(host) {
  const data = filt().filter(v => Number.isFinite(v.metrics[SC.x]) && Number.isFinite(v.metrics[SC.y])), w = width(host), c = chart(host, w, 520, {l: 60, r: 14, t: 10, b: 36});
  if (!data.length) { host.textContent = 'No variants match the filters.'; return; }
  const xv = data.map(v => v.metrics[SC.x]), yv = data.map(v => v.metrics[SC.y]), xl = quant(xv, .005), xh = quant(xv, .995), yl = quant(yv, .005), yh = quant(yv, .995), xs = lin(xl, xh, c.m.l, c.m.l + c.iw), ys = lin(yl, yh, c.m.t + c.ih, c.m.t); xs.d0 = xl; xs.d1 = xh; ys.d0 = yl; ys.d1 = yh;
  const fx = t => fmtAxis(SC.x, t), fy = t => fmtAxis(SC.y, t); axes(c, xs, ys, {xl: MK[SC.x].l, yl: MK[SC.y].l, xfmt: fx, yfmt: fy});
  const cats = dimVals(SC.color), col = v => COLORS[cats.indexOf(DIM[SC.color].g(v)) % COLORS.length], clamp = (x, a, b) => Math.max(a, Math.min(b, x));
  if (SC.front) { const dx = MK[SC.x].d || -1, dy = MK[SC.y].d || 1; const s = data.slice().sort((a, b) => (b.metrics[SC.x] - a.metrics[SC.x]) * dx), fr = []; let best = -Infinity; s.forEach(v => { const y = v.metrics[SC.y] * dy; if (y > best) { best = y; fr.push(v); } }); sv('path', {d: fr.map((v, i) => (i ? 'L' : 'M') + clamp(xs(v.metrics[SC.x]), c.m.l, c.m.l + c.iw).toFixed(1) + ' ' + clamp(ys(v.metrics[SC.y]), c.m.t, c.m.t + c.ih).toFixed(1)).join(''), fill: 'none', stroke: '#fff', 'stroke-width': 1.5, 'stroke-dasharray': '4 3'}, c.s); }
  data.forEach(v => { const x = xs(v.metrics[SC.x]), y = ys(v.metrics[SC.y]); if (x < c.m.l - 2 || x > c.m.l + c.iw + 2 || y < c.m.t - 2 || y > c.m.t + c.ih + 2) return; const r = sv('circle', {cx: x, cy: y, r: SEL.includes(v.id) ? 6 : (v.within ? 3.2 : 2.4), fill: col(v), opacity: SEL.includes(v.id) ? 1 : (v.within ? .75 : .4), stroke: SEL.includes(v.id) ? '#fff' : 'none', style: 'cursor:pointer'}, c.s); r.onmousemove = e => showTip(e, `<b>${vlabel(v)}</b><br>${MK[SC.x].l}: ${fm(SC.x, v.metrics[SC.x])}<br>${MK[SC.y].l}: ${fm(SC.y, v.metrics[SC.y])}<br>return ${fm('return', v.metrics.return)} · fees ${fm('fees', v.metrics.fees)} SEK`); r.onmouseleave = hideTip; r.onclick = e => e.shiftKey ? (toggleSel(v.id)) : openDetail(v.id); });
  const lg = el('div', {class: 'legend'}); cats.forEach((cname, i) => lg.appendChild(el('span', {html: `<i style="background:${COLORS[i % COLORS.length]}"></i>${cname}`}))); lg.appendChild(el('span', {class: 'mute', text: 'small faded dots: P beyond the limit (benchmark)'})); host.appendChild(lg);
}
const fmtAxis = (k, t) => MK[k].f === 'pct' ? (t * 100).toFixed(0) + '%' : MK[k].f === 'sek' ? (Math.abs(t) >= 1000 ? (t / 1000).toFixed(0) + 'k' : t) : (+t.toFixed(2));

// ---- tab: trends ------------------------------------------------------------------------------------------------
let TR = {x: 'period', y: 'sharpe', series: 'broker', agg: 'median', band: true};
function renderTrend() {
  const root = $('#t-trend'); root.innerHTML = ''; const card = el('div', {class: 'card'}); root.appendChild(card); card.appendChild(el('h2', {text: 'Trends: how a metric moves with one setting'}));
  card.appendChild(desc('A line chart of one metric as one setting grows (for example return as P gets longer). Slopes show whether more of that setting helps or hurts; the shaded band shows how much the variants behind each point differ.')); card.appendChild(el('div', {class: 'sub small', text: 'One line per series; the band is the 10th to 90th percentile of the variants behind each point. Hover a point for its numbers. The grey area marks P beyond the ' + D.max_p_recommended + '-day limit (benchmark).'}));
  const ctl = el('div', {class: 'ctl'}); card.appendChild(ctl);
  ctl.appendChild(lab('X', sel('tx', dimOpts().filter(d => d[0] !== 'universe' && d[0] !== 'broker' && d[0] !== 'mode' && d[0] !== 'band'), TR.x, v => { TR.x = v; renderTrend(); }))); ctl.appendChild(lab('Metric', sel('ty', metOpts(), TR.y, v => { TR.y = v; renderTrend(); })));
  ctl.appendChild(lab('Series', sel('ts', dimOpts(true), TR.series, v => { TR.series = v; renderTrend(); }))); ctl.appendChild(lab('Aggregate', sel('ta', ['median', 'mean', 'max', 'min'].map(x => [x, x]), TR.agg, v => { TR.agg = v; renderTrend(); })));
  const bd = el('input', {type: 'checkbox'}); bd.checked = TR.band; bd.onchange = () => { TR.band = bd.checked; renderTrend(); }; ctl.appendChild(lab('Band', bd));
  const host = el('div'); card.appendChild(host); trendChart(host, filt(), {...TR, h: 420});
  const sh = el('div', {class: 'grid g2'}); root.appendChild(sh);
  const TRD = {'Sharpe by N': 'Risk-adjusted return against the number of companies held: does spreading over more companies pay?', 'Fee drag, by starting cash': 'Fees per year as a share of the average account value, for each starting amount: small accounts pay more because of minimum fees.', 'Orders by P': 'How many buy and sell orders the strategy made at each swap period: fewer orders means fewer fees.', 'Fee drag, by P': 'The yearly fee drag at each swap period: swapping more often costs more.'};
  [['n', 'sharpe', 'Sharpe by N'], ['cash', 'fees_pct', 'Fee drag, by starting cash'], ['period', 'orders', 'Orders by P'], ['period', 'fees_pct', 'Fee drag, by P']].forEach(([x, y, t]) => { const cc = el('div', {class: 'card'}, [el('h2', {text: t}), desc(TRD[t])]); const hh = el('div'); cc.appendChild(hh); sh.appendChild(cc); requestAnimationFrame(() => trendChart(hh, filt(), {x, y, series: TR.series, agg: 'median', band: false, h: 260})); });
}
function trendChart(host, data, o) {
  const w = width(host), c = chart(host, w, o.h, {l: 56, r: 14, t: 10, b: 32}), xk = o.x, xvals = dimVals(xk).filter(x => data.some(v => DIM[xk].g(v) === x)), cats = o.series === 'none' ? ['all'] : dimVals(o.series).filter(x => data.some(v => DIM[o.series].g(v) === x));
  const numeric = false, pos = x => xvals.indexOf(x);
  const f = {mean, median, max: a => Math.max(...a), min: a => Math.min(...a)}[o.agg];
  const S = cats.map((cname, i) => ({name: cname, color: COLORS[i % COLORS.length], pts: xvals.map(x => { const vs = data.filter(v => DIM[xk].g(v) === x && (o.series === 'none' || DIM[o.series].g(v) === cname)), ys = vs.map(v => v.metrics[o.y]).filter(Number.isFinite); return ys.length ? {x, y: f(ys), lo: quant(ys, .1), hi: quant(ys, .9), n: ys.length} : null; }).filter(Boolean)}));
  const all = S.flatMap(s => s.pts.flatMap(p => o.band ? [p.lo, p.hi, p.y] : [p.y])); if (!all.length) { host.textContent = 'No data for the filters.'; return; }
  const lo = Math.min(...all), hi = Math.max(...all), pad = (hi - lo) * .06 || .1, px = xvals.map(pos), x0 = Math.min(...px), x1 = Math.max(...px);
  const xs = lin(x0, x1, c.m.l + 14, c.m.l + c.iw - 14), ys = lin(lo - pad, hi + pad, c.m.t + c.ih, c.m.t); xs.d0 = x0; xs.d1 = x1; ys.d0 = lo - pad; ys.d1 = hi + pad;
  if (xk === 'period') { const k = xvals.findIndex(p => p > D.max_p_recommended); if (k > 0) { const x = (xs(k - 1) + xs(k)) / 2; sv('rect', {x, y: c.m.t, width: Math.max(0, c.m.l + c.iw - x), height: c.ih, fill: '#ffffff0d'}, c.s); } }
  axes(c, xs, ys, {xticks: xvals.map(pos), xfmt: t => { const x = xvals[t]; return xk === 'cash' ? x / 1000 + 'k' : x; }, yfmt: t => fmtAxis(o.y, t), yl: MK[o.y].l, xl: DIM[xk].l});
  if (o.y === 'return' || o.y === 'cagr' || o.y === 'alpha' || o.y === 'profit_after_tax') sv('line', {x1: c.m.l, x2: c.m.l + c.iw, y1: ys(0), y2: ys(0), stroke: '#555'}, c.s);
  S.forEach(s => { if (o.band && s.pts.length > 1) sv('path', {d: s.pts.map((p, i) => (i ? 'L' : 'M') + xs(pos(p.x)).toFixed(1) + ' ' + ys(p.hi).toFixed(1)).join('') + s.pts.slice().reverse().map(p => 'L' + xs(pos(p.x)).toFixed(1) + ' ' + ys(p.lo).toFixed(1)).join('') + 'Z', fill: s.color, opacity: .12}, c.s); sv('path', {d: s.pts.map((p, i) => (i ? 'L' : 'M') + xs(pos(p.x)).toFixed(1) + ' ' + ys(p.y).toFixed(1)).join(''), fill: 'none', stroke: s.color, 'stroke-width': 2}, c.s);
    s.pts.forEach(p => { const r = sv('circle', {cx: xs(pos(p.x)), cy: ys(p.y), r: 4, fill: s.color, style: 'cursor:pointer'}, c.s); r.onmousemove = e => showTip(e, `<b>${o.series === 'none' ? '' : DIM[o.series].l + ' ' + s.name + '<br>'}${DIM[xk].l} ${p.x}</b><br>${o.agg} ${MK[o.y].l}: <b>${fm(o.y, p.y)}</b><br>10–90%: ${fm(o.y, p.lo)} … ${fm(o.y, p.hi)}<br>${p.n} variants`); r.onmouseleave = hideTip; }); });
  if (o.series !== 'none') { const lg = el('div', {class: 'legend'}); S.forEach(s => lg.appendChild(el('span', {html: `<i style="background:${s.color}"></i>${s.name}`}))); host.appendChild(lg); }
}

// ---- tab: compare -----------------------------------------------------------------------------------------------
let CP = {mode: 'growth', log: false, bench: true};
function renderCompare() {
  const root = $('#t-compare'); root.innerHTML = ''; const card = el('div', {class: 'card'}); root.appendChild(card); card.appendChild(el('h2', {text: 'Compare selected variants'}));
  if (!SEL.length) { card.appendChild(el('p', {text: 'Nothing selected yet. Tick variants in the explorer, click a row of the optimal finder or a heatmap cell, or shift-click a scatter dot.'})); card.appendChild(el('button', {class: 'b', text: 'Select the top 5 by Sharpe within the P limit', onclick: () => { SEL = filt().filter(v => v.within).sort((a, b) => b.metrics.sharpe - a.metrics.sharpe).slice(0, 5).map(v => v.id); renderSelBadge(); renderCompare(); }})); return; }
  const ctl = el('div', {class: 'ctl'}); card.appendChild(ctl);
  ctl.appendChild(lab('Chart', sel('cm', [['growth', 'Growth multiple'], ['return', 'Profit %'], ['dd', 'Drawdown (month-end)']], CP.mode, v => { CP.mode = v; renderCompare(); })));
  const lg = el('input', {type: 'checkbox'}); lg.checked = CP.log; lg.onchange = () => { CP.log = lg.checked; renderCompare(); }; ctl.appendChild(lab('Log scale', lg));
  const bn = el('input', {type: 'checkbox'}); bn.checked = CP.bench; bn.onchange = () => { CP.bench = bn.checked; renderCompare(); }; ctl.appendChild(lab('Benchmarks', bn));
  ctl.appendChild(el('button', {class: 'b', text: 'Clear', onclick: () => { SEL = []; renderSelBadge(); renderCompare(); }}));
  card.appendChild(desc('Equity curves of the selected variants, month by month, after all fees. Growth multiple is the value of 1 SEK invested on day one; Return % is the gain; Drawdown is the fall from the previous high (deeper is worse).')); const host = el('div'); card.appendChild(host); curveChart(host, SEL, {h: 380, mode: CP.mode, log: CP.log, bench: CP.bench});
  const c2 = el('div', {class: 'card'}); root.appendChild(c2); c2.appendChild(el('h2', {text: 'Metrics side by side'})); c2.appendChild(el('div', {class: 'sub small', text: 'Best value of each row is highlighted. Click a name for the full detail.'}));
  const t = el('table'); const head = el('tr', {html: '<th class="l">Metric</th>'}); SEL.forEach((id, i) => { const th = el('th', {html: `<span style="color:${COLORS[i % COLORS.length]}">■</span> ${vlabel(byId[id])}`}); th.onclick = () => openDetail(id); head.appendChild(th); }); t.appendChild(el('thead', {}, [head]));
  const tb = el('tbody'); MET.forEach(m => { const xs = SEL.map(id => byId[id].metrics[m.k]), ok = xs.filter(Number.isFinite), best = m.d > 0 ? Math.max(...ok) : m.d < 0 ? Math.min(...ok) : null; tb.appendChild(el('tr', {html: `<td class="l" title="${m.t}">${m.l}</td>` + xs.map(x => `<td class="${cls(m.k, x)}" style="${best !== null && x === best && ok.length > 1 ? 'font-weight:700;background:#17341f' : ''}">${fmt(x, m.f)}</td>`).join('')})); }); t.appendChild(tb); c2.appendChild(t);
  const c3 = el('div', {class: 'card'}); root.appendChild(c3); c3.appendChild(el('h2', {text: 'Return in each year of the replay'})); c3.appendChild(desc('One bar per variant and year of the replay (year 1 is the first 12 months), after fees: shows whether a variant is steady or lives off one good year.')); const yh = el('div'); c3.appendChild(yh); yearBars(yh, SEL, 240);
}

// ---- tab: brokers -----------------------------------------------------------------------------------------------
let BR = {m: 'return', pmax: 400};
function renderBrokers() {
  const root = $('#t-brokers'); root.innerHTML = ''; const card = el('div', {class: 'card'}); root.appendChild(card); card.appendChild(el('h2', {text: 'Broker league'}));
  card.appendChild(desc('Each row is a broker. The bar reaches the median result of its variants, the line spans the 10th to 90th percentile, and the dots are the best and worst. It shows which broker is better on average and how much the other settings matter.')); card.appendChild(el('div', {class: 'sub small', text: 'For each broker, the distribution of a metric over the filtered variants with the same settings. Bars show the median, whiskers the 10th and 90th percentile, dots the best and worst.'}));
  const ctl = el('div', {class: 'ctl'}); card.appendChild(ctl); ctl.appendChild(lab('Metric', sel('bm', metOpts(), BR.m, v => { BR.m = v; renderBrokers(); }))); ctl.appendChild(lab('P up to', sel('bp', [7, 30, 60, 100, 400].map(x => [x, x]), BR.pmax, v => { BR.pmax = +v; renderBrokers(); })));
  const host = el('div'); card.appendChild(host); const data = filt().filter(v => v.period <= BR.pmax), bs = D.dimensions.broker.filter(b => data.some(v => v.broker === b)), w = width(host), c = chart(host, w, 80 + bs.length * 34, {l: 140, r: 20, t: 10, b: 28});
  const xs = bs.map(b => data.filter(v => v.broker === b).map(v => v.metrics[BR.m]).filter(Number.isFinite)), all = xs.flat(); if (all.length) { const lo = Math.min(...all), hi = Math.max(...all), sx = lin(lo, hi, c.m.l, c.m.l + c.iw); sx.d0 = lo; sx.d1 = hi; axes(c, sx, lin(0, 1, c.m.t + c.ih, c.m.t), {yticks: [], xfmt: t => fmtAxis(BR.m, t), xl: MK[BR.m].l});
    bs.forEach((b, i) => { const a = xs[i]; if (!a.length) return; const y = c.m.t + i * 34 + 6, med = median(a), p10 = quant(a, .1), p90 = quant(a, .9); sv('text', {x: c.m.l - 6, y: y + 14, 'text-anchor': 'end', text: b}, c.s); const uni = data.find(v => v.broker === b).universe; sv('line', {x1: sx(p10), x2: sx(p90), y1: y + 10, y2: y + 10, stroke: COLORS[i % COLORS.length], 'stroke-width': 2}, c.s); const bar = sv('rect', {x: Math.min(sx(0 > lo ? 0 : lo), sx(med)), width: Math.abs(sx(med) - sx(0 > lo ? 0 : lo)), y, height: 20, fill: COLORS[i % COLORS.length], opacity: .55}, c.s); [Math.min(...a), Math.max(...a)].forEach(x => sv('circle', {cx: sx(x), cy: y + 10, r: 3, fill: COLORS[i % COLORS.length]}, c.s)); bar.onmousemove = e => showTip(e, `<b>${b}</b> (${uni === 'us' ? 'US' : 'Stockholm'})<br>median ${fm(BR.m, med)}<br>10–90%: ${fm(BR.m, p10)} … ${fm(BR.m, p90)}<br>best ${fm(BR.m, Math.max(...a))} · worst ${fm(BR.m, Math.min(...a))}<br>${a.length} variants`); bar.onmouseleave = hideTip; }); }
  const t = el('table'); t.innerHTML = '<thead><tr><th class="l">Broker</th><th class="l">Universe</th><th>Courtage</th><th>Minimum</th><th>Currency fee</th><th class="l">Basis of the prices</th><th>Median return</th><th>Median fees/cash</th></tr></thead>'; const tb = el('tbody');
  D.broker_table.forEach(b => { const vs = filt().filter(v => v.broker === b.name && v.period <= BR.pmax); tb.appendChild(el('tr', {html: `<td class="l">${b.name}</td><td class="l">${/-se$/.test(b.name) ? 'Stockholm' : 'US'}</td><td>${(b.rate * 100).toFixed(3)}%</td><td>${b.minimum} ${b.currency}</td><td>${(b.fx_fee * 100).toFixed(3)}%</td><td class="l small" style="white-space:normal;min-width:260px">${b.note}</td><td>${vs.length ? fmt(median(vs.map(v => v.metrics.return)), 'pct') : '–'}</td><td>${vs.length ? fmt(median(vs.map(v => v.metrics.fees_pct)), 'pct') : '–'}</td>`})); }); t.appendChild(tb); const c2 = el('div', {class: 'card', style: 'overflow:auto'}, [el('h2', {text: 'Fee models used'}), t]); root.appendChild(c2);
}

// ---- tab: method ------------------------------------------------------------------------------------------------
function renderMethod() {
  const root = $('#t-method'); root.innerHTML = '';
  root.appendChild(el('div', {class: 'card', html: `<h2>Method and caveats</h2>
<h3>Brokers</h3><ul><li>Only brokers that file the tax for a Swedish resident are kept: Avanza and Nordnet, in an ISK (tax is a yearly flat levy on the account, nothing to report per trade). Interactive Brokers was removed: no ISK, every gain is yours to report. Each broker's classes are modelled for both markets (Avanza: Start, Mini, Small, Medium, Fast Pris; Nordnet: Mini, Small, Medium); Start is Stockholm only.</li><li>Every return shown is net: fees are paid inside the simulation, never added back. <b>Fee drag</b> is the fees paid per year as a share of the average account value. <b>Profit</b> is (sells - buys - fees) / starting cash with everything sold at the end; <b>profit after tax</b> takes 30 % of a positive profit.</li></ul><h3>The strategy</h3><ul><li>Hold N companies (or an adaptive number: as many as the equity allows at a SEK slice each, 2 to 10) in equal-ish parts.</li>
<li>Every P calendar days (market-closed days count; the swap runs on the first session on or after the date) <b>force-swap one</b>: sell the weakest-scored holding and buy the best-scored company not held. The one sold is not bought back at once.</li>
<li>Decisions use the scores of the previous close; trades fill at the session's open through the broker's cost model, in whole shares.</li>
<li>Each P days: sell the holding with the lowest expected return; pick the not-owned company with the highest expected return and buy it. 10 % of the equity is never spent. Every company, the new one and the N-1 kept ones, has a target share of the rest proportional to its expected growth (at least half an equal share, at most 40 % of the equity). The cash from the sale goes to whoever is below target, so a new company expected to grow less than the kept ones shares the cash with them. A kept company far above its target (over a quarter) is trimmed only when the cash cannot fill the gaps, and no extra order is placed unless its fee is under 5 % of what it moves. A company whose share the budget cannot buy is replaced by the next candidate, and a swap with nothing affordable to buy is skipped (nothing is sold).</li><li>At the end everything is sold at the last close, so profit is (sells - buys - fees) / starting cash.</li>
<li>Adaptive N grows or shrinks as the equity moves; when it shrinks the weakest extras are sold, when it grows the swap also buys the extra companies.</li></ul>
<h3>The grid</h3><ul><li>Markets: ${Object.entries(D.universes).map(([u, x]) => (u === 'us' ? 'US' : 'Stockholm') + ' (' + x.companies + ' companies)').join(', ')}. <b>They are kept separate</b>: each has its own brokers and cost models, every view shows one market at a time, and no variant holds companies of both.</li>
<li>Starting cash: ${D.dimensions.cash.map(x => x / 1000 + 'k').join(', ')} SEK. P: ${D.dimensions.period.join(', ')} days. N: ${D.dimensions.n.join(', ')}.</li>
<li>Window: ${D.window[0]} to ${D.window[1]} (5 years). Benchmarks: SPY converted to SEK and the equal-weight buy-and-hold universe.</li></ul>
<h3>News</h3><ul><li><b>Signal filter:</b> US variants are simulated twice: <b>Price only</b> and <b>Price + news</b> (one is shown at a time). The news score of a company is the decayed sum of the word-based scores of its headlines (half-life 2 sessions), compared across the companies that had headlines that session, and added to the price score with a fixed weight of half the scores' own spread. A company without headlines keeps its price score. A headline counts from the first session on or after its day, so a decision never sees later news.</li><li><b>Coverage is thin:</b> the stored headlines start in 2024-11 for about 60 companies and cover all 411 only from 2026-07. Before that Price + news equals Price only, and Stockholm has no headlines at all. The word score on its own had a rank correlation with the next 5 days of about +0.016 over 2024-11 to 2026-06 (60 companies) and about 0.000 from 2026-07 (411 companies), so a large effect should not be expected from this data.</li></ul>
<h3>Scores</h3><ul><li>Every company is scored each session by the models the live engine already trained (${D.models.join(', ')}): a skill-weighted vote of the price models, as the engine computes it, from bars up to that close. Nothing is refitted.</li></ul>
<h3>Why the numbers are optimistic</h3><ul><li><b>Luck of the path:</b> the same strategy with 10k or 15k SEK can end far apart, because whole shares, the starting day and a few lucky picks decide a lot. Trust regions of the grid and the spread between starting-cash levels, not the best single variant.</li><li><b>Tax:</b> profit after tax takes a flat 30 % of a positive profit, as asked. An ISK actually pays a small yearly levy on its value instead, so after-tax figures here are conservative for an ISK.</li><li><b>Look-ahead:</b> the saved models were trained on data up to 2026-11-25, which contains the whole replay. A rotation on those scores sees the future through the model.</li>
<li><b>Survivorship:</b> the universes are today's companies; those that fell out are missing.</li>
<li><b>Many trials:</b> ${V.length.toLocaleString()} variants were run; the best ones are partly luck. Look for regions where neighbouring settings agree.</li>
<li><b>Fees:</b> some brokers' prices are assumptions (see the Brokers tab). Spreads and slippage are not modelled; fills are at the open.</li>
<li><b>Calendars:</b> both universes use the US trading calendar, so Stockholm sessions on US holidays are missing. Stockholm prices are converted to USD and back at the same day's rate, so SEK values are exact.</li>
<li><b>Phase noise:</b> every variant starts its swap calendar on day one, so neighbouring P values trade on different days and can differ a lot by chance (see the jagged heatmaps). A P that wins next to weak neighbours is more likely luck than an edge; the next step is to average each P over several starting phases.</li>
<li>No tax is modelled (an ISK is taxed on its value, not per trade).</li></ul>
<h3>Reading the report</h3><ul><li><b>Overview:</b> the finder ranks (universe, broker, N, P) configurations over the starting-cash levels you filter; the factor chart shows which setting moves a metric most.</li><li><b>Explorer:</b> every variant, sortable, searchable, exportable; click a row for its detail drawer.</li><li><b>Heatmap, Scatter, Trends:</b> two settings against a metric, a metric against a metric with its Pareto frontier, a metric along one setting.</li><li><b>Compare:</b> curves, drawdowns, yearly returns and every metric side by side for up to 12 selected variants.</li><li>The filter bar applies to every tab.</li></ul>`}));
}

// ---- tabs -------------------------------------------------------------------------------------------------------
const TABS = [['overview', 'Overview', renderOverview], ['explorer', 'Explorer', renderExplorer], ['heat', 'Heatmap', renderHeat], ['scatter', 'Scatter', renderScatter], ['trend', 'Trends', renderTrend], ['compare', 'Compare', renderCompare], ['brokers', 'Brokers', renderBrokers], ['method', 'Method & caveats', renderMethod]];
TABS.forEach(([k, , f]) => redraw[k] = f);
function showTab(k) { TAB = k; document.querySelectorAll('main section').forEach(s => s.classList.toggle('on', s.id === 't-' + k)); document.querySelectorAll('#tabs button').forEach(b => b.classList.toggle('on', b.dataset.k === k)); redraw[k](); window.scrollTo(0, 0); }
const nav = $('#tabs'); TABS.forEach(([k, l]) => { const b = el('button', {text: l, 'data-k': k, onclick: () => showTab(k)}); if (k === 'compare') b.id = 'selbadge'; nav.appendChild(b); });
$('#subtitle').textContent = `${V.length.toLocaleString()} variants · ${Object.keys(D.universes).map(u => (u === 'us' ? 'US' : 'Stockholm') + ' ' + D.universes[u].companies + ' companies').join(' + ')} · ${D.window[0]} → ${D.window[1]} · generated ${D.generated}`;
renderFilters(); renderSelBadge(); showTab('overview'); addEventListener('resize', () => { if (redraw[TAB]) redraw[TAB](); });
document.addEventListener('keydown', e => { if (e.key === 'Escape') $('#drawer').classList.remove('on'); });
</script></body></html>
"""
