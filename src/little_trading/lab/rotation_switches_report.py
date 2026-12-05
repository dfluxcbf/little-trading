"""The HTML report of the rotation switches (`rotation-switches`): one self-contained file, no network, no libraries.

`build(results)` embeds the analysis (`lab/switches.py`: permutations, paired effects, interactions, Deflated Sharpe, signal decay)
as JSON in a page whose script renders it: the summary, each switch's paired effect, every pair of switches as a grid, the table
of all permutations, and the decay of the signal over horizons.
"""
from __future__ import annotations

import json


def _clean(x):
    if isinstance(x, float):
        return None if x != x or x in (float("inf"), float("-inf")) else round(x, 5)
    if isinstance(x, dict):
        return {str(k): _clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_clean(v) for v in x]
    return x


def build(results: dict) -> str:
    return TEMPLATE.replace("__DATA__", json.dumps(_clean(results), separators=(",", ":")).replace("</", "<\\/"))


TEMPLATE = r"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Rotation switches: every permutation compared</title>
<style>
:root{--bg:#0f1419;--panel:#171d25;--line:#2b3645;--text:#e6edf3;--mute:#8b9bb0;--acc:#4da3ff;--good:#3fb97f;--bad:#e5534b;--warn:#d9a441}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--text);font:14px/1.45 system-ui,Segoe UI,Roboto,sans-serif}
header{padding:18px 24px 6px}h1{margin:0 0 4px;font-size:22px}h2{margin:0 0 8px;font-size:17px}h3{margin:14px 0 6px;font-size:13px;color:var(--mute);text-transform:uppercase;letter-spacing:.04em}
.sub{color:var(--mute)}.banner{margin:10px 24px;padding:10px 14px;border:1px solid var(--warn);border-radius:8px;background:#2a2412;color:#f0d9a0}
nav{display:flex;gap:4px;flex-wrap:wrap;padding:0 24px;border-bottom:1px solid var(--line);position:sticky;top:0;background:var(--bg);z-index:20}
nav button{background:none;border:0;color:var(--mute);padding:10px 14px;cursor:pointer;font-size:14px;border-bottom:2px solid transparent}nav button.on{color:var(--text);border-bottom-color:var(--acc)}
.bar{margin:12px 24px;padding:10px 14px;background:var(--panel);border:1px solid var(--line);border-radius:8px;display:flex;flex-wrap:wrap;gap:8px 20px;align-items:center}
.chip{display:inline-block;padding:2px 10px;margin:0 3px;border:1px solid var(--line);border-radius:12px;cursor:pointer;color:var(--mute)}.chip.on{background:#1d3a5c;border-color:var(--acc);color:var(--text)}
select{background:#0f1419;color:var(--text);border:1px solid var(--line);border-radius:6px;padding:3px 6px}
main{padding:0 24px 40px}.card{background:var(--panel);border:1px solid var(--line);border-radius:8px;padding:14px;margin:12px 0}
.desc{color:var(--mute);font-size:12.5px;margin:0 0 8px;max-width:920px}.desc:before{content:'How to read: ';color:var(--acc)}
table{border-collapse:collapse;width:100%}th,td{padding:4px 8px;border-bottom:1px solid var(--line);text-align:right;white-space:nowrap}th{color:var(--mute);font-weight:500;position:sticky;top:41px;background:var(--panel)}
td.l,th.l{text-align:left}.pos{color:var(--good)}.neg{color:var(--bad)}.small{font-size:12px}.kpis{display:flex;flex-wrap:wrap;gap:10px}.kpi{background:#0f1419;border:1px solid var(--line);border-radius:8px;padding:8px 12px;min-width:150px}.kpi b{display:block;font-size:18px}
#tip{position:fixed;display:none;background:#000d;border:1px solid var(--line);padding:6px 8px;border-radius:6px;pointer-events:none;z-index:50;font-size:12px}
.hm td{text-align:center;min-width:90px}.tab{display:none}.tab.on{display:block}svg text{fill:var(--mute);font-size:11px}
</style></head><body>
<header><h1>Rotation switches: every permutation compared</h1><div class="sub" id="head"></div></header>
<div class="banner"><b>Read this first.</b> Same caveat as the rotation grid: the scores come from models trained on data that includes the replay, so levels are optimistic and the <i>differences between switches</i> are the point. Each switch is compared with its baseline on identical base variants (matched pairs). With this many permutations the best single one is partly luck: read the effects and the Deflated Sharpe, not one winning row.</div>
<nav id="nav"></nav>
<div class="bar" id="bar"></div>
<main>
<div class="tab" id="t-summary"></div><div class="tab" id="t-effects"></div><div class="tab" id="t-inter"></div><div class="tab" id="t-perms"></div><div class="tab" id="t-decay"></div><div class="tab" id="t-method"></div>
</main><div id="tip"></div>
<script id="data" type="application/json">__DATA__</script>
<script>
const D = JSON.parse(document.getElementById('data').textContent);
const $ = s => document.querySelector(s);
const el = (t, a = {}, kids = []) => { const e = document.createElement(t); for (const [k, v] of Object.entries(a)) { if (k === 'text') e.textContent = v; else if (k === 'html') e.innerHTML = v; else if (k.startsWith('on')) e[k] = v; else e.setAttribute(k, v); } kids.forEach(c => e.appendChild(c)); return e; };
const SV = 'http://www.w3.org/2000/svg';
const sv = (t, a = {}, p) => { const e = document.createElementNS(SV, t); for (const [k, v] of Object.entries(a)) { if (k === 'text') e.textContent = v; else e.setAttribute(k, v); } if (p) p.appendChild(e); return e; };
const desc = t => el('div', {class: 'desc', text: t});
const tip = $('#tip'); const showTip = (e, h) => { tip.innerHTML = h; tip.style.display = 'block'; tip.style.left = Math.min(innerWidth - tip.offsetWidth - 8, e.clientX + 14) + 'px'; tip.style.top = (e.clientY + 14) + 'px'; }; const hideTip = () => tip.style.display = 'none';
const MET = {
 return: ['Profit (%)', 'pct', 1], profit_after_tax: ['Profit after 30 % tax (%)', 'pct', 1], avg_year: ['Average yearly return', 'pct', 1], first_year: ['First-year return', 'pct', 1], last_year: ['Last-year return', 'pct', 1],
 sharpe: ['Sharpe', 'num', 1], mdd: ['Max drawdown', 'pct', 1], fees_pct: ['Fee drag (% of account a year)', 'pct', -1], eff_n: ['Effective number of holdings', 'num', 0], dsr: ['Deflated Sharpe (chance it is real)', 'pct', 1]};
const fmt = (x, f) => x === null || x === undefined || Number.isNaN(x) ? '–' : f === 'pct' ? (x * 100).toFixed(1) + '%' : x.toFixed(2);
const fm = (k, x) => fmt(x, MET[k][1]); const dfm = (k, x) => x === null || x === undefined ? '–' : (x >= 0 ? '+' : '') + fmt(x, MET[k][1]).replace('%', MET[k][1] === 'pct' ? ' pts' : '');
const MKT = {us: 'US', se: 'Stockholm'}; const S = D.switches, SN = Object.keys(S);
let ST = {u: Object.keys(D.analysis).includes('us') ? 'us' : Object.keys(D.analysis)[0], m: 'sharpe', tab: 'summary', ia: null, ib: null, sort: 'sharpe', f: {}};
const A = () => D.analysis[ST.u];
const vl = (sw, v) => { const k = String(v), L = S[sw].value_labels; return L[k] ?? L[k.charAt(0).toUpperCase() + k.slice(1)] ?? k; };
const permLabel = p => SN.filter(k => A().switches.includes(k)).map(k => k + ' ' + vl(k, p[k])).join(' · ');
const isBase = p => SN.every(k => String(p[k]) === String(S[k].baseline));
$('#head').textContent = `${D.runs.toLocaleString()} runs · ${D.window[0]} → ${D.window[1]} · ${Object.entries(D.universes).map(([u, x]) => MKT[u] + ' ' + x.companies + ' companies, broker ' + D.markets[u]).join(' · ')}`;
const TABS = [['summary', 'Summary'], ['effects', 'Switch effects'], ['inter', 'Pairs of switches'], ['perms', 'All permutations'], ['decay', 'Signal decay'], ['method', 'Method & caveats']];
TABS.forEach(([k, l]) => $('#nav').appendChild(el('button', {text: l, id: 'nb-' + k, onclick: () => show(k)})));
function renderBar() {
  const b = $('#bar'); b.innerHTML = ''; b.appendChild(el('span', {class: 'sub', text: 'Market'}));
  Object.keys(D.analysis).forEach(u => b.appendChild(el('span', {class: 'chip' + (ST.u === u ? ' on' : ''), text: MKT[u], onclick: () => { ST.u = u; ST.ia = ST.ib = null; ST.f = {}; renderBar(); draw(); }})));
  b.appendChild(el('span', {class: 'sub', text: 'Metric'}));
  const s = el('select'); Object.entries(MET).forEach(([k, v]) => s.appendChild(el('option', {value: k, text: v[0], ...(ST.m === k ? {selected: 'selected'} : {})}))); s.onchange = () => { ST.m = s.value; ST.sort = s.value; draw(); }; b.appendChild(s);
  b.appendChild(el('span', {class: 'sub small', text: `${A().bases} base variants × ${A().permutations.length} permutations in this market`}));
}
function show(k) { ST.tab = k; document.querySelectorAll('.tab').forEach(t => t.classList.toggle('on', t.id === 't-' + k)); document.querySelectorAll('nav button').forEach(b => b.classList.toggle('on', b.id === 'nb-' + k)); draw(); }
function draw() { ({summary, effects, inter, perms, decay, method})[ST.tab](); }
const clsd = (k, x) => x === null || x === undefined || MET[k][2] === 0 ? '' : ((MET[k][2] * x) > 0 ? 'pos' : (MET[k][2] * x) < 0 ? 'neg' : '');

function summary() {
  const r = $('#t-summary'); r.innerHTML = ''; const a = A(), base = a.baseline, m = ST.m;
  const ps = [...a.permutations].filter(p => p[m] !== null).sort((x, y) => (MET[m][2] === -1 ? 1 : -1) * (x[m] - y[m]));
  const best = ps[0];
  const k = el('div', {class: 'kpis'}); [[MKT[ST.u], 'market shown'], [a.permutations.length, 'permutations of the switches'], [a.bases, 'base variants each'], [fm(m, base && base[m]), 'baseline (all switches at their old value): ' + MET[m][0]], [fm(m, best[m]), 'best permutation: ' + MET[m][0]]].forEach(([v, t]) => k.appendChild(el('div', {class: 'kpi', html: `<b>${v}</b><span class="sub small">${t}</span>`}))); r.appendChild(k);
  const c = el('div', {class: 'card'}); c.appendChild(el('h2', {text: 'Best permutations vs the baseline, by ' + MET[m][0]}));
  c.appendChild(desc('The baseline row is the rotation before any switch (one start phase, band 25 %, no shrink, no skip, no volatility scaling, no margin, price only). The rows above it are the best combinations found; each number is the mean over all base variants (broker, starting cash, P, N), so it is not one lucky variant. "Beats baseline" is the share of base variants where the permutation beat the baseline on the Sharpe ratio.'));
  const rows = [...(base ? [{...base, _b: 1}] : []), ...ps.slice(0, 8)]; c.appendChild(permTable(rows)); r.appendChild(c);
  const c2 = el('div', {class: 'card'}); c2.appendChild(el('h2', {text: 'Each switch on its own, against its baseline value'}));
  c2.appendChild(desc('Bars show the average change in the chosen metric when only that one switch is changed and everything else stays the same (matched pairs). Green is better. The number at the end is the share of pairs where the switch helped.'));
  const h = el('div'); c2.appendChild(h); r.appendChild(c2); effectBars(h);
}
function permTable(rows) {
  const t = el('table'); const sws = A().switches; t.appendChild(el('thead', {html: '<tr><th class="l">#</th>' + sws.map(k => `<th class="l">${S[k].label}</th>`).join('') + ['return', 'profit_after_tax', 'avg_year', 'first_year', 'last_year', 'sharpe', 'mdd', 'fees_pct', 'eff_n'].map(k => `<th>${MET[k][0]}</th>`).join('') + '<th>Beats baseline (Sharpe)</th><th>Median Deflated Sharpe</th></tr>'}));
  const tb = el('tbody'); rows.forEach((p, i) => { const tr = el('tr', {html: `<td class="l">${p._b ? 'base' : i}</td>` + sws.map(k => `<td class="l${String(p.perm[k]) === String(S[k].baseline) ? ' sub' : ''}">${vl(k, p.perm[k])}</td>`).join('') + ['return', 'profit_after_tax', 'avg_year', 'first_year', 'last_year', 'sharpe', 'mdd', 'fees_pct', 'eff_n'].map(k => `<td>${fm(k, p[k])}</td>`).join('') + `<td>${fmt(p.beats_sharpe, 'pct')}</td><td>${fmt(p.dsr_median, 'pct')}</td>`}); if (p._b) tr.style.background = '#1d2a3a'; tb.appendChild(tr); }); t.appendChild(tb); return t;
}
function effectBars(host) {
  const m = ST.m, eff = A().effects.filter(e => e[m] && e[m].mean !== null); host.innerHTML = '';
  const w = Math.max(700, host.clientWidth || 900), rowh = 26, mg = {l: 300, r: 90, t: 8, b: 22}, h = mg.t + mg.b + rowh * eff.length;
  const svg = sv('svg', {width: w, height: h, viewBox: `0 0 ${w} ${h}`}, host); const mx = Math.max(1e-9, ...eff.map(e => Math.abs(e[m].mean))), cx = mg.l + (w - mg.l - mg.r) / 2, sc = (w - mg.l - mg.r) / 2 / mx;
  sv('line', {x1: cx, x2: cx, y1: mg.t, y2: h - mg.b, stroke: '#555'}, svg);
  eff.forEach((e, i) => { const y = mg.t + i * rowh, v = e[m].mean, good = MET[m][2] === 0 ? null : MET[m][2] * v > 0; sv('text', {x: mg.l - 8, y: y + 17, 'text-anchor': 'end', text: S[e.switch].label + ': ' + vl(e.switch, e.value)}, svg);
    const r = sv('rect', {x: Math.min(cx, cx + v * sc), width: Math.abs(v * sc), y: y + 4, height: 16, fill: good === null ? '#4da3ff' : good ? '#3fb97f' : '#e5534b', opacity: .8}, svg);
    sv('text', {x: v >= 0 ? cx + v * sc + 6 : cx + v * sc - 6, y: y + 17, 'text-anchor': v >= 0 ? 'start' : 'end', text: dfm(m, v) + (e[m].wins !== null ? ' · ' + (e[m].wins * 100).toFixed(0) + '% help' : '')}, svg);
    r.onmousemove = ev => showTip(ev, `<b>${S[e.switch].label}: ${vl(e.switch, e.value)}</b> vs ${vl(e.switch, e.baseline)}<br>mean ${dfm(m, e[m].mean)} · median ${dfm(m, e[m].median)}<br>helped in ${e[m].wins === null ? '–' : (e[m].wins * 100).toFixed(0) + '%'} of ${e.pairs} matched pairs`); r.onmouseleave = hideTip; });
}
function effects() {
  const r = $('#t-effects'); r.innerHTML = ''; const m = ST.m;
  const c = el('div', {class: 'card'}); c.appendChild(el('h2', {text: 'Paired effect of every switch value: ' + MET[m][0]}));
  c.appendChild(desc('Each row compares a switch value with the baseline value of the same switch, on the very same base variant and the same other switches, so nothing but that one switch differs. "Mean" is the average change, "median" the typical one, and "helped in" the share of those pairs where the metric got better (for fee drag, lower is better; for the Deflated Sharpe it is the chance the Sharpe ratio is more than luck).'));
  const t = el('table'); t.appendChild(el('thead', {html: '<tr><th class="l">Switch</th><th class="l">Value</th><th class="l">Baseline</th><th>Pairs</th><th>Unchanged</th><th>Mean change</th><th>Median change</th><th>Helped in</th></tr>'})); const tb = el('tbody');
  A().effects.forEach(e => { const x = e[m]; tb.appendChild(el('tr', {html: `<td class="l">${S[e.switch].label}</td><td class="l">${vl(e.switch, e.value)}</td><td class="l sub">${vl(e.switch, e.baseline)}</td><td>${e.pairs}</td><td>${e.same === null ? '–' : (e.same * 100).toFixed(0) + '%'}</td><td class="${clsd(m, x.mean)}">${dfm(m, x.mean)}</td><td class="${clsd(m, x.median)}">${dfm(m, x.median)}</td><td>${x.wins === null ? '–' : (x.wins * 100).toFixed(0) + '%'}</td>`})); });
  t.appendChild(tb); c.appendChild(t); r.appendChild(c);
  const c2 = el('div', {class: 'card'}); c2.appendChild(el('h2', {text: 'The same, as a chart'})); c2.appendChild(desc('One bar per switch value: how much the chosen metric moves, on average, when that value replaces the baseline. A long green bar is a switch worth keeping; red is one that hurt.')); const h = el('div'); c2.appendChild(h); r.appendChild(c2); effectBars(h);
}
function inter() {
  const r = $('#t-inter'); r.innerHTML = ''; const a = A(), sw = a.switches; if (!ST.ia || !sw.includes(ST.ia)) { ST.ia = sw[0]; ST.ib = sw[1]; }
  const c = el('div', {class: 'card'}); c.appendChild(el('h2', {text: 'Two switches against each other: ' + MET[ST.m][0]})); c.appendChild(desc('Each cell is the average of the chosen metric over every permutation and base variant that has those two switch values (the other switches vary). Green is better. It shows whether two switches help together or only one of them matters.'));
  const ctl = el('div', {class: 'bar', style: 'margin:0 0 10px'}); const mk = (key) => { const s = el('select'); sw.forEach(k => s.appendChild(el('option', {value: k, text: S[k].label, ...(ST[key] === k ? {selected: 'selected'} : {})}))); s.onchange = () => { ST[key] = s.value; if (ST.ia === ST.ib) ST.ib = sw.find(k => k !== ST.ia); inter(); }; return s; };
  ctl.appendChild(el('span', {class: 'sub', text: 'Rows'})); ctl.appendChild(mk('ia')); ctl.appendChild(el('span', {class: 'sub', text: 'Columns'})); ctl.appendChild(mk('ib')); c.appendChild(ctl);
  const x = a.interactions.find(i => (i.a === ST.ia && i.b === ST.ib) || (i.a === ST.ib && i.b === ST.ia)), flip = x && x.a !== ST.ia;
  if (x) { const cells = x.cells.map(c => ({r: flip ? c.vb : c.va, c: flip ? c.va : c.vb, v: c[ST.m]})); const rs = [...new Set(cells.map(c => String(c.r)))], cs = [...new Set(cells.map(c => String(c.c)))], vs = cells.map(c => c.v).filter(v => v !== null), lo = Math.min(...vs), hi = Math.max(...vs);
    const col = v => { if (v === null) return '#222'; let t = (v - lo) / ((hi - lo) || 1); if (MET[ST.m][2] < 0) t = 1 - t; return `hsl(${8 + t * 112},55%,${28 + 10 * Math.abs(t - .5)}%)`; };
    const t = el('table', {class: 'hm'}); t.appendChild(el('thead', {html: '<tr><th class="l"></th>' + cs.map(v => `<th>${vl(ST.ib, v)}</th>`).join('') + '</tr>'})); const tb = el('tbody');
    rs.forEach(rv => tb.appendChild(el('tr', {html: `<td class="l">${vl(ST.ia, rv)}</td>` + cs.map(cv => { const cell = cells.find(c => String(c.r) === rv && String(c.c) === cv); return `<td style="background:${col(cell && cell.v)}">${cell ? fm(ST.m, cell.v) : '–'}</td>`; }).join('')}))); t.appendChild(tb); c.appendChild(t); }
  r.appendChild(c);
}
function perms() {
  const r = $('#t-perms'); r.innerHTML = ''; const a = A(), sw = a.switches; const c = el('div', {class: 'card'}); c.appendChild(el('h2', {text: 'All permutations'}));
  c.appendChild(desc('One row per combination of switch values, each the mean over all base variants (broker, starting cash, P, N). Pick a value to filter, click a column to sort. "Worst variant" is the lowest profit any base variant had, a sign of how fragile the combination is. "Median Deflated Sharpe" tells whether the Sharpe ratio stands out from what luck would give for this many tries.'));
  const ctl = el('div', {class: 'bar', style: 'margin:0 0 10px'}); sw.forEach(k => { const s = el('select'); s.appendChild(el('option', {value: '', text: S[k].label + ': any'})); S[k].values.filter(v => a.permutations.some(p => String(p.perm[k]) === String(v))).forEach(v => s.appendChild(el('option', {value: String(v), text: S[k].label + ': ' + vl(k, v), ...(String(ST.f[k]) === String(v) ? {selected: 'selected'} : {})}))); s.onchange = () => { ST.f[k] = s.value; perms(); }; ctl.appendChild(s); }); c.appendChild(ctl);
  let rows = a.permutations.filter(p => sw.every(k => !ST.f[k] || String(p.perm[k]) === ST.f[k])); const key = ST.sort, dir = MET[key] && MET[key][2] === -1 ? 1 : -1; rows = [...rows].sort((x, y) => dir * ((x[key] ?? -1e9) - (y[key] ?? -1e9)));
  const cols = ['return', 'profit_after_tax', 'avg_year', 'first_year', 'last_year', 'sharpe', 'mdd', 'fees_pct', 'eff_n', 'dsr']; const t = el('table');
  const th = el('tr', {html: '<th class="l">#</th>' + sw.map(k => `<th class="l">${S[k].label}</th>`).join('')}); cols.forEach(k => th.appendChild(el('th', {text: MET[k][0] + (ST.sort === k ? ' ▼' : ''), style: 'cursor:pointer', onclick: () => { ST.sort = k; perms(); }}))); th.appendChild(el('th', {text: 'Beats baseline (Sharpe)'})); th.appendChild(el('th', {text: 'Worst variant (profit)'})); t.appendChild(el('thead', {}, [th]));
  const tb = el('tbody'); rows.slice(0, 120).forEach((p, i) => { const tr = el('tr', {html: `<td class="l">${i + 1}</td>` + sw.map(k => `<td class="l${String(p.perm[k]) === String(S[k].baseline) ? ' sub' : ''}">${vl(k, p.perm[k])}</td>`).join('') + cols.map(k => `<td>${fm(k, k === 'dsr' ? p.dsr_median : p[k])}</td>`).join('') + `<td>${fmt(p.beats_sharpe, 'pct')}</td><td>${fmt(p.worst_profit, 'pct')}</td>`}); if (isBase(p.perm)) tr.style.background = '#1d2a3a'; tb.appendChild(tr); });
  t.appendChild(tb); c.appendChild(t); c.appendChild(el('div', {class: 'sub small', text: `showing ${Math.min(120, rows.length)} of ${rows.length}; the baseline row is shaded`})); r.appendChild(c);
}
function decay() {
  const r = $('#t-decay'); r.innerHTML = ''; const dc = D.decay[ST.u] || {}, names = Object.keys(dc); const c = el('div', {class: 'card'}); c.appendChild(el('h2', {text: 'How fast the score\'s information fades'}));
  c.appendChild(desc('For each horizon, the average rank correlation between the score known at a close and the return from the next open to the close that many sessions later (1 = perfect ordering, 0 = none). Where the line peaks is the holding period the score fits best; where it reaches zero the score has nothing more to say, so swapping less often than that adds no information. Values near zero everywhere mean a weak signal.'));
  const hs = Object.keys(dc[names[0]] || {}), w = 760, h = 300, mg = {l: 56, r: 20, t: 12, b: 34}; const host = el('div'); c.appendChild(host); const svg = sv('svg', {width: w, height: h}, host);
  const all = names.flatMap(n => hs.map(x => dc[n][x].ic)).filter(v => v !== null), lo = Math.min(0, ...all), hi = Math.max(0.001, ...all), X = i => mg.l + i * (w - mg.l - mg.r) / Math.max(1, hs.length - 1), Y = v => mg.t + (hi - v) / (hi - lo || 1) * (h - mg.t - mg.b);
  sv('line', {x1: mg.l, x2: w - mg.r, y1: Y(0), y2: Y(0), stroke: '#555'}, svg); hs.forEach((x, i) => sv('text', {x: X(i), y: h - 12, 'text-anchor': 'middle', text: x + ' d'}, svg)); [lo, (lo + hi) / 2, hi].forEach(v => sv('text', {x: mg.l - 6, y: Y(v) + 4, 'text-anchor': 'end', text: v.toFixed(3)}, svg));
  const COL = {price: '#4da3ff', news: '#e5934b', fin: '#3fb97f'}, NAME = {price: 'price score', news: 'price + news (generic words)', fin: 'price + news (finance words)'};
  names.forEach((n, k) => { const pts = hs.map((x, i) => [X(i), dc[n][x].ic === null ? null : Y(dc[n][x].ic), dc[n][x]]).filter(p => p[1] !== null); sv('polyline', {points: pts.map(p => p[0] + ',' + p[1]).join(' '), fill: 'none', stroke: COL[n], 'stroke-width': 2}, svg);
    pts.forEach(p => { const d = sv('circle', {cx: p[0], cy: p[1], r: 4, fill: COL[n]}, svg); d.onmousemove = e => showTip(e, `<b>${NAME[n]}</b><br>rank correlation ${p[2].ic.toFixed(4)}<br>t-stat ${p[2].t === null ? '–' : p[2].t.toFixed(1)} over ${p[2].n} sessions (overlapping, so optimistic)`); d.onmouseleave = hideTip; });
    sv('text', {x: w - mg.r - 4, y: mg.t + 14 + k * 14, 'text-anchor': 'end', text: NAME[n], fill: COL[n], style: 'fill:' + COL[n]}, svg); });
  r.appendChild(c);
}
function method() {
  const r = $('#t-method'); r.innerHTML = ''; const rows = SN.map(k => `<tr><td class="l">${S[k].label}</td><td class="l">${S[k].values.map(v => vl(k, v)).join(', ')}</td><td class="l">${vl(k, S[k].baseline)}</td></tr>`).join('');
  r.appendChild(el('div', {class: 'card', html: `<h2>The switches</h2><table><thead><tr><th class="l">Switch</th><th class="l">Values tried</th><th class="l">Baseline (the rule before)</th></tr></thead><tbody>${rows}</tbody></table>
<h3>What each does</h3><ul>
<li><b>Start phases averaged:</b> the swap dates fall on a grid that starts on day one, so a strategy can win or lose just from where its first swap landed (rebalance timing luck). With 4 phases the same strategy is run with its swap dates shifted by a quarter period each, and the four equity curves are averaged.</li>
<li><b>Rebalance band:</b> a kept company is trimmed only when it is this far above its target share (and only if the cash cannot fill the gaps and the order is worth its fee).</li>
<li><b>Shrink toward equal weight:</b> target shares move this far from score-proportional to equal, to avoid betting heavily on noisy scores (0.5 halfway, 1 equal weight).</li>
<li><b>Skip hot stocks:</b> a company whose last 5 sessions are in the top decile of the market is not bought (short-term reversal).</li>
<li><b>Volatility cash scaling:</b> when the SPY's 20-session volatility is above its usual level, the cash kept back rises from 10 % up to 50 % and holdings are trimmed toward it at the next swap date.</li>
<li><b>Buy/hold margin:</b> the swap is made only when the best outside company's score beats the sold company's by this many score spreads (1 or 2; 0.5 was tried first and almost never blocked a swap); otherwise the holding stays and nothing is sold. 0 is the plain forced swap.</li>
<li><b>Signal:</b> price only, or the price score plus the headlines' sentiment: with the stored generic word score, or with a compact finance word list written for this project (not the Loughran-McDonald dictionary). US only; Stockholm has no headlines.</li></ul>
<h3>How the numbers are made</h3><ul><li>Base variants: one broker per market (${Object.entries(D.markets).map(([u, b]) => MKT[u] + ': ' + b).join(', ')}), starting cash 10k, 20k, 30k SEK, P 14, 30, 45, 60, 100 days, N 4, 6, 8 or adaptive (3,000 SEK a company). Every permutation runs on all of them.</li><li>All profits are net of fees, with everything sold at the end. Profit after tax takes 30 % of a positive profit.</li><li><b>Deflated Sharpe:</b> the chance that a variant's Sharpe ratio exceeds the best you would expect from this many skill-less tries (Bailey and Lopez de Prado). Near 100 % means unlikely to be luck; near 50 % or below means no better than the best of random tries.</li><li>Effective number of holdings is 1 / sum of squared weights: 4 equal holdings give 4; one dominant holding pulls it toward 1.</li></ul>
<h3>Caveats</h3><ul><li>The scores come from models trained on data that includes the replay, so every level is optimistic; compare switches, not absolute profits.</li><li>News headlines start in 2024-11 for about 60 companies and cover all 411 only from 2026-07, so the news signals can only change the last years.</li><li>A clean test would retrain the models on data before a cut date and replay only after it; that is a training task and was not done here.</li><li>Switch effects are averages over this base grid, one broker per market; they may differ for other classes or sizes.</li></ul>`}));
}
renderBar(); show('summary');
</script></body></html>
"""
