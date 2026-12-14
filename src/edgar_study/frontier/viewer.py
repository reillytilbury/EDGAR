"""Serve a local, read-only replay of a frontier wave."""

import gzip
import json
import os
from collections import Counter, defaultdict
from contextlib import suppress
from graphlib import TopologicalSorter
from hashlib import sha256
from html import escape
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from math import cos, sin, sqrt
from textwrap import wrap
from urllib.parse import parse_qs, urlsplit

from edgar_study.frontier.complexity import fitted_rows, pareto_front
from edgar_study.frontier.complexity import probes as wave_probes
from edgar_study.frontier.seed import BASE, BASE_NAMES, BASELINE_ID, baseline_node

MODES = {
    "single_idea": "Single-idea frontier",
    "combination": "AND combination",
    "revisit": "Revisit",
    "anomaly_detour": "Anomaly detour",
    "independent_root": "Independent root",
}

LAYOUT = {
    "width": (145, 145),
    "drift": (390, 80),
    "width-drift": (165, 240),
    "tip": (590, 145),
    "offset": (845, 90),
    "peak-pair": (750, 260),
    "harmonic": (190, 350),
    "window": (560, 405),
    "blend": (870, 385),
    BASELINE_ID: (500, 305),
}

GRAPH_LIMIT = 12

STYLE = """
:root{color-scheme:dark;--bg:#101721;--fg:#edf4fc;--muted:#acbfd0;--panel:#182331;--line:#41546a;
--accent:#b7ecff;--active:#80e8cd;--grid:#263647;--node:#222f40;--node-line:#899aae;--node-sub:#bfd0e1;
--route:#657686;--route-node:#263647;--code:#c3e9de;--shell-line:#344759;--accent-2:#59d8c6}
body.light{color-scheme:light;--bg:#f5f7fa;--fg:#1b2530;--muted:#5b6b7c;--panel:#ffffff;--line:#c3ccd7;
--accent:#1c6a9c;--active:#0f7a68;--grid:#e1e6ec;--node:#ffffff;--node-line:#8da0b3;--node-sub:#48596a;
--route:#8da0b3;--route-node:#e7edf3;--code:#0f5c4d;--shell-line:#c3ccd7;--accent-2:#0f7a68}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--fg);font:13px system-ui,sans-serif}
main{max-width:1250px;margin:auto;padding:12px 20px;position:relative}
h1{font-size:19px;margin:0}h2{font-size:15px;margin:0}p,small{color:var(--muted)}
.bar{display:flex;align-items:center;flex-wrap:wrap;gap:8px;margin:7px 0}
a,.pill{color:var(--accent);padding:2px 4px;text-decoration:none}a:hover{text-decoration:underline}
a.active{color:var(--active);font-weight:700}.graph-shell{position:relative;border-block:1px solid var(--shell-line)}
.graph{display:block;width:100%;height:min(var(--graph-h),max(125px,calc(100dvh - 155px)))}
.node{cursor:grab;touch-action:none;outline:none}.node:active{cursor:grabbing}
.node rect{fill:var(--node);stroke:var(--node-line);stroke-width:1.5}
.node.current rect,.node:focus-visible rect{stroke:var(--accent);stroke-width:2.5}
.node text{fill:var(--fg);font-size:12px;font-weight:650;text-anchor:middle;pointer-events:none;user-select:none}
.node .sub{fill:var(--node-sub);font-size:10px;font-weight:400}.route path{fill:none;stroke:var(--route);stroke-width:1.5}
.route circle{fill:var(--route-node);stroke:var(--route)}.route text{fill:var(--fg);font-size:9px;text-anchor:middle}
button,select{font:inherit;color:var(--accent);background:var(--panel);border:1px solid var(--line);border-radius:6px;cursor:pointer;padding:4px 8px}
button:hover,select:hover{border-color:var(--active)}button:disabled{opacity:.45;cursor:default}
#play{min-width:74px;background:var(--active);color:var(--bg)}#step{flex:1;max-width:none;min-width:90px}
#family{max-width:220px}.tip{color:var(--muted)}.bar strong{font-variant-numeric:tabular-nums}
.inspector{position:absolute;right:0;top:0;width:min(360px,100%);max-height:100%;overflow:auto;z-index:1;
background:var(--panel);border:1px solid var(--line);border-radius:4px;padding:12px;overflow-wrap:anywhere}
.inspector>button{float:right;margin-left:8px}.probe{border-top:1px solid var(--line);margin-top:8px;padding-top:8px}
.tabs{display:flex;gap:14px;margin:6px 0 4px;align-items:center}.tabs a{font-weight:650}
.tabs [data-theme-toggle]{margin-left:auto}
.chart{margin:18px 0 6px}.chart h2{margin-bottom:6px}
.browser{display:flex;align-items:start;gap:12px;flex-wrap:wrap}
.cards:not([hidden]){flex:3 1 540px;display:grid;grid-template-columns:repeat(auto-fit,minmax(min(225px,100%),1fr));gap:8px}
.map{min-width:0;flex:3 1 540px}.viewport{overflow:auto;background:var(--panel);max-height:65dvh}
#overview{display:block;width:100%;height:60dvh}.vertex{fill:var(--node-line);cursor:pointer;stroke:var(--panel);stroke-width:2}
.vertex{fill:var(--family);transition:opacity .15s}.light .vertex{filter:brightness(.78)}
.vertex.pareto,.key{fill:var(--active);color:var(--active)}.vertex.pareto{stroke:var(--fg);stroke-width:2.5}
.node.pareto rect{stroke:var(--active);stroke-width:4}
.root-ring{fill:none;stroke:var(--family);stroke-width:2;pointer-events:none}
.vertex.faded + .root-ring{opacity:.15}
.vertex.current{stroke-dasharray:4 2;stroke-width:5}.viewport{cursor:grab;touch-action:none;border-radius:9px}
.root-name{fill:var(--fg);pointer-events:none;text-anchor:middle;paint-order:stroke;stroke:var(--panel);stroke-width:.3em}
.batch-fit{border-top:1px solid var(--line);padding:8px 0;color:var(--muted)}
.vertex.current,.vertex.linked{stroke:var(--accent);stroke-width:3}
.vertex:is(.chosen,:focus-visible,:hover){stroke:var(--fg);stroke-width:4;outline:none}
.vertex.faded{opacity:.12}.connection{stroke:var(--route);opacity:.64;fill:none;pointer-events:none;stroke-width:1.5}
.connection.linked{stroke:var(--active);opacity:1;stroke-width:2}
#overview:has(.linked) .connection:not(.linked){opacity:.04}
#caption{display:block;padding:8px 0;overflow-wrap:anywhere}
.cards button{padding:12px;text-align:left;overflow-wrap:anywhere;color:var(--fg)}
.cards small{display:block;margin-top:6px}.cards button:is(:hover,.current){border-color:var(--active)}
.cards button[aria-pressed=true],.fit.active{background:var(--route-node);outline:2px solid var(--active)}
.browser .inspector{position:sticky;top:8px;flex:1 1 290px;max-height:80dvh}
@media(max-width:900px){.browser .inspector{order:-1;flex-basis:100%;max-height:40dvh}}
input[type=search]{font:inherit;max-width:100%;padding:6px;background:var(--panel);color:var(--fg);border:1px solid var(--line)}
.fit{padding:8px;margin:6px 0;border-radius:4px;border-top:1px solid var(--grid)}.fit.dim{opacity:.3}
.fit small{margin-left:12px}.fit strong{font-variant-numeric:tabular-nums}
.fit canvas,#diff canvas:not([hidden]){display:block;width:100%;height:125px}.neurons{display:flex;color:var(--muted)}
.shape svg{display:block;width:100%;max-height:145px;color:var(--accent-2)}
#diff{padding:8px;background:var(--panel)}#diff output{font-variant-numeric:tabular-nums}
.neurons span{flex:1;text-align:center}#formula{overflow-wrap:anywhere;min-width:0;flex:1}
.equation{display:block;max-width:100%;overflow:auto;color:var(--code);padding:8px 0}
math{font-size:19px;math-style:normal}math mi[mathvariant=normal]{font-family:serif}
.equation:focus{outline:1px solid var(--line)}.equation button{position:sticky;left:0;display:block;margin-bottom:6px;font-size:11px}
dialog{width:min(1100px,96vw);color:var(--fg);background:var(--panel);border:1px solid var(--line);border-radius:10px}
dialog::backdrop{background:#0009}dialog math{font-size:24px}dialog code{overflow-wrap:anywhere}
summary{cursor:pointer;padding:3px 0}code{color:var(--code);white-space:pre-wrap}input{accent-color:var(--accent-2);max-width:150px}
"""

MATH_SCRIPT = r"""
function typeset(host, source) {
  host.textContent = source;
  if (!source || source.length > 1200) return;
  const tokens = source.match(/\*\*|[<>]=|(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?|[A-Za-z_]\w*|\S/g) || [];
  const rank = {'<':1,'>':1,'<=':1,'>=':1,'+':2,'-':2,'*':3,'/':3,'**':5};
  const symbols = new Map(Object.entries({theta:'θ',pi:'π',alpha:'α',beta:'β',sigma:'σ',mu:'μ',phi:'φ',delta:'δ'}));
  function m(tag,...parts) {
    const node = document.createElementNS('http://www.w3.org/1998/Math/MathML',tag);
    node.append(...parts);
    return node;
  }
  const op = s => m('mo',({'*':'·','-':'−','<=':'≤','>=':'≥'})[s] || s);
  const group = x => m('mrow',op('('),x,op(')'));
  let pos = 0;
  function parse(min=1) {
    const token = tokens[pos++];
    let left;
    if (token === '-' || token === '+') left = m('mrow',op(token),parse(4));
    else if (token === '(' || tokens[pos] === '(' && /^[a-zA-Z_]/.test(token)) {
      if (token !== '(') pos++;
      const inner = parse();
      if (tokens[pos++] !== ')') throw Error();
      if (token === '(') left = group(inner);
      else if (token === 'sqrt') left = m('msqrt',inner);
      else if (token === 'abs') left = m('mrow',op('|'),inner,op('|'));
      else if (token === 'exp' && !inner.querySelector('mfrac,msup')) left = m('msup',m('mi','e'),inner);
      else left = m('mrow',m('mi',token),group(inner));
    } else if (token && /^[.\d]/.test(token)) left = m('mn',token);
    else if (token && /^[A-Za-z_]/.test(token)) {
      const match = token.match(/^(.+?)(?:_(.+)|(\d+))$/);
      const base = match ? match[1] : token;
      left = m('mi',symbols.get(base) || base);
      if (match) left = m('msub',left,m('mtext',match[2] || match[3]));
    } else throw Error();
    while (rank[tokens[pos]] >= min) {
      const sign = tokens[pos++];
      const right = parse(rank[sign] + (sign === '**' ? 0 : 1));
      if (sign === '/') left = m('mfrac',left,right);
      else if (sign === '**') left = m('msup',left.localName === 'msup' ? group(left) : left,right);
      else left = m('mrow',left,op(sign),right);
    }
    return left;
  }
  try {
    const math = m('math',parse());
    if (pos !== tokens.length) return;
    math.setAttribute('aria-label',source);
    host.classList.add('equation');
    host.replaceChildren(math);
    const button = document.createElement('button');
    button.textContent = 'Enlarge · source';
    button.onclick = () => {
      const dialog = document.createElement('dialog');
      const code = document.createElement('code'), close = document.createElement('button');
      const display = document.createElement('div');
      display.className = 'equation';
      display.append(math.cloneNode(true));
      code.textContent = source;
      close.textContent = 'Close';
      close.onclick = () => dialog.close();
      dialog.onclose = () => dialog.remove();
      dialog.append(close,display,code);
      document.body.append(dialog);
      dialog.showModal();
    };
    host.prepend(button);
  } catch {}
}
function renderMath(scope) {
  if (!scope) return;
  for (const code of scope.querySelectorAll('code:not(.equation)')) typeset(code,code.textContent);
}
"""

THEME_SCRIPT = """
document.addEventListener('click', event => {
  const themeButton = event.target.closest('[data-theme-toggle]');
  if (!themeButton) return;
  const next = themeButton.dataset.themeToggle;
  try { localStorage.setItem('frontier-theme', next); } catch {}
  const url = new URL(location.href);
  if (next === 'dark') url.searchParams.delete('theme'); else url.searchParams.set('theme', next);
  location.href = url;
});
try {
  const saved = localStorage.getItem('frontier-theme');
  const url = new URL(location.href);
  if (saved === 'light' && !url.searchParams.has('theme')) {
    url.searchParams.set('theme', saved);
    location.replace(url);
  }
} catch {}
"""

SCRIPT = """
const $ = (q, el = document) => el.querySelector(q);
const $$ = (q, el = document) => Array.from(el.querySelectorAll(q));
const storageKey = 'frontier-layout:' + $('main').dataset.layout;
let positions = new Map(), dragging, selected;
try { positions = new Map(JSON.parse(localStorage.getItem(storageKey) || '[]')); } catch {}
function save() {
  try { localStorage.setItem(storageKey, JSON.stringify([...positions])); } catch {}
}
function setPosition(node, x, y) {
  node.setAttribute('transform', `translate(${x},${y})`);
  node.dataset.x = x;
  node.dataset.y = y;
}
function edge([x, y], [tx, ty], w, h, pad = 0) {
  const dx = tx - x, dy = ty - y;
  const scale = Math.min(1, 1 / Math.max(Math.abs(dx) / (w + pad), Math.abs(dy) / (h + pad)));
  return [x + dx * scale, y + dy * scale];
}
function drawArrows() {
  const nodes = new Map($$('.node').map(n => [n.dataset.node, [+n.dataset.x, +n.dataset.y]]));
  for (const route of $$('.route')) {
    const child = nodes.get(route.dataset.child);
    const paths = $$('path[data-parent]', route);
    const parents = paths.map(path => nodes.get(path.dataset.parent));
    if (parents.length === 1) {
      const [parent] = parents;
      paths[0].setAttribute('d', `M${edge(parent, child, 96, 34)} L${edge(child, parent, 96, 34, 3)}`);
      continue;
    }
    const center = parents.reduce(([x, y], [px, py]) => [x + px / parents.length, y + py / parents.length], [0, 0]);
    let dx = center[0] - child[0], dy = center[1] - child[1];
    if (!dx && !dy) dy = -1;
    const len = Math.hypot(dx, dy), offset = +route.dataset.offset;
    const anchor = [child[0] + dx / len * 160 - dy / len * offset, child[1] + dy / len * 125 + dx / len * offset];
    const joint = edge(child, anchor, 96, 34, 33);
    paths.forEach((path, i) => path.setAttribute('d',
      `M${edge(parents[i], joint, 96, 34)} L${edge(joint, parents[i], 12, 12)}`));
    $('.joint', route).setAttribute('transform', `translate(${joint})`);
    $('[data-out]', route).setAttribute('d', `M${edge(joint, child, 12, 12)} L${edge(child, joint, 96, 34, 3)}`);
  }
}
function applyLayout() {
  for (const node of $$('.node')) {
    setPosition(node, ...(positions.get(node.dataset.node) || [+node.dataset.homeX, +node.dataset.homeY]));
  }
  drawArrows();
}
async function preview(item) {
  if (!item) return;
  const host = $('.shape',item.closest('.inspector')), fit = item.dataset.equationId;
  if (host.dataset.fit === fit) return;
  host.dataset.fit = fit;
  host.textContent = 'Loading curve…';
  try {
    const response = await fetch(($('main').dataset.base || '') + '/curve?fit='+fit);
    if (!response.ok) throw Error();
    const {label,y} = await response.json();
    if (host.dataset.fit !== fit) return;
    const lo = Math.min(...y), hi = Math.max(...y);
    const points = y.map((v,i) => `${8+284*i/(y.length-1)},${101-92*(v-lo)/(hi-lo || 1)}`);
    host.innerHTML = `<svg viewBox="0 0 300 124" role="img" aria-label="Predicted response by direction">
      <polyline points="${points.join(' ')}" fill="none" stroke="currentColor" stroke-width="2"/>
      <g fill="currentColor" font-size="11"><text x="6" y="119">0°</text><text x="138" y="119">180°</text>
      <text x="269" y="119">360°</text></g></svg>`;
    host.append(`${label} · ${lo.toFixed(2)} to ${hi.toFixed(2)}`);
  } catch {
    if (host.dataset.fit === fit) host.textContent = 'Curve unavailable for this equation.';
  }
}
document.addEventListener('toggle', e => {
  if (e.target.open && e.target.matches('details[data-score]')) preview(e.target);
},true);
function inspect(id, expanded = new Set()) {
  const detail = $$('.inspector').find(el => el.dataset.ideaDetail === id);
  for (const el of $$('.inspector')) el.hidden = el !== detail;
  selected = detail?.dataset.ideaDetail;
  emphasize(selected);
  for (const card of $$('[data-card]:not([hidden])')) card.setAttribute('aria-pressed', card.dataset.card === selected);
  if (detail) for (const item of $$('details', detail)) item.open ||= expanded.has(item.dataset.equationId);
  if (detail) {
    renderMath(detail);
    const fits = $$('details[data-score]',detail);
    preview(fits.find(el => el.open) || fits.sort((a,b) => a.dataset.score-b.dataset.score)[0]);
  }
}
let query = '', page = 0, cardsMode = false, zoom = 1, family = '', pan;
document.addEventListener('pointerdown', e => {
  const view = e.target.closest('.viewport');
  if (!view || e.target.closest('.vertex') || e.button !== 0) return;
  view.setPointerCapture(e.pointerId);
  pan = {view,x:e.clientX+view.scrollLeft,y:e.clientY+view.scrollTop};
});
document.addEventListener('pointermove', e => {
  if (pan) pan.view.scrollTo(pan.x-e.clientX,pan.y-e.clientY);
});
document.addEventListener('lostpointercapture', () => { pan = undefined; });
function emphasize(id) {
  if (!$('#overview')) return;
  const linked = new Set();
  for (const edge of $$('.connection')) {
    const active = edge.dataset.from === id || edge.dataset.to === id;
    edge.classList.toggle('linked', active);
    if (active) { linked.add(edge.dataset.from); linked.add(edge.dataset.to); }
  }
  for (const v of $$('.vertex')) {
    v.classList.toggle('linked',linked.has(v.dataset.vertex));
    v.classList.toggle('chosen',v.dataset.vertex === id);
    if (v.dataset.vertex === id) $('#caption').textContent = v.textContent;
  }
  if (!id) $('#caption').textContent = 'Ring: root · Dashed: current probe · Colour: founding idea · Hover for links, click for equations';
}
for (const type of ['pointerover','pointerout','focusin','focusout']) document.addEventListener(type, event => {
  if (event.target.matches('.vertex')) emphasize(type.endsWith('out') ? selected : event.target.dataset.vertex);
});
function sizeMap() {
  const svg = $('#overview');
  svg.style.width = `${zoom*100}%`;
  svg.style.height = `${zoom*60}dvh`;
}
function labelRoots() {
  const svg = $('#overview');
  if (!svg || !svg.clientWidth) return;
  const scale = svg.getScreenCTM().a;
  const bounds = svg.viewBox.baseVal;
  const points = $$('.vertex',svg).map(v => [Number(v.getAttribute('cx')), Number(v.getAttribute('cy'))]);
  const boxes = [];
  for (const label of $$('.root-name',svg)) {
    const x = Number(label.getAttribute('x')), y = Number(label.dataset.y);
    const w = label.textContent.length*3.4/scale, h = 8/scale;
    label.style.fontSize = `${11/scale}px`;
    label.style.display = 'none';
    for (const side of [1,-1]) {
      const cy = y + side*(20+h);
      if (x-w < bounds.x || x+w > bounds.x+bounds.width || cy-h < bounds.y || cy+h > bounds.y+bounds.height) continue;
      if (points.some(([px,py]) => Math.abs(x-px)<w+14 && Math.abs(cy-py)<h+14)) continue;
      if (boxes.some(([px,py,pw]) => Math.abs(x-px)<w+pw && Math.abs(cy-py)<2*h)) continue;
      boxes.push([x,cy,w]);
      label.setAttribute('y',cy+4/scale);
      label.style.display = '';
      break;
    }
  }
}
const mapObserver = new ResizeObserver(labelRoots);
function browse(jump) {
  mapObserver.disconnect();
  const input = $('#ideas');
  if (!input) return;
  if (jump !== undefined) query = family = '';
  input.value = query;
  $('#family').value = family;
  if ($('#family').selectedIndex < 0) $('#family').value = family = '';
  const cards = $$('[data-card]');
  const matches = cards.filter(c => (!family || c.dataset.family === family) &&
    (c.dataset.card + ' ' + c.textContent).toLowerCase().includes(query.toLowerCase()));
  const ids = new Set(matches.map(c => c.dataset.card));
  for (const v of $$('.vertex')) v.classList.toggle('faded',!ids.has(v.dataset.vertex));
  $('.cards').hidden = !cardsMode;
  $('.map').hidden = cardsMode;
  $('#view').textContent = cardsMode ? 'Whole graph' : 'Browse cards';
  for (const b of $$('#back,#more')) b.hidden = !cardsMode;
  for (const b of $$('[data-zoom]')) b.hidden = cardsMode;
  sizeMap();
  mapObserver.observe($('#overview'));
  for (const label of $$('.root-name')) label.style.opacity = ids.has(label.dataset.root) ? 1 : .12;
  emphasize(selected);
  const size = 24;
  if (jump !== undefined) page = Math.floor(matches.findIndex(c => c.dataset.card === jump) / size);
  page = Math.max(0, Math.min(page, Math.ceil(matches.length / size) - 1));
  const start = page * size;
  for (const card of cards) card.hidden = true;
  for (const card of matches.slice(start, start + size)) {
    card.hidden = false;
    card.setAttribute('aria-pressed', card.dataset.card === selected);
  }
  $('#range').textContent = matches.length ? `${start+1}–${Math.min(start+size,matches.length)} of ${matches.length}` : 'No matching ideas';
  if (!cardsMode) $('#range').textContent = `${matches.length} of ${cards.length} ideas`;
  $('#back').disabled = !page;
  $('#more').disabled = start + size >= matches.length;
}
document.addEventListener('input', event => {
  if (event.target.id !== 'ideas') return;
  query = event.target.value;
  page = 0;
  inspect();
  browse();
});
function point(event, svg) {
  return new DOMPoint(event.clientX, event.clientY).matrixTransform(svg.getScreenCTM().inverse());
}
document.addEventListener('pointerdown', event => {
  const node = event.target.closest('.node');
  if (!node || !event.isPrimary || event.button !== 0) return;
  const svg = node.ownerSVGElement;
  const start = point(event, svg);
  dragging = {node, svg, start, x: +node.dataset.x, y: +node.dataset.y, id: event.pointerId, moved: false};
  node.setPointerCapture(event.pointerId);
});
document.addEventListener('pointermove', event => {
  if (dragging?.id !== event.pointerId) return;
  const {node, svg, start, x, y} = dragging;
  const p = point(event, svg), dx = p.x - start.x, dy = p.y - start.y;
  if (!dragging.moved && Math.hypot(dx, dy) < 4) return;
  dragging.moved = true;
  const rect = svg.viewBox.baseVal;
  setPosition(node, Math.max(96, Math.min(rect.width - 96, x + dx)),
    Math.max(34, Math.min(rect.height - 34, y + dy)));
  drawArrows();
});
function finishDrag(event) {
  if (dragging?.id !== event.pointerId) return;
  const {node, moved} = dragging;
  dragging = undefined;
  if (moved) {
    positions.set(node.dataset.node, [+node.dataset.x, +node.dataset.y]);
    save();
  } else if (event.type === 'pointerup') {
    inspect(node.dataset.node === selected ? undefined : node.dataset.node);
  }
}
document.addEventListener('pointerup', finishDrag);
document.addEventListener('pointercancel', finishDrag);
document.addEventListener('keydown', event => {
  if (event.target.matches('.vertex') && ['Enter',' '].includes(event.key)) {
    event.preventDefault();
    inspect(event.target.dataset.vertex);
  }
  const node = event.target.closest('.node');
  if (node && ['Enter', ' '].includes(event.key)) {
    event.preventDefault();
    inspect(node.dataset.node);
    $(`.inspector:not([hidden]) button`)?.focus();
  }
  if (event.key === 'Escape' && selected) closeInspector();
});
function closeInspector() {
  const node = $$('.node,.vertex,[data-card]').find(el =>
    (el.dataset.node ?? el.dataset.vertex ?? el.dataset.card) === selected && el.getClientRects().length);
  inspect();
  node?.focus();
}
document.addEventListener('click', event => {
  const button = event.target.closest('button');
  if (button?.id === 'view') { cardsMode = !cardsMode; browse(selected); }
  if (button?.hasAttribute('data-zoom')) {
    const view = $('.viewport'), ratio = zoom;
    const x = view.scrollLeft + view.clientWidth/2, y = view.scrollTop + view.clientHeight/2;
    zoom = Math.max(1,Math.min(8,zoom * Number(button.dataset.zoom)));
    sizeMap();
    view.scrollTo(x*zoom/ratio-view.clientWidth/2,y*zoom/ratio-view.clientHeight/2);
  }
  const vertex = event.target.closest('.vertex');
  if (vertex) inspect(vertex.dataset.vertex === selected ? undefined : vertex.dataset.vertex);
  if (button?.matches('#back,#more')) {
    page += button.id === 'back' ? -1 : 1;
    inspect();
    browse();
  }
  if (button?.hasAttribute('data-card')) inspect(button.dataset.card === selected ? undefined : button.dataset.card);
  if (button?.hasAttribute('data-jump')) {
    browse(button.dataset.jump);
    inspect(button.dataset.jump);
    $('.inspector:not([hidden])').scrollTop = 0;
    $(cardsMode ? '.cards button[aria-pressed=true]' : '.vertex.chosen').focus();
    if (button.dataset.rank) {
      const fit = $(`.inspector:not([hidden]) details[data-rank="${button.dataset.rank}"]`);
      if (fit) {
        fit.open = true;
        preview(fit);
        fit.scrollIntoView({block:'nearest'});
      }
    }
  }
  if (event.target.closest('[data-reset]')) {
    positions.clear();
    save();
    applyLayout();
  }
  if (event.target.closest('[data-close]')) closeInspector();
});
let playing = false, speed = 1, timer, request;
function controls() {
  if (!$('#play')) return;
  $('#play').textContent = playing ? 'Ⅱ Pause' : '▶ Play';
  $('#speed').value = String(speed);
}
function schedule() {
  clearTimeout(timer);
  controls();
  if (playing) timer = setTimeout(advance,1000/speed);
  else if ($('main').dataset.live === 'true') timer = setTimeout(() => refresh(null),2000);
}
function advance() {
  const step = $('#step');
  refresh(+step.value >= +step.max ? 0 : +step.value+1);
}
function seek(step) {
  playing = false;
  refresh(step);
}
document.addEventListener('change', event => {
  const el = event.target;
  if (el.id === 'step') seek(+el.value);
  if (el.id === 'speed') { speed = +el.value; schedule(); }
  if (el.id === 'family') { family = el.value; page = 0; inspect(); browse(); }
});
document.addEventListener('click', event => {
  const button = event.target.closest('button');
  if (button?.id === 'play') {
    playing = !playing;
    request?.abort();
    if (playing) advance(); else schedule();
  }
  if (button?.hasAttribute('data-seek')) seek(button.dataset.seek === 'live' ? null : +button.dataset.seek);
});
async function refresh(step) {
  clearTimeout(timer);
  request?.abort();
  const controller = request = new AbortController();
  controls();
  const current = $('main');
  const url = new URL(location.href);
  if (step === null) url.searchParams.delete('step'); else url.searchParams.set('step', step);
  const params = new URLSearchParams(url.search);
  params.set('fragment',1);
  params.set('theme',document.body.className);
  if (step === null && current.dataset.live === 'true') params.set('since',current.dataset.snapshot);
  try {
    const response = await fetch((current.dataset.base || '') + '/?' + params, {cache:'no-store', signal:controller.signal});
    if (!response.ok) throw Error();
    if (response.status !== 204) {
      const doc = new DOMParser().parseFromString(await response.text(), 'text/html');
      const fresh = $('main', doc);
      if (fresh && !dragging && !pan && !controller.signal.aborted) {
        const panel = $('.inspector:not([hidden])', current);
        const expanded = new Set($$('details[open]', panel || current).map(el => el.dataset.equationId));
        const top = panel?.scrollTop || 0;
        const searching = document.activeElement === $('#ideas');
        const viewport = $('.viewport');
        current.replaceWith(fresh);
        renderMath($('.batch-fit'));
        history.replaceState(null,'',url);
        browse();
        if (viewport) $('.viewport')?.scrollTo(viewport.scrollLeft, viewport.scrollTop);
        if (searching) $('#ideas')?.focus();
        applyLayout();
        inspect(selected, expanded);
        const detail = $('.inspector:not([hidden])');
        if (detail) detail.scrollTop = top;
        if (playing && +$('#step').value >= +$('#step').max) playing = false;
      }
    }
  } catch {
    if (controller.signal.aborted) return;
    playing = false;
    if ($('#play')) $('#play').title = 'Frame unavailable. Try again.';
  }
  if (!controller.signal.aborted) schedule();
}
applyLayout();
renderMath($('.batch-fit'));
browse();
schedule();
"""


def _layout(catalog):
    height = max(460, 100 * ((len(catalog) + 3) // 4))
    positions = {node: LAYOUT[node] for node in catalog if node in LAYOUT}
    for node in catalog:
        if node in positions:
            continue
        candidates = (
            (110 + (i * 233) % 781, 42 + (i * 137) % (height - 84)) for i in range(len(catalog) * 24 + 48)
        )
        positions[node] = max(
            candidates,
            key=lambda pos: min(
                (max(abs(pos[0] - x) / 205, abs(pos[1] - y) / 78) for x, y in positions.values()),
                default=0,
            ),
        )
    return positions, height


def _label(idea):
    return idea.get("label") or idea["text"]


def _family_layout(graph):
    """Place descendants near their primary parent, reserving a clear disc around every idea."""
    parents = {
        key: list(dict.fromkeys(p for route in idea["routes"] for p in route if p in graph))
        for key, idea in graph.items()
    }
    positions, families, hues = {}, {}, {}
    buckets = defaultdict(list)
    spacing = 38
    order = list(graph)
    indices = {key: i for i, key in enumerate(order)}
    if any(indices[p] >= indices[key] for key in order for p in parents[key]):
        order = TopologicalSorter(parents).static_order()
    for key in order:
        if parents[key]:
            parent = parents[key][0]
            families[key] = families[parent]
            cx, cy = positions[parent]
        else:
            families[key] = key
            i = len(hues)
            hues[key] = (210 + i * 137) % 360
            cx, cy = 245 * sqrt(i) * cos(i * 2.4), 135 * sqrt(i) * sin(i * 2.4)
        angle = int(sha256(key.encode()).hexdigest()[:4], 16) / 10430
        i = 0
        while True:
            radius = spacing * sqrt(i)
            x, y = round(cx + radius * 1.38 * cos(angle)), round(cy + radius * sin(angle))
            a, b = x // spacing, y // spacing
            if all(
                (x - px) ** 2 + (y - py) ** 2 >= spacing**2
                for u in range(a - 1, a + 2)
                for v in range(b - 1, b + 2)
                for px, py in buckets.get((u, v), ())
            ):
                positions[key] = (x, y)
                buckets[a, b].append((x, y))
                break
            angle += 2.4
            i += 1
    left = min(x for x, _ in positions.values()) - 30
    top = min(y for _, y in positions.values()) - 30
    return {key: (x - left, y - top) for key, (x, y) in positions.items()}, families, hues


def _overview(nodes, parents, best, current, frontier, positions, families, hues):
    xs, ys = zip(*(positions[k] for k in nodes), strict=True)
    width, height = max(380, max(xs) - min(xs) + 70), max(220, max(ys) - min(ys) + 70)
    left, top = (min(xs) + max(xs) - width) // 2, (min(ys) + max(ys) - height) // 2
    vertices, edges, labels = [], [], []
    for key in nodes:
        x, y = positions[key]
        for parent in parents[key]:
            px, py = positions[parent]
            edges.append(
                f'<path class="connection" data-from="{escape(parent)}" data-to="{escape(key)}" '
                f'd="M{px} {py} L{x} {y}"/>'
            )
        classes = "vertex" + (" pareto" if key in frontier else "") + (" current" if key == current else "")
        family = families[key]
        label = f"{_label(nodes[key])} · {_metrics_line(best.get(key))}"
        if family != key and family in nodes:
            label += f" · From {_label(nodes[family])}"
        else:
            label += " · Root"
        if key in frontier:
            label += " · Pareto " + ", ".join(frontier[key])
        style = f' style="--family:hsl({hues[family]} 63% 68%)"'
        vertices.append(
            f'<circle class="{classes}" data-vertex="{escape(key)}" cx="{x}" cy="{y}" '
            f'r="{13 if key in frontier else 10}"{style} tabindex="0" role="button"><title>{escape(label)}</title></circle>'
        )
        if family == key:
            vertices.append(f'<circle class="root-ring" transform="translate({x} {y})" r="17"{style}/>')
            name = " ".join(_label(nodes[key]).split()[:3])
            labels.append(
                f'<text class="root-name" data-root="{escape(key)}" x="{x}" data-y="{y}">{escape(name[:32])}</text>'
            )
    return (
        '<div class="map"><div class="viewport">'
        f'<svg id="overview" viewBox="{left} {top} {width} {height}" aria-label="Whole prerequisite graph">'
        + "".join(edges + vertices + labels)
        + '</svg></div><span id="caption"></span></div>'
    )


def _browser(nodes, counts, best, current, frontier, graph):
    positions, families, hues = _family_layout(graph)
    children = defaultdict(dict)
    parents_by_node = {key: {} for key in nodes}
    routes = defaultdict(list)
    cards = []

    def link(key):
        return f'<button data-jump="{escape(key)}">{escape(_label(nodes[key]))}</button>'

    for key, idea in nodes.items():
        for route in idea["routes"]:
            if route and all(parent in nodes for parent in route):
                routes[key].append(" AND ".join(map(link, route)))
                for parent in route:
                    children[parent][key] = link(key)
                    parents_by_node[key][parent] = None
    links = {}
    for key in reversed(nodes):
        parents = " OR ".join(routes[key]) or "Root"
        links[key] = f"<p>Requires: {parents}</p>"
        if children[key]:
            links[key] += (
                f"<details><summary>Leads to {len(children[key])} ideas</summary>{' '.join(children[key].values())}</details>"
            )
        cards.append(
            f'<button data-card="{escape(key)}" data-family="{escape(families[key])}" class="{"current" if key == current else ""}" hidden>'
            f"<strong>{escape(_label(nodes[key]))}</strong>{' · ' + ', '.join(frontier[key]) if key in frontier else ''}"
            f"<small>{escape(key)} · {counts[key]} equations</small>"
            f"<small>{_metrics_line(best.get(key))}</small></button>"
        )
    sizes = Counter(families[k] for k in nodes)
    options = "".join(
        f'<option value="{escape(k)}">{escape(_label(nodes[k]))} ({sizes[k]})</option>'
        for k in hues
        if k in nodes
    )
    controls = (
        '<div class="bar"><input type="search" id="ideas" aria-label="Find ideas" placeholder="Search ideas or IDs">'
        f'<select id="family" aria-label="Founding idea"><option value="">All families</option>{options}</select>'
        '<button id="view">Browse cards</button>'
        '<button data-zoom="2" aria-label="Zoom in">+</button><button data-zoom=".5" aria-label="Zoom out">−</button>'
        '<button id="back">‹ Previous ideas</button><span id="range" aria-live="polite"></span>'
        '<button id="more">More ideas ›</button>'
        + (f'<button data-jump="{escape(current)}">Latest probe</button>' if current in nodes else "")
        + "</div>"
    )
    overview = _overview(nodes, parents_by_node, best, current, frontier, positions, families, hues)
    return controls, overview + '<div class="cards" hidden>' + "".join(cards) + "</div>", links


def _graph(nodes, counts, best, current, frontier):
    positions, height = _layout(nodes)
    edges, cards = [], []
    for node, idea in nodes.items():
        x, y = positions[node]
        routes = idea["routes"]
        for i, route in enumerate(routes):
            if not all(p in nodes for p in route):
                continue
            label = escape(" + ".join(_label(nodes[p]) for p in route) + " → " + _label(idea))
            edges.append(
                f'<g class="route" data-child="{escape(node)}" data-offset="{40 * (i - (len(routes) - 1) / 2)}">'
                f"<title>{label}</title>"
            )
            marker = ' marker-end="url(#arrow)"'
            for parent in route:
                edges.append(f'<path data-parent="{escape(parent)}"{marker}/>')
            if len(route) > 1:
                edges.append(
                    f'<path data-out=""{marker}/><g class="joint"><circle r="12"/><text y="3">AND</text></g>'
                )
            edges.append("</g>")
        title = _label(idea)
        lines = wrap(title, width=29, max_lines=3, placeholder="…")
        labels = "".join(
            f'<text y="{13 * (i - (len(lines) - 1) / 2) - 6}">{escape(line)}</text>'
            for i, line in enumerate(lines)
        )
        count = counts[node]
        summary = f"{count} equation{'s' if count != 1 else ''}"
        if node in frontier:
            summary += " · Pareto " + ", ".join(frontier[node])
        metrics = _metrics_line(best.get(node))
        cards.append(
            f'<g class="node{" current" if node == current else ""}{" pareto" if node in frontier else ""}" data-node="{escape(node)}" '
            f'data-equations="{count}" data-home-x="{x}" data-home-y="{y}" '
            f'transform="translate({x},{y})" tabindex="0" role="button" '
            f'aria-label="{escape(title)}: {summary}; {metrics}">'
            f"<title>{escape(idea['text'])} {summary}. MSE is unpenalized and measured on held-out trials.</title>"
            '<rect width="192" height="68" x="-96" y="-34" rx="5"/>'
            f'{labels}<text class="sub" y="25">{metrics}</text></g>'
        )
    return (
        f'<svg class="graph" style="--graph-h:{height}px" viewBox="0 0 1000 {height}" '
        'role="group" aria-label="Draggable prerequisite graph">'
        '<defs><marker id="arrow" viewBox="0 0 8 8" refX="7" refY="4" markerWidth="6" markerHeight="6" '
        'orient="auto"><path d="M0 0L8 4L0 8Z" style="fill:context-stroke"/></marker></defs>'
        + "".join(edges + cards)
        + "</svg>"
    )


def _equation(candidate):
    if candidate.get("equation"):
        return candidate["equation"]
    proposal = candidate.get("proposal")
    if isinstance(proposal, dict) and candidate.get("status") in {"fitted", "duplicate", "fit_failed"}:
        return proposal.get("equation")
    return None


def _mode(event):
    legacy = {"root": "independent_root", "detour": "anomaly_detour"}
    fallback = "combination" if event.get("parents") else legacy.get(event.get("lane"), "single_idea")
    return MODES.get(event.get("mode", fallback), MODES[fallback])


def _score_label(metrics, reason=""):
    score = (metrics or {}).get("score")
    if isinstance(score, (float, int)):
        if "paper_score" in metrics:
            return f"Complexity score: {score:.6g} · C {metrics['complexity']:.3f} · Paper score: {metrics['paper_score']:.6g}"
        return f'<span title="Penalized exploration fit score; lower is better">Fit score: {score:.6g}</span>'
    return f"No fit score ({escape(reason)})" if reason else "No fit score"


def _metrics_line(metrics):
    if not metrics or not all(key in metrics for key in ("score", "mse", "parameters")):
        return "Score — · MSE — · params —"
    return f"Score {metrics['score']:.5g} · MSE {metrics['mse']:.5g} · {metrics['parameters']} params"


def _metrics_detail(metrics):
    if metrics and "mse" in metrics and "parameters" in metrics:
        train = metrics.get("training_mse")
        train_text = f" · Training MSE: {train:.6g}" if train is not None else ""
        return f"<p>Held-out MSE: {metrics['mse']:.6g}{train_text} · Free parameters: {metrics['parameters']}</p>"
    return ""


def curve(wave, fit):
    """Evaluate a recorded fit on a full turn, with explicit provenance for older runs."""
    import numpy as np

    from edgar_study.frontier.grammar import compile_equation

    if fit == "seed":
        proposal = {"equation": BASE, "initial": dict.fromkeys(BASE_NAMES, 1)}
        metrics = wave["baseline_exploration"]
        name = "Double Gaussian"
    else:
        batch, index = map(int, fit.split("-"))
        if batch < 0 or index < 1:
            raise ValueError("Invalid fit.")
        if batch:
            candidate = wave["episodes"][batch - 1]["candidates"][index - 1]
            proposal, metrics = candidate["proposal"], candidate["metrics"]
            name = f"Batch {batch} · #{index}"
        else:
            proposal = wave["config"]["seed_ideas"][index - 1]
            metrics = wave["seed_metrics"][proposal["node"]]
            name = f"Seed #{index}"
    equation = compile_equation(proposal)
    if "example_parameters" in metrics:
        params, label = metrics["example_parameters"], "First exploration neuron"
    elif "mean_parameters" in metrics:
        params, label = metrics["mean_parameters"], "Mean parameters · illustrative"
    elif fit != "seed":
        params, label = equation.initial.values(), "Initial parameters · illustrative"
    else:
        raise ValueError("No recorded parameters.")
    y = np.asarray(equation.model(np.linspace(0, 2 * np.pi, 121), *params))
    if not np.isfinite(y).all():
        raise ValueError("Nonfinite curve.")
    return {"label": f"{name} · {label}", "y": y.tolist()}


def _inspector(node, idea, probes, reference, baseline_metrics, ranks, links=""):
    seed = idea.get("equation") if node == BASELINE_ID else None
    cards = (
        [
            '<details class="probe" data-equation-id="seed" data-score="0">'
            f"<summary>Starting equation · {_score_label(baseline_metrics)}</summary>"
            f"<code>{escape(seed)}</code>{_metrics_detail(baseline_metrics)}</details>"
        ]
        if seed
        else []
    )
    for batch, event in probes:
        equations = []
        for i, candidate in enumerate(event.get("candidates", []), event.get("seed_index", 1)):
            equation = _equation(candidate)
            label = f"Equation {i}"
            if candidate.get("source") == "retry":
                position = candidate.get("replaces")
                label = (
                    f"Replacement for proposal {position}" if position is not None else f"Retry equation {i}"
                )
            if candidate.get("status") == "invalid":
                proposal = candidate.get("proposal")
                rejected = proposal.get("equation") if isinstance(proposal, dict) else None
                source = f"<code>{escape(rejected)}</code>" if isinstance(rejected, str) else ""
                reason = escape(candidate.get("reason_code") or "invalid")
                error = escape(candidate.get("error") or "Invalid proposal.")
                equations.append(
                    f'<details data-equation-id="{batch}-{i}"><summary>{label} · Invalid</summary>'
                    f"{source}<p>{reason}: {error}</p></details>"
                )
                continue
            if not equation:
                continue
            reason = {"duplicate": "duplicate", "fit_failed": "fit failed"}.get(candidate.get("status"), "")
            score = _score_label(candidate.get("metrics"), reason)
            error = candidate.get("error")
            rank = ranks.get((batch, i))
            value = (candidate.get("metrics") or {}).get("score")
            attr = f' data-score="{float(value)}"' if value is not None else ""
            if rank:
                label = f'<strong class="key">{rank} · MSE {candidate["metrics"]["mse"]:.4f}</strong>'
            equations.append(
                f'<details data-equation-id="{batch}-{i}" data-rank="{rank or ""}"{attr}><summary>{label} · {score}</summary>'
                f"<code>{escape(equation)}</code>{_metrics_detail(candidate.get('metrics'))}"
                + (f"<p>{escape(error)}</p>" if error else "")
                + "</details>"
            )
        if event.get("error"):
            equations.append(f"<p>{escape(event['error'])}</p>")
        elif not equations:
            equations.append("<p>No equation recorded.</p>")
        title = f"Batch {batch} · {_mode(event)}" if batch else "Refitted starting equation"
        cards.append(f'<div class="probe"><strong>{title}</strong>{"".join(equations)}</div>')
    if reference and not any(
        reference["equation"] == _equation(c) for _, e in probes for c in e.get("candidates", [])
    ):
        cards.append(
            f"<p>Reference equation · {_score_label(reference.get('exploration'))}<br>"
            f"<code>{escape(reference['equation'])}</code></p>"
        )
    history = "".join(cards) or "<p>No probes yet.</p>"
    return (
        f'<aside class="inspector" data-idea-detail="{escape(node)}" aria-label="Idea details" hidden>'
        '<button type="button" data-close aria-label="Close idea details">Close</button>'
        f"<h2>{escape(_label(idea))}</h2><p>{escape(idea['text'])}</p>"
        '<small class="shape"></small>'
        f"{links}<small>{len(probes)} probe(s)</small>{history}</aside>"
    )


def _nav(active, theme="dark", step=None, base=""):
    """The tab bar shared by the frontier and charts pages, with the theme switch."""
    links = (("frontier", f"{base}/", "Frontier"), ("charts", f"{base}/charts", "Charts"))
    suffix = "" if step is None else f"?step={int(step)}"
    other = "light" if theme == "dark" else "dark"
    toggle_label = "Light mode" if theme == "dark" else "Dark mode"
    return (
        '<nav class="tabs" aria-label="Views">'
        + "".join(
            f'<a class="{"active" if key == active else ""}" href="{href}{suffix}">{label}</a>'
            for key, href, label in links
        )
        + f'<button type="button" data-theme-toggle="{other}">{toggle_label}</button></nav>'
    )


def _pareto_summary(front):
    count = len(front)
    ideas = len({row["node"] for row in front if row["node"] is not None})
    return (
        f"● {count} Pareto equation{'s' if count != 1 else ''} across {ideas} idea{'s' if ideas != 1 else ''}"
    )


def _pareto_figure(wave, charts=None, theme="dark"):
    """MSE against complexity for every fitted equation, with the Pareto frontier and baselines."""
    rows = list(fitted_rows(wave))
    front = pareto_front(rows)
    values = [row["mse"] for row in rows]
    baseline = (wave.get("baseline_exploration") or {}).get("mse", (charts or {}).get("double_gaussian_mse"))
    floor = min(values) - 0.002 if values else 0.0
    cap = (
        max(float(baseline) + 0.02, floor + 0.01)
        if baseline is not None
        else (sorted(values)[int(0.9 * (len(values) - 1))] if values else 1.0)
    )
    light = theme == "light"
    front_color = "#1b2530" if light else "#d7e3f0"
    shown = [row for row in rows if floor <= row["mse"] <= cap]
    above = [row for row in rows if row["mse"] > cap]

    def series(points, name, marker):
        return {
            "x": [row["complexity"] for row in points],
            "y": [min(cap, row["mse"]) for row in points],
            "name": name,
            "marker": marker,
        }

    traces = [
        series(shown, f"{len(rows)} fitted equations", {"size": 5, "color": "#2f6f9f", "opacity": 0.55})
    ]
    if above:
        traces.append(
            series(
                above,
                f"{len(above)} worse than {cap:.2f}",
                {"size": 6, "color": "#2f6f9f", "opacity": 0.4, "symbol": "triangle-up"},
            )
        )
    traces.append(
        series(front, f"Pareto frontier ({len(front)})", {"size": 7, "color": front_color})
        | {
            "mode": "lines+markers",
            "customdata": [row["equation"] for row in front],
            "text": [row["mse"] for row in front],
        }
    )
    reference = charts or {}
    edgar = reference.get("edgar_mse")
    references, colors = {}, {}
    for label, x, y, symbol, color, size in (
        (
            "double Gaussian",
            reference.get("double_gaussian_complexity"),
            baseline,
            "diamond",
            "#965500" if light else "#ffc857",
            15,
        ),
        (
            "EDGAR paper model",
            reference.get("edgar_complexity"),
            edgar,
            "star",
            "#bc354c" if light else "#ff8294",
            19,
        ),
    ):
        if y is None:
            continue
        references[label] = float(y)
        colors[label] = color
        if x is not None:
            traces.append(
                {
                    "x": [x],
                    "y": [float(y)],
                    "name": label,
                    "marker": {"size": size, "symbol": symbol, "color": color},
                }
            )
    return {
        "title": f"MSE from {floor:.3f} to {cap:.2f}, perfect at the top",
        "summary": _pareto_summary(front),
        "range": [cap, floor],
        "references": references,
        "colors": colors,
        "traces": traces,
    }


CHART_SCRIPT = """
const {traces, grid, range, references, colors} = JSON.parse(document.querySelector('#data').textContent);
const svg = document.querySelector('#pareto');
const rows = Array.from(document.querySelectorAll('.fit'));
const dots = new Map(), hidden = new Set();
const keys = grid.rows.map(r => Object.hasOwn(references, r.name) ? r.name : r.equation);
let selected;
function highlight(key) {
  for (const [id, dot] of dots) dot.classList.toggle('highlight', id === key);
}
function update() {
  const pair = diff ? diff.querySelectorAll('select') : [];
  const aIndex = pair[0]?.value ? +pair[0].value : -1;
  const bIndex = pair[1]?.value ? +pair[1].value : -1;
  rows.forEach((row, i) => {
    const active = selected && keys[i] === selected;
    row.hidden = hidden.has(keys[i]) || (diff && i !== aIndex && i !== bIndex);
    row.classList.toggle('active', !!active);
    row.classList.toggle('dim', !!selected && keys.includes(selected) && !active);
  });
  const item = grid.rows[keys.indexOf(selected)];
  const formula = document.querySelector('#formula');
  if (selected) {
    const paper = 'b+a1*exp(-0.5*(abs(d1)/s1)**p1)+a2*exp(-0.5*(abs(d2)/s2)**p2)';
    if (selected === 'EDGAR paper model') {
      typeset(formula,paper);
      formula.append('d₁ = wrap(θ − m), d₂ = wrap(θ − m − π − δ). Each width sᵢ uses its left value for dᵢ < 0 and its right value otherwise.');
    } else typeset(formula,item?.equation || selected);
    const score = item?.label || dots.get(selected)?.getAttribute('aria-label');
    if (score) formula.prepend(score);
    if (!item?.curves) formula.append(' · No saved neuron curves');
  } else formula.textContent = 'Select a frontier point or a row to compare fits.';
  document.querySelector('#clear').hidden = !selected;
  highlight(selected);
}
function select(key) {
  selected = key === selected ? undefined : key;
  const i = keys.indexOf(selected);
  if (diff && i >= 0 && grid.rows[i]?.curves) {
    const [a,b] = diff.querySelectorAll('select');
    if (+b.value === i) { const old = a.value; a.value = i; b.value = old; }
    else if (+a.value !== i) a.value = i;
    compare();
  }
  update();
}
function element(tag, attrs, text) {
  const el = document.createElementNS(svg.namespaceURI, tag);
  for (const [key, value] of Object.entries(attrs)) el.setAttribute(key, value);
  if (text !== undefined) el.textContent = text;
  svg.append(el);
  return el;
}
function scatter() {
  svg.replaceChildren();
  dots.clear();
  const labels = [];
  const width = svg.clientWidth, right = width - 20;
  const [bottom, top] = range;
  const max = Math.ceil(Math.max(1, ...traces.flatMap(t => t.x)));
  const low = Math.min(top, ...Object.values(references)), high = Math.max(bottom, ...Object.values(references));
  const x = v => 64 + v / max * (right - 64);
  const y = v => 16 + (v-low) / (high-low || 1) * 300;
  for (let i = 0; i <= 5; i++) {
    const v = low + (high-low)*i/5;
    element('line', {x1:64,x2:right,y1:y(v),y2:y(v),stroke:'var(--grid)'});
    element('text', {x:56,y:y(v)+4,'text-anchor':'end'}, v.toFixed(4));
    element('text', {x:x(max*i/5),y:340,'text-anchor':'middle'}, +(max*i/5).toFixed(1));
  }
  for (const [name, mse] of Object.entries(references)) {
    if (!hidden.has(name)) element('line', {x1:64,x2:right,y1:y(mse),y2:y(mse),
      stroke:colors[name],'stroke-dasharray':'5 4'});
  }
  for (const t of traces) {
    if (hidden.has(t.name)) continue;
    const front = t.mode === 'lines+markers';
    if (front && t.x.length) {
      const path = t.x.map((v,i) => i ? `H${x(v)}V${y(t.y[i])}` : `M${x(v)},${y(t.y[i])}`).join('');
      element('path', {d:path,stroke:'var(--muted)',fill:'none','stroke-dasharray':'4 4'});
    }
    t.x.forEach((v,i) => {
      const key = front ? t.customdata[i] : Object.hasOwn(references,t.name) ? t.name : null;
      const attrs = {transform:`translate(${x(v)},${y(t.y[i])})`,fill:t.marker.color,opacity:t.marker.opacity ?? 1};
      const shape = {'diamond':'M0 -9L9 0L0 9L-9 0Z','star':'M0 -11L3 -3L11 -3L5 2L7 10L0 5L-7 10L-5 2L-11 -3L-3 -3Z',
                     'triangle-up':'M0 -4L4 3L-4 3Z'}[t.marker.symbol];
      const dot = shape ? element('path',{...attrs,d:shape}) : element('circle',{...attrs,r:t.marker.size/2});
      const name = front ? `P${i+1}` : t.name;
      const title = element('title',{},`${name} · MSE ${(t.text?.[i] ?? t.y[i]).toFixed(4)} · Complexity ${v.toFixed(3)}`);
      dot.append(title);
      if (front) {
        const px = x(v);
        for (const offset of [-10,19,-25,34]) {
          const py = y(t.y[i])+offset;
          if (py < 11 || py > 320 || labels.some(([a,b]) => Math.abs(px-a)<28 && Math.abs(py-b)<14)) continue;
          if (t.x.some((other,j) => Math.abs(px-x(other))<16 && Math.abs(py-4-y(t.y[j]))<9)) continue;
          element('text',{x:px,y:py,'text-anchor':'middle',fill:'var(--fg)','pointer-events':'none'},name);
          labels.push([px,py]);
          break;
        }
      }
      if (!key) return;
      dots.set(key,dot);
      dot.setAttribute('tabindex',0);
      dot.setAttribute('role','button');
      dot.setAttribute('aria-label',title.textContent);
      dot.onclick = () => select(key);
      dot.onkeydown = e => { if (['Enter',' '].includes(e.key)) { e.preventDefault(); select(key); } };
    });
  }
  highlight(selected);
}
function draw(canvas, row, limit = null) {
  const w = canvas.clientWidth;
  if (!w) return;
  const scale = devicePixelRatio || 1;
  canvas.width = w*scale;
  canvas.height = 125*scale;
  const ctx = canvas.getContext('2d');
  ctx.scale(scale,scale);
  const cell = w/grid.neurons.length;
  grid.observed.forEach((obs,j) => {
    const values = limit === null ? obs.y.concat(...grid.rows.filter(r => r.curves).map(r => r.curves[j])) : [-limit,limit];
    const lo = Math.min(...values), hi = Math.max(...values);
    const x = v => j*cell + 5 + v/360*(cell-10);
    const y = v => 103 - (v-lo)/(hi-lo || 1)*98;
    ctx.fillStyle = getComputedStyle(document.body).getPropertyValue('--muted');
    ctx.globalAlpha = .32;
    if (limit === null) obs.x.forEach((v,i) => ctx.fillRect(x(v)-1,y(obs.y[i])-1,2,2));
    else ctx.fillRect(x(0),y(0),cell-10,1);
    ctx.globalAlpha = 1;
    ctx.textAlign = 'center';
    for (const v of [0,180,360]) ctx.fillText(v,v === 0 ? x(v)+3 : v === 360 ? x(v)-6 : x(v),120);
    ctx.strokeStyle = colors[row.name] || getComputedStyle(document.body).getPropertyValue('--accent-2');
    ctx.lineWidth = 1.8;
    ctx.beginPath();
    grid.grid_x.forEach((v,i) => ctx.lineTo(x(v),y(row.curves[j][i])));
    ctx.stroke();
  });
}
const diff = document.querySelector('#diff');
function compare() {
  if (!diff) return;
  const [a,b] = Array.from(diff.querySelectorAll('select'));
  const [first,second] = [a,b].map(el => grid.rows[el.value]);
  const canvas = diff.querySelector('canvas'), output = diff.querySelector('output');
  canvas.hidden = !first || !second;
  if (canvas.hidden) { output.textContent = ''; return; }
  const curves = first.curves.map((line,j) => line.map((v,i) => v-second.curves[j][i]));
  const peak = Math.max(...curves.flat().map(Math.abs));
  const title = `${first.name} − ${second.name} · peak |Δ| ${peak.toFixed(4)} · shared scale ±${peak.toFixed(4)}`;
  output.textContent = title;
  draw(canvas,{curves},peak || 1);
  canvas.onpointerleave = () => { output.textContent = title; };
  canvas.onpointermove = e => {
    const cell = canvas.clientWidth/grid.neurons.length;
    const j = Math.min(grid.neurons.length-1,Math.floor(e.offsetX/cell));
    const degrees = (e.offsetX-j*cell-5)/(cell-10)*360;
    const i = grid.grid_x.reduce((best,x,k) => Math.abs(x-degrees)<Math.abs(grid.grid_x[best]-degrees) ? k : best,0);
    output.textContent = `Neuron ${grid.neurons[j]} · ${grid.grid_x[i]}° · ${first.curves[j][i].toFixed(4)} − ${second.curves[j][i].toFixed(4)} = ${curves[j][i].toFixed(4)}`;
  };
}
if (diff) {
  const [a,b] = diff.querySelectorAll('select');
  diff.onchange = () => { compare(); update(); };
  diff.querySelector('button').onclick = () => { [a.value,b.value] = [b.value,a.value]; compare(); update(); };
  new ResizeObserver(compare).observe(diff);
}
rows.forEach((el,i) => {
  el.onmouseenter = el.onfocus = () => highlight(keys[i]);
  el.onmouseleave = el.onblur = () => highlight(selected);
  el.onclick = () => select(keys[i]);
  el.onkeydown = e => { if (['Enter',' '].includes(e.key)) { e.preventDefault(); select(keys[i]); } };
  if (grid.rows[i].curves) new ResizeObserver(() => draw(el.querySelector('canvas'),grid.rows[i])).observe(el);
});
for (const box of document.querySelectorAll('[data-baseline]')) box.onchange = () => {
  const key = box.dataset.baseline;
  if (box.checked) hidden.delete(key); else hidden.add(key);
  if (hidden.has(selected)) selected = undefined;
  if (diff) {
    for (const el of diff.querySelectorAll('select')) {
      for (const option of el.options) option.disabled = hidden.has(keys[option.value]);
      if (el.selectedOptions[0]?.disabled) el.value = '';
    }
    compare();
  }
  scatter();
  update();
};
document.querySelector('#clear').onclick = () => {
  selected = undefined;
  for (const el of document.querySelectorAll('#diff select')) el.value = el.querySelector('option[selected]')?.value || '';
  compare();
  update();
};
new ResizeObserver(scatter).observe(svg);
update();
"""


def _matched_grid(figure, charts):
    """Join curves to current frontier scores by equation, never by rank or refit error."""
    if not charts:
        return None
    front = next(t for t in figure["traces"] if t.get("mode") == "lines+markers")
    references = figure["references"]
    saved = {r["equation"]: r for r in charts["rows"] if r.get("equation") and r["name"] not in references}
    rows = []
    for i, (equation, mse, complexity_value) in enumerate(
        zip(front["customdata"], front["text"], front["x"], strict=True), 1
    ):
        curve = saved.get(equation, {})
        rows.append(
            {
                "name": f"P{i}",
                "label": f"P{i} · MSE {mse:.4f} · Complexity {complexity_value:.3f}",
                "equation": equation,
                "expanded_only": curve.get("expanded_only", False),
                "curves": curve.get("curves"),
                "refit_mse": curve.get("mse"),
            }
        )
    for row in charts["rows"]:
        name = row["name"]
        if name in references:
            rows.append(row | {"label": f"{name} · MSE {references[name]:.4f}", "refit_mse": row.get("mse")})
    return charts | {"rows": rows}


def _grid_figure(charts):
    if not charts:
        return "<p>Neuron grid not built yet. Run scripts/pareto_grid.py to write charts.json beside wave.json.</p>"
    labels = "".join(f"<span>Neuron {int(n)}</span>" for n in charts["neurons"])
    rows = []
    for row in charts["rows"]:
        note = ""
        if not row["curves"]:
            note = "No saved curves · regenerate charts.json"
        elif row["refit_mse"] is not None and row["name"] != "EDGAR paper model":
            note = f"Curve refit {row['refit_mse']:.4f}"
        canvas = "<canvas></canvas>" if row["curves"] else ""
        rows.append(
            f'<div class="fit" tabindex="0" role="button"><strong>{escape(row["label"])}</strong>'
            f"<small>{note}</small>{canvas}</div>"
        )
    option_rows = [(i, row) for i, row in enumerate(charts["rows"]) if row.get("curves")]
    difference = ""
    if len(option_rows) > 1:
        default_a = option_rows[0][0]
        default_b = next(
            (i for i, row in option_rows if row["name"] == "double Gaussian" and i != default_a),
            option_rows[1][0],
        )

        def choices(selected_index):
            return "".join(
                f'<option value="{i}"{" selected" if i == selected_index else ""}>{escape(row["name"])}</option>'
                for i, row in option_rows
            )

        difference = (
            '<div id="diff"><div class="bar"><strong>Response difference</strong>'
            f'<select aria-label="Curve A"><option value="">Curve A</option>{choices(default_a)}</select> − '
            f'<select aria-label="Curve B"><option value="">Curve B</option>{choices(default_b)}</select>'
            "<button>Swap</button><output></output></div>"
            "<small>Click a Pareto point to make it A, or choose A and B here. Above zero means A predicts more than B. Hover for values.</small>"
            '<canvas hidden aria-label="A minus B by direction, zero in the middle"></canvas></div>'
        )
    return (
        '<div class="bar"><h2>Neuron grid</h2></div>'
        "<p>Bold MSE matches the chart: held-out error across the full exploration cohort, "
        "not just the neurons shown. The curves come from a separate fit, so its MSE can differ.</p>"
        f'<div class="neurons">{labels}</div>{difference}{"".join(rows)}'
    )


def render_charts(wave, charts=None, *, snapshot="", layout="", theme="dark", step=None, base=""):
    """Render a standalone comparison with one shared copy of the observed trials."""
    if step is not None:
        episodes = wave.get("episodes", [])
        step = min(len(episodes), max(step, 0))
        wave = wave | {"episodes": episodes[:step]}
    figure = _pareto_figure(wave, charts, theme)
    summary = figure["summary"] + (f" · Batch {step}" if step is not None else "")
    charts = _matched_grid(figure, charts)
    controls = "".join(
        f'<label style="color:{figure["colors"][name]}"><input type="checkbox" checked data-baseline="{name}">{name} {mse:.4f}</label>'
        for name, mse in figure["references"].items()
    )
    data = figure | {"grid": charts or {"rows": []}}
    payload = json.dumps(data, separators=(",", ":")).replace("<", "\\u003c")
    return (
        '<!doctype html><html lang="en"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width, initial-scale=1">'
        f"<title>Frontier charts</title><style>{STYLE}"
        "#pareto{width:100%;height:350px;fill:var(--muted);font-size:11px}"
        "#pareto [role=button],.fit{cursor:pointer}"
        "#pareto :is(.highlight,[role=button]:hover){stroke:var(--active);stroke-width:6px}"
        f'</style></head><body class="{theme}"><main><h1>Knowledge frontier</h1>{_nav("charts", theme, step, base)}'
        f'<strong class="key">{summary}</strong>'
        f'<section class="chart"><h2>Held-out {figure["title"]}</h2><div class="bar">{controls}</div>'
        '<svg id="pareto" aria-label="Pareto frontier"></svg>'
        f"<small>Complexity X.YYY = parameters . extra structure · {figure['traces'][0]['name']}</small></section>"
        '<div class="bar"><button id="clear">Clear</button><div id="formula" aria-live="polite"></div></div>'
        f'{_grid_figure(charts)}</main><script type="application/json" id="data">{payload}</script>'
        f"<script>{THEME_SCRIPT}{MATH_SCRIPT}{CHART_SCRIPT}</script></body></html>"
    )


def _combined_wave(waves):
    """One synthetic wave whose fitted rows are every run's fitted equations, nodes kept distinct by run."""
    episodes, seed_ideas, seed_metrics = [], [], {}
    baseline = {}
    for i, wave in enumerate(waves):
        if not baseline and (wave.get("baseline_exploration") or {}).get("mse") is not None:
            baseline = wave["baseline_exploration"]
        for seed in wave.get("config", {}).get("seed_ideas", []):
            node = f"{i}:{seed['node']}"
            seed_ideas.append({**seed, "node": node})
            if seed["node"] in wave.get("seed_metrics", {}):
                seed_metrics[node] = wave["seed_metrics"][seed["node"]]
        for event in wave.get("episodes", []):
            episodes.append({**event, "node": f"{i}:{event.get('node', '')}"})
    return {
        "episodes": episodes,
        "config": {"seed_ideas": seed_ideas},
        "seed_metrics": seed_metrics,
        "baseline_exploration": baseline,
    }


def render_pareto_all(waves, charts=None, *, snapshot="", layout="", theme="dark"):
    """Render the combined Pareto chart for every run, with a neuron grid when charts are supplied."""
    if charts is not None:
        return render_charts(_combined_wave(waves), charts, snapshot=snapshot, layout=layout, theme=theme)
    figure = _pareto_figure(_combined_wave(waves), None, theme)
    controls = "".join(
        f'<label style="color:{figure["colors"][name]}"><input type="checkbox" checked data-baseline="{name}">{name} {mse:.4f}</label>'
        for name, mse in figure["references"].items()
    )
    data = figure | {"grid": {"rows": []}}
    payload = json.dumps(data, separators=(",", ":")).replace("<", "\\u003c")
    other = "light" if theme == "dark" else "dark"
    toggle_label = "Light mode" if theme == "dark" else "Dark mode"
    nav = (
        '<nav class="tabs" aria-label="Views"><a href="/">All runs</a><a class="active" href="/all">View all</a>'
        f'<button type="button" data-theme-toggle="{other}">{toggle_label}</button></nav>'
    )
    return (
        '<!doctype html><html lang="en"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width, initial-scale=1">'
        "<title>All runs · Pareto</title><style>"
        f"{STYLE}"
        "#pareto{width:100%;height:350px;fill:var(--muted);font-size:11px}"
        "#pareto [role=button],.fit{cursor:pointer}"
        "#pareto :is(.highlight,[role=button]:hover){stroke:var(--active);stroke-width:6px}"
        f'</style></head><body class="{theme}"><main data-snapshot="{escape(snapshot)}" data-layout="{escape(layout)}">'
        f"<h1>All runs</h1>{nav}"
        f'<strong class="key">{figure["summary"]}</strong>'
        f'<section class="chart"><h2>Held-out {figure["title"]}</h2><div class="bar">{controls}</div>'
        '<svg id="pareto" aria-label="Pareto frontier"></svg>'
        f"<small>Complexity X.YYY = parameters . extra structure · {figure['traces'][0]['name']}</small></section>"
        '<div class="bar"><button id="clear">Clear</button><div id="formula" aria-live="polite"></div></div>'
        f'</main><script type="application/json" id="data">{payload}</script>'
        f"<script>{THEME_SCRIPT}{MATH_SCRIPT}{CHART_SCRIPT}</script></body></html>"
    )


def render_index(entries, *, theme="dark"):
    """Render the landing page linking to each run's frontier page, with View all first."""
    items = []
    for entry in entries:
        wave = entry.get("wave") or {}
        rows = list(fitted_rows(wave))
        front = pareto_front(rows)
        best = min((row["mse"] for row in rows), default=None)
        planned = wave.get("planned_batches", len(wave.get("episodes", [])))
        stats = (
            f"{escape(wave.get('status', 'waiting'))} · {len(wave.get('episodes', []))}/{planned} probes"
            f" · {len(front)} Pareto equations"
            + (f" · Best MSE {best:.4f}" if best is not None else " · No fitted equations yet")
        )
        items.append(
            f'<li><a href="/{escape(entry["slug"], quote=True)}/">{escape(entry["label"])}</a> <small>{stats}</small></li>'
        )
    other = "light" if theme == "dark" else "dark"
    toggle_label = "Light mode" if theme == "dark" else "Dark mode"
    return (
        '<!doctype html><html lang="en"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width, initial-scale=1">'
        "<title>Frontier runs</title><style>"
        f"{STYLE}"
        ".view-all{display:inline-block;padding:8px 14px;border:1px solid var(--line);border-radius:6px;font-weight:650}"
        ".runs{line-height:2}.runs small{color:var(--muted)}"
        f'</style></head><body class="{theme}"><main><h1>Frontier runs</h1>'
        '<nav class="tabs" aria-label="Views"><a class="active" href="/">All runs</a>'
        f'<button type="button" data-theme-toggle="{other}">{toggle_label}</button></nav>'
        '<p><a class="view-all" href="/all">View all</a></p>'
        f'<ul class="runs">{"".join(items)}</ul></main>'
        f"<script>{THEME_SCRIPT}</script></body></html>"
    )


def render(wave, step=None, *, fragment=False, snapshot="", layout="", theme="dark", base=""):
    """Render the latest state or replay a completed batch prefix."""
    total = len(wave.get("episodes", []))
    index = total if step is None else min(max(0, step), total)
    episodes = wave.get("episodes", [])[:index]
    live = step is None or not wave
    status = wave.get("status", "waiting")
    final = live and status == "complete"
    graph = {idea["node"]: idea for idea in wave.get("graph", [])} if wave else {BASELINE_ID: baseline_node()}
    nodes = {node: idea for node, idea in graph.items() if idea.get("introduced_at", 0) <= index}
    catalog = {idea["node"]: idea for idea in wave.get("idea_catalog", [])} | graph
    active = wave.get("active_probe") if live else None
    if active and (idea := active.get("idea")):
        nodes[idea["node"]] = catalog[idea["node"]] = graph[idea["node"]] = idea
    probes = defaultdict(list)
    best = {}
    for batch, event in wave_probes(wave, index):
        node = event["node"]
        probes[node].append((batch, event))
        for candidate in event.get("candidates", []):
            metrics = candidate.get("metrics")
            if (
                metrics
                and candidate.get("status") == "fitted"
                and (node not in best or metrics["score"] < best[node]["score"])
            ):
                best[node] = metrics
    counts = Counter(
        event["node"]
        for event in episodes
        for candidate in event.get("candidates", [])
        if candidate.get("status") in {"fitted", "fit_failed"} and _equation(candidate)
    )
    counts.update(wave.get("seed_metrics", {}).keys())
    if nodes.get(BASELINE_ID, {}).get("equation"):
        counts[BASELINE_ID] = 1
        if wave.get("baseline_exploration"):
            best[BASELINE_ID] = wave["baseline_exploration"]
    selected = active or (episodes[-1] if episodes else {})
    current = selected.get("node", "")
    planned = wave.get("planned_batches", total) if live else total
    progress = f"Batch {index} / {planned}" if planned else f"Batch {index}"
    bar = f'<div class="bar"><strong>{progress}</strong>'
    bar += f'<span class="pill">{escape(status.replace("_", " ")) if live else "replay"}</span>'
    if wave and catalog:
        start = "disabled" if index == 0 else ""
        end = "disabled" if index == total else ""
        bar += (
            f'<button data-seek="0" aria-label="Beginning" {start}>⏮</button>'
            f'<button data-seek="{index - 1}" aria-label="Previous batch" {start}>◀</button>'
            f'<button id="play" {"" if total else "disabled"}>▶ Play</button>'
            f'<button data-seek="{index + 1}" aria-label="Next batch" {end}>▶</button>'
            f'<input id="step" aria-label="Replay batch" type="range" min="0" max="{total}" value="{index}">'
            '<select id="speed" aria-label="Playback speed"><option value="0.5">½×</option>'
            '<option value="1" selected>1×</option><option value="2">2×</option><option value="4">4×</option></select>'
            '<button data-seek="live">Live / latest</button>'
        )
    large = len(graph) > GRAPH_LIMIT
    if nodes and not large:
        bar += '<button type="button" data-reset>Reset layout</button>'
    if current in catalog or current:
        label = escape(_label(catalog[current]) if current in catalog else selected.get("label", "New idea"))
        lead = f"Running batch {active['batch']}" if active else "Latest probe" if live else "Probe"
        focus = f"{lead}: <strong>{label}</strong> · {_mode(selected)}"
        if selected.get("error"):
            focus += f" · {escape(selected['error'])}"
    else:
        focus = "Starting ideas" if total and not index else "Waiting for the first batch."
    content = f"<p>{focus}</p>"
    if nodes:
        shortlist = wave.get("shortlist", {}) if final else {}
        front = pareto_front(fitted_rows(wave, index))
        frontier = defaultdict(list)
        ranks = {}
        buttons = []
        for i, row in enumerate(front, 1):
            key = row["node"]
            rank = ranks[row["probe"]] = f"P{i}"
            frontier[key].append(rank)
            if large and key in nodes:
                buttons.append(
                    f'<button data-jump="{escape(key)}" data-rank="{rank}" '
                    f'title="{escape(_label(nodes[key]))} · MSE {row["mse"]:.4f}">{rank}</button>'
                )
        if front or large:
            content += f'<div class="bar"><strong class="key">{_pareto_summary(front)}</strong>{"".join(buttons)}</div>'
        links = {}
        if large:
            controls, graph, links = _browser(nodes, counts, best, current, frontier, graph)
            content += controls
        else:
            graph = _graph(nodes, counts, best, current, frontier)
        inspectors = "".join(
            _inspector(
                node,
                idea,
                probes[node],
                shortlist.get(node),
                wave.get("baseline_exploration"),
                ranks,
                links.get(node, ""),
            )
            for node, idea in nodes.items()
        )
        content += f'<section class="{"browser" if large else "graph-shell"}">{graph}{inspectors}</section>'
        if not live:
            fits = [
                c
                for c in selected.get("candidates", [])
                if c.get("status") == "fitted"
                and _equation(c)
                and (c.get("metrics") or {}).get("score") is not None
            ]
            if fits:
                fit = min(fits, key=lambda c: c["metrics"]["score"])
                content += (
                    f'<div class="batch-fit">Batch best · {_metrics_line(fit["metrics"])}'
                    f"<code>{escape(_equation(fit))}</code></div>"
                )
        if not large:
            content += "<small>Click a node for probes and equations · Drag to move · AND requires every parent fit</small>"
    replay_note = wave.get("replay_note")
    note = f'<p role="note">{escape(replay_note)}</p>' if replay_note else ""
    main = (
        f'<main data-live="{str(live).lower()}" data-snapshot="{escape(snapshot)}" data-layout="{escape(layout)}"'
        f' data-base="{escape(base, quote=True)}">'
        f"<h1>Knowledge frontier</h1>{_nav('frontier', theme, None if live else index, base)}"
        f"{note}{bar}</div>{content}</main>"
    )
    if fragment:
        return main
    return (
        '<!doctype html><html lang="en"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width, initial-scale=1">'
        f'<title>Knowledge frontier</title><style>{STYLE}</style></head><body class="{theme}">{main}'
        f"<script>{MATH_SCRIPT}{SCRIPT}</script><script>{THEME_SCRIPT}</script></body></html>"
    )


def _wave_path(run):
    return run if run.suffix == ".json" else run / "wave.json"


def serve(args):
    """Bind to loopback and serve the chosen wave, or a landing page for several waves."""
    multi = bool(getattr(args, "runs", None))
    if multi and getattr(args, "run", None):
        raise SystemExit("Choose either --run or --runs.")
    entries, taken = [], {"all", "charts"} if multi else set()
    for run in list(args.runs) if multi else [args.run]:
        wave_path = _wave_path(run)
        label = wave_path.parent.name or wave_path.stem or "run"
        slug = ""
        if multi:
            slug = "".join(c if c.isalnum() or c in "-_" else "-" for c in label).strip("-") or "run"
            root, suffix = slug, 2
            while slug in taken:
                slug, suffix = f"{root}-{suffix}", suffix + 1
            taken.add(slug)
        entries.append(
            {
                "slug": slug,
                "label": label,
                "path": wave_path,
                "layout": sha256(os.fsencode(wave_path.resolve())).hexdigest()[:16],
            }
        )
    by_slug = {entry["slug"]: entry for entry in entries}
    combined_layout = sha256(
        "|".join(str(entry["path"].resolve()) for entry in entries).encode()
    ).hexdigest()[:16]

    def load(path):
        with path.open("rb") as stream:
            stat = os.fstat(stream.fileno())
            return json.load(stream), f"{stat.st_ino}-{stat.st_mtime_ns}"

    class Handler(BaseHTTPRequestHandler):
        def _send(self, content, content_type, cache="no-store"):
            self.send_response(200)
            if "gzip" in self.headers.get("Accept-Encoding", ""):
                content = gzip.compress(content, compresslevel=1)
                self.send_header("Content-Encoding", "gzip")
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(content)))
            self.send_header("Cache-Control", cache)
            self.end_headers()
            self.wfile.write(content)

        def _load(self, entry):
            try:
                return load(entry["path"])
            except FileNotFoundError:
                return {}, "waiting"
            except (OSError, ValueError):
                self.send_error(503, "Wave snapshot unavailable")
                return None

        def do_GET(self):
            url = urlsplit(self.path)
            query = parse_qs(url.query)
            try:
                step = int(query["step"][0]) if "step" in query else None
            except ValueError:
                self.send_error(400, "Invalid batch number")
                return
            theme = "light" if query.get("theme", ["dark"])[0] == "light" else "dark"
            segments = [part for part in url.path.split("/") if part]
            if multi and not segments:
                waves = []
                for entry in entries:
                    loaded = self._load(entry)
                    if loaded is None:
                        return
                    waves.append(loaded[0])
                content = render_index(
                    [{**entry, "wave": wave} for entry, wave in zip(entries, waves, strict=True)], theme=theme
                ).encode()
                self._send(content, "text/html; charset=utf-8")
                return
            if multi and segments in (["all"], ["charts"]):
                waves, snapshots = [], []
                for entry in entries:
                    loaded = self._load(entry)
                    if loaded is None:
                        return
                    waves.append(loaded[0])
                    snapshots.append(loaded[1])
                charts = None
                charts_path = getattr(args, "charts", None)
                if charts_path is not None and charts_path.is_file():
                    try:
                        charts = json.loads(charts_path.read_text())
                    except (OSError, ValueError):
                        charts = None
                content = render_pareto_all(
                    waves, charts, snapshot="|".join(snapshots), layout=combined_layout, theme=theme
                ).encode()
                self._send(content, "text/html; charset=utf-8")
                return
            if multi:
                entry = by_slug.get(segments[0]) if segments else None
                if entry is None:
                    self.send_error(404)
                    return
                rest = segments[1:]
            else:
                entry, rest = entries[0], segments
            loaded = self._load(entry)
            if loaded is None:
                return
            wave, snapshot = loaded
            base = f"/{entry['slug']}" if multi else ""
            if rest == ["curve"]:
                try:
                    result = curve(wave, query["fit"][0])
                except (KeyError, IndexError, ValueError, TypeError, ArithmeticError):
                    self.send_error(404, "No curve for this fit")
                    return
                self._send(json.dumps(result).encode(), "application/json")
                return
            if rest == ["charts"]:
                charts = None
                charts_path = (getattr(args, "charts", None) if not multi else None) or entry[
                    "path"
                ].parent / "charts.json"
                if charts_path.is_file():
                    try:
                        charts = json.loads(charts_path.read_text())
                    except (OSError, ValueError):
                        charts = None
                content = render_charts(
                    wave, charts, snapshot=snapshot, layout=entry["layout"], theme=theme, step=step, base=base
                ).encode()
            elif not rest:
                if "fragment" in query and step is None and query.get("since") == [snapshot]:
                    self.send_response(204)
                    self.end_headers()
                    return
                content = render(
                    wave,
                    step,
                    fragment="fragment" in query,
                    snapshot=snapshot,
                    layout=entry["layout"],
                    theme=theme,
                    base=base,
                ).encode()
            else:
                self.send_error(404)
                return
            self._send(content, "text/html; charset=utf-8")

        def log_message(self, format, *args):
            pass

    with ThreadingHTTPServer(("127.0.0.1", args.port), Handler) as server:
        print(f"http://127.0.0.1:{server.server_port}/", flush=True)
        with suppress(KeyboardInterrupt):
            server.serve_forever()
