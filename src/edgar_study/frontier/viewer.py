"""Serve a local, read-only replay of a frontier wave."""

import json
import os
from collections import Counter, defaultdict
from contextlib import suppress
from graphlib import TopologicalSorter
from hashlib import sha256
from html import escape
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from math import ceil, sqrt
from textwrap import wrap
from urllib.parse import parse_qs, urlsplit

from edgar_study.frontier.complexity import complexity, pareto_front
from edgar_study.frontier.seed import BASELINE_ID, baseline_node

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
button{font:inherit;color:var(--accent);background:var(--panel);border:1px solid var(--line);border-radius:4px;cursor:pointer}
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
.vertex.pareto,.key{fill:var(--active);color:var(--active)}.node.pareto rect{stroke:var(--active);stroke-width:4}
.vertex.current,.vertex.linked{stroke:var(--accent);stroke-width:3}
.vertex:is(.chosen,:focus-visible,:hover){stroke:var(--fg);stroke-width:4;outline:none}
.vertex.faded{opacity:.18}.connection{stroke:var(--route);opacity:.22;fill:none;pointer-events:none}
.connection.linked{stroke:var(--active);opacity:1;stroke-width:2}
#overview:has(.linked) .connection:not(.linked){opacity:.04}
#caption{display:block;padding:8px 0;overflow-wrap:anywhere}
.cards button{padding:12px;text-align:left;overflow-wrap:anywhere;color:var(--fg)}
.cards small{display:block;margin-top:6px}.cards button:is(:hover,.current){border-color:var(--active)}
.cards button[aria-pressed=true],.fit.active{background:var(--route-node);outline:2px solid var(--active)}
.browser .inspector{position:sticky;top:8px;flex:1 1 290px;max-height:80dvh}
@media(max-width:900px){.browser .inspector{order:-1;flex-basis:100%;max-height:40dvh}}
input[type=search]{font:inherit;max-width:100%;padding:6px;background:var(--panel);color:var(--fg);border:1px solid var(--line)}
.fit{padding:6px;margin:6px 0;border-radius:4px}.fit.dim{opacity:.3}
.fit canvas{display:block;width:100%;height:125px}.neurons{display:flex;color:var(--muted)}
.neurons span{flex:1;text-align:center}#formula{overflow-wrap:anywhere}
summary{cursor:pointer;padding:3px 0}code{color:var(--code);white-space:pre-wrap}input{accent-color:var(--accent-2);max-width:150px}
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
function inspect(id, expanded = new Set()) {
  const detail = $$('.inspector').find(el => el.dataset.ideaDetail === id);
  for (const el of $$('.inspector')) el.hidden = el !== detail;
  selected = detail?.dataset.ideaDetail;
  emphasize(selected);
  for (const card of $$('[data-card]:not([hidden])')) card.setAttribute('aria-pressed', card.dataset.card === selected);
  if (detail) for (const item of $$('details', detail)) item.open ||= expanded.has(item.dataset.equationId);
}
let query = '', page = 0, cardsMode = false, zoom = 1;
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
  if (!id) $('#caption').textContent = 'Hover for labels and connections · Select a node for routes and fits';
}
for (const type of ['pointerover','pointerout','focusin','focusout']) document.addEventListener(type, event => {
  if (event.target.matches('.vertex')) emphasize(type.endsWith('out') ? selected : event.target.dataset.vertex);
});
function sizeMap() {
  const svg = $('#overview');
  svg.style.width = `${zoom*100}%`;
  svg.style.height = `${zoom*60}dvh`;
}
function browse(jump) {
  const input = $('#ideas');
  if (!input) return;
  if (jump !== undefined) query = '';
  input.value = query;
  const cards = $$('[data-card]');
  const matches = cards.filter(c => (c.dataset.card + ' ' + c.textContent).toLowerCase().includes(query.toLowerCase()));
  const ids = new Set(matches.map(c => c.dataset.card));
  for (const v of $$('.vertex')) v.classList.toggle('faded',!ids.has(v.dataset.vertex));
  $('.cards').hidden = !cardsMode;
  $('.map').hidden = cardsMode;
  $('#view').textContent = cardsMode ? 'Whole graph' : 'Browse cards';
  for (const b of $$('#back,#more')) b.hidden = !cardsMode;
  for (const b of $$('[data-zoom]')) b.hidden = cardsMode;
  sizeMap();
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
    zoom = Math.max(1,Math.min(8,zoom * Number(button.dataset.zoom)));
    sizeMap();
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
  }
  if (event.target.closest('[data-reset]')) {
    positions.clear();
    save();
    applyLayout();
  }
  if (event.target.closest('[data-close]')) closeInspector();
});
document.addEventListener('change', event => {
  if (event.target.id === 'step') location.search = '?step=' + event.target.value;
});
async function refresh() {
  const current = $('main');
  if (current.dataset.live !== 'true') return;
  try {
    const response = await fetch('/?fragment=1&theme=' + document.body.className, {cache: 'no-store'});
    if (response.ok) {
      const doc = new DOMParser().parseFromString(await response.text(), 'text/html');
      const fresh = $('main', doc);
      if (fresh && !dragging && fresh.dataset.snapshot !== current.dataset.snapshot) {
        const panel = $('.inspector:not([hidden])', current);
        const expanded = new Set($$('details[open]', panel || current).map(el => el.dataset.equationId));
        const top = panel?.scrollTop || 0;
        const searching = document.activeElement === $('#ideas');
        const viewport = $('.viewport');
        current.replaceWith(fresh);
        browse();
        if (viewport) $('.viewport')?.scrollTo(viewport.scrollLeft, viewport.scrollTop);
        if (searching) $('#ideas')?.focus();
        applyLayout();
        inspect(selected, expanded);
        const detail = $('.inspector:not([hidden])');
        if (detail) detail.scrollTop = top;
      }
    }
  } catch {}
  setTimeout(refresh, 2000);
}
applyLayout();
browse();
setTimeout(refresh, 2000);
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


def _overview(nodes, parents, best, current, frontier):
    columns = ceil(sqrt(len(nodes) * 2))
    width, height = columns * 36, ceil(len(nodes) / columns) * 36
    positions = {}
    vertices, edges = [], []
    for index, key in enumerate(TopologicalSorter(parents).static_order()):
        row, column = divmod(index, columns)
        if row % 2:
            column = columns - 1 - column
        x, y = positions[key] = (18 + column * 36, 18 + row * 36)
        for parent in parents[key]:
            px, py = positions[parent]
            edges.append(
                f'<path class="connection" data-from="{escape(parent)}" data-to="{escape(key)}" '
                f'd="M{px} {py} Q{(px + x) // 2 + 8} {(py + y) // 2 - 12} {x} {y}"/>'
            )
        classes = "vertex" + (" pareto" if key in frontier else "") + (" current" if key == current else "")
        label = f"{key} · {_label(nodes[key])} · {_metrics_line(best.get(key))}"
        if key in frontier:
            label += " · Pareto"
        vertices.append(
            f'<circle class="{classes}" data-vertex="{escape(key)}" cx="{x}" cy="{y}" '
            f'r="{12 if key in frontier else 8}" tabindex="0" role="button"><title>{escape(label)}</title></circle>'
        )
    return (
        '<div class="map"><div class="viewport">'
        f'<svg id="overview" viewBox="0 0 {width} {height}" aria-label="Whole prerequisite graph">'
        + "".join(edges + vertices)
        + '</svg></div><span id="caption"></span></div>'
    )


def _browser(nodes, counts, best, current, frontier):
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
            f'<button data-card="{escape(key)}" class="{"current" if key == current else ""}" hidden>'
            f"<strong>{escape(_label(nodes[key]))}</strong>{' · Pareto' if key in frontier else ''}"
            f"<small>{escape(key)} · {counts[key]} equations</small>"
            f"<small>{_metrics_line(best.get(key))}</small></button>"
        )
    controls = (
        '<div class="bar"><input type="search" id="ideas" aria-label="Find ideas" placeholder="Search ideas or IDs">'
        f'<strong class="key">● {len(frontier)} Pareto</strong><button id="view">Browse cards</button>'
        '<button data-zoom="2" aria-label="Zoom in">+</button><button data-zoom=".5" aria-label="Zoom out">−</button>'
        '<button id="back">‹ Previous ideas</button><span id="range" aria-live="polite"></span>'
        '<button id="more">More ideas ›</button>'
        + (f'<button data-jump="{escape(current)}">Latest probe</button>' if current in nodes else "")
        + "</div>"
    )
    graph = _overview(nodes, parents_by_node, best, current, frontier)
    return controls, graph + '<div class="cards" hidden>' + "".join(cards) + "</div>", links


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


def _inspector(node, idea, probes, reference, baseline_metrics, links=""):
    seed = idea.get("equation") if node == BASELINE_ID else None
    cards = (
        [
            '<details class="probe" data-equation-id="seed">'
            f"<summary>Starting equation · {_score_label(baseline_metrics)}</summary>"
            f"<code>{escape(seed)}</code>{_metrics_detail(baseline_metrics)}</details>"
        ]
        if seed
        else []
    )
    for batch, event in probes:
        equations = []
        for i, candidate in enumerate(event.get("candidates", []), 1):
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
            equations.append(
                f'<details data-equation-id="{batch}-{i}"><summary>{label} · {score}</summary>'
                f"<code>{escape(equation)}</code>{_metrics_detail(candidate.get('metrics'))}"
                + (f"<p>{escape(error)}</p>" if error else "")
                + "</details>"
            )
        if event.get("error"):
            equations.append(f"<p>{escape(event['error'])}</p>")
        elif not equations:
            equations.append("<p>No equation recorded.</p>")
        cards.append(
            f'<div class="probe"><strong>Batch {batch} · {_mode(event)}</strong>{"".join(equations)}</div>'
        )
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
        f"{links}<small>{len(probes)} probe(s)</small>{history}</aside>"
    )


def _nav(active, theme="dark"):
    """The tab bar shared by the frontier and charts pages, with the theme switch."""
    links = (("frontier", "/", "Frontier"), ("charts", "/charts", "Charts"))
    other = "light" if theme == "dark" else "dark"
    toggle_label = "Light mode" if theme == "dark" else "Dark mode"
    return (
        '<nav class="tabs" aria-label="Views">'
        + "".join(
            f'<a class="{"active" if key == active else ""}" href="{href}">{label}</a>'
            for key, href, label in links
        )
        + f'<button type="button" data-theme-toggle="{other}">{toggle_label}</button></nav>'
    )


def _complexity_rows(wave):
    """Every distinct fitted equation in a wave with its complexity and held-out MSE."""
    rows, seen = [], set()
    for event in wave.get("episodes", []):
        for candidate in event.get("candidates", []):
            if candidate.get("status") != "fitted":
                continue
            proposal = candidate.get("proposal") or {}
            metrics = candidate.get("metrics") or {}
            text, initial = proposal.get("equation"), proposal.get("initial") or {}
            if not text or text in seen or metrics.get("mse") is None:
                continue
            seen.add(text)
            rows.append(
                {
                    "equation": text,
                    "mse": float(metrics["mse"]),
                    "parameters": len(initial),
                    "complexity": complexity(text, len(initial)),
                    "node": event.get("node"),
                }
            )
    return rows


def _pareto_figure(wave, charts=None, theme="dark"):
    """MSE against complexity for every fitted equation, with the Pareto frontier and baselines."""
    rows = _complexity_rows(wave)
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
    references = {}
    for label, x, y, symbol, color, size in (
        (
            "double Gaussian",
            reference.get("double_gaussian_complexity"),
            baseline,
            "diamond",
            "#2f6f9f",
            15,
        ),
        ("EDGAR paper model", reference.get("edgar_complexity"), edgar, "star", "#c2413b", 19),
    ):
        if y is None:
            continue
        references[label] = float(y)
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
        "range": [cap, floor],
        "references": references,
        "traces": traces,
    }


CHART_SCRIPT = """
const {traces, grid, range, references} = JSON.parse(document.querySelector('#data').textContent);
const svg = document.querySelector('#pareto');
const rows = Array.from(document.querySelectorAll('.fit'));
const dots = new Map(), hidden = new Set();
const keys = grid.rows.map(r => Object.hasOwn(references, r.name) ? r.name : r.equation);
const expand = document.querySelector('#expand');
let selected, expanded = false;
function highlight(key) {
  for (const [id, dot] of dots) dot.classList.toggle('highlight', id === key);
}
function update() {
  rows.forEach((row, i) => {
    const active = selected && keys[i] === selected;
    row.hidden = hidden.has(keys[i]) || (!expanded && grid.rows[i].expanded_only && !active);
    row.classList.toggle('active', !!active);
    row.classList.toggle('dim', !!selected && keys.includes(selected) && !active);
  });
  const item = grid.rows[keys.indexOf(selected)];
  document.querySelector('#formula').textContent = selected ?
    (item?.equation || selected) + (item ? '' : ' · No saved neuron curves') : 'Select a frontier point or a row to compare fits.';
  document.querySelector('#clear').hidden = !selected;
  if (expand) {
    expand.textContent = expanded ? 'Show largest MSE steps' : 'Show full front';
    expand.setAttribute('aria-expanded', expanded);
  }
  highlight(selected);
}
function select(key) {
  selected = key === selected ? undefined : key;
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
      stroke:traces.find(t => t.name === name)?.marker.color || 'currentColor','stroke-dasharray':'5 4'});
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
      const title = element('title',{},`${key || t.name} · ${v} · MSE ${t.text?.[i] ?? t.y[i]}`);
      dot.append(title);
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
function draw(canvas, row) {
  const w = canvas.clientWidth;
  if (!w) return;
  const scale = devicePixelRatio || 1;
  canvas.width = w*scale;
  canvas.height = 125*scale;
  const ctx = canvas.getContext('2d');
  ctx.scale(scale,scale);
  const cell = w/grid.neurons.length;
  grid.observed.forEach((obs,j) => {
    const values = obs.y.concat(...grid.rows.map(r => r.curves[j]));
    const lo = Math.min(...values), hi = Math.max(...values);
    const x = v => j*cell + 5 + v/360*(cell-10);
    const y = v => 103 - (v-lo)/(hi-lo || 1)*98;
    ctx.fillStyle = getComputedStyle(document.body).getPropertyValue('--muted');
    ctx.globalAlpha = .32;
    obs.x.forEach((v,i) => ctx.fillRect(x(v)-1,y(obs.y[i])-1,2,2));
    ctx.globalAlpha = 1;
    ctx.textAlign = 'center';
    for (const v of [0,180,360]) ctx.fillText(v,x(v),120);
    ctx.strokeStyle = row.color;
    ctx.lineWidth = 1.8;
    ctx.beginPath();
    grid.grid_x.forEach((v,i) => ctx.lineTo(x(v),y(row.curves[j][i])));
    ctx.stroke();
  });
}
rows.forEach((el,i) => {
  el.onmouseenter = el.onfocus = () => highlight(keys[i]);
  el.onmouseleave = el.onblur = () => highlight(selected);
  el.onclick = () => select(keys[i]);
  el.onkeydown = e => { if (['Enter',' '].includes(e.key)) { e.preventDefault(); select(keys[i]); } };
  new ResizeObserver(() => draw(el.querySelector('canvas'),grid.rows[i])).observe(el);
});
for (const box of document.querySelectorAll('[data-baseline]')) box.onchange = () => {
  const key = box.dataset.baseline;
  if (box.checked) hidden.delete(key); else hidden.add(key);
  if (hidden.has(selected)) selected = undefined;
  scatter();
  update();
};
if (expand) expand.onclick = () => { expanded = !expanded; update(); };
document.querySelector('#clear').onclick = () => { selected = undefined; update(); };
new ResizeObserver(scatter).observe(svg);
update();
"""


def _grid_figure(charts):
    if not charts:
        return "<p>Neuron grid not built yet. Run scripts/pareto_grid.py to write charts.json beside wave.json.</p>"
    labels = "".join(f"<span>Neuron {int(n)}</span>" for n in charts["neurons"])
    rows = "".join(
        f'<div class="fit" tabindex="0" role="button">{escape(row["name"])}<canvas></canvas></div>'
        for row in charts["rows"]
    )
    toggle = '<button id="expand"></button>' if any(r.get("expanded_only") for r in charts["rows"]) else ""
    return f'<div class="bar"><h2>Neuron grid</h2>{toggle}</div><div class="neurons">{labels}</div>{rows}'


def render_charts(wave, charts=None, *, snapshot="", layout="", theme="dark"):
    """Render a standalone comparison with one shared copy of the observed trials."""
    figure = _pareto_figure(wave, charts, theme)
    controls = "".join(
        f'<label><input type="checkbox" checked data-baseline="{name}">{name} {mse:.4f}</label>'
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
        f'</style></head><body class="{theme}"><main><h1>Knowledge frontier</h1>{_nav("charts", theme)}'
        f'<section class="chart"><h2>Held-out {figure["title"]}</h2><div class="bar">{controls}</div>'
        '<svg id="pareto" aria-label="Pareto frontier"></svg>'
        f"<small>Complexity X.YYY = parameters . extra structure · {figure['traces'][0]['name']}</small></section>"
        '<div class="bar"><button id="clear">Clear</button><code id="formula" aria-live="polite"></code></div>'
        f'{_grid_figure(charts)}</main><script type="application/json" id="data">{payload}</script>'
        f"<script>{THEME_SCRIPT}{CHART_SCRIPT}</script></body></html>"
    )


def render(wave, step=None, *, fragment=False, snapshot="", layout="", theme="dark"):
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
        nodes[idea["node"]] = catalog[idea["node"]] = idea
    probes = defaultdict(list)
    best = {}
    for batch, event in enumerate(episodes, 1):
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
        for target, label in ((0, "Start"), (index - 1, "Previous"), (index + 1, "Next")):
            if 0 <= target <= total and target != index:
                bar += f'<a href="?step={target}">{label}</a>'
        bar += (
            f'<input id="step" aria-label="Replay batch" type="range" min="0" max="{total}" value="{index}">'
            f'<a class="{"active" if live else ""}" href="/">Live / latest</a>'
        )
    large = len(nodes) > GRAPH_LIMIT
    if nodes and not large:
        bar += '<button type="button" data-reset>Reset layout</button>'
    if current in catalog or current:
        label = escape(_label(catalog[current]) if current in catalog else selected.get("label", "New idea"))
        lead = f"Running batch {active['batch']}" if active else "Latest probe"
        focus = f"{lead}: <strong>{label}</strong> · {_mode(selected)}"
        if selected.get("error"):
            focus += f" · {escape(selected['error'])}"
    else:
        focus = "Waiting for the first batch."
    content = f"<p>{focus}</p>"
    if nodes:
        shortlist = wave.get("shortlist", {}) if final else {}
        front = pareto_front(_complexity_rows({"episodes": episodes}))
        frontier = {row["node"] for row in front} & nodes.keys()
        links = {}
        if large:
            controls, graph, links = _browser(nodes, counts, best, current, frontier)
            content += controls
        else:
            graph = _graph(nodes, counts, best, current, frontier)
            if frontier:
                content += f'<strong class="key">● {len(frontier)} Pareto</strong>'
        inspectors = "".join(
            _inspector(
                node,
                idea,
                probes[node],
                shortlist.get(node),
                wave.get("baseline_exploration"),
                links.get(node, ""),
            )
            for node, idea in nodes.items()
        )
        content += f'<section class="{"browser" if large else "graph-shell"}">{graph}{inspectors}</section>'
        if not large:
            content += "<small>Click a node for probes and equations · Drag to move · AND requires every parent fit</small>"
    replay_note = wave.get("replay_note")
    note = f'<p role="note">{escape(replay_note)}</p>' if replay_note else ""
    main = (
        f'<main data-live="{str(live).lower()}" data-snapshot="{escape(snapshot)}" data-layout="{escape(layout)}">'
        f"<h1>Knowledge frontier</h1>{_nav('frontier', theme)}"
        f"{note}{bar}</div>{content}</main>"
    )
    if fragment:
        return main
    return (
        '<!doctype html><html lang="en"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width, initial-scale=1">'
        f'<title>Knowledge frontier</title><style>{STYLE}</style></head><body class="{theme}">{main}'
        f"<script>{SCRIPT}</script><script>{THEME_SCRIPT}</script></body></html>"
    )


def serve(args):
    """Bind to loopback and serve only the chosen wave, even before it exists."""
    path = args.run if args.run.suffix == ".json" else args.run / "wave.json"
    layout = sha256(os.fsencode(path.resolve())).hexdigest()[:16]

    class Handler(BaseHTTPRequestHandler):
        def _send(self, content, content_type, cache="no-store"):
            self.send_response(200)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(content)))
            self.send_header("Cache-Control", cache)
            self.end_headers()
            self.wfile.write(content)

        def do_GET(self):
            url = urlsplit(self.path)
            if url.path not in ("/", "/charts"):
                self.send_error(404)
                return
            query = parse_qs(url.query)
            try:
                step = int(query["step"][0]) if "step" in query else None
            except ValueError:
                self.send_error(400, "Invalid batch number")
                return
            try:
                with path.open("rb") as stream:
                    stat = os.fstat(stream.fileno())
                    snapshot = f"{stat.st_ino}-{stat.st_mtime_ns}"
                    wave = json.load(stream)
            except FileNotFoundError:
                wave, snapshot = {}, "waiting"
            except (OSError, ValueError):
                self.send_error(503, "Wave snapshot unavailable")
                return
            theme = "light" if query.get("theme", ["dark"])[0] == "light" else "dark"
            if url.path == "/charts":
                charts = None
                charts_path = path.parent / "charts.json"
                if charts_path.is_file():
                    try:
                        charts = json.loads(charts_path.read_text())
                    except (OSError, ValueError):
                        charts = None
                content = render_charts(wave, charts, snapshot=snapshot, layout=layout, theme=theme).encode()
            else:
                content = render(
                    wave, step, fragment="fragment" in query, snapshot=snapshot, layout=layout, theme=theme
                ).encode()
            self._send(content, "text/html; charset=utf-8")

        def log_message(self, format, *args):
            pass

    with ThreadingHTTPServer(("127.0.0.1", args.port), Handler) as server:
        print(f"http://127.0.0.1:{server.server_port}/", flush=True)
        with suppress(KeyboardInterrupt):
            server.serve_forever()
