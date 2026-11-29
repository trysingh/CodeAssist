/* Knowledge graph view (evidence / lineage / ontology), shared by /kg and the home-page modal. Needs Cytoscape (static/js/cytoscape.min.js) loaded first.
   window.KGGraph.mount(container, view, {onNodeSelect(node), onExpand(node) -> Promise<view>, theme: 'dark'|'light', height: 420})
     -> {highlightSid(sid), clearHighlight(), exportPng(), exportJson(), merge(view), fit(), destroy()}
   view = {mode, reason, nodes:[{id,label,kind,cls,status,sids,degree,score}], edges:[{id,source,target,label,kind,origin,valid_from,valid_to,sid}], stats}. */
(function (root) {
  'use strict';
  const KINDS = { relation: 'relation', fallback: 'fallback (RELATED_TO)', mention: 'mentioned in', supersedes: 'supersedes', subclass: 'subClassOf' };
  const CSS = `
.kgg{position:relative;font:13px/1.4 system-ui,-apple-system,Segoe UI,sans-serif;color:var(--kgg-fg);--kgg-bg:#0b1220;--kgg-fg:#e2e8f0;--kgg-mu:#94a3b8;--kgg-line:#26334d;--kgg-card:#111a2e;--kgg-acc:#38bdf8}
.kgg.light{--kgg-bg:#f8fafc;--kgg-fg:#0f172a;--kgg-mu:#475569;--kgg-line:#cbd5e1;--kgg-card:#ffffff;--kgg-acc:#0369a1}
.kgg *{box-sizing:border-box}
.kgg-bar{display:flex;flex-wrap:wrap;gap:.4rem .6rem;align-items:center;padding:.35rem .5rem;background:var(--kgg-card);border:1px solid var(--kgg-line);border-radius:8px 8px 0 0;font-size:12px}
.kgg-bar button{background:transparent;color:var(--kgg-fg);border:1px solid var(--kgg-line);border-radius:6px;padding:.15rem .55rem;cursor:pointer;font:inherit}
.kgg-bar button:hover,.kgg-bar button[aria-expanded=true]{border-color:var(--kgg-acc);color:var(--kgg-acc)}
.kgg-bar label{display:inline-flex;align-items:center;gap:.25rem;color:var(--kgg-mu);cursor:pointer}
.kgg-bar .kgg-sp{flex:1}.kgg-bar .kgg-stat{color:var(--kgg-mu)}
.kgg-stage{position:relative;background:var(--kgg-bg);border:1px solid var(--kgg-line);border-top:0;overflow:hidden}
.kgg-cy{position:absolute;inset:0}
.kgg-panel{position:absolute;top:8px;right:8px;width:236px;max-height:calc(100% - 16px);overflow:auto;background:var(--kgg-card);border:1px solid var(--kgg-line);border-radius:8px;padding:.6rem .7rem;display:none;box-shadow:0 6px 24px #0006}
.kgg-panel h4{margin:0 0 .3rem;font-size:13px;word-break:break-word}.kgg-panel .kgg-mu{color:var(--kgg-mu);font-size:12px}
.kgg-panel button{background:transparent;color:var(--kgg-fg);border:1px solid var(--kgg-line);border-radius:6px;padding:.1rem .45rem;margin:.15rem .2rem 0 0;cursor:pointer;font:inherit;font-size:12px}
.kgg-panel button:hover{border-color:var(--kgg-acc);color:var(--kgg-acc)}.kgg-panel .kgg-x{position:absolute;top:4px;right:4px;border:0}
.kgg-legend{position:absolute;left:8px;bottom:8px;max-width:300px;background:var(--kgg-card);border:1px solid var(--kgg-line);border-radius:8px;padding:.5rem .65rem;display:none;font-size:12px}
.kgg-legend .row{display:flex;align-items:center;gap:.45rem;margin:.15rem 0}.kgg-sw{display:inline-block;width:12px;height:12px;border-radius:50%;flex:0 0 auto}
.kgg-ln{display:inline-block;width:22px;height:0;border-top:2px solid #64748b;flex:0 0 auto}
.kgg-empty{display:flex;align-items:center;justify-content:center;height:100%;color:var(--kgg-mu);padding:1rem;text-align:center}
.kgg-a11y{margin-top:.35rem;font-size:12px;color:var(--kgg-mu)}.kgg-a11y ul{max-height:150px;overflow:auto;margin:.3rem 0 0;padding-left:1.1rem}
.kgg-toast{position:absolute;left:50%;bottom:10px;transform:translateX(-50%);background:var(--kgg-card);border:1px solid var(--kgg-line);border-radius:6px;padding:.2rem .6rem;font-size:12px;display:none}`;

  function esc(s) { return String(s == null ? '' : s).replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c])); }
  function hash(s) { let h = 2166136261; for (let i = 0; i < s.length; i++) { h ^= s.charCodeAt(i); h = Math.imul(h, 16777619); } return h >>> 0; }
  function classColor(cls) { return `hsl(${hash(String(cls || 'Entity')) % 360}, 55%, 52%)`; }   // stable per class name
  function download(name, href) { const a = document.createElement('a'); a.href = href; a.download = name; document.body.appendChild(a); a.click(); a.remove(); }
  function ensureStyle() { if (!document.getElementById('kgg-style')) { const s = document.createElement('style'); s.id = 'kgg-style'; s.textContent = CSS; document.head.appendChild(s); } }

  function nodeEl(n) { return { group: 'nodes', data: Object.assign({}, n, { sids: n.sids || [], label: n.label || n.id, kind: n.kind || 'entity', cls: n.cls || (n.kind === 'version' ? 'Document' : 'Entity') }) }; }
  function edgeEl(e) { return { group: 'edges', data: Object.assign({}, e, { id: e.id || (e.source + '>' + e.target + ':' + (e.label || '')), label: e.label || '', kind: e.kind || 'relation' }) }; }

  function mount(container, view, opts) {
    opts = opts || {};
    ensureStyle();
    const light = opts.theme === 'light';
    container.innerHTML = '';
    const rootEl = document.createElement('div');
    rootEl.className = 'kgg' + (light ? ' light' : '');
    container.appendChild(rootEl);
    const modeOf = () => (view && view.mode) || 'evidence';
    const state = { fallback: true, versions: true, superseded: true, cy: null, view: view || { nodes: [], edges: [] }, destroyed: false, hit: null };
    const api = { highlightSid, clearHighlight, exportPng, exportJson, merge, fit, destroy, get cy() { return state.cy; } };
    if (!view || !view.nodes || !view.nodes.length || typeof root.cytoscape !== 'function') {
      rootEl.innerHTML = `<div class="kgg-stage" style="height:${opts.height || 420}px;border-top:1px solid var(--kgg-line);border-radius:8px"><div class="kgg-empty">${esc((view && view.reason) || (typeof root.cytoscape !== 'function' ? 'Graph library not loaded.' : 'Nothing to show.'))}</div></div>`;
      return Object.assign(api, { highlightSid() {}, clearHighlight() {}, merge() {}, fit() {}, exportPng() { return null; }, exportJson() { return state.view; }, destroy() { container.innerHTML = ''; } });
    }
    rootEl.innerHTML = `<div class="kgg-bar" role="toolbar" aria-label="Graph controls">
        <button type="button" data-a="legend" aria-expanded="false">Legend</button>
        <label><input type="checkbox" data-f="fallback" checked> fallback edges</label>
        <label><input type="checkbox" data-f="versions" checked> versions</label>
        <label><input type="checkbox" data-f="superseded" checked> superseded</label>
        <span class="kgg-sp"></span><span class="kgg-stat" data-r="stat"></span>
        <button type="button" data-a="fit">Fit</button><button type="button" data-a="png">PNG</button><button type="button" data-a="json">JSON</button></div>
      <div class="kgg-stage" style="height:${opts.height || 420}px"><div class="kgg-cy" role="img" aria-label="Knowledge graph"></div>
        <div class="kgg-panel" aria-live="polite"></div><div class="kgg-legend"></div><div class="kgg-toast"></div></div>
      <details class="kgg-a11y"><summary>Graph as text</summary><ul data-r="triples"></ul></details>`;
    const q = s => rootEl.querySelector(s);
    const panel = q('.kgg-panel'), legend = q('.kgg-legend'), toast = q('.kgg-toast');

    const fg = light ? '#0f172a' : '#e2e8f0', edgeC = light ? '#94a3b8' : '#64748b';
    const nodeColor = n => n.data('kind') === 'version' ? (n.data('status') && n.data('status') !== 'Active' ? '#6b7280' : '#475f86') : classColor(n.data('cls'));
    const size = n => {
      if (n.data('kind') === 'class') return 26 + Math.min(40, Math.sqrt(n.data('count') || 0) * 8);
      if (n.data('kind') === 'version') return 20;
      return 20 + Math.min(22, n.degree(false) * 2.5) + (n.data('kind') === 'anchor' ? 8 : 0);
    };
    const cy = state.cy = root.cytoscape({
      container: q('.kgg-cy'), elements: [], minZoom: 0.15, maxZoom: 3.5, wheelSensitivity: 0.25, boxSelectionEnabled: false,
      style: [
        { selector: 'node', style: { 'background-color': nodeColor, width: size, height: size, label: 'data(label)', color: fg, 'font-size': 10, 'text-valign': 'bottom', 'text-margin-y': 3,
          'text-wrap': 'ellipsis', 'text-max-width': 110, 'text-outline-color': light ? '#f8fafc' : '#0b1220', 'text-outline-width': 2, 'border-width': 1, 'border-color': light ? '#94a3b8' : '#1e293b' } },
        { selector: 'node[kind="anchor"]', style: { 'border-width': 4, 'border-color': '#fbbf24', 'font-weight': 'bold' } },
        { selector: 'node[kind="version"]', style: { shape: 'round-rectangle', width: 34, height: 20, 'text-max-width': 130, 'border-color': '#7c93bd' } },
        { selector: 'node[kind="class"]', style: { 'text-valign': 'center', 'text-max-width': 90, 'font-size': 10, color: '#fff', 'text-outline-color': '#0008' } },
        { selector: 'node[status = "Superseded"], node[status = "Tombstoned"], node[status = "Deprecated"]', style: { opacity: 0.5, 'background-color': '#6b7280', 'border-style': 'dashed' } },
        { selector: 'edge', style: { width: 1.4, 'line-color': edgeC, 'target-arrow-color': edgeC, 'target-arrow-shape': 'triangle', 'arrow-scale': 0.8, 'curve-style': 'bezier', label: '', 'font-size': 9, color: fg,
          'text-background-color': light ? '#f8fafc' : '#0b1220', 'text-background-opacity': 0.85, 'text-background-padding': 2, 'text-rotation': 'autorotate', opacity: 0.85 } },
        { selector: 'edge[kind="fallback"]', style: { 'line-style': 'dashed', 'line-color': '#94a3b8', 'target-arrow-color': '#94a3b8' } },
        { selector: 'edge[kind="mention"]', style: { 'line-style': 'dotted', 'target-arrow-shape': 'none', width: 1, 'line-color': '#4b5d7e' } },
        { selector: 'edge[kind="supersedes"]', style: { 'line-color': '#f59e0b', 'target-arrow-color': '#f59e0b', width: 2 } },
        { selector: 'edge[kind="subclass"]', style: { 'line-color': '#a78bfa', 'target-arrow-color': '#a78bfa', 'target-arrow-shape': 'triangle-backcurve' } },
        { selector: 'edge.lab, edge:selected', style: { label: 'data(label)' } },
        { selector: '.dim', style: { opacity: 0.12 } },
        { selector: 'node.hit', style: { 'border-width': 4, 'border-color': '#22d3ee', opacity: 1 } },
        { selector: 'edge.hit', style: { 'line-color': '#22d3ee', 'target-arrow-color': '#22d3ee', width: 3, opacity: 1, label: 'data(label)' } },
        { selector: 'node:selected', style: { 'border-width': 4, 'border-color': '#f472b6' } },
        { selector: '.hidden', style: { display: 'none' } },
      ],
    });

    const layoutOpts = (incremental) => {
      if (modeOf() === 'lineage') return { name: 'concentric', animate: false, padding: 30, minNodeSpacing: 40, concentric: n => (n.data('sids').length ? 10 : 1) + n.degree(false), levelWidth: () => 2 };
      return { name: 'cose', animate: !!incremental, animationDuration: 350, randomize: !incremental, fit: !incremental, padding: 30, nodeRepulsion: () => 26000, idealEdgeLength: () => 110, edgeElasticity: () => 80,
        gravity: 0.6, numIter: 1200, boundingBox: { x1: 0, y1: 0, w: Math.max(400, cy.width() * 1.3), h: Math.max(300, cy.height() * 1.3) }, nodeDimensionsIncludeLabels: true, componentSpacing: 60 };
    };

    function refresh() {
      cy.nodes().forEach(n => n.data('deg', n.degree(false)));
      cy.style().update();
      applyFilters();
      const nn = cy.nodes().length, ne = cy.edges().length;
      q('[data-r=stat]').textContent = `${nn} nodes · ${ne} edges` + (state.view.stats && state.view.stats.pruned ? ` · ${state.view.stats.pruned} pruned` : '');
      q('.kgg-cy').setAttribute('aria-label', `Knowledge graph, ${nn} nodes and ${ne} edges. A text version follows below the graph.`);
      renderTriples(); renderLegend();
    }
    function applyFilters() {
      cy.elements().removeClass('hidden');
      if (!state.fallback) cy.edges('[kind="fallback"]').addClass('hidden');
      if (!state.versions) cy.nodes('[kind="version"]').addClass('hidden');
      if (!state.superseded) cy.nodes('[kind="version"][status != "Active"]').addClass('hidden');
    }
    function renderTriples() {
      const label = id => { const n = cy.getElementById(id); return n.length ? n.data('label') : id; };
      q('[data-r=triples]').innerHTML = cy.edges().map(e => {
        const d = e.data(), sid = d.sid ? ` [${d.sid}]` : '';
        return `<li>${esc(label(d.source))} — ${esc(d.kind === 'fallback' ? 'RELATED_TO (asserted ' + d.label + ')' : d.label)} → ${esc(label(d.target))}${esc(sid)}</li>`;
      }).join('') || '<li>No relations.</li>';
    }
    function renderLegend() {
      const classes = Array.from(new Set(cy.nodes().filter(n => n.data('kind') !== 'version').map(n => n.data('cls')))).sort();
      const present = new Set(cy.edges().map(e => e.data('kind')));
      const ln = (style, color) => `<span class="kgg-ln" style="border-top:2px ${style} ${color}"></span>`;
      legend.innerHTML = '<div class="row"><span class="kgg-sw" style="background:#777;border:3px solid #fbbf24"></span>anchor (matched the question)</div>' +
        '<div class="row"><span class="kgg-sw" style="background:#475f86;border-radius:3px"></span>document version</div>' +
        '<div class="row"><span class="kgg-sw" style="background:#6b7280;opacity:.5"></span>superseded version</div>' +
        (present.has('relation') ? `<div class="row">${ln('solid', edgeC)}relation</div>` : '') + (present.has('fallback') ? `<div class="row">${ln('dashed', '#94a3b8')}fallback (RELATED_TO)</div>` : '') +
        (present.has('mention') ? `<div class="row">${ln('dotted', '#4b5d7e')}mentioned in</div>` : '') + (present.has('supersedes') ? `<div class="row">${ln('solid', '#f59e0b')}supersedes</div>` : '') +
        (present.has('subclass') ? `<div class="row">${ln('solid', '#a78bfa')}subClassOf</div>` : '') +
        (classes.length ? '<div style="margin-top:.35rem;color:var(--kgg-mu)">Classes</div>' + classes.map(c => `<div class="row"><span class="kgg-sw" style="background:${classColor(c)}"></span>${esc(c)}</div>`).join('') : '');
    }

    function payload(n, sid) { const d = n.data(); return { id: d.id, label: d.label, kind: d.kind, cls: d.cls, status: d.status || null, sids: (d.sids || []).slice(), sid: sid || null }; }
    function showPanel(n) {
      const d = n.data();
      const mentions = n.connectedEdges('[kind="mention"]').length;
      const canExpand = typeof opts.onExpand === 'function' && (d.kind === 'anchor' || d.kind === 'entity') && !d.expanded;
      panel.innerHTML = `<button type="button" class="kgg-x" data-a="close" aria-label="Close">×</button><h4>${esc(d.label)}</h4>
        <div class="kgg-mu">${esc(d.kind)}${d.cls && d.kind !== 'class' ? ' · ' + esc(d.cls) : ''}${d.status ? ' · ' + esc(d.status) : ''}</div>
        <div class="kgg-mu">${d.kind === 'class' ? 'entities: ' + (d.count || 0) + ' · ' : ''}relations: ${n.connectedEdges().filter(e => e.data('kind') !== 'mention').length} · ${d.kind === 'version' ? 'mentioning entities' : 'mentions in cited versions'}: ${mentions}</div>
        ${(d.sids || []).length ? '<div style="margin-top:.35rem">Citations: ' + d.sids.map(s => `<button type="button" data-sid="${esc(s)}">${esc(s)}</button>`).join('') + '</div>' : ''}
        ${canExpand ? '<div style="margin-top:.4rem"><button type="button" data-a="expand">Expand neighbours</button></div>' : ''}`;
      panel.style.display = 'block';
    }
    function setToast(msg) { toast.textContent = msg; toast.style.display = msg ? 'block' : 'none'; if (msg) setTimeout(() => { toast.style.display = 'none'; }, 2200); }

    cy.on('tap', 'node', evt => { const n = evt.target; showPanel(n); if (opts.onNodeSelect) opts.onNodeSelect(payload(n)); });
    cy.on('tap', evt => { if (evt.target === cy) { panel.style.display = 'none'; } });
    cy.on('mouseover', 'edge', e => e.target.addClass('lab'));
    cy.on('mouseout', 'edge', e => { if (!zoomLabels()) e.target.removeClass('lab'); });
    const zoomLabels = () => cy.zoom() > 1.4;
    cy.on('zoom', () => { if (zoomLabels()) cy.edges().addClass('lab'); else cy.edges().removeClass('lab'); });

    panel.addEventListener('click', async ev => {
      const b = ev.target.closest('button'); if (!b) return;
      const n = cy.$(':selected').nodes()[0];
      if (b.dataset.a === 'close') { panel.style.display = 'none'; return; }
      if (b.dataset.sid && n) { highlightSid(b.dataset.sid); if (opts.onNodeSelect) opts.onNodeSelect(payload(n, b.dataset.sid)); return; }
      if (b.dataset.a === 'expand' && n) {
        b.disabled = true; b.textContent = 'Expanding…';
        try {
          const res = await opts.onExpand(payload(n));
          const added = res ? merge(res, n.id()) : 0;
          n.data('expanded', true);
          setToast(added ? `+${added} node${added > 1 ? 's' : ''}` : 'No further neighbours');
        } catch (e) { setToast('Expand failed: ' + (e && e.message ? e.message : e)); }
        showPanel(n);
      }
    });
    rootEl.querySelector('.kgg-bar').addEventListener('click', ev => {
      const b = ev.target.closest('button'); if (!b) return;
      if (b.dataset.a === 'legend') { const open = legend.style.display !== 'block'; legend.style.display = open ? 'block' : 'none'; b.setAttribute('aria-expanded', String(open)); }
      else if (b.dataset.a === 'fit') fit();
      else if (b.dataset.a === 'png') exportPng();
      else if (b.dataset.a === 'json') exportJson();
    });
    rootEl.querySelector('.kgg-bar').addEventListener('change', ev => { const f = ev.target.dataset.f; if (f) { state[f] = ev.target.checked; applyFilters(); } });

    function merge(v, centerId) {
      if (!v) return 0;
      const have = new Set(cy.elements().map(e => e.id()));
      const center = centerId ? cy.getElementById(centerId) : null;
      const nn = (v.nodes || []).filter(n => !have.has(n.id)), ne = (v.edges || []).filter(e => !have.has(e.id || (e.source + '>' + e.target + ':' + (e.label || ''))));
      if (!nn.length && !ne.length) return 0;
      const els = cy.add([...nn.map(nodeEl), ...ne.filter(e => (have.has(e.source) || nn.some(n => n.id === e.source)) && (have.has(e.target) || nn.some(n => n.id === e.target))).map(edgeEl)]);
      if (center && center.length) {
        const p = center.position(), k = Math.max(1, nn.length);
        nn.forEach((n, i) => { const a = (2 * Math.PI * i) / k, r = 70 + 6 * k; cy.getElementById(n.id).position({ x: p.x + r * Math.cos(a), y: p.y + r * Math.sin(a) }); });
      }
      state.view.nodes = state.view.nodes.concat(nn); state.view.edges = state.view.edges.concat(ne);
      refresh();
      cy.layout(layoutOpts(true)).run();
      if (state.hit) highlightSid(state.hit);
      return els.nodes().length;
    }

    function highlightSid(sid) {
      if (!sid) { clearHighlight(); return; }
      state.hit = sid;
      cy.elements().removeClass('hit dim');
      const nodes = cy.nodes().filter(n => (n.data('sids') || []).indexOf(sid) >= 0);
      const edges = cy.edges().filter(e => e.data('sid') === sid);
      const hit = nodes.union(edges).union(edges.connectedNodes());
      if (!hit.length) { setToast(`${sid}: no graph elements`); return; }
      cy.elements().not(hit).addClass('dim'); hit.addClass('hit');
      cy.animate({ fit: { eles: hit.filter(e => !e.hasClass('hidden')), padding: 70 }, duration: 250 });
    }
    function clearHighlight() { state.hit = null; cy.elements().removeClass('hit dim'); }
    function fit() { cy.fit(cy.elements().not('.hidden'), 30); }
    function exportPng() {
      const url = cy.png({ full: true, scale: 2, bg: light ? '#f8fafc' : '#0b1220' });
      download('knowledge-graph.png', url);
      return url;
    }
    function exportJson() {
      const out = { mode: modeOf(), reason: state.view.reason || '', stats: state.view.stats || {},
        nodes: cy.nodes().map(n => Object.assign({}, n.data(), { x: Math.round(n.position('x')), y: Math.round(n.position('y')) })),
        edges: cy.edges().map(e => Object.assign({}, e.data())) };
      const url = URL.createObjectURL(new Blob([JSON.stringify(out, null, 2)], { type: 'application/json' }));
      download('knowledge-graph.json', url); setTimeout(() => URL.revokeObjectURL(url), 2000);
      return out;
    }
    function destroy() { if (state.destroyed) return; state.destroyed = true; try { cy.destroy(); } catch (e) { /* already gone */ } container.innerHTML = ''; }

    state.view = { mode: view.mode, reason: view.reason, stats: view.stats, nodes: view.nodes.slice(), edges: view.edges.slice() };
    cy.add([...view.nodes.map(nodeEl), ...view.edges.map(edgeEl)]);
    refresh();
    cy.layout(layoutOpts(false)).run();
    if (modeOf() === 'lineage') cy.fit(undefined, 30);
    return api;
  }

  /* onExpand helper: fetch(`/api/v1/kg/libraries/{id}/entities/{entity}/neighbors`) */
  function neighborsFetcher(libraryId, limit) {
    return async function (node) {
      const r = await fetch(`/api/v1/kg/libraries/${encodeURIComponent(libraryId)}/entities/${encodeURIComponent(node.id)}/neighbors?limit=${limit || 25}`);
      if (!r.ok) throw new Error('HTTP ' + r.status);
      return r.json();
    };
  }
  root.KGGraph = { mount, neighborsFetcher, classColor };
  if (typeof module !== 'undefined' && module.exports) module.exports = root.KGGraph;
})(typeof window !== 'undefined' ? window : globalThis);
