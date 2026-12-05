(() => {
  'use strict';

  const SVG_NS = 'http://www.w3.org/2000/svg';
  const CX = 300;
  const CY = 330;
  const SX = 41.5;
  const SY = 35.8;
  const HOLE_R = 14.2;
  const PIECE_R = 13.6;
  const HIT_R = 20.5;

  const STAR_BOUNDARY_AXIAL = [
    [4, -8], [4, -4], [8, -4], [4, 0], [4, 4], [0, 4],
    [-4, 8], [-4, 4], [-8, 4], [-4, 0], [-4, -4], [0, -4],
  ];

  const DIRECTIONS = [[1, 0], [0, 1], [-1, 1], [-1, 0], [0, -1], [1, -1]];

  function buildCoordinates() {
    const map = new Map();
    for (let q = -4; q <= 4; q++) {
      for (let r = -4; r <= 4; r++) {
        if (Math.abs(q + r) <= 4) map.set(`${q},${r}`, [q, r]);
      }
    }
    for (let depth = 1; depth <= 4; depth++) {
      for (let q = depth; q <= 4; q++) {
        let a = q;
        let b = -4 - depth;
        for (let k = 0; k < 6; k++) {
          map.set(`${a},${b}`, [a, b]);
          const na = -b;
          const nb = a + b;
          a = na;
          b = nb;
        }
      }
    }
    const cells = Array.from(map.values()).sort((u, v) => (u[1] - v[1]) || (u[0] - v[0]));
    const ids = new Map();
    cells.forEach((c, idx) => ids.set(`${c[0]},${c[1]}`, idx));
    const neighbors = cells.map(([q, r]) => {
      const list = [];
      for (const [dq, dr] of DIRECTIONS) {
        const id = ids.get(`${q + dq},${r + dr}`);
        if (id !== undefined) list.push(id);
      }
      return list;
    });
    return { cells, neighbors };
  }

  const GEOM = buildCoordinates();
  const HOME_P1 = new Set([0, 1, 2, 3, 4, 5, 6, 7, 8, 9]);
  const HOME_P2 = new Set([111, 112, 113, 114, 115, 116, 117, 118, 119, 120]);

  function initBoard() {
    return Array.from({ length: 121 }, (_, i) => (HOME_P1.has(i) ? 1 : HOME_P2.has(i) ? 2 : 0));
  }

  // Persistent connection & session config
  const STORAGE_API = 'cc121_web_api_base';
  const STORAGE_TOKEN = 'cc121_web_token';
  const STORAGE_SESSION = 'cc121_web_session_id';
  const STORAGE_TESTER = 'cc121_web_tester';

  function normalizeApiBase(raw) {
    return String(raw || '').trim().replace(/\/+$/, '');
  }

  function loadInitialConfig() {
    const params = new URLSearchParams(window.location.search);
    let apiBase = localStorage.getItem(STORAGE_API) || '';
    let token = localStorage.getItem(STORAGE_TOKEN) || '';
    let fromUrl = false;
    if (params.has('api')) {
      apiBase = normalizeApiBase(params.get('api'));
      localStorage.setItem(STORAGE_API, apiBase);
      fromUrl = true;
    }
    if (params.has('token')) {
      token = (params.get('token') || '').trim();
      localStorage.setItem(STORAGE_TOKEN, token);
      fromUrl = true;
    }
    // If hosted on a local/tunnel origin (not github.io), default to same-origin when unset
    if (!fromUrl && !window.location.hostname.endsWith('github.io')) {
      apiBase = '';
    }
    return { apiBase: normalizeApiBase(apiBase), token };
  }

  const state = {
    ...loadInitialConfig(),
    connected: false,
    authRequired: false,
    sessionId: localStorage.getItem(STORAGE_SESSION) || '',
    game: null,
    selected: null,
    busy: false,
    animating: false,
    animBoard: null,
    optimisticBoard: null,
    dragSource: null,
    dragMoved: false,
    lastPointerPos: null,
    analysisOpen: false,
    analysis: null,
    analysisAbort: null,
    focusedCandPathKey: null,
    pollTimer: null,
    submitFilter: 'human_beat_v3',
    selectedArchiveId: '',
    archiveDetailCache: {},
    draft: {
      ai1: 'human',
      ai2: 'v3',
      useBook: false,
      bottomFirst: true,
      testerName: localStorage.getItem(STORAGE_TESTER) || '',
    },
  };

  // DOM refs
  const $ = (id) => document.getElementById(id);
  const el = {
    cardP1: $('card-p1'),
    cardP2: $('card-p2'),
    p1Name: $('p1-name'),
    p1Sub: $('p1-sub'),
    p2Name: $('p2-name'),
    p2Sub: $('p2-sub'),
    connBadge: $('conn-badge'),
    connText: $('conn-text'),
    turnInfo: $('turn-info'),
    banner: $('banner'),
    boardSvg: $('board-svg'),
    boardTip: $('board-tip'),
    layerPlate: $('layer-plate'),
    layerGrid: $('layer-grid'),
    layerHoles: $('layer-holes'),
    layerLastMove: $('layer-last-move'),
    layerRoutes: $('layer-routes'),
    layerTargets: $('layer-targets'),
    layerPieces: $('layer-pieces'),
    layerOverlays: $('layer-overlays'),
    layerAnim: $('layer-anim'),
    layerHits: $('layer-hits'),
    drawer: $('analysis-drawer'),
    analysisBadge: $('analysis-badge'),
    analysisTelemetry: $('analysis-telemetry'),
    wdlBox: $('wdl-box'),
    wdlStateBox: $('wdl-state-box'),
    wdlP1: $('wdl-p1'),
    wdlDraw: $('wdl-draw'),
    wdlP2: $('wdl-p2'),
    barP1: $('bar-p1'),
    barDraw: $('bar-draw'),
    barP2: $('bar-p2'),
    candCount: $('cand-count'),
    candSortHint: $('cand-sort-hint'),
    candList: $('cand-list'),
    btnUndo: $('btn-undo'),
    btnNew: $('btn-new'),
    btnToggleAnalysis: $('btn-toggle-analysis'),
    btnCloseAnalysis: $('btn-close-analysis'),
    btnNote: $('btn-note'),
    btnOpenSettings: $('btn-open-settings'),
    modalSettings: $('modal-settings'),
    btnCloseSettings: $('btn-close-settings'),
    presetFirst: $('preset-first'),
    presetSecond: $('preset-second'),
    presetPvp: $('preset-pvp'),
    presetFlip: $('preset-flip'),
    labelP1Pos: $('label-p1-pos'),
    labelP2Pos: $('label-p2-pos'),
    selectP1: $('select-p1'),
    selectP2: $('select-p2'),
    chkBook: $('chk-book'),
    inputTester: $('input-tester'),
    btnStartGame: $('btn-start-game'),
    serverDetails: $('server-details'),
    inputApi: $('input-api'),
    inputToken: $('input-token'),
    btnSaveServer: $('btn-save-server'),
    btnCopyShare: $('btn-copy-share'),
    serverTestMsg: $('server-test-msg'),
    modalNote: $('modal-note'),
    btnCloseNote: $('btn-close-note'),
    tabSubmitGame: $('tab-submit-game'),
    tabSubmissionsList: $('tab-submissions-list'),
    tabSubCount: $('tab-sub-count'),
    panelSubmitGame: $('panel-submit-game'),
    panelSubmissionsList: $('panel-submissions-list'),
    submitSummaryBox: $('submit-summary-box'),
    submitTierBadge: $('submit-tier-badge'),
    submitSummaryDesc: $('submit-summary-desc'),
    submitAuditChips: $('submit-audit-chips'),
    currentCurveBox: $('current-curve-box'),
    optionalNoteDetails: $('optional-note-details'),
    notePly: $('note-ply'),
    inputSubmitTester: $('input-submit-tester'),
    inputNoteText: $('input-note-text'),
    btnSubmitRecord: $('btn-submit-record'),
    btnSaveNote: $('btn-save-note'),
    noteStatus: $('note-status'),
    statBeatV3: $('stat-beat-v3'),
    statBeatAi: $('stat-beat-ai'),
    statTotalSub: $('stat-total-sub'),
    archiveDirHint: $('archive-dir-hint'),
    filterBeatV3: $('filter-beat-v3'),
    filterBeatAi: $('filter-beat-ai'),
    filterAllSub: $('filter-all-sub'),
    btnExportBeatV3: $('btn-export-beat-v3'),
    btnExportBeatAi: $('btn-export-beat-ai'),
    btnExportAll: $('btn-export-all'),
    archiveDetailBox: $('archive-detail-box'),
    submissionsList: $('submissions-list'),
  };

  function svgEl(tag, attrs = {}) {
    const node = document.createElementNS(SVG_NS, tag);
    for (const [k, v] of Object.entries(attrs)) {
      node.setAttribute(k, String(v));
    }
    return node;
  }

  function isFlipped() {
    return state.game ? Boolean(state.game.bottom_first) : Boolean(state.draft.bottomFirst);
  }

  function posToPx(pos, flip = isFlipped()) {
    let [q, r] = GEOM.cells[pos];
    if (flip) {
      q = -q;
      r = -r;
    }
    return [CX + (q + r / 2) * SX, CY + r * SY];
  }

  function formatVisits(n) {
    n = Math.round(Number(n) || 0);
    if (n >= 10000) return `${Math.round(n / 1000)}K`;
    if (n >= 1000) return `${(n / 1000).toFixed(1)}K`;
    return String(n);
  }

  function formatPct(val, proven = false) {
    if (val === null || val === undefined) return '未估计';
    if (!proven && val >= 0.9995) return '>99.9%';
    if (!proven && val < 0.0005) return '<0.1%';
    return `${(val * 100).toFixed(1)}%`;
  }

  function setConnStatus(mode, text) {
    el.connBadge.className = `conn-badge ${mode}`;
    el.connText.textContent = text;
  }

  function showBanner(kind, message, actionLabel = '', onAction = null) {
    el.banner.className = `banner ${kind}`;
    el.banner.innerHTML = '';
    const span = document.createElement('span');
    span.textContent = message;
    el.banner.appendChild(span);
    if (actionLabel && onAction) {
      const btn = document.createElement('button');
      btn.type = 'button';
      btn.textContent = actionLabel;
      btn.addEventListener('click', onAction);
      el.banner.appendChild(btn);
    }
  }

  function hideBanner() {
    el.banner.className = 'banner hidden';
    el.banner.innerHTML = '';
  }

  async function apiFetch(path, options = {}, { timeoutMs = 14000, retries = 2, signal = null } = {}) {
    const base = state.apiBase;
    const url = `${base}${path}`;
    const headers = { ...(options.headers || {}) };
    if (options.body && !headers['Content-Type']) {
      headers['Content-Type'] = 'application/json';
    }
    if (state.token) {
      headers['X-CC121-Token'] = state.token;
    }

    let lastErr = null;
    for (let attempt = 0; attempt <= retries; attempt++) {
      if (signal && signal.aborted) {
        const abortErr = new Error('请求已取消');
        abortErr.aborted = true;
        throw abortErr;
      }
      const ctrl = new AbortController();
      const timer = setTimeout(() => ctrl.abort(), timeoutMs);
      const onOuterAbort = () => ctrl.abort();
      if (signal) signal.addEventListener('abort', onOuterAbort, { once: true });
      try {
        const resp = await fetch(url, { ...options, headers, signal: ctrl.signal });
        let data = {};
        try {
          data = await resp.json();
        } catch (_) {
          data = {};
        }
        if (!resp.ok) {
          const err = new Error(data.error || `请求失败 (${resp.status})`);
          err.status = resp.status;
          // Retry transient gateway/tunnel errors (502/503/504)
          if (resp.status >= 502 && resp.status <= 504 && attempt < retries) {
            lastErr = err;
            await new Promise((r) => setTimeout(r, 350 * (attempt + 1)));
            continue;
          }
          throw err;
        }
        return data;
      } catch (err) {
        if (signal && signal.aborted) {
          err.aborted = true;
          throw err;
        }
        lastErr = err.name === 'AbortError' ? new Error('网络响应超时，正在重试…') : err;
        if ((err.status && err.status >= 400 && err.status < 500) || attempt >= retries) {
          throw lastErr;
        }
        await new Promise((r) => setTimeout(r, 350 * (attempt + 1)));
      } finally {
        clearTimeout(timer);
        if (signal) signal.removeEventListener('abort', onOuterAbort);
      }
    }
    throw lastErr || new Error('网络连接失败');
  }

  // Static board skeleton (plate + grid + holes + transparent hit targets)
  function renderBoardSkeleton() {
    const flip = isFlipped();

    // Hexagram wooden plate
    el.layerPlate.innerHTML = '';
    const pts = STAR_BOUNDARY_AXIAL.map(([q, r], idx) => {
      const px = CX + (q + r / 2) * SX;
      const py = CY + r * SY;
      const vx = px - CX;
      const vy = py - CY;
      const d = Math.hypot(vx, vy) || 1;
      const pad = HOLE_R * (idx % 2 === 0 ? 2.15 : 1.18);
      return `${(px + (vx / d) * pad).toFixed(1)},${(py + (vy / d) * pad).toFixed(1)}`;
    }).join(' ');
    el.layerPlate.appendChild(svgEl('polygon', {
      points: pts,
      fill: '#ece5d6',
      stroke: '#ccc1ad',
      'stroke-width': 2.2,
      filter: 'url(#plate-shadow)',
    }));

    // Grid lines
    el.layerGrid.innerHTML = '';
    for (let s = 0; s < 121; s++) {
      const [x1, y1] = posToPx(s, flip);
      for (const dst of GEOM.neighbors[s]) {
        if (dst > s) {
          const [x2, y2] = posToPx(dst, flip);
          el.layerGrid.appendChild(svgEl('line', {
            x1: x1.toFixed(1), y1: y1.toFixed(1),
            x2: x2.toFixed(1), y2: y2.toFixed(1),
            stroke: '#d2c8b8',
            'stroke-width': 1.1,
          }));
        }
      }
    }

    // Holes + hit targets
    el.layerHoles.innerHTML = '';
    el.layerHits.innerHTML = '';
    for (let s = 0; s < 121; s++) {
      const [q, r] = GEOM.cells[s];
      const [x, y] = posToPx(s, flip);
      let fill = '#e2dbcd';
      if (HOME_P1.has(s)) fill = '#f4d6d2';
      else if (HOME_P2.has(s)) fill = '#cce8ec';
      else if (Math.max(Math.abs(q), Math.abs(r), Math.abs(q + r)) > 4) fill = '#e1dee6';

      el.layerHoles.appendChild(svgEl('circle', {
        cx: x.toFixed(1), cy: y.toFixed(1), r: HOLE_R,
        fill, stroke: '#c0b6a6', 'stroke-width': 1.4,
      }));
    }
  }

  function clientToSvgCoords(clientX, clientY) {
    const rect = el.boardSvg.getBoundingClientRect();
    if (!rect.width || !rect.height) return null;
    // Account for preserveAspectRatio="xMidYMid meet" on viewBox 0 0 600 660
    const vbW = 600;
    const vbH = 660;
    const scale = Math.min(rect.width / vbW, rect.height / vbH);
    const drawnW = vbW * scale;
    const drawnH = vbH * scale;
    const offsetX = rect.left + (rect.width - drawnW) / 2;
    const offsetY = rect.top + (rect.height - drawnH) / 2;
    return [(clientX - offsetX) / scale, (clientY - offsetY) / scale];
  }

  function hitTestBoardPos(clientX, clientY, preferTargets = false) {
    const pt = clientToSvgCoords(clientX, clientY);
    if (!pt) return null;
    const [sx, sy] = pt;
    const flip = isFlipped();

    // When a piece is already selected, bias hit-testing toward its legal target holes for effortless finger tapping
    if (preferTargets && state.selected !== null && state.game && state.game.legal_moves) {
      const legal = state.game.legal_moves[String(state.selected)] || [];
      let bestTarget = null;
      let bestDist = 27.0;
      for (const path of legal) {
        const dst = path[path.length - 1];
        const [x, y] = posToPx(dst, flip);
        const d = Math.hypot(sx - x, sy - y);
        if (d < bestDist) {
          bestDist = d;
          bestTarget = dst;
        }
      }
      if (bestTarget !== null) return bestTarget;
    }

    let best = null;
    let bestDist = 25.0;
    for (let s = 0; s < 121; s++) {
      const [x, y] = posToPx(s, flip);
      const d = Math.hypot(sx - x, sy - y);
      if (d < bestDist) {
        bestDist = d;
        best = s;
      }
    }
    return best;
  }

  function drawArrowRoute(container, path, color, { dashed = false, showNumbers = true, width = 3.8, offset = [0, 0] } = {}) {
    if (!path || path.length < 2) return;
    const pts = path.map((pos) => {
      const [x, y] = posToPx(pos);
      return [x + offset[0], y + offset[1]];
    });
    for (let i = 0; i < pts.length - 1; i++) {
      const [x1, y1] = pts[i];
      const [x2, y2] = pts[i + 1];
      const dx = x2 - x1;
      const dy = y2 - y1;
      const dist = Math.hypot(dx, dy);
      if (dist < 1) continue;
      const ux = dx / dist;
      const uy = dy / dist;
      const sPad = i === 0 ? PIECE_R * 0.9 : (showNumbers ? 9 : 4);
      const ePad = i === pts.length - 2 ? HOLE_R * 0.9 : (showNumbers ? 9 : 4);
      const sx = x1 + ux * sPad;
      const sy = y1 + uy * sPad;
      const ex = x2 - ux * ePad;
      const ey = y2 - uy * ePad;
      const seg = Math.hypot(ex - sx, ey - sy);
      if (seg < 4) continue;

      const lineAttrs = {
        x1: sx.toFixed(1), y1: sy.toFixed(1),
        x2: ex.toFixed(1), y2: ey.toFixed(1),
        stroke: color,
        'stroke-width': width,
        'stroke-linecap': 'round',
      };
      if (dashed) lineAttrs['stroke-dasharray'] = '7 5';
      container.appendChild(svgEl('line', lineAttrs));

      const mx = sx + ux * seg * 0.56;
      const my = sy + uy * seg * 0.56;
      const px = -uy;
      const py = ux;
      const asz = dashed ? 7.5 : 9;
      const tip = [mx + ux * asz * 0.68, my + uy * asz * 0.68];
      const left = [mx - ux * asz * 0.45 + px * asz * 0.55, my - uy * asz * 0.45 + py * asz * 0.55];
      const right = [mx - ux * asz * 0.45 - px * asz * 0.55, my - uy * asz * 0.45 - py * asz * 0.55];
      container.appendChild(svgEl('polygon', {
        points: `${tip[0].toFixed(1)},${tip[1].toFixed(1)} ${left[0].toFixed(1)},${left[1].toFixed(1)} ${right[0].toFixed(1)},${right[1].toFixed(1)}`,
        fill: color,
      }));
    }
  }

  function drawStepNumbers(container, path, color) {
    if (!path || path.length <= 2) return;
    for (let i = 1; i < path.length - 1; i++) {
      const [x, y] = posToPx(path[i]);
      container.appendChild(svgEl('circle', { cx: x.toFixed(1), cy: y.toFixed(1), r: 9.5, fill: '#fff' }));
      container.appendChild(svgEl('circle', { cx: x.toFixed(1), cy: y.toFixed(1), r: 7.8, fill: color }));
      const txt = svgEl('text', {
        x: x.toFixed(1), y: (y + 3.6).toFixed(1),
        'text-anchor': 'middle',
        fill: '#fff',
        'font-size': 10.5,
        'font-weight': 700,
      });
      txt.textContent = String(i);
      container.appendChild(txt);
    }
  }

  function getFocusedCandidate() {
    if (!state.analysisOpen || !state.analysis || !state.analysis.candidates.length) return null;
    if (!state.focusedCandPathKey) return null;
    return state.analysis.candidates.find((c) => c.path.join(',') === state.focusedCandPathKey) || null;
  }

  function sharedDestinations(candidates) {
    const byEnd = new Map();
    for (const c of candidates) {
      const end = c.path[c.path.length - 1];
      if (!byEnd.has(end)) byEnd.set(end, new Set());
      byEnd.get(end).add(c.path[0]);
    }
    const res = new Set();
    for (const [end, starts] of byEnd.entries()) {
      if (starts.size >= 2) res.add(end);
    }
    return res;
  }

  function renderDynamicBoard() {
    const board = state.animating && state.animBoard
      ? state.animBoard
      : (state.optimisticBoard || (state.game ? state.game.board : initBoard()));

    el.layerLastMove.innerHTML = '';
    el.layerRoutes.innerHTML = '';
    el.layerTargets.innerHTML = '';
    el.layerPieces.innerHTML = '';
    el.layerOverlays.innerHTML = '';

    // Last move subtle trail
    const lm = state.game && state.game.last_move;
    if (lm && lm.length >= 2 && !state.animating) {
      const pts = lm.map((p) => posToPx(p).map((n) => n.toFixed(1)).join(',')).join(' ');
      el.layerLastMove.appendChild(svgEl('polyline', {
        points: pts,
        fill: 'none',
        stroke: '#dec080',
        'stroke-width': 3.2,
        'stroke-linecap': 'round',
        'stroke-linejoin': 'round',
      }));
      const [sx, sy] = posToPx(lm[0]);
      el.layerLastMove.appendChild(svgEl('circle', {
        cx: sx.toFixed(1), cy: sy.toFixed(1), r: HOLE_R - 4.5,
        fill: 'none', stroke: '#d69a2c', 'stroke-width': 2,
      }));
    }

    // Focused candidate & shared-destination sibling routes
    const focused = getFocusedCandidate();
    const siblings = [];
    if (focused && state.analysis) {
      const end = focused.path[focused.path.length - 1];
      const seen = new Set([focused.path[0]]);
      for (const c of state.analysis.candidates) {
        if (c.path[c.path.length - 1] === end && !seen.has(c.path[0])) {
          seen.add(c.path[0]);
          siblings.push(c);
        }
      }
      siblings.forEach((sib, idx) => {
        drawArrowRoute(el.layerRoutes, sib.path, '#6c5cd4', {
          dashed: true, showNumbers: false, width: 3, offset: idx % 2 === 0 ? [3.5, -2] : [-3.5, 2.5],
        });
      });
      drawArrowRoute(el.layerRoutes, focused.path, '#1c9468', { dashed: false, showNumbers: true, width: 4 });
    }

    // Reachable destinations for currently selected piece
    const legalForSelected = (state.selected !== null && state.game && state.game.legal_moves)
      ? (state.game.legal_moves[String(state.selected)] || [])
      : [];
    for (const path of legalForSelected) {
      const [dx, dy] = posToPx(path[path.length - 1]);
      el.layerTargets.appendChild(svgEl('circle', {
        cx: dx.toFixed(1), cy: dy.toFixed(1), r: HOLE_R + 1.5,
        fill: 'rgba(28, 148, 104, 0.14)',
        stroke: '#1c9468',
        'stroke-width': 2.5,
        class: 'target-pulse',
      }));
      el.layerTargets.appendChild(svgEl('circle', {
        cx: dx.toFixed(1), cy: dy.toFixed(1), r: 4.5,
        fill: '#1c9468',
      }));
    }

    // Pieces
    const candOrigins = new Set(
      state.analysisOpen && state.analysis ? state.analysis.candidates.map((c) => c.path[0]) : []
    );
    for (let s = 0; s < 121; s++) {
      const p = board[s];
      if (!p) continue;
      const [x, y] = posToPx(s);
      el.layerPieces.appendChild(svgEl('circle', {
        cx: x.toFixed(1), cy: y.toFixed(1), r: PIECE_R,
        fill: p === 1 ? 'url(#grad-red)' : 'url(#grad-cyan)',
        filter: 'url(#piece-shadow)',
      }));
      // Crisp specular highlight
      el.layerPieces.appendChild(svgEl('circle', {
        cx: (x - 4.3).toFixed(1), cy: (y - 4.6).toFixed(1), r: 2.3,
        fill: 'rgba(255,255,255,0.68)',
      }));

      if (lm && lm[lm.length - 1] === s && !state.animating) {
        el.layerPieces.appendChild(svgEl('circle', {
          cx: x.toFixed(1), cy: y.toFixed(1), r: PIECE_R + 3,
          fill: 'none', stroke: '#d69a2c', 'stroke-width': 2.2,
        }));
      }
      if (candOrigins.has(s) && (!focused || focused.path[0] !== s)) {
        el.layerPieces.appendChild(svgEl('circle', {
          cx: x.toFixed(1), cy: y.toFixed(1), r: PIECE_R + 2.8,
          fill: 'none', stroke: '#ba9856', 'stroke-width': 2,
        }));
      }
      if (state.selected === s) {
        el.layerPieces.appendChild(svgEl('circle', {
          cx: x.toFixed(1), cy: y.toFixed(1), r: PIECE_R + 3.8,
          fill: 'none', stroke: '#d69a2c', 'stroke-width': 3.2,
        }));
      }
    }

    // Origin highlight rings for focused & sibling candidates
    for (const sib of siblings) {
      const [sx, sy] = posToPx(sib.path[0]);
      el.layerPieces.appendChild(svgEl('circle', {
        cx: sx.toFixed(1), cy: sy.toFixed(1), r: PIECE_R + 3.6,
        fill: 'none', stroke: '#6c5cd4', 'stroke-width': 3,
      }));
    }
    if (focused) {
      const [fx, fy] = posToPx(focused.path[0]);
      el.layerPieces.appendChild(svgEl('circle', {
        cx: fx.toFixed(1), cy: fy.toFixed(1), r: PIECE_R + 3.8,
        fill: 'none', stroke: '#1c9468', 'stroke-width': 3.2,
      }));
    }

    // Compact KataGo-style on-hole candidate overlays
    if (state.analysisOpen && !state.animating && state.analysis && state.analysis.candidates.length) {
      const groups = new Map();
      for (const c of state.analysis.candidates) {
        const end = c.path[c.path.length - 1];
        if (!groups.has(end)) groups.set(end, []);
        groups.get(end).push(c);
      }
      const waypoints = new Set(focused && focused.path.length > 2 ? focused.path.slice(1, -1) : []);
      const focusKey = focused ? focused.path.join(',') : null;
      let focusedMarker = null;

      const drawMarker = (end, items, shown, isFocus) => {
        const [x, y] = posToPx(end);
        const rad = HOLE_R + 1.2;
        const topStyle = isFocus || shown.rank === 1;
        const fill = topStyle ? '#1c9468' : '#e0eed2';
        const rim = topStyle ? '#126c4c' : '#7ca85c';
        const txtCol = topStyle ? '#ffffff' : '#262a30';
        el.layerOverlays.appendChild(svgEl('circle', {
          cx: x.toFixed(1), cy: y.toFixed(1), r: rad,
          fill, stroke: rim, 'stroke-width': 1.8,
        }));
        const pct = shown.wdl === null
          ? '--'
          : (shown.wdl[0] >= 0.9995 && shown.proven ? '100%' : formatPct(shown.wdl[0], shown.proven).replace('%', ''));
        const t1 = svgEl('text', {
          x: x.toFixed(1), y: (y - 1).toFixed(1),
          'text-anchor': 'middle', fill: txtCol,
          'font-size': pct.length > 4 ? 8.5 : 9.8, 'font-weight': 700,
        });
        t1.textContent = pct;
        el.layerOverlays.appendChild(t1);

        const t2 = svgEl('text', {
          x: x.toFixed(1), y: (y + 9.2).toFixed(1),
          'text-anchor': 'middle', fill: txtCol,
          'font-size': 8.6, 'font-weight': 600,
        });
        t2.textContent = `#${shown.rank}`;
        el.layerOverlays.appendChild(t2);

        if (items.length > 1) {
          const bx = x + rad - 1;
          const by = y - rad + 1;
          el.layerOverlays.appendChild(svgEl('circle', {
            cx: bx.toFixed(1), cy: by.toFixed(1), r: 7.6,
            fill: '#6c5cd4', stroke: '#ffffff', 'stroke-width': 1.5,
          }));
          const bt = svgEl('text', {
            x: bx.toFixed(1), y: (by + 3).toFixed(1),
            'text-anchor': 'middle', fill: '#ffffff',
            'font-size': 8.2, 'font-weight': 700,
          });
          bt.textContent = `×${items.length}`;
          el.layerOverlays.appendChild(bt);
        }
      };

      for (const [end, items] of groups.entries()) {
        const shown = items.find((c) => c.path.join(',') === focusKey) || items[0];
        const isFocus = focusKey !== null && shown.path.join(',') === focusKey;
        if (isFocus) {
          focusedMarker = { end, items, shown };
          continue;
        }
        if (waypoints.has(end)) {
          const [x, y] = posToPx(end);
          el.layerOverlays.appendChild(svgEl('circle', {
            cx: x.toFixed(1), cy: y.toFixed(1), r: HOLE_R + 1,
            fill: 'none', stroke: '#7ca85c', 'stroke-width': 2,
          }));
          continue;
        }
        drawMarker(end, items, shown, false);
      }
      if (focused) drawStepNumbers(el.layerOverlays, focused.path, '#1c9468');
      if (focusedMarker) drawMarker(focusedMarker.end, focusedMarker.items, focusedMarker.shown, true);
    }
  }

  function animatePath(boardBefore, path) {
    return new Promise((resolve) => {
      if (!path || path.length < 2) {
        resolve();
        return;
      }
      const player = boardBefore[path[0]];
      const tempBoard = boardBefore.slice();
      tempBoard[path[0]] = 0;
      state.animating = true;
      state.animBoard = tempBoard;
      renderDynamicBoard();

      const pts = path.map((pos) => posToPx(pos));
      const hops = pts.length - 1;
      const perHop = 260;
      const totalMs = hops * perHop + 120;
      const t0 = performance.now();

      const poly = svgEl('polyline', {
        points: pts.map((p) => `${p[0].toFixed(1)},${p[1].toFixed(1)}`).join(' '),
        fill: 'none',
        stroke: '#d69a2c',
        'stroke-width': 4.2,
        'stroke-linecap': 'round',
        'stroke-linejoin': 'round',
        opacity: '0.85',
      });
      const stone = svgEl('circle', {
        cx: pts[0][0].toFixed(1),
        cy: pts[0][1].toFixed(1),
        r: PIECE_R + 0.8,
        fill: player === 1 ? 'url(#grad-red)' : 'url(#grad-cyan)',
        filter: 'url(#piece-shadow)',
      });
      el.layerAnim.innerHTML = '';
      el.layerAnim.appendChild(poly);
      el.layerAnim.appendChild(stone);

      function step(now) {
        const elapsed = now - t0;
        const progress = Math.min(hops, elapsed / perHop);
        const idx = Math.min(hops - 1, Math.floor(progress));
        let frac = progress - idx;
        frac = frac * frac * (3 - 2 * frac);
        const a = pts[idx];
        const b = pts[idx + 1];
        const x = a[0] + (b[0] - a[0]) * frac;
        const y = a[1] + (b[1] - a[1]) * frac;
        stone.setAttribute('cx', x.toFixed(1));
        stone.setAttribute('cy', y.toFixed(1));
        if (elapsed > hops * perHop) {
          const fade = Math.max(0, 1 - (elapsed - hops * perHop) / 120);
          poly.setAttribute('opacity', (0.85 * fade).toFixed(2));
        }
        if (elapsed < totalMs) {
          requestAnimationFrame(step);
        } else {
          el.layerAnim.innerHTML = '';
          state.animating = false;
          state.animBoard = null;
          resolve();
        }
      }
      requestAnimationFrame(step);
    });
  }

  function renderHeaderAndControls() {
    const g = state.game;
    if (!g) {
      el.btnUndo.disabled = true;
      el.btnNote.disabled = true;
      return;
    }
    const flip = Boolean(g.bottom_first);
    const res = g.result;
    const ongoing = res.winner === null;
    el.cardP1.classList.toggle('active', ongoing && g.player === 1);
    el.cardP2.classList.toggle('active', ongoing && g.player === 2);

    el.p1Name.textContent = `先手·红（${g.ai_short['1']}）`;
    el.p2Name.textContent = `后手·青（${g.ai_short['2']}）`;

    const p1Pos = flip ? '下方' : '上方';
    const p2Pos = flip ? '上方' : '下方';
    const p1State = ongoing ? (g.player === 1 ? '行棋' : '等待') : (res.winner === 1 ? '获胜' : res.winner === 0 ? '和棋' : '落败');
    const p2State = ongoing ? (g.player === 2 ? '行棋' : '等待') : (res.winner === 2 ? '获胜' : res.winner === 0 ? '和棋' : '落败');
    el.p1Sub.textContent = `${p1State} · ${p1Pos} · ${g.goal_counts['1']}/10`;
    el.p2Sub.textContent = `${p2State} · ${p2Pos} · ${g.goal_counts['2']}/10`;

    el.turnInfo.textContent = ongoing
      ? `第 ${g.turn_no} 回合 · ${g.ply} 手${g.last_source ? ' · ' + g.last_source : ''}`
      : (res.truncated ? `第 ${g.ply} 手 · 达到限步截断` : (res.winner === 0 ? '终局 · 真和棋' : `终局 · P${res.winner} 获胜`));

    const tf = g.training_flags || {};
    const beatV3 = Boolean(tf.human_beat_v3);
    const beatAi = Boolean(tf.human_beat_ai);
    el.btnUndo.disabled = state.busy || state.animating || !g.can_undo;
    el.btnNote.disabled = !state.sessionId;
    el.btnNote.classList.toggle('highlight-win', beatV3 || beatAi);
    el.btnNote.textContent = tf.already_submitted
      ? (beatV3 ? '已存·胜v3' : (beatAi ? '已存·胜AI' : '已自动归档'))
      : '棋谱归档';
    el.btnToggleAnalysis.classList.toggle('active', state.analysisOpen);
    el.btnToggleAnalysis.textContent = state.analysisOpen ? '收起分析' : 'AI 分析';

    if (!ongoing) {
      if (beatV3) {
        showBanner(
          'done',
          tf.already_submitted
            ? '精彩胜利！本局击败现役 v3 的棋谱与胜率预测曲线已自动归入重点文件夹'
            : '精彩胜利！你击败了现役神经网络 v3',
          '查看胜率曲线',
          () => openNoteModal({ tab: 'submit' })
        );
      } else if (beatAi) {
        showBanner(
          'done',
          tf.already_submitted
            ? '精彩胜利！本局击败 AI 的棋谱与胜率预测曲线已自动归档至本地文件夹'
            : '精彩胜利！你击败了 AI 对手',
          '查看胜率曲线',
          () => openNoteModal({ tab: 'submit' })
        );
      } else if (res.truncated) {
        showBanner(
          'warn',
          '达到 240 手截断（非真实胜负，未自动入专家库，流水已留存）',
          '查看归档',
          () => openNoteModal({ tab: 'submit' })
        );
      } else {
        showBanner(
          'done',
          tf.already_submitted
            ? `${res.text || '对局结束'} · 棋谱与胜率预测曲线已自动归档`
            : (res.text || `对局结束（${res.reason}）`),
          '查看胜率曲线',
          () => openNoteModal({ tab: 'submit' })
        );
      }
      el.boardTip.textContent = tf.already_submitted
        ? `终局原因：${res.reason}（已自动重放校验并归档，点右下角查看胜率曲线）`
        : `终局原因：${res.reason}`;
    } else if (state.busy && (g.need_ai || state.optimisticBoard)) {
      el.boardTip.textContent = '已落子，等待本地 AI 回应…';
    } else if (state.selected !== null) {
      const cnt = (g.legal_moves[String(state.selected)] || []).length;
      el.boardTip.textContent = `已选中棋子 ${state.selected}（${cnt} 个可达落点）· 点击或拖到绿圈落子`;
    } else if (!g.need_ai) {
      const sideText = g.player === 1 ? (flip ? '下方红棋' : '上方红棋') : (flip ? '上方青棋' : '下方青棋');
      el.boardTip.textContent = `轮到你走（${sideText}）：轻点己方棋子，再点绿圈落子`;
    }
  }

  function renderAnalysisDrawer() {
    el.drawer.classList.toggle('collapsed', !state.analysisOpen);
    if (!state.analysisOpen) return;

    const a = state.analysis;
    if (!a) {
      el.analysisBadge.textContent = '实验模型 · 未校准';
      el.analysisTelemetry.className = 'telemetry';
      el.analysisTelemetry.textContent = '正在启动后台实时搜索…';
      el.wdlBox.classList.add('hidden');
      el.wdlStateBox.className = 'wdl-state-box info';
      el.wdlStateBox.textContent = '后台实时搜索启动中，模拟量与胜率将持续刷新…';
      el.candList.innerHTML = '<div class="empty-tip">等待首批候选…</div>';
      return;
    }

    el.analysisBadge.textContent = a.badge || '实验模型 · 未校准';
    if (a.pondering && a.simulations > 0) {
      el.analysisTelemetry.className = 'telemetry live';
      el.analysisTelemetry.textContent = `● 实时搜索中 · ${formatVisits(a.simulations)} 模拟 · ${Math.round(a.speed)} v/s`;
    } else {
      el.analysisTelemetry.className = 'telemetry';
      el.analysisTelemetry.textContent = `独立分析模型 · ${formatVisits(a.simulations)} 模拟 · 不改动现役 v3`;
    }

    const exact = (a.text || '').startsWith('规则已证');
    if (a.status === 'ready' && a.root_probs) {
      el.wdlBox.classList.remove('hidden');
      el.wdlStateBox.className = 'wdl-state-box hidden';
      const [p1, dr, p2] = a.root_probs;
      el.wdlP1.textContent = `P1 胜 ${formatPct(p1, exact)}`;
      el.wdlDraw.textContent = `和 ${formatPct(dr, exact)}`;
      el.wdlP2.textContent = `P2 胜 ${formatPct(p2, exact)}`;
      el.barP1.style.width = `${(p1 * 100).toFixed(2)}%`;
      el.barDraw.style.width = `${(dr * 100).toFixed(2)}%`;
      el.barP2.style.width = `${(p2 * 100).toFixed(2)}%`;
    } else {
      el.wdlBox.classList.add('hidden');
      const cls = a.status === 'computing' ? 'info'
        : a.status === 'missing' ? 'warn'
        : a.status === 'error' ? 'err' : 'term';
      el.wdlStateBox.className = `wdl-state-box ${cls}`;
      el.wdlStateBox.textContent = a.text || '状态更新中…';
    }

    const cands = a.candidates || [];
    el.candCount.textContent = `全部候选 (${cands.length})`;
    el.candSortHint.textContent = a.proven_any ? '必胜优先 · 必败靠后' : '按访问数排序';

    if (!cands.length) {
      el.candList.innerHTML = `<div class="empty-tip">${
        a.status === 'computing' ? '正在搜索当前局面的前 5 候选…'
          : a.status === 'terminal' ? '对局已结束，无需候选分析'
          : a.status === 'missing' ? '主机未配置独立 WDL 模型，现役棋手不受影响'
          : '暂无可展示的候选走法'
      }</div>`;
      return;
    }

    const shared = sharedDestinations(cands);
    const maxV = Math.max(1, ...cands.map((c) => c.visits));
    const focused = getFocusedCandidate();
    const canHumanPlay = Boolean(state.game && !state.game.need_ai && state.game.result.winner === null && !state.busy && !state.animating);

    el.candList.innerHTML = '';
    for (const c of cands) {
      const pathKey = c.path.join(',');
      const end = c.path[c.path.length - 1];
      const isFocused = state.focusedCandPathKey === pathKey;
      const isShared = shared.has(end);
      const isSharedPeer = !isFocused && isShared && focused && focused.path[focused.path.length - 1] === end;

      const card = document.createElement('div');
      card.className = `cand-card${isFocused ? ' focused' : ''}${isSharedPeer ? ' shared-peer' : ''}`;
      card.addEventListener('click', () => {
        state.focusedCandPathKey = isFocused ? null : pathKey;
        renderDynamicBoard();
        renderAnalysisDrawer();
      });

      const hops = c.path.length - 1;
      const hopText = hops >= 2 ? `${hops}连跳` : '邻步';
      const wTxt = c.wdl ? formatPct(c.wdl[0], c.proven) : '未估计';
      const wdlLine = c.wdl
        ? `胜 ${formatPct(c.wdl[0], c.proven)} · 和 ${formatPct(c.wdl[1], c.proven)} · 负 ${formatPct(c.wdl[2], c.proven)}`
        : '该招尚无有效估值';
      const vPrefix = c.proven ? '已证 · ' : c.reference ? '续弈 · ' : '';
      const pctBar = Math.max(4, Math.round((c.visits / maxV) * 100));

      card.innerHTML = `
        <div class="cand-top">
          <span class="rank-dot${isShared && !isFocused ? ' shared' : ''}">${c.rank}</span>
          <span class="cand-move">子 ${c.path[0]}→${end}</span>
          <span class="tag-chip">${hopText}</span>
          ${isShared ? `<span class="tag-chip shared">共终点${end}</span>` : ''}
          ${c.partial ? `<span class="tag-chip shared">部分限步</span>` : ''}
          <span class="cand-win">${wTxt}</span>
        </div>
        <div class="cand-mid">
          <span>${wdlLine}</span>
          <span>${vPrefix}访问 ${formatVisits(c.visits)}</span>
        </div>
        <div class="visit-track">
          <div class="visit-fill${isShared && !isFocused ? ' shared' : ''}" style="width:${pctBar}%"></div>
        </div>
        <div class="cand-foot">
          <span class="cand-route">路线：${c.path.join('→')}</span>
        </div>
      `;

      if (canHumanPlay) {
        const playBtn = document.createElement('button');
        playBtn.type = 'button';
        playBtn.className = 'play-cand-btn';
        playBtn.textContent = '走这步';
        playBtn.addEventListener('click', (ev) => {
          ev.stopPropagation();
          submitHumanMove(c.path);
        });
        card.querySelector('.cand-foot').appendChild(playBtn);
      }

      el.candList.appendChild(card);
    }
  }

  function abortAnalysisInFlight() {
    if (state.analysisAbort) {
      try { state.analysisAbort.abort(); } catch (_) {}
      state.analysisAbort = null;
    }
  }

  function clearAnalysisClientState() {
    abortAnalysisInFlight();
    state.analysis = null;
    state.focusedCandPathKey = null;
    if (state.analysisOpen) renderAnalysisDrawer();
  }

  function applyGameState(newState, { rebuildSkeleton = false } = {}) {
    const prevFlip = state.game ? Boolean(state.game.bottom_first) : null;
    state.optimisticBoard = null;
    state.game = newState;
    state.sessionId = newState.session_id;
    localStorage.setItem(STORAGE_SESSION, state.sessionId);
    state.selected = null;
    if (newState.result.winner === null) hideBanner();
    if (rebuildSkeleton || prevFlip !== Boolean(newState.bottom_first)) {
      renderBoardSkeleton();
    }
    renderDynamicBoard();
    renderHeaderAndControls();
  }

  function handleBoardPointerDown(clientX, clientY) {
    if (!state.game || state.busy || state.animating) return;
    if (state.game.result.winner !== null || state.game.need_ai) return;

    const pos = hitTestBoardPos(clientX, clientY, true);
    state.dragSource = null;
    state.lastPointerPos = pos;
    if (pos === null) {
      if (state.selected !== null) {
        state.selected = null;
        renderDynamicBoard();
        renderHeaderAndControls();
      }
      return;
    }

    // 1) Already selected a piece and tapped a legal destination -> move immediately!
    if (state.selected !== null) {
      const legal = state.game.legal_moves[String(state.selected)] || [];
      const chosen = legal.find((p) => p[p.length - 1] === pos);
      if (chosen) {
        submitHumanMove(chosen);
        return;
      }
    }

    // 2) Tapped own movable piece -> select immediately on pointerdown (0ms feedback, supports both tap-tap and drag-drop!)
    if (state.game.board[pos] === state.game.player && state.game.legal_moves[String(pos)]) {
      const wasSame = (state.selected === pos);
      state.selected = pos;
      state.dragSource = { pos, wasSame };
      renderDynamicBoard();
      renderHeaderAndControls();
      return;
    }

    // 3) Tapped empty non-target or opponent stone -> deselect
    if (state.selected !== null) {
      state.selected = null;
      renderDynamicBoard();
      renderHeaderAndControls();
    }
  }

  function handleBoardPointerUp(clientX, clientY) {
    if (!state.dragSource) return;
    const { pos: srcPos, wasSame } = state.dragSource;
    state.dragSource = null;
    if (!state.game || state.busy || state.animating) return;

    const dropPos = hitTestBoardPos(clientX, clientY, true);
    if (dropPos !== null && dropPos !== srcPos && state.selected === srcPos) {
      const legal = state.game.legal_moves[String(srcPos)] || [];
      const chosen = legal.find((p) => p[p.length - 1] === dropPos);
      if (chosen) {
        submitHumanMove(chosen);
        return;
      }
    }
    // Tapping an already-selected piece cleanly toggles it off
    if (wasSame && dropPos === srcPos) {
      state.selected = null;
      renderDynamicBoard();
      renderHeaderAndControls();
    }
  }

  async function submitHumanMove(path) {
    if (!state.game || state.busy || state.animating) return;
    const boardBefore = state.game.board.slice();
    const expectedPly = state.game.ply;
    const movingPiece = boardBefore[path[0]];
    const boardAfterHuman = boardBefore.slice();
    boardAfterHuman[path[0]] = 0;
    boardAfterHuman[path[path.length - 1]] = movingPiece;

    state.busy = true;
    state.selected = null;
    state.dragSource = null;
    stopAnalysisPolling();
    clearAnalysisClientState();
    hideBanner();

    // Optimistic 0ms feedback: animate human move immediately while server validates & computes AI reply in ONE round-trip!
    const animPromise = animatePath(boardBefore, path).then(() => {
      state.optimisticBoard = boardAfterHuman;
      renderDynamicBoard();
      renderHeaderAndControls();
    });

    const reqPromise = apiFetch('/api/game/move', {
      method: 'POST',
      body: JSON.stringify({
        session_id: state.sessionId,
        path,
        auto_ai: true,
        think_level: Number(thinkSlider.value),
        expected_ply: expectedPly,
      }),
    }, { timeoutMs: 15000, retries: 2 });

    try {
      const [, nextState] = await Promise.all([animPromise, reqPromise]);
      state.optimisticBoard = null;
      if (nextState.ai_move && nextState.ai_move.path) {
        await animatePath(boardAfterHuman, nextState.ai_move.path);
      }
      applyGameState(nextState);
      state.busy = false;
      renderHeaderAndControls();
      if (nextState.need_ai) {
        await triggerAiTurn();
      } else if (state.analysisOpen) {
        startAnalysisPolling();
      }
    } catch (err) {
      await animPromise;
      state.optimisticBoard = null;
      state.busy = false;
      renderDynamicBoard();
      showBanner('error', `网络波动：${err.message}`, '重试这步', () => submitHumanMove(path));
      renderHeaderAndControls();
      if (state.analysisOpen) startAnalysisPolling();
    }
  }

  const thinkSlider = document.getElementById('think-level');
  const durations = [2, 3.5, 5, 6.5, 7];
  thinkSlider.value = localStorage.getItem('cc121-think-level') || '1';
  function showThinkLevel() {
    const level = Number(thinkSlider.value);
    const label = level + ' 档 · ' + durations[level - 1] + ' 秒';
    document.getElementById('think-label').textContent = label;
    thinkSlider.setAttribute('aria-valuetext', label);
  }
  thinkSlider.addEventListener('input', () => {
    showThinkLevel();
    localStorage.setItem('cc121-think-level', thinkSlider.value);
  });
  showThinkLevel();

  async function triggerAiTurn() {
    if (!state.game || state.busy || state.animating || !state.game.need_ai) return;
    state.busy = true;
    stopAnalysisPolling();
    clearAnalysisClientState();
    renderHeaderAndControls();
    const boardBefore = state.game.board.slice();
    try {
      const nextState = await apiFetch('/api/game/ai_step', {
        method: 'POST',
        body: JSON.stringify({ session_id: state.sessionId, think_level: Number(thinkSlider.value) }),
      }, { timeoutMs: 15000, retries: 2 });
      if (nextState.ai_move && nextState.ai_move.path) {
        await animatePath(boardBefore, nextState.ai_move.path);
      }
      applyGameState(nextState);
      state.busy = false;
      renderHeaderAndControls();
      if (nextState.need_ai) {
        setTimeout(() => triggerAiTurn(), 180);
      } else if (state.analysisOpen) {
        startAnalysisPolling();
      }
    } catch (err) {
      state.busy = false;
      showBanner('error', `AI 思考中断：${err.message}`, '重试 AI 走棋', () => triggerAiTurn());
      renderHeaderAndControls();
    }
  }

  async function doUndo() {
    if (!state.game || state.busy || state.animating || !state.game.can_undo) return;
    state.busy = true;
    stopAnalysisPolling();
    clearAnalysisClientState();
    renderHeaderAndControls();
    try {
      const nextState = await apiFetch('/api/game/undo', {
        method: 'POST',
        body: JSON.stringify({ session_id: state.sessionId }),
      }, { timeoutMs: 12000, retries: 1 });
      applyGameState(nextState);
      state.busy = false;
      renderHeaderAndControls();
      if (state.analysisOpen) startAnalysisPolling();
    } catch (err) {
      state.busy = false;
      showBanner('error', err.message || '悔棋失败');
      renderHeaderAndControls();
      if (state.analysisOpen) startAnalysisPolling();
    }
  }

  async function startNewGameFromDraft() {
    if (state.busy) return;
    state.busy = true;
    el.btnStartGame.disabled = true;
    el.btnStartGame.textContent = '正在开局…';
    stopAnalysisPolling();
    clearAnalysisClientState();
    hideBanner();
    try {
      localStorage.setItem(STORAGE_TESTER, state.draft.testerName || '');
      const nextState = await apiFetch('/api/game/new', {
        method: 'POST',
        body: JSON.stringify({
          ai_p1: state.draft.ai1,
          ai_p2: state.draft.ai2,
          use_book: state.draft.useBook,
          bottom_first: state.draft.bottomFirst,
          tester_name: state.draft.testerName,
          auto_ai: true,
        think_level: Number(thinkSlider.value),
        }),
      }, { timeoutMs: 15000, retries: 2 });
      closeSettingsModal();
      if (nextState.ai_move && nextState.ai_move.path) {
        const initB = initBoard();
        state.game = { ...nextState, board: initB };
        renderBoardSkeleton();
        renderDynamicBoard();
        await animatePath(initB, nextState.ai_move.path);
      }
      applyGameState(nextState, { rebuildSkeleton: true });
      state.busy = false;
      renderHeaderAndControls();
      if (nextState.need_ai) {
        await triggerAiTurn();
      } else if (state.analysisOpen) {
        startAnalysisPolling();
      }
    } catch (err) {
      state.busy = false;
      el.serverTestMsg.className = 'server-msg err';
      el.serverTestMsg.textContent = err.message || '创建对局失败';
      el.serverDetails.open = true;
      showBanner('error', `无法开始对局：${err.message}`);
    } finally {
      el.btnStartGame.disabled = false;
      el.btnStartGame.textContent = '开始新对局';
    }
  }

  async function pollAnalysisOnce() {
    if (!state.connected || !state.sessionId || !state.analysisOpen) return;
    if (document.hidden || state.animating || state.busy) {
      scheduleNextAnalysisPoll();
      return;
    }
    abortAnalysisInFlight();
    const ctrl = new AbortController();
    state.analysisAbort = ctrl;
    try {
      const snap = await apiFetch(
        `/api/game/analysis?session_id=${encodeURIComponent(state.sessionId)}&enabled=1`,
        {},
        { timeoutMs: 10000, retries: 0, signal: ctrl.signal }
      );
      if (!state.analysisOpen || ctrl.signal.aborted) return;
      if (state.game && (snap.generation !== state.game.generation || snap.ply !== state.game.ply)) {
        return;
      }
      state.analysis = snap;
      if (state.focusedCandPathKey && !snap.candidates.some((c) => c.path.join(',') === state.focusedCandPathKey)) {
        state.focusedCandPathKey = null;
      }
      renderDynamicBoard();
      renderAnalysisDrawer();
    } catch (_) {
      // Transient polling errors never interrupt gameplay
    } finally {
      if (state.analysisAbort === ctrl) state.analysisAbort = null;
      if (state.analysisOpen && !state.busy) scheduleNextAnalysisPoll();
    }
  }

  function scheduleNextAnalysisPoll() {
    if (state.pollTimer) clearTimeout(state.pollTimer);
    if (!state.analysisOpen) return;
    // Strict serialized polling (1.1s after previous response completes) so slow mobile networks never pile up requests!
    state.pollTimer = setTimeout(() => {
      state.pollTimer = null;
      pollAnalysisOnce();
    }, 1100);
  }

  function startAnalysisPolling() {
    stopAnalysisPolling();
    pollAnalysisOnce();
  }

  function stopAnalysisPolling() {
    if (state.pollTimer) {
      clearTimeout(state.pollTimer);
      state.pollTimer = null;
    }
    abortAnalysisInFlight();
  }

  async function setAnalysisOpen(open) {
    state.analysisOpen = Boolean(open);
    if (state.analysisOpen) {
      state.analysis = null;
      state.focusedCandPathKey = null;
      renderAnalysisDrawer();
      renderHeaderAndControls();
      startAnalysisPolling();
    } else {
      stopAnalysisPolling();
      state.analysis = null;
      state.focusedCandPathKey = null;
      renderDynamicBoard();
      renderAnalysisDrawer();
      renderHeaderAndControls();
      if (state.connected && state.sessionId) {
        apiFetch(`/api/game/analysis?session_id=${encodeURIComponent(state.sessionId)}&enabled=0`).catch(() => {});
      }
    }
  }

  // Settings modal sync
  function syncSettingsUI() {
    const d = state.draft;
    el.selectP1.value = d.ai1;
    el.selectP2.value = d.ai2;
    el.chkBook.checked = d.useBook;
    el.inputTester.value = d.testerName;
    el.inputApi.value = state.apiBase;
    el.inputToken.value = state.token;

    el.labelP1Pos.textContent = `先手 · 红方 P1（${d.bottomFirst ? '下方出发' : '上方出发'}）`;
    el.labelP2Pos.textContent = `后手 · 青方 P2（${d.bottomFirst ? '上方出发' : '下方出发'}）`;

    const isFirstBottom = d.ai1 === 'human' && d.ai2 !== 'human' && d.bottomFirst;
    const isSecondBottom = d.ai1 !== 'human' && d.ai2 === 'human' && !d.bottomFirst;
    const isPvp = d.ai1 === 'human' && d.ai2 === 'human';

    el.presetFirst.className = `preset-btn${isFirstBottom ? ' active-red' : ''}`;
    el.presetSecond.className = `preset-btn${isSecondBottom ? ' active-cyan' : ''}`;
    el.presetPvp.className = `preset-btn${isPvp ? ' active-green' : ''}`;
    el.presetFlip.className = `preset-btn${d.bottomFirst ? ' active-info' : ''}`;
    el.presetFlip.textContent = d.bottomFirst ? '先手在下方' : '先手在上方';
  }

  function openSettingsModal({ openServerSection = false } = {}) {
    if (state.game) {
      state.draft.ai1 = state.game.ai['1'];
      state.draft.ai2 = state.game.ai['2'];
      state.draft.useBook = Boolean(state.game.use_book);
      state.draft.bottomFirst = Boolean(state.game.bottom_first);
      state.draft.testerName = state.game.tester_name || state.draft.testerName;
    }
    syncSettingsUI();
    el.serverDetails.open = Boolean(openServerSection);
    el.serverTestMsg.textContent = '';
    el.modalSettings.classList.remove('hidden');
  }

  function closeSettingsModal() {
    el.modalSettings.classList.add('hidden');
  }

  function switchSubmitTab(tab) {
    const isList = tab === 'list';
    el.tabSubmitGame.classList.toggle('active', !isList);
    el.tabSubmissionsList.classList.toggle('active', isList);
    el.panelSubmitGame.classList.toggle('hidden', isList);
    el.panelSubmissionsList.classList.toggle('hidden', !isList);
    if (isList) {
      loadSubmissions();
    }
  }

  function renderWinrateCurveHTML(detail) {
    const curve = (detail && detail.winrate_curve) || [];
    const highlights = (detail && detail.training_highlights) || {};
    const meta = (detail && detail.winrate_curve_meta) || {};
    const labels = (detail && detail.labels) || {};
    if (!curve.length) {
      return '<div class="empty-tip">本局暂无胜率曲线数据</div>';
    }
    const useHuman = labels.human_side === 1 || labels.human_side === 2;
    const perspTitle = useHuman ? `人类（P${labels.human_side}）视角` : '先手（P1）视角';
    const maxPly = Math.max(1, curve[curve.length - 1].ply || (curve.length - 1));

    const W = 360;
    const H = 148;
    const padL = 34;
    const padR = 12;
    const padT = 14;
    const padB = 22;
    const plotW = W - padL - padR;
    const plotH = H - padT - padB;
    const toX = (ply) => padL + (ply / maxPly) * plotW;
    const toY = (val) => padT + (1 - Math.max(0, Math.min(1, val))) * plotH;

    const wdlPts = [];
    const v3Pts = [];
    for (const pt of curve) {
      const wVal = useHuman ? pt.expected_score_human : pt.expected_score_p1;
      const vVal = useHuman ? pt.v3_score_human : pt.v3_score_p1;
      if (wVal !== null && wVal !== undefined) wdlPts.push(`${toX(pt.ply).toFixed(1)},${toY(wVal).toFixed(1)}`);
      if (vVal !== null && vVal !== undefined) v3Pts.push(`${toX(pt.ply).toFixed(1)},${toY(vVal).toFixed(1)}`);
    }

    const turningDots = (highlights.turning_points || []).slice(0, 3).map((tp) => {
      const pt = curve[tp.ply];
      if (!pt) return '';
      const val = useHuman
        ? (pt.expected_score_human ?? pt.v3_score_human)
        : (pt.expected_score_p1 ?? pt.v3_score_p1);
      if (val === null || val === undefined) return '';
      return `<circle cx="${toX(pt.ply).toFixed(1)}" cy="${toY(val).toFixed(1)}" r="3.4" fill="#cc4844" stroke="#ffffff" stroke-width="1.2"></circle>`;
    }).join('');

    const midPly = Math.round(maxPly / 2);
    const svg = `
      <svg class="curve-svg" viewBox="0 0 ${W} ${H}" role="img" aria-label="全盘胜率预测曲线">
        <line x1="${padL}" y1="${padT}" x2="${W - padR}" y2="${padT}" stroke="#e6dfd2" stroke-width="1" />
        <line x1="${padL}" y1="${toY(0.5).toFixed(1)}" x2="${W - padR}" y2="${toY(0.5).toFixed(1)}" stroke="#c9bfa9" stroke-width="1" stroke-dasharray="4 3" />
        <line x1="${padL}" y1="${H - padB}" x2="${W - padR}" y2="${H - padB}" stroke="#d6cfc0" stroke-width="1" />
        <text x="4" y="${padT + 4}" font-size="9" fill="#6f6a60">100%</text>
        <text x="8" y="${(toY(0.5) + 3).toFixed(1)}" font-size="9" fill="#6f6a60">50%</text>
        <text x="14" y="${H - padB + 3}" font-size="9" fill="#6f6a60">0%</text>
        <text x="${padL}" y="${H - 6}" font-size="9" fill="#6f6a60">0手</text>
        <text x="${toX(midPly).toFixed(1)}" y="${H - 6}" text-anchor="middle" font-size="9" fill="#6f6a60">${midPly}手</text>
        <text x="${W - padR}" y="${H - 6}" text-anchor="end" font-size="9" fill="#6f6a60">${maxPly}手</text>
        ${v3Pts.length >= 2 ? `<polyline fill="none" stroke="#d6842c" stroke-width="1.8" stroke-dasharray="4 2.5" points="${v3Pts.join(' ')}" />` : ''}
        ${wdlPts.length >= 2 ? `<polyline fill="none" stroke="#1c9468" stroke-width="2.3" points="${wdlPts.join(' ')}" />` : ''}
        ${turningDots}
      </svg>
    `;

    const metrics = [];
    if (detail.human_beat_v3) metrics.push('自动标注：玩家战胜现役 v3');
    else if (detail.human_beat_ai) metrics.push(`自动标注：玩家战胜 ${escapeHtml(detail.ai_engine || 'AI')}`);
    else if (detail.ai_beat_human) metrics.push(`自动标注：${escapeHtml(detail.ai_engine || 'AI')} 战胜玩家`);
    else if (detail.human_drew_ai) metrics.push('自动标注：人机真和棋');
    if (highlights.book_plies !== undefined) metrics.push(`开局库 ${highlights.book_plies} 手`);
    if (highlights.human_comeback_margin && highlights.human_comeback_margin > 0.05) {
      metrics.push(`低谷逆转 +${(highlights.human_comeback_margin * 100).toFixed(1)}%`);
    }
    if (highlights.wdl_brier_p1 !== null && highlights.wdl_brier_p1 !== undefined) {
      metrics.push(`WDL误差(Brier) ${Number(highlights.wdl_brier_p1).toFixed(3)}`);
    }
    if (highlights.v3_value_mse_p1 !== null && highlights.v3_value_mse_p1 !== undefined) {
      metrics.push(`v3价值误差(MSE) ${Number(highlights.v3_value_mse_p1).toFixed(3)}`);
    }

    const lines = [];
    const surprises = highlights.human_surprise_moves || [];
    if (surprises.length) {
      const s0 = surprises[0];
      lines.push(`人类意外好手：第 ${s0.ply + 1} 手（v3 先验仅排第 ${s0.played_move_v3_rank}，胜率 +${(s0.delta_human * 100).toFixed(1)}%）`);
    }
    const tps = highlights.turning_points || [];
    if (tps.length) {
      const tp0 = tps[0];
      const delta = useHuman && tp0.delta_human !== null ? tp0.delta_human : tp0.delta_p1;
      const sign = delta >= 0 ? '+' : '';
      const who = tp0.mover_source === 'human' ? '人类' : (tp0.mover_source === 'opening_book' ? '开局库' : 'AI');
      lines.push(`最大转折点：第 ${tp0.ply + 1} 手（${who}），胜率变化 ${sign}${(delta * 100).toFixed(1)}%`);
    }

    const subdir = detail.archive_subdir || 'all';
    return `
      <div class="curve-head">
        <span>胜率预测曲线（${perspTitle}）</span>
        <span class="submit-ply-meta">归档：${escapeHtml(subdir)}/</span>
      </div>
      <div class="curve-legend">
        <span><i class="legend-line wdl"></i>WDL 实验模型预测</span>
        <span><i class="legend-line v3"></i>现役 v3 价值头</span>
        <span><i class="legend-dot"></i>关键转折点</span>
      </div>
      ${svg}
      <div class="curve-metrics">${metrics.map((m) => `<span class="curve-metric-chip">${m}</span>`).join('')}</div>
      ${lines.length ? `<div class="curve-highlights">${lines.map((l) => `<div>• ${escapeHtml(l)}</div>`).join('')}</div>` : ''}
      <div class="curve-note">${escapeHtml(meta.wdl_disclaimer || '胜率曲线为实验模型估计，不替代真实终局标签。')}</div>
    `;
  }

  async function loadSubmissionDetailInto(subId, container) {
    if (!subId || !container) return;
    container.classList.remove('hidden');
    if (state.archiveDetailCache[subId]) {
      container.innerHTML = renderWinrateCurveHTML(state.archiveDetailCache[subId]);
      return;
    }
    container.innerHTML = '<div class="empty-tip">正在加载胜率预测曲线与训练诊断…</div>';
    try {
      const detail = await apiFetch(`/api/submissions/detail?id=${encodeURIComponent(subId)}`);
      state.archiveDetailCache[subId] = detail;
      container.innerHTML = renderWinrateCurveHTML(detail);
    } catch (err) {
      container.innerHTML = `<div class="empty-tip">曲线加载失败：${escapeHtml(err.message)}</div>`;
    }
  }

  function renderSubmitSummary() {
    const g = state.game;
    const tf = (g && g.training_flags) || {};
    const ply = g ? g.ply : 0;
    const beatV3 = Boolean(tf.human_beat_v3);
    const beatAi = Boolean(tf.human_beat_ai);
    el.notePly.textContent = String(ply);
    el.submitSummaryBox.className = `submit-summary-box${(beatV3 || beatAi) ? ' priority' : ''}`;
    el.submitTierBadge.className = `tier-badge${(beatV3 || beatAi) ? ' priority' : ''}`;

    if (beatV3) {
      el.submitTierBadge.textContent = tf.already_submitted ? '已自动归档 · 玩家胜现役 v3' : '重点 · 玩家胜现役 v3';
      el.submitSummaryDesc.textContent = '已按开局设置自动标注「玩家战胜现役 v3」，完成 strict121 重放校验与全盘胜率预测曲线计算，并存入 logs/expert_submissions/human_beat_v3/。';
    } else if (beatAi) {
      el.submitTierBadge.textContent = tf.already_submitted ? `已自动归档 · 玩家胜 ${tf.ai_engine}` : `玩家胜 ${tf.ai_engine}`;
      el.submitSummaryDesc.textContent = `已自动标注「玩家战胜 ${tf.ai_engine}」并附带胜率预测曲线存入 logs/expert_submissions/human_beat_other_ai/。`;
    } else if (g && g.result && g.result.winner !== null) {
      el.submitTierBadge.textContent = g.result.truncated
        ? '限步截断（未自动入专家库）'
        : (tf.already_submitted ? '已自动归档 · 真实终局' : '真实终局对局');
      el.submitSummaryDesc.textContent = g.result.truncated
        ? '达到 240 手限步截断，严格不作为真实胜负自动入库（原始流水已留存）；如需保存当前局面可在下方手动快照。'
        : '终局瞬间已自动完成 strict121 重放校验、胜负关系自动标注与胜率预测曲线计算，并存入本地归档文件夹。';
    } else {
      el.submitTierBadge.textContent = '进行中 · 终局自动归档';
      el.submitSummaryDesc.textContent = '无需手动提交：对局一旦分出胜负（或真实和棋），系统会立即自动校验、按开局设置标注玩家/AI 胜负并计算胜率预测曲线存入本地文件夹。';
    }

    const chips = [];
    if (g) {
      chips.push({ text: `${g.ai_short['1']} vs ${g.ai_short['2']}`, clean: false });
      if (tf.human_side) chips.push({ text: tf.human_side === 1 ? '人类先手' : '人类后手', clean: false });
      chips.push({ text: tf.undo_count === 0 ? '无悔棋' : `悔棋 ${tf.undo_count} 次`, clean: tf.undo_count === 0 });
      chips.push({ text: tf.analysis_used ? '曾开 AI 分析' : '盲测未开分析', clean: !tf.analysis_used });
      chips.push({ text: g.use_book ? '开局库：开' : '开局库：关', clean: false });
      if (tf.already_submitted) {
        chips.push({ text: `${tf.auto_archived ? '自动归档' : '手动快照'} · ${tf.submitted_id}`, clean: true });
      }
    }
    el.submitAuditChips.innerHTML = chips
      .map((c) => `<span class="audit-chip${c.clean ? ' clean' : ''}">${c.text}</span>`)
      .join('');

    if (tf.already_submitted && tf.submitted_id) {
      loadSubmissionDetailInto(tf.submitted_id, el.currentCurveBox);
    } else {
      el.currentCurveBox.classList.add('hidden');
      el.currentCurveBox.innerHTML = '';
    }

    el.btnSubmitRecord.disabled = !g || ply <= 0;
    el.btnSubmitRecord.textContent = tf.already_submitted
      ? '补充保存备注到归档'
      : '手动保存当前局面快照';
  }

  function formatTimestamp(ts) {
    if (!ts) return '';
    const d = new Date(ts * 1000);
    const pad = (n) => String(n).padStart(2, '0');
    return `${pad(d.getMonth() + 1)}-${pad(d.getDate())} ${pad(d.getHours())}:${pad(d.getMinutes())}`;
  }

  function escapeHtml(str) {
    return String(str || '')
      .replace(/&/g, '&amp;')
      .replace(/</g, '&lt;')
      .replace(/>/g, '&gt;')
      .replace(/"/g, '&quot;');
  }

  async function loadSubmissions() {
    if (!state.connected) return;
    el.submissionsList.innerHTML = '<div class="empty-tip">正在读取本地归档棋谱…</div>';
    try {
      const data = await apiFetch(`/api/submissions?only=${encodeURIComponent(state.submitFilter)}&limit=50`);
      el.statBeatV3.textContent = String(data.human_beat_v3_count || 0);
      el.statBeatAi.textContent = String(data.human_beat_ai_count || 0);
      el.statTotalSub.textContent = String(data.total_count || 0);
      el.tabSubCount.textContent = String(data.total_count || 0);
      if (data.archive_dir) {
        el.archiveDirHint.textContent = `本地归档目录：${data.archive_dir}`;
      }

      const items = data.items || [];
      if (!items.length) {
        el.archiveDetailBox.classList.add('hidden');
        el.submissionsList.innerHTML = `<div class="empty-tip">${
          state.submitFilter === 'human_beat_v3'
            ? '暂无「人类战胜现役 v3」的自动归档棋谱，赢下 v3 后将立即自动入库！'
            : (state.submitFilter === 'human_beat_ai'
              ? '暂无「人类战胜 AI」的自动归档棋谱'
              : '暂无已归档棋谱（每局分出胜负后将自动入库）')
        }</div>`;
        return;
      }
      el.submissionsList.innerHTML = items.map((item) => {
        const beatV3 = Boolean(item.human_beat_v3);
        const beatAi = Boolean(item.human_beat_ai);
        const isSel = state.selectedArchiveId === item.submission_id;
        let badge = '归档对局';
        if (beatV3) badge = '重点 · 玩家胜 v3';
        else if (beatAi) badge = `玩家胜 ${item.ai_engine || 'AI'}`;
        else if (item.ai_beat_human) badge = `${item.ai_engine || 'AI'} 胜玩家`;
        else if (item.human_drew_ai) badge = '人机真和棋';
        else if (item.result && item.result.text) badge = item.result.text.replace('规则确定结果：', '');

        const sideDesc = item.human_side === 1 ? '人类先手' : item.human_side === 2 ? '人类后手' : '对局';
        const cleanTag = item.clean_blind_test ? '纯盲测·无悔棋' : `悔棋${item.undo_count || 0}${item.analysis_used ? '·开过分析' : ''}`;
        const autoTag = item.auto_submitted ? '自动归档' : '手动快照';
        const curveTag = item.has_winrate_curve ? '含胜率曲线' : '';
        const noteHtml = item.submit_note ? `<div class="sub-item-note">${escapeHtml(item.submit_note)}</div>` : '';
        return `
          <div class="sub-item${beatV3 ? ' priority' : ''}${isSel ? ' selected' : ''}" data-sub-id="${escapeHtml(item.submission_id)}">
            <div class="sub-item-head">
              <strong>${escapeHtml(item.tester_name || '匿名专家')}</strong>
              <span class="tier-badge${(beatV3 || beatAi) ? ' priority' : ''}">${escapeHtml(badge)}</span>
            </div>
            <div class="sub-item-meta">
              <span>${sideDesc} · ${item.ply} 手</span>
              <span>${autoTag}</span>
              <span>${cleanTag}</span>
              ${curveTag ? `<span>${curveTag}</span>` : ''}
              <span>${formatTimestamp(item.submitted_at)}</span>
            </div>
            ${noteHtml}
          </div>
        `;
      }).join('');

      el.submissionsList.querySelectorAll('.sub-item').forEach((node) => {
        node.addEventListener('click', () => {
          const id = node.getAttribute('data-sub-id');
          state.selectedArchiveId = id;
          el.submissionsList.querySelectorAll('.sub-item').forEach((n) => n.classList.toggle('selected', n === node));
          loadSubmissionDetailInto(id, el.archiveDetailBox);
        });
      });

      // Automatically preview the first item's winrate curve if nothing selected yet
      const targetId = items.some((x) => x.submission_id === state.selectedArchiveId)
        ? state.selectedArchiveId
        : items[0].submission_id;
      if (targetId) {
        state.selectedArchiveId = targetId;
        const selNode = el.submissionsList.querySelector(`[data-sub-id="${CSS.escape(targetId)}"]`);
        if (selNode) selNode.classList.add('selected');
        loadSubmissionDetailInto(targetId, el.archiveDetailBox);
      }
    } catch (err) {
      el.submissionsList.innerHTML = `<div class="empty-tip">读取失败：${escapeHtml(err.message)}</div>`;
    }
  }

  function exportSubmissions(only) {
    const base = state.apiBase;
    const q = new URLSearchParams({ only });
    if (state.token) q.set('token', state.token);
    const url = `${base}/api/submissions/export?${q.toString()}`;
    window.open(url, '_blank');
  }

  function openNoteModal({ tab = 'submit' } = {}) {
    el.inputSubmitTester.value = (state.game && state.game.tester_name) || state.draft.testerName || '';
    el.inputNoteText.value = '';
    el.noteStatus.textContent = '';
    renderSubmitSummary();
    el.modalNote.classList.remove('hidden');
    switchSubmitTab(tab);
    if (tab === 'submit') {
      apiFetch('/api/submissions?only=all&limit=1')
        .then((d) => {
          el.tabSubCount.textContent = String(d.total_count || 0);
          el.statBeatV3.textContent = String(d.human_beat_v3_count || 0);
          el.statBeatAi.textContent = String(d.human_beat_ai_count || 0);
          el.statTotalSub.textContent = String(d.total_count || 0);
          if (d.archive_dir) el.archiveDirHint.textContent = `本地归档目录：${d.archive_dir}`;
        })
        .catch(() => {});
    }
  }

  function closeNoteModal() {
    el.modalNote.classList.add('hidden');
  }

  async function checkConnectionAndBoot() {
    // GitHub Pages without configured backend URL
    if (window.location.hostname.endsWith('github.io') && !state.apiBase) {
      setConnStatus('offline', '未配置本地服务器');
      renderBoardSkeleton();
      renderDynamicBoard();
      showBanner('warn', '尚未配置本地 AI 服务器地址，请点击设置填写主机的 HTTPS 隧道地址', '去填写', () => openSettingsModal({ openServerSection: true }));
      openSettingsModal({ openServerSection: true });
      return false;
    }

    setConnStatus('connecting', '连接中…');
    try {
      const health = await apiFetch('/api/health');
      state.connected = true;
      state.authRequired = Boolean(health.auth_required);
      setConnStatus('online', '已连本地 AI');
      hideBanner();

      if (state.sessionId) {
        try {
          const existing = await apiFetch(`/api/game/state?session_id=${encodeURIComponent(state.sessionId)}`);
          applyGameState(existing, { rebuildSkeleton: true });
          if (existing.need_ai) await triggerAiTurn();
          return true;
        } catch (err) {
          if (err.status === 401) {
            setConnStatus('offline', '需要访问口令');
            showBanner('warn', '主机开启了访问口令保护，请在设置中填写口令', '填写口令', () => openSettingsModal({ openServerSection: true }));
            return false;
          }
          // Session expired on host restart; create a clean new game automatically
          state.sessionId = '';
          localStorage.removeItem(STORAGE_SESSION);
        }
      }
      await startNewGameFromDraft();
      return true;
    } catch (err) {
      state.connected = false;
      setConnStatus('offline', '未连上主机');
      renderBoardSkeleton();
      renderDynamicBoard();
      showBanner(
        'error',
        `暂未连上本地 AI 服务器（${err.message}）。请确认主机已运行 web121_server.py 及隧道。`,
        '连接设置',
        () => openSettingsModal({ openServerSection: true })
      );
      return false;
    }
  }

  // Unified board pointer/touch handlers (immune to Huawei/WeChat SVG click swallowing)
  if (window.PointerEvent) {
    el.boardSvg.addEventListener('pointerdown', (e) => {
      if (e.button && e.button !== 0) return;
      e.preventDefault();
      handleBoardPointerDown(e.clientX, e.clientY);
    });
    el.boardSvg.addEventListener('pointerup', (e) => {
      handleBoardPointerUp(e.clientX, e.clientY);
    });
    el.boardSvg.addEventListener('pointercancel', () => {
      state.dragSource = null;
    });
  } else {
    el.boardSvg.addEventListener('touchstart', (e) => {
      if (!e.touches.length) return;
      e.preventDefault();
      const t = e.touches[0];
      handleBoardPointerDown(t.clientX, t.clientY);
    }, { passive: false });
    el.boardSvg.addEventListener('touchend', (e) => {
      if (!e.changedTouches.length) return;
      const t = e.changedTouches[0];
      handleBoardPointerUp(t.clientX, t.clientY);
    });
    el.boardSvg.addEventListener('mousedown', (e) => {
      handleBoardPointerDown(e.clientX, e.clientY);
    });
    el.boardSvg.addEventListener('mouseup', (e) => {
      handleBoardPointerUp(e.clientX, e.clientY);
    });
  }

  // Event bindings
  el.btnOpenSettings.addEventListener('click', () => openSettingsModal());
  el.btnNew.addEventListener('click', () => openSettingsModal());
  el.btnCloseSettings.addEventListener('click', closeSettingsModal);
  el.modalSettings.addEventListener('click', (e) => { if (e.target === el.modalSettings) closeSettingsModal(); });

  el.presetFirst.addEventListener('click', () => {
    const opp = state.draft.ai2 !== 'human' ? state.draft.ai2 : (state.draft.ai1 !== 'human' ? state.draft.ai1 : 'v3');
    state.draft.ai1 = 'human';
    state.draft.ai2 = opp;
    state.draft.bottomFirst = true;
    syncSettingsUI();
  });
  el.presetSecond.addEventListener('click', () => {
    const opp = state.draft.ai1 !== 'human' ? state.draft.ai1 : (state.draft.ai2 !== 'human' ? state.draft.ai2 : 'v3');
    state.draft.ai1 = opp;
    state.draft.ai2 = 'human';
    state.draft.bottomFirst = false;
    syncSettingsUI();
  });
  el.presetPvp.addEventListener('click', () => {
    state.draft.ai1 = 'human';
    state.draft.ai2 = 'human';
    syncSettingsUI();
  });
  el.presetFlip.addEventListener('click', () => {
    state.draft.bottomFirst = !state.draft.bottomFirst;
    syncSettingsUI();
  });

  el.selectP1.addEventListener('change', () => { state.draft.ai1 = el.selectP1.value; syncSettingsUI(); });
  el.selectP2.addEventListener('change', () => { state.draft.ai2 = el.selectP2.value; syncSettingsUI(); });
  el.chkBook.addEventListener('change', () => { state.draft.useBook = el.chkBook.checked; });
  el.inputTester.addEventListener('input', () => { state.draft.testerName = el.inputTester.value; });

  el.btnStartGame.addEventListener('click', startNewGameFromDraft);
  el.btnUndo.addEventListener('click', doUndo);
  el.btnToggleAnalysis.addEventListener('click', () => setAnalysisOpen(!state.analysisOpen));
  el.btnCloseAnalysis.addEventListener('click', () => setAnalysisOpen(false));

  el.btnSaveServer.addEventListener('click', async () => {
    state.apiBase = normalizeApiBase(el.inputApi.value);
    state.token = el.inputToken.value.trim();
    localStorage.setItem(STORAGE_API, state.apiBase);
    localStorage.setItem(STORAGE_TOKEN, state.token);
    el.serverTestMsg.className = 'server-msg';
    el.serverTestMsg.textContent = '正在测试连接…';
    const ok = await checkConnectionAndBoot();
    if (ok) {
      el.serverTestMsg.className = 'server-msg';
      el.serverTestMsg.textContent = '连接成功！已就绪。';
    } else {
      el.serverTestMsg.className = 'server-msg err';
      el.serverTestMsg.textContent = '连接失败，请核对隧道 HTTPS 地址与口令。';
    }
  });

  el.btnCopyShare.addEventListener('click', async () => {
    const api = normalizeApiBase(el.inputApi.value) || state.apiBase;
    const tok = el.inputToken.value.trim() || state.token;
    if (!api) {
      el.serverTestMsg.className = 'server-msg err';
      el.serverTestMsg.textContent = '请先在上方填入隧道的 https:// 公网地址，再复制给专家。';
      return;
    }
    const basePage = window.location.hostname.endsWith('github.io')
      ? `${window.location.origin}${window.location.pathname}`
      : 'https://liuzr-523.github.io/chinese-checkers/';
    const q = new URLSearchParams({ api });
    if (tok) q.set('token', tok);
    const shareUrl = `${basePage}?${q.toString()}`;
    try {
      await navigator.clipboard.writeText(shareUrl);
      el.serverTestMsg.className = 'server-msg';
      el.serverTestMsg.textContent = `已复制分享链接：${shareUrl}`;
    } catch (_) {
      el.serverTestMsg.className = 'server-msg';
      el.serverTestMsg.textContent = shareUrl;
    }
  });

  el.btnNote.addEventListener('click', () => openNoteModal({ tab: 'submit' }));
  el.btnCloseNote.addEventListener('click', closeNoteModal);
  el.modalNote.addEventListener('click', (e) => { if (e.target === el.modalNote) closeNoteModal(); });
  el.tabSubmitGame.addEventListener('click', () => switchSubmitTab('submit'));
  el.tabSubmissionsList.addEventListener('click', () => switchSubmitTab('list'));

  function setSubmitFilter(next) {
    state.submitFilter = next;
    el.filterBeatV3.classList.toggle('active', next === 'human_beat_v3');
    el.filterBeatAi.classList.toggle('active', next === 'human_beat_ai');
    el.filterAllSub.classList.toggle('active', next === 'all');
    loadSubmissions();
  }
  el.filterBeatV3.addEventListener('click', () => setSubmitFilter('human_beat_v3'));
  el.filterBeatAi.addEventListener('click', () => setSubmitFilter('human_beat_ai'));
  el.filterAllSub.addEventListener('click', () => setSubmitFilter('all'));
  el.btnExportBeatV3.addEventListener('click', () => exportSubmissions('human_beat_v3'));
  el.btnExportBeatAi.addEventListener('click', () => exportSubmissions('human_beat_ai'));
  el.btnExportAll.addEventListener('click', () => exportSubmissions('all'));

  el.btnSubmitRecord.addEventListener('click', async () => {
    if (!state.sessionId) return;
    const tester = el.inputSubmitTester.value.trim();
    const note = el.inputNoteText.value.trim();
    if (tester) {
      state.draft.testerName = tester;
      localStorage.setItem(STORAGE_TESTER, tester);
    }
    el.btnSubmitRecord.disabled = true;
    el.noteStatus.className = 'server-msg';
    el.noteStatus.textContent = '正在校验并更新归档棋谱与胜率曲线…';
    try {
      const res = await apiFetch('/api/game/submit', {
        method: 'POST',
        body: JSON.stringify({
          session_id: state.sessionId,
          tester_name: tester,
          note,
        }),
      });
      if (state.game && state.game.training_flags) {
        state.game.training_flags.submitted_id = res.submission_id;
        state.game.training_flags.already_submitted = true;
        state.game.training_flags.auto_archived = Boolean(res.auto_submitted);
        if (tester) state.game.tester_name = tester;
      }
      delete state.archiveDetailCache[res.submission_id];
      el.tabSubCount.textContent = String(res.total_submissions || 0);
      el.noteStatus.className = 'server-msg';
      el.noteStatus.textContent = res.updated
        ? `已同步更新归档棋谱备注（编号 ${res.submission_id}）`
        : `已保存当前局面快照并计算胜率曲线（编号 ${res.submission_id}）`;
      renderSubmitSummary();
      renderHeaderAndControls();
    } catch (err) {
      el.noteStatus.className = 'server-msg err';
      el.noteStatus.textContent = err.message || '归档保存失败';
    } finally {
      el.btnSubmitRecord.disabled = !state.game || state.game.ply <= 0;
    }
  });

  el.btnSaveNote.addEventListener('click', async () => {
    const text = el.inputNoteText.value.trim();
    const tester = el.inputSubmitTester.value.trim() || state.draft.testerName;
    if (!text) {
      el.noteStatus.className = 'server-msg err';
      el.noteStatus.textContent = '请先输入备注内容';
      return;
    }
    try {
      await apiFetch('/api/game/note', {
        method: 'POST',
        body: JSON.stringify({
          session_id: state.sessionId,
          note: text,
          tester_name: tester,
        }),
      });
      el.noteStatus.className = 'server-msg';
      el.noteStatus.textContent = '已保存到本局流水备注（如需归入专家库请点左侧「提交本局棋谱」）';
    } catch (err) {
      el.noteStatus.className = 'server-msg err';
      el.noteStatus.textContent = err.message || '保存失败';
    }
  });

  // Boot
  renderBoardSkeleton();
  renderDynamicBoard();
  checkConnectionAndBoot();
})();
