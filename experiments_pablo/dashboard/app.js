/* LAW trajectory dashboard: data loading, state, the plot catalog and every plot.
   The data files come from scripts/build_dashboard.py (data/index.js, data/<exp>/summary.js,
   data/<exp>/p<i>.js). Sections of this file:
     1. data loading and decoding          4. page skeleton: controls, panels, groups, cards
     2. state (mirrored in the URL hash)   5. plots: one render function each
     3. plot catalog                       6. start-up
   To add a plot: write a render function in §5 and register it in buildCatalog() (§3) with
   `needs`, which returns why the plot cannot be drawn for an experiment (it is then skipped
   with that reason) or null. AGENT_DOCUMENTATION.md §5.3 describes the data and the steps. */
(function () {
  'use strict';
  const C = window.LawCharts;
  const {h, rich, fmt, pct, tip} = C;
  const store = {
    get(k, d) { try { const v = localStorage.getItem('lawdash.' + k); return v == null ? d : JSON.parse(v); } catch (e) { return d; } },
    set(k, v) { try { localStorage.setItem('lawdash.' + k, JSON.stringify(v)); } catch (e) { /* storage blocked */ } },
  };

  // ======================================================================= 1. data
  const RAW = {index: null, summary: {}, problem: {}};
  const D = window.LAWDash = window.LAWDash || {};
  D.addIndex = x => { RAW.index = x; };
  D.addSummary = (id, x) => { RAW.summary[id] = x; };
  D.addProblem = (id, i, x) => { (RAW.problem[id] = RAW.problem[id] || {})[i] = x; };

  // <script src> works from file:// where fetch() does not.
  function loadScript(src) {
    return new Promise((resolve, reject) => {
      const s = document.createElement('script');
      s.src = src;
      s.onload = () => { s.remove(); resolve(); };
      s.onerror = () => { s.remove(); reject(new Error(`could not load ${src}`)); };
      document.head.append(s);
    });
  }
  async function inflate(b64) {
    const bin = atob(b64);
    const u8 = new Uint8Array(bin.length);
    for (let i = 0; i < bin.length; i++) u8[i] = bin.charCodeAt(i);
    const stream = new Blob([u8]).stream().pipeThrough(new DecompressionStream('deflate'));
    return new Response(stream).arrayBuffer();
  }
  const CTORS = {f32: Float32Array, u8: Uint8Array, i8: Int8Array, u16: Uint16Array, i16: Int16Array, u32: Uint32Array, i32: Int32Array};
  async function decodeTree(x) {
    if (!x || typeof x !== 'object' || Array.isArray(x)) return x;
    if (x.$a) { const a = new CTORS[x.$a](await inflate(x.z)); a.shape = x.s; return a; }
    const out = {};
    await Promise.all(Object.keys(x).map(async k => { out[k] = await decodeTree(x[k]); }));
    return out;
  }
  const summaries = new Map();
  function getSummary(id) {
    if (!summaries.has(id)) {
      const p = (async () => {
        if (!RAW.summary[id]) await loadScript(`data/${id}/summary.js`);
        const raw = RAW.summary[id];
        if (!raw) throw new Error(`data/${id}/summary.js registered no data`);
        delete RAW.summary[id];
        return prepSummary(await decodeTree(raw));
      })();
      p.catch(() => summaries.delete(id));
      summaries.set(id, p);
    }
    return summaries.get(id);
  }
  const problems = new Map();  // `${id}/${i}` -> promise, least recently used first
  function getProblem(id, i) {
    const key = `${id}/${i}`;
    if (problems.has(key)) {
      const p = problems.get(key);
      problems.delete(key);
      problems.set(key, p);
      return p;
    }
    const p = (async () => {
      if (!(RAW.problem[id] && RAW.problem[id][i])) await loadScript(`data/${id}/p${i}.js`);
      const raw = RAW.problem[id] && RAW.problem[id][i];
      if (!raw) throw new Error(`data/${id}/p${i}.js registered no data`);
      delete RAW.problem[id][i];
      return prepProblem(await decodeTree(raw));
    })();
    p.catch(() => problems.delete(key));
    problems.set(key, p);
    while (problems.size > 24) problems.delete(problems.keys().next().value);
    return p;
  }

  const range = (a, b) => { const o = []; for (let i = a; i <= b; i++) o.push(i); return o; };
  const rowOf = (A, i, n) => Array.from(A.subarray(i * n, (i + 1) * n));
  function median(arr) {
    const v = Array.from(arr).filter(Number.isFinite).sort((a, b) => a - b);
    if (!v.length) return NaN;
    const m = v.length >> 1;
    return v.length % 2 ? v[m] : (v[m - 1] + v[m]) / 2;
  }
  const minOf = a => a.reduce((x, y) => Math.min(x, y), Infinity);
  const maxOf = a => a.reduce((x, y) => Math.max(x, y), -Infinity);

  function prepSummary(S) {
    S.P = S.dims.P;
    S.N = S.dims.S;
    S.J = S.dims.J;
    S.steps = range(1, S.N);
    S.dec = {};
    for (const k of Object.keys(S.decoders || {})) {
      const d = S.decoders[k], c = d.correct, N = S.N, P = S.P;
      const first = new Int32Array(P), stable = new Int32Array(P), flips = new Int32Array(P);
      for (let i = 0; i < P; i++) {
        let f = 0, fl = 0;
        for (let s = 0; s < N; s++) {
          const v = c[i * N + s];
          if (v && !f) f = s + 1;
          if (s && v !== c[i * N + s - 1]) fl++;
        }
        let sb = 0;  // first step from which every later decode is correct
        if (c[i * N + N - 1]) { sb = N; while (sb > 1 && c[i * N + sb - 2]) sb--; }
        first[i] = f;
        stable[i] = sb;
        flips[i] = fl;
      }
      const acc = new Float64Array(N), oracle = new Float64Array(N);
      for (let s = 0; s < N; s++) {
        let a = 0, o = 0;
        for (let i = 0; i < P; i++) { a += c[i * N + s]; if (first[i] && first[i] <= s + 1) o++; }
        acc[s] = a / P;
        oracle[s] = o / P;
      }
      S.dec[k] = {key: k, correct: c, status: d.status, answers: d.answers, first, stable, flips, acc, oracle,
        wrong_cells: d.wrong_cells || null, violations: d.violations || null};
    }
    S.decoderKeys = Object.keys(S.dec).sort((a, b) => dspec(a).order - dspec(b).order);
    S.metricKeys = Object.keys(S.metrics || {}).sort((a, b) => (mspec(a).order || 100) - (mspec(b).order || 100));
    return S;
  }
  function prepProblem(x) {
    x.G = x.gen_len;
    const any = (x.tokens && (x.tokens.top1 || x.tokens.sample)) || Object.values(x.metrics || {})[0];
    x.N = any && x.G ? any.length / x.G : 0;
    x.K = x.topk_id ? x.topk_id.shape[2] : 0;
    x.tok = id => (x.vocab && x.vocab[id] != null ? x.vocab[id] : `⟨${id}⟩`);
    return x;
  }
  // The decoder every plot follows is state.decoder. Its decoded tokens, settling steps
  // and content/tail regions come from that decoder (build_dashboard.py), so they agree
  // with its per-step correctness. An experiment without tokens has one region set, 'none'.
  function streamKey(S) {
    const ks = Object.keys(S.problems.content_len);
    return ks.includes(state.decoder) ? state.decoder : ks[0];
  }
  const tokSum = S => (S.tokens ? S.tokens[streamKey(S)] || null : null);    // per region
  const regionsOf = (S, m) => S.metrics[m].regions[streamKey(S)];
  // One problem's tokens under the decoder, (N, G) row-major, and their settling steps (G,).
  function streamOf(S, Pd) {
    const k = streamKey(S), name = S.streams ? S.streams[k] : null;
    const tokens = name && Pd.tokens ? Pd.tokens[name] || null : null;
    return {key: k, tokens, settle: tokens && Pd.settle ? Pd.settle[k] || null : null};
  }

  // ---------------------------------------------------------------- labels
  const mspec = k => (RAW.index.metrics[k] || {label: k, scale: 'linear', order: 100});
  const msym = k => (mspec(k).tex ? `$${mspec(k).tex}$` : k);
  const munit = k => (mspec(k).unit ? ` (${mspec(k).unit})` : '');
  const dspec = k => Object.assign({label: k, tex: `\\mathrm{${k}}`, order: 50}, RAW.index.decoders[k] || {});
  const dsym = k => `$${dspec(k).tex}$`;
  const dplain = k => ({sample: 'η_raw', argmax: 'η_max'}[k] || k);
  // Slot regions. These are GSM8K's; start() adds every region the data defines
  // (index.regions_spec, e.g. Sudoku's blank and clue cells), and each experiment lists its own.
  const REGION = {
    content: {label: 'Content slots', short: 'content slots', desc: 'the slots before the first EOS of the final decode, i.e. the program'},
    tail: {label: 'Tail slots', short: 'tail slots', desc: 'the final EOS and the [PAD] slots after it'},
    all: {label: 'All generated slots', short: 'generated slots', desc: 'every generated slot'},
  };
  const DEFAULT_REGIONS = ['content', 'tail', 'all'];
  const regionsOfExp = e => (e && e.regions && e.regions.length ? e.regions : DEFAULT_REGIONS);
  const AGG = {mean: 'Mean', max: 'Maximum', min: 'Minimum'};
  // Lower-case a label inside a sentence, but keep acronyms ("JS divergence").
  const lc = s => (s.length > 1 && s[1] === s[1].toLowerCase() ? s[0].toLowerCase() + s.slice(1) : s);
  const STATES = {
    correct: {label: 'correct', glyph: '✓', fill: T => T.good, ink: () => '#ffffff'},
    wrong: {label: 'wrong answer', glyph: '✗', fill: T => T.critical, ink: () => '#ffffff'},
    error: {label: 'no answer or error', glyph: '–', fill: T => T.cellNeutral, ink: T => T.ink1},
    incorrect: {label: 'not correct', glyph: '✗', fill: T => T.critical, ink: () => '#ffffff'},
  };
  function cellState(S, d, i, s) {
    const k = i * S.N + s;
    if (d.correct[k]) return 'correct';
    const code = d.status[k];
    if (code < 0) return 'incorrect';
    return S.status_names[code] === 'ok' ? 'wrong' : 'error';
  }
  function statusText(S, d, i, s) {
    const code = d.status[i * S.N + s];
    if (code < 0) return null;
    const n = S.status_names[code];
    if (isSudoku(S)) return n === 'ok' ? null : n === 'malformed' ? 'malformed: a cell without a digit, or a misplaced row separator' : n;
    return n === 'ok' ? 'program ran' : n === 'no_answer' ? 'no answer returned' : n.replace(/^error:/, '');
  }
  // Task-specific wording: GSM8K scores the answer of a program, Sudoku the whole grid.
  const isSudoku = S => S.task === 'sudoku';
  const taskInfo = S => Object.assign({scoring: "scored with the lab's sandbox", paper_scope: 'the full test set', dataset: 'dataset'}, S.task_info || {});
  const SUDOKU_STATE = {wrong: 'not solved', error: 'malformed grid', incorrect: 'not solved'};
  const stateLabel = (S, k) => (isSudoku(S) && SUDOKU_STATE[k]) || STATES[k].label;
  // What a cell of the answer plots shows: the program's value, or the number of wrong cells.
  function answerLabel(S, d, i, s) {
    const k = i * S.N + s;
    if (d.wrong_cells) return d.correct[k] ? null : String(d.wrong_cells[k]);
    return d.answers ? d.answers[i][s] : null;
  }
  // Tooltip rows for the decode of problem i at step index s (0-based).
  function answerRows(S, d, i, s) {
    const k = i * S.N + s, stx = statusText(S, d, i, s);
    if (d.wrong_cells) {
      return [{value: `${d.wrong_cells[k]} of 81`, label: 'cells that differ from the solution'},
        d.violations ? {value: String(d.violations[k]), label: 'constraint violations'} : null,
        stx ? {value: stx, label: ''} : null].filter(Boolean);
    }
    const ans = d.answers ? d.answers[i][s] : null;
    return [{value: ans == null ? '–' : ans, label: `answer (gold ${S.problems.gold[i] ?? '?'})`},
      stx ? {value: stx, label: 'sandbox'} : null].filter(Boolean);
  }
  // The final decode in a few words (tooltips of per-problem lines).
  function finalRow(S, d, i) {
    const k = i * S.N + S.N - 1;
    if (d.wrong_cells) return {value: d.correct[k] ? 'solved' : `${d.wrong_cells[k]} wrong cells`, label: 'final decode'};
    return d.answers ? {value: `${d.answers[i][S.N - 1] ?? 'none'}`, label: `final answer (gold ${S.problems.gold[i] ?? '?'})`} : null;
  }
  // Sudoku slot j: cell (r, c) at slot 10 r + c, a row separator at 10 r + 9.
  const cellOf = j => ({r: Math.floor(j / 10), c: j % 10, sep: j % 10 === 9});
  function slotWhere(Pd, j) {
    if (!Pd.grid) return `position ${Pd.prompt_len + j}`;
    const x = cellOf(j);
    return x.sep ? `row separator after row ${x.r + 1}` : `row ${x.r + 1}, column ${x.c + 1}${Pd.grid.kind[j] === 1 ? ', clue' : ''}`;
  }
  const showTok = s => (s === '' ? '∅' : s.replace(/ /g, '␣').replace(/\n/g, '↵').replace(/\t/g, '⇥'));
  function fmtProb(lp) {
    if (!Number.isFinite(lp)) return '–';
    const p = Math.exp(lp);
    if (p >= 1e-3) return p.toPrecision(4);
    return `10${C.sup(Math.round(lp / Math.LN10))}`;
  }
  // State update between passes (record_trajectories.py --state-update): 'law' is the lab's
  // sampler; entries built before the field existed are law too. Only variants are named.
  const updateOf = e => (e && e.state_update) || 'law';
  const initOf = e => (e && e.init) || 'tokens';  // recordings before 2026-11-16 21:30: tokens
  const isLabSampler = e => updateOf(e) === 'law' && initOf(e) === 'tokens';
  const updateTag = e => (initOf(e) === 'tokens' ? '' : ` · ${initOf(e)} init`) + (updateOf(e) === 'law' ? '' : ` · ${updateOf(e)} update`);
  const expLabel = e => `${e.task_label} · ${e.model || '?'} @ ${e.checkpoint_step || '?'} · N=${e.steps} · T=${e.temperature}${updateTag(e)} · ${e.num_problems} problems · seed ${e.seed} · ${(e.started || '').slice(0, 16)}`;
  const expShort = e => `N=${e.steps}, T=${e.temperature}, ${initOf(e) === 'tokens' ? '' : initOf(e) + ' init, '}${updateOf(e) === 'law' ? '' : updateOf(e) + ' update, '}${e.num_problems} problems, ${e.checkpoint_step || ''} (${(e.started || '').slice(5, 16)})`;

  // ======================================================================= 2. state
  const state = {
    exp: null, problem: 0, slot: null, step: null, region: 'content', agg: 'mean', decoder: 'sample',
    colorBy: 'settle', sort: 'index', xmode: 'step', compare: {},
  };
  const HASH = {exp: 'exp', p: 'problem', slot: 'slot', step: 'step', region: 'region', agg: 'agg', dec: 'decoder',
    color: 'colorBy', sort: 'sort', x: 'xmode', cmp: 'compare'};
  const NUMERIC = new Set(['problem', 'slot', 'step']);
  function readHash() {
    const q = new URLSearchParams(location.hash.replace(/^#/, ''));
    const out = {};
    for (const [k, key] of Object.entries(HASH)) {
      if (!q.has(k)) continue;
      const v = q.get(k);
      if (NUMERIC.has(key)) { const n = parseInt(v, 10); out[key] = Number.isFinite(n) ? n : null; }
      else if (key === 'compare') {
        const o = {};
        for (const part of v.split(',')) { const m = /^(.+):(\d)$/.exec(part); if (m) o[m[1]] = +m[2]; }
        out[key] = o;
      } else out[key] = v;
    }
    return out;
  }
  function writeHash() {
    const q = new URLSearchParams();
    for (const [k, key] of Object.entries(HASH)) {
      const v = state[key];
      if (v == null) continue;
      if (key === 'compare') {
        const parts = Object.entries(v).map(([id, slot]) => `${id}:${slot}`);
        if (parts.length) q.set(k, parts.join(','));
      } else q.set(k, String(v));
    }
    const s = '#' + q.toString();
    if (location.hash !== s) history.replaceState(null, '', s);
  }
  const entry = (id = state.exp) => RAW.index.experiments.find(e => e.id === id);
  function normalize() {
    const e = entry();
    if (!e) return;
    if (!(state.problem >= 0 && state.problem < e.num_problems)) state.problem = 0;
    if (state.step != null && !(state.step >= 1 && state.step <= e.steps)) state.step = null;
    if (state.slot != null && !(state.slot >= 0 && state.slot < e.slots)) state.slot = null;
    if (!e.decoders.includes(state.decoder)) state.decoder = e.decoders[0] || 'sample';
    if (!regionsOfExp(e).includes(state.region)) state.region = regionsOfExp(e)[0];
    if (!AGG[state.agg]) state.agg = 'mean';
    if (state.colorBy !== 'settle' && !e.metrics.includes(state.colorBy)) state.colorBy = 'settle';
    if (!['index', 'first', 'final'].includes(state.sort)) state.sort = 'index';
    if (!['step', 'progress'].includes(state.xmode)) state.xmode = 'step';
    const known = new Set(RAW.index.experiments.map(x => x.id));
    const cmp = {};
    for (const [id, slot] of Object.entries(state.compare || {})) if (known.has(id) && slot >= 0 && slot < 8) cmp[id] = slot;
    state.compare = cmp;
  }
  function set(patch) {
    const before = {};
    for (const k of Object.keys(state)) before[k] = JSON.stringify(state[k]);
    Object.assign(state, patch);
    if (JSON.stringify(state.exp) !== before.exp) {
      if (!('slot' in patch)) state.slot = null;
      if (!('step' in patch)) state.step = null;
    } else if (JSON.stringify(state.problem) !== before.problem && !('slot' in patch)) state.slot = null;
    normalize();
    const changed = new Set(Object.keys(state).filter(k => JSON.stringify(state[k]) !== before[k]));
    if (!changed.size) return;
    if (changed.has('exp')) changed.add('problem');
    writeHash();
    syncControls(changed);
    update(changed);
  }
  const stepOf = N => (state.step == null ? N : Math.min(Math.max(1, state.step), N));
  // The slots of the chosen region in one problem, in order: a contiguous range for GSM8K
  // (content, tail, all), the blank or clue cells of the puzzle for Sudoku.
  function regionSlots(S, Pd) {
    const G = Pd.G, out = [];
    if (Pd.grid && (state.region === 'blank' || state.region === 'clue')) {
      const want = state.region === 'blank' ? 2 : 1;
      for (let j = 0; j < G; j++) if (Pd.grid.kind[j] === want) out.push(j);
      return out;
    }
    const c = Pd.content_len[streamKey(S)];
    const [a, b] = state.region === 'content' ? [0, c] : state.region === 'tail' ? [c, G] : [0, G];
    for (let j = a; j < b; j++) out.push(j);
    return out;
  }

  // ======================================================================= 3. plot catalog
  const GROUPS = [
    {id: 'overview', title: 'Overview',
      desc: 'How often the decode of $p_s$ is correct if sampling stops after step $s$, overall and per problem.'},
    {id: 'top1', title: 'Decoded tokens: when slots settle',
      desc: String.raw`How often the decoded token $y^\ell_s$ of a slot changes between steps, and its settling step: the first step $s$ with $y^\ell_{s'} = y^\ell_N$ for every $s' \ge s$. The decoder in the bar above chooses $y_s$: a sample from $p_s$ ($\eta_{\mathrm{raw}}$, the default; each step is a fresh draw, so part of the changes is sampling noise) or the top-1 token $\arg\max_v p_s^\ell(v)$ ($\eta_{\max}$).`},
    {id: 'dist', title: 'Metric distributions per step',
      desc: 'For each metric, how its values over every problem and slot of the chosen region are spread at each step.'},
    {id: 'traj', title: 'Per-problem trajectories',
      desc: 'For each metric, one line per problem: its mean (or maximum, minimum: see the bar above) over the problem\'s slots at each step, split by whether the final decode is correct.'},
    {id: 'problem', title: 'Problem explorer',
      desc: 'One problem in full: pick it in the bar above or click a problem in any plot. Its answer at each step, the decoded text (for Sudoku, the grid), and every metric per slot and step. Click a slot or token to inspect it.'},
    {id: 'compare', title: 'Compare experiments',
      desc: 'Curves of several experiments on one axis (pick up to eight below; each keeps its color while selected). Use progress $s/N$ to align runs with different numbers of steps.'},
  ];
  const needCorrect = c => (c.S.decoderKeys.length ? null : 'it has no per-step correctness (no correct_* arrays)');
  const needTop1 = c => (tokSum(c.S) ? null : 'it has no decoded tokens (sample_id, top1_id)');
  const needMetric = m => c => (c.S.metrics[m] ? null : `it has no ${lc(mspec(m).label)} data (${m})`);
  const needTokens = c => (tokSum(c.S) ? null : 'it has no decoded tokens (sample_id, top1_id)');
  const needSudoku = c => (c.S.decoderKeys.some(k => c.S.dec[k].wrong_cells) ? null : 'it has no per-step wrong-cell counts (only Sudoku recordings have them)');

  function buildCatalog() {
    const M = Object.keys(RAW.index.metrics).sort((a, b) => (mspec(a).order || 100) - (mspec(b).order || 100));
    const L = [];
    const add = p => L.push(Object.assign({size: 'half', deps: ['exp'], markDeps: [], default: true, needs: null}, p));
    const mdef = m => mspec(m).default !== false;
    add({id: 'kpis', group: 'overview', title: 'Headline numbers', size: 'full', deps: ['exp', 'decoder', 'region'], render: renderKpis});
    add({id: 'accuracy', group: 'overview', title: 'Accuracy per step', deps: ['exp', 'decoder'], needs: needCorrect, render: renderAccuracy});
    add({id: 'raster', group: 'overview', title: 'Correctness per problem and step', deps: ['exp', 'decoder', 'region', 'sort'], markDeps: ['problem'], needs: needCorrect, render: renderRaster});
    add({id: 'sudoku', group: 'overview', title: 'Sudoku: wrong cells and constraint violations per step', menu: 'Sudoku: wrong cells and violations', size: 'full', deps: ['exp', 'decoder', 'problem'], needs: needSudoku, render: renderSudokuCounts});
    add({id: 'change', group: 'top1', title: 'Token changes between consecutive steps', deps: ['exp', 'decoder', 'region', 'problem'], needs: needTop1, render: renderChange});
    add({id: 'settled', group: 'top1', title: 'Slots settled by each step', deps: ['exp', 'decoder', 'region', 'problem'], needs: needTop1, render: renderSettled});
    add({id: 'settle_hist', group: 'top1', title: 'Settling steps', deps: ['exp', 'decoder', 'region'], needs: needTop1, render: renderSettleHist});
    for (const m of M) {
      add({id: 'dist:' + m, metric: m, group: 'dist', title: `${mspec(m).label}: distribution per step`, menu: mspec(m).label, default: mdef(m),
        deps: ['exp', 'decoder', 'region'], needs: needMetric(m), render: renderDist});
    }
    for (const m of M) {
      add({id: 'traj:' + m, metric: m, group: 'traj', title: `${mspec(m).label}: one line per problem`, menu: mspec(m).label, default: mdef(m),
        size: 'full', deps: ['exp', 'region', 'agg', 'decoder', 'problem'], needs: needMetric(m), render: renderTraj});
    }
    add({id: 'pcard', group: 'problem', title: 'Problem', size: 'full', deps: ['exp', 'problem', 'decoder', 'region'], detail: true, render: renderPcard});
    add({id: 'answers', group: 'problem', title: 'Answer at each step', size: 'full', deps: ['exp', 'problem'], markDeps: ['step'], needs: needCorrect, render: renderAnswers});
    add({id: 'text', group: 'problem', title: 'Decoded text at step $s$', menu: 'Decoded text (Sudoku: grid)', size: 'full', deps: ['exp', 'problem', 'decoder', 'region', 'colorBy'],
      markDeps: ['step', 'slot'], detail: true, needs: needTokens, render: renderText});
    add({id: 'top1map', group: 'problem', title: 'Decoded token per slot and step', menu: 'Map: decoded token', size: 'full', deps: ['exp', 'problem', 'decoder', 'region'],
      markDeps: ['step', 'slot'], detail: true, needs: needTop1, render: renderTop1Map});
    for (const m of M) {
      add({id: 'slotmap:' + m, metric: m, group: 'problem', title: `${mspec(m).label}: per slot and step`, menu: `Map: ${lc(mspec(m).label)}`,
        default: mdef(m), size: 'full', deps: ['exp', 'problem', 'decoder', 'region'], markDeps: ['step', 'slot'], detail: true, needs: needMetric(m), render: renderSlotMap});
    }
    add({id: 'slot', group: 'problem', title: 'Slot detail', size: 'full', deps: ['exp', 'problem', 'slot', 'decoder', 'region'], detail: true, render: renderSlot});
    add({id: 'cmp_acc', group: 'compare', title: 'Accuracy per step', menu: 'Accuracy', deps: ['compare', 'xmode', 'decoder'], compare: true, render: renderCmpAcc});
    for (const m of M) {
      add({id: 'cmp:' + m, metric: m, group: 'compare', title: `${mspec(m).label}: mean per step`, menu: mspec(m).label, default: mdef(m),
        deps: ['compare', 'xmode', 'decoder', 'region'], compare: true, render: renderCmpMetric});
    }
    return L;
  }

  // ======================================================================= 4. page skeleton
  let CATALOG = [];
  let enabled = {};
  const cards = new Map();
  const els = {};

  function seg(options, value, onPick, label) {
    const box = h('span', {class: 'seg', role: 'group', 'aria-label': label || null});
    for (const [v, text] of options) {
      const b = h('button', {type: 'button', 'aria-pressed': String(v === value)});
      rich(b, text);
      b.addEventListener('click', () => onPick(v));
      box.append(b);
    }
    return box;
  }
  // States in the legend: without sandbox statuses only "correct" and "not correct" exist.
  function stateLegend(container, T, S, extra) {
    const keys = S.has.answers ? ['correct', 'wrong', 'error'] : ['correct', 'incorrect'];
    const items = keys.map(k => ({
      label: stateLabel(S, k),
      swatch: h('span', {class: 'key glyph', style: {background: STATES[k].fill(T), color: STATES[k].ink(T)}}, STATES[k].glyph),
    }));
    C.legend(container, items.concat(extra || []));
  }

  function makeCard(p) {
    const titleEl = h('h3'), subEl = h('p', {class: 'sub'});
    const actions = h('div', {class: 'card-actions'});
    const legendEl = h('div', {class: 'legend'});
    const body = h('div', {class: 'card-body'});
    const tableBox = h('div', {class: 'table-view', hidden: true});
    const noteEl = h('p', {class: 'card-note'});
    const el = h('figure', {class: 'card', 'data-size': p.size, id: 'plot-' + p.id.replace(/[^A-Za-z0-9_-]/g, '-')},
      h('div', {class: 'card-head'}, h('div', {class: 'card-titles'}, titleEl, subEl), actions), legendEl, body, tableBox, noteEl);
    const card = {plot: p, el, body, actions, legend: legendEl, version: 0, marks: null, table: null, cleanup: null};
    const tableBtn = h('button', {class: 'btn', type: 'button', 'aria-expanded': 'false'}, 'Table');
    tableBtn.addEventListener('click', () => {
      const open = tableBox.hidden;
      tableBox.hidden = !open;
      tableBtn.setAttribute('aria-expanded', String(open));
      tableBtn.textContent = open ? 'Hide table' : 'Table';
      if (open) renderTable(tableBox, card.table());
    });
    card.title = s => rich(titleEl, s);
    card.sub = s => rich(subEl, s);
    card.note = s => rich(noteEl, s);
    card.setTable = fn => { card.table = fn; actions.append(tableBtn); };
    card.reset = () => {
      if (card.cleanup) card.cleanup();
      for (const x of [subEl, actions, legendEl, body, tableBox, noteEl]) x.replaceChildren();
      tableBox.hidden = true;
      tableBtn.textContent = 'Table';
      tableBtn.setAttribute('aria-expanded', 'false');
      el.classList.remove('skipped');
      card.marks = card.table = card.cleanup = null;
    };
    card.skip = why => { el.classList.add('skipped'); body.append(h('p', {class: 'skip'}, `Skipped for this experiment: ${why}.`)); };
    return card;
  }
  const csvCell = v => {
    if (v == null) return '';
    const s = typeof v === 'number' ? (Number.isFinite(v) ? String(v) : '') : String(v);
    return /[",\n]/.test(s) ? `"${s.replace(/"/g, '""')}"` : s;
  };
  function renderTable(box, t) {
    box.replaceChildren();
    const LIMIT = 400;
    const table = h('table', {class: 'data'});
    table.append(h('thead', null, h('tr', null, t.columns.map(c => h('th', null, c)))));
    const tb = h('tbody');
    for (const r of t.rows.slice(0, LIMIT)) {
      tb.append(h('tr', null, r.map(v => h('td', {class: typeof v === 'number' ? 'num' : null},
        typeof v === 'number' ? (Number.isInteger(v) ? String(v) : fmt(v, 4)) : (v == null ? '' : String(v))))));
    }
    table.append(tb);
    const csv = [t.columns, ...t.rows].map(r => r.map(csvCell).join(',')).join('\n');
    const url = URL.createObjectURL(new Blob([csv], {type: 'text/csv'}));
    box.append(h('div', {class: 'table-meta'}, t.rows.length > LIMIT ? `First ${LIMIT} of ${t.rows.length} rows. ` : `${t.rows.length} rows. `,
      h('a', {href: url, download: `${t.name || 'table'}.csv`}, 'Download CSV')), h('div', {class: 'table-scroll'}, table));
  }

  function update(changed) {
    for (const card of cards.values()) {
      const p = card.plot;
      if (!enabled[p.id]) continue;
      if (changed === 'all' || p.deps.some(d => changed.has(d))) renderCard(card);
      else if (card.marks && p.markDeps.some(d => changed.has(d))) card.marks();
    }
  }
  async function context(p) {
    const ctx = {entry: entry()};
    if (p.compare) {
      const list = [];
      for (const [id, slot] of Object.entries(state.compare)) list.push({id, slot, entry: entry(id), S: await getSummary(id)});
      ctx.compare = list.sort((a, b) => a.slot - b.slot);
      return ctx;
    }
    ctx.S = await getSummary(state.exp);
    if (p.detail) ctx.Pd = await getProblem(state.exp, state.problem);
    return ctx;
  }
  async function renderCard(card) {
    const p = card.plot;
    const ver = ++card.version;
    card.el.classList.add('loading');
    try {
      const ctx = await context(p);
      if (ver !== card.version) return;
      card.reset();
      card.title(p.title);
      const why = p.needs ? p.needs(ctx) : null;
      if (why) { card.skip(why); return; }
      await p.render(card, ctx, p.metric);
    } catch (err) {
      if (ver !== card.version) return;
      card.reset();
      card.title(p.title);
      card.body.append(h('p', {class: 'err'}, `Could not draw this plot: ${err.message}`));
      console.error(p.id, err);
    } finally {
      if (ver === card.version) card.el.classList.remove('loading');
    }
  }

  function buildSkeleton() {
    els.main = document.getElementById('main');
    // --- filter bar (sticky): scopes every plot below
    els.exp = h('select', {'aria-label': 'Experiment'});
    els.exp.addEventListener('change', () => set({exp: els.exp.value}));
    els.region = h('select', {'aria-label': 'Slots'});  // options per experiment: syncControls
    els.region.addEventListener('change', () => set({region: els.region.value}));
    els.agg = h('select', {'aria-label': 'Aggregate over slots'}, Object.keys(AGG).map(a => h('option', {value: a}, `${AGG[a]} over slots`)));
    els.agg.addEventListener('change', () => set({agg: els.agg.value}));
    els.dec = h('select', {'aria-label': 'Decoder'});
    els.dec.addEventListener('change', () => set({decoder: els.dec.value}));
    els.problem = h('select', {'aria-label': 'Problem'});
    els.problem.addEventListener('change', () => set({problem: +els.problem.value}));
    els.prev = h('button', {class: 'btn icon', type: 'button', 'aria-label': 'Previous problem'}, '◀');
    els.prev.addEventListener('click', () => set({problem: state.problem - 1}));
    els.next = h('button', {class: 'btn icon', type: 'button', 'aria-label': 'Next problem'}, '▶');
    els.next.addEventListener('click', () => set({problem: state.problem + 1}));
    els.theme = h('button', {class: 'btn', type: 'button', title: 'Switch between the system theme, light and dark'});
    els.theme.addEventListener('click', cycleTheme);
    document.getElementById('controls').append(h('div', {class: 'controls-inner'},
      h('label', {class: 'ctl'}, 'Experiment', els.exp),
      h('label', {class: 'ctl', title: 'Which slots the experiment-level plots aggregate, and which slots the problem plots show'}, 'Slots', els.region),
      h('label', {class: 'ctl', title: 'How the per-problem trajectories reduce the slots of one step to a number'}, 'Per problem', els.agg),
      h('label', {class: 'ctl', title: 'Decoder that every plot follows: per-step correctness, the decoded tokens, their changes and settling steps, and the content/tail split. η_raw samples from p_s, as the lab\'s evaluation does; η_max takes the top-1 token.'}, 'Decoder', els.dec),
      h('span', {class: 'ctl'}, 'Problem', h('span', {class: 'ctl-problem'}, els.prev, els.problem, els.next)),
      h('span', {class: 'push'}, els.theme)));

    // --- plot selection
    const panel = document.getElementById('panel-plots');
    els.plotCount = h('span', {class: 'count'});
    panel.append(h('summary', null, 'Plots', els.plotCount));
    const actions = h('div', {class: 'panel-actions'},
      h('button', {class: 'btn', type: 'button', onclick: () => toggle(CATALOG.map(p => p.id), true)}, 'All'),
      h('button', {class: 'btn', type: 'button', onclick: () => toggle(CATALOG.map(p => p.id), false)}, 'None'),
      h('button', {class: 'btn', type: 'button', onclick: () => { for (const p of CATALOG) enabled[p.id] = p.default; afterToggle(CATALOG.map(p => p.id)); }}, 'Defaults'),
      h('span', {class: 'hint'}, 'Your choice is remembered in this browser. Plots whose data an experiment lacks are skipped, with the reason.'));
    const groupsBox = h('div', {class: 'pgroups'});
    els.groupChecks = {};
    els.plotChecks = {};
    for (const g of GROUPS) {
      const items = CATALOG.filter(p => p.group === g.id);
      if (!items.length) continue;
      const gcb = h('input', {type: 'checkbox', 'aria-label': `All plots in ${g.title}`});
      gcb.addEventListener('change', () => toggle(items.map(p => p.id), gcb.checked));
      els.groupChecks[g.id] = gcb;
      const fs = h('fieldset', {class: 'pgroup'}, h('legend', null, h('label', {class: 'chk'}, gcb, g.title)));
      for (const p of items) {
        const cb = h('input', {type: 'checkbox'});
        cb.addEventListener('change', () => toggle([p.id], cb.checked));
        els.plotChecks[p.id] = cb;
        fs.append(h('label', {class: 'chk'}, cb, rich(h('span'), p.menu || p.title)));
      }
      groupsBox.append(fs);
    }
    panel.append(h('div', {class: 'panel-body'}, actions, groupsBox));

    // --- experiments
    const expPanel = document.getElementById('panel-exps');
    expPanel.append(h('summary', null, 'Experiments', h('span', {class: 'count'}, `${RAW.index.experiments.length} recorded · data built ${RAW.index.built}`)));
    const tbody = h('tbody');
    els.expRows = [];
    for (const e of RAW.index.experiments) {
      const tr = h('tr', {class: 'clickable', tabindex: 0, dataset: {id: e.id}},
        h('td', null, e.task_label),
        h('td', null, h('span', {class: 'ell', title: e.setting || ''}, e.model || '–')),
        h('td', null, h('span', {class: 'ell', title: e.checkpoint || ''}, e.checkpoint_step || '–')),
        h('td', {class: 'num'}, e.steps), h('td', {class: 'num'}, e.temperature), h('td', null, initOf(e)), h('td', null, updateOf(e)), h('td', {class: 'num'}, e.num_problems),
        h('td', {class: 'num'}, e.slots), h('td', {class: 'num'}, e.seed ?? '–'),
        h('td', {class: 'num'}, e.accuracy_final != null ? pct(e.accuracy_final) : '–'),
        h('td', {class: 'num'}, e.paper_accuracy != null ? `${e.paper_accuracy}%` : '–'),
        h('td', null, e.started || '–'),
        h('td', null, `${e.metrics.length} metrics${e.has.topk ? ', top-K' : ''}${e.decoders.length ? ', correctness' : ''}`));
      tr.addEventListener('click', () => set({exp: e.id}));
      tr.addEventListener('keydown', ev => { if (ev.key === 'Enter' || ev.key === ' ') { ev.preventDefault(); set({exp: e.id}); } });
      tbody.append(tr);
      els.expRows.push(tr);
    }
    const head = ['Task', 'Model', 'Checkpoint', 'Steps N', 'T', 'Init', 'Update', 'Problems', 'Slots', 'Seed', 'Final accuracy', 'Paper', 'Recorded', 'Data'];
    const numCols = new Set(['Steps N', 'T', 'Problems', 'Slots', 'Seed', 'Final accuracy', 'Paper']);
    els.expDetails = h('div');
    expPanel.append(h('div', {class: 'panel-body'},
      h('div', {class: 'exp-table-wrap'}, h('table', {class: 'data'}, h('thead', null, h('tr', null, head.map(c => h('th', {class: numCols.has(c) ? 'num' : null}, c)))), tbody)),
      h('details', {class: 'gt'}, h('summary', null, 'Details of the selected experiment'), els.expDetails)));

    // --- groups and cards
    const groupsRoot = document.getElementById('groups');
    els.groups = {};
    for (const g of GROUPS) {
      const items = CATALOG.filter(p => p.group === g.id);
      if (!items.length) continue;
      const grid = h('div', {class: 'grid'});
      const section = h('section', {class: 'group', id: 'group-' + g.id}, h('h2', null, g.title), rich(h('p', {class: 'group-desc'}), g.desc));
      if (g.id === 'compare') { els.compareBox = h('div', {class: 'group-controls'}); section.append(els.compareBox); }
      section.append(grid);
      groupsRoot.append(section);
      els.groups[g.id] = section;
      for (const p of items) {
        const card = makeCard(p);
        cards.set(p.id, card);
        grid.append(card.el);
      }
    }
    syncPanel();
  }

  function toggle(ids, on) {
    for (const id of ids) enabled[id] = on;
    afterToggle(ids);
  }
  function afterToggle(ids) {
    store.set('plots', enabled);
    syncPanel();
    for (const id of ids) {
      const card = cards.get(id);
      if (!card) continue;
      const wasHidden = card.el.hidden;
      card.el.hidden = !enabled[id];
      if (enabled[id] && wasHidden) renderCard(card);
    }
  }
  function syncPanel() {
    let shown = 0;
    for (const p of CATALOG) {
      const on = !!enabled[p.id];
      if (els.plotChecks[p.id]) els.plotChecks[p.id].checked = on;
      const card = cards.get(p.id);
      if (card) card.el.hidden = !on;
      if (on) shown++;
    }
    for (const g of GROUPS) {
      const items = CATALOG.filter(p => p.group === g.id);
      const n = items.filter(p => enabled[p.id]).length;
      const gcb = els.groupChecks[g.id];
      if (gcb) { gcb.checked = n === items.length && n > 0; gcb.indeterminate = n > 0 && n < items.length; }
      if (els.groups[g.id]) els.groups[g.id].hidden = n === 0;
    }
    els.plotCount.textContent = `${shown} of ${CATALOG.length} shown`;
  }

  function syncControls(changed) {
    const e = entry();
    const all = !changed;
    if (all || els.exp.options.length !== RAW.index.experiments.length) {
      els.exp.replaceChildren(...RAW.index.experiments.map(x => h('option', {value: x.id}, expLabel(x))));
    }
    els.exp.value = state.exp;
    if (all || changed.has('exp')) {
      els.region.replaceChildren(...regionsOfExp(e).map(r => h('option', {value: r, title: REGION[r] ? REGION[r].desc : null}, REGION[r] ? REGION[r].label : r)));
    }
    els.region.value = state.region;
    els.agg.value = state.agg;
    if (all || changed.has('exp')) els.dec.replaceChildren(...e.decoders.map(k => h('option', {value: k}, dspec(k).label)));
    els.dec.value = state.decoder;
    els.dec.disabled = !e.decoders.length;
    if (all || changed.has('exp')) {
      els.problem.replaceChildren(...range(0, e.num_problems - 1).map(i => h('option', {value: i}, `#${i}`)));
    }
    if (all || changed.has('exp') || changed.has('decoder')) labelProblems();
    els.problem.value = String(state.problem);
    els.prev.disabled = state.problem <= 0;
    els.next.disabled = state.problem >= e.num_problems - 1;
    for (const tr of els.expRows) tr.classList.toggle('selected', tr.dataset.id === state.exp);
    if (all || changed.has('exp')) fillExpDetails();
    if (all || changed.has('compare')) buildCompareControls();
  }
  async function labelProblems() {
    const id = state.exp;
    let S;
    try { S = await getSummary(id); } catch (e) { return; }
    if (id !== state.exp) return;
    const d = S.dec[state.decoder];
    [...els.problem.options].forEach((o, i) => {
      const st = d ? STATES[cellState(S, d, i, S.N - 1)].glyph + ' ' : '';
      const gold = S.problems.gold[i], fin = d ? answerLabel(S, d, i, S.N - 1) : null;
      o.textContent = `#${i} ${st}${d && d.wrong_cells ? (fin != null ? `· ${fin} wrong cells` : '') : gold != null ? '· gold ' + gold : ''}`;
    });
  }
  async function fillExpDetails() {
    const id = state.exp;
    els.expDetails.replaceChildren(h('p', {class: 'skip'}, 'Loading…'));
    let S;
    try { S = await getSummary(id); } catch (err) { els.expDetails.replaceChildren(h('p', {class: 'err'}, err.message)); return; }
    if (id !== state.exp) return;
    const m = S.meta, e = entry(id);
    const dl = h('dl', {class: 'meta'});
    const row = (k, v) => { if (v != null && v !== '') dl.append(h('dt', null, k), h('dd', null, v)); };
    row('Recording', `${RAW.index.raw_dir}/${S.path}`);
    row('Model', `${e.model}${e.model_description ? ': ' + e.model_description : ''}${e.setting ? ` (lab script ${e.setting})` : ''}`);
    row('Task', `${e.task_label}; correct = ${taskInfo(S).scoring}`);
    const src = m.checkpoint_source;
    row('Checkpoint', `${m.checkpoint}${m.ema ? ' (EMA weights)' : ''}${src && src.repo ? ` · Hugging Face ${src.repo}${src.revision ? ' @ ' + src.revision.slice(0, 7) : ''}` : ''}`);
    row('Lab script', m.lab_script);
    row('Sampling', `N = ${S.N} steps, T = ${m.temperature}, seed ${m.seed}, batch ${m.batch_size}, final decoder ${m.decoder_final}`);
    const q = m.init_stats;
    row('Initial state', `${m.init || 'tokens'}: ${m.init_formula || "c_N = E(z), z random tokens uniform over the vocabulary: the lab's prior"}${q ? ` · weights q: entropy ${q.entropy_nats_mean} nats (about ${q.effective_tokens_mean} tokens), top weight ${q.top_weight_mean} on average` : ''}`);
    row('State update', `${m.state_update || 'law'}: ${m.state_update_formula || "c_s = p_hat E, the lab's LAW sampler"}`);
    row('Problems', `${S.P} (${taskInfo(S).dataset} indices ${S.problems.dataset_index[0]}–${S.problems.dataset_index[S.P - 1]})`);
    row('Sequence', `context ${m.context_length} tokens, up to ${S.J} generated slots, |V| = ${m.vocab_size}; top-${m.topk} tokens recorded, ${S.dims.topk || 0} kept here`);
    row('Recorded', `${m.started} → ${m.finished} (${m.duration_s} s; GPU stage ${m.gpu_stage_s} s, ${m.mean_sampler_step_s} s per step, peak ${m.peak_gpu_gib} GiB)`);
    if (m.versions) row('Machine', `${m.versions.gpu}, torch ${m.versions.torch}, CUDA ${m.versions.cuda}, Python ${m.versions.python}`);
    if (m.git) row('Git', `repo ${m.git.repo || '?'}, github/law ${m.git['github/law'] || '?'}`);
    row('Command', m.command);
    row('Arrays', Object.entries(S.arrays).map(([k, s]) => `${k} (${s.join('×')})`).join(', '));
    const missing = Object.keys(RAW.index.metrics).filter(k => !e.metrics.includes(k));
    if (missing.length) row('Not recorded here', missing.map(k => mspec(k).label).join(', '));
    row('Note', m.note);
    els.expDetails.replaceChildren(dl);
  }
  function buildCompareControls() {
    const box = els.compareBox;
    if (!box) return;
    const T = C.theme();
    box.replaceChildren();
    const used = Object.keys(state.compare).length;
    const list = h('div', {class: 'cmp-list'});
    for (const e of RAW.index.experiments) {
      const on = e.id in state.compare;
      const cb = h('input', {type: 'checkbox'});
      cb.checked = on;
      cb.disabled = !on && used >= 8;
      cb.addEventListener('change', () => {
        const next = Object.assign({}, state.compare);
        if (cb.checked) {
          const taken = new Set(Object.values(next));
          let s = 0;
          while (taken.has(s)) s++;
          next[e.id] = s;
        } else delete next[e.id];
        set({compare: next});
      });
      const key = h('span', {class: 'key thick', style: {background: on ? T.series[state.compare[e.id]] : 'transparent'}});
      list.append(h('label', {class: 'chk'}, cb, key, h('span', null, expLabel(e))));
    }
    box.append(list, h('span', {class: 'ctl'}, 'x-axis', seg([['step', 'step $s$'], ['progress', 'progress $s/N$']], state.xmode, v => set({xmode: v}), 'x-axis')));
  }

  function currentTheme() {
    try { const t = localStorage.getItem('lawdash.theme'); return t === 'light' || t === 'dark' ? t : 'auto'; } catch (e) { return 'auto'; }
  }
  function applyTheme(t) {
    if (t === 'auto') delete document.documentElement.dataset.theme;
    else document.documentElement.dataset.theme = t;
    els.theme.textContent = `Theme: ${t === 'auto' ? 'system' : t}`;
    C.resetTheme();
  }
  function cycleTheme() {
    const order = ['auto', 'light', 'dark'];
    const next = order[(order.indexOf(currentTheme()) + 1) % 3];
    try { if (next === 'auto') localStorage.removeItem('lawdash.theme'); else localStorage.setItem('lawdash.theme', next); } catch (e) { /* storage blocked */ }
    applyTheme(next);
    buildCompareControls();
    update('all');
  }

  // ======================================================================= 5. plots
  const stepTicks = N => C.intTicks(1, N).map(s => ({c: s - 0.5, label: String(s)}));
  const slotTicks = (j0, j1) => C.intTicks(j0, Math.max(j0, j1 - 1)).map(j => ({c: j - j0 + 0.5, label: String(j)}));
  const xSteps = N => ({title: 'Step $s$', ticks: 'int', min: 1, max: N});
  const plainRegion = () => REGION[state.region].short;

  // ---------------------------------------------------------------- overview
  function renderKpis(card, {S, entry: e}) {
    card.sub(`${e.task_label} · ${e.model} @ ${e.checkpoint_step} · $N = ${S.N}$ steps · $T = ${S.meta.temperature}$${updateTag(e)} · ${S.P} problems · seed ${S.meta.seed}`);
    const tiles = h('div', {class: 'tiles'});
    const add = (label, value, sub) => tiles.append(h('div', {class: 'tile'}, rich(h('div', {class: 'tile-label'}), label),
      h('div', {class: 'tile-value'}, value), rich(h('div', {class: 'tile-sub'}), sub)));
    const d = S.dec[state.decoder], N = S.N, P = S.P;
    if (d) {
      let fin = 0, ever = 0, osc = 0;
      const stable = [];
      for (let i = 0; i < P; i++) {
        fin += d.correct[i * N + N - 1];
        if (d.first[i]) ever++;
        if (d.flips[i] >= 2) osc++;
        if (d.stable[i]) stable.push(d.stable[i]);
      }
      add('Final accuracy', pct(fin / P), `${fin} of ${P} problems, final ${dsym(state.decoder)} decode.` +
        (S.paper_accuracy != null ? ` Paper${isLabSampler(e) ? '' : " (the lab's LAW sampler)"}: ${S.paper_accuracy}% on ${taskInfo(S).paper_scope}.` : ''));
      add('Correct at some step', pct(ever / P), `${ever} of ${P}: what an oracle that stops at the right step would score`);
      if (stable.length) add('Correct from step (median)', `s = ${median(stable)}`, `the first step from which every decode is correct, over the ${stable.length} problems that end correct (range ${minOf(stable)}–${maxOf(stable)})`);
      add('Problems that oscillate', String(osc), `correctness changes more than once over the ${N} steps`);
    }
    if (tokSum(S)) {
      const last = Array.from(tokSum(S)[state.region].last_settle).filter(v => v > 0);
      if (last.length) add('Tokens final from step (median)', `s = ${median(last)}`, `per problem, the step after which no ${plainRegion().replace(/ slots$/, '')} slot changes its ${dsym(streamKey(S))} token (range ${minOf(last)}–${maxOf(last)})`);
    }
    card.body.append(tiles);
  }

  function renderAccuracy(card, {S, entry: e}) {
    const T = C.theme(), N = S.N, P = S.P, xs = S.steps;
    card.sub(`Share of the ${P} problems whose decode of $p_s$ is correct if sampling stops after step $s$ (${taskInfo(S).scoring}). Click a step to show its ${isSudoku(S) ? 'grid' : 'text'} in the problem explorer.`);
    // Lines often coincide (no oscillation). Lower layers are drawn wider, so a coinciding
    // line shows as a stripe inside the one below it instead of hiding it.
    const series = S.decoderKeys.map((k, n) => ({key: k, name: `${dplain(k)} decode`, short: dplain(k), color: T.series[Math.min(n, 1)],
      ys: Array.from(S.dec[k].acc), width: n === 0 ? 3.5 : 1.5}));
    const d = S.dec[state.decoder];
    series.unshift({key: 'oracle', name: `${dplain(state.decoder)} correct at some step ≤ s`, short: 'ever correct', color: T.series[2],
      ys: Array.from(d.oracle), width: 6, opacity: 0.45});
    const lg = series.slice(1).concat(series[0]).map(s => ({label: s.key === 'oracle' ? `${dsym(state.decoder)} correct at some step $\\le s$` : `${dsym(s.key)} decode`, rich: true, color: s.color, kind: 'line'}));
    const hl = [];
    if (S.paper_accuracy != null) {
      lg.push({label: `paper${isLabSampler(e) ? '' : ", the lab's LAW sampler"}, ${taskInfo(S).paper_scope} (${S.paper_accuracy}%)`, color: T.ink2, kind: 'thin'});
      hl.push({y: S.paper_accuracy / 100, label: `paper ${S.paper_accuracy}%`});
    }
    C.lineChart(card.body, {
      legend: lg, xs, height: 230, x: xSteps(N), y: {min: 0, max: 1, percent: true, title: 'Accuracy'},
      series, directLabels: true, hlines: hl,
      tip: i => ({title: `Step s = ${xs[i]}`, rows: series.map(s => ({value: pct(s.ys[i]), label: `${s.name} (${Math.round(s.ys[i] * P)}/${P})`, color: s.color}))}),
      onClickX: s => set({step: s}),
    });
    const cols = series.slice(1).concat(series[0]);
    card.setTable(() => ({name: 'accuracy_per_step', columns: ['step', 't', ...cols.map(s => s.name)],
      rows: xs.map((s, i) => [s, S.t ? S.t[i] : null, ...cols.map(x => x.ys[i])])}));
  }

  function renderRaster(card, {S}) {
    const T = C.theme(), N = S.N, P = S.P, d = S.dec[state.decoder];
    const last = tokSum(S) ? tokSum(S)[state.region].last_settle : null;
    card.sub(`One row per problem, one column per step, for the ${dsym(state.decoder)} decode.${last ? ` The black bar marks the step from which every one of the problem's ${plainRegion()} has its final ${dsym(streamKey(S))} token.` : ''} Click a row to open that problem below.`);
    const order = range(0, P - 1);
    if (state.sort === 'first') order.sort((a, b) => (d.stable[a] || 1e9) - (d.stable[b] || 1e9) || (d.first[a] || 1e9) - (d.first[b] || 1e9) || a - b);
    else if (state.sort === 'final') order.sort((a, b) => d.correct[b * N + N - 1] - d.correct[a * N + N - 1] || a - b);
    const pos = new Int32Array(P);
    order.forEach((i, r) => { pos[i] = r; });
    card.actions.append(h('span', {class: 'ctl-label'}, 'Sort'), seg([['index', 'index'], ['first', 'correct from'], ['final', 'final result']], state.sort, v => set({sort: v}), 'Sort rows'));
    stateLegend(card.legend, T, S, last ? [{label: `${dplain(streamKey(S))} tokens of the ${plainRegion()} final from this step`, swatch: h('span', {class: 'key tickmark', style: {background: T.ink1}})}] : []);
    const rowH = Math.max(1, Math.min(22, 440 / P));
    const every = Math.max(1, Math.ceil(12 / rowH));
    const st = (ix, iy) => STATES[cellState(S, d, order[iy], ix)];
    const hm = C.heatmap(card.body, {
      nx: N, ny: P, rowH, margin: {l: 40},
      color: (ix, iy) => st(ix, iy).fill(T), label: (ix, iy) => st(ix, iy).glyph, labelColor: (ix, iy) => st(ix, iy).ink(T),
      x: {ticks: stepTicks(N), title: 'Step $s$'},
      y: {ticks: order.map((i, r) => ({c: r + 0.5, label: '#' + i})).filter((t, r) => r % every === 0), title: 'Problem'},
      tip: (ix, iy) => {
        const i = order[iy], s = ix + 1, k = st(ix, iy);
        return {title: `Problem ${i} · step ${s}`, note: 'Click to open this problem', rows: [
          {value: stateLabel(S, cellState(S, d, i, ix)), label: '', color: k.fill(T), kind: 'rect'},
          ...answerRows(S, d, i, ix),
          last ? {value: `s = ${last[i]}`, label: `${dplain(streamKey(S))} tokens of the ${plainRegion()} final from`} : null,
        ].filter(Boolean)};
      },
      onClick: (ix, iy) => set({problem: order[iy]}),
      overlay: (g, geom) => {
        if (!last || geom.rh < 3) return;
        for (let r = 0; r < P; r++) {
          const s = last[order[r]];
          if (s > 0) C.svg('rect', {x: geom.colX(s - 1), y: geom.rowY(r), width: 2.5, height: Math.max(1, geom.rh - (geom.rh >= 6 ? 1 : 0)), class: 'settle-mark'}, g);
        }
      },
    });
    card.marks = () => hm.setMarks({rows: [pos[state.problem]]});
    card.marks();
    const ansCols = d.wrong_cells ? ['final wrong cells', 'final violations'] : ['gold', 'final answer'];
    const ansVals = i => (d.wrong_cells ? [d.wrong_cells[i * N + N - 1], d.violations ? d.violations[i * N + N - 1] : null] : [S.problems.gold[i], d.answers ? d.answers[i][N - 1] : null]);
    card.setTable(() => ({name: 'correctness_' + state.decoder, columns: ['problem', ...ansCols, 'first correct step', 'correct from step', 'changes', 'tokens final from step', ...S.steps.map(s => 's' + s)],
      rows: range(0, P - 1).map(i => [i, ...ansVals(i), d.first[i] || null, d.stable[i] || null, d.flips[i], last ? last[i] : null,
        ...S.steps.map(s => STATES[cellState(S, d, i, s - 1)].glyph)])}));
  }

  // ---------------------------------------------------------------- top-1 dynamics
  function spaghetti(card, S, R, key, opts) {
    const T = C.theme(), N = S.N, P = S.P, xs = S.steps;
    const lines = range(0, P - 1).map(i => ({key: i, ys: rowOf(R[key.pp], i, N)}));
    const pooled = Array.from(R[key.pooled]);
    const sel = lines[state.problem];
    C.lineChart(card.body, {
      legend: [{label: 'all problems pooled', color: T.series[0], kind: 'thick'}, {label: 'one problem', color: T.series[0], kind: 'thin'},
        {label: `problem ${state.problem} (selected)`, color: T.ink1, kind: 'line'}],
      xs, height: 220, x: xSteps(N), y: Object.assign({min: 0, percent: true, title: '% of slots'}, opts.y || {}),
      series: [{key: 'pooled', name: 'all problems pooled', color: T.series[0], ys: pooled, width: 2.5},
        {key: 'sel', name: `problem ${state.problem}`, color: T.ink1, ys: sel.ys, width: 1.5}],
      background: {lines, color: T.series[0], alpha: 0.28, onClick: i => set({problem: i}),
        tip: (i, k) => ({title: `Problem ${i} · step ${xs[k]}`, rows: [{value: pct(lines[i].ys[k]), label: opts.what}], note: 'Click to open this problem'})},
      tip: k => ({title: `Step s = ${xs[k]}`, rows: [{value: pct(pooled[k]), label: 'all problems pooled', color: T.series[0]},
        {value: pct(sel.ys[k]), label: `problem ${state.problem}`, color: T.ink1}]}),
    });
    card.setTable(() => ({name: `${key.pp}_${streamKey(S)}`, columns: ['step', 'pooled', ...range(0, P - 1).map(i => 'problem ' + i)],
      rows: xs.map((s, k) => [s, pooled[k], ...lines.map(l => l.ys[k])])}));
  }
  function renderChange(card, {S}) {
    card.sub(String.raw`Share of ${plainRegion()} whose ${dsym(streamKey(S))} token changed since the previous step, $y^\ell_s \ne y^\ell_{s-1}$. Thick line: all problems pooled; thin lines: one problem each (click one to open it).`);
    spaghetti(card, S, tokSum(S)[state.region], {pp: 'pp_change', pooled: 'change'}, {what: `of its ${plainRegion()} changed`});
  }
  function renderSettled(card, {S}) {
    card.sub(`Share of ${plainRegion()} whose settling step is at most $s$, i.e. whose ${dsym(streamKey(S))} token is already the final one and stays so. Thick line: all problems pooled; thin lines: one problem each.`);
    spaghetti(card, S, tokSum(S)[state.region], {pp: 'pp_settled', pooled: 'settled'}, {what: `of its ${plainRegion()} settled`, y: {max: 1}});
  }
  function renderSettleHist(card, {S}) {
    const T = C.theme(), N = S.N, R = tokSum(S)[state.region], ys = Array.from(R.settle_hist);
    const total = ys.reduce((a, b) => a + b, 0);
    card.sub(`Number of ${plainRegion()} (all ${S.P} problems) per settling step. A slot settles at step 1 if its ${dsym(streamKey(S))} token never changes.`);
    C.barChart(card.body, {
      xs: S.steps, ys, height: 200, color: T.series[0], x: {title: 'Settling step $s$'}, y: {title: 'Slots'},
      tip: i => ({title: `Settling step ${i + 1}`, rows: [{value: String(ys[i]), label: `slots (${pct(ys[i] / (total || 1))} of ${total})`, color: T.series[0], kind: 'rect'}]}),
    });
    card.setTable(() => ({name: `settling_steps_${streamKey(S)}`, columns: ['settling step', 'slots', 'share'], rows: S.steps.map((s, i) => [s, ys[i], ys[i] / (total || 1)])}));
  }

  // ---------------------------------------------------------------- distributions
  function renderDist(card, {S}, m) {
    const T = C.theme(), N = S.N, M = S.metrics[m], R = regionsOf(S, m)[state.region];
    const log = M.scale === 'log', E = M.edges, B = E.length - 1, w = E[1] - E[0], ny = B + (log ? 1 : 0);
    const sp = mspec(m);
    card.sub(`How ${msym(m)} is spread over the ${plainRegion()} of all ${S.P} problems: one column per step, colored by the share of that step's slots in each bin${log ? ' (bottom row: exactly 0)' : ''}. Orange line: the mean.${sp.note ? ' ' + sp.note : ''}`);
    const frac = new Float64Array(N * ny);
    let fmin = Infinity;
    for (let s = 0; s < N; s++) {
      const n = R.n[s];
      if (!n) continue;
      for (let b = 0; b < B; b++) {
        const c = R.hist[s * B + b];
        if (c) { const v = c / n; frac[s * ny + (B - 1 - b)] = v; fmin = Math.min(fmin, v); }
      }
      if (log && R.hist_zero[s]) { const v = R.hist_zero[s] / n; frac[s * ny + B] = v; fmin = Math.min(fmin, v); }
    }
    if (!Number.isFinite(fmin)) { card.body.append(h('p', {class: 'skip'}, `No ${plainRegion()} have values here.`)); return; }
    const lmin = Math.min(-1, Math.floor(Math.log10(fmin)));
    const tOf = v => (Math.log10(v) - lmin) / -lmin;
    const shareLabel = k => (k >= -4 ? `${+(100 * 10 ** k).toPrecision(1)}%` : `10${C.sup(k)}`);
    const cb = [];
    const evN = Math.max(1, Math.ceil((-lmin + 1) / 4));
    for (let k = 0; k >= lmin; k -= evN) cb.push({t: (k - lmin) / -lmin, label: shareLabel(k)});
    C.colorBar(card.legend, {fn: T.seqFn, title: 'Share of the step\'s slots', ticks: cb});
    C.legend(card.legend, [{label: 'mean', color: T.series[1], kind: 'line'}]);
    const rowOfVal = v => (log ? (v > 0 ? (E[B] - Math.log10(v)) / w : v === 0 ? B + 0.5 : NaN) : (E[B] - v) / w);
    let yt;
    if (log) {
      const k0 = Math.ceil(E[0] - 1e-9), k1 = Math.floor(E[B] + 1e-9), ev = Math.max(1, Math.ceil((k1 - k0 + 1) / 7));
      yt = [];
      for (let k = k1; k >= k0; k -= ev) yt.push({c: (E[B] - k) / w, label: C.logLabel(k)});
      yt.push({c: B + 0.5, label: '0'});
    } else yt = C.niceTicks(E[0], E[B], 5).map(v => ({c: (E[B] - v) / w, label: fmt(v)}));
    C.heatmap(card.body, {
      nx: N, ny, height: 250, rowGapBefore: log ? B : null, margin: {l: 50}, gaps: false,
      color: (ix, iy) => { const v = frac[ix * ny + iy]; return v ? T.seqFn(tOf(v)) : null; },
      x: {ticks: stepTicks(N), title: 'Step $s$'},
      y: {ticks: yt, title: `${msym(m)}${munit(m)}`},
      tip: (ix, iy) => {
        const v = frac[ix * ny + iy], n = R.n[ix];
        let bin;
        if (log && iy === B) bin = 'exactly 0';
        else {
          const b = B - 1 - iy;
          bin = log ? `in [${fmt(10 ** E[b])}, ${fmt(10 ** E[b + 1])})` : `in [${fmt(E[b])}, ${fmt(E[b + 1])})`;
        }
        if (!n) return {title: `Step ${ix + 1}`, rows: [{value: '–', label: `${sp.label} is undefined at this step`}]};
        return {title: `Step ${ix + 1}`, rows: [
          {value: v ? pct(v, v < 0.01 ? 2 : 1) : '0%', label: `of the step's slots ${bin}`, color: v ? T.seqFn(tOf(v)) : null, kind: 'rect'},
          {sep: true},
          {value: fmt(R.mean[ix]), label: 'mean', color: T.series[1]},
          {value: fmt(R.q50[ix]), label: 'median'},
          {value: `${fmt(R.q05[ix])} to ${fmt(R.q95[ix])}`, label: '5–95% range'},
          {value: pct(R.zero[ix]), label: 'exactly 0'},
          {value: String(n), label: 'slots'},
        ]};
      },
      overlay: (g, geom) => {
        let d = '', pen = false;
        for (let s = 0; s < N; s++) {
          const rc = rowOfVal(R.mean[s]);
          if (!Number.isFinite(rc)) { pen = false; continue; }
          d += `${pen ? 'L' : 'M'}${geom.colCenter(s).toFixed(1)},${geom.rowPos(rc).toFixed(1)}`;
          pen = true;
        }
        if (d) C.svg('path', {d, class: 'overlay-line', stroke: T.series[1]}, g);
      },
    });
    card.setTable(() => ({name: `${m}_per_step_${state.region}`, columns: ['step', 'slots', 'mean', 'q05', 'q25', 'median', 'q75', 'q95', 'share exactly 0'],
      rows: S.steps.map((s, k) => [s, R.n[k], R.mean[k], R.q05[k], R.q25[k], R.q50[k], R.q75[k], R.q95[k], R.zero[k]])}));
  }

  // ---------------------------------------------------------------- per-problem trajectories
  function renderTraj(card, {S}, m) {
    const T = C.theme(), N = S.N, P = S.P, M = S.metrics[m], R = regionsOf(S, m)[state.region], A = R['pp_' + state.agg];
    const sp = mspec(m), log = M.scale === 'log', xs = S.steps, d = S.dec[state.decoder] || null;
    card.sub(`${AGG[state.agg]} of ${msym(m)} over each problem's ${plainRegion()}, at every step.` +
      (d ? ` Left: problems whose final ${dsym(state.decoder)} decode is correct; a dot marks the step from which each stays correct.` : '') +
      ' Click a line to open that problem.' + (log ? ' Exact zeros sit in the lane below the axis.' : ''));
    const lines = range(0, P - 1).map(i => ({key: i, ys: rowOf(A, i, N)}));
    const panels = d
      ? [{title: 'Final decode correct', members: lines.filter(l => d.correct[l.key * N + N - 1])},
        {title: 'Final decode not correct', members: lines.filter(l => !d.correct[l.key * N + N - 1])}]
      : [{title: 'All problems', members: lines}];
    let lo = Infinity, hi = -Infinity;
    for (const l of lines) for (const v of l.ys) {
      if (!Number.isFinite(v)) continue;
      if (log && !(v > 0)) continue;
      lo = Math.min(lo, v);
      hi = Math.max(hi, v);
    }
    // Shared by both panels; a linear axis zooms on the data (the margin lives near 1).
    let ymeta;
    if (log) ymeta = {type: 'log', min: Number.isFinite(lo) ? lo : null, max: Number.isFinite(hi) ? hi : null, zeroLane: true};
    else {
      const a = Number.isFinite(lo) ? lo : 0, b = Number.isFinite(hi) && hi > a ? hi : a + 1, st = C.niceNum((b - a) / 5);
      ymeta = {min: Math.floor(a / st + 1e-9) * st, max: Math.min(Math.ceil(b / st - 1e-9) * st, sp.range ? sp.range[1] : Infinity)};
    }
    const medOf = mem => xs.map((s, k) => median(mem.map(l => l.ys[k])));
    const lg = [{label: 'one problem', color: T.series[0], kind: 'thin'}, {label: 'median of the panel', color: T.series[0], kind: 'thick'}];
    if (panels.length > 1) lg.push({label: 'median of the other panel', color: T.muted, kind: 'line'});
    lg.push({label: `problem ${state.problem} (selected)`, color: T.ink1, kind: 'line'});
    if (d) lg.push({label: 'correct from this step on', color: T.ink2, kind: 'dot'});
    C.legend(card.legend, lg);
    const box = h('div', {class: panels.length > 1 ? 'facets' : ''});
    card.body.append(box);
    const meds = panels.map(p => medOf(p.members));
    panels.forEach((pn, k) => {
      const cell = h('div');
      box.append(cell);
      cell.append(h('div', {class: 'facet-title'}, `${pn.title} (${pn.members.length})`));
      if (!pn.members.length) { cell.append(h('p', {class: 'skip'}, 'No problems.')); return; }
      const series = [{key: 'med', name: 'median of the panel', color: T.series[0], ys: meds[k], width: 2.5}];
      if (panels.length > 1) series.push({key: 'other', name: 'median of the other panel', color: T.muted, ys: meds[1 - k], width: 1.5});
      const selLine = pn.members.find(l => l.key === state.problem);
      if (selLine) series.push({key: 'sel', name: `problem ${state.problem}`, color: T.ink1, ys: selLine.ys, width: 2});
      const markers = d && k === 0 ? pn.members.filter(l => d.stable[l.key]).map(l => ({x: d.stable[l.key], y: l.ys[d.stable[l.key] - 1], color: T.ink2, r: 3.5})) : [];
      C.lineChart(cell, {
        xs, height: 230, x: xSteps(N), y: Object.assign({title: `${AGG[state.agg]} of ${msym(m)}${munit(m)}`}, ymeta),
        series, markers,
        background: {lines: pn.members, color: T.series[0], alpha: 0.3, onClick: i => set({problem: i}),
          tip: (i, q) => ({title: `Problem ${i} · step ${xs[q]}`, note: 'Click to open this problem', rows: [
            {value: fmt(lines[i].ys[q]), label: `${AGG[state.agg].toLowerCase()} of ${lc(sp.label)}`},
            d ? {value: d.stable[i] ? `s = ${d.stable[i]}` : 'never', label: 'correct from'} : null,
            d ? finalRow(S, d, i) : null,
          ].filter(Boolean)})},
        tip: q => ({title: `Step s = ${xs[q]}`, rows: series.map(s => ({value: fmt(s.ys[q]), label: s.name, color: s.color}))}),
      });
    });
    card.setTable(() => ({name: `${m}_${state.agg}_${state.region}_per_problem`, columns: ['problem', 'final correct', ...xs.map(s => 's' + s)],
      rows: lines.map(l => [l.key, d ? d.correct[l.key * N + N - 1] : null, ...l.ys])}));
  }

  // ---------------------------------------------------------------- problem explorer
  function renderPcard(card, {S, Pd}) {
    const T = C.theme(), i = state.problem, N = S.N, d = S.dec[state.decoder], sudoku = isSudoku(S) && !!Pd.grid;
    const where = Pd.dataset_index == null ? '' : sudoku
      ? ` · ${S.meta.difficulty ? S.meta.difficulty + ' ' : ''}Sudoku, validation puzzle #${Pd.dataset_index}` : ` · GSM8K test #${Pd.dataset_index}`;
    card.title(`Problem ${i}${where}`);
    if (d) {
      const key = cellState(S, d, i, N - 1), k = STATES[key];
      card.body.append(h('div', {class: 'facts'}, h('span', {class: 'badge'}, h('span', {class: 'key', style: {background: k.fill(T)}}), `${k.glyph} final ${dplain(state.decoder)} decode: ${stateLabel(S, key)}`)));
    }
    if (sudoku) {
      card.body.append(h('div', {class: 'sudoku-wrap'},
        miniGrid('Puzzle (the prompt)', Pd.grid.puzzle, Pd.grid.kind), miniGrid('Solution (unique)', Pd.grid.solution, Pd.grid.kind)));
    } else if (Pd.question) card.body.append(h('p', {class: 'pcard-q'}, Pd.question));
    const facts = h('div', {class: 'facts'});
    const fact = (label, value) => facts.append(h('span', null, `${label} `, h('b', null, value)));
    if (sudoku) {
      fact('Clues', `${Pd.grid.n_clues} of 81`);
      fact('Blank cells', String(81 - Pd.grid.n_clues));
    } else fact('Gold answer', Pd.gold ?? '–');
    if (d) {
      if (sudoku) {
        const q = i * N + N - 1;
        fact('Final decode', d.correct[q] ? 'solved' : d.wrong_cells ? `${d.wrong_cells[q]} cells wrong, ${d.violations ? d.violations[q] : '?'} violations` : 'not solved');
      } else fact('Final answer', d.answers ? (d.answers[i][N - 1] ?? 'none') : '?');
      fact('First correct at', d.first[i] ? `s = ${d.first[i]}` : 'never');
      fact('Correct from', d.stable[i] ? `s = ${d.stable[i]}` : '–');
      fact('Correctness changes', String(d.flips[i]));
    }
    if (tokSum(S)) { const ls = tokSum(S)[state.region].last_settle[i]; fact(`${dplain(streamKey(S))} tokens of the ${plainRegion()} final from`, ls ? `s = ${ls}` : '–'); }
    card.body.append(facts);
    const sizes = h('div', {class: 'facts'});
    const fact2 = (label, value) => sizes.append(h('span', null, `${label} `, h('b', null, value)));
    if (sudoku) {
      fact2('Prompt', `${Pd.prompt_len} tokens ([BOS] puzzle [BOS])`);
      fact2('Generated slots', `${Pd.G} (81 cells and 8 row separators)`);
    } else {
      fact2('Prompt', `${Pd.prompt_len} tokens`);
      fact2('Generated slots', String(Pd.G));
      const cl = Pd.content_len[streamKey(S)];
      fact2('Content', `${cl} slots`);
      fact2('Tail (EOS, [PAD])', `${Pd.G - cl} slots`);
    }
    card.body.append(sizes);
    if (Pd.ground_truth && !sudoku) card.body.append(h('details', {class: 'gt'}, h('summary', null, 'Reference solution (GSM8K)'), h('pre', null, Pd.ground_truth)));
  }
  // A small static Sudoku grid (puzzle or solution) of 89 slot tokens; clue cells in bold.
  function miniGrid(title, toks, kind) {
    const grid = h('div', {class: 'sgrid small', role: 'img', 'aria-label': title});
    for (let r = 0; r < 9; r++) {
      for (let c = 0; c < 9; c++) {
        const j = 10 * r + c, t = toks[j];
        grid.append(h('div', {class: `scell r${r} c${c}${kind[j] === 1 ? ' clue' : ''}`}, t >= 1 && t <= 9 ? String(t) : ''));
      }
    }
    return h('div', {class: 'sgrid-box'}, h('div', {class: 'sgrid-title'}, title), grid);
  }

  function renderAnswers(card, {S}) {
    const T = C.theme(), N = S.N, i = state.problem, keys = S.decoderKeys, grid = keys.some(k => S.dec[k].wrong_cells);
    card.sub(grid
      ? 'After each step, the number of cells of the decoded grid that differ from the solution (✓: solved, i.e. exact match). Click a step to show its grid below.'
      : `The program's answer after each step (decode of $p_s$, run in the sandbox). Gold answer: ${S.problems.gold[i] ?? '?'}. Click a step to show its text below.`);
    stateLegend(card.legend, T, S);
    const st = (ix, iy) => STATES[cellState(S, S.dec[keys[iy]], i, ix)];
    const hm = C.heatmap(card.body, {
      nx: N, ny: keys.length, rowH: 26, margin: {l: 52},
      color: (ix, iy) => st(ix, iy).fill(T),
      label: (ix, iy) => { const a = answerLabel(S, S.dec[keys[iy]], i, ix); return a != null ? a : st(ix, iy).glyph; },
      labelColor: (ix, iy) => st(ix, iy).ink(T),
      x: {ticks: stepTicks(N), title: 'Step $s$'},
      y: {ticks: keys.map((k, r) => ({c: r + 0.5, label: dplain(k)}))},
      tip: (ix, iy) => {
        const d = S.dec[keys[iy]], k = st(ix, iy);
        return {title: `${dspec(keys[iy]).label} · step ${ix + 1}`, note: `Click to show this step's ${grid ? 'grid' : 'text'}`, rows: [
          {value: stateLabel(S, cellState(S, d, i, ix)), label: '', color: k.fill(T), kind: 'rect'},
          ...answerRows(S, d, i, ix),
        ]};
      },
      onClick: ix => set({step: ix + 1}),
    });
    card.marks = () => hm.setMarks({cols: [stepOf(N) - 1]});
    card.marks();
    if (grid) {
      card.setTable(() => ({name: `answers_problem${i}`, columns: ['step', ...keys.flatMap(k => [`${k} wrong cells`, `${k} violations`, `${k} correct`, `${k} status`])],
        rows: S.steps.map(s => [s, ...keys.flatMap(k => { const d = S.dec[k], q = i * N + s - 1; return [d.wrong_cells ? d.wrong_cells[q] : null, d.violations ? d.violations[q] : null, d.correct[q], statusText(S, d, i, s - 1)]; })])}));
    } else {
      card.setTable(() => ({name: `answers_problem${i}`, columns: ['step', ...keys.flatMap(k => [`${k} answer`, `${k} correct`, `${k} status`])],
        rows: S.steps.map(s => [s, ...keys.flatMap(k => { const d = S.dec[k]; return [d.answers ? d.answers[i][s - 1] : null, d.correct[i * N + s - 1], statusText(S, d, i, s - 1)]; })])}));
    }
  }

  function metricNorm(Pd, m, slots) {
    const V = Pd.metrics[m], log = mspec(m).scale === 'log', N = Pd.N, G = Pd.G, sp = mspec(m);
    let lo = Infinity, hi = -Infinity;
    for (let s = 0; s < N; s++) for (const j of slots) {
      const v = V[s * G + j];
      if (!Number.isFinite(v) || (log && !(v > 0))) continue;
      lo = Math.min(lo, v);
      hi = Math.max(hi, v);
    }
    if (!log && sp.range) { lo = sp.range[0]; hi = sp.range[1]; }
    const a = log ? Math.log10(lo) : lo, b = log ? Math.log10(hi) : hi, span = (b - a) || 1;
    const t = v => {
      if (!Number.isFinite(v)) return null;
      if (log) return v > 0 ? Math.min(1, Math.max(0, (Math.log10(v) - a) / span)) : -1;
      return Math.min(1, Math.max(0, (v - a) / span));
    };
    t.lo = lo; t.hi = hi; t.log = log; t.a = a; t.b = b;
    return t;
  }
  function normTicks(t) {
    if (!Number.isFinite(t.lo)) return [];
    if (t.log) {
      const k0 = Math.ceil(t.a - 1e-9), k1 = Math.floor(t.b + 1e-9), ev = Math.max(1, Math.ceil((k1 - k0 + 1) / 4));
      const out = [];
      for (let k = k0; k <= k1; k += ev) out.push({t: (k - t.a) / ((t.b - t.a) || 1), label: C.logLabel(k)});
      return out;
    }
    return C.niceTicks(t.lo, t.hi, 4).map(v => ({t: (v - t.lo) / ((t.hi - t.lo) || 1), label: fmt(v)}));
  }

  // Step slider, play button, decoder switch and color menu of the text and grid views, and
  // the legend of the coloring. Returns the toolbar, the color mode (colorBy; norm is null
  // when coloring by settling) and sync(), which shows the current step and returns it.
  function stepControls(card, S, Pd, src, slots) {
    const T = C.theme(), N = Pd.N;
    const slider = h('input', {type: 'range', min: 1, max: N, step: 1, 'aria-label': 'Step s'});
    const stepLabel = h('span', {class: 'stepnum'});
    const prevB = h('button', {class: 'btn icon', type: 'button', 'aria-label': 'Previous step'}, '◀');
    const nextB = h('button', {class: 'btn icon', type: 'button', 'aria-label': 'Next step'}, '▶');
    const playB = h('button', {class: 'btn', type: 'button'}, '▶ Play');
    const colorSel = h('select', {'aria-label': 'Color tokens by'}, h('option', {value: 'settle'}, 'settling'),
      S.metricKeys.filter(m => Pd.metrics[m]).map(m => h('option', {value: m}, mspec(m).label)));
    colorSel.value = Pd.metrics[state.colorBy] ? state.colorBy : 'settle';
    colorSel.addEventListener('change', () => set({colorBy: colorSel.value}));
    const tokOpts = S.decoderKeys.filter(k => S.streams && S.streams[k]).map(k => [k, k === 'sample' ? `sampled ${dsym(k)}` : k === 'argmax' ? `argmax ${dsym(k)}` : dsym(k)]);
    const bar = h('div', {class: 'toolbar'}, prevB, slider, nextB, stepLabel, playB,
      tokOpts.length > 1 ? h('span', {class: 'ctl', title: 'The same decoder switch as in the bar above: it changes every plot'}, 'Decoder', seg(tokOpts, src, v => set({decoder: v}), 'Decoder')) : null,
      h('label', {class: 'ctl'}, 'Color by', colorSel));
    const colorBy = colorSel.value;
    let norm = null;
    if (colorBy === 'settle') {
      C.legend(card.legend, [
        {label: 'differs from the final token', swatch: h('span', {class: 'key rect', style: {background: `color-mix(in srgb, ${T.series[1]} 52%, transparent)`}})},
        {label: 'final token, changes again later', swatch: h('span', {class: 'key rect', style: {background: `color-mix(in srgb, ${T.series[1]} 20%, transparent)`}})},
        {label: 'settled', swatch: h('span', {class: 'key rect', style: {background: 'transparent', boxShadow: `inset 0 0 0 1px ${T.axis}`}})},
        {label: 'underlined: changed since step s − 1', swatch: h('span', {class: 'key rect', style: {background: 'transparent', boxShadow: `inset 0 -2px 0 ${T.ink1}`}})},
      ]);
    } else {
      norm = metricNorm(Pd, colorBy, slots);
      const tint = t => `color-mix(in srgb, ${T.series[0]} ${Math.round(8 + 62 * t)}%, transparent)`;
      const fn = t => C.mix(T.surface, T.series[0], 0.08 + 0.62 * t);
      C.colorBar(card.legend, {fn, title: `${msym(colorBy)}${munit(colorBy)}`, ticks: normTicks(norm),
        extras: norm.log ? [{color: T.surface, label: 'exactly 0 or undefined: no tint'}] : []});
      norm.tint = tint;
    }
    C.legend(card.legend, [{label: 'selected slot', swatch: h('span', {class: 'key rect', style: {background: 'transparent', boxShadow: `inset 0 0 0 2px ${T.series[0]}`}})}]);
    slider.addEventListener('input', () => set({step: +slider.value}));
    prevB.addEventListener('click', () => set({step: stepOf(N) - 1}));
    nextB.addEventListener('click', () => set({step: stepOf(N) + 1}));
    let timer = null;
    const stop = () => { if (timer) clearInterval(timer); timer = null; playB.textContent = '▶ Play'; };
    playB.addEventListener('click', () => {
      if (timer) { stop(); return; }
      if (stepOf(N) >= N) set({step: 1});
      playB.textContent = '❚❚ Pause';
      timer = setInterval(() => { const s = stepOf(N); if (s >= N) stop(); else set({step: s + 1}); }, 450);
    });
    card.cleanup = stop;
    const sync = () => {
      const s = stepOf(N);
      slider.value = String(s);
      stepLabel.textContent = `s = ${s} of ${N}`;
      prevB.disabled = s <= 1;
      nextB.disabled = s >= N;
      return s;
    };
    return {bar, colorBy, norm, sync};
  }

  function renderText(card, ctx) {
    const {S, Pd} = ctx;
    if (isSudoku(S) && Pd.grid) { renderGrid(card, ctx); return; }
    const N = Pd.N, G = Pd.G;
    const {key: src, tokens, settle} = streamOf(S, Pd);
    if (!tokens || !settle) { card.skip('it has no tokens for this decoder'); return; }
    const slots = regionSlots(S, Pd);
    const eos = S.meta.eos_id, pad = S.meta.pad_id;
    card.sub(`The ${src === 'argmax' ? `top-1 tokens $v^{(1)}_s$ (${dsym(src)} decode)` : src === 'sample' ? `tokens sampled from $p_s$ by ${dsym(src)}` : `${dsym(src)} tokens`} of the ${plainRegion()} at step $s$, as text: the program that is scored at that step. Move the slider or press play to watch the program form; hover a token for its top candidates, click it to inspect the slot.`);
    const ctl = stepControls(card, S, Pd, src, slots), norm = ctl.norm, colorBy = ctl.colorBy;
    const box = h('div', {class: 'tokens'});
    card.body.append(ctl.bar, box);
    function tokenTip(j) {
      const s = stepOf(N), k = (s - 1) * G + j;
      const rows = [];
      if (Pd.K) {
        for (let r = 0; r < Math.min(5, Pd.K); r++) {
          const lp = Pd.topk_logp[k * Pd.K + r];
          if (!Number.isFinite(lp)) continue;
          rows.push({value: fmtProb(lp), label: `“${showTok(Pd.tok(Pd.topk_id[k * Pd.K + r]))}”${r === 0 ? '  top-1' : ''}`});
        }
        rows.push({sep: true});
      }
      for (const m of S.metricKeys) if (Pd.metrics[m]) rows.push({value: fmt(Pd.metrics[m][k]), label: mspec(m).label});
      rows.push({sep: true});
      rows.push({value: `“${showTok(Pd.tok(tokens[(N - 1) * G + j]))}”`, label: 'final token'});
      rows.push({value: `s = ${settle[j]}`, label: 'settling step'});
      return {title: `Slot ℓ = ${j} (position ${Pd.prompt_len + j}) · step ${s}`, rows, note: Pd.K ? 'Candidates: probability, then token. Click to inspect this slot.' : 'Click to inspect this slot.'};
    }
    function draw() {
      const s = ctl.sync();
      const row = (s - 1) * G, last = (N - 1) * G;
      const frag = document.createDocumentFragment();
      for (const j of slots) {
        const id = tokens[row + j], str = Pd.tok(id);
        const sp = document.createElement('span');
        let cls = 'tok';
        if (id === eos || id === pad) cls += ' special';
        if (s > 1 && tokens[row - G + j] !== id) cls += ' changed';
        if (!norm) {
          if (id !== tokens[last + j]) cls += ' differs';
          else if (settle[j] > s) cls += ' pending';
        } else {
          const t = norm(Pd.metrics[colorBy][row + j]);
          if (t != null && t >= 0) sp.style.background = norm.tint(t);
        }
        if (j === state.slot) cls += ' sel';
        sp.className = cls;
        sp.dataset.j = j;
        sp.textContent = str === '' ? '∅' : str.replace(/\n/g, '↵\n');
        frag.append(sp);
      }
      box.replaceChildren(frag);
    }
    box.addEventListener('pointermove', e => {
      const t = e.target.closest('.tok');
      if (!t) { tip.hide(); return; }
      tip.show(e, tokenTip(+t.dataset.j));
    });
    box.addEventListener('pointerleave', () => tip.hide());
    box.addEventListener('click', e => { const t = e.target.closest('.tok'); if (t) set({slot: +t.dataset.j}); });
    card.marks = draw;
    draw();
  }

  // Sudoku: the decoded grid at step s, in place of the text view. Same controls, coloring and
  // candidates; red digits differ from the solution; cells outside the region are faded.
  function renderGrid(card, {S, Pd}) {
    const T = C.theme(), N = Pd.N, G = Pd.G, g = Pd.grid;
    const {key: src, tokens, settle} = streamOf(S, Pd);
    if (!tokens || !settle) { card.skip('it has no tokens for this decoder'); return; }
    const d = S.dec[src] || null, slots = regionSlots(S, Pd), inRegion = new Uint8Array(G);
    for (const j of slots) inRegion[j] = 1;
    card.title('Decoded grid at step $s$');
    card.sub(`The ${src === 'argmax' ? `top-1 tokens $v^{(1)}_s$ (${dsym(src)} decode)` : src === 'sample' ? `tokens sampled from $p_s$ by ${dsym(src)}` : `${dsym(src)} tokens`} at step $s$, laid out as the grid that is scored at that step. Bold digits are the puzzle's clues; a red digit with a corner mark differs from the solution${state.region !== 'all' ? `; cells outside the ${plainRegion()} are grey and not colored` : ''}. Move the slider or press play to watch the grid form; hover a cell for its candidates, click it to inspect the slot.`);
    const ctl = stepControls(card, S, Pd, src, slots), norm = ctl.norm;
    C.legend(card.legend, [
      {label: 'bold: clue given in the puzzle', swatch: h('span', {class: 'key sk'}, h('b', null, '7'))},
      {label: 'red with a corner mark: differs from the solution', swatch: h('span', {class: 'key sk wrong'}, '7')},
      state.region !== 'all' ? {label: `grey: not one of the ${plainRegion()}`, swatch: h('span', {class: 'key sk out'}, '7')} : null,
    ].filter(Boolean));
    const gridEl = h('div', {class: 'sgrid', role: 'grid', 'aria-label': 'Decoded grid'});
    const cells = [];
    for (let r = 0; r < 9; r++) {
      for (let c = 0; c < 9; c++) {
        const j = 10 * r + c, el = h('div', {role: 'gridcell', dataset: {j: String(j)}});
        cells.push({el, j, base: `scell r${r} c${c}${g.kind[j] === 1 ? ' clue' : ''}`});
        gridEl.append(el);
      }
    }
    const statusEl = h('div', {class: 'sgrid-status'});
    card.body.append(ctl.bar, h('div', {class: 'sudoku-wrap'}, gridEl, statusEl));
    const shown = t => (t >= 1 && t <= 9 ? String(t) : t === 0 ? '_' : t === g.sep_id ? '|' : t === 11 ? 'B' : '?');
    function cellTip(j) {
      const s = stepOf(N), k = (s - 1) * G + j, rows = [];
      if (Pd.K) {
        for (let r = 0; r < Math.min(5, Pd.K); r++) {
          const lp = Pd.topk_logp[k * Pd.K + r];
          if (!Number.isFinite(lp)) continue;
          rows.push({value: fmtProb(lp), label: `“${showTok(Pd.tok(Pd.topk_id[k * Pd.K + r]))}”${r === 0 ? '  top-1' : ''}`});
        }
        rows.push({sep: true});
      }
      for (const m of S.metricKeys) if (Pd.metrics[m]) rows.push({value: fmt(Pd.metrics[m][k]), label: mspec(m).label});
      rows.push({sep: true});
      rows.push({value: `“${showTok(Pd.tok(tokens[k]))}”`, label: `${dplain(src)} token at this step`});
      rows.push({value: `“${showTok(Pd.tok(tokens[(N - 1) * G + j]))}”`, label: 'final token'});
      rows.push({value: `s = ${settle[j]}`, label: 'settling step'});
      rows.push({value: String(g.solution[j]), label: g.kind[j] === 1 ? 'solution (a clue of the puzzle)' : 'solution'});
      const x = cellOf(j);
      return {title: `Row ${x.r + 1}, column ${x.c + 1} (slot ℓ = ${j}) · step ${s}`, rows,
        note: Pd.K ? 'Candidates: probability, then token. Click to inspect this slot.' : 'Click to inspect this slot.'};
    }
    function draw() {
      const s = ctl.sync(), row = (s - 1) * G, last = (N - 1) * G;
      let wrong = 0, changed = 0;
      for (const {el, j, base} of cells) {
        const id = tokens[row + j];
        let cls = base;
        if (!inRegion[j]) cls += ' out';
        if (id !== g.solution[j]) { cls += ' wrong'; wrong++; }
        if (s > 1 && tokens[row - G + j] !== id) { cls += ' changed'; changed++; }
        el.style.background = '';
        if (inRegion[j] && !norm) {
          if (id !== tokens[last + j]) cls += ' differs';
          else if (settle[j] > s) cls += ' pending';
        } else if (inRegion[j]) {
          const t = norm(Pd.metrics[ctl.colorBy][row + j]);
          if (t != null && t >= 0) el.style.background = norm.tint(t);
        }
        if (j === state.slot) cls += ' sel';
        el.className = cls;
        el.textContent = shown(id);
      }
      const badSeps = [];
      for (let r = 0; r < 8; r++) {
        const id = tokens[row + 10 * r + 9];
        if (id !== g.sep_id) badSeps.push(`after row ${r + 1} (“${showTok(Pd.tok(id))}”)`);
      }
      const q = state.problem * S.N + s - 1, solved = d ? !!d.correct[q] : !wrong && !badSeps.length;
      const stat = (b, text) => h('div', {class: 'sgrid-stat'}, h('b', null, b), text);
      statusEl.replaceChildren(...[  // replaceChildren, unlike h(), would print a null
        stat(solved ? 'Solved' : 'Not solved', ` at step ${s} of ${N}`),
        stat(String(wrong), ' of 81 cells differ from the solution'),
        d && d.violations ? stat(String(d.violations[q]), ' constraint violations (missing digits in rows, columns and boxes; changed clues; misplaced separators)') : null,
        s > 1 ? stat(String(changed), ` of 81 cells changed since step ${s - 1}`) : null,
        badSeps.length ? h('div', {class: 'sgrid-stat warn'}, `Row separator slots holding another token: ${badSeps.join(', ')}`) : null,
      ].filter(Boolean));
    }
    gridEl.addEventListener('pointermove', e => {
      const t = e.target.closest('.scell');
      if (!t) { tip.hide(); return; }
      tip.show(e, cellTip(+t.dataset.j));
    });
    gridEl.addEventListener('pointerleave', () => tip.hide());
    gridEl.addEventListener('click', e => { const t = e.target.closest('.scell'); if (t) set({slot: +t.dataset.j}); });
    card.marks = draw;
    draw();
  }

  // Ticks of a slot axis: slot numbers at nice values for a contiguous range, at evenly
  // spaced columns for scattered slots (Sudoku cells).
  function slotTicksOf(slots) {
    const n = slots.length;
    if (!n) return [];
    if (slots[n - 1] - slots[0] === n - 1) return slotTicks(slots[0], slots[n - 1] + 1);
    return C.intTicks(0, n - 1).map(ix => ({c: ix + 0.5, label: String(slots[ix])}));
  }
  const slotTitle = (Pd, j, s) => `Slot ℓ = ${j}${Pd.grid ? ` (${slotWhere(Pd, j)})` : ''} · step ${s}`;
  function slotHeatmap(card, S, Pd, opts) {
    const N = Pd.N, slots = regionSlots(S, Pd), nx = slots.length;
    if (!nx) { card.body.append(h('p', {class: 'skip'}, `This problem has no ${plainRegion()}.`)); return null; }
    const col = new Map(slots.map((j, ix) => [j, ix]));
    const rowH = Math.max(3, Math.min(9, 300 / N));
    const cl = Pd.content_len[streamKey(S)];
    const hm = C.heatmap(card.body, {
      nx, ny: N, rowH, margin: {l: 40},
      color: (ix, iy) => opts.color(slots[ix], iy),
      x: {ticks: slotTicksOf(slots), title: Pd.grid ? 'Slot $\\ell$ (cell in row $r$, column $c$ is slot $10(r-1) + c - 1$)' : 'Slot $\\ell$ (generated position)'},
      y: {ticks: stepTicks(N), title: 'Step $s$'},
      tip: (ix, iy) => opts.tip(slots[ix], iy + 1),
      onClick: (ix, iy) => set({slot: slots[ix], step: iy + 1}),
      overlay: state.region === 'all' && cl < Pd.G && col.has(cl) ? (g, geom) => {
        const x = Math.round(geom.colX(col.get(cl))) - 0.5;
        C.svg('line', {x1: x, x2: x, y1: geom.y0 - 4, y2: geom.y1, class: 'boundary'}, g);
        C.svg('text', {x: x + 4, y: geom.y0 - 6, class: 'boundary-label'}, g).textContent = 'final EOS';
      } : null,
    });
    card.marks = () => hm.setMarks({cols: state.slot != null && col.has(state.slot) ? [col.get(state.slot)] : [], rows: [stepOf(N) - 1]});
    card.marks();
    return hm;
  }

  function renderTop1Map(card, {S, Pd}) {
    const T = C.theme(), N = Pd.N, G = Pd.G, {key: src, tokens: top1, settle} = streamOf(S, Pd), argmax = Pd.tokens.top1;
    if (!top1 || !settle) { card.skip('it has no tokens for this decoder'); return; }
    card.sub(String.raw`Columns are slots $\ell$, rows are steps $s$ (step 1 at the top). Color says whether the ${dsym(src)} token $y^\ell_s$ is already the final one. Click a cell to inspect that slot.`);
    const cDiff = T.series[1], cPend = C.mix(T.surface, T.series[1], 0.3), cSet = T.cellZero;
    C.legend(card.legend, [{label: 'differs from the final token', color: cDiff, kind: 'rect'}, {label: 'final token, changes again later', color: cPend, kind: 'rect'},
      {label: 'settled: final token from here on', color: cSet, kind: 'rect'}, {label: 'selected slot and step', swatch: h('span', {class: 'key rect', style: {background: 'transparent', boxShadow: `inset 0 0 0 1.5px ${T.hl}`}})}]);
    slotHeatmap(card, S, Pd, {
      color: (j, iy) => (top1[iy * G + j] !== top1[(N - 1) * G + j] ? cDiff : settle[j] > iy + 1 ? cPend : cSet),
      tip: (j, s) => {
        const id = top1[(s - 1) * G + j], fin = top1[(N - 1) * G + j];
        const k = id !== fin ? 'differs from the final token' : settle[j] > s ? 'final token, changes again later' : 'settled';
        return {title: slotTitle(Pd, j, s), note: 'Click to inspect this slot', rows: [
          {value: `“${showTok(Pd.tok(id))}”`, label: `${dplain(src)} token at this step`, color: id !== fin ? cDiff : settle[j] > s ? cPend : cSet, kind: 'rect'},
          argmax && argmax !== top1 ? {value: `“${showTok(Pd.tok(argmax[(s - 1) * G + j]))}”`, label: 'top-1 token at this step'} : null,
          {value: `“${showTok(Pd.tok(fin))}”`, label: `final ${dplain(src)} token`},
          {value: `s = ${settle[j]}`, label: 'settling step'},
          {value: k, label: ''},
        ].filter(Boolean)};
      },
    });
    card.setTable(() => ({name: `tokens_${src}_problem${state.problem}`, columns: ['slot', 'position', 'final token', 'settling step', 'changes'],
      rows: regionSlots(S, Pd).map(j => {
        let ch = 0;
        for (let s = 1; s < N; s++) if (top1[s * G + j] !== top1[(s - 1) * G + j]) ch++;
        return [j, Pd.prompt_len + j, showTok(Pd.tok(top1[(N - 1) * G + j])), settle[j], ch];
      })}));
  }

  function renderSlotMap(card, {S, Pd}, m) {
    const T = C.theme(), N = Pd.N, G = Pd.G, V = Pd.metrics[m], sp = mspec(m);
    if (!V) { card.skip(`this problem has no ${lc(sp.label)} data`); return; }
    const slots = regionSlots(S, Pd);
    const norm = metricNorm(Pd, m, slots);
    card.sub(`${msym(m)} for every ${plainRegion().replace(/s$/, '')} $\\ell$ (columns) and step $s$ (rows) of problem ${state.problem}${norm.log ? ', on a log color scale; exact zeros in gray, undefined values blank' : ''}.${sp.note ? ' ' + sp.note : ''}`);
    let nZero = 0, nNaN = 0;
    for (let s = 0; s < N; s++) for (const j of slots) { const v = V[s * G + j]; if (!Number.isFinite(v)) nNaN++; else if (v === 0) nZero++; }
    const extras = [];
    if (norm.log && nZero) extras.push({color: T.cellZero, label: 'exactly 0'});
    if (nNaN) extras.push({color: T.surface, label: 'undefined (blank)'});
    C.colorBar(card.legend, {fn: T.seqFn, title: `${msym(m)}${munit(m)}`, ticks: normTicks(norm), extras});
    const {key: src, tokens: top1} = streamOf(S, Pd);
    slotHeatmap(card, S, Pd, {
      color: (j, iy) => { const t = norm(V[iy * G + j]); return t == null ? null : t < 0 ? T.cellZero : T.seqFn(t); },
      tip: (j, s) => {
        const v = V[(s - 1) * G + j];
        return {title: slotTitle(Pd, j, s), note: 'Click to inspect this slot', rows: [
          {value: Number.isFinite(v) ? fmt(v) : 'undefined', label: sp.label, color: Number.isFinite(v) ? (v === 0 && norm.log ? T.cellZero : T.seqFn(Math.max(0, norm(v)))) : null, kind: 'rect'},
          top1 ? {value: `“${showTok(Pd.tok(top1[(s - 1) * G + j]))}”`, label: `${dplain(src)} token at this step`} : null,
        ].filter(Boolean)};
      },
    });
  }

  function renderSlot(card, {S, Pd}) {
    const T = C.theme(), N = Pd.N, G = Pd.G, xs = range(1, N);
    const slots = regionSlots(S, Pd);
    const {key: src, tokens: dtok, settle} = streamOf(S, Pd);
    let j = state.slot, auto = false;
    if (j == null || j < 0 || j >= G) {
      auto = true;
      j = slots.length ? slots[0] : 0;
      if (settle) { let bs = -1; for (const q of slots) if (settle[q] > bs) { bs = settle[q]; j = q; } }
    }
    const fin = dtok ? dtok[(N - 1) * G + j] : null;
    card.title(`Slot detail: $\\ell = ${j}$`);
    card.sub(`Problem ${state.problem}, generated position ${j} (sequence position ${Pd.prompt_len + j}${Pd.grid ? `; ${slotWhere(Pd, j)}` : ''}). ` +
      (auto ? 'Showing the slot of this region that settles last; click a slot in any plot above to choose another.' : 'Click a slot in any plot above to choose another.'));
    const facts = h('div', {class: 'facts'});
    if (fin != null) facts.append(h('span', null, `Final ${dplain(src)} token `, h('b', null, `“${showTok(Pd.tok(fin))}”`)));
    if (settle) facts.append(h('span', null, 'Settling step ', h('b', null, `s = ${settle[j]}`)));
    card.body.append(facts);
    const vl = settle ? [{x: settle[j], label: `settles (s = ${settle[j]})`}] : [];
    if (Pd.K) {
      const K = Pd.K, at = (s, r) => (s * G + j) * K + r;
      const cand = [], seen = new Set();
      for (let s = 0; s < N; s++) for (let r = 0; r < Math.min(2, K); r++) {
        const id = Pd.topk_id[at(s, r)];
        if (!seen.has(id)) { seen.add(id); cand.push(id); }
      }
      const shown = cand.slice(0, 6);
      const series = shown.map((id, c) => {
        const ys = new Array(N).fill(NaN);
        for (let s = 0; s < N; s++) for (let r = 0; r < K; r++) if (Pd.topk_id[at(s, r)] === id) { ys[s] = Pd.topk_logp[at(s, r)]; break; }
        return {key: id, name: `“${showTok(Pd.tok(id))}”${id === fin ? ' (final)' : ''}`, color: T.series[c], ys};
      });
      card.body.append(rich(h('div', {class: 'small-title'}), `Log-probability $\\log p_s^\\ell(v)$ of the tokens that are top-1 or top-2 at some step`));
      const cell = h('div');
      card.body.append(cell);
      C.lineChart(cell, {
        legend: series.map(s => ({label: s.name, color: s.color, kind: 'line'})),
        xs, height: 220, x: xSteps(N), y: {max: 0, title: '$\\log p_s^\\ell(v)$ (nats)'}, series, vlines: vl,
        tip: q => ({title: `Step s = ${xs[q]}`, rows: series.map(s => ({value: Number.isFinite(s.ys[q]) ? `${fmt(s.ys[q])} (p = ${fmtProb(s.ys[q])})` : `not in the top ${K}`, label: s.name, color: s.color}))}),
      });
      card.note(`Only the top ${K} tokens of each step are kept: a gap means the token was outside them at that step.` + (cand.length > shown.length ? ` ${cand.length - shown.length} more tokens were top-2 at some step and are not drawn.` : ''));
    }
    const grid = h('div', {class: 'smalls'});
    card.body.append(grid);
    for (const m of S.metricKeys) {
      const V = Pd.metrics[m];
      if (!V) continue;
      const sp = mspec(m), ys = xs.map(s => V[(s - 1) * G + j]);
      const cell = h('div');
      grid.append(cell);
      cell.append(rich(h('div', {class: 'small-title'}), `${sp.label}${sp.tex ? ': ' + msym(m) : ''}${munit(m)}`));
      C.lineChart(cell, {
        xs, height: 110, margin: {t: 8, b: 26}, x: {ticks: 'int', min: 1, max: N},
        y: sp.scale === 'log' ? {type: 'log', zeroLane: true} : {min: sp.range ? sp.range[0] : null, max: sp.range ? sp.range[1] : null},
        series: [{key: m, name: sp.label, color: T.series[0], ys, dots: N <= 64}], vlines: settle ? [{x: settle[j]}] : [],
      });
    }
    card.setTable(() => ({name: `slot${j}_problem${state.problem}`, columns: ['step', `${dplain(src)} token`, 'top-1 token', ...S.metricKeys.filter(m => Pd.metrics[m])],
      rows: xs.map(s => [s, dtok ? showTok(Pd.tok(dtok[(s - 1) * G + j])) : null, Pd.tokens.top1 ? showTok(Pd.tok(Pd.tokens.top1[(s - 1) * G + j])) : null, ...S.metricKeys.filter(m => Pd.metrics[m]).map(m => Pd.metrics[m][(s - 1) * G + j])])}));
  }

  // ---------------------------------------------------------------- Sudoku: wrong cells and violations
  function renderSudokuCounts(card, {S}) {
    const T = C.theme(), N = S.N, P = S.P, xs = S.steps, d = S.dec[state.decoder];
    if (!d || !d.wrong_cells) { card.skip(`it has no wrong-cell counts for the ${dplain(state.decoder)} decoder`); return; }
    card.sub(`One line per problem, for the ${dsym(state.decoder)} decode at each step. Left: cells that differ from the solution (needs the solution). Right: constraint violations of the decoded grid, which a sampler can check without the solution: the digits missing from each row, column and box, plus changed clues and misplaced row separators. Both are 0 exactly when the grid is solved. Click a line to open that problem.`);
    C.legend(card.legend, [{label: 'one problem', color: T.series[0], kind: 'thin'}, {label: 'median over problems', color: T.series[0], kind: 'thick'},
      {label: `problem ${state.problem} (selected)`, color: T.ink1, kind: 'line'}]);
    const box = h('div', {class: 'facets'});
    card.body.append(box);
    const lines = {};
    for (const [key, title, ytitle] of [['wrong_cells', 'Cells that differ from the solution', 'Wrong cells (of 81)'],
      ['violations', 'Constraint violations (no solution needed)', 'Violations']]) {
      const A = d[key];
      if (!A) continue;
      const cell = h('div');
      box.append(cell);
      cell.append(h('div', {class: 'facet-title'}, title));
      const ls = lines[key] = range(0, P - 1).map(i => ({key: i, ys: rowOf(A, i, N)}));
      const med = xs.map((s, k) => median(ls.map(l => l.ys[k])));
      const sel = ls[state.problem];
      C.lineChart(cell, {
        xs, height: 230, x: xSteps(N), y: {min: 0, title: ytitle},
        series: [{key: 'med', name: 'median over problems', color: T.series[0], ys: med, width: 2.5},
          {key: 'sel', name: `problem ${state.problem}`, color: T.ink1, ys: sel.ys, width: 2}],
        background: {lines: ls, color: T.series[0], alpha: 0.3, onClick: i => set({problem: i}),
          tip: (i, q) => ({title: `Problem ${i} · step ${xs[q]}`, note: 'Click to open this problem', rows: [
            {value: String(ls[i].ys[q]), label: lc(ytitle)}, {value: d.correct[i * N + q] ? 'solved' : 'not solved', label: 'at this step'}]})},
        tip: q => ({title: `Step s = ${xs[q]}`, rows: [{value: fmt(med[q]), label: 'median over problems', color: T.series[0]},
          {value: String(sel.ys[q]), label: `problem ${state.problem}`, color: T.ink1}]}),
      });
    }
    card.setTable(() => ({name: `sudoku_counts_${state.decoder}`, columns: ['problem', 'step', 'wrong cells', 'violations', 'correct'],
      rows: range(0, P - 1).flatMap(i => xs.map((s, k) => [i, s, lines.wrong_cells ? lines.wrong_cells[i].ys[k] : null,
        lines.violations ? lines.violations[i].ys[k] : null, d.correct[i * N + k]]))}));
  }

  // ---------------------------------------------------------------- compare
  function cmpX(c) {
    const N = c.S.N;
    return range(1, N).map(s => (state.xmode === 'progress' ? s / N : s));
  }
  function cmpAxis() {
    return state.xmode === 'progress' ? {title: 'Progress $s/N$', fmt: v => pct(v, 0), min: 0, max: 1, name: 'progress'} : {title: 'Step $s$', ticks: 'int', name: 'step'};
  }
  function renderCmpAcc(card, {compare}) {
    const T = C.theme();
    if (!compare.length) { card.body.append(h('p', {class: 'skip'}, 'Pick experiments above.')); return; }
    const series = [], skipped = [];
    for (const c of compare) {
      const k = c.S.dec[state.decoder] ? state.decoder : c.S.decoderKeys[0];
      if (!k) { skipped.push(c); continue; }
      series.push({key: c.id, name: expShort(c.entry), color: T.series[c.slot], xs: cmpX(c), ys: Array.from(c.S.dec[k].acc)});
    }
    card.sub(`Per-step accuracy of the ${dsym(state.decoder)} decode for each selected experiment.`);
    if (series.length) {
      C.lineChart(card.body, {legend: series.map(s => ({label: s.name, color: s.color, kind: 'line'})), height: 240,
        x: cmpAxis(), y: {min: 0, max: 1, percent: true, title: 'Accuracy'}, series});
    }
    if (skipped.length) card.note(`Skipped (no correctness data): ${skipped.map(c => expShort(c.entry)).join('; ')}.`);
    card.setTable(() => ({name: 'compare_accuracy', columns: ['experiment', 'x', 'accuracy'], rows: series.flatMap(s => s.xs.map((x, k) => [s.name, x, s.ys[k]]))}));
  }
  function renderCmpMetric(card, {compare}, m) {
    const T = C.theme(), sp = mspec(m);
    if (!compare.length) { card.body.append(h('p', {class: 'skip'}, 'Pick experiments above.')); return; }
    const series = [], skipped = [], other = [];
    for (const c of compare) {
      const M = c.S.metrics[m];
      if (!M) { skipped.push(c); continue; }
      // Regions differ by task (GSM8K: content, tail; Sudoku: blank, clue cells). An experiment
      // without the chosen one uses its own default region.
      const R = regionsOf(c.S, m), reg = R[state.region] ? state.region : regionsOfExp(c.entry).find(r => R[r]);
      if (!reg) { skipped.push(c); continue; }
      if (reg !== state.region) other.push(`${expShort(c.entry)}: ${REGION[reg] ? REGION[reg].short : reg}`);
      series.push({key: c.id, name: expShort(c.entry), color: T.series[c.slot], xs: cmpX(c), ys: Array.from(R[reg].mean)});
    }
    card.sub(`Mean of ${msym(m)} over the ${plainRegion()} of all problems, per step.`);
    if (series.length) {
      C.lineChart(card.body, {legend: series.map(s => ({label: s.name, color: s.color, kind: 'line'})), height: 220, x: cmpAxis(),
        y: sp.scale === 'log' ? {type: 'log', zeroLane: true, title: `Mean ${msym(m)}${munit(m)}`} : {title: `Mean ${msym(m)}${munit(m)}`, min: sp.range ? sp.range[0] : null, max: sp.range ? sp.range[1] : null},
        series});
    } else card.body.append(h('p', {class: 'skip'}, `None of the selected experiments has ${lc(sp.label)} data.`));
    const notes = [];
    if (other.length) notes.push(`Without ${plainRegion()}, these use their own default slots: ${other.join('; ')}.`);
    if (skipped.length && series.length) notes.push(`Skipped (no ${lc(sp.label)} data): ${skipped.map(c => expShort(c.entry)).join('; ')}.`);
    if (notes.length) card.note(notes.join(' '));
    card.setTable(() => ({name: `compare_${m}`, columns: ['experiment', 'x', 'mean'], rows: series.flatMap(s => s.xs.map((x, k) => [s.name, x, s.ys[k]]))}));
  }

  // ======================================================================= 6. start-up
  function showStatus(nodes, error) {
    const st = document.getElementById('status');
    st.className = 'status' + (error ? ' error' : '');
    st.replaceChildren(...nodes);
  }
  async function start() {
    try {
      await loadScript('data/index.js');
    } catch (e) { /* handled below */ }
    if (!RAW.index || !RAW.index.experiments || !RAW.index.experiments.length) {
      showStatus([h('p', null, 'No data yet. Build it from raw_data/ (run from the repo root), then reload this page:'),
        h('pre', null, 'experiments_pablo/.venv/bin/python experiments_pablo/scripts/build_dashboard.py')], true);
      return;
    }
    if (!('DecompressionStream' in window)) {
      showStatus([h('p', null, 'This browser cannot read the data (no DecompressionStream). Use a current Chrome, Firefox, Edge or Safari.')], true);
      return;
    }
    Object.assign(REGION, RAW.index.regions_spec || {});
    Object.assign(state, readHash());
    if (!entry()) state.exp = RAW.index.experiments[0].id;
    if (!state.compare || !Object.keys(state.compare).length) state.compare = {[state.exp]: 0};
    normalize();
    CATALOG = buildCatalog();
    const saved = store.get('plots', {});
    for (const p of CATALOG) enabled[p.id] = Object.prototype.hasOwnProperty.call(saved, p.id) ? !!saved[p.id] : p.default;
    buildSkeleton();
    applyTheme(currentTheme());
    writeHash();
    syncControls(null);
    update('all');
    window.addEventListener('hashchange', () => set(readHash()));
    if (window.matchMedia) {
      window.matchMedia('(prefers-color-scheme: dark)').addEventListener('change', () => {
        if (currentTheme() === 'auto') { C.resetTheme(); buildCompareControls(); update('all'); }
      });
    }
    let lastW = els.main.clientWidth, timer = null;
    new ResizeObserver(() => {
      const w = els.main.clientWidth;
      if (Math.abs(w - lastW) < 24) return;
      lastW = w;
      clearTimeout(timer);
      timer = setTimeout(() => update('all'), 150);
    }).observe(els.main);
  }
  start();
})();
