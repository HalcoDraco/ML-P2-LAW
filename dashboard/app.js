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
  // Base64 zlib data that inflates to `bytes` bytes, as an ArrayBuffer. No Blob and no Response:
  // reading a Blob holds a file descriptor of the renderer (a Mojo data pipe) until it is done,
  // and the arrays of a file are inflated all at once. That way a 2048-step Maze summary (818
  // arrays) needed about 1000 descriptors at its peak, past Chrome's default limit of 1024 per
  // renderer on Linux, and every plot failed with "Failed to fetch" (2026-11-24).
  async function inflate(b64, bytes) {
    const bin = atob(b64);
    const u8 = new Uint8Array(bin.length);
    for (let i = 0; i < bin.length; i++) u8[i] = bin.charCodeAt(i);
    const ds = new DecompressionStream('deflate');
    const writer = ds.writable.getWriter();
    writer.write(u8).catch(() => {});  // corrupt data errors the reader below too
    writer.close().catch(() => {});
    const reader = ds.readable.getReader();
    const out = new Uint8Array(bytes);
    let n = 0;
    for (;;) {
      const {done, value} = await reader.read();
      if (done) break;
      if (n + value.length > bytes) throw new Error(`an array inflates to more than its ${bytes} bytes`);
      out.set(value, n);
      n += value.length;
    }
    if (n !== bytes) throw new Error(`an array inflates to ${n} bytes, not ${bytes}`);
    return out.buffer;
  }
  const CTORS = {f32: Float32Array, u8: Uint8Array, i8: Int8Array, u16: Uint16Array, i16: Int16Array, u32: Uint32Array, i32: Int32Array};
  async function decodeTree(x) {
    if (!x || typeof x !== 'object' || Array.isArray(x)) return x;
    if (x.$a) {
      const T = CTORS[x.$a];
      const a = new T(await inflate(x.z, x.s.reduce((p, d) => p * d, 1) * T.BYTES_PER_ELEMENT));
      a.shape = x.s;
      return a;
    }
    const out = {};
    await Promise.all(Object.keys(x).map(async k => { out[k] = await decodeTree(x[k]); }));
    return out;
  }
  // The decoded tree of a data file, or an error that names the file.
  async function decodeFile(raw, file) {
    try { return await decodeTree(raw); } catch (err) { throw new Error(`could not decode ${file}: ${err.message}`); }
  }
  const summaries = new Map();
  function getSummary(id) {
    if (!summaries.has(id)) {
      const p = (async () => {
        const file = `data/${id}/summary.js`;
        if (!RAW.summary[id]) await loadScript(file);
        const raw = RAW.summary[id];
        if (!raw) throw new Error(`${file} registered no data`);
        delete RAW.summary[id];
        return prepSummary(await decodeFile(raw, file));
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
      const file = `data/${id}/p${i}.js`;
      if (!(RAW.problem[id] && RAW.problem[id][i])) await loadScript(file);
      const raw = RAW.problem[id] && RAW.problem[id][i];
      if (!raw) throw new Error(`${file} registered no data`);
      delete RAW.problem[id][i];
      return prepProblem(await decodeFile(raw, file));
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
    S.N = S.dims.S;                 // rows of every per-step array
    S.J = S.dims.J;
    // Row r is step r + s0: s0 = 0 when the recording has step 0 (the first pass's input,
    // recorded like a step), else 1. S.last is the last step, N passes.
    S.s0 = S.dims.s0 != null ? S.dims.s0 : 1;
    S.last = S.s0 + S.N - 1;
    S.steps = range(S.s0, S.last);
    S.dec = {};
    for (const k of Object.keys(S.decoders || {})) {
      const d = S.decoders[k], c = d.correct, N = S.N, P = S.P;
      const first = new Int32Array(P), stable = new Int32Array(P), flips = new Int32Array(P);
      // Step numbers, -1 when there is none. Changes count between predictions (steps >= 1).
      for (let i = 0; i < P; i++) {
        let f = -1, fl = 0;
        for (let s = 0; s < N; s++) {
          const v = c[i * N + s];
          if (v && f < 0) f = s + S.s0;
          if (s + S.s0 >= 2 && v !== c[i * N + s - 1]) fl++;
        }
        let sb = -1;  // first step from which every later decode is correct
        if (c[i * N + N - 1]) { let r = N - 1; while (r > 0 && c[i * N + r - 1]) r--; sb = r + S.s0; }
        first[i] = f;
        stable[i] = sb;
        flips[i] = fl;
      }
      const acc = new Float64Array(N), oracle = new Float64Array(N), accExact = d.exact ? new Float64Array(N) : null;
      for (let s = 0; s < N; s++) {
        let a = 0, o = 0, x = 0;
        for (let i = 0; i < P; i++) { a += c[i * N + s]; if (first[i] >= 0 && first[i] <= s + S.s0) o++; if (accExact) x += d.exact[i * N + s]; }
        acc[s] = a / P;
        oracle[s] = o / P;
        if (accExact) accExact[s] = x / P;
      }
      // Settling pass s*_i (1..N): the first pass from which the correctness no longer changes.
      const settle = window.LawStop.settlePass(c, P, N, S.s0, S.last);
      S.dec[k] = {key: k, correct: c, status: d.status, answers: d.answers, first, stable, flips, settle, acc, oracle,
        wrong_cells: d.wrong_cells || null, violations: d.violations || null, exact: d.exact || null, accExact};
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
  // (index.regions_spec, e.g. Sudoku's blank and clue cells, Maze's open and path cells), and
  // each experiment lists its own. `one` is the singular.
  const REGION = {
    content: {label: 'Generated content (the program)', short: 'content slots', one: 'content slot', desc: 'the generated slots before the first EOS of the final decode, i.e. the program'},
    tail: {label: 'Tail (EOS, [PAD])', short: 'tail slots', one: 'tail slot', desc: 'the final EOS and the [PAD] slots after it'},
    all: {label: 'All generated slots', short: 'generated slots', one: 'generated slot', desc: 'every generated slot'},
    seq: {label: 'Whole sequence (prompt + generated)', short: 'generated slots', one: 'generated slot',
      desc: 'the problem views show the prompt (fixed, clean at every step: no per-step data) before every generated slot; plots over all problems use every generated slot'},
  };
  const DEFAULT_REGIONS = ['content', 'tail', 'all'];
  // The slot options of an experiment: its regions, plus the whole sequence when its problem
  // files carry the prompt (BUILD_VERSION 6).
  const regionsOfExp = e => {
    const base = e && e.regions && e.regions.length ? e.regions : DEFAULT_REGIONS;
    return e && e.has && e.has.prompt ? [...base, 'seq'] : base;
  };
  // The region whose data the plots read: the whole sequence only adds the prompt, which has no
  // per-step data, so it reads every generated slot.
  const dataRegion = () => (state.region === 'seq' ? 'all' : state.region);
  const wholeSeq = Pd => state.region === 'seq' && !!(Pd && Pd.prompt);
  const AGG = {mean: 'Mean', max: 'Maximum', min: 'Minimum'};
  // Settle detection (dashboard/stopping.js holds the math). The schedules of the threshold, the
  // state keys that define a rule (a change resets the chosen threshold), and the relaxations b
  // that the "relaxing threshold" plot scans, as scripts/stopping_rules.py B_GRID plus 0.
  const STOP_SCHED = {const: 'constant', lin: 'relaxing linearly in $s$', log: 'relaxing linearly in $\\log s$'};
  const STOP_RULE_KEYS = ['exp', 'decoder', 'region', 'stopSig', 'stopAgg', 'stopSched', 'stopB'];
  const STOP_B = [-2, -1, -0.5, 0, 0.5, 1, 1.5, 2, 3, 4, 6, 8, 12, 16];
  // The signals a rule can watch: every metric with a settled direction, and the token changes.
  const stopSignalsOf = e => (e ? e.metrics.filter(m => mspec(m).settled) : []).concat(e && e.streams && e.streams.length ? ['change'] : []);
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
    const n = S.status_names[code], ui = taskUI(S);
    if (ui.grid) return n === 'ok' ? null : n === 'malformed' ? ui.malformed : n;
    return n === 'ok' ? 'program ran' : n === 'no_answer' ? 'no answer returned' : n.replace(/^error:/, '');
  }
  // Task-specific wording. GSM8K scores the answer of a program; the grid tasks (Sudoku, Maze)
  // score the whole grid, and their answer plots show a per-step count instead of an answer:
  // `count`, shown while the grid is not correct. For Maze that is the violations, not the cells
  // that differ from the labelled solution: another shortest path is correct but differs.
  const TASK_UI = {
    gsm8k: {grid: false},
    sudoku: {grid: true, cells: 81, count: 'wrong_cells', countName: 'wrong cells', against: 'the solution',
      violations: 'constraint violations', malformed: 'malformed: a cell without a digit, or a misplaced row separator',
      noun: 'puzzle', view: 'grid'},
    maze: {grid: true, cells: 400, count: 'violations', countName: 'violations', against: 'the labelled solution',
      violations: 'violations (checkable without the label)', malformed: 'malformed: a cell holding the reserved token',
      noun: 'maze', view: 'maze'},
  };
  const taskUI = S => TASK_UI[S.task] || TASK_UI.gsm8k;
  const isGrid = S => !!taskUI(S).grid;
  const taskInfo = S => Object.assign({scoring: "scored with the lab's sandbox", paper_scope: 'the full test set', dataset: 'dataset'}, S.task_info || {});
  const GRID_STATE = {wrong: 'not solved', error: 'malformed grid', incorrect: 'not solved'};
  const stateLabel = (S, k) => (isGrid(S) && GRID_STATE[k]) || STATES[k].label;
  // What a cell of the answer plots shows: the program's value, or the task's count.
  function answerLabel(S, d, i, s) {
    const k = i * S.N + s, c = isGrid(S) ? d[taskUI(S).count] : null;
    if (c) return d.correct[k] ? null : String(c[k]);
    return d.answers ? d.answers[i][s] : null;
  }
  // Tooltip rows for the decode of problem i at step index s (0-based).
  function answerRows(S, d, i, s) {
    const k = i * S.N + s, stx = statusText(S, d, i, s), ui = taskUI(S);
    if (ui.grid) {
      const rows = {
        wrong_cells: d.wrong_cells ? {value: `${d.wrong_cells[k]} of ${ui.cells}`, label: `cells that differ from ${ui.against}`} : null,
        violations: d.violations ? {value: String(d.violations[k]), label: ui.violations} : null,
      };
      return [rows[ui.count], ...Object.keys(rows).filter(r => r !== ui.count).map(r => rows[r]),
        d.exact ? {value: d.exact[k] ? 'yes' : 'no', label: 'exact match with the labelled solution'} : null,
        stx ? {value: stx, label: ''} : null].filter(Boolean);
    }
    const ans = d.answers ? d.answers[i][s] : null;
    return [{value: ans == null ? '–' : ans, label: `answer (gold ${S.problems.gold[i] ?? '?'})`},
      stx ? {value: stx, label: 'sandbox'} : null].filter(Boolean);
  }
  // The final decode in a few words (tooltips of per-problem lines).
  function finalRow(S, d, i) {
    const k = i * S.N + S.N - 1, ui = taskUI(S), c = ui.grid ? d[ui.count] : null;
    if (ui.grid) return {value: d.correct[k] ? 'solved' : c ? `${c[k]} ${ui.countName}` : 'not solved', label: 'final decode'};
    return d.answers ? {value: `${d.answers[i][S.N - 1] ?? 'none'}`, label: `final answer (gold ${S.problems.gold[i] ?? '?'})`} : null;
  }
  // Sudoku slot j: cell (r, c) at slot 10 r + c, a row separator at 10 r + 9. Maze slot j:
  // cell (r, c) at slot side * r + c (grid.task is 'maze'; builds before 2026-11-17 are Sudoku).
  const cellOf = j => ({r: Math.floor(j / 10), c: j % 10, sep: j % 10 === 9});
  const MAZE_CELL = {0: 'reserved token', 1: 'wall', 2: 'open', 3: 'start', 4: 'goal', 5: 'path'};
  const isMaze = g => !!g && g.task === 'maze';
  function slotWhere(Pd, j) {
    const g = Pd.grid;
    if (!g) return `position ${Pd.prompt_len + j}`;
    if (isMaze(g)) {
      return `row ${Math.floor(j / g.side) + 1}, column ${j % g.side + 1}: ${MAZE_CELL[g.puzzle[j]] || '?'} in the maze` +
        (g.solution[j] === g.path_id ? ', on the labelled path' : '');
    }
    const x = cellOf(j);
    return x.sep ? `row separator after row ${x.r + 1}` : `row ${x.r + 1}, column ${x.c + 1}${g.kind[j] === 1 ? ', clue' : ''}`;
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
  // Time conditioning (--time): 'lab' is the lab's grid; entries built before 2026-11-23 are lab.
  const timeOf = e => (e && e.time) || 'lab';
  // The t schedule in words, for N = e.steps passes: 'lab', 'const<v>' or 'lab<M>-const<v>'.
  function timeText(e) {
    const spec = timeOf(e), N = e && e.steps;
    if (spec === 'lab') return `lab grid: t from 1 down to 1/${N}`;
    const m = /^(?:lab(\d+)-)?const([0-9.]+)$/.exec(spec);
    if (!m) return spec;
    if (!m[1]) return `t = ${m[2]} at every pass`;
    return `lab grid over passes 1–${m[1]} (t from 1 down to 1/${m[1]}, as a ${m[1]}-step run), then t = ${m[2]} for passes ${+m[1] + 1}–${N}`;
  }
  // Sort order of the schedules: the lab's grid, then the lab grid followed by a constant (by M), then constants.
  const timeKey = e => { const s = timeOf(e), m = /^lab(\d+)-/.exec(s);
    return s === 'lab' ? '' : m ? `1 ${m[1].padStart(6, '0')} ${s}` : `2 ${s}`; };
  const isLabSampler = e => updateOf(e) === 'law' && initOf(e) === 'tokens' && timeOf(e) === 'lab';
  const updateTag = e => (initOf(e) === 'tokens' ? '' : ` · ${initOf(e)} init`) + (updateOf(e) === 'law' ? '' : ` · ${updateOf(e)} update`)
    + (timeOf(e) === 'lab' ? '' : ` · time ${timeOf(e)}`);
  // An experiment in a list grouped by task (the experiment menu, the compare panel), whose
  // heading names the task; expLabel adds the task, for a name that stands alone.
  const expItem = e => `${e.model || '?'} @ ${e.checkpoint_step || '?'} · N=${e.steps} · T=${e.temperature}${updateTag(e)} · ${e.num_problems} problems · seed ${e.seed} · ${(e.started || '').slice(0, 16)}`;
  const expLabel = e => `${e.task_label} · ${expItem(e)}`;
  // Every list of experiments (the menu, the experiments table, the compare panel) is grouped
  // by task and ordered by model and checkpoint, then N, T, problems and seed, the lab's sampler
  // before its variants (so a variant sits right under the run it pairs with), then the oldest
  // first. The index stays newest first: without an experiment in the URL the page opens the
  // newest recording.
  const cmpText = (a, b) => String(a ?? '').localeCompare(String(b ?? ''), undefined, {numeric: true});
  const cmpNum = (a, b) => (Number.isFinite(a) ? a : Infinity) - (Number.isFinite(b) ? b : Infinity) || 0;
  const variantKey = (v, lab) => (v === lab ? '' : v);  // '' sorts first: the lab's sampler
  const expOrder = (a, b) => cmpText(a.task_label, b.task_label) || cmpText(a.model, b.model)
    || cmpText(a.checkpoint_step, b.checkpoint_step) || cmpNum(a.steps, b.steps) || cmpNum(a.temperature, b.temperature)
    || cmpNum(a.num_problems, b.num_problems) || cmpNum(a.seed, b.seed)
    || cmpText(variantKey(initOf(a), 'tokens'), variantKey(initOf(b), 'tokens'))
    || cmpText(variantKey(updateOf(a), 'law'), variantKey(updateOf(b), 'law'))
    || cmpText(timeKey(a), timeKey(b)) || cmpText(a.started, b.started);
  // The experiments by task, in that order: [{label, exps}].
  function expGroups() {
    const groups = new Map();
    for (const e of [...RAW.index.experiments].sort(expOrder)) {
      const key = e.task || e.task_label;
      if (!groups.has(key)) groups.set(key, {label: e.task_label || e.task || '?', exps: []});
      groups.get(key).exps.push(e);
    }
    return [...groups.values()];
  }
  // Step 0, the first pass's input, in a few words.
  const step0What = S => (initOf(S.meta) === 'tokens' ? 'the random tokens $z$, one-hot'
    : initOf(S.meta) === 'gauss' ? 'the random mixture $q_0 = \\mathrm{softmax}(\\varepsilon / T)$ of gauss init'
      : `the initial weights $q_0$ of ${initOf(S.meta)} init`);
  const expShort = e => `N=${e.steps}, T=${e.temperature}, ${initOf(e) === 'tokens' ? '' : initOf(e) + ' init, '}${updateOf(e) === 'law' ? '' : updateOf(e) + ' update, '}${timeOf(e) === 'lab' ? '' : 'time ' + timeOf(e) + ', '}${e.num_problems} problems, ${e.checkpoint_step || ''} (${(e.started || '').slice(5, 16)})`;

  // ======================================================================= 2. state
  const state = {
    exp: null, problem: 0, slot: null, step: null, region: 'content', agg: 'mean', decoder: 'sample',
    colorBy: 'settle', sort: 'index', xmode: 'step', compare: {},
    // Settle detection (§5, "stopping rules"): the signal (a metric with a settled direction, or
    // 'change'), its reduction over slots, the threshold schedule and its relaxation b, the chosen
    // threshold at pass 1 (null: the all-settled one, the fewest NFE with every problem stopped at or
    // after its settling pass) and the step axis.
    stopSig: 'entropy', stopAgg: 'worst', stopSched: 'const', stopB: 2, stopTau: null, stopX: 'log',
  };
  const HASH = {exp: 'exp', p: 'problem', slot: 'slot', step: 'step', region: 'region', agg: 'agg', dec: 'decoder',
    color: 'colorBy', sort: 'sort', x: 'xmode', cmp: 'compare',
    ssig: 'stopSig', sagg: 'stopAgg', ssch: 'stopSched', sb: 'stopB', stau: 'stopTau', sx: 'stopX'};
  const NUMERIC = new Set(['problem', 'slot', 'step']);
  const FLOAT = new Set(['stopB', 'stopTau']);
  function readHash() {
    const q = new URLSearchParams(location.hash.replace(/^#/, ''));
    const out = {};
    for (const [k, key] of Object.entries(HASH)) {
      if (!q.has(k)) continue;
      const v = q.get(k);
      if (NUMERIC.has(key)) { const n = parseInt(v, 10); out[key] = Number.isFinite(n) ? n : null; }
      else if (FLOAT.has(key)) { const n = parseFloat(v); out[key] = Number.isFinite(n) ? n : null; }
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
    if (state.step != null && !(state.step >= (e.first_step != null ? e.first_step : 1) && state.step <= e.steps)) state.step = null;
    if (state.slot != null && !(state.slot >= 0 && state.slot < e.slots)) state.slot = null;
    if (!e.decoders.includes(state.decoder)) state.decoder = e.decoders[0] || 'sample';
    if (!regionsOfExp(e).includes(state.region)) state.region = regionsOfExp(e)[0];
    if (!AGG[state.agg]) state.agg = 'mean';
    const sigs = stopSignalsOf(e);
    if (!sigs.includes(state.stopSig)) state.stopSig = sigs.includes('entropy') ? 'entropy' : (sigs[0] || 'entropy');
    if (!['worst', 'mean'].includes(state.stopAgg)) state.stopAgg = 'worst';
    if (!STOP_SCHED[state.stopSched]) state.stopSched = 'const';
    if (!(Number.isFinite(state.stopB) && Math.abs(state.stopB) <= 64)) state.stopB = 2;
    if (state.stopTau != null && !(Number.isFinite(state.stopTau) && state.stopTau >= 0)) state.stopTau = null;
    if (!['linear', 'log'].includes(state.stopX)) state.stopX = 'log';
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
    // A chosen threshold belongs to one rule: a new rule starts from its all-settled threshold.
    if (!('stopTau' in patch) && STOP_RULE_KEYS.some(k => JSON.stringify(state[k]) !== before[k])) state.stopTau = null;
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
  // The chosen step (a step number, the last one by default) and its row.
  const stepOf = S => (state.step == null ? S.last : Math.min(Math.max(S.s0, state.step), S.last));
  const rowOfStep = S => stepOf(S) - S.s0;
  // The slots of the chosen region in one problem, in order. Since BUILD_VERSION 4 every problem
  // file has, per decoder, a bit mask of each slot's regions (bit r = region S.regions[r]), for
  // any task. Older data: a contiguous range for GSM8K (content, tail, all), the blank or clue
  // cells of the puzzle for Sudoku.
  function regionSlots(S, Pd) {
    const G = Pd.G, out = [];
    if (state.region === 'seq' || state.region === 'all') {  // the prompt, if shown, comes on top
      for (let j = 0; j < G; j++) out.push(j);
      return out;
    }
    const mask = Pd.region_mask ? Pd.region_mask[streamKey(S)] : null, bit = (S.regions || []).indexOf(state.region);
    if (mask && bit >= 0) {
      for (let j = 0; j < G; j++) if ((mask[j] >> bit) & 1) out.push(j);
      return out;
    }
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

  // Slot types, marked by a thin strip on every token, cell or map column of a view that shows
  // more than one: the prompt (fixed: the sampler writes it back at every step), the generated
  // content (what the model has to produce), a generated copy of the prompt (Sudoku's clues and
  // row separators, Maze's walls, start and goal: the solution repeats the prompt there) and the
  // tail (GSM8K: the final EOS and the [PAD] after it, from the chosen decoder's final decode).
  const TYPES = ['prompt', 'content', 'copy', 'tail'];  // codes 0..3; colors C.theme().types
  function slotTypes(S, Pd) {
    const G = Pd.G, out = new Uint8Array(G).fill(1);
    if (Pd.grid) { for (let j = 0; j < G; j++) if (Pd.grid.kind[j] !== 2) out[j] = 2; return out; }
    const cl = Pd.content_len ? Pd.content_len[streamKey(S)] : G;
    for (let j = cl; j < G; j++) out[j] = 3;
    return out;
  }
  function typeLabel(Pd, code) {
    const g = Pd.grid, maze = g && isMaze(g);
    return [
      `prompt (fixed at every step): ${maze ? 'the maze' : g ? '[BOS] puzzle [BOS]' : '[BOS] question separator'}`,
      `generated content: ${maze ? 'open cells, path or not' : g ? 'blank cells' : 'the program'}`,
      `generated copy of the prompt: ${maze ? 'walls, start and goal' : 'clues and row separators'}`,
      'generated tail: the final EOS and [PAD]',
    ][code];
  }
  // The types among `slots` (plus the prompt, when shown); null when there is only one.
  function typesShown(S, Pd, slots, withPrompt) {
    const types = slotTypes(S, Pd), present = new Set(slots.map(j => types[j]));
    if (withPrompt) present.add(0);
    return present.size > 1 ? {types, present: [...present].sort()} : null;
  }
  function typeLegend(legendEl, Pd, ts) {
    if (ts) C.legend(legendEl, ts.present.map(c => ({label: typeLabel(Pd, c), swatch: h('span', {class: 'key strip', dataset: {type: TYPES[c]}})})));
  }
  // The prompt: token k at sequence position k, the same at every step.
  const promptTok = (Pd, k) => (Pd.prompt.bos.includes(k) ? '⟨bos⟩' : Pd.tok(Pd.prompt.tokens[k]));
  const promptTip = (Pd, k) => ({title: `Prompt, position ${k} · every step`,
    rows: [{value: `“${showTok(promptTok(Pd, k))}”`, label: 'token'}],
    note: 'The sampler writes the clean prompt back at every step: it is never random and never sampled, and has no per-step data.'});

  // ======================================================================= 3. plot catalog
  const GROUPS = [
    {id: 'overview', title: 'Overview',
      desc: 'How often the decode of $p_s$ is correct if sampling stops after step $s$, overall and per problem. Recordings with step 0 start there: $p_0$ is the input of the first pass (the random tokens, or the random mixture of gauss init), shown like a step.'},
    {id: 'top1', title: 'Decoded tokens: when slots settle',
      desc: String.raw`How often the decoded token $y^\ell_s$ of a slot changes between steps, and its settling step: the first step $s$ with $y^\ell_{s'} = y^\ell_N$ for every $s' \ge s$. The decoder in the bar above chooses $y_s$: a sample from $p_s$ ($\eta_{\mathrm{raw}}$, the default; each step is a fresh draw, so part of the changes is sampling noise) or the top-1 token $\arg\max_v p_s^\ell(v)$ ($\eta_{\max}$).`},
    {id: 'dist', title: 'Metric distributions per step',
      desc: 'For each metric, how its values over every problem and slot of the chosen region are spread at each step.'},
    {id: 'traj', title: 'Per-problem trajectories',
      desc: 'For each metric, one line per problem: its mean (or maximum, minimum: see the bar above) over the problem\'s slots at each step, split by whether the final decode is correct.'},
    {id: 'stop', title: 'Settle detection: a threshold on one signal',
      desc: String.raw`When has a problem settled, so that sampling can stop? Simulated on this recording, with nothing re-run: stopping does not change the trajectory before the stop. Problem $i$ settles at pass $s^\star_i$, the first pass from which the correctness of its decode (decoder in the bar) no longer changes: $a_i(s') = a_i(N)$ for every $s' \ge s^\star_i$. A rule watches one signal per problem, $x_i(s)$: a metric reduced over the problem's slots of the region chosen in the bar (its worst slot, or the mean), or the share of those slots whose decoded token changed since $s-1$. It stops problem $i$ after the first pass $\sigma_i \ge 1$ at which $x_i(s) \le \tau(s)$, for a metric whose low values mean a settled slot (entropy, JS, TV, top-1 surprisal, token changes), or $x_i(s) \ge \tau(s)$ for a high one (log-gap, margin, top-2 surprisal). A problem whose signal never crosses runs all $N$ passes. The stop is settled when $\sigma_i \ge s^\star_i$ and early otherwise, even when the decode at an early stop is scored like the full run's: a problem whose correctness alternates 0, 1, 0, 1, … has not settled at pass 1, although stopping there may keep the accuracy. The all-settled threshold is the one that stops every problem settled at the fewest mean NFE. The threshold is constant, or relaxes by $b$ decades from pass 1 to pass $N$: $\tau(s) = \tau(1)\cdot 10^{\pm b\,\varphi(s)}$ with $\varphi(s) = \frac{s-1}{N-1}$ or $\frac{\ln s}{\ln N}$ ($+$ for a low metric, $-$ for a high one, so $b > 0$ always makes stopping easier as sampling goes on). Thresholds are set per experiment and scored on the same problems they are chosen on (in-sample); scripts/stopping_rules.py cross-validates them, and experiments_pablo/learned_detection/old/settle_detection/ tests them on held-out problems. The regions that the bar takes from the final decode (GSM8K's program and tail, Maze's path cells) are taken here from the decode at pass $s$, so a rule only uses what is known at that pass.`},
    {id: 'problem', title: 'Problem explorer',
      desc: 'One problem in full: pick it in the bar above or click a problem in any plot. Its answer at each step, the decoded text (for Sudoku and Maze, the grid), and every metric per slot and step. Click a slot or token to inspect it.'},
    {id: 'compare', title: 'Compare experiments',
      desc: 'Curves of several experiments on one axis (pick up to eight below; each keeps its color while selected). Use progress $s/N$ to align runs with different numbers of steps.'},
  ];
  const needCorrect = c => (c.S.decoderKeys.length ? null : 'it has no per-step correctness (no correct_* arrays)');
  const needTop1 = c => (tokSum(c.S) ? null : 'it has no decoded tokens (sample_id, top1_id)');
  const needMetric = m => c => (c.S.metrics[m] ? null : `it has no ${lc(mspec(m).label)} data (${m})`);
  const needTokens = c => (tokSum(c.S) ? null : 'it has no decoded tokens (sample_id, top1_id)');
  const needStop = c => (!c.S.decoderKeys.length ? 'it has no per-step correctness (no correct_* arrays)'
    : !stopSignalsOf(entry(c.S.id)).length ? 'it has no signal with a settled direction' : null);
  const needCounts = c => (c.S.decoderKeys.some(k => c.S.dec[k].wrong_cells) ? null : 'it has no per-step wrong-cell counts (only Sudoku and Maze recordings have them)');

  function buildCatalog() {
    const M = Object.keys(RAW.index.metrics).sort((a, b) => (mspec(a).order || 100) - (mspec(b).order || 100));
    const L = [];
    const add = p => L.push(Object.assign({size: 'half', deps: ['exp'], markDeps: [], default: true, needs: null}, p));
    const mdef = m => mspec(m).default !== false;
    add({id: 'kpis', group: 'overview', title: 'Headline numbers', size: 'full', deps: ['exp', 'decoder', 'region'], render: renderKpis});
    add({id: 'accuracy', group: 'overview', title: 'Accuracy per step', deps: ['exp', 'decoder'], needs: needCorrect, render: renderAccuracy});
    add({id: 'raster', group: 'overview', title: 'Correctness per problem and step', deps: ['exp', 'decoder', 'region', 'sort'], markDeps: ['problem'], needs: needCorrect, render: renderRaster});
    add({id: 'counts', group: 'overview', title: 'Grid: wrong cells and violations per step', menu: 'Sudoku, Maze: wrong cells and violations', size: 'full', deps: ['exp', 'decoder', 'problem'], needs: needCounts, render: renderGridCounts});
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
    // Off by default (Pablo, 2026-11-24). The ids are new since that day (they were stop_*, with
    // the accuracy objective), so a choice remembered in a browser does not switch them on.
    const SD = ['exp', 'decoder', 'region', 'stopSig', 'stopAgg', 'stopSched', 'stopB', 'stopTau'];
    add({id: 'settle_kpis', group: 'stop', title: 'The chosen rule against the references', menu: 'Headline numbers', size: 'full', default: false, deps: SD, needs: needStop, render: renderStopKpis});
    add({id: 'settle_sweep', group: 'stop', title: 'Settled stops and NFE against the threshold', size: 'full', default: false, deps: SD, needs: needStop, render: renderStopSweep});
    add({id: 'settle_trade', group: 'stop', title: 'Settled stops against mean NFE, for every signal', menu: 'Settled stops against NFE', default: false, deps: SD, needs: needStop, render: renderStopTrade});
    add({id: 'settle_time', group: 'stop', title: 'Does a relaxing threshold help? NFE with every problem settled, against $b$', menu: 'Relaxing threshold: NFE against b', default: false, deps: SD, needs: needStop, render: renderStopTime});
    add({id: 'settle_traj', group: 'stop', title: 'The signal per problem, with the threshold, the settling passes and the stops', menu: 'Signal per problem with the stops', size: 'full', default: false,
      deps: [...SD, 'problem', 'stopX'], needs: needStop, render: renderStopTraj});
    add({id: 'pcard', group: 'problem', title: 'Problem', size: 'full', deps: ['exp', 'problem', 'decoder', 'region'], detail: true, render: renderPcard});
    add({id: 'answers', group: 'problem', title: 'Answer at each step', size: 'full', deps: ['exp', 'problem'], markDeps: ['step'], needs: needCorrect, render: renderAnswers});
    add({id: 'text', group: 'problem', title: 'Decoded text at step $s$', menu: 'Decoded text (Sudoku, Maze: grid)', size: 'full', deps: ['exp', 'problem', 'decoder', 'region', 'colorBy'],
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
      h('label', {class: 'ctl', title: 'Which slots the experiment-level plots aggregate, and which slots the problem plots show. Whole sequence: the problem plots also show the prompt, which is the same at every step; a strip marks each slot type (prompt, generated content, generated copy of the prompt, tail) wherever a plot mixes several.'}, 'Slots', els.region),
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
    for (const [g, group] of expGroups().entries()) for (const [k, e] of group.exps.entries()) {
      const tr = h('tr', {class: g > 0 && k === 0 ? 'clickable group-start' : 'clickable', tabindex: 0, dataset: {id: e.id}},
        h('td', null, e.task_label),
        h('td', null, h('span', {class: 'ell', title: e.setting || ''}, e.model || '–')),
        h('td', null, h('span', {class: 'ell', title: e.checkpoint || ''}, e.checkpoint_step || '–')),
        h('td', {class: 'num'}, e.steps), h('td', {class: 'num'}, e.temperature), h('td', null, initOf(e)), h('td', null, updateOf(e)), h('td', null, h('span', {title: `record_trajectories.py --time ${timeOf(e)}`}, timeText(e))), h('td', {class: 'num'}, e.num_problems),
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
    const head = ['Task', 'Model', 'Checkpoint', 'Steps N', 'T', 'Init', 'Update', 't schedule', 'Problems', 'Slots', 'Seed', 'Final accuracy', 'Paper', 'Recorded', 'Data'];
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
      if (g.id === 'stop') { els.stopBox = h('div', {class: 'group-controls'}); section.append(els.stopBox); }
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
  // A card switched on is drawn now: a hidden card is skipped by update(), so it was never drawn,
  // or drawn for an older state. Its hidden state is read before syncPanel() shows it (until
  // 2026-11-24 it was read after, so a card switched on stayed empty or stale).
  function afterToggle(ids) {
    store.set('plots', enabled);
    const wasHidden = new Set(ids.filter(id => cards.has(id) && cards.get(id).el.hidden));
    syncPanel();
    for (const id of ids) {
      const card = cards.get(id);
      if (card && enabled[id] && wasHidden.has(id)) renderCard(card);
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
      els.exp.replaceChildren(...expGroups().map(g => h('optgroup', {label: `${g.label} · ${g.exps.length} recording${g.exps.length === 1 ? '' : 's'}`},
        g.exps.map(x => h('option', {value: x.id}, expItem(x))))));
    }
    els.exp.value = state.exp;
    els.exp.title = expLabel(e);  // the closed menu shows the run without its task heading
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
    if (all || ['exp', 'decoder', 'region', ...STOP_RULE_KEYS, 'stopTau'].some(k => changed.has(k))) buildStopControls();
  }
  async function labelProblems() {
    const id = state.exp;
    let S;
    try { S = await getSummary(id); } catch (e) { return; }
    if (id !== state.exp) return;
    const d = S.dec[state.decoder], ui = taskUI(S);
    [...els.problem.options].forEach((o, i) => {
      const st = d ? STATES[cellState(S, d, i, S.N - 1)].glyph + ' ' : '';
      const gold = S.problems.gold[i], fin = d ? answerLabel(S, d, i, S.N - 1) : null;
      o.textContent = `#${i} ${st}${ui.grid ? (fin != null ? `· ${fin} ${ui.countName}` : '') : gold != null ? '· gold ' + gold : ''}`;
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
    row('Sampling', `N = ${S.last} steps, T = ${m.temperature}, seed ${m.seed}, batch ${m.batch_size}, final decoder ${m.decoder_final}`);
    const q = m.init_stats;
    row('Initial state', `${m.init || 'tokens'}: ${m.init_formula || "c_N = E(z), z random tokens uniform over the vocabulary: the lab's prior"}${q ? ` · weights q: entropy ${q.entropy_nats_mean} nats (about ${q.effective_tokens_mean} tokens), top weight ${q.top_weight_mean} on average` : ''}`);
    row('State update', `${m.state_update || 'law'}: ${m.state_update_formula || "c_s = p_hat E, the lab's LAW sampler"}`);
    row('Time conditioning', `${m.time || 'lab'}, ${timeText(e)}: ${m.time_formula || "t_k = linspace(1, 1e-5, N + 1)[k]: the lab's grid, t = 1 at the first pass and about 1/N at the last"}`);
    const z = m.step0, za = m.step0_added;
    row('Step 0', S.s0 === 0 && z ? `the input c_N of the first pass, shown as step s = 0 with p_0 = q_0, ${z.q0}; sampled decode: ${z.sample_decode}` +
      (za ? `. Added on ${za.date.slice(0, 16)} by scripts/add_step0.py, from a rerun that reproduced this recording` : '')
      : 'not recorded: the plots start at step 1 (scripts/add_step0.py adds it)');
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
    for (const g of expGroups()) for (const [k, e] of g.exps.entries()) {
      if (k === 0) list.append(h('div', {class: 'cmp-group'}, g.label));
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
      list.append(h('label', {class: 'chk'}, cb, key, h('span', null, expItem(e))));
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
  const stepTicks = S => C.intTicks(S.s0, S.last).map(s => ({c: s - S.s0 + 0.5, label: String(s)}));
  const slotTicks = (j0, j1) => C.intTicks(j0, Math.max(j0, j1 - 1)).map(j => ({c: j - j0 + 0.5, label: String(j)}));
  // The time t that pass s was conditioned on (metrics.npz t holds passes 1..N); null for step 0, the input.
  const tOfStep = (S, s) => (S.t && s >= 1 && s <= S.t.length ? S.t[s - 1] : null);
  // Where a --time lab<M>-const<v> run leaves the lab's grid: between passes M and M + 1.
  const timeMarks = S => {
    const m = S.meta || {}, M = m.time_lab_passes;
    return m.time_value != null && M > 0 && M < S.last ? [{x: M + 0.5, label: `t = ${m.time_value} from s = ${M + 1}`}] : [];
  };
  const xSteps = S => ({title: 'Step $s$', ticks: 'int', min: S.s0, max: S.last, marks: timeMarks(S)});
  const plainRegion = () => REGION[dataRegion()].short;
  const plainOne = () => REGION[dataRegion()].one || plainRegion().replace(/s$/, '');

  // ---------------------------------------------------------------- overview
  function renderKpis(card, {S, entry: e}) {
    card.sub(`${e.task_label} · ${e.model} @ ${e.checkpoint_step} · $N = ${S.last}$ steps${S.s0 === 0 ? ' (and step 0, the input)' : ''} · $T = ${S.meta.temperature}$${updateTag(e)} · ${S.P} problems · seed ${S.meta.seed}`);
    const tiles = h('div', {class: 'tiles'});
    const add = (label, value, sub) => tiles.append(h('div', {class: 'tile'}, rich(h('div', {class: 'tile-label'}), label),
      h('div', {class: 'tile-value'}, value), rich(h('div', {class: 'tile-sub'}), sub)));
    const d = S.dec[state.decoder], N = S.N, P = S.P;
    if (d) {
      let fin = 0, ever = 0, osc = 0;
      const stable = [];
      for (let i = 0; i < P; i++) {
        fin += d.correct[i * N + N - 1];
        if (d.first[i] >= 0) ever++;
        if (d.flips[i] >= 2) osc++;
        if (d.stable[i] >= 0) stable.push(d.stable[i]);
      }
      add('Final accuracy', pct(fin / P), `${fin} of ${P} problems, final ${dsym(state.decoder)} decode.` +
        (S.paper_accuracy != null ? ` Paper${isLabSampler(e) ? '' : " (the lab's LAW sampler)"}: ${S.paper_accuracy}% on ${taskInfo(S).paper_scope}.` : ''));
      add('Correct at some step', pct(ever / P), `${ever} of ${P}: what an oracle that stops at the right step would score`);
      if (stable.length) add('Correct from step (median)', `s = ${median(stable)}`, `the first step from which every decode is correct, over the ${stable.length} problems that end correct (range ${minOf(stable)}–${maxOf(stable)})`);
      add('Problems that oscillate', String(osc), `correctness changes more than once over steps 1–${S.last}`);
    }
    if (tokSum(S)) {
      const last = Array.from(tokSum(S)[dataRegion()].last_settle).filter(v => v >= 0);
      if (last.length) add('Tokens final from step (median)', `s = ${median(last)}`, `per problem, the step after which no ${plainOne()} changes its ${dsym(streamKey(S))} token (range ${minOf(last)}–${maxOf(last)})`);
    }
    card.body.append(tiles);
  }

  function renderAccuracy(card, {S, entry: e}) {
    const T = C.theme(), N = S.N, P = S.P, xs = S.steps;
    const d = S.dec[state.decoder];
    card.sub(`Share of the ${P} problems whose decode of $p_s$ is correct if sampling stops after step $s$ (${taskInfo(S).scoring}).` +
      (S.s0 === 0 ? ` Step 0 is the input of the first pass (${step0What(S)}), decoded and scored the same way.` : '') +
      (d.accExact ? ` The thin line counts only decodes identical to the labelled solution, the exact match that prior work reports (it misses other shortest paths).` : '') +
      ` Click a step to show its ${isGrid(S) ? 'grid' : 'text'} in the problem explorer.`);
    // Lines often coincide (no oscillation). Lower layers are drawn wider, so a coinciding
    // line shows as a stripe inside the one below it instead of hiding it.
    const series = S.decoderKeys.map((k, n) => ({key: k, name: `${dplain(k)} decode`, short: dplain(k), color: T.series[Math.min(n, 1)],
      ys: Array.from(S.dec[k].acc), width: n === 0 ? 3.5 : 1.5}));
    if (d.accExact) series.push({key: 'exact', name: `${dplain(state.decoder)} exact match`, short: 'exact match', color: T.series[6], ys: Array.from(d.accExact), width: 1.5});
    series.unshift({key: 'oracle', name: `${dplain(state.decoder)} correct at some step ≤ s`, short: 'ever correct', color: T.series[2],
      ys: Array.from(d.oracle), width: 6, opacity: 0.45});
    const lg = series.slice(1).concat(series[0]).map(s => ({label: s.key === 'oracle' ? `${dsym(state.decoder)} correct at some step $\\le s$`
      : s.key === 'exact' ? `${dsym(state.decoder)} exact match with the labelled solution` : `${dsym(s.key)} decode`, rich: true, color: s.color, kind: 'line'}));
    const hl = [];
    if (S.paper_accuracy != null) {
      lg.push({label: `paper${isLabSampler(e) ? '' : ", the lab's LAW sampler"}, ${taskInfo(S).paper_scope} (${S.paper_accuracy}%)`, color: T.ink2, kind: 'thin'});
      hl.push({y: S.paper_accuracy / 100, label: `paper ${S.paper_accuracy}%`});
    }
    C.lineChart(card.body, {
      legend: lg, xs, height: 230, x: xSteps(S), y: {min: 0, max: 1, percent: true, title: 'Accuracy'},
      series, directLabels: true, hlines: hl,
      tip: i => ({title: `Step s = ${xs[i]}${tOfStep(S, xs[i]) != null ? `, t = ${fmt(tOfStep(S, xs[i]), 4)}` : xs[i] === 0 ? ' (the input)' : ''}`,
        rows: series.map(s => ({value: pct(s.ys[i]), label: `${s.name} (${Math.round(s.ys[i] * P)}/${P})`, color: s.color}))}),
      onClickX: s => set({step: s}),
    });
    const cols = series.slice(1).concat(series[0]);
    card.setTable(() => ({name: 'accuracy_per_step', columns: ['step', 't', ...cols.map(s => s.name)],
      rows: xs.map((s, i) => [s, tOfStep(S, s), ...cols.map(x => x.ys[i])])}));
  }

  function renderRaster(card, {S}) {
    const T = C.theme(), N = S.N, P = S.P, d = S.dec[state.decoder];
    const last = tokSum(S) ? tokSum(S)[dataRegion()].last_settle : null;
    card.sub(`One row per problem, one column per step, for the ${dsym(state.decoder)} decode.${last ? ` The black bar marks the step from which every one of the problem's ${plainRegion()} has its final ${dsym(streamKey(S))} token.` : ''} Click a row to open that problem below.`);
    const order = range(0, P - 1);
    const orInf = v => (v >= 0 ? v : 1e9);
    if (state.sort === 'first') order.sort((a, b) => orInf(d.stable[a]) - orInf(d.stable[b]) || orInf(d.first[a]) - orInf(d.first[b]) || a - b);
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
      x: {ticks: stepTicks(S), title: 'Step $s$'},
      y: {ticks: order.map((i, r) => ({c: r + 0.5, label: '#' + i})).filter((t, r) => r % every === 0), title: 'Problem'},
      tip: (ix, iy) => {
        const i = order[iy], s = ix + S.s0, k = st(ix, iy);
        return {title: `Problem ${i} · step ${s}`, note: 'Click to open this problem', rows: [
          {value: stateLabel(S, cellState(S, d, i, ix)), label: '', color: k.fill(T), kind: 'rect'},
          ...answerRows(S, d, i, ix),
          last && last[i] >= 0 ? {value: `s = ${last[i]}`, label: `${dplain(streamKey(S))} tokens of the ${plainRegion()} final from`} : null,
        ].filter(Boolean)};
      },
      onClick: (ix, iy) => set({problem: order[iy]}),
      overlay: (g, geom) => {
        if (!last || geom.rh < 3) return;
        for (let r = 0; r < P; r++) {
          const s = last[order[r]];
          if (s >= 0) C.svg('rect', {x: geom.colX(s - S.s0), y: geom.rowY(r), width: 2.5, height: Math.max(1, geom.rh - (geom.rh >= 6 ? 1 : 0)), class: 'settle-mark'}, g);
        }
      },
    });
    card.marks = () => hm.setMarks({rows: [pos[state.problem]]});
    card.marks();
    const ansCols = d.wrong_cells ? ['final wrong cells', 'final violations'] : ['gold', 'final answer'];
    const ansVals = i => (d.wrong_cells ? [d.wrong_cells[i * N + N - 1], d.violations ? d.violations[i * N + N - 1] : null] : [S.problems.gold[i], d.answers ? d.answers[i][N - 1] : null]);
    card.setTable(() => ({name: 'correctness_' + state.decoder, columns: ['problem', ...ansCols, 'first correct step', 'correct from step', 'changes', 'tokens final from step', ...S.steps.map(s => 's' + s)],
      rows: range(0, P - 1).map(i => [i, ...ansVals(i), d.first[i] >= 0 ? d.first[i] : null, d.stable[i] >= 0 ? d.stable[i] : null, d.flips[i],
        last && last[i] >= 0 ? last[i] : null, ...S.steps.map(s => STATES[cellState(S, d, i, s - S.s0)].glyph)])}));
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
      xs, height: 220, x: xSteps(S), y: Object.assign({min: 0, percent: true, title: '% of slots'}, opts.y || {}),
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
    spaghetti(card, S, tokSum(S)[dataRegion()], {pp: 'pp_change', pooled: 'change'}, {what: `of its ${plainRegion()} changed`});
  }
  function renderSettled(card, {S}) {
    card.sub(`Share of ${plainRegion()} whose settling step is at most $s$, i.e. whose ${dsym(streamKey(S))} token is already the final one and stays so. Thick line: all problems pooled; thin lines: one problem each.`);
    spaghetti(card, S, tokSum(S)[dataRegion()], {pp: 'pp_settled', pooled: 'settled'}, {what: `of its ${plainRegion()} settled`, y: {max: 1}});
  }
  function renderSettleHist(card, {S}) {
    const T = C.theme(), N = S.N, R = tokSum(S)[dataRegion()], ys = Array.from(R.settle_hist);
    const total = ys.reduce((a, b) => a + b, 0);
    card.sub(`Number of ${plainRegion()} (all ${S.P} problems) per settling step. A slot settles at step ${S.s0} if its ${dsym(streamKey(S))} token never changes${S.s0 === 0 ? ', i.e. the input already holds its final token' : ''}.`);
    C.barChart(card.body, {
      xs: S.steps, ys, height: 200, color: T.series[0], x: {title: 'Settling step $s$'}, y: {title: 'Slots'},
      tip: i => ({title: `Settling step ${S.steps[i]}`, rows: [{value: String(ys[i]), label: `slots (${pct(ys[i] / (total || 1))} of ${total})`, color: T.series[0], kind: 'rect'}]}),
    });
    card.setTable(() => ({name: `settling_steps_${streamKey(S)}`, columns: ['settling step', 'slots', 'share'], rows: S.steps.map((s, i) => [s, ys[i], ys[i] / (total || 1)])}));
  }

  // ---------------------------------------------------------------- distributions
  function renderDist(card, {S}, m) {
    const T = C.theme(), N = S.N, M = S.metrics[m], R = regionsOf(S, m)[dataRegion()];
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
      x: {ticks: stepTicks(S), title: 'Step $s$'},
      y: {ticks: yt, title: `${msym(m)}${munit(m)}`},
      tip: (ix, iy) => {
        const v = frac[ix * ny + iy], n = R.n[ix];
        let bin;
        if (log && iy === B) bin = 'exactly 0';
        else {
          const b = B - 1 - iy;
          bin = log ? `in [${fmt(10 ** E[b])}, ${fmt(10 ** E[b + 1])})` : `in [${fmt(E[b])}, ${fmt(E[b + 1])})`;
        }
        if (!n) return {title: `Step ${ix + S.s0}`, rows: [{value: '–', label: `${sp.label} is undefined at this step`}]};
        return {title: `Step ${ix + S.s0}`, rows: [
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
    card.setTable(() => ({name: `${m}_per_step_${dataRegion()}`, columns: ['step', 'slots', 'mean', 'q05', 'q25', 'median', 'q75', 'q95', 'share exactly 0'],
      rows: S.steps.map((s, k) => [s, R.n[k], R.mean[k], R.q05[k], R.q25[k], R.q50[k], R.q75[k], R.q95[k], R.zero[k]])}));
  }

  // ---------------------------------------------------------------- per-problem trajectories
  function renderTraj(card, {S}, m) {
    const T = C.theme(), N = S.N, P = S.P, M = S.metrics[m], R = regionsOf(S, m)[dataRegion()], A = R['pp_' + state.agg];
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
      const markers = d && k === 0 ? pn.members.filter(l => d.stable[l.key] >= 0).map(l => ({x: d.stable[l.key], y: l.ys[d.stable[l.key] - S.s0], color: T.ink2, r: 3.5})) : [];
      C.lineChart(cell, {
        xs, height: 230, x: xSteps(S), y: Object.assign({title: `${AGG[state.agg]} of ${msym(m)}${munit(m)}`}, ymeta),
        series, markers,
        background: {lines: pn.members, color: T.series[0], alpha: 0.3, onClick: i => set({problem: i}),
          tip: (i, q) => ({title: `Problem ${i} · step ${xs[q]}`, note: 'Click to open this problem', rows: [
            {value: fmt(lines[i].ys[q]), label: `${AGG[state.agg].toLowerCase()} of ${lc(sp.label)}`},
            d ? {value: d.stable[i] >= 0 ? `s = ${d.stable[i]}` : 'never', label: 'correct from'} : null,
            d ? finalRow(S, d, i) : null,
          ].filter(Boolean)})},
        tip: q => ({title: `Step s = ${xs[q]}`, rows: series.map(s => ({value: fmt(s.ys[q]), label: s.name, color: s.color}))}),
      });
    });
    card.setTable(() => ({name: `${m}_${state.agg}_${dataRegion()}_per_problem`, columns: ['problem', 'final correct', ...xs.map(s => 's' + s)],
      rows: lines.map(l => [l.key, d ? d.correct[l.key * N + N - 1] : null, ...l.ys])}));
  }

  // ---------------------------------------------------------------- settle detection
  // A rule = signal, reduction over slots, schedule and relaxation b (stopping.js has the math).
  // Its sweep over every threshold is cached per experiment, decoder and region. Throughout,
  // pass index k = 0..N-1 is pass s = k + 1, and θ = ±log10 τ(1) is the threshold in log space.
  // Problem i settles at pass s*_i (S.dec[decoder].settle): its stop is settled when it comes at
  // or after s*_i, and early before it.
  const L = window.LawStop;
  const stopCache = new Map(), stopRefCache = new Map();
  const stopSettled = k => (k === 'change' ? 'low' : mspec(k).settled);
  const stopLogAxis = k => k === 'change' || mspec(k).scale === 'log';
  const stopName = k => (k === 'change' ? 'Token changes' : mspec(k).label);
  // Color follows the schedule in every plot of the group.
  const schedColor = (T, sched) => ({const: T.series[0], lin: T.series[1], log: T.series[4]}[sched]);
  const schedPlain = (sched, b) => (sched === 'const' ? 'constant threshold' : `threshold relaxing by ${fmt(b)} decades in ${sched === 'lin' ? 's' : 'log s'}`);
  // The worst slot is the max of a metric whose low values mean settled, the min of a high one.
  function stopHow(k, agg) {
    if (k === 'change') return 'share';
    return agg === 'mean' ? 'mean' : stopSettled(k) === 'low' ? 'max' : 'min';
  }
  // The signal (P x rows), from the region at each pass where the region depends on the decode.
  function stopSignal(S, k, agg) {
    const dk = streamKey(S), reg = dataRegion(), how = stopHow(k, agg);
    const sig = S.stop && S.stop.signals && S.stop.signals[dk] ? S.stop.signals[dk][reg] || null : null;
    if (k === 'change') return {x: sig ? sig.pp_change : tokSum(S)[reg].pp_change, perPass: !!sig};
    return {x: sig ? sig.metrics[k]['pp_' + how] : regionsOf(S, k)[reg]['pp_' + how], perPass: !!sig};
  }
  function stopRun(S, k = state.stopSig, agg = state.stopAgg, sched = state.stopSched, b = state.stopB) {
    if (sched === 'const') b = 0;
    const key = [S.id, state.decoder, dataRegion(), k, stopHow(k, agg), sched, b].join('|');
    if (stopCache.has(key)) return stopCache.get(key);
    const {x, perPass} = stopSignal(S, k, agg), N = S.last, d = S.dec[state.decoder];
    const q = L.score(x, S.P, S.N, S.s0, N, stopSettled(k), sched, b);
    const sw = L.sweep(q, d.correct, d.settle, S.P, S.N, S.s0, N);
    const r = {k, agg, sched, b, x, q, sw, j0: L.allSettled(sw), settled: stopSettled(k), perPass, N, phi: L.phi(sched, N)};
    if (stopCache.size > 600) stopCache.clear();
    stopCache.set(key, r);
    return r;
  }
  // The references, per experiment and decoder: the oracle (stop at s*_i), the fixed budget (the
  // latest s*_i) and, for Sudoku and Maze, the first decode with 0 violations.
  function stopRefs(S) {
    const key = S.id + '|' + state.decoder;
    if (!stopRefCache.has(key)) {
      const d = S.dec[state.decoder], N = S.last;
      stopRefCache.set(key, Object.assign(L.settleRefs(d.settle, S.P, N),
        {verifier: d.violations ? L.verifier(d.violations, d.correct, d.settle, S.P, S.N, S.s0, N) : null}));
    }
    return stopRefCache.get(key);
  }
  const dirOf = r => (r.settled === 'high' ? -1 : 1);
  const tauOf = (r, theta) => (theta == null ? null : 10 ** (dirOf(r) * theta));   // τ(1); θ = -∞ is τ(1) = 0
  const thetaOf = (r, tau) => dirOf(r) * Math.log10(tau);
  const tauAt = (r, theta, k) => 10 ** (dirOf(r) * (theta + r.b * r.phi[k]));   // τ(s) at pass index k
  // The chosen threshold: state.stopTau, or the all-settled one.
  function stopChosen(r) {
    const theta = state.stopTau == null ? r.sw.theta[r.j0] : thetaOf(r, state.stopTau);
    return {theta, j: L.indexAt(r.sw, theta), auto: state.stopTau == null};
  }
  // A margin threshold sits just below 1 at low T (the margin saturates): show it as 1 − ε.
  const fmtTau = t => (t == null ? 'none' : t === 0 ? '0' : t > 0.999 && t < 1 ? `1 − ${fmt(1 - t)}` : fmt(t));
  const stopOp = r => (r.settled === 'high' ? '\\ge' : '\\le');
  // The rule in symbols and in words.
  function stopSigTex(r) {  // the signal x_i(s)
    if (r.k === 'change') return String.raw`\tfrac{1}{n}\,\#\{\ell : y^\ell_s \ne y^\ell_{s-1}\}`;
    const red = {max: '\\max_\\ell', min: '\\min_\\ell', mean: '\\operatorname{mean}_\\ell'}[stopHow(r.k, r.agg)];
    return `${red}\\, ${mspec(r.k).tex}`;
  }
  const stopTex = r => `${stopSigTex(r)} ${stopOp(r)} \\tau(s)`;
  function stopWords(S, r) {
    if (r.k === 'change') return `the share of its ${plainRegion()} whose ${dplain(streamKey(S))} token changed since $s-1$ is at most $\\tau(s)$`;
    const how = stopHow(r.k, r.agg), what = lc(mspec(r.k).label);
    const lead = how === 'mean' ? `the mean ${what} over its ${plainRegion()}` : `the ${how === 'max' ? 'largest' : 'smallest'} ${what} of its ${plainRegion()}`;
    return `${lead} is ${r.settled === 'high' ? 'at least' : 'at most'} $\\tau(s)$`;
  }
  function stopSched(r) {
    if (r.sched === 'const') return 'a constant threshold $\\tau(s) = \\tau(1)$';
    return `a threshold that relaxes by $b = ${fmt(r.b)}$ decades from pass 1 to pass $N$, $\\tau(s) = \\tau(1)\\cdot 10^{${r.settled === 'high' ? '-' : ''}b\\,\\varphi(s)}$ with $\\varphi(s) = ${r.sched === 'lin' ? '\\frac{s-1}{N-1}' : '\\frac{\\ln s}{\\ln N}'}$`;
  }
  const passNote = (S, r) => (r.perPass ? ` The ${plainRegion()} are taken from the ${dsym(streamKey(S))} decode at pass $s$, not from the final decode, so the rule uses only what is known at pass $s$.` : '');
  const nOf = (S, v) => `${Math.round(v * S.P)}/${S.P}`;
  const passes = n => `${n} pass${n === 1 ? '' : 'es'}`;

  function buildStopControls() {
    const box = els.stopBox, e = entry();
    if (!box || !e) return;
    const sigs = stopSignalsOf(e);
    const sel = h('select', {'aria-label': 'Signal'}, sigs.map(k => h('option', {value: k},
      k === 'change' ? 'Token changes since s−1 (low = settled)' : `${mspec(k).label} (${mspec(k).settled} = settled)`)));
    sel.value = state.stopSig;
    sel.addEventListener('change', () => set({stopSig: sel.value}));
    const agg = seg([['worst', 'worst slot'], ['mean', 'mean over slots']], state.stopAgg, v => set({stopAgg: v}), 'Reduction over slots');
    if (state.stopSig === 'change') for (const b of agg.querySelectorAll('button')) b.disabled = true;
    const sch = seg(Object.entries(STOP_SCHED), state.stopSched, v => set({stopSched: v}), 'Threshold schedule');
    const bIn = h('input', {type: 'number', step: '0.5', min: '-64', max: '64', value: String(state.stopB), 'aria-label': 'Relaxation b in decades', style: {width: '5em'}});
    bIn.disabled = state.stopSched === 'const';
    bIn.addEventListener('change', () => { const v = parseFloat(bIn.value); if (Number.isFinite(v)) set({stopB: v}); });
    box.replaceChildren(
      h('label', {class: 'ctl', title: 'The per-problem signal the rule watches'}, 'Signal', sel),
      h('span', {class: 'ctl', title: 'Worst slot: the largest value of a metric whose low values mean settled (the smallest of a high one), i.e. every slot must be settled. Token changes are always the share of slots.'}, 'Over slots', agg),
      h('span', {class: 'ctl'}, 'Threshold', sch),
      h('label', {class: 'ctl', title: 'How many decades the threshold relaxes between pass 1 and pass N (b > 0: easier to satisfy as sampling goes on)'},
        rich(h('span'), 'Relaxation $b$'), bIn, h('span', {class: 'ctl-label'}, 'decades, pass 1 → N')));
    if (state.stopTau != null) {
      const reset = h('button', {class: 'btn', type: 'button'}, 'Back to the all-settled threshold');
      reset.addEventListener('click', () => set({stopTau: null}));
      box.append(h('span', {class: 'ctl'}, rich(h('span'), `Chosen $\\tau(1) = ${fmtTau(state.stopTau)}$`), reset));
    }
  }

  function renderStopKpis(card, {S}) {
    const r = stopRun(S), c = stopChosen(r), sw = r.sw, N = r.N, ref = stopRefs(S), j = c.j, j0 = r.j0;
    const st = S.dec[state.decoder].settle, P = S.P;
    card.sub(`Stop problem $i$ after the first pass $s \\ge 1$ at which ${stopWords(S, r)}: $${stopTex(r)}$, with ${stopSched(r)}. The stop is settled when it comes at or after the problem's settling pass $s^\\star_i$, the first pass from which the correctness of its ${dsym(state.decoder)} decode no longer changes; before it, it is early.${passNote(S, r)}`);
    const tiles = h('div', {class: 'tiles'});
    const add = (label, value, sub) => tiles.append(h('div', {class: 'tile'}, rich(h('div', {class: 'tile-label'}), label),
      h('div', {class: 'tile-value'}, value), rich(h('div', {class: 'tile-sub'}), sub)));
    const save = n => `${pct(n / N, 0)} of $N$, ${fmt(N / n, 2)}× fewer`;
    const split = k => `${fmt(sw.nfeC[k], 3)} NFE on the problems whose full run ends correct, ${fmt(sw.nfeW[k], 3)} on the others`;
    let at1 = 0;
    for (let i = 0; i < P; i++) if (st[i] === 1) at1++;
    add('Settling passes', `median ${fmt(median(st), 3)}`, `$s^\\star_i$ over the ${P} problems: mean ${fmt(ref.oracle.nfe, 3)}, the latest ${ref.fixed.s}; ${at1} keep the same correctness at every pass ($s^\\star_i = 1$). Full run: ${pct(sw.accFull)} (${nOf(S, sw.accFull)}) correct after all $N = ${N}$ passes`);
    const allTile = label => add(label, j0 ? `${fmt(sw.nfe[j0], 3)} NFE` : 'none',
      j0 ? `the fewest mean NFE that stops every problem at or after its settling pass: ${save(sw.nfe[j0])}, at $\\tau(1) = ${fmtTau(tauOf(r, sw.theta[j0]))}$. It stops ${fmt(sw.wait[j0], 3)} passes after $s^\\star_i$ on average, and its accuracy is the full run's; ${split(j0)}`
        : 'no threshold stops every problem settled with fewer NFE than the full run');
    if (c.auto) allTile('This rule, all-settled threshold');
    else {
      add('This rule, chosen threshold', `${pct(sw.settled[j])} settled`,
        `${sw.early[j]} of ${P} problems stop early, before $s^\\star_i$ · ${fmt(sw.nfe[j], 3)} mean NFE (${save(sw.nfe[j])}) · accuracy at the stop ${pct(sw.acc[j])} (${nOf(S, sw.acc[j])}` +
        (sw.lost[j] || sw.gained[j] ? `; ${sw.lost[j]} lost, ${sw.gained[j]} gained against the full run` : '') + `) · $\\tau(1) = ${fmtTau(tauOf(r, c.theta))}$`);
      allTile('All-settled threshold');
    }
    add('Oracle', `${fmt(ref.oracle.nfe, 3)} NFE`, 'stop every problem exactly at its settling pass, which needs the future: the fewest mean NFE with every problem settled, a lower bound for every rule');
    add('Fixed budget', `${ref.fixed.s} NFE`, 'every problem stops after the same pass: the first by which every problem has settled, i.e. the latest settling pass');
    if (ref.verifier) {
      const v = ref.verifier;
      add('0 violations', `${pct(v.settled)} settled`, `stop at the first decode with no violation, checkable without the solution: ${fmt(v.nfe, 3)} mean NFE, ${v.early} of ${P} stop early (solved there, not for good); accuracy ${pct(v.acc)}`);
    }
    card.body.append(tiles);
    card.note('In-sample: the all-settled threshold is chosen on the same problems it is scored on. scripts/stopping_rules.py cross-validates it, and experiments_pablo/learned_detection/old/settle_detection/ tests it on held-out problems.');
  }

  // Positions of thresholds τ(1) on the x axis of the sweep: log10 τ for a log-scale signal, with
  // τ = 0 one decade below the smallest positive one; τ itself for a linear signal.
  // A relaxing threshold spreads τ(1) over decades, so its axis is a log one for every signal.
  function tauAxis(r, taus) {
    const log = stopLogAxis(r.k) || r.sched !== 'const', fin = taus.filter(t => t != null && Number.isFinite(t));
    if (log) {
      const pos = fin.filter(t => t > 0);
      const lo = pos.length ? Math.floor(Math.log10(minOf(pos)) - 0.2) : -1, hi = pos.length ? Math.ceil(Math.log10(maxOf(pos)) + 0.2) : 0;
      const zero = fin.some(t => t === 0), x0 = lo - 1;
      const n = hi - lo, ev = Math.max(1, Math.ceil(n / 8)), ticks = [];
      for (let k = lo; k <= hi; k += ev) ticks.push({v: k, label: C.logLabel(k)});
      if (zero) ticks.unshift({v: x0, label: '0'});
      return {log, zero, x0, lo: zero ? x0 : lo, hi, ticks, of: t => (t === 0 ? (zero ? x0 : NaN) : Math.log10(t)),
        inv: x => (zero && x < lo - 0.5 ? 0 : 10 ** x)};
    }
    let lo = Math.min(0, minOf(fin)), hi = maxOf(fin);
    if (!(hi > lo)) hi = lo + 1;
    hi += (hi - lo) * 0.03;
    return {log, zero: false, lo, hi, ticks: C.niceTicks(lo, hi, 6).map(v => ({v, label: fmt(v)})), of: t => t, inv: x => Math.max(0, x)};
  }

  function renderStopSweep(card, {S}) {
    const T = C.theme(), r = stopRun(S), c = stopChosen(r), sw = r.sw, N = r.N, J = sw.theta.length;
    const col = schedColor(T, r.sched);
    card.sub(`Each threshold $\\tau(1)$ gives every problem its stop. Top: the share of the ${S.P} problems stopped at or after their settling pass $s^\\star_i$, and, thin, the share whose ${dsym(state.decoder)} decode is correct at the stop. Bottom: the mean NFE (passes) spent, over all problems and over those whose full run ends correct or not. ` +
      `Rule: $${stopTex(r)}$, ${schedPlain(r.sched, r.b)}. ${r.settled === 'high' ? 'Lower' : 'Higher'} thresholds stop sooner. Click a threshold to choose it.`);
    if (J < 2) { card.body.append(h('p', {class: 'skip'}, 'The signal is never defined at a pass: no threshold stops any problem.')); return; }
    const taus = [];
    for (let j = 1; j < J; j++) taus.push(tauOf(r, sw.theta[j]));
    const ax = tauAxis(r, taus);
    // A grid of thresholds over the axis, plus τ = 0 on its own (a gap separates it).
    const G = 480, gx = [], gj = [];
    if (ax.zero) { gx.push(ax.x0, NaN); gj.push(L.indexAt(sw, thetaOf(r, 0)), -1); }
    const g0 = ax.zero ? ax.x0 + 1 : ax.lo;
    for (let g = 0; g < G; g++) {
      const xv = g0 + (ax.hi - g0) * g / (G - 1), t = ax.log ? 10 ** xv : Math.max(0, xv);
      gx.push(xv);
      gj.push(L.indexAt(sw, thetaOf(r, t)));
    }
    const at = (a, j) => (j < 0 ? NaN : a[j]);
    const setY = gj.map(j => at(sw.settled, j)), accY = gj.map(j => at(sw.acc, j)), nfeY = gj.map(j => at(sw.nfe, j));
    const nfeC = gj.map(j => at(sw.nfeC, j)), nfeW = gj.map(j => at(sw.nfeW, j));
    const xMeta = {title: `Threshold at pass 1, $\\tau(1)$${r.k === 'change' ? ' (share of slots)' : munit(r.k)}`, min: ax.lo, max: ax.hi, ticks: ax.ticks};
    const tChosen = tauOf(r, c.theta), xChosen = c.theta == null ? null : ax.of(tChosen);
    const xAll = r.j0 ? ax.of(tauOf(r, sw.theta[r.j0])) : null;
    const vl = xChosen != null && Number.isFinite(xChosen) ? [{x: xChosen, label: `${c.auto ? 'all-settled' : 'chosen'} τ(1) = ${fmtTau(tChosen)}`}] : [];
    const tip = i => {
      const j = gj[i];
      if (j < 0) return {title: '–', rows: []};
      const t = ax.zero && i === 0 ? 0 : ax.inv(gx[i]);
      return {title: `τ(1) = ${fmtTau(t)}${r.sched !== 'const' ? ` · τ(N) = ${fmtTau(t === 0 ? 0 : tauAt(r, thetaOf(r, t), N - 1))}` : ''}`, rows: [
        {value: `${pct(sw.settled[j])} (${nOf(S, sw.settled[j])})`, label: 'stopped settled', color: col},
        {value: String(sw.early[j]), label: 'stopped early, before their settling pass'},
        {value: fmt(sw.wait[j], 3), label: 'mean passes after settling, over the settled stops'},
        {value: `${pct(sw.acc[j])} (${nOf(S, sw.acc[j])})`, label: 'correct at their stop', color: T.ink2},
        {value: fmt(sw.nfe[j], 3), label: `mean NFE (${pct(sw.nfe[j] / N, 0)} of N = ${N})`, color: col},
        {value: fmt(sw.nfeC[j], 3), label: 'mean NFE, problems that end correct', color: T.good},
        {value: fmt(sw.nfeW[j], 3), label: 'mean NFE, problems that end wrong', color: T.critical},
        {value: `${sw.lost[j]} lost, ${sw.gained[j]} gained`, label: 'against the full run'},
      ]};
    };
    const pick = xv => set({stopTau: ax.zero && xv < ax.x0 + 0.5 ? 0 : ax.inv(xv)});
    const m = {l: 56};
    C.lineChart(card.body, {
      legend: [{label: `stopped settled, ${schedPlain(r.sched, r.b)}`, color: col, kind: 'line'},
        {label: `correct at the stop (full run: ${pct(sw.accFull)})`, color: T.ink2, kind: 'thin'},
        {label: 'all-settled threshold: the fewest NFE with every problem settled', color: T.ink1, kind: 'dot'}],
      xs: gx, height: 190, margin: m, x: xMeta, y: {min: 0, max: 1.12, percent: true, title: 'Share of problems'},
      series: [{key: 'acc', name: 'correct at the stop', color: T.ink2, ys: accY, width: 1.2},
        {key: 'set', name: 'stopped settled', color: col, ys: setY, width: 2}],
      hlines: [{y: 1, label: 'every problem settled'}], vlines: vl,
      markers: xAll != null && Number.isFinite(xAll) ? [{x: xAll, y: sw.settled[r.j0], color: T.ink1, r: 4.5}] : [],
      tip, onClickX: pick,
    });
    const ref = stopRefs(S);
    C.lineChart(card.body, {
      legend: [{label: 'all problems', color: col, kind: 'line'}, {label: 'problems whose full run ends correct', color: T.good, kind: 'thin'},
        {label: 'problems whose full run ends wrong', color: T.critical, kind: 'thin'}],
      xs: gx, height: 190, margin: m, x: xMeta, y: {type: 'log', min: 1, max: N, title: 'Mean NFE'},
      series: [{key: 'nfeW', name: 'ending wrong', color: T.critical, ys: nfeW, width: 1.5},
        {key: 'nfeC', name: 'ending correct', color: T.good, ys: nfeC, width: 1.5},
        {key: 'nfe', name: 'all', color: col, ys: nfeY, width: 2.5}],
      hlines: [{y: ref.oracle.nfe, label: `oracle (stop at s*) ${fmt(ref.oracle.nfe, 3)}`}, {y: ref.fixed.s, label: `fixed budget ${ref.fixed.s}`}], vlines: vl.map(v => ({x: v.x})),
      markers: xAll != null && Number.isFinite(xAll) ? [{x: xAll, y: sw.nfe[r.j0], color: T.ink1, r: 4.5}] : [],
      tip, onClickX: pick,
    });
    card.note('In-sample: thresholds are scored on the problems they are chosen on. τ(1) is the threshold at pass 1; a relaxing threshold reaches τ(N) at the last pass.');
    card.setTable(() => ({name: `settle_sweep_${r.k}_${stopHow(r.k, r.agg)}_${r.sched}${r.sched === 'const' ? '' : '_b' + r.b}_${state.decoder}_${dataRegion()}`,
      columns: ['tau_1', 'tau_N', 'settled share', 'early', 'mean passes after settling', 'accuracy', 'correct', 'mean NFE', 'mean NFE ending correct', 'mean NFE ending wrong', 'lost', 'gained'],
      rows: range(0, J - 1).map(j => {
        const t = j ? tauOf(r, sw.theta[j]) : null;
        return [j ? t : 'never (full run)', j && r.sched !== 'const' ? tauAt(r, sw.theta[j], N - 1) : t, sw.settled[j], sw.early[j], sw.wait[j],
          sw.acc[j], Math.round(sw.acc[j] * S.P), sw.nfe[j], sw.nfeC[j], sw.nfeW[j], sw.lost[j], sw.gained[j]];
      })}));
  }

  // (mean NFE, share settled) of every threshold of a rule, in increasing NFE, at most `max`
  // points: within each bin of log NFE, the threshold with the most settled stops.
  function tradeCurve(r, max = 700) {
    const sw = r.sw, J = sw.theta.length, lN = Math.log10(r.N) || 1, best = new Map();
    for (let j = 0; j < J; j++) {
      const x = Math.log10(sw.nfe[j]), bin = Math.round(x / lN * max), o = best.get(bin);
      if (o == null || sw.settled[j] > sw.settled[o]) best.set(bin, j);
    }
    const js = [...best.values()].sort((a, b) => sw.nfe[a] - sw.nfe[b]);
    return {xs: js.map(j => Math.log10(sw.nfe[j])), ys: js.map(j => sw.settled[j]), js};
  }
  const nfeTicks = N => [1, 2, 5, 10, 20, 50, 100, 200, 500, 1000, 2000].filter(v => v <= N * 1.01).map(v => ({v: Math.log10(v), label: String(v)}));
  // The best relaxation b of a rule's signal for a schedule: the fewest NFE with every problem settled.
  function bestB(S, k, agg, sched) {
    let best = null;
    for (const b of STOP_B) { const x = stopRun(S, k, agg, sched, b), n = x.sw.nfe[x.j0]; if (!best || n < best[1] - 1e-9) best = [b, n]; }
    return best;
  }

  function renderStopTrade(card, {S}) {
    const T = C.theme(), r = stopRun(S), c = stopChosen(r), N = r.N, ref = stopRefs(S), sw = r.sw;
    const sigs = stopSignalsOf(entry(S.id));
    card.sub(`Every threshold of a rule is a point: its mean NFE and the share of problems it stops at or after their settling pass. Thick: ${stopName(r.k)}${r.k === 'change' ? '' : ` (${r.agg === 'mean' ? 'mean' : 'worst slot'})`}; thin gray: the other signals with a constant threshold. Up and left is better. The fixed budget stops every problem after the same pass $s$: its curve is the share of problems settled by pass $s$.`);
    const cur = tradeCurve(r);
    const series = [];
    if (r.sched !== 'const') {
      const rc = stopRun(S, r.k, r.agg, 'const', 0), cc = tradeCurve(rc);
      series.push({key: 'const', name: `${stopName(r.k)}, constant threshold`, color: schedColor(T, 'const'), xs: cc.xs, ys: cc.ys, width: 1.5});
    }
    series.push({key: 'rule', name: `${stopName(r.k)}, ${schedPlain(r.sched, r.b)}`, color: schedColor(T, r.sched), xs: cur.xs, ys: cur.ys, width: 2.5});
    const fx = range(1, N);
    series.push({key: 'fixed', name: 'fixed budget: every problem stops after pass s', color: T.ink2, xs: fx.map(Math.log10), ys: Array.from(ref.fixed.settledBy), width: 1.2});
    const others = sigs.filter(k => k !== r.k).map(k => ({key: k, ...tradeCurve(stopRun(S, k, state.stopAgg, 'const', 0))}));
    const markers = [{x: Math.log10(N), y: 1, color: T.ink1, r: 4.5}, {x: Math.log10(ref.oracle.nfe), y: 1, color: T.series[6], r: 4.5}];
    if (ref.verifier) markers.push({x: Math.log10(ref.verifier.nfe), y: ref.verifier.settled, color: T.series[5], r: 4.5});
    markers.push({x: Math.log10(sw.nfe[c.j]), y: sw.settled[c.j], color: schedColor(T, r.sched), r: 6});
    const lg = series.map(s => ({label: s.name, color: s.color, kind: s.key === 'rule' ? 'thick' : 'line'}));
    lg.push({label: 'other signals, constant threshold', color: T.muted, kind: 'thin'}, {label: `full run (${N} NFE)`, color: T.ink1, kind: 'dot'},
      {label: 'oracle: stop at each settling pass', color: T.series[6], kind: 'dot'});
    if (ref.verifier) lg.push({label: 'stop at 0 violations', color: T.series[5], kind: 'dot'});
    lg.push({label: `${c.auto ? 'all-settled' : 'chosen'} threshold of this rule`, color: schedColor(T, r.sched), kind: 'dot'});
    const grid = range(0, 300).map(g => Math.log10(N) * g / 300);
    const near = (xs, x) => { let b = 0; for (let i = 1; i < xs.length; i++) if (Math.abs(xs[i] - x) < Math.abs(xs[b] - x)) b = i; return b; };
    C.lineChart(card.body, {
      legend: lg, xs: grid, height: 260, x: {title: 'Mean NFE (log scale)', min: 0, max: Math.log10(N), ticks: nfeTicks(N)},
      y: {min: 0, max: 1.05, percent: true, title: 'Stopped settled'}, series, markers,
      hlines: [{y: 1, label: 'every problem settled'}],
      background: {lines: others, color: T.muted, alpha: 0.55,
        tip: (k, i) => { const o = others.find(x => x.key === k), b = near(o.xs, grid[i]);
          return {title: `${stopName(k)}, constant threshold`, rows: [{value: pct(o.ys[b]), label: `settled at ${fmt(10 ** o.xs[b], 3)} mean NFE`}]}; }},
      tip: i => ({title: `about ${fmt(10 ** grid[i], 3)} mean NFE`, rows: series.map(s => { const b = near(s.xs, grid[i]);
        return {value: pct(s.ys[b]), label: `${s.name}, at ${fmt(10 ** s.xs[b], 3)} NFE`, color: s.color}; })}),
    });
    card.setTable(() => ({name: `settle_tradeoff_${state.stopAgg}_${state.decoder}_${dataRegion()}`,
      columns: ['signal', 'reduction', 'constant: all-settled tau(1)', 'constant: NFE', 'NFE ending correct', 'NFE ending wrong', 'mean passes after settling',
        'relaxing in s: best b', 'NFE', 'relaxing in log s: best b', 'NFE'],
      rows: sigs.map(k => {
        const rc = stopRun(S, k, state.stopAgg, 'const', 0), bl = bestB(S, k, state.stopAgg, 'lin'), bg = bestB(S, k, state.stopAgg, 'log');
        return [stopName(k), stopHow(k, state.stopAgg), rc.j0 ? tauOf(rc, rc.sw.theta[rc.j0]) : null, rc.sw.nfe[rc.j0], rc.sw.nfeC[rc.j0], rc.sw.nfeW[rc.j0], rc.sw.wait[rc.j0],
          bl[0], bl[1], bg[0], bg[1]];
      })}));
    card.note(`Table: every signal at its all-settled threshold, constant and with the best relaxation $b$ (in-sample, over b = ${STOP_B.join(', ')}).`);
  }

  function renderStopTime(card, {S}) {
    const T = C.theme(), r = stopRun(S), N = r.N, ref = stopRefs(S);
    const rows = STOP_B.map(b => ({b, lin: stopRun(S, r.k, r.agg, 'lin', b), log: stopRun(S, r.k, r.agg, 'log', b)}));
    const r0 = stopRun(S, r.k, r.agg, 'const', 0), n0 = r0.sw.nfe[r0.j0];
    card.sub(`For ${stopName(r.k)}${r.k === 'change' ? '' : ` (${r.agg === 'mean' ? 'mean' : 'worst slot'})`}: the fewest mean NFE that stops every problem at or after its settling pass, for a threshold that relaxes by $b$ decades from pass 1 to pass $N$ ($b = 0$: constant; $b < 0$: stricter as sampling goes on). Below the constant's line, the relaxing threshold saves NFE. Click to try a value of $b$.`);
    const nl = x => x.sw.nfe[x.j0];
    const series = [
      {key: 'const', name: 'constant threshold', color: schedColor(T, 'const'), ys: rows.map(() => n0), width: 1.5},
      {key: 'lin', name: 'relaxing in s', color: schedColor(T, 'lin'), ys: rows.map(x => nl(x.lin)), width: 2, dots: true},
      {key: 'log', name: 'relaxing in log s', color: schedColor(T, 'log'), ys: rows.map(x => nl(x.log)), width: 2, dots: true}];
    C.lineChart(card.body, {
      legend: series.map(s => ({label: s.name, color: s.color, kind: 'line'})), xs: STOP_B, height: 230,
      x: {title: 'Relaxation $b$ (decades, pass 1 → N)', ticks: STOP_B.filter(b => Number.isInteger(b) && (Math.abs(b) <= 4 || b % 4 === 0)).map(b => ({v: b, label: String(b)}))},
      y: {type: 'log', min: 1, max: N, title: 'Mean NFE, every problem settled'}, series,
      hlines: [{y: ref.oracle.nfe, label: `oracle (stop at s*) ${fmt(ref.oracle.nfe, 3)}`}, {y: ref.fixed.s, label: `fixed budget ${ref.fixed.s}`}],
      vlines: r.sched !== 'const' ? [{x: r.b, label: `b = ${fmt(r.b)}`}] : [],
      tip: i => ({title: `b = ${STOP_B[i]}`, rows: [
        {value: fmt(n0, 3), label: `constant (${fmt(r0.sw.nfeC[r0.j0], 3)} on problems ending correct, ${fmt(r0.sw.nfeW[r0.j0], 3)} on the others)`, color: series[0].color},
        ...['lin', 'log'].map((k, n) => { const x = rows[i][k]; return {value: fmt(nl(x), 3), label: `${series[n + 1].name} (${fmt(x.sw.nfeC[x.j0], 3)} / ${fmt(x.sw.nfeW[x.j0], 3)})`, color: series[n + 1].color}; })]}),
      onClickX: b => set({stopB: b, stopSched: state.stopSched === 'const' ? 'lin' : state.stopSched}),
    });
    card.note('In-sample: b and the threshold are both chosen on the problems they are scored on, so the relaxing curves reach the constant line at b = 0 and can only dip below it. Whether the saving holds on held-out problems: scripts/stopping_rules.py (cross-validation).');
    card.setTable(() => ({name: `settle_relaxation_${r.k}_${stopHow(r.k, r.agg)}_${state.decoder}_${dataRegion()}`,
      columns: ['b', 'relaxing in s: NFE', 'ending correct', 'ending wrong', 'relaxing in log s: NFE', 'ending correct', 'ending wrong'],
      rows: rows.map(x => [x.b, nl(x.lin), x.lin.sw.nfeC[x.lin.j0], x.lin.sw.nfeW[x.lin.j0], nl(x.log), x.log.sw.nfeC[x.log.j0], x.log.sw.nfeW[x.log.j0]])}));
  }

  function renderStopTraj(card, {S}) {
    const T = C.theme(), r = stopRun(S), c = stopChosen(r), N = r.N, P = S.P, R = S.N, r1 = 1 - S.s0, d = S.dec[state.decoder];
    const log = stopLogAxis(r.k), lx = state.stopX === 'log', col = schedColor(T, r.sched);
    const stops = L.stopsAt(r.q, P, N, c.theta), st = d.settle;
    const cAt = (i, k) => d.correct[i * R + r1 + k];
    const early = i => stops[i] + 1 < st[i];
    card.sub(`The signal of each problem at passes $s = 1, \\dots, N$, with the ${c.auto ? 'all-settled' : 'chosen'} threshold $\\tau(s)$ ($\\tau(1) = ${fmtTau(tauOf(r, c.theta))}$). A ring marks each problem's settling pass $s^\\star_i$, from which the correctness of its decode no longer changes (none when $s^\\star_i = 1$), and a dot where the rule stops it: settled, at or after $s^\\star_i$, or early, before it. A problem that never crosses stops at pass $N$. Click a line to open that problem.`);
    card.actions.append(h('span', {class: 'ctl-label'}, 'Steps'), seg([['linear', 'linear'], ['log', 'log']], state.stopX, v => set({stopX: v}), 'Step axis'));
    const steps = range(1, N), xs = lx ? steps.map(Math.log10) : steps;
    const lines = range(0, P - 1).map(i => ({key: i, ys: Array.from(r.x.subarray(i * R + r1, i * R + r1 + N))}));
    let lo = Infinity, hi = -Infinity;
    for (const l of lines) for (const v of l.ys) if (Number.isFinite(v) && (!log || v > 0)) { lo = Math.min(lo, v); hi = Math.max(hi, v); }
    if (!Number.isFinite(lo)) { lo = log ? 1e-3 : 0; hi = 1; }
    const clamp = v => (log && v === 0 ? 0 : Math.min(Math.max(v, lo), hi));
    const thr = c.theta == null ? null : steps.map((s, k) => clamp(tauAt(r, c.theta, k)));
    const ymeta = log ? {type: 'log', min: lo, max: hi, zeroLane: true} : {min: lo, max: hi > lo ? hi : lo + 1, zero: false};
    const xTicks = lx ? nfeTicks(N) : 'int';
    let nEarly = 0;
    for (let i = 0; i < P; i++) if (early(i)) nEarly++;
    C.legend(card.legend, [{label: 'one problem', color: T.series[0], kind: 'thin'}, {label: `threshold $\\tau(s)$, ${schedPlain(r.sched, r.b)}`, rich: true, color: col, kind: 'thick'},
      {label: 'settling pass $s^\\star_i$', rich: true, color: T.ink2, kind: 'ring'},
      {label: `settled stop (${P - nEarly})`, color: T.good, kind: 'dot'}, {label: `early stop, before $s^\\star_i$ (${nEarly})`, rich: true, color: T.critical, kind: 'dot'},
      {label: `problem ${state.problem} (selected)`, color: T.ink1, kind: 'line'}]);
    const box = h('div', {class: 'facets'});
    card.body.append(box);
    const panels = [{title: 'Full run correct', members: lines.filter(l => cAt(l.key, N - 1))}, {title: 'Full run not correct', members: lines.filter(l => !cAt(l.key, N - 1))}];
    for (const pn of panels) {
      const cell = h('div');
      box.append(cell);
      cell.append(h('div', {class: 'facet-title'}, `${pn.title} (${pn.members.length})`));
      if (!pn.members.length) { cell.append(h('p', {class: 'skip'}, 'No problems.')); continue; }
      const series = thr ? [{key: 'thr', name: 'threshold τ(s)', color: col, ys: thr, width: 2.5}] : [];
      const sel = pn.members.find(l => l.key === state.problem);
      if (sel) series.push({key: 'sel', name: `problem ${state.problem}`, color: T.ink1, ys: sel.ys, width: 2});
      // Rings first, so that a stop at the settling pass shows its dot on top.
      const rings = pn.members.filter(l => st[l.key] > 1).map(l => ({x: xs[st[l.key] - 1], y: clamp(l.ys[st[l.key] - 1]), color: T.ink2, r: 5, ring: true}));
      const dots = pn.members.map(l => ({x: xs[stops[l.key]], y: clamp(l.ys[stops[l.key]]), color: early(l.key) ? T.critical : T.good, r: 3.5}));
      C.lineChart(cell, {
        xs, height: 240, x: {title: lx ? 'Pass $s$ (log scale)' : 'Pass $s$', min: xs[0], max: xs[N - 1], ticks: xTicks},
        y: Object.assign({title: `$${stopSigTex(r)}$`}, ymeta), series, markers: [...rings, ...dots].filter(m => Number.isFinite(m.y)),
        background: {lines: pn.members, color: T.series[0], alpha: 0.3, onClick: i => set({problem: i}),
          tip: (i, k) => ({title: `Problem ${i} · pass ${steps[k]}`, note: 'Click to open this problem', rows: [
            {value: fmt(lines[i].ys[k]), label: 'signal'},
            thr ? {value: fmt(tauAt(r, c.theta, k)), label: 'threshold τ(s)'} : null,
            {value: `pass ${st[i]}`, label: 'settles at (correctness final from)'},
            {value: `pass ${stops[i] + 1}`, label: stops[i] === N - 1 && !(r.q[i * N + N - 1] <= c.theta) ? 'stops (never crosses: runs all N)' : 'stops after'},
            {value: early(i) ? `early, ${passes(st[i] - stops[i] - 1)} before settling` : `settled, ${passes(stops[i] + 1 - st[i])} after settling`, label: 'the stop'},
            {value: cAt(i, stops[i]) ? 'correct' : 'not correct', label: 'at its stop'},
            finalRow(S, d, i)].filter(Boolean)})},
        tip: k => ({title: `Pass s = ${steps[k]}`, rows: series.map(s => ({value: fmt(s.ys[k]), label: s.name, color: s.color}))}),
      });
    }
    if (thr) card.note(`The threshold is drawn within the range of the signals${r.sched === 'const' ? '' : '; beyond it, it stops every problem it reaches'}.`);
    card.setTable(() => ({name: `settle_per_problem_${r.k}_${stopHow(r.k, r.agg)}_${r.sched}_${state.decoder}_${dataRegion()}`,
      columns: ['problem', 'full run correct', 'settling pass', 'stops after pass', 'settled at the stop', 'passes after settling', 'correct at the stop', 'signal at the stop', 'threshold at the stop'],
      rows: range(0, P - 1).map(i => [i, cAt(i, N - 1), st[i], stops[i] + 1, !early(i), stops[i] + 1 - st[i], cAt(i, stops[i]), lines[i].ys[stops[i]],
        c.theta == null ? null : tauAt(r, c.theta, stops[i])])}));
  }

  // ---------------------------------------------------------------- problem explorer
  function renderPcard(card, {S, Pd}) {
    const T = C.theme(), i = state.problem, N = S.N, d = S.dec[state.decoder], ui = taskUI(S), grid = ui.grid && !!Pd.grid;
    const maze = grid && isMaze(Pd.grid), sudoku = grid && !maze, g = Pd.grid;
    const where = Pd.dataset_index == null ? '' : maze ? ` · Maze ${g.side}×${g.side}, validation maze #${Pd.dataset_index}` : sudoku
      ? ` · ${S.meta.difficulty ? S.meta.difficulty + ' ' : ''}Sudoku, validation puzzle #${Pd.dataset_index}` : ` · GSM8K test #${Pd.dataset_index}`;
    card.title(`Problem ${i}${where}`);
    if (d) {
      const key = cellState(S, d, i, N - 1), k = STATES[key];
      card.body.append(h('div', {class: 'facts'}, h('span', {class: 'badge'}, h('span', {class: 'key', style: {background: k.fill(T)}}), `${k.glyph} final ${dplain(state.decoder)} decode: ${stateLabel(S, key)}`)));
    }
    if (maze) {
      card.body.append(h('div', {class: 'sudoku-wrap'},
        miniMaze('Maze (the prompt)', g.puzzle, g), miniMaze('Labelled solution (one shortest path)', g.solution, g)));
    } else if (sudoku) {
      card.body.append(h('div', {class: 'sudoku-wrap'},
        miniGrid('Puzzle (the prompt)', g.puzzle, g.kind), miniGrid('Solution (unique)', g.solution, g.kind)));
    } else if (Pd.question) card.body.append(h('p', {class: 'pcard-q'}, Pd.question));
    const facts = h('div', {class: 'facts'});
    const fact = (label, value) => facts.append(h('span', null, `${label} `, h('b', null, value)));
    if (maze) {
      if (g.shortest_moves != null) fact('Shortest path', `${g.shortest_moves} moves (${g.shortest_moves - 1} path cells between S and G)`);
      fact('Open cells', `${g.n_open} of ${Pd.G}`);
    } else if (sudoku) {
      fact('Clues', `${g.n_clues} of 81`);
      fact('Blank cells', String(81 - g.n_clues));
    } else fact('Gold answer', Pd.gold ?? '–');
    if (d) {
      if (grid) {
        const q = i * N + N - 1, parts = [];
        if (d.violations) parts.push(`${d.violations[q]} ${ui.violations}`);
        if (d.wrong_cells) parts.push(`${d.wrong_cells[q]} cells differ from ${ui.against}`);
        if (sudoku) parts.reverse();
        const solved = !d.exact ? 'solved' : d.exact[q] ? 'solved, with the labelled path' : 'solved, with another shortest path than the labelled one';
        fact('Final decode', d.correct[q] ? solved : parts.join(', ') || 'not solved');
      } else fact('Final answer', d.answers ? (d.answers[i][N - 1] ?? 'none') : '?');
      fact('First correct at', d.first[i] >= 0 ? `s = ${d.first[i]}` : 'never');
      fact('Correct from', d.stable[i] >= 0 ? `s = ${d.stable[i]}` : '–');
      fact('Correctness changes', String(d.flips[i]));
      fact('Correctness settles at', `s = ${d.settle[i]}`);
    }
    if (tokSum(S)) { const ls = tokSum(S)[dataRegion()].last_settle[i]; fact(`${dplain(streamKey(S))} tokens of the ${plainRegion()} final from`, ls >= 0 ? `s = ${ls}` : '–'); }
    card.body.append(facts);
    const sizes = h('div', {class: 'facts'});
    const fact2 = (label, value) => sizes.append(h('span', null, `${label} `, h('b', null, value)));
    if (maze) {
      fact2('Prompt', `${Pd.prompt_len} tokens (the maze, row by row)`);
      fact2('Generated slots', `${Pd.G} (the ${g.side}×${g.side} cells, with the path marked)`);
    } else if (sudoku) {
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
    if (Pd.ground_truth && !grid) card.body.append(h('details', {class: 'gt'}, h('summary', null, 'Reference solution (GSM8K)'), h('pre', null, Pd.ground_truth)));
  }
  // A small static maze (the prompt, or the labelled solution) of side^2 slot tokens: walls
  // dark, S and G as letters, path cells as dots.
  function miniMaze(title, toks, g) {
    const grid = h('div', {class: 'mgrid small', role: 'img', 'aria-label': title, style: `--side: ${g.side}`});  // a string: Object.assign skips custom properties
    for (let j = 0; j < g.side * g.side; j++) {
      const t = toks[j];
      grid.append(h('div', {class: `mcell${t === 1 ? ' wall' : t === g.path_id ? ' pth' : ''}`}, t === 3 ? 'S' : t === 4 ? 'G' : ''));
    }
    return h('div', {class: 'sgrid-box'}, h('div', {class: 'sgrid-title'}, title), grid);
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
    const byViolations = taskUI(S).count === 'violations';
    card.sub(!grid
      ? `The program's answer after each step (decode of $p_s$, run in the sandbox). Gold answer: ${S.problems.gold[i] ?? '?'}. Click a step to show its text below.`
      : byViolations
        ? 'After each step, the violations of the decoded grid, which need only the maze: cells that do not copy it, plus how far the number of path cells is from a shortest path, plus breaks in the path (✓: a valid shortest path). Click a step to show its grid below.'
        : 'After each step, the number of cells of the decoded grid that differ from the solution (✓: solved, i.e. exact match). Click a step to show its grid below.');
    stateLegend(card.legend, T, S);
    const st = (ix, iy) => STATES[cellState(S, S.dec[keys[iy]], i, ix)];
    const hm = C.heatmap(card.body, {
      nx: N, ny: keys.length, rowH: 26, margin: {l: 52},
      color: (ix, iy) => st(ix, iy).fill(T),
      label: (ix, iy) => { const a = answerLabel(S, S.dec[keys[iy]], i, ix); return a != null ? a : st(ix, iy).glyph; },
      labelColor: (ix, iy) => st(ix, iy).ink(T),
      x: {ticks: stepTicks(S), title: 'Step $s$'},
      y: {ticks: keys.map((k, r) => ({c: r + 0.5, label: dplain(k)}))},
      tip: (ix, iy) => {
        const d = S.dec[keys[iy]], k = st(ix, iy);
        return {title: `${dspec(keys[iy]).label} · step ${ix + S.s0}`, note: `Click to show this step's ${grid ? 'grid' : 'text'}`, rows: [
          {value: stateLabel(S, cellState(S, d, i, ix)), label: '', color: k.fill(T), kind: 'rect'},
          ...answerRows(S, d, i, ix),
        ]};
      },
      onClick: ix => set({step: ix + S.s0}),
    });
    card.marks = () => hm.setMarks({cols: [rowOfStep(S)]});
    card.marks();
    if (grid) {
      const ex = keys.some(k => S.dec[k].exact);
      card.setTable(() => ({name: `answers_problem${i}`, columns: ['step', ...keys.flatMap(k => [`${k} wrong cells`, `${k} violations`, `${k} correct`, ...(ex ? [`${k} exact match`] : []), `${k} status`])],
        rows: S.steps.map(s => [s, ...keys.flatMap(k => { const d = S.dec[k], q = i * N + s - S.s0; return [d.wrong_cells ? d.wrong_cells[q] : null, d.violations ? d.violations[q] : null, d.correct[q], ...(ex ? [d.exact ? d.exact[q] : null] : []), statusText(S, d, i, s - S.s0)]; })])}));
    } else {
      card.setTable(() => ({name: `answers_problem${i}`, columns: ['step', ...keys.flatMap(k => [`${k} answer`, `${k} correct`, `${k} status`])],
        rows: S.steps.map(s => [s, ...keys.flatMap(k => { const d = S.dec[k]; return [d.answers ? d.answers[i][s - S.s0] : null, d.correct[i * N + s - S.s0], statusText(S, d, i, s - S.s0)]; })])}));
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
    const T = C.theme();
    const slider = h('input', {type: 'range', min: S.s0, max: S.last, step: 1, 'aria-label': 'Step s'});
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
    prevB.addEventListener('click', () => set({step: stepOf(S) - 1}));
    nextB.addEventListener('click', () => set({step: stepOf(S) + 1}));
    let timer = null;
    const stop = () => { if (timer) clearInterval(timer); timer = null; playB.textContent = '▶ Play'; };
    playB.addEventListener('click', () => {
      if (timer) { stop(); return; }
      if (stepOf(S) >= S.last) set({step: S.s0});
      playB.textContent = '❚❚ Pause';
      timer = setInterval(() => { const s = stepOf(S); if (s >= S.last) stop(); else set({step: s + 1}); }, 450);
    });
    card.cleanup = stop;
    const sync = () => {
      const s = stepOf(S);
      slider.value = String(s);
      stepLabel.textContent = s === 0 ? `s = 0 of ${S.last}: the input` : `s = ${s} of ${S.last}`;
      prevB.disabled = s <= S.s0;
      nextB.disabled = s >= S.last;
      return s;
    };
    return {bar, colorBy, norm, sync};
  }

  function renderText(card, ctx) {
    const {S, Pd} = ctx;
    if (isGrid(S) && Pd.grid) { (isMaze(Pd.grid) ? renderMaze : renderGrid)(card, ctx); return; }
    const N = Pd.N, G = Pd.G;
    const {key: src, tokens, settle} = streamOf(S, Pd);
    if (!tokens || !settle) { card.skip('it has no tokens for this decoder'); return; }
    const slots = regionSlots(S, Pd), seq = wholeSeq(Pd), ts = typesShown(S, Pd, slots, seq);
    const eos = S.meta.eos_id, pad = S.meta.pad_id;
    card.sub(`The ${src === 'argmax' ? `top-1 tokens $v^{(1)}_s$ (${dsym(src)} decode)` : src === 'sample' ? `tokens sampled from $p_s$ by ${dsym(src)}` : `${dsym(src)} tokens`} of the ${plainRegion()} at step $s$, as text: the program that is scored at that step${seq ? ', after the prompt, which is the same at every step (gray text)' : ''}.${ts ? ' The strip on top of each token gives its type.' : ''} Move the slider or press play to watch the program form; hover a token for its top candidates, click it to inspect the slot.`);
    const ctl = stepControls(card, S, Pd, src, slots), norm = ctl.norm, colorBy = ctl.colorBy;
    typeLegend(card.legend, Pd, ts);
    const box = h('div', {class: `tokens${ts ? ' typed' : ''}`});
    card.body.append(ctl.bar, box);
    function tokenTip(j) {
      const s = stepOf(S), k = (s - S.s0) * G + j;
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
      rows.push({value: typeLabel(Pd, slotTypes(S, Pd)[j]).replace(/:.*/, ''), label: 'type'});
      return {title: `Slot ℓ = ${j} (position ${Pd.prompt_len + j}) · step ${s}`, rows, note: Pd.K ? 'Candidates: probability, then token. Click to inspect this slot.' : 'Click to inspect this slot.'};
    }
    function draw() {
      const s = ctl.sync();
      const row = (s - S.s0) * G, last = (N - 1) * G;
      const frag = document.createDocumentFragment();
      if (seq) {
        for (let k = 0; k < Pd.prompt_len; k++) {
          const sp = document.createElement('span'), str = promptTok(Pd, k);
          sp.className = 'tok prompt';
          sp.dataset.p = k;
          sp.dataset.type = 'prompt';
          sp.textContent = str === '' ? '∅' : str.replace(/\n/g, '↵\n');
          frag.append(sp);
        }
      }
      for (const j of slots) {
        const id = tokens[row + j], str = Pd.tok(id);
        const sp = document.createElement('span');
        let cls = 'tok';
        if (id === eos || id === pad) cls += ' special';
        if (s > S.s0 && tokens[row - G + j] !== id) cls += ' changed';
        if (!norm) {
          if (id !== tokens[last + j]) cls += ' differs';
          else if (settle[j] > s) cls += ' pending';
        } else {
          const t = norm(Pd.metrics[colorBy][row + j]);
          if (t != null && t >= 0) sp.style.backgroundColor = norm.tint(t);  // not `background`: it would drop the type strip
        }
        if (j === state.slot) cls += ' sel';
        sp.className = cls;
        sp.dataset.j = j;
        if (ts) sp.dataset.type = TYPES[ts.types[j]];
        sp.textContent = str === '' ? '∅' : str.replace(/\n/g, '↵\n');
        frag.append(sp);
      }
      box.replaceChildren(frag);
    }
    box.addEventListener('pointermove', e => {
      const t = e.target.closest('.tok');
      if (!t) { tip.hide(); return; }
      tip.show(e, t.dataset.p != null ? promptTip(Pd, +t.dataset.p) : tokenTip(+t.dataset.j));
    });
    box.addEventListener('pointerleave', () => tip.hide());
    box.addEventListener('click', e => { const t = e.target.closest('.tok'); if (t && t.dataset.j != null) set({slot: +t.dataset.j}); });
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
    const seq = wholeSeq(Pd), ts = typesShown(S, Pd, slots, seq);
    card.title('Decoded grid at step $s$');
    card.sub(`The ${src === 'argmax' ? `top-1 tokens $v^{(1)}_s$ (${dsym(src)} decode)` : src === 'sample' ? `tokens sampled from $p_s$ by ${dsym(src)}` : `${dsym(src)} tokens`} at step $s$, laid out as the grid that is scored at that step. Bold digits are the puzzle's clues; a red digit with a corner mark differs from the solution${dataRegion() !== 'all' ? `; cells outside the ${plainRegion()} are grey and not colored` : ''}.${seq ? ' On the left, the prompt: the puzzle as the model reads it, the same at every step.' : ''}${ts ? ' The strip on top of each cell gives its type.' : ''} Move the slider or press play to watch the grid form; hover a cell for its candidates, click it to inspect the slot.`);
    const ctl = stepControls(card, S, Pd, src, slots), norm = ctl.norm;
    C.legend(card.legend, [
      {label: 'bold: clue given in the puzzle', swatch: h('span', {class: 'key sk'}, h('b', null, '7'))},
      {label: 'red with a corner mark: differs from the solution', swatch: h('span', {class: 'key sk wrong'}, '7')},
      dataRegion() !== 'all' ? {label: `grey: not one of the ${plainRegion()}`, swatch: h('span', {class: 'key sk out'}, '7')} : null,
    ].filter(Boolean));
    typeLegend(card.legend, Pd, ts);
    const gridEl = h('div', {class: `sgrid${ts ? ' typed' : ''}`, role: 'grid', 'aria-label': 'Decoded grid'});
    const cells = [];
    for (let r = 0; r < 9; r++) {
      for (let c = 0; c < 9; c++) {
        const j = 10 * r + c, el = h('div', {role: 'gridcell', dataset: ts ? {j: String(j), type: TYPES[ts.types[j]]} : {j: String(j)}});
        cells.push({el, j, base: `scell r${r} c${c}${g.kind[j] === 1 ? ' clue' : ''}`});
        gridEl.append(el);
      }
    }
    const statusEl = h('div', {class: 'sgrid-status'});
    let promptBox = null;
    if (seq) {  // the prompt is [BOS] puzzle [BOS]: cell slot j is prompt position 1 + j
      const pg = h('div', {class: 'sgrid typed prompt', role: 'img', 'aria-label': 'Prompt: the puzzle'});
      for (let r = 0; r < 9; r++) {
        for (let c = 0; c < 9; c++) {
          const k = 1 + 10 * r + c, t = Pd.prompt.tokens[k], digit = t >= 1 && t <= 9;
          pg.append(h('div', {class: `scell r${r} c${c}${digit ? ' clue' : ' pblank'}`, dataset: {p: String(k), type: 'prompt'}}, digit ? String(t) : showTok(Pd.tok(t))));
        }
      }
      pg.addEventListener('pointermove', e => { const t = e.target.closest('.scell'); if (t) tip.show(e, promptTip(Pd, +t.dataset.p)); else tip.hide(); });
      pg.addEventListener('pointerleave', () => tip.hide());
      promptBox = h('div', {class: 'sgrid-box'}, h('div', {class: 'sgrid-title'}, `Prompt (positions 0–${Pd.prompt_len - 1}: [BOS], puzzle, [BOS])`), pg);
    }
    card.body.append(ctl.bar, h('div', {class: 'sudoku-wrap'}, promptBox,
      seq ? h('div', {class: 'sgrid-box'}, h('div', {class: 'sgrid-title'}, `Generated (positions ${Pd.prompt_len}–${Pd.prompt_len + G - 1}), at step s`), gridEl) : gridEl, statusEl));
    const shown = t => (t >= 1 && t <= 9 ? String(t) : t === 0 ? '_' : t === g.sep_id ? '|' : t === 11 ? 'B' : '?');
    function cellTip(j) {
      const s = stepOf(S), k = (s - S.s0) * G + j, rows = [];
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
      rows.push({value: typeLabel(Pd, slotTypes(S, Pd)[j]).replace(/:.*/, ''), label: 'type'});
      const x = cellOf(j);
      return {title: `Row ${x.r + 1}, column ${x.c + 1} (slot ℓ = ${j}) · step ${s}`, rows,
        note: Pd.K ? 'Candidates: probability, then token. Click to inspect this slot.' : 'Click to inspect this slot.'};
    }
    function draw() {
      const s = ctl.sync(), row = (s - S.s0) * G, last = (N - 1) * G;
      let wrong = 0, changed = 0;
      for (const {el, j, base} of cells) {
        const id = tokens[row + j];
        let cls = base;
        if (!inRegion[j]) cls += ' out';
        if (id !== g.solution[j]) { cls += ' wrong'; wrong++; }
        if (s > S.s0 && tokens[row - G + j] !== id) { cls += ' changed'; changed++; }
        el.style.backgroundColor = '';
        if (inRegion[j] && !norm) {
          if (id !== tokens[last + j]) cls += ' differs';
          else if (settle[j] > s) cls += ' pending';
        } else if (inRegion[j]) {
          const t = norm(Pd.metrics[ctl.colorBy][row + j]);
          if (t != null && t >= 0) el.style.backgroundColor = norm.tint(t);  // not `background`: it would drop the type strip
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
      const q = state.problem * S.N + s - S.s0, solved = d ? !!d.correct[q] : !wrong && !badSeps.length;
      const stat = (b, text) => h('div', {class: 'sgrid-stat'}, h('b', null, b), text);
      statusEl.replaceChildren(...[  // replaceChildren, unlike h(), would print a null
        stat(solved ? 'Solved' : 'Not solved', ` at step ${s} of ${S.last}${s === 0 ? ' (the input)' : ''}`),
        stat(String(wrong), ' of 81 cells differ from the solution'),
        d && d.violations ? stat(String(d.violations[q]), ' constraint violations (missing digits in rows, columns and boxes; changed clues; misplaced separators)') : null,
        s > S.s0 ? stat(String(changed), ` of 81 cells changed since step ${s - 1}`) : null,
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

  // Tooltip rows of slot k = (s - 1) G + j: its top candidates, then every metric.
  function slotCandidateRows(S, Pd, k) {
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
    return rows;
  }

  // Maze: the decoded grid at step s, in place of the text view, with the controls, coloring
  // and candidates of the Sudoku grid. Walls are dark squares, S and G letters, path cells dots:
  // blue on the labelled shortest path, pink off it (another shortest path is also correct). A
  // blue ring is a labelled path cell left unmarked; a red corner, a cell that does not copy the
  // maze. The status beside it gives the violations and their parts.
  function renderMaze(card, {S, Pd}) {
    const N = Pd.N, G = Pd.G, g = Pd.grid, side = g.side, PATH = g.path_id;
    const {key: src, tokens, settle} = streamOf(S, Pd);
    if (!tokens || !settle) { card.skip('it has no tokens for this decoder'); return; }
    const d = S.dec[src] || null, slots = regionSlots(S, Pd), inRegion = new Uint8Array(G);
    for (const j of slots) inRegion[j] = 1;
    const seq = wholeSeq(Pd), ts = typesShown(S, Pd, slots, seq);
    card.title('Decoded maze at step $s$');
    card.sub(`The ${src === 'argmax' ? `top-1 tokens $v^{(1)}_s$ (${dsym(src)} decode)` : src === 'sample' ? `tokens sampled from $p_s$ by ${dsym(src)}` : `${dsym(src)} tokens`} at step $s$, laid out as the ${side}×${side} grid that is scored at that step. Walls are dark squares, S and G the start and the goal. A dot is a cell marked as path: blue on the labelled shortest path, pink off it (another shortest path is also correct). A blue ring is a cell of the labelled path left unmarked, and a red corner a cell that does not copy the maze${dataRegion() !== 'all' ? `; cells outside the ${plainRegion()} are grey and not colored` : ''}.${seq ? ' On the left, the prompt: the maze as the model reads it, the same at every step.' : ''}${ts ? ' The strip on top of each cell gives its type.' : ''} Move the slider or press play to watch the path form; hover a cell for its candidates, click it to inspect the slot.`);
    const ctl = stepControls(card, S, Pd, src, slots), norm = ctl.norm;
    C.legend(card.legend, [
      {label: 'wall', swatch: h('span', {class: 'key mk wall'})},
      {label: 'path, on the labelled path', swatch: h('span', {class: 'key mk pth'})},
      {label: 'path, off the labelled path', swatch: h('span', {class: 'key mk pth off'})},
      {label: 'labelled path, not marked', swatch: h('span', {class: 'key mk ring'})},
      {label: 'red corner: does not copy the maze', swatch: h('span', {class: 'key mk wrong'})},
      dataRegion() !== 'all' ? {label: `grey: not one of the ${plainRegion()}`, swatch: h('span', {class: 'key mk out'})} : null,
    ].filter(Boolean));
    typeLegend(card.legend, Pd, ts);
    const gridEl = h('div', {class: `mgrid${ts ? ' typed' : ''}`, role: 'grid', 'aria-label': 'Decoded maze', style: `--side: ${side}`});
    const cells = [];
    for (let j = 0; j < G; j++) {
      const el = h('div', {role: 'gridcell', dataset: ts ? {j: String(j), type: TYPES[ts.types[j]]} : {j: String(j)}});
      cells.push(el);
      gridEl.append(el);
    }
    const statusEl = h('div', {class: 'sgrid-status'});
    let promptBox = null;
    if (seq) {  // the prompt is the maze itself: cell slot j is prompt position j
      const pg = h('div', {class: 'mgrid typed prompt', role: 'img', 'aria-label': 'Prompt: the maze', style: `--side: ${side}`});
      for (let k = 0; k < Pd.prompt_len; k++) {
        const t = Pd.prompt.tokens[k];
        pg.append(h('div', {class: `mcell${t === 1 ? ' wall' : t === PATH ? ' pth' : ''}`, dataset: {p: String(k), type: 'prompt'}},
          t === 3 ? 'S' : t === 4 ? 'G' : t === 1 || t === 2 || t === PATH ? '' : '?'));
      }
      pg.addEventListener('pointermove', e => { const t = e.target.closest('.mcell'); if (t) tip.show(e, promptTip(Pd, +t.dataset.p)); else tip.hide(); });
      pg.addEventListener('pointerleave', () => tip.hide());
      promptBox = h('div', {class: 'sgrid-box'}, h('div', {class: 'sgrid-title'}, `Prompt (positions 0–${Pd.prompt_len - 1}: the maze)`), pg);
    }
    card.body.append(ctl.bar, h('div', {class: 'sudoku-wrap'}, promptBox,
      seq ? h('div', {class: 'sgrid-box'}, h('div', {class: 'sgrid-title'}, `Generated (positions ${Pd.prompt_len}–${Pd.prompt_len + G - 1}), at step s`), gridEl) : gridEl, statusEl));
    const unmark = t => (t === PATH ? 2 : t);  // a path cell is an open cell of the maze
    function cellTip(j) {
      const s = stepOf(S), k = (s - S.s0) * G + j, rows = slotCandidateRows(S, Pd, k);
      rows.push({sep: true});
      rows.push({value: `“${showTok(Pd.tok(tokens[k]))}”`, label: `${dplain(src)} token at this step`});
      rows.push({value: `“${showTok(Pd.tok(tokens[(N - 1) * G + j]))}”`, label: 'final token'});
      rows.push({value: `s = ${settle[j]}`, label: 'settling step'});
      rows.push({value: MAZE_CELL[g.puzzle[j]] || '?', label: 'in the maze'});
      rows.push({value: MAZE_CELL[g.solution[j]] || '?', label: 'in the labelled solution'});
      rows.push({value: typeLabel(Pd, slotTypes(S, Pd)[j]).replace(/:.*/, ''), label: 'type'});
      return {title: `Row ${Math.floor(j / side) + 1}, column ${j % side + 1} (slot ℓ = ${j}) · step ${s}`, rows,
        note: Pd.K ? 'Candidates: probability, then token. Click to inspect this slot.' : 'Click to inspect this slot.'};
    }
    function draw() {
      const s = ctl.sync(), row = (s - S.s0) * G, last = (N - 1) * G;
      let changed = 0, copyErr = 0, pathCells = 0, wrong = 0;
      for (let j = 0; j < G; j++) {
        const el = cells[j], id = tokens[row + j], onLabel = g.solution[j] === PATH;
        let cls = 'mcell', text = '';
        if (id === 1) cls += ' wall';
        else if (id === PATH) { cls += onLabel ? ' pth' : ' pth off'; pathCells++; }
        else if (id === 3) text = 'S';
        else if (id === 4) text = 'G';
        else if (id === 2) { if (onLabel) cls += ' ring'; }
        else text = '?';
        if (unmark(id) !== g.puzzle[j]) { cls += ' wrong'; copyErr++; }
        if (id !== g.solution[j]) wrong++;
        if (!inRegion[j]) cls += ' out';
        if (s > S.s0 && tokens[row - G + j] !== id) { cls += ' changed'; changed++; }
        el.style.backgroundColor = '';
        if (inRegion[j] && !norm) {
          if (id !== tokens[last + j]) cls += ' differs';
          else if (settle[j] > s) cls += ' pending';
        } else if (inRegion[j]) {
          const t = norm(Pd.metrics[ctl.colorBy][row + j]);
          if (t != null && t >= 0) el.style.backgroundColor = norm.tint(t);  // not `background`: it would drop the type strip
        }
        if (j === state.slot) cls += ' sel';
        el.className = cls;
        el.textContent = text;
      }
      const q = state.problem * S.N + s - S.s0, solved = d ? !!d.correct[q] : null;
      const stat = (b, text) => h('div', {class: 'sgrid-stat'}, h('b', null, b), text);
      statusEl.replaceChildren(...[  // replaceChildren, unlike h(), would print a null
        solved == null ? null : stat(solved ? 'Solved' : 'Not solved', ` at step ${s} of ${S.last}${s === 0 ? ' (the input)' : ''}${solved ? ': a shortest path from S to G, with the maze copied' : ''}`),
        d && d.violations ? stat(String(d.violations[q]), ' violations: cells that do not copy the maze, plus the path cells too many or too few for a shortest path, plus breaks in the path (0 exactly when solved)') : null,
        stat(String(pathCells), ` cells marked as path${g.shortest_moves != null ? `; a shortest path has ${g.shortest_moves - 1}` : ''}`),
        stat(String(copyErr), ' cells do not copy the maze'),
        stat(String(wrong), ` of ${G} cells differ from the labelled solution${d && d.exact && d.exact[q] ? ' (exact match)' : ''}`),
        s > S.s0 ? stat(String(changed), ` of ${G} cells changed since step ${s - 1}`) : null,
      ].filter(Boolean));
    }
    gridEl.addEventListener('pointermove', e => {
      const t = e.target.closest('.mcell');
      if (!t) { tip.hide(); return; }
      tip.show(e, cellTip(+t.dataset.j));
    });
    gridEl.addEventListener('pointerleave', () => tip.hide());
    gridEl.addEventListener('click', e => { const t = e.target.closest('.mcell'); if (t) set({slot: +t.dataset.j}); });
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
  // What the map views add with the whole sequence or a mix of slot types, for their subtitles.
  function mapNote(S, Pd) {
    const np = wholeSeq(Pd), ts = typesShown(S, Pd, regionSlots(S, Pd), np);
    return (np ? ' The prompt comes first, in blank columns: it is the same at every step and has no per-step data.' : '') +
      (ts ? ' The strip above the columns gives the type of each one.' : '');
  }
  // A map of one problem: a column per slot of the chosen region (with the whole sequence, the
  // prompt's positions first, blank), a row per step; a strip above the columns marks their
  // types when there is more than one.
  function slotHeatmap(card, S, Pd, opts) {
    const T = C.theme(), N = Pd.N, slots = regionSlots(S, Pd);
    if (!slots.length) { card.body.append(h('p', {class: 'skip'}, `This problem has no ${plainRegion()}.`)); return null; }
    const np = wholeSeq(Pd) ? Pd.prompt_len : 0, nx = np + slots.length;
    const ts = typesShown(S, Pd, slots, np > 0);
    typeLegend(card.legend, Pd, ts);
    const col = new Map(slots.map((j, ix) => [j, np + ix]));
    const rowH = Math.max(3, Math.min(9, 300 / N));
    const slotAxis = Pd.grid ? `Slot $\\ell$ (cell in row $r$, column $c$ is slot $${isMaze(Pd.grid) ? Pd.grid.side : 10}(r-1) + c - 1$)` : 'Slot $\\ell$ (generated position)';
    const hm = C.heatmap(card.body, {
      nx, ny: N, rowH, margin: {l: 40},
      color: (ix, iy) => (ix < np ? null : opts.color(slots[ix - np], iy)),
      band: ts ? ix => T.types[ix < np ? 0 : ts.types[slots[ix - np]]] : null,
      x: {ticks: np ? slotTicks(0, nx) : slotTicksOf(slots),
        title: np ? `Sequence position: the prompt at 0 to ${np - 1}, then slot $\\ell$ at ${np} + $\\ell$` : slotAxis},
      y: {ticks: stepTicks(S), title: 'Step $s$'},
      tip: (ix, iy) => (ix < np ? promptTip(Pd, ix) : opts.tip(slots[ix - np], iy + S.s0)),
      onClick: (ix, iy) => { if (ix >= np) set({slot: slots[ix - np], step: iy + S.s0}); },
    });
    card.marks = () => hm.setMarks({cols: state.slot != null && col.has(state.slot) ? [col.get(state.slot)] : [], rows: [rowOfStep(S)]});
    card.marks();
    return hm;
  }

  function renderTop1Map(card, {S, Pd}) {
    const T = C.theme(), N = Pd.N, G = Pd.G, {key: src, tokens: top1, settle} = streamOf(S, Pd), argmax = Pd.tokens.top1;
    if (!top1 || !settle) { card.skip('it has no tokens for this decoder'); return; }
    card.sub(String.raw`Columns are slots $\ell$, rows are steps $s$ (step ${S.s0} at the top). Color says whether the ${dsym(src)} token $y^\ell_s$ is already the final one.${mapNote(S, Pd)} Click a cell to inspect that slot.`);
    const cDiff = T.series[1], cPend = C.mix(T.surface, T.series[1], 0.3), cSet = T.cellZero;
    C.legend(card.legend, [{label: 'differs from the final token', color: cDiff, kind: 'rect'}, {label: 'final token, changes again later', color: cPend, kind: 'rect'},
      {label: 'settled: final token from here on', color: cSet, kind: 'rect'}, {label: 'selected slot and step', swatch: h('span', {class: 'key rect', style: {background: 'transparent', boxShadow: `inset 0 0 0 1.5px ${T.hl}`}})}]);
    slotHeatmap(card, S, Pd, {
      color: (j, iy) => (top1[iy * G + j] !== top1[(N - 1) * G + j] ? cDiff : settle[j] > iy + S.s0 ? cPend : cSet),
      tip: (j, s) => {
        const id = top1[(s - S.s0) * G + j], fin = top1[(N - 1) * G + j];
        const k = id !== fin ? 'differs from the final token' : settle[j] > s ? 'final token, changes again later' : 'settled';
        return {title: slotTitle(Pd, j, s), note: 'Click to inspect this slot', rows: [
          {value: `“${showTok(Pd.tok(id))}”`, label: `${dplain(src)} token at this step`, color: id !== fin ? cDiff : settle[j] > s ? cPend : cSet, kind: 'rect'},
          argmax && argmax !== top1 ? {value: `“${showTok(Pd.tok(argmax[(s - S.s0) * G + j]))}”`, label: 'top-1 token at this step'} : null,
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
    card.sub(`${msym(m)} for every ${plainOne()} $\\ell$ (columns) and step $s$ (rows) of problem ${state.problem}${norm.log ? ', on a log color scale; exact zeros in gray, undefined values blank' : ''}.${sp.note ? ' ' + sp.note : ''}${mapNote(S, Pd)}`);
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
        const v = V[(s - S.s0) * G + j];
        return {title: slotTitle(Pd, j, s), note: 'Click to inspect this slot', rows: [
          {value: Number.isFinite(v) ? fmt(v) : 'undefined', label: sp.label, color: Number.isFinite(v) ? (v === 0 && norm.log ? T.cellZero : T.seqFn(Math.max(0, norm(v)))) : null, kind: 'rect'},
          top1 ? {value: `“${showTok(Pd.tok(top1[(s - S.s0) * G + j]))}”`, label: `${dplain(src)} token at this step`} : null,
        ].filter(Boolean)};
      },
    });
  }

  function renderSlot(card, {S, Pd}) {
    const T = C.theme(), N = Pd.N, G = Pd.G, xs = S.steps;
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
    // The candidates of step row q: its TOP most likely tokens with log p above FLOOR, most likely
    // first. A zero-weight top-K entry (id -1, stored as u16 65535) has log p = -inf and fails the
    // floor, like NaN. A build that keeps fewer than TOP tokens per step shows those it has.
    const TOP = 5, FLOOR = -25, K = Pd.K;
    const top = K ? range(0, N - 1).map(q => {
      const row = [];
      for (let r = 0; r < K; r++) {
        const k = (q * G + j) * K + r, lp = Pd.topk_logp[k];
        if (lp > FLOOR) row.push({id: Pd.topk_id[k], lp});
      }
      return row.sort((a, b) => b.lp - a.lp).slice(0, TOP);
    }) : null;
    if (top) {
      // One line per token, drawn only at the steps where it is a candidate, so at most TOP at once.
      const line = new Map(), count = new Map();  // in order of first appearance
      top.forEach((row, q) => {
        for (const c of row) {
          if (!line.has(c.id)) { line.set(c.id, new Array(N).fill(NaN)); count.set(c.id, 0); }
          line.get(c.id)[q] = c.lp;
          count.set(c.id, count.get(c.id) + 1);
        }
      });
      // Color follows the token, in the palette's order: the final token first, then the others by
      // first appearance. Past the palette's hues, the tokens drawn at the fewest steps fold into a
      // gray "other" class, never a reused hue.
      const ids = [...line.keys()], NH = T.series.length, finFirst = (a, b) => (b === fin) - (a === fin);
      const keep = new Set(ids.length <= NH ? ids : ids.slice().sort((a, b) => finFirst(a, b) || count.get(b) - count.get(a)).slice(0, NH));
      const hued = ids.filter(id => keep.has(id)).sort(finFirst);  // stable: then by first appearance
      const color = new Map(hued.map((id, c) => [id, T.series[c]]));
      const colorOf = id => color.get(id) || T.muted;
      const name = id => `“${showTok(Pd.tok(id))}”${id === fin ? ' (final)' : ''}`;
      const nOther = ids.length - hued.length;
      // Gray lines first, the final token's last, so that it is drawn on top.
      const series = [...ids.filter(id => !keep.has(id)), ...hued.slice().reverse()]
        .map(id => ({key: id, name: name(id), color: colorOf(id), ys: line.get(id), dots: 'lone'}));
      const whole = S.meta && S.meta.vocab_size != null && K >= S.meta.vocab_size;
      card.body.append(rich(h('div', {class: 'small-title'}), `Log-probability $\\log p_s^\\ell(v)$ of the ${TOP} most likely tokens at each step, down to $${FLOOR}$`));
      const cell = h('div');
      card.body.append(cell);
      C.lineChart(cell, {
        legend: [...hued.map(id => ({label: name(id), color: colorOf(id), kind: 'line'})),
          ...(nOther ? [{label: `${nOther} other token${nOther > 1 ? 's' : ''}`, color: T.muted, kind: 'line'}] : [])],
        xs, height: 220, x: xSteps(S), y: {min: FLOOR, max: 0, title: '$\\log p_s^\\ell(v)$ (nats)'}, series, vlines: vl,
        tip: q => {
          const row = top[q];
          const note = row.length >= TOP ? null : row.length === K ? (whole ? null : `Only the top ${K} tokens of each step are kept.`)
            : `The other tokens have log p ≤ ${fmt(FLOOR)}.`;
          return {title: `Step s = ${xs[q]}`, note, rows: row.map(c => ({value: `${fmt(c.lp)} (p = ${fmtProb(c.lp)})`, label: name(c.id), color: colorOf(c.id)}))};
        },
      });
      card.note(`At each step, the ${TOP} most likely tokens with $\\log p_s^\\ell(v) > ${FLOOR}$ are drawn, so at most ${TOP} lines run at once: a token's line breaks at the steps where it is not among them, and a token drawn at one step alone is a dot.` +
        (K < TOP && !whole ? ` This build keeps only the top ${K} tokens of each step, so ranks ${K + 1} to ${TOP} are left blank.` : '') +
        (nOther ? ` The palette has ${NH} colors: the ${nOther} token${nOther > 1 ? 's' : ''} drawn at the fewest steps ${nOther > 1 ? 'are' : 'is'} gray; hover for ${nOther > 1 ? 'their names' : 'its name'}.` : ''));
    }
    const grid = h('div', {class: 'smalls'});
    card.body.append(grid);
    for (const m of S.metricKeys) {
      const V = Pd.metrics[m];
      if (!V) continue;
      const sp = mspec(m), ys = xs.map(s => V[(s - S.s0) * G + j]);
      const cell = h('div');
      grid.append(cell);
      cell.append(rich(h('div', {class: 'small-title'}), `${sp.label}${sp.tex ? ': ' + msym(m) : ''}${munit(m)}`));
      C.lineChart(cell, {
        xs, height: 110, margin: {t: 8, b: 26}, x: {ticks: 'int', min: S.s0, max: S.last},
        y: sp.scale === 'log' ? {type: 'log', zeroLane: true} : {min: sp.range ? sp.range[0] : null, max: sp.range ? sp.range[1] : null},
        series: [{key: m, name: sp.label, color: T.series[0], ys, dots: N <= 64}], vlines: settle ? [{x: settle[j]}] : [],
      });
    }
    // Row q is step s = s0 + q. The chart's candidates: token and log p of ranks 1..TOP, blank where
    // the chart draws none.
    const mks = S.metricKeys.filter(m => Pd.metrics[m]);
    const candCols = top ? range(1, TOP).flatMap(r => [`top-${r} token`, `top-${r} log p`]) : ['top-1 token'];
    const candOf = q => (top ? range(0, TOP - 1).flatMap(r => (top[q][r] ? [showTok(Pd.tok(top[q][r].id)), top[q][r].lp] : [null, null]))
      : [Pd.tokens.top1 ? showTok(Pd.tok(Pd.tokens.top1[q * G + j])) : null]);
    card.setTable(() => ({name: `slot${j}_problem${state.problem}`, columns: ['step', `${dplain(src)} token`, ...candCols, ...mks],
      rows: xs.map((s, q) => [s, dtok ? showTok(Pd.tok(dtok[q * G + j])) : null, ...candOf(q), ...mks.map(m => Pd.metrics[m][q * G + j])])}));
  }

  // ---------------------------------------------------------------- grid tasks: wrong cells and violations
  function renderGridCounts(card, {S}) {
    const T = C.theme(), N = S.N, P = S.P, xs = S.steps, d = S.dec[state.decoder], ui = taskUI(S);
    if (!d || !d.wrong_cells) { card.skip(`it has no wrong-cell counts for the ${dplain(state.decoder)} decoder`); return; }
    const maze = S.task === 'maze';
    card.sub(maze
      ? `One line per problem, for the ${dsym(state.decoder)} decode at each step. Left: cells that differ from the labelled solution (needs the label, and counts another shortest path as different). Right: violations of the decoded grid, which a sampler can check from the maze alone: cells that do not copy the maze, plus the path cells too many or too few for a shortest path, plus breaks in the path. The violations are 0 exactly when the grid is solved. Click a line to open that problem.`
      : `One line per problem, for the ${dsym(state.decoder)} decode at each step. Left: cells that differ from the solution (needs the solution). Right: constraint violations of the decoded grid, which a sampler can check without the solution: the digits missing from each row, column and box, plus changed clues and misplaced row separators. Both are 0 exactly when the grid is solved. Click a line to open that problem.`);
    C.legend(card.legend, [{label: 'one problem', color: T.series[0], kind: 'thin'}, {label: 'median over problems', color: T.series[0], kind: 'thick'},
      {label: `problem ${state.problem} (selected)`, color: T.ink1, kind: 'line'}]);
    const box = h('div', {class: 'facets'});
    card.body.append(box);
    const lines = {};
    for (const [key, title, ytitle] of [['wrong_cells', `Cells that differ from ${ui.against || 'the solution'}`, `Wrong cells (of ${ui.cells || S.J})`],
      ['violations', maze ? 'Violations (no label needed)' : 'Constraint violations (no solution needed)', 'Violations']]) {
      const A = d[key];
      if (!A) continue;
      const cell = h('div');
      box.append(cell);
      cell.append(h('div', {class: 'facet-title'}, title));
      const ls = lines[key] = range(0, P - 1).map(i => ({key: i, ys: rowOf(A, i, N)}));
      const med = xs.map((s, k) => median(ls.map(l => l.ys[k])));
      const sel = ls[state.problem];
      C.lineChart(cell, {
        xs, height: 230, x: xSteps(S), y: {min: 0, title: ytitle},
        series: [{key: 'med', name: 'median over problems', color: T.series[0], ys: med, width: 2.5},
          {key: 'sel', name: `problem ${state.problem}`, color: T.ink1, ys: sel.ys, width: 2}],
        background: {lines: ls, color: T.series[0], alpha: 0.3, onClick: i => set({problem: i}),
          tip: (i, q) => ({title: `Problem ${i} · step ${xs[q]}`, note: 'Click to open this problem', rows: [
            {value: String(ls[i].ys[q]), label: lc(ytitle)}, {value: d.correct[i * N + q] ? 'solved' : 'not solved', label: 'at this step'}]})},
        tip: q => ({title: `Step s = ${xs[q]}`, rows: [{value: fmt(med[q]), label: 'median over problems', color: T.series[0]},
          {value: String(sel.ys[q]), label: `problem ${state.problem}`, color: T.ink1}]}),
      });
    }
    card.setTable(() => ({name: `grid_counts_${state.decoder}`, columns: ['problem', 'step', 'wrong cells', 'violations', 'correct'],
      rows: range(0, P - 1).flatMap(i => xs.map((s, k) => [i, s, lines.wrong_cells ? lines.wrong_cells[i].ys[k] : null,
        lines.violations ? lines.violations[i].ys[k] : null, d.correct[i * N + k]]))}));
  }

  // ---------------------------------------------------------------- compare
  function cmpX(c) {
    return c.S.steps.map(s => (state.xmode === 'progress' ? s / c.S.last : s));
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
      const R = regionsOf(c.S, m), reg = R[dataRegion()] ? dataRegion() : regionsOfExp(c.entry).find(r => R[r]);
      if (!reg) { skipped.push(c); continue; }
      if (reg !== dataRegion()) other.push(`${expShort(c.entry)}: ${REGION[reg] ? REGION[reg].short : reg}`);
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
        h('pre', null, '.venv/bin/python scripts/build_dashboard.py')], true);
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
