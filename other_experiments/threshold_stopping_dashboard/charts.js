/* LAW trajectory dashboard: a small chart toolkit (SVG + canvas, no dependencies).
   Exposes window.LawCharts: DOM and math-text helpers, number formats, scales, a tooltip,
   and three chart forms (line, bar, heatmap) plus legends. Every color is read from the
   CSS tokens in style.css, so the light and dark themes come from one place. */
(function () {
  'use strict';
  const SVGNS = 'http://www.w3.org/2000/svg';

  // ---------------------------------------------------------------- DOM helpers
  function h(tag, attrs, ...kids) {
    const e = document.createElement(tag);
    if (attrs) {
      for (const k of Object.keys(attrs)) {
        const v = attrs[k];
        if (v == null || v === false) continue;
        if (k === 'class') e.className = v;
        else if (k === 'text') e.textContent = v;
        else if (k === 'style') {
          if (typeof v === 'string') e.style.cssText = v; else Object.assign(e.style, v);
        } else if (k === 'dataset') Object.assign(e.dataset, v);
        else if (k.startsWith('on') && typeof v === 'function') e.addEventListener(k.slice(2), v);
        else if (k === 'value') e.value = v;
        else e.setAttribute(k, v === true ? '' : String(v));
      }
    }
    for (const c of kids.flat(Infinity)) {
      if (c == null || c === false) continue;
      e.append(c instanceof Node ? c : document.createTextNode(String(c)));
    }
    return e;
  }

  function svg(tag, attrs, parent) {
    const e = document.createElementNS(SVGNS, tag);
    if (attrs) for (const k of Object.keys(attrs)) if (attrs[k] != null) e.setAttribute(k, attrs[k]);
    if (parent) parent.appendChild(e);
    return e;
  }

  // ---------------------------------------------------------------- theme
  let themeCache = null;
  function hexToRgb(hex) {
    const m = /^#?([0-9a-f]{6})$/i.exec(String(hex).trim());
    if (!m) return [128, 128, 128];
    const n = parseInt(m[1], 16);
    return [(n >> 16) & 255, (n >> 8) & 255, n & 255];
  }
  function rgbStr(c) { return `rgb(${Math.round(c[0])},${Math.round(c[1])},${Math.round(c[2])})`; }
  // a, b: hex colors; t = 0 gives a, t = 1 gives b
  function mix(a, b, t) {
    const x = hexToRgb(a), y = hexToRgb(b);
    return rgbStr([0, 1, 2].map(i => x[i] + (y[i] - x[i]) * t));
  }
  function alpha(hex, a) { const c = hexToRgb(hex); return `rgba(${c[0]},${c[1]},${c[2]},${a})`; }
  // Sequential ramp: t in [0, 1] -> color, from a list of hex stops (light -> dark in light mode).
  function ramp(stops) {
    const rgb = stops.map(hexToRgb);
    const lut = new Array(256);
    for (let i = 0; i < 256; i++) {
      const t = (i / 255) * (rgb.length - 1);
      const k = Math.min(rgb.length - 2, Math.floor(t));
      const f = t - k;
      lut[i] = rgbStr([0, 1, 2].map(c => rgb[k][c] + (rgb[k + 1][c] - rgb[k][c]) * f));
    }
    const fn = t => lut[Math.max(0, Math.min(255, Math.round((Number.isFinite(t) ? t : 0) * 255)))];
    fn.css = () => `linear-gradient(to right, ${stops.join(', ')})`;
    return fn;
  }
  function theme() {
    if (themeCache) return themeCache;
    const cs = getComputedStyle(document.documentElement);
    const v = n => cs.getPropertyValue(n).trim();
    const seq = v('--seq').split(',').map(s => s.trim()).filter(Boolean);
    themeCache = {
      page: v('--page'), surface: v('--surface'), surface2: v('--surface-2'),
      ink1: v('--ink-1'), ink2: v('--ink-2'), muted: v('--muted'), grid: v('--grid'), axis: v('--axis'),
      series: [1, 2, 3, 4, 5, 6, 7, 8].map(i => v('--s' + i)),
      good: v('--good'), critical: v('--critical'), warning: v('--warning'), serious: v('--serious'),
      cellNeutral: v('--cell-neutral'), cellZero: v('--cell-zero'), hl: v('--hl'),
      types: ['--type-prompt', '--type-content', '--type-copy', '--type-tail'].map(v),  // slot types (app.js TYPES)
      onFill: '#ffffff', seq, seqFn: ramp(seq),
    };
    return themeCache;
  }
  function resetTheme() { themeCache = null; }

  // ---------------------------------------------------------------- math text (KaTeX)
  const TEX_SUBS = [
    [/\\(?:left|right|bigl|bigr|big|Big|displaystyle)/g, ''],
    [/\\(?:,|;|!|quad|qquad)/g, ' '], [/\\ /g, ' '],
    [/\\(?:mathrm|operatorname|text|mathbf|mathit)\{([^{}]*)\}/g, '$1'],
    [/\\[dt]?frac12/g, '½'], [/\\[dt]?frac\{([^{}]*)\}\{([^{}]*)\}/g, '$1/$2'],
    [/\\hat\s*\{?p\}?/g, 'p̂'], [/\\ell/g, 'ℓ'], [/\\eta/g, 'η'], [/\\Delta/g, 'Δ'],
    [/\\theta/g, 'θ'], [/\\sigma/g, 'σ'], [/\\alpha/g, 'α'], [/\\rho/g, 'ρ'], [/\\tau/g, 'τ'],
    [/\\sum/g, '∑'], [/\\log/g, 'log'], [/\\exp/g, 'exp'], [/\\max/g, 'max'], [/\\min/g, 'min'],
    [/\\arg/g, 'arg'], [/\\leq?/g, '≤'], [/\\geq?/g, '≥'], [/\\neq?/g, '≠'], [/\\in(?![a-z])/g, '∈'],
    [/\\cdot/g, '·'], [/\\times/g, '×'], [/\\l?dots/g, '…'], [/\\to/g, '→'], [/\\approx/g, '≈'],
    [/\\[lr]?vert/g, '|'], [/\\Vert/g, '‖'], [/\\infty/g, '∞'], [/\\mid/g, '|'],
  ];
  function texFallback(src) {
    let s = String(src);
    for (const [re, r] of TEX_SUBS) s = s.replace(re, r);
    const nodes = [];
    let buf = '', i = 0;
    const flush = () => { if (buf) { nodes.push(document.createTextNode(buf)); buf = ''; } };
    while (i < s.length) {
      const c = s[i];
      if ((c === '_' || c === '^') && i + 1 < s.length) {
        let body;
        if (s[i + 1] === '{') {
          let depth = 0, j = i + 1;
          for (; j < s.length; j++) {
            if (s[j] === '{') depth++;
            else if (s[j] === '}' && --depth === 0) break;
          }
          body = s.slice(i + 2, j);
          i = j + 1;
        } else { body = s[i + 1]; i += 2; }
        flush();
        nodes.push(h(c === '_' ? 'sub' : 'sup', null, body.replace(/[{}\\]/g, '')));
        continue;
      }
      if (c !== '{' && c !== '}' && c !== '\\') buf += c;
      i++;
    }
    flush();
    return nodes;
  }
  function tex(el, src, display) {
    el.dataset.tex = src;
    if (display) el.dataset.display = '1';
    if (window.katex) {
      try {
        window.katex.render(src, el, {throwOnError: false, displayMode: !!display, strict: 'ignore'});
        el.classList.remove('tex-fallback');
        return el;
      } catch (e) { /* fall back below */ }
    }
    el.replaceChildren(...texFallback(src));
    el.classList.add('tex-fallback');
    return el;
  }
  // Text with $...$ math segments. Only for strings we author: data strings use textContent.
  function rich(el, str) {
    el.replaceChildren();
    if (str == null) return el;
    for (const part of String(str).split(/(\$[^$]+\$)/g)) {
      if (!part) continue;
      if (part.length > 2 && part[0] === '$' && part[part.length - 1] === '$') {
        el.append(tex(h('span', {class: 'm'}), part.slice(1, -1)));
      } else el.append(document.createTextNode(part));
    }
    return el;
  }
  function rerenderTex() {
    document.querySelectorAll('[data-tex]').forEach(el => tex(el, el.dataset.tex, el.dataset.display));
  }

  // ---------------------------------------------------------------- number formats
  const SUP = {'-': '⁻', '0': '⁰', '1': '¹', '2': '²', '3': '³', '4': '⁴', '5': '⁵', '6': '⁶', '7': '⁷', '8': '⁸', '9': '⁹'};
  const sup = n => String(n).split('').map(c => SUP[c] || c).join('');
  function fmt(v, digits = 3) {
    if (v == null || Number.isNaN(v)) return '–';
    if (v === 0) return '0';
    if (!Number.isFinite(v)) return v > 0 ? '∞' : '−∞';
    const a = Math.abs(v);
    if (a >= 1e5 || a < 1e-3) {
      const [m, e] = v.toExponential(Math.max(0, digits - 1)).split('e');
      return `${m.replace('-', '−')}×10${sup(+e)}`;
    }
    return String(Number(v.toPrecision(digits))).replace('-', '−');
  }
  function pct(v, d = 1) {
    if (v == null || Number.isNaN(v)) return '–';
    return (v * 100).toFixed(d) + '%';
  }
  function logLabel(k) {
    if (k === 0) return '1';
    if (k === 1) return '10';
    if (k === 2) return '100';
    if (k === -1) return '0.1';
    if (k === -2) return '0.01';
    return '10' + sup(k);
  }

  // ---------------------------------------------------------------- scales and ticks
  function niceNum(x) {
    if (!(x > 0)) return 1;
    const e = Math.floor(Math.log10(x));
    const f = x / 10 ** e;
    const m = f <= 1 ? 1 : f <= 2 ? 2 : f <= 2.5 ? 2.5 : f <= 5 ? 5 : 10;
    return m * 10 ** e;
  }
  function niceTicks(lo, hi, n = 5) {
    if (!(hi > lo)) return [lo];
    const step = niceNum((hi - lo) / Math.max(1, n));
    const out = [];
    for (let v = Math.ceil(lo / step - 1e-9) * step; v <= hi + step * 1e-9; v += step) out.push(+v.toFixed(10));
    return out;
  }
  // Integer ticks on [lo, hi], always including lo (steps start at 1, slots at 0).
  function intTicks(lo, hi, n = 8) {
    const st = Math.max(1, Math.round(niceNum(Math.max(1, hi - lo) / n)));
    const out = [];
    for (let v = Math.ceil(lo / st) * st; v <= hi; v += st) out.push(v);
    if (!out.length || out[0] - lo >= st / 2) out.unshift(lo);
    else out[0] = lo;
    return out;
  }
  function linear(d0, d1, r0, r1) {
    const k = (r1 - r0) / ((d1 - d0) || 1);
    const f = v => r0 + (v - d0) * k;
    f.invert = p => d0 + (p - r0) / k;
    f.type = 'linear';
    f.domain = [d0, d1];
    return f;
  }
  // Log scale on [lo, hi] (powers of ten). With zeroLane, exact zeros get their own lane
  // below the axis, separated by a gap, as NOTATION.md §5 asks ("plot zeros separately").
  function logz(lo, hi, top, bottom, zeroLane) {
    const lane = zeroLane ? 16 : 0, gap = zeroLane ? 10 : 0;
    const l0 = Math.log10(lo), l1 = Math.log10(hi), span = (l1 - l0) || 1;
    const yb = bottom - lane - gap;
    const f = v => {
      if (v > 0) return yb - ((Math.min(Math.max(Math.log10(v), l0), l1) - l0) / span) * (yb - top);
      return zeroLane && v === 0 ? bottom - lane / 2 : NaN;
    };
    f.type = 'log';
    f.zeroY = zeroLane ? bottom - lane / 2 : null;
    f.ticks = () => {
      const k0 = Math.ceil(l0 - 1e-9), k1 = Math.floor(l1 + 1e-9);
      const every = Math.max(1, Math.ceil((k1 - k0 + 1) / 6));
      const out = [];
      for (let k = k1; k >= k0; k -= every) out.push({v: 10 ** k, label: logLabel(k)});
      if (zeroLane) out.push({v: 0, label: '0'});
      return out;
    };
    return f;
  }

  // ---------------------------------------------------------------- tooltip
  const tip = (() => {
    let node = null;
    const el = () => {
      if (!node) { node = h('div', {class: 'tip', role: 'tooltip'}); document.body.append(node); }
      return node;
    };
    // content: {title, rows: [{value, label, color, kind: 'line'|'rect'|'dot', rich}], note}
    function show(pos, content) {
      if (!content) { hide(); return; }
      const n = el();
      n.replaceChildren();
      if (content.title) n.append(h('div', {class: 'tip-title'}, content.title));
      for (const r of content.rows || []) {
        if (r.sep) { n.append(h('div', {class: 'tip-sep'})); continue; }
        const lab = h('span', {class: 'tip-lab'});
        if (r.rich) rich(lab, r.label); else lab.textContent = r.label == null ? '' : r.label;
        const val = h('span', {class: 'tip-val' + (r.mono ? ' mono' : '')});
        val.textContent = r.value == null ? '' : r.value;
        n.append(h('div', {class: 'tip-row'},
          h('span', {class: 'tip-key ' + (r.kind || 'line'), style: r.color ? {background: r.color} : {visibility: 'hidden'}}),
          val, lab));
      }
      if (content.note) n.append(h('div', {class: 'tip-note'}, content.note));
      n.style.display = 'block';
      move(pos);
    }
    function move(pos) {
      const n = el(), pad = 14, r = n.getBoundingClientRect();
      let x = pos.clientX + pad, y = pos.clientY + pad;
      if (x + r.width > window.innerWidth - 8) x = pos.clientX - r.width - pad;
      if (y + r.height > window.innerHeight - 8) y = pos.clientY - r.height - pad;
      n.style.left = Math.max(4, x) + 'px';
      n.style.top = Math.max(4, y) + 'px';
    }
    function hide() { if (node) node.style.display = 'none'; }
    return {show, move, hide};
  })();
  function centerOf(el) { const r = el.getBoundingClientRect(); return {clientX: r.left + r.width / 2, clientY: r.top + 8}; }

  // ---------------------------------------------------------------- legends
  // items: [{label, color, kind: 'line'|'thin'|'rect'|'dot'|'bar', rich, swatch}]
  function legend(container, items) {
    const box = h('div', {class: 'legend-items'});
    for (const it of items) {
      const lab = h('span', {class: 'legend-lab'});
      if (it.rich) rich(lab, it.label); else lab.textContent = it.label;
      const key = it.swatch || h('span', {class: 'key ' + (it.kind || 'line'), style: {background: it.color, borderColor: it.color}});
      box.append(h('span', {class: 'legend-item'}, key, lab));
    }
    container.append(box);
    return box;
  }
  // Sequential color legend. o: {fn, title, ticks: [{t, label}], extras: [{color, label}]}
  function colorBar(container, o) {
    const bar = h('span', {class: 'cbar-bar', style: {background: rampCss(o.fn)}});
    const ticks = h('span', {class: 'cbar-ticks'});
    for (const t of o.ticks || []) {
      // End labels align inward so they never spill onto the title or past the bar.
      const shift = t.t <= 0.04 ? '0' : t.t >= 0.96 ? '-100%' : '-50%';
      ticks.append(h('span', {class: 'cbar-tick', style: {left: (t.t * 100).toFixed(2) + '%', transform: `translateX(${shift})`}}, t.label));
    }
    const title = h('span', {class: 'cbar-title'});
    rich(title, o.title || '');
    const box = h('span', {class: 'cbar'}, title, h('span', {class: 'cbar-scale'}, bar, ticks));
    for (const x of o.extras || []) {
      box.append(h('span', {class: 'legend-item'}, h('span', {class: 'key rect', style: {background: x.color}}), h('span', {class: 'legend-lab'}, x.label)));
    }
    container.append(box);
    return box;
  }
  function rampCss(fn) {
    const stops = [];
    for (let i = 0; i <= 16; i++) stops.push(`${fn(i / 16)} ${(i / 16 * 100).toFixed(1)}%`);
    return `linear-gradient(to right, ${stops.join(', ')})`;
  }

  // ---------------------------------------------------------------- chart frame
  // A chart is an SVG (axes, lines, hover layer) over an optional canvas (dense marks).
  function frame(container, o) {
    const W = Math.max(240, Math.floor(container.clientWidth || 600));
    const m = Object.assign({l: 52, r: 16, t: 24, b: 34}, o.margin || {});
    const H = Math.round(o.height + m.t + m.b);
    const wrap = h('div', {class: 'chart', style: {height: H + 'px'}});
    container.append(wrap);
    let canvas = null, ctx = null;
    if (o.canvas) {
      const dpr = window.devicePixelRatio || 1;
      canvas = h('canvas', {width: Math.round(W * dpr), height: Math.round(H * dpr), style: {width: W + 'px', height: H + 'px'}});
      wrap.append(canvas);
      ctx = canvas.getContext('2d');
      ctx.scale(dpr, dpr);
    }
    const root = svg('svg', {width: W, height: H, viewBox: `0 0 ${W} ${H}`, class: 'chart-svg', role: 'img', 'aria-label': o.label || 'chart'});
    wrap.append(root);
    if (o.yTitle) wrap.append(rich(h('div', {class: 'axis-title y', style: {left: '0px'}}), o.yTitle));
    if (o.xTitle) wrap.append(rich(h('div', {class: 'axis-title x', style: {right: m.r + 'px'}}), o.xTitle));
    return {wrap, svg: root, canvas, ctx, W, H, m, x0: m.l, x1: W - m.r, y0: m.t, y1: H - m.b};
  }
  // SVG text with simple subscripts: "η_raw" or "x_{s-1}".
  function svgLabel(textEl, str) {
    const parts = String(str).split(/(_\{[^}]*\}|_[A-Za-z0-9]+)/g);
    for (const p of parts) {
      if (!p) continue;
      if (p[0] === '_') {
        const t = svg('tspan', {'baseline-shift': 'sub', 'font-size': '78%'}, textEl);
        t.textContent = p.replace(/^_\{?|\}$/g, '');
      } else {
        const t = svg('tspan', null, textEl);
        t.textContent = p;
      }
    }
    return textEl;
  }
  function drawXAxis(f, X, ticks) {
    const g = svg('g', {class: 'axis'}, f.svg);
    svg('line', {x1: f.x0, x2: f.x1, y1: f.y1 + 0.5, y2: f.y1 + 0.5, class: 'baseline'}, g);
    for (const t of ticks) {
      const x = Math.round(X(t.v)) + 0.5;
      if (!Number.isFinite(x)) continue;
      svg('line', {x1: x, x2: x, y1: f.y1, y2: f.y1 + 4, class: 'tick'}, g);
      svg('text', {x, y: f.y1 + 16, 'text-anchor': 'middle'}, g).textContent = t.label;
    }
  }
  function drawYAxis(f, Y, ticks) {
    const g = svg('g', {class: 'axis'}, f.svg);
    for (const t of ticks) {
      const y = Math.round(Y(t.v)) + 0.5;
      if (!Number.isFinite(y)) continue;
      svg('line', {x1: f.x0, x2: f.x1, y1: y, y2: y, class: 'grid'}, g);
      svg('text', {x: f.x0 - 6, y, dy: '0.32em', 'text-anchor': 'end'}, g).textContent = t.label;
    }
  }
  function pathD(xs, ys, X, Y) {
    let d = '', pen = false;
    for (let i = 0; i < ys.length; i++) {
      const x = X(xs[i]), y = Y(ys[i]);
      if (!Number.isFinite(x) || !Number.isFinite(y) || ys[i] == null) { pen = false; continue; }
      d += (pen ? 'L' : 'M') + x.toFixed(1) + ',' + y.toFixed(1);
      pen = true;
    }
    return d;
  }
  function nearestIndex(xs, v) {
    let best = 0, bd = Infinity;
    for (let i = 0; i < xs.length; i++) { const d = Math.abs(xs[i] - v); if (d < bd) { bd = d; best = i; } }
    return best;
  }
  function eachFinite(arrays, fn) {
    for (const a of arrays) if (a) for (let i = 0; i < a.length; i++) { const v = a[i]; if (v != null && Number.isFinite(v)) fn(v); }
  }

  // ---------------------------------------------------------------- line chart
  /* spec: {height, margin, xs, x: {min, max, title, ticks: 'int'|[{v,label}], fmt},
       y: {type: 'linear'|'log', min, max, title, percent, fmt, zeroLane},
       series: [{key, name, color, ys, xs, width, opacity, label, dots}] (dots: true marks every
         point, 'lone' only the points with no drawn neighbour, which draw no line),
       bands: [{lo, hi, color, opacity}],
       background: {lines: [{key, ys}], color, alpha, tip(key, i), onClick(key)},
       markers: [{x, y, color, r}], hlines: [{y, label}], vlines: [{x, label}] (also x.marks: the same,
       set on the axis, e.g. where a run's time conditioning changes),
       tip(i) -> {title, rows} (crosshair readout; default lists every series),
       directLabels, legend: [items], onClickX(x)} */
  function lineChart(container, spec) {
    const T = theme();
    if (spec.legend && spec.legend.length) {
      const lg = h('div', {class: 'legend'});
      legend(lg, spec.legend);
      container.append(lg);
    }
    const series = spec.series || [];
    const bg = spec.background && spec.background.lines && spec.background.lines.length ? spec.background : null;
    // Shared x positions; series with their own xs (other step counts) snap to the nearest one.
    const xs = spec.xs || [...new Set(series.flatMap(s => Array.from(s.xs || [])))].sort((a, b) => a - b);
    const wantLabels = spec.directLabels && series.length >= 1 && series.length <= 4;
    const f = frame(container, {
      height: spec.height || 220,
      margin: Object.assign({r: wantLabels ? 92 : 16}, spec.margin || {}),
      xTitle: spec.x.title, yTitle: spec.y.title, canvas: !!bg, label: spec.label,
    });
    // x
    let xmin = spec.x.min, xmax = spec.x.max;
    if (xmin == null || xmax == null) {
      let lo = Infinity, hi = -Infinity;
      eachFinite([xs, ...series.map(s => s.xs)], v => { lo = Math.min(lo, v); hi = Math.max(hi, v); });
      if (xmin == null) xmin = lo;
      if (xmax == null) xmax = hi;
    }
    if (!(xmax > xmin)) xmax = xmin + 1;
    const X = linear(xmin, xmax, f.x0, f.x1);
    // y
    const isLog = spec.y.type === 'log';
    const ysAll = [...series.map(s => s.ys), ...(spec.bands || []).flatMap(b => [b.lo, b.hi]),
      ...(bg ? bg.lines.map(l => l.ys) : []), (spec.markers || []).map(m => m.y)];
    let lo = Infinity, hi = -Infinity, anyZero = false;
    eachFinite(ysAll, v => {
      if (isLog) { if (v > 0) { lo = Math.min(lo, v); hi = Math.max(hi, v); } else if (v === 0) anyZero = true; }
      else { lo = Math.min(lo, v); hi = Math.max(hi, v); }
    });
    let Y, yTicks;
    if (isLog) {
      let a = spec.y.min != null ? spec.y.min : (Number.isFinite(lo) ? lo : 1e-3);
      let b = spec.y.max != null ? spec.y.max : (Number.isFinite(hi) ? hi : 1);
      a = 10 ** Math.floor(Math.log10(a) + 1e-9);
      b = 10 ** Math.ceil(Math.log10(b) - 1e-9);
      if (!(b > a)) b = a * 10;
      Y = logz(a, b, f.y0, f.y1, spec.y.zeroLane !== false && anyZero);
      yTicks = Y.ticks();
    } else {
      const dataLo = Number.isFinite(lo) ? lo : 0;
      let a = spec.y.min != null ? spec.y.min : (spec.y.zero === false ? dataLo : Math.min(0, dataLo));
      let b = spec.y.max != null ? spec.y.max : (Number.isFinite(hi) ? hi : 1);
      if (!(b > a)) b = a + 1;
      if (spec.y.max == null || spec.y.min == null) {
        const st = niceNum((b - a) / 5);
        if (spec.y.min == null) a = Math.floor(a / st + 1e-9) * st;
        if (spec.y.max == null) b = Math.ceil(b / st - 1e-9) * st;
      }
      Y = linear(a, b, f.y1, f.y0);
      const yf = spec.y.percent ? (v => (v * 100).toFixed(Math.abs(b - a) < 0.05 ? 1 : 0) + '%') : (spec.y.fmt || (v => fmt(v)));
      yTicks = niceTicks(a, b, 5).map(v => ({v, label: yf(v)}));
    }
    drawYAxis(f, Y, yTicks);
    if (isLog && Y.zeroY != null) {
      svg('line', {x1: f.x0 - 4, x2: f.x0 + 4, y1: Y.zeroY - 9, y2: Y.zeroY - 13, class: 'break'}, f.svg);
    }
    const xTicks = spec.x.ticks === 'int' || !spec.x.ticks
      ? (spec.x.ticks === 'int' ? intTicks(Math.round(xmin), Math.round(xmax)) : niceTicks(xmin, xmax, 6)).map(v => ({v, label: (spec.x.fmt || String)(v)}))
      : spec.x.ticks;
    drawXAxis(f, X, xTicks);
    // reference lines
    for (const r of spec.hlines || []) {
      const y = Math.round(Y(r.y)) + 0.5;
      if (!Number.isFinite(y)) continue;
      svg('line', {x1: f.x0, x2: f.x1, y1: y, y2: y, class: 'ref'}, f.svg);
      if (r.label) svg('text', {x: f.x0 + 4, y: y - 4, class: 'ref-label'}, f.svg).textContent = r.label;
    }
    for (const r of [...(spec.vlines || []), ...((spec.x && spec.x.marks) || [])]) {
      const x = Math.round(X(r.x)) + 0.5;
      if (!Number.isFinite(x)) continue;
      svg('line', {x1: x, x2: x, y1: f.y0, y2: f.y1, class: 'ref'}, f.svg);
      if (r.label) svg('text', {x: x + 4, y: f.y0 + 10, class: 'ref-label'}, f.svg).textContent = r.label;
    }
    // bands
    for (const b of spec.bands || []) {
      let d = '';
      let seg = [];
      const flushSeg = () => {
        if (seg.length > 1) {
          d += 'M' + seg.map(i => `${X(xs[i]).toFixed(1)},${Y(b.hi[i]).toFixed(1)}`).join('L');
          d += 'L' + seg.slice().reverse().map(i => `${X(xs[i]).toFixed(1)},${Y(b.lo[i]).toFixed(1)}`).join('L') + 'Z';
        }
        seg = [];
      };
      for (let i = 0; i < xs.length; i++) {
        if (Number.isFinite(Y(b.lo[i])) && Number.isFinite(Y(b.hi[i]))) seg.push(i); else flushSeg();
      }
      flushSeg();
      svg('path', {d, fill: b.color, 'fill-opacity': b.opacity == null ? 0.12 : b.opacity, stroke: 'none'}, f.svg);
    }
    // background lines (canvas)
    if (bg) {
      const ctx = f.ctx;
      ctx.lineWidth = bg.width || 1;
      ctx.lineJoin = 'round';
      ctx.strokeStyle = alpha(bg.color || T.series[0], bg.alpha == null ? 0.3 : bg.alpha);
      for (const l of bg.lines) {
        const lx = l.xs || xs;
        ctx.beginPath();
        let pen = false;
        for (let i = 0; i < l.ys.length; i++) {
          const x = X(lx[i]), y = Y(l.ys[i]);
          if (!Number.isFinite(y) || l.ys[i] == null) { pen = false; continue; }
          if (pen) ctx.lineTo(x, y); else ctx.moveTo(x, y);
          pen = true;
        }
        ctx.stroke();
      }
    }
    // series
    for (const s of series) {
      const d = pathD(s.xs || xs, s.ys, X, Y);
      if (!d) continue;
      svg('path', {d, class: 'series', stroke: s.color, 'stroke-width': s.width || 2, 'stroke-opacity': s.opacity == null ? 1 : s.opacity, fill: 'none'}, f.svg);
      if (s.dots) {
        // dots: true marks every point; 'lone' only the points that draw no line (no drawn
        // neighbour), sized to the step spacing and without the surface ring when small, so that
        // a dense chart shows them without blotting out the lines.
        const sx = s.xs || xs, lone = s.dots === 'lone';
        const yAt = i => (s.ys[i] == null ? NaN : Y(s.ys[i]));
        const r = lone ? Math.max(1.25, Math.min(3, (f.x1 - f.x0) / Math.max(1, sx.length - 1) / 2)) : 3;
        for (let i = 0; i < s.ys.length; i++) {
          const x = X(sx[i]), y = lone ? yAt(i) : Y(s.ys[i]);
          if (!Number.isFinite(x) || !Number.isFinite(y)) continue;
          if (lone && (Number.isFinite(yAt(i - 1)) || Number.isFinite(yAt(i + 1)))) continue;
          svg('circle', {cx: x, cy: y, r, fill: s.color, class: r < 2.5 ? 'dot bare' : 'dot'}, f.svg);
        }
      }
    }
    // Markers: filled dots, or rings ({ring: true}) drawn in their color with no fill.
    for (const mk of spec.markers || []) {
      const x = X(mk.x), y = Y(mk.y);
      if (!Number.isFinite(x) || !Number.isFinite(y)) continue;
      if (mk.ring) svg('circle', {cx: x, cy: y, r: mk.r || 4, stroke: mk.color || T.ink1, class: 'ring'}, f.svg);
      else svg('circle', {cx: x, cy: y, r: mk.r || 4, fill: mk.color || T.ink1, class: 'dot'}, f.svg);
    }
    // direct labels at the line ends, dropped if any two collide (legend + tooltip carry them)
    if (wantLabels) {
      const ends = [];
      for (const s of series) {
        if (s.label === false) continue;
        const sx = s.xs || xs;
        for (let i = s.ys.length - 1; i >= 0; i--) {
          const y = Y(s.ys[i]);
          if (Number.isFinite(y) && s.ys[i] != null) { ends.push({s, y, x: X(sx[i])}); break; }
        }
      }
      ends.sort((a, b) => a.y - b.y);
      const clash = ends.some((e, k) => k && e.y - ends[k - 1].y < 13);
      if (!clash) for (const e of ends) svgLabel(svg('text', {x: f.x1 + 6, y: e.y, dy: '0.32em', class: 'end-label'}, f.svg), e.s.short || e.s.name);
    }
    // hover: crosshair readout, or the nearest background line
    const hov = svg('g', {class: 'hover'}, f.svg);
    const cross = svg('line', {class: 'crosshair', y1: f.y0, y2: f.y1, visibility: 'hidden'}, hov);
    const hiPath = svg('path', {class: 'hi-line', fill: 'none', visibility: 'hidden', stroke: T.ink1}, hov);
    const dots = svg('g', null, hov);
    const hit = svg('rect', {x: f.x0, y: f.y0, width: Math.max(0, f.x1 - f.x0), height: Math.max(0, f.y1 - f.y0), fill: 'transparent', tabindex: 0, class: 'hit'}, f.svg);
    let cur = -1, curLine = null;
    const allXs = xs.length ? xs : (series[0] && series[0].xs) || [];
    function readout(i) {
      if (spec.tip) return spec.tip(i);
      return {
        title: `${spec.x.name || 'step'} ${(spec.x.fmt || String)(allXs[i])}`,
        rows: series.map(s => {
          const sx = s.xs || xs;
          const k = s.xs ? nearestIndex(sx, allXs[i]) : i;
          return {value: spec.y.percent ? pct(s.ys[k]) : (spec.y.fmt || fmt)(s.ys[k]), label: s.name, color: s.color, rich: s.rich};
        }),
      };
    }
    function showAt(i, pos, py) {
      cur = i;
      curLine = null;
      const x = X(allXs[i]);
      if (bg && py != null) {
        let best = null, bd = 9;
        for (const l of bg.lines) {
          const lx = l.xs || xs;
          const k = l.xs ? nearestIndex(lx, allXs[i]) : i;
          const y = Y(l.ys[k]);
          if (Number.isFinite(y) && Math.abs(y - py) < bd) { bd = Math.abs(y - py); best = l; }
        }
        if (best) {
          curLine = best;
          hiPath.setAttribute('d', pathD(best.xs || xs, best.ys, X, Y));
          hiPath.setAttribute('visibility', 'visible');
          cross.setAttribute('visibility', 'hidden');
          dots.replaceChildren();
          tip.show(pos, bg.tip ? bg.tip(best.key, i) : {title: String(best.key)});
          hit.style.cursor = bg.onClick ? 'pointer' : 'default';
          return;
        }
      }
      hiPath.setAttribute('visibility', 'hidden');
      hit.style.cursor = spec.onClickX ? 'pointer' : 'default';
      cross.setAttribute('x1', x);
      cross.setAttribute('x2', x);
      cross.setAttribute('visibility', 'visible');
      dots.replaceChildren();
      for (const s of series) {
        const sx = s.xs || xs;
        const k = s.xs ? nearestIndex(sx, allXs[i]) : i;
        const y = Y(s.ys[k]);
        if (Number.isFinite(y) && s.ys[k] != null) svg('circle', {cx: X(sx[k]), cy: y, r: 4, fill: s.color, class: 'dot'}, dots);
      }
      tip.show(pos, readout(i));
    }
    function hideHover() {
      cross.setAttribute('visibility', 'hidden');
      hiPath.setAttribute('visibility', 'hidden');
      dots.replaceChildren();
      tip.hide();
      cur = -1;
      curLine = null;
    }
    hit.addEventListener('pointermove', e => {
      const r = f.svg.getBoundingClientRect();
      showAt(nearestIndex(allXs, X.invert(e.clientX - r.left)), e, e.clientY - r.top);
    });
    hit.addEventListener('pointerleave', hideHover);
    hit.addEventListener('blur', hideHover);
    hit.addEventListener('click', () => {
      if (curLine && bg && bg.onClick) bg.onClick(curLine.key);
      else if (cur >= 0 && spec.onClickX) spec.onClickX(allXs[cur]);
    });
    hit.addEventListener('keydown', e => {
      if (e.key === 'ArrowRight' || e.key === 'ArrowLeft') {
        e.preventDefault();
        const i = Math.max(0, Math.min(allXs.length - 1, (cur < 0 ? 0 : cur + (e.key === 'ArrowRight' ? 1 : -1))));
        showAt(i, centerOf(hit), null);
      } else if (e.key === 'Enter' && cur >= 0 && spec.onClickX) spec.onClickX(allXs[cur]);
    });
    hit.addEventListener('focus', () => showAt(Math.max(0, cur), centerOf(hit), null));
    return {X, Y, frame: f};
  }

  // ---------------------------------------------------------------- bar (column) chart
  /* spec: {height, xs, ys, color, x: {title, ticks}, y: {title, fmt}, tip(i), legend} */
  function barChart(container, spec) {
    const T = theme();
    const f = frame(container, {height: spec.height || 200, margin: spec.margin, xTitle: spec.x.title, yTitle: spec.y.title, label: spec.label});
    const xs = spec.xs, ys = spec.ys, n = xs.length;
    const X = linear(xs[0] - 0.5, xs[n - 1] + 0.5, f.x0, f.x1);
    let hi = 0;
    eachFinite([ys], v => { hi = Math.max(hi, v); });
    const st = niceNum((hi || 1) / 4);
    const top = Math.max(st, Math.ceil(hi / st) * st);
    const Y = linear(0, top, f.y1, f.y0);
    drawYAxis(f, Y, niceTicks(0, top, 4).map(v => ({v, label: (spec.y.fmt || fmt)(v)})));
    drawXAxis(f, X, (spec.x.ticks || intTicks(xs[0], xs[n - 1])).map(v => (typeof v === 'object' ? v : {v, label: String(v)})));
    const band = (f.x1 - f.x0) / n, bw = Math.max(1, Math.min(24, band * 0.7 - 2));
    const g = svg('g', null, f.svg);
    const hov = svg('rect', {class: 'hover-cell', visibility: 'hidden'}, f.svg);
    for (let i = 0; i < n; i++) {
      const v = ys[i];
      const cx = X(xs[i]);
      if (v > 0) {
        const y = Y(v), x = cx - bw / 2, hgt = f.y1 - y, r = Math.min(4, bw / 2, hgt);
        svg('path', {d: `M${x},${f.y1}V${y + r}Q${x},${y} ${x + r},${y}H${x + bw - r}Q${x + bw},${y} ${x + bw},${y + r}V${f.y1}Z`, fill: spec.color || T.series[0]}, g);
      }
      const hitR = svg('rect', {x: cx - band / 2, y: f.y0, width: band, height: f.y1 - f.y0, fill: 'transparent', tabindex: -1}, f.svg);
      hitR.addEventListener('pointermove', e => {
        hov.setAttribute('x', cx - bw / 2 - 2); hov.setAttribute('y', Y(Math.max(0, v || 0)) - 2);
        hov.setAttribute('width', bw + 4); hov.setAttribute('height', f.y1 - Y(Math.max(0, v || 0)) + 2);
        hov.setAttribute('visibility', v > 0 ? 'visible' : 'hidden');
        tip.show(e, spec.tip ? spec.tip(i) : {rows: [{value: fmt(v), label: String(xs[i])}]});
      });
      hitR.addEventListener('pointerleave', () => { hov.setAttribute('visibility', 'hidden'); tip.hide(); });
    }
    return {X, Y, frame: f};
  }

  // ---------------------------------------------------------------- heatmap
  /* spec: {nx, ny, rowH or height, margin, rowGapBefore,
       color(ix, iy) -> css | null, label(ix, iy) -> text | null, labelColor(ix, iy),
       x: {ticks: [{c, label}], title}, y: {ticks: [{c, label}], title}   (c in cell units)
       tip(ix, iy) -> {title, rows} | null, onClick(ix, iy), overlay(svg, geom), gaps: bool}
     Returns {setMarks({cols, rows}), geom}. */
  function heatmap(container, spec) {
    const T = theme();
    const nx = spec.nx, ny = spec.ny;
    const gapPx = spec.rowGapBefore != null ? 8 : 0;
    const plotH = spec.height != null ? spec.height : spec.rowH * ny + gapPx;
    // spec.band(ix): a color per column, drawn as a thin strip above the plot (the type of each
    // slot), so that it never mixes with the colors of the cells.
    const bandH = spec.band ? 5 : 0;
    const margin = Object.assign({l: 48, r: 14, t: 24, b: 34}, spec.margin || {});
    if (bandH) margin.t += bandH + 4;
    const f = frame(container, {height: plotH, margin, xTitle: spec.x.title, yTitle: spec.y.title, canvas: true, label: spec.label});
    const pw = f.x1 - f.x0, cw = pw / nx, rh = (plotH - gapPx) / ny;
    const gb = spec.rowGapBefore;
    const rowY = r => f.y0 + r * rh + (gb != null && r >= gb ? gapPx : 0);   // r in row units (float)
    const colX = c => f.x0 + c * cw;
    const geom = {x0: f.x0, x1: f.x1, y0: f.y0, y1: f.y0 + plotH, cw, rh, rowY, colX,
      colCenter: c => colX(c + 0.5), rowCenter: r => rowY(Math.floor(r)) + (r - Math.floor(r)) * rh + rh / 2,
      rowPos: rc => (gb != null && rc >= gb ? f.y0 + rc * rh + gapPx : f.y0 + rc * rh)};
    const ctx = f.ctx;
    const gx = spec.gaps === false ? 0 : (cw >= 14 ? 2 : cw >= 6 ? 1 : 0);
    const gy = spec.gaps === false ? 0 : (rh >= 14 ? 2 : rh >= 6 ? 1 : 0);
    const canLabel = !!spec.label && rh >= 13;
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    ctx.font = '11px ' + getComputedStyle(document.body).fontFamily;
    for (let iy = 0; iy < ny; iy++) {
      const yA = Math.round(rowY(iy)), yB = Math.round(rowY(iy) + rh);
      for (let ix = 0; ix < nx; ix++) {
        const col = spec.color(ix, iy);
        if (!col) continue;
        const xA = Math.round(colX(ix)), xB = Math.round(colX(ix + 1));
        ctx.fillStyle = col;
        ctx.fillRect(xA, yA, Math.max(1, xB - xA - gx), Math.max(1, yB - yA - gy));
        if (canLabel) {
          const text = spec.label(ix, iy);
          // Decided on the nominal cell width, so rounding never drops labels in some columns only.
          if (text && ctx.measureText(text).width + 4 <= cw - gx) {
            ctx.fillStyle = spec.labelColor ? spec.labelColor(ix, iy) : T.ink1;
            ctx.fillText(text, (xA + xB - gx) / 2, (yA + yB - gy) / 2 + 0.5);
          }
        }
      }
    }
    if (bandH) {
      const yA = Math.round(f.y0 - bandH - 3);
      for (let ix = 0; ix < nx; ix++) {
        const col = spec.band(ix);
        if (!col) continue;
        const xA = Math.round(colX(ix)), xB = Math.round(colX(ix + 1));
        ctx.fillStyle = col;
        ctx.fillRect(xA, yA, Math.max(1, xB - xA), bandH);   // no gaps: runs of one type read as one bar
      }
    }
    // axes
    const ax = svg('g', {class: 'axis'}, f.svg);
    for (const t of spec.x.ticks || []) {
      const x = Math.round(colX(t.c)) + 0.5;
      svg('line', {x1: x, x2: x, y1: geom.y1, y2: geom.y1 + 4, class: 'tick'}, ax);
      svg('text', {x, y: geom.y1 + 16, 'text-anchor': 'middle'}, ax).textContent = t.label;
    }
    for (const t of spec.y.ticks || []) {
      const y = geom.rowPos(t.c);
      svg('line', {x1: f.x0 - 4, x2: f.x0, y1: y, y2: y, class: 'tick'}, ax);
      svgLabel(svg('text', {x: f.x0 - 6, y, dy: '0.32em', 'text-anchor': 'end'}, ax), t.label);
    }
    if (spec.overlay) spec.overlay(svg('g', {class: 'overlay'}, f.svg), geom);
    const marks = svg('g', {class: 'marks'}, f.svg);
    const hov = svg('rect', {class: 'hover-cell', visibility: 'hidden'}, f.svg);
    const hit = svg('rect', {x: f.x0, y: f.y0, width: pw, height: plotH, fill: 'transparent', tabindex: 0, class: 'hit'}, f.svg);
    let cur = null;
    function locate(px, py) {
      const ix = Math.floor((px - f.x0) / cw);
      let yy = py - f.y0, iy;
      if (gb != null && yy >= gb * rh) {
        if (yy < gb * rh + gapPx) return null;
        yy -= gapPx;
      }
      iy = Math.floor(yy / rh);
      return ix >= 0 && ix < nx && iy >= 0 && iy < ny ? [ix, iy] : null;
    }
    function showCell(ix, iy, pos) {
      cur = [ix, iy];
      hov.setAttribute('x', colX(ix) - 1);
      hov.setAttribute('y', rowY(iy) - 1);
      hov.setAttribute('width', Math.max(2, cw - gx) + 2);
      hov.setAttribute('height', Math.max(2, rh - gy) + 2);
      hov.setAttribute('visibility', 'visible');
      tip.show(pos, spec.tip ? spec.tip(ix, iy) : null);
    }
    function hideHover() { hov.setAttribute('visibility', 'hidden'); tip.hide(); }
    hit.addEventListener('pointermove', e => {
      const r = f.svg.getBoundingClientRect();
      const loc = locate(e.clientX - r.left, e.clientY - r.top);
      if (!loc) { hideHover(); return; }
      hit.style.cursor = spec.onClick ? 'pointer' : 'default';
      showCell(loc[0], loc[1], e);
    });
    hit.addEventListener('pointerleave', hideHover);
    hit.addEventListener('blur', hideHover);
    hit.addEventListener('click', e => {
      const r = f.svg.getBoundingClientRect();
      const loc = locate(e.clientX - r.left, e.clientY - r.top);
      if (loc && spec.onClick) spec.onClick(loc[0], loc[1]);
    });
    hit.addEventListener('keydown', e => {
      const moves = {ArrowRight: [1, 0], ArrowLeft: [-1, 0], ArrowDown: [0, 1], ArrowUp: [0, -1]};
      if (moves[e.key]) {
        e.preventDefault();
        const [dx, dy] = moves[e.key];
        const c = cur || [0, 0];
        const ix = Math.max(0, Math.min(nx - 1, c[0] + (cur ? dx : 0)));
        const iy = Math.max(0, Math.min(ny - 1, c[1] + (cur ? dy : 0)));
        const r = f.svg.getBoundingClientRect();
        showCell(ix, iy, {clientX: r.left + colX(ix) + cw, clientY: r.top + rowY(iy) + rh});
      } else if (e.key === 'Enter' && cur && spec.onClick) spec.onClick(cur[0], cur[1]);
    });
    function setMarks(o) {
      marks.replaceChildren();
      for (const c of (o && o.cols) || []) {
        if (c == null || c < 0 || c >= nx) continue;
        svg('rect', {x: colX(c) - 1, y: f.y0 - 1, width: Math.max(2, cw - gx) + 2, height: plotH + 2, class: 'mark'}, marks);
      }
      for (const r of (o && o.rows) || []) {
        if (r == null || r < 0 || r >= ny) continue;
        svg('rect', {x: f.x0 - 1, y: rowY(r) - 1, width: pw + 2, height: Math.max(2, rh - gy) + 2, class: 'mark'}, marks);
      }
    }
    return {setMarks, geom, frame: f};
  }

  window.LawCharts = {
    h, svg, theme, resetTheme, mix, alpha, ramp, tex, rich, rerenderTex, fmt, pct, sup, logLabel,
    niceNum, niceTicks, intTicks, linear, logz, tip, legend, colorBar, frame, svgLabel,
    lineChart, barChart, heatmap,
  };
})();
