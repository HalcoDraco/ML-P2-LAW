/* Stopping rules simulated offline on recorded trajectories: the math behind the "Stopping rules"
   group of app.js, with no page code, so that it can be tested on its own. Definitions in
   AGENT_DOCUMENTATION.md §5.3 ("Stopping rules"); scripts/stopping_rules.py implements the same
   rules from raw_data/ and adds the cross-validation.

   A rule watches one per-problem signal x_i(s), a metric reduced over the slots of a region at
   pass s = 1..N, and stops problem i after the first pass at which the signal crosses the
   threshold tau(s) in its settled direction: x_i(s) <= tau(s) for a metric whose low values mean
   a settled slot (entropy, JS, TV, ...), x_i(s) >= tau(s) for a high one (log-gap, margin). A
   problem whose signal never crosses runs all N passes. Its answer is the decode of p_s at the
   step where it stopped, and it has cost s NFE. Step 0 (the input) is never a place to stop.

   The threshold relaxes with progress, by b decades between pass 1 and pass N:
     tau(s) = tau_1 * 10^(+b phi(s)) for a low metric,  tau_1 * 10^(-b phi(s)) for a high one,
     phi(s) = 0 (constant), (s - 1) / (N - 1) ('lin') or ln s / ln N ('log').
   b > 0 makes the rule easier to satisfy as sampling goes on, b < 0 harder; b = 0 is constant.
   In log space this is one comparison: with d = +1 (low) or -1 (high),
     q_i(s) = d log10 x_i(s) - b phi(s) <= theta,  theta = d log10 tau_1,
   so every threshold of a rule is swept exactly at once (sweep). */
(function () {
  'use strict';

  // phi(s) for s = 1..N, as a Float64Array of length N.
  function phi(kind, N) {
    const out = new Float64Array(N);
    if (kind === 'const' || N < 2) return out;
    for (let k = 0; k < N; k++) {
      const s = k + 1;
      out[k] = kind === 'lin' ? (s - 1) / (N - 1) : kind === 'log' ? Math.log(s) / Math.log(N) : 0;
    }
    return out;
  }

  /* The score q (P x N, row-major, passes 1..N) of a signal. x is a (P x R) array whose row r is
     step r + s0 (the summary's layout: R rows, the first one step s0 = 0 or 1). settled is 'low'
     or 'high'. A missing value (NaN: an empty region) never stops; x = 0 of a low metric always
     does (log10 0 = -Infinity). */
  function score(x, P, R, s0, N, settled, kind, b) {
    const d = settled === 'high' ? -1 : 1, f = phi(kind, N), q = new Float64Array(P * N);
    const r1 = 1 - s0;  // row of pass 1
    for (let i = 0; i < P; i++) {
      for (let k = 0; k < N; k++) {
        const v = x[i * R + r1 + k];
        let y = Number.isNaN(v) || v == null ? Infinity : d * Math.log10(v);
        if (Number.isNaN(y)) y = Infinity;  // log10 of a negative value: not a valid signal
        q[i * N + k] = y - b * f[k];
      }
    }
    return q;
  }

  /* Every threshold of a rule at once. q from score(); correct (P x R, 0/1, same layout as x).
     Returns, for the full run (index 0, theta = null: no threshold reached) and then for each
     threshold theta in increasing order at which some problem's stop changes (the rule stops
     problem i at the first pass k + 1 with q_i(k) <= theta):
       theta, acc (share correct at their stop), nfe (mean passes), nfeC / nfeW (mean over the
       problems whose full run ends correct / not correct), lost (correct at the end, not at the
       stop) and gained (the reverse), as arrays of equal length. */
  function sweep(q, correct, P, R, s0, N) {
    const r1 = 1 - s0, cAt = (i, k) => correct[i * R + r1 + k];
    // The record lows of each problem: (value, problem, pass index), in pass order.
    const ev = [];
    for (let i = 0; i < P; i++) {
      let m = Infinity;
      for (let k = 0; k < N; k++) {
        const v = q[i * N + k];
        if (v < m) { m = v; ev.push(v, i, k); }
      }
    }
    const E = ev.length / 3, order = new Uint32Array(E);
    for (let e = 0; e < E; e++) order[e] = e;
    order.sort((a, b) => ev[3 * a] - ev[3 * b] || b - a);  // ties: later passes first
    const fin = new Uint8Array(P), stop = new Int32Array(P).fill(N - 1);
    let nC = 0;
    for (let i = 0; i < P; i++) { fin[i] = cAt(i, N - 1) ? 1 : 0; nC += fin[i]; }
    const nW = P - nC;
    let acc = nC, sumC = nC * N, sumW = nW * N, lost = 0, gained = 0;
    const out = {theta: [null], acc: [acc / P], nfe: [N], nfeC: [nC ? N : NaN], nfeW: [nW ? N : NaN], lost: [0], gained: [0]};
    for (let e = 0; e < E; e++) {
      const o = order[e], v = ev[3 * o], i = ev[3 * o + 1], k = ev[3 * o + 2], old = stop[i];
      const was = cAt(i, old), now = cAt(i, k);
      acc += now - was;
      // A problem that ends correct is correct at its stop at first (pass N): lost counts those
      // that are not any more. One that ends wrong is not: gained counts those that are.
      if (fin[i]) { sumC += k - old; lost += was - now; } else { sumW += k - old; gained += now - was; }
      stop[i] = k;
      if (e + 1 < E && ev[3 * order[e + 1]] === v) continue;  // emit once per distinct threshold
      out.theta.push(v);
      out.acc.push(acc / P);
      out.nfe.push((sumC + sumW) / P);
      out.nfeC.push(nC ? sumC / nC : NaN);
      out.nfeW.push(nW ? sumW / nW : NaN);
      out.lost.push(lost);
      out.gained.push(gained);
    }
    out.P = P; out.N = N; out.accFull = nC / P;
    return out;
  }

  /* The threshold index that keeps the full run's accuracy at the fewest mean NFE (ties: the
     smallest threshold, i.e. the most conservative). Index 0 (the full run) if none does better. */
  function noLoss(sw, tol = 0) {
    let best = 0;
    for (let j = 1; j < sw.acc.length; j++) {
      if (sw.acc[j] >= sw.accFull - tol - 1e-12 && sw.nfe[j] < sw.nfe[best] - 1e-12) best = j;
    }
    return best;
  }

  // Pass index (0..N-1) at which each problem stops, for one threshold theta (null: never).
  function stopsAt(q, P, N, theta) {
    const out = new Int32Array(P).fill(N - 1);
    if (theta == null) return out;
    for (let i = 0; i < P; i++) {
      for (let k = 0; k < N; k++) if (q[i * N + k] <= theta) { out[i] = k; break; }
    }
    return out;
  }

  // Index of the sweep point in effect at threshold theta (the largest emitted theta <= theta).
  function indexAt(sw, theta) {
    if (theta == null) return 0;
    let lo = 0, hi = sw.theta.length - 1;  // sw.theta[1..] is increasing; answer in [0, hi]
    while (lo < hi) {
      const mid = (lo + hi + 1) >> 1;
      if (sw.theta[mid] <= theta) lo = mid; else hi = mid - 1;
    }
    return lo;
  }

  /* The fewest mean NFE with which any per-problem choice of stops keeps the full run's accuracy:
     the problems needed stop at their first correct pass, the cheapest first, and every other
     problem after pass 1. A lower bound for every rule. */
  function oracle(correct, P, R, s0, N) {
    const r1 = 1 - s0, first = [];
    let need = 0;
    for (let i = 0; i < P; i++) {
      if (correct[i * R + r1 + N - 1]) need++;
      let f = -1;
      for (let k = 0; k < N; k++) if (correct[i * R + r1 + k]) { f = k; break; }
      if (f >= 0) first.push(f + 1);
    }
    first.sort((a, b) => a - b);
    let cost = 0;
    for (let j = 0; j < need; j++) cost += first[j];
    return {nfe: (cost + (P - need)) / P, need};
  }

  // Stop at the first pass whose decode has no violation (Sudoku, Maze: 0 violations exactly when
  // the grid is correct, NOTATION.md §5), else after pass N.
  function verifier(viol, correct, P, R, s0, N) {
    const r1 = 1 - s0;
    let acc = 0, nfe = 0;
    for (let i = 0; i < P; i++) {
      let k = N - 1;
      for (let j = 0; j < N; j++) if (viol[i * R + r1 + j] === 0) { k = j; break; }
      acc += correct[i * R + r1 + k] ? 1 : 0;
      nfe += k + 1;
    }
    return {acc: acc / P, nfe: nfe / P};
  }

  // Stop every problem after the same pass s: the smallest s whose accuracy reaches the full
  // run's (a fixed budget).
  function fixedBudget(correct, P, R, s0, N) {
    const r1 = 1 - s0, acc = new Float64Array(N);
    for (let k = 0; k < N; k++) { let a = 0; for (let i = 0; i < P; i++) a += correct[i * R + r1 + k] ? 1 : 0; acc[k] = a / P; }
    let s = N;
    for (let k = 0; k < N; k++) if (acc[k] >= acc[N - 1] - 1e-12) { s = k + 1; break; }
    return {acc, s};
  }

  window.LawStop = {phi, score, sweep, noLoss, stopsAt, indexAt, oracle, verifier, fixedBudget};
})();
