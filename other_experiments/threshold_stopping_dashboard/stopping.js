/* Settle detection simulated offline on recorded trajectories: the math behind the "Settle
   detection" group of app.js, with no page code, so that it can be tested on its own. Definitions
   in NOTATION.md §5 ("Stopping rules and settling") and AGENT_DOCUMENTATION.md §5.3 ("Settle
   detection"); scripts/stopping_rules.py implements the same rules from raw_data/ and adds the
   cross-validation.

   Problem i settles at pass s*_i, the first pass s >= 1 from which the correctness a_i(s) of its
   decode no longer changes: a_i(s') = a_i(N) for every s' in [s, N]. A rule watches one
   per-problem signal x_i(s), a metric reduced over the slots of a region at pass s = 1..N, and
   stops problem i after the first pass at which the signal crosses the threshold tau(s) in its
   settled direction: x_i(s) <= tau(s) for a metric whose low values mean a settled slot (entropy,
   JS, TV, ...), x_i(s) >= tau(s) for a high one (log-gap, margin). A problem whose signal never
   crosses runs all N passes. The stop sigma_i is settled when sigma_i >= s*_i and early otherwise,
   whatever the decode there: an early stop can be scored like the full run's and still be followed
   by a change. The answer is the decode of p_s at the stop, and it costs s NFE. Step 0 (the input)
   is never a place to stop.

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

  /* The settling pass s*_i of each problem (1..N), as an Int32Array of length P. correct is
     (P x R, 0/1) with row r = step r + s0 (the summary's layout: R rows, the first one step s0 = 0
     or 1); only passes 1..N count, so s*_i = 1 when a_i(s) is the same at every pass. */
  function settlePass(correct, P, R, s0, N) {
    const r1 = 1 - s0, out = new Int32Array(P);
    for (let i = 0; i < P; i++) {
      const base = i * R + r1, fin = correct[base + N - 1] ? 1 : 0;
      let k = N - 1;
      while (k > 0 && (correct[base + k - 1] ? 1 : 0) === fin) k--;
      out[i] = k + 1;
    }
    return out;
  }

  /* The score q (P x N, row-major, passes 1..N) of a signal. x is a (P x R) array whose row r is
     step r + s0. settled is 'low' or 'high'. A missing value (NaN: an empty region) never stops;
     x = 0 of a low metric always does (log10 0 = -Infinity). */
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

  /* Every threshold of a rule at once. q from score(); correct (P x R, 0/1, same layout as x);
     sstar from settlePass(). Returns, for the full run (index 0, theta = null: no threshold
     reached) and then for each threshold theta in increasing order at which some problem's stop
     changes (the rule stops problem i at the first pass k + 1 with q_i(k) <= theta), arrays of
     equal length:
       theta; settled (share of problems stopped at or after their settling pass) and early (the
       number stopped before it); wait (mean passes between settling and the stop, over the
       settled stops); acc (share correct at their stop); nfe (mean passes), nfeC / nfeW (mean
       over the problems whose full run ends correct / not correct); lost (correct at the end,
       not at the stop) and gained (the reverse).
     As theta grows every stop moves earlier, so settled never grows: once a problem stops early
     it stays early for every larger threshold. */
  function sweep(q, correct, sstar, P, R, s0, N) {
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
    let nC = 0, sumWait = 0;
    for (let i = 0; i < P; i++) { fin[i] = cAt(i, N - 1) ? 1 : 0; nC += fin[i]; sumWait += N - sstar[i]; }
    const nW = P - nC;
    // Stopped after pass N, every problem is settled (s*_i <= N).
    let acc = nC, sumC = nC * N, sumW = nW * N, lost = 0, gained = 0, nSet = P;
    const out = {theta: [null], settled: [1], early: [0], wait: [sumWait / P], acc: [acc / P], nfe: [N],
      nfeC: [nC ? N : NaN], nfeW: [nW ? N : NaN], lost: [0], gained: [0]};
    for (let e = 0; e < E; e++) {
      const o = order[e], v = ev[3 * o], i = ev[3 * o + 1], k = ev[3 * o + 2], old = stop[i];
      const was = cAt(i, old), now = cAt(i, k);
      acc += now - was;
      // A problem that ends correct is correct at its stop at first (pass N): lost counts those
      // that are not any more. One that ends wrong is not: gained counts those that are.
      if (fin[i]) { sumC += k - old; lost += was - now; } else { sumW += k - old; gained += now - was; }
      if (old + 1 >= sstar[i]) { nSet--; sumWait -= old + 1 - sstar[i]; }
      if (k + 1 >= sstar[i]) { nSet++; sumWait += k + 1 - sstar[i]; }
      stop[i] = k;
      if (e + 1 < E && ev[3 * order[e + 1]] === v) continue;  // emit once per distinct threshold
      out.theta.push(v);
      out.settled.push(nSet / P);
      out.early.push(P - nSet);
      out.wait.push(nSet ? sumWait / nSet : NaN);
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

  /* The all-settled threshold: the index with the fewest mean NFE that stops every problem at or
     after its settling pass (ties: the smallest threshold, i.e. the most conservative). Index 0
     (the full run) if no threshold does better. */
  function allSettled(sw) {
    let best = 0;
    for (let j = 1; j < sw.early.length; j++) {
      if (sw.early[j] === 0 && sw.nfe[j] < sw.nfe[best] - 1e-12) best = j;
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

  /* References that need no signal. The oracle stops every problem exactly at its settling pass,
     which needs the future: mean s*, the fewest mean NFE of any choice of stops with every problem
     settled, a lower bound for every rule. The fixed budget stops every problem after the same
     pass s: settledBy[k] is the share settled by pass k + 1, and s = max s* the first pass by
     which every problem has settled. */
  function settleRefs(sstar, P, N) {
    const count = new Int32Array(N), settledBy = new Float64Array(N);
    let sum = 0, last = 1, run = 0;
    for (let i = 0; i < P; i++) { sum += sstar[i]; last = Math.max(last, sstar[i]); count[sstar[i] - 1]++; }
    for (let k = 0; k < N; k++) { run += count[k]; settledBy[k] = run / P; }
    return {oracle: {nfe: sum / P}, fixed: {s: last, settledBy}};
  }

  // Stop at the first pass whose decode has no violation (Sudoku, Maze: 0 violations exactly when
  // the grid is correct, NOTATION.md §5), else after pass N.
  function verifier(viol, correct, sstar, P, R, s0, N) {
    const r1 = 1 - s0;
    let acc = 0, nfe = 0, nSet = 0;
    for (let i = 0; i < P; i++) {
      let k = N - 1;
      for (let j = 0; j < N; j++) if (viol[i * R + r1 + j] === 0) { k = j; break; }
      acc += correct[i * R + r1 + k] ? 1 : 0;
      nfe += k + 1;
      if (k + 1 >= sstar[i]) nSet++;
    }
    return {acc: acc / P, nfe: nfe / P, settled: nSet / P, early: P - nSet};
  }

  window.LawStop = {phi, settlePass, score, sweep, allSettled, stopsAt, indexAt, settleRefs, verifier};
})();
