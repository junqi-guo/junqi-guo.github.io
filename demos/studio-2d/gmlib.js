/* Gaussian mixtures and EM: the calculations of gmstep.html (03-18), without any drawing. Needs kmlib.js (data sets, random numbers, k-means).
 * Also run in Node by demo-builds/check_gmstep.py and make_figures_gm.py. Written for the Hands-on AI Teaching Studio. Licence: MIT. */
(function (root) {
  "use strict";
  var K = typeof module !== "undefined" && module.exports ? require("./kmlib.js") : root.KM, range = K.range, sum = K.sum, L2P = Math.log(2 * Math.PI);

  /* ---------- one dimension: ten fish ---------- */
  var FISH = [2, 3, 4, 4, 5, 7, 8, 9, 10, 12], START = { p: [0.5, 0.5], m: [3, 8], s: [2, 2] };
  function bell(x, m, s) { return Math.exp(-0.5 * (x - m) * (x - m) / (s * s)) / (s * Math.sqrt(2 * Math.PI)); }
  function parts1(x, T) { return T.m.map(function (m, k) { return T.p[k] * bell(x, m, T.s[k]); }); }
  function mix1(x, T) { return sum(parts1(x, T)); }
  function share1(x, T) { var a = parts1(x, T), s = sum(a); return a.map(function (v) { return v / s; }); }
  function ll1(X, T) { return sum(X.map(function (x) { return Math.log(mix1(x, T)); })); }
  function mstep1(X, R) {
    var n = range(R[0].length).map(function (k) { return sum(R.map(function (r) { return r[k]; })); }), m = n.map(function (v, k) { return sum(X.map(function (x, i) { return R[i][k] * x; })) / v; });
    return { n: n, p: n.map(function (v) { return v / X.length; }), m: m, s: n.map(function (v, k) { return Math.sqrt(sum(X.map(function (x, i) { return R[i][k] * (x - m[k]) * (x - m[k]); })) / v); }) };
  }
  // (H.spike is set when a bell has shrunk to a point) every round: { T: parameters, R: shares under T, LL: log-likelihood of T }; stops when LL gains less than tol
  function em1(X, T, max, tol) {
    var H = []; for (var t = 0; t <= (max || 500); t++) { var h = { T: T, R: X.map(function (x) { return share1(x, T); }), LL: ll1(X, T) }; H.push(h); if (t && h.LL - H[t - 1].LL < (tol == null ? 1e-6 : tol)) break; T = mstep1(X, h.R); if (Math.min.apply(null, T.s) < 1e-6) { H.spike = T; break; } } return H;
  }
  function xlogx(a, b) { return a > 0 ? a * Math.log(a / b) : 0; }
  // the lower bound for one point with the guess q, its two parts and the gap
  function bound1(x, T, q) { var a = parts1(x, T), s = sum(a), r = a.map(function (v) { return v / s; }); return { L: -sum(q.map(function (v, k) { return xlogx(v, a[k]); })), E: sum(q.map(function (v, k) { return v > 0 ? v * Math.log(a[k]) : 0; })), H: -sum(q.map(function (v) { return xlogx(v, 1); })), kl: sum(q.map(function (v, k) { return xlogx(v, r[k]); })), log: Math.log(s), r: r }; }
  function boundAll(X, T, R) { return sum(X.map(function (x, i) { return bound1(x, T, R[i]).L; })); }

  /* ---------- any dimension ---------- */
  function chol(S) { var d = S.length, L = S.map(function () { return new Array(d).fill(0); }); for (var i = 0; i < d; i++) for (var j = 0; j <= i; j++) { var s = S[i][j]; for (var k = 0; k < j; k++) s -= L[i][k] * L[j][k]; if (i === j) { if (!(s > 0)) return null; L[i][i] = Math.sqrt(s); } else L[i][j] = s / L[j][j]; } return L; }
  function maha(x, m, L) { var d = m.length, z = new Array(d), q = 0; for (var i = 0; i < d; i++) { var s = x[i] - m[i]; for (var k = 0; k < i; k++) s -= L[i][k] * z[k]; z[i] = s / L[i][i]; q += z[i] * z[i]; } return q; }   // squared distance in units of the bell
  function prep(M) { M.L = M.S.map(chol); M.ld = M.L.map(function (L) { return 2 * sum(L.map(function (r, i) { return Math.log(r[i]); })); }); return M; }
  function logParts(x, M) { return M.p.map(function (p, k) { return Math.log(p) - 0.5 * (x.length * L2P + M.ld[k] + maha(x, M.m[k], M.L[k])); }); }
  function lse(a) { var b = Math.max.apply(null, a); return b + Math.log(sum(a.map(function (v) { return Math.exp(v - b); }))); }
  function logp(x, M) { return lse(logParts(x, M)); }
  function estep(X, M) { var LL = 0, R = X.map(function (x) { var a = logParts(x, M), s = lse(a); LL += s; return a.map(function (v) { return Math.exp(v - s); }); }); return { R: R, LL: LL }; }
  // type: full (own ellipse), tied (one shape for all), diag (axes along the columns), spherical (circles); reg is added to every variance
  function mstep(X, R, type, reg) {
    var n = X.length, d = X[0].length, k = R[0].length, N = range(k).map(function (j) { return sum(R.map(function (r) { return r[j]; })) + 1e-300; });
    var m = N.map(function (v, j) { return range(d).map(function (a) { var s = 0; for (var i = 0; i < n; i++) s += R[i][j] * X[i][a]; return s / v; }); });
    var S = N.map(function (v, j) { return range(d).map(function (a) { return range(d).map(function (b) { var s = 0; for (var i = 0; i < n; i++) s += R[i][j] * (X[i][a] - m[j][a]) * (X[i][b] - m[j][b]); return s / v; }); }); });
    if (type === "tied") { var T = range(d).map(function (a) { return range(d).map(function (b) { return sum(S.map(function (q, j) { return N[j] * q[a][b]; })) / n; }); }); S = N.map(function () { return T.map(function (r) { return r.slice(); }); }); }
    if (type === "diag") S = S.map(function (q) { return q.map(function (r, a) { return r.map(function (v, b) { return a === b ? v : 0; }); }); });
    if (type === "spherical") S = S.map(function (q) { var v = sum(q.map(function (r, a) { return r[a]; })) / d; return q.map(function (r, a) { return r.map(function (_, b) { return a === b ? v : 0; }); }); });
    S.forEach(function (q) { q.forEach(function (r, a) { r[a] += reg == null ? 1e-6 : reg; }); });
    return prep({ type: type, reg: reg, p: N.map(function (v) { return v / n; }), m: m, S: S, N: N });
  }
  function hard(L, k) { return L.map(function (l) { return range(k).map(function (j) { return j === l ? 1 : 0; }); }); }
  function initModel(X, k, type, how, seed, reg) {         // "k-means": from the groups of k-means; "random": random points as centres, one common wide bell
    if (how === "random") { var C = K.initCentres(X, k, "random", seed), A = mstep(X, X.map(function () { return range(k).map(function () { return 1 / k; }); }), type, reg); A.m = C.map(function (c) { return c.slice(); }); return A; }
    var q = K.lloyd(X, K.initCentres(X, k, "k-means++", seed)); return mstep(X, hard(q.L, k), type, reg);
  }
  function em(X, M, max, tol, keep) { var e = estep(X, M), H = [{ M: M, LL: e.LL, R: e.R }], done = false; for (var t = 0; t < (max || 500); t++) { var N = mstep(X, e.R, M.type, M.reg), f = estep(X, N), g = f.LL - e.LL; M = N; e = f; if (keep) H.push({ M: M, LL: e.LL, R: e.R }); else H.push({ LL: e.LL }); if (Math.abs(g) < (tol == null ? 1e-7 : tol) * X.length) { done = true; break; } } return { M: M, R: e.R, LL: e.LL, H: H, rounds: H.length - 1, done: done }; }
  function fit(X, k, type, o) { o = o || {}; var b = null; range(o.starts || 10).forEach(function (s) { var r = em(X, initModel(X, k, type, o.how || "k-means", s + 1, o.reg), o.max, o.tol); if (!b || r.LL > b.LL) { b = r; b.seed = s + 1; } }); return b; }
  function free(k, d, type) { return k - 1 + k * d + (type === "full" ? k * d * (d + 1) / 2 : type === "tied" ? d * (d + 1) / 2 : type === "diag" ? k * d : k); }
  function bic(LL, n, p) { return p * Math.log(n) - 2 * LL; } function aic(LL, p) { return 2 * p - 2 * LL; }
  function label(R) { return R.map(function (r) { return r.indexOf(Math.max.apply(null, r)); }); }
  function pick(p, r) { var u = r(), j = 0; while (j < p.length - 1 && u > p[j]) { u -= p[j]; j++; } return j; }
  function sample(M, n, seed) { var r = K.rng(seed); return range(n).map(function () { var k = pick(M.p, r), z = M.m[k].map(function () { return K.gauss(r); }); return { k: k, x: M.m[k].map(function (m, a) { return m + sum(z.slice(0, a + 1).map(function (v, b) { return M.L[k][a][b] * v; })); }) }; }); }
  function ellipse(m, S) { var a = S[0][0], b = S[0][1], c = S[1][1], t = (a + c) / 2, w = Math.sqrt((a - c) * (a - c) / 4 + b * b); return { m: m, r1: Math.sqrt(t + w), r2: Math.sqrt(Math.max(0, t - w)), ang: b === 0 && a >= c ? 0 : b === 0 ? Math.PI / 2 : Math.atan2(t + w - a, b) }; }   // one step of the bell along both axes
  function ring(m, S, z, n) { var e = ellipse(m, S), c = Math.cos(e.ang), s = Math.sin(e.ang); return range((n || 60) + 1).map(function (i) { var t = 2 * Math.PI * i / (n || 60), u = z * e.r1 * Math.cos(t), v = z * e.r2 * Math.sin(t); return [m[0] + u * c - v * s, m[1] + u * s + v * c]; }); }

  /* ---------- extra painted data ---------- */
  function cross() { var r = K.rng(12), P = [], Y = []; range(80).forEach(function () { var u = 2.1 * K.gauss(r), v = 0.35 * K.gauss(r); P.push([(u - v) * 0.7071, (u + v) * 0.7071]); Y.push(0); }); range(80).forEach(function () { var u = 2.1 * K.gauss(r), v = 0.35 * K.gauss(r); P.push([(u - v) * 0.7071, -(u + v) * 0.7071]); Y.push(1); }); var ok = P.map(function (p) { return Math.abs(p[0]) < 4.9 && Math.abs(p[1]) < 4.9; }); return { X: P.filter(function (_, i) { return ok[i]; }), Y: Y.filter(function (_, i) { return ok[i]; }) }; }

  /* ---------- black and white pictures: a mixture of coin flips per pixel ---------- */
  function Coins(B, n, d) {                                // B: Uint8Array of 0 and 1, n pictures with d pixels
    function start(k, seed) { var r = K.rng(seed), M = { k: k, round: 0, LL: null, done: false, p: new Float64Array(k).fill(1 / k), T: new Float64Array(k * d) }; for (var j = 0; j < k; j++) { var i = Math.floor(r() * n); for (var a = 0; a < d; a++) M.T[j * d + a] = 0.25 + 0.5 * B[i * d + a]; } return M; }
    function table(M) { var A = new Float64Array(M.k * d), c = new Float64Array(M.k); for (var j = 0; j < M.k; j++) { c[j] = Math.log(M.p[j]); for (var a = 0; a < d; a++) { var t = M.T[j * d + a]; c[j] += Math.log(1 - t); A[j * d + a] = Math.log(t / (1 - t)); } } return { A: A, c: c }; }
    function step(M) {                                     // one round: E-step under the old model, then M-step
      var k = M.k, W = table(M), N = new Float64Array(k), S = new Float64Array(k * d), LL = 0, l = new Float64Array(k), Lb = new Int32Array(n);
      for (var i = 0; i < n; i++) { var on = [], o = i * d, a, j, b = -Infinity, z = 0; for (a = 0; a < d; a++) if (B[o + a]) on.push(a); for (j = 0; j < k; j++) { var s = W.c[j], q = j * d; for (a = 0; a < on.length; a++) s += W.A[q + on[a]]; l[j] = s; if (s > b) { b = s; Lb[i] = j; } } for (j = 0; j < k; j++) z += (l[j] = Math.exp(l[j] - b)); LL += b + Math.log(z); for (j = 0; j < k; j++) { var r = l[j] / z; if (r < 1e-12) continue; N[j] += r; for (a = 0; a < on.length; a++) S[j * d + on[a]] += r; } }
      var gain = M.LL === null ? Infinity : LL - M.LL; M.LL = LL; M.L = Lb; if (gain < 1e-5 * n) { M.done = true; return M; }
      for (var j2 = 0; j2 < k; j2++) { M.p[j2] = (N[j2] + 1e-9) / (n + k * 1e-9); for (var a2 = 0; a2 < d; a2++) M.T[j2 * d + a2] = (S[j2 * d + a2] + 0.5) / (N[j2] + 1); } M.round++; return M;   // half a picture of each colour is added, so no chance is 0 or 1
    }
    return { start: start, step: step, train: function (k, seed, max) { var M = start(k, seed); while (!M.done && M.round < (max || 200)) step(M); return M; } };
  }
  // shares of one picture; seen: optional mask (1 = this pixel is visible); fill: the expected value of every pixel
  function look(M, b, d, seen) { var l = range(M.k).map(function (j) { var s = Math.log(M.p[j]); for (var a = 0; a < d; a++) if (!seen || seen[a]) { var t = M.T[j * d + a]; s += Math.log(b[a] ? t : 1 - t); } return s; }), z = lse(l), r = l.map(function (v) { return Math.exp(v - z); }), f = new Float64Array(d); r.forEach(function (v, j) { if (v > 1e-9) for (var a = 0; a < d; a++) f[a] += v * M.T[j * d + a]; }); return { r: r, logp: z, fill: f }; }

  root.GM = { K: K, FISH: FISH, START: START, bell: bell, parts1: parts1, mix1: mix1, share1: share1, ll1: ll1, mstep1: mstep1, em1: em1, bound1: bound1, boundAll: boundAll, chol: chol, maha: maha, prep: prep, logParts: logParts, logp: logp, lse: lse, estep: estep, mstep: mstep, hard: hard, initModel: initModel, em: em, fit: fit, free: free, bic: bic, aic: aic, label: label, sample: sample, ellipse: ellipse, ring: ring, cross: cross, Coins: Coins, look: look };
  if (typeof module !== "undefined" && module.exports) module.exports = root.GM;
})(typeof window !== "undefined" ? window : this);
