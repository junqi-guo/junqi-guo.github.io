/* The perceptron: the calculations of percstep.html (04-02), without any drawing. Also run in Node by demo-builds/check_percstep.py.
 * The painted data sets, the training rule and the margin solver come from the studio's older demo perceptron.js.
 * Iris sepals (cm): R. A. Fisher, UCI Machine Learning Repository, CC BY 4.0. Written for the Hands-on AI Teaching Studio. Licence: MIT. */
(function (root) {
  "use strict";
  var TINY = 1e-9;                                         // a true score of 0 may come out as 1e-15, so everything up to this counts as 0
  function dot(a, c) { var s = 0; for (var j = 0; j < a.length; j++) s += a[j] * c[j]; return s; }
  function norm(a) { return Math.sqrt(dot(a, a)); }
  function lcg(seed) { var s = seed >>> 0; return function () { s = (s * 1664525 + 1013904223) >>> 0; return s / 4294967296; }; }
  function gauss(r) { var u = Math.max(1e-12, r()), v = r(); return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v); }
  function r1(v) { return Math.round(v * 10) / 10; }
  /* ---------- data: rows [x1, x2, label] ---------- */
  var MAILS = [[2, 4, 1], [5, 5, 1], [6, 2, -1], [6, 1, -1], [0, 2, 1], [0, 5, 1], [6, 3, -1], [5, 2, -1]], XOR = [[0, 0, -1], [0, 1, 1], [1, 0, 1], [1, 1, -1]];
  var FEVER = [[35, -1], [35.5, -1], [36.5, 1], [37, 1], [37.5, 1], [39, -1], [40, -1]], IRIS = [[5.1,3.5],[4.9,3],[4.7,3.2],[4.6,3.1],[5,3.6],[5.4,3.9],[4.6,3.4],[5,3.4],[4.4,2.9],[4.9,3.1],[5.4,3.7],[4.8,3.4],[4.8,3],[4.3,3],[5.8,4],[5.7,4.4],[5.4,3.9],[5.1,3.5],[5.7,3.8],[5.1,3.8],[5.4,3.4],[5.1,3.7],[4.6,3.6],[5.1,3.3],[4.8,3.4],[5,3],[5,3.4],[5.2,3.5],[5.2,3.4],[4.7,3.2],[4.8,3.1],[5.4,3.4],[5.2,4.1],[5.5,4.2],[4.9,3.1],[5,3.2],[5.5,3.5],[4.9,3.6],[4.4,3],[5.1,3.4],[5,3.5],[4.5,2.3],[4.4,3.2],[5,3.5],[5.1,3.8],[4.8,3],[5.1,3.8],[4.6,3.2],[5.3,3.7],[5,3.3],[7,3.2],[6.4,3.2],[6.9,3.1],[5.5,2.3],[6.5,2.8],[5.7,2.8],[6.3,3.3],[4.9,2.4],[6.6,2.9],[5.2,2.7],[5,2],[5.9,3],[6,2.2],[6.1,2.9],[5.6,2.9],[6.7,3.1],[5.6,3],[5.8,2.7],[6.2,2.2],[5.6,2.5],[5.9,3.2],[6.1,2.8],[6.3,2.5],[6.1,2.8],[6.4,2.9],[6.6,3],[6.8,2.8],[6.7,3],[6,2.9],[5.7,2.6],[5.5,2.4],[5.5,2.4],[5.8,2.7],[6,2.7],[5.4,3],[6,3.4],[6.7,3.1],[6.3,2.3],[5.6,3],[5.5,2.5],[5.5,2.6],[6.1,3],[5.8,2.6],[5,2.3],[5.6,2.7],[5.7,3],[5.7,2.9],[6.2,2.9],[5.1,2.5],[5.7,2.8]];
  function clouds(seed, c, sd) { var r = lcg(seed), d = []; for (var i = 0; i < 40; i++) { var k = i % 2; d.push([r1(Math.min(6.5, Math.max(-0.5, c[k][0] + sd * gauss(r)))), r1(Math.min(6.5, Math.max(-0.5, c[k][1] + sd * gauss(r)))), k ? -1 : 1]); } return d; }
  function ring(seed, n, scale, mid) { var r = lcg(seed), d = []; for (var i = 0; i < n; i++) { var k = i % 2, a = 2 * Math.PI * r(), q = k ? 1.4 + 0.8 * r() : r(); d.push([Math.round(100 * (mid + scale * q * Math.cos(a))) / 100, Math.round(100 * (mid + scale * q * Math.sin(a))) / 100, k ? -1 : 1]); } return d; }
  function gapCloud(gap, seed, n) { var r = lcg(seed * 7919 + 17), d = []; while (d.length < n) { var x = 2 * r() - 1, y = 2 * r() - 1, s = 0.6 * x + 0.8 * y; if (Math.abs(s) >= gap / 2) d.push([x, y, s > 0 ? 1 : -1]); } return d; }
  var V8 = [-1, 7, 1], VX = [-0.5, 1.5, 0.5];
  var PRESETS = {
    example: { label: "the eight mails", view: V8, make: function () { return MAILS.map(function (p) { return p.slice(); }); } },
    blobs: { label: "two clouds with a gap", view: V8, make: function () { return clouds(24, [[2, 4.2], [4.2, 2]], 0.9); } },
    overlap: { label: "two clouds that overlap", view: V8, make: function () { return clouds(4, [[2.4, 3.8], [3.8, 2.4]], 0.9); } },
    xor: { label: "XOR: four corners", view: VX, make: function () { return XOR.map(function (p) { return p.slice(); }); } },
    ring: { label: "a disc in a ring", view: V8, make: function () { return ring(3, 40, 1.6, 3); } },
    empty: { label: "empty: paint your own", view: V8, make: function () { return []; } },
  };
  /* ---------- inputs ---------- */
  var FEAT = {
    plain: { label: "x₁ and x₂ only", names: ["x₁", "x₂"], f: function (p) { return [p[0], p[1], 1]; } },
    prod: { label: "also x₁ · x₂", names: ["x₁", "x₂", "x₁x₂"], f: function (p) { return [p[0], p[1], p[0] * p[1], 1]; } },
    squares: { label: "also x₁² and x₂²", names: ["x₁", "x₂", "x₁²", "x₂²"], f: function (p) { return [p[0], p[1], p[0] * p[0], p[1] * p[1], 1]; } },
  };
  function table(d, k) { var f = FEAT[k || "plain"].f; return { X: d.map(f), y: d.map(function (p) { return p[2]; }) }; }   // the last column is the 1 of the bias
  /* ---------- the rule ---------- */
  // w: weights with the bias at the end. A score of 0 counts as a mistake.
  function train(X, y, o) {
    o = o || {}; var w = o.w0 ? o.w0.slice() : X[0].map(function () { return 0; }), ups = [], eps = [], seen = {}, O = o.order || X.map(function (_, i) { return i; }), st = "max"; seen[w] = 1;
    for (var e = 1; e <= (o.max || 1000); e++) {
      var m = 0;
      O.forEach(function (i) { var s = dot(w, X[i]); if (y[i] * s <= TINY) { w = w.map(function (v, j) { return v + y[i] * X[i][j]; }); ups.push({ ep: e, i: i, s: s, w: w }); m++; } });
      eps.push(m); if (!m) { st = "converged"; break; } if (seen[w]) { st = "cycle"; break; } seen[w] = 1;
    }
    return { w: w, ups: ups, eps: eps, status: st };
  }
  function wrong(X, y, w) { var L = []; X.forEach(function (x, i) { if (y[i] * dot(w, x) <= TINY) L.push(i); }); return L; }
  /* ---------- the best direction: largest smallest y u.x with |u| = 1 ---------- */
  function solve(A, rhs) {
    var n = rhs.length, M = A.map(function (r, i) { return r.concat([rhs[i]]); }), i, j, k;
    for (i = 0; i < n; i++) { var p = i; for (k = i + 1; k < n; k++) if (Math.abs(M[k][i]) > Math.abs(M[p][i])) p = k; var t = M[i]; M[i] = M[p]; M[p] = t; if (Math.abs(M[i][i]) < 1e-12) return null; for (k = i + 1; k < n; k++) { var c = M[k][i] / M[i][i]; for (j = i; j <= n; j++) M[k][j] -= c * M[i][j]; } }
    var x = new Array(n); for (i = n - 1; i >= 0; i--) { var s = M[i][n]; for (j = i + 1; j < n; j++) s -= M[i][j] * x[j]; x[i] = s / M[i][i]; } return x;
  }
  function margin(X, y) {
    var n = X.length, D = X[0].length, a = new Array(n).fill(0), v = new Array(D).fill(0), q = X.map(function (x) { return dot(x, x); }), it, i, j;
    for (it = 0; it < 20000; it++) { var md = 0; for (i = 0; i < n; i++) { var an = Math.max(0, a[i] + (1 - y[i] * dot(v, X[i])) / q[i]), da = an - a[i]; if (da !== 0) { for (j = 0; j < D; j++) v[j] += da * y[i] * X[i][j]; a[i] = an; md = Math.max(md, Math.abs(da) * Math.sqrt(q[i])); } } if (md < 1e-13) break; if (norm(v) > 1e9) return null; }
    var A = X.map(function (x, k) { return x.map(function (t) { return y[k] * t; }); }), C = A.map(function (r, k) { return [dot(r, v), k]; }).sort(function (p, r) { return p[0] - r[0]; }).slice(0, 12).map(function (t) { return t[1]; }), bv = null, bn = Infinity;
    (function rec(s, S) {                                  // the optimum is fixed by at most D points: try all small groups of the 12 nearest
      if (S.length) { var l = solve(S.map(function (b) { return S.map(function (c) { return dot(A[b], A[c]); }); }), S.map(function () { return 1; })); if (l && l.every(function (t) { return t > -1e-12; })) { var vv = new Array(D).fill(0); S.forEach(function (b, t) { for (var h = 0; h < D; h++) vv[h] += l[t] * A[b][h]; }); var nn = norm(vv); if (nn < bn && A.every(function (r) { return dot(r, vv) >= 1 - 1e-9; })) { bn = nn; bv = vv; } } }
      if (S.length === D) return; for (var c = s; c < C.length; c++) rec(c + 1, S.concat([C[c]]));
    })(0, []);
    if (bv) v = bv; var nv = norm(v), u = v.map(function (t) { return t / nv; }), g = Infinity, R = 0; for (i = 0; i < n; i++) { g = Math.min(g, y[i] * dot(u, X[i])); R = Math.max(R, Math.sqrt(q[i])); }
    return g > 0 ? { u: u, gamma: g, R: R, bound: R * R / (g * g) } : null;
  }
  /* ---------- pictures: a (label +1) against b (label -1), N x d numbers in one flat list ---------- */
  function pictures(Z, Y, from, to, a, b) { var I = []; for (var i = from; i < to; i++) if (Y[i] === a || Y[i] === b) I.push(i); return I; }
  function big(d) { return { w: new Float64Array(d), b: 0, n: 0, eps: [], done: false }; }
  function bigScore(M, Z, o) { var s = M.b, w = M.w; for (var j = 0; j < w.length; j++) s += w[j] * Z[o + j]; return s; }
  function bigStep(M, Z, o, y) { if (y * bigScore(M, Z, o) > TINY) return false; for (var j = 0; j < M.w.length; j++) M.w[j] += y * Z[o + j]; M.b += y; M.n++; return true; }
  function bigEpoch(M, Z, Y, I, a, hook) { var d = M.w.length, m = 0; for (var k = 0; k < I.length; k++) if (bigStep(M, Z, I[k] * d, Y[I[k]] === a ? 1 : -1)) { m++; if (hook) hook(M); } M.eps.push(m); if (!m) M.done = true; return m; }
  function bigWrong(M, Z, Y, I, a) { var d = M.w.length; return I.filter(function (i) { return (Y[i] === a ? 1 : -1) * bigScore(M, Z, i * d) <= TINY; }); }
  function shuffle(n, r) { var a = [], i; for (i = 0; i < n; i++) a.push(i); for (i = n - 1; i > 0; i--) { var j = Math.floor(r() * (i + 1)), t = a[i]; a[i] = a[j]; a[j] = t; } return a; }
  var P = { TINY: TINY, dot: dot, norm: norm, lcg: lcg, gauss: gauss, MAILS: MAILS, XOR: XOR, FEVER: FEVER, IRIS: IRIS, clouds: clouds, ring: ring, gapCloud: gapCloud, PRESETS: PRESETS, FEAT: FEAT, table: table, train: train, wrong: wrong, margin: margin, pictures: pictures, big: big, bigScore: bigScore, bigStep: bigStep, bigEpoch: bigEpoch, bigWrong: bigWrong, shuffle: shuffle };
  if (typeof module !== "undefined" && module.exports) module.exports = P; else root.PT = P;
})(typeof window !== "undefined" ? window : this);
