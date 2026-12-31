/* K-means: the calculations of kmstep.html (03-17), without any drawing. Also run in Node by demo-builds/check_kmstep.py and make_figures_km.py.
 * The painted data sets, the generator rng() and the seeding initCentres() are taken over unchanged from the studio's older demo cluster.js.
 * Written for the Hands-on AI Teaching Studio. Licence: MIT. */
(function (root) {
  "use strict";
  function range(n) { var a = []; for (var i = 0; i < n; i++) a.push(i); return a; }
  function sum(L) { var s = 0; for (var i = 0; i < L.length; i++) s += L[i]; return s; }
  function mean(L) { return sum(L) / L.length; }
  function sd(L) { var m = mean(L); return Math.sqrt(mean(L.map(function (v) { return (v - m) * (v - m); }))); }
  function rng(seed) {                                   // mulberry32, as in cluster.js
    var s = seed >>> 0;
    return function () { s = (s + 0x6D2B79F5) >>> 0; var t = s; t = Math.imul(t ^ (t >>> 15), t | 1); t ^= t + Math.imul(t ^ (t >>> 7), t | 61); return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
  }
  function gauss(r) { var u = 1 - r(), v = r(); return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v); }

  /* ---------- ten houses ---------- */
  var HOUSES = [[3, 2], [2, 4], [2, 3], [3, 3], [7, 3], [10, 6], [7, 5], [8, 6], [3, 9], [3, 8]], IDS = "ABCDEFGHKL".split("");
  var GOOD = [2, 5, 7], STUCK = [1, 2, 9];               // starts: lockers at C, F, H (finds 15.5) and at B, C, L (stops at 52.6)

  /* ---------- the algorithm, for points of any dimension ---------- */
  function d2(a, b) { var s = 0; for (var j = 0; j < a.length; j++) s += (a[j] - b[j]) * (a[j] - b[j]); return s; }
  function nearest(x, C) { var b = 0, bd = Infinity; for (var j = 0; j < C.length; j++) { var d = d2(x, C[j]); if (d < bd) { bd = d; b = j; } } return b; }
  function assign(X, C) { return X.map(function (x) { return nearest(x, C); }); }
  function centre(X, idx) { return X[0].map(function (_, j) { return mean(idx.map(function (i) { return X[i][j]; })); }); }
  function members(L, j) { var a = []; L.forEach(function (l, i) { if (l === j) a.push(i); }); return a; }
  function update(X, L, C) { return C.map(function (c, j) { var m = members(L, j); return m.length ? centre(X, m) : c.slice(); }); }   // an empty cluster keeps its centre
  function cost(X, L, C) { return sum(X.map(function (x, i) { return d2(x, C[L[i]]); })); }
  function same(a, b) { return a.every(function (v, i) { return v === b[i]; }); }
  // every half-step: { kind: "start" | "assign" | "update", C, L, J }; ends when an assignment changes nothing
  function lloyd(X, C, max) {
    var H = [{ kind: "start", C: C.map(function (c) { return c.slice(); }), L: null, J: null }], L = null;
    for (var t = 0; t < (max || 500); t++) {
      var N = assign(X, C); if (L && same(N, L)) break; L = N; H.push({ kind: "assign", C: C, L: L, J: cost(X, L, C) });
      C = update(X, L, C); H.push({ kind: "update", C: C, L: L, J: cost(X, L, C) });
    }
    return { H: H, C: C, L: L, J: cost(X, L, C), rounds: (H.length - 1) / 2 };
  }
  function pickPts(X, I) { return I.map(function (i) { return X[i].slice(); }); }
  function comb(n, k) { var out = []; (function go(a, s) { if (a.length === k) { out.push(a); return; } for (var i = s; i < n; i++) go(a.concat(i), i + 1); })([], 0); return out; }
  function allStarts(X, k) { return comb(X.length, k).map(function (s) { var r = lloyd(X, pickPts(X, s)); return { s: s, J: r.J, r: r }; }); }
  // the best of all partitions into k groups, by trying every one (small n only)
  function best(X, k) {
    var n = X.length, d = X[0].length, bJ = Infinity, bL = null, L = [], S = range(k).map(function () { return new Array(d).fill(0); }), N = new Array(k).fill(0), Q = new Array(k).fill(0);
    (function go(i, m) {
      if (n - i < k - m) return;
      if (i === n) { var J = 0; for (var j = 0; j < k; j++) { var q = 0; for (var a = 0; a < d; a++) q += S[j][a] * S[j][a]; J += Q[j] - q / N[j]; } if (J < bJ - 1e-9) { bJ = J; bL = L.slice(); } return; }
      var x = X[i], z = sum(x.map(function (v) { return v * v; }));
      for (var g = 0; g <= Math.min(m, k - 1); g++) { L[i] = g; N[g]++; Q[g] += z; x.forEach(function (v, a) { S[g][a] += v; }); go(i + 1, Math.max(m, g + 1)); N[g]--; Q[g] -= z; x.forEach(function (v, a) { S[g][a] -= v; }); }
    })(0, 0);
    return { J: Math.max(0, bJ), L: bL, C: range(k).map(function (j) { return centre(X, members(bL, j)); }) };
  }
  function stirling(n, k) { var s = 0, c = 1, f = 1; for (var j = 0; j <= k; j++) { s += (j % 2 ? -1 : 1) * c * Math.pow(k - j, n); c = c * (k - j) / (j + 1); } for (j = 2; j <= k; j++) f *= j; return s / f; }
  // moving one point from its group a to group b changes the cost by nb/(nb+1) d(x,b)^2 - na/(na-1) d(x,a)^2 (Hartigan)
  function moves(X, L, C) {
    var N = C.map(function (_, j) { return members(L, j).length; }), M = [];
    X.forEach(function (x, i) { var a = L[i]; if (N[a] < 2) return; C.forEach(function (c, b) { if (b === a) return; M.push({ i: i, a: a, b: b, gain: N[b] / (N[b] + 1) * d2(x, c) - N[a] / (N[a] - 1) * d2(x, C[a]) }); }); });
    return M.sort(function (p, q) { return p.gain - q.gain; });
  }
  function hartigan(X, L, C) { var H = [{ L: L.slice(), C: C, J: cost(X, L, C), m: null }]; for (var t = 0; t < 200; t++) { var m = moves(X, L, C)[0]; if (!m || m.gain > -1e-9) break; L = L.slice(); L[m.i] = m.b; C = update(X, L, C); H.push({ L: L, C: C, J: cost(X, L, C), m: m }); } return H; }

  /* ---------- starts ---------- */
  function groupChance(k) { var p = 1; for (var j = 1; j <= k; j++) p *= j / k; return p; }                                          // k!/k^k
  function initCentres(X, k, method, seed) {             // "random": k different points; "k-means++": greedy, as scikit-learn; "plain++": one draw per centre; "first": the first k points
    var r = rng(seed * 7919 + 17), n = X.length, C = [], I = [];
    if (!n) return C;
    k = Math.min(k, n);
    if (method === "first") return X.slice(0, k).map(function (x) { return x.slice(); });
    if (method === "random") {
      var idx = range(n);
      for (var j = 0; j < k; j++) { var m = j + Math.floor(r() * (n - j)), t = idx[j]; idx[j] = idx[m]; idx[m] = t; C.push(X[idx[j]].slice()); }
      return C;
    }
    var trials = method === "plain++" ? 1 : 2 + Math.floor(Math.log(k));
    I.push(Math.floor(r() * n)); C.push(X[I[0]].slice());
    var closest = X.map(function (x) { return d2(x, C[0]); });
    for (var c = 1; c < k; c++) {
      var pot = sum(closest), bi = null, bp = Infinity, bD = null;
      for (var t2 = 0; t2 < trials; t2++) {
        var u = r() * pot, acc = 0, cand = n - 1;
        for (var q = 0; q < n; q++) { acc += closest[q]; if (acc >= u) { cand = q; break; } }
        var dnew = X.map(function (x, q2) { return Math.min(closest[q2], d2(x, X[cand])); }), pnew = sum(dnew);
        if (pnew < bp) { bp = pnew; bi = cand; bD = dnew; }
      }
      C.push(X[bi].slice()); closest = bD;
    }
    return C;
  }
  function run(X, k, method, seed) { return lloyd(X, initCentres(X, k, method, seed)); }
  function bestOf(X, k, method, R, seed0) { var b = null; for (var s = 0; s < R; s++) { var q = run(X, k, method, (seed0 || 1) + s); if (!b || q.J < b.J - 1e-9) { b = q; b.seed = (seed0 || 1) + s; } } return b; }

  /* ---------- how many groups ---------- */
  function split(X, L, k) { var m = centre(X, range(X.length)), T = sum(X.map(function (x) { return d2(x, m); })), C = range(k).map(function (j) { return centre(X, members(L, j)); }), W = cost(X, L, C); return { T: T, W: W, B: sum(C.map(function (c, j) { return members(L, j).length * d2(c, m); })), m: m }; }
  function silhouette(X, L) {                            // s = (b - a) / max(a, b); 0 for a point that is alone in its group, without another group, or if all distances are 0
    var k = Math.max.apply(null, L) + 1, N = range(k).map(function (j) { return members(L, j).length; });
    return X.map(function (x, i) { var S = new Array(k).fill(0); X.forEach(function (y, q) { S[L[q]] += Math.sqrt(d2(x, y)); }); var a = N[L[i]] > 1 ? S[L[i]] / (N[L[i]] - 1) : 0, b = Infinity, g = -1; S.forEach(function (v, j) { if (j !== L[i] && N[j] && v / N[j] < b) { b = v / N[j]; g = j; } }); return { a: a, b: b, g: g, s: N[L[i]] > 1 && isFinite(b) && Math.max(a, b) > 0 ? (b - a) / Math.max(a, b) : 0 }; });
  }
  function elbow(X, K, R) { return range(K).map(function (k) { return bestOf(X, k + 1, "k-means++", R || 10).J; }); }
  function gap(X, K, B) {                                // log cost of uniform points in the same box minus log cost of the data (Tibshirani, Walther and Hastie)
    var lo = X[0].map(function (_, j) { return Math.min.apply(null, X.map(function (x) { return x[j]; })); }), hi = X[0].map(function (_, j) { return Math.max.apply(null, X.map(function (x) { return x[j]; })); }), r = rng(77), D = elbow(X, K, 6).map(Math.log);
    var U = range(B).map(function () { var Z = X.map(function () { return lo.map(function (l, j) { return l + r() * (hi[j] - l); }); }); return elbow(Z, K, 3).map(Math.log); });
    var g = D.map(function (v, k) { var c = U.map(function (u) { return u[k]; }); return { k: k + 1, d: v, u: mean(c), g: mean(c) - v, s: sd(c) * Math.sqrt(1 + 1 / B) }; }), pick = K; for (var k = 0; k < K - 1; k++) if (g[k].g >= g[k + 1].g - g[k + 1].s) { pick = k + 1; break; } return { rows: g, pick: pick };
  }

  /* ---------- comparing with known labels ---------- */
  function table(L, Y, k, q) { var T = range(k).map(function () { return new Array(q).fill(0); }); L.forEach(function (l, i) { T[l][Y[i]]++; }); return T; }
  function purity(T) { return sum(T.map(function (r) { return Math.max.apply(null, r); })) / sum(T.map(sum)); }
  function ari(T) { var c2 = function (n) { return n * (n - 1) / 2; }, n = sum(T.map(sum)), a = sum(T.map(function (r) { return c2(sum(r)); })), b = sum(T[0].map(function (_, j) { return c2(sum(T.map(function (r) { return r[j]; }))); })), s = sum(T.map(function (r) { return sum(r.map(c2)); })), e = a * b / c2(n); return (a + b) / 2 === e ? 1 : (s - e) / ((a + b) / 2 - e); }

  /* ---------- data ---------- */
  function blob(r, X, n, cx, cy, sx, sy) { for (var i = 0; i < n; i++) X.push([cx + sx * gauss(r), cy + (sy == null ? sx : sy) * gauss(r)]); }
  var PRESETS = {
    blobs3: { label: "Three round groups", truth: function (i) { return Math.floor(i / 40); }, make: function (r, X) { blob(r, X, 40, -2.3, 1.8, 0.7); blob(r, X, 40, 2.2, 1.9, 0.7); blob(r, X, 40, 0, -2.2, 0.7); } },
    blobs4: { label: "Four round groups", truth: function (i) { return Math.floor(i / 30); }, make: function (r, X) { blob(r, X, 30, -2.6, 2.4, 0.55); blob(r, X, 30, -2.0, -2.5, 0.55); blob(r, X, 30, 2.4, 2.6, 0.55); blob(r, X, 30, 2.6, -2.2, 0.55); } },
    uneven: { label: "Big group + small group", truth: function (i) { return i < 90 ? 0 : 1; }, make: function (r, X) { blob(r, X, 90, -1.4, 0, 1.25); blob(r, X, 20, 2.6, 0.4, 0.35); } },
    stretched: { label: "Stretched groups", truth: function (i) { return Math.floor(i / 40); }, make: function (r, X) {
      for (var c = 0; c < 3; c++) for (var i = 0; i < 40; i++) { var a = 2.2 * gauss(r), b = 0.28 * gauss(r); X.push([0.8 * a + b - 0.6, 0.55 * a - b + (c - 1) * 2.4]); } } },
    moons: { label: "Two moons", truth: function (i) { return i % 2; }, make: function (r, X) {
      for (var i = 0; i < 120; i++) { var t = Math.PI * r(), c = i % 2, x = c ? 1 - Math.cos(t) : Math.cos(t), z = c ? 0.5 - Math.sin(t) : Math.sin(t);
        X.push([2.6 * (x - 0.5) + 0.22 * gauss(r), 2.6 * (z - 0.25) + 0.22 * gauss(r)]); } } },
    rings: { label: "Ring around a centre", truth: function (i) { return i < 45 ? 0 : 1; }, make: function (r, X) {
      for (var i = 0; i < 130; i++) { var t = 2 * Math.PI * r(), inner = i < 45, rad = (inner ? 1.0 : 3.4) + 0.2 * gauss(r); X.push([rad * Math.cos(t), rad * Math.sin(t)]); } } },
    noisy: { label: "Three groups + noise", truth: null, make: function (r, X) {
      blob(r, X, 35, -2.3, 1.8, 0.55); blob(r, X, 35, 2.2, 1.9, 0.55); blob(r, X, 35, 0, -2.2, 0.55);
      for (var i = 0; i < 25; i++) X.push([(r() * 2 - 1) * 4.6, (r() * 2 - 1) * 4.6]); } },
    uniform: { label: "No groups at all", truth: null, make: function (r, X) { for (var i = 0; i < 120; i++) X.push([(r() * 2 - 1) * 4.2, (r() * 2 - 1) * 4.2]); } },
    empty: { label: "Empty — paint your own", truth: null, make: function () {} },
  };
  function preset(name) {                                // the same points as cluster.js; Y holds the group each point was made from
    var X = [], P = PRESETS[name], out = { X: [], Y: [] }; P.make(rng(23 + name.length * 11), X);
    X.forEach(function (p, i) { var q = [Math.round(p[0] * 1000) / 1000, Math.round(p[1] * 1000) / 1000]; if (Math.abs(q[0]) < 4.95 && Math.abs(q[1]) < 4.95) { out.X.push(q); out.Y.push(P.truth ? P.truth(i) : 0); } }); return out;
  }
  function standardize(X) { var m = X[0].map(function (_, j) { return mean(X.map(function (x) { return x[j]; })); }), s = X[0].map(function (_, j) { return sd(X.map(function (x) { return x[j]; })); }); return X.map(function (x) { return x.map(function (v, j) { return (v - m[j]) / s[j]; }); }); }

  // the region of centre j inside a box [x0, x1, y0, y1]: cut the box with the perpendicular bisector to every other centre
  function region(C, j, B) {
    var P = [[B[0], B[2]], [B[1], B[2]], [B[1], B[3]], [B[0], B[3]]];
    C.forEach(function (c, q) {
      if (q === j || d2(c, C[j]) < 1e-12) return;
      var a = [c[0] - C[j][0], c[1] - C[j][1]], b = (c[0] * c[0] + c[1] * c[1] - C[j][0] * C[j][0] - C[j][1] * C[j][1]) / 2, f = function (p) { return a[0] * p[0] + a[1] * p[1] - b; }, N = [];
      P.forEach(function (p, i) { var n = P[(i + 1) % P.length], u = f(p), v = f(n); if (u <= 0) N.push(p); if ((u < 0 && v > 0) || (u > 0 && v < 0)) N.push([p[0] + (n[0] - p[0]) * u / (u - v), p[1] + (n[1] - p[1]) * u / (u - v)]); }); P = N;
    });
    return P;
  }

  /* ---------- soft assignment: Gaussians with the same width s ---------- */
  function soft(x, C, s) { var D = C.map(function (c) { return d2(x, c); }), m = Math.min.apply(null, D), e = D.map(function (d) { return Math.exp(-(d - m) / (2 * s * s)); }), z = sum(e); return e.map(function (v) { return v / z; }); }

  /* ---------- fast version for pictures: X is one long array of n x d numbers ---------- */
  function Big(X, n, d) {
    var nx = new Float64Array(n); for (var i = 0; i < n; i++) { var s = 0; for (var j = 0; j < d; j++) s += X[i * d + j] * X[i * d + j]; nx[i] = s; }
    function dist(i, C, c) { var s = 0, a = i * d, b = c * d; for (var j = 0; j < d; j++) { var q = X[a + j] - C[b + j]; s += q * q; } return s; }
    function seed(k, method, sd0) {
      var r = rng(sd0 * 7919 + 17), C = new Float64Array(k * d), I = [], put = function (c, i) { I.push(i); for (var j = 0; j < d; j++) C[c * d + j] = X[i * d + j]; };
      if (method === "random") { while (I.length < k) { var i = Math.floor(r() * n); if (I.indexOf(i) < 0) put(I.length, i); } return C; }
      put(0, Math.floor(r() * n)); var D = new Float64Array(n), i2; for (i2 = 0; i2 < n; i2++) D[i2] = dist(i2, C, 0);
      for (var c = 1; c < k; c++) { var p = 0; for (i2 = 0; i2 < n; i2++) p += D[i2]; var u = r() * p, a = 0, w = n - 1; for (i2 = 0; i2 < n; i2++) { a += D[i2]; if (a >= u) { w = i2; break; } } put(c, w); for (i2 = 0; i2 < n; i2++) { var q = dist(i2, C, c); if (q < D[i2]) D[i2] = q; } }
      return C;
    }
    function start(k, method, sd0) { return { k: k, C: seed(k, method, sd0), L: new Int32Array(n).fill(-1), J: null, JS: [], round: 0, done: false, N: new Int32Array(k), work: 0 }; }
    function step(M) {                                   // one round: assign all images, then move all centres; J is the cost after the assignment
      var k = M.k, C = M.C, ch = 0, J = 0, S = new Float64Array(k * d), N = new Int32Array(k), i, j, c;
      for (i = 0; i < n; i++) { var b = 0, bd = Infinity; for (c = 0; c < k; c++) { var q = 0, a = i * d, e = c * d; for (j = 0; j < d; j++) { var z = X[a + j] - C[e + j]; q += z * z; if (q >= bd) break; } if (q < bd) { bd = q; b = c; } } if (M.L[i] !== b) { ch++; M.L[i] = b; } J += bd; N[b]++; for (j = 0; j < d; j++) S[b * d + j] += X[i * d + j]; }
      M.J = J; M.N = N; M.changed = ch; M.work += n * k; if (!ch) { M.done = true; return M; }
      for (c = 0; c < k; c++) if (N[c]) for (j = 0; j < d; j++) C[c * d + j] = S[c * d + j] / N[c];
      M.JS.push(J); M.round++; return M;
    }
    function full(k, method, sd0, max) { var M = start(k, method, sd0); while (!M.done && M.round < (max || 300)) step(M); return M; }
    function costOf(C, k) { var J = 0; for (var i = 0; i < n; i++) { var bd = Infinity; for (var c = 0; c < k; c++) { var q = dist(i, C, c); if (q < bd) bd = q; } J += bd; } return J; }
    function mini(k, sd0, size, T, every) {              // mini-batch k-means (Sculley 2010): each centre is the running mean of all images it has received
      var r = rng(sd0 * 31 + 5), C = seed(k, "k-means++", sd0), N = new Float64Array(k), out = [{ work: 0, J: costOf(C, k) }];
      for (var t = 1; t <= T; t++) { var I = [], W = []; for (var b = 0; b < size; b++) { var i = Math.floor(r() * n), w = 0, bd = Infinity; for (var c = 0; c < k; c++) { var q = dist(i, C, c); if (q < bd) { bd = q; w = c; } } I.push(i); W.push(w); } I.forEach(function (i, z) { var c = W[z]; N[c]++; for (var j = 0; j < d; j++) C[c * d + j] += (X[i * d + j] - C[c * d + j]) / N[c]; }); if (t % every === 0) out.push({ work: t * size * k, J: costOf(C, k) }); }
      return { C: C, trace: out };
    }
    return { n: n, d: d, X: X, start: start, step: step, full: full, costOf: costOf, mini: mini, dist: dist, zero: sum(nx) };
  }
  // name every cluster after the digit it holds most often; returns the table and the share of images that carry the right name
  function naming(L, Y, k) { var T = table(Array.from(L), Y, k, 10); return { T: T, name: T.map(function (r) { return r.indexOf(Math.max.apply(null, r)); }), right: purity(T), ari: ari(T) }; }

  var KM = { range: range, sum: sum, mean: mean, sd: sd, rng: rng, gauss: gauss, HOUSES: HOUSES, IDS: IDS, GOOD: GOOD, STUCK: STUCK, d2: d2, nearest: nearest, assign: assign, update: update, cost: cost, centre: centre, members: members, lloyd: lloyd, pickPts: pickPts, comb: comb, allStarts: allStarts, best: best, stirling: stirling, moves: moves, hartigan: hartigan, groupChance: groupChance, initCentres: initCentres, run: run, bestOf: bestOf, split: split, silhouette: silhouette, elbow: elbow, gap: gap, table: table, purity: purity, ari: ari, PRESETS: PRESETS, preset: preset, standardize: standardize, region: region, soft: soft, Big: Big, naming: naming };
  if (typeof module !== "undefined" && module.exports) module.exports = KM; else root.KM = KM;
})(this);
