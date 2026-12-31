/* Principal component analysis: the calculations of pcastep.js. Self-written for the Hands-on AI Teaching Studio. Licence: MIT.
 * mean, covariance (divided by n - 1), eigenvalues of a symmetric matrix (Jacobi rotations), scores, reconstructions, singular values,
 * two regression lines, example clouds. demo-builds/check_pcastep.py repeats the results with NumPy and scikit-learn. Needs kmlib.js.
 */
(function () {
  "use strict";
  var K = typeof module !== "undefined" && module.exports ? require("./kmlib.js") : window.KM;
  var range = K.range, sum = K.sum;
  var P5 = [[1, 2], [2, 1], [3, 4], [4, 3], [5, 5]], NAMES = ["A", "B", "C", "D", "E"];

  function dot(a, b) { var s = 0; for (var i = 0; i < a.length; i++) s += a[i] * b[i]; return s; }
  function unit(deg) { var t = deg * Math.PI / 180; return [Math.cos(t), Math.sin(t)]; }
  function meanOf(X) { return X[0].map(function (_, j) { return sum(X.map(function (x) { return x[j]; })) / X.length; }); }
  function centre(X, m) { m = m || meanOf(X); return X.map(function (x) { return x.map(function (v, j) { return v - m[j]; }); }); }
  function cov(X, m) { var C = centre(X, m), d = X[0].length; return range(d).map(function (i) { return range(d).map(function (j) { return sum(C.map(function (c) { return c[i] * c[j]; })) / (X.length - 1); }); }); }
  function quad(S, u) { return dot(u, S.map(function (r) { return dot(r, u); })); }
  function mul(S, u) { return S.map(function (r) { return dot(r, u); }); }

  /* eigenvalues (largest first) and unit eigenvectors (rows of V) of a symmetric matrix, by Jacobi rotations on flat arrays */
  function eigFlat(A, d) {
    var V = new Float64Array(d * d), i, j, p, q, k, off, tot = 0; for (i = 0; i < d; i++) V[i * d + i] = 1; for (i = 0; i < d * d; i++) tot += A[i] * A[i];
    for (var sweep = 0; sweep < 40; sweep++) {
      off = 0; for (p = 0; p < d; p++) for (q = p + 1; q < d; q++) off += A[p * d + q] * A[p * d + q]; if (off <= 1e-22 * tot) break; var small = sweep < 3 ? 0.2 * Math.sqrt(off) / d : 0;
      for (p = 0; p < d - 1; p++) for (q = p + 1; q < d; q++) {
        var a = A[p * d + q]; if (a === 0 || Math.abs(a) < small) continue; var app = A[p * d + p], aqq = A[q * d + q]; if (sweep > 3 && Math.abs(a) < 1e-17 * Math.sqrt(Math.abs(app * aqq))) { A[p * d + q] = A[q * d + p] = 0; continue; }
        var th = (aqq - app) / (2 * a), t = (th >= 0 ? 1 : -1) / (Math.abs(th) + Math.sqrt(th * th + 1)), c = 1 / Math.sqrt(t * t + 1), s = t * c;
        for (k = 0; k < d; k++) if (k !== p && k !== q) { var x = A[p * d + k], y = A[q * d + k]; A[p * d + k] = A[k * d + p] = c * x - s * y; A[q * d + k] = A[k * d + q] = s * x + c * y; }
        A[p * d + p] = app - t * a; A[q * d + q] = aqq + t * a; A[p * d + q] = A[q * d + p] = 0;
        for (k = 0; k < d; k++) { x = V[p * d + k]; y = V[q * d + k]; V[p * d + k] = c * x - s * y; V[q * d + k] = s * x + c * y; }
      }
    }
    var O = range(d).sort(function (u, v) { return A[v * d + v] - A[u * d + u]; }), l = O.map(function (o) { return Math.max(0, A[o * d + o]); }), W = new Float64Array(d * d);
    O.forEach(function (o, r) { var b = 0; for (j = 0; j < d; j++) if (Math.abs(V[o * d + j]) > Math.abs(b) + 1e-9) b = V[o * d + j]; var g = b < 0 ? -1 : 1; for (j = 0; j < d; j++) W[r * d + j] = g * V[o * d + j]; });
    return { l: l, V: W, d: d };
  }
  function eig(S) { var d = S.length, A = new Float64Array(d * d); S.forEach(function (r, i) { r.forEach(function (v, j) { A[i * d + j] = v; }); }); var E = eigFlat(A, d); var V = range(d).map(function (i) { return Array.from(E.V.subarray(i * d, i * d + d)); }); if (d === 2) V[1] = [-V[0][1], V[0][0]]; return { l: E.l, V: V }; }   // in the plane PC2 is PC1 turned by +90 degrees
  function pca(X, m) {                                    // small tables; m = another point than the mean (to show what goes wrong)
    m = m || meanOf(X); var S = cov(X, m), E = eig(S), C = centre(X, m);
    return { m: m, S: S, l: E.l, V: E.V, C: C, Z: C.map(function (c) { return E.V.map(function (v) { return dot(c, v); }); }), total: sum(E.l) };
  }
  function rebuild(m, V, z, k) { return m.map(function (v, j) { var s = v; for (var i = 0; i < k; i++) s += z[i] * V[i][j]; return s; }); }
  function angleOf(v) { var a = Math.atan2(v[1], v[0]) * 180 / Math.PI; return (a % 180 + 180) % 180; }
  /* slopes of the three lines through the mean: x2 from x1, x1 from x2, PC1 */
  function lines(X) { var S = cov(X), E = eig(S); return { y: S[0][1] / S[0][0], x: S[1][1] / S[0][1], pc: E.V[0][1] / E.V[0][0] }; }
  function standardize(X) { var m = meanOf(X), S = cov(X); return X.map(function (x) { return x.map(function (v, j) { return S[j][j] ? (v - m[j]) / Math.sqrt(S[j][j]) : 0; }); }); }

  /* large tables: n rows of d numbers in one flat array */
  function big(X, n, d) {
    var m = new Float64Array(d), A = new Float64Array(d * d), i, j, k, c = new Float64Array(d); for (i = 0; i < n; i++) for (j = 0; j < d; j++) m[j] += X[i * d + j]; for (j = 0; j < d; j++) m[j] /= n;
    for (i = 0; i < n; i++) { for (j = 0; j < d; j++) c[j] = X[i * d + j] - m[j]; for (j = 0; j < d; j++) { var q = c[j]; if (q !== 0) for (k = j; k < d; k++) A[j * d + k] += q * c[k]; } }
    for (j = 0; j < d; j++) for (k = j; k < d; k++) A[j * d + k] = A[k * d + j] = A[j * d + k] / (n - 1);
    var E = eigFlat(A, d), tot = sum(E.l), cum = [], s = 0; E.l.forEach(function (v) { s += v; cum.push(s / tot); });
    return { m: m, l: E.l, V: E.V, d: d, n: n, total: tot, cum: cum,
      scores: function (x, o, k) { var z = new Float64Array(k); o = o || 0; for (var i = 0; i < k; i++) { var t = 0; for (var j = 0; j < d; j++) t += (x[o + j] - m[j]) * E.V[i * d + j]; z[i] = t; } return z; },
      back: function (z, k) { var r = Float64Array.from(m); for (var i = 0; i < k; i++) for (var j = 0; j < d; j++) r[j] += z[i] * E.V[i * d + j]; return r; } };
  }
  function err(a, b, o) { var s = 0; for (var j = 0; j < a.length; j++) { var q = a[j] - b[(o || 0) + j]; s += q * q; } return s; }
  /* singular value decomposition of an r x c picture (r <= c) from the eigenvectors of A A' */
  function svd(A, r, c) {
    var G = new Float64Array(r * r), i, j, k; for (i = 0; i < r; i++) for (j = i; j < r; j++) { var s = 0; for (k = 0; k < c; k++) s += A[i * c + k] * A[j * c + k]; G[i * r + j] = G[j * r + i] = s; }
    var E = eigFlat(G, r), sg = E.l.map(Math.sqrt), R = new Float64Array(r * c); for (i = 0; i < r; i++) for (k = 0; k < c; k++) { s = 0; for (j = 0; j < r; j++) s += E.V[i * r + j] * A[j * c + k]; R[i * c + k] = s; }   // rows: sigma_i v_i
    return { s: sg, r: r, c: c, U: E.V, R: R, layers: function (a, b) { var o = new Float64Array(r * c); for (var i = a; i < b; i++) for (var y = 0; y < r; y++) { var u = E.V[i * r + y]; for (var x = 0; x < c; x++) o[y * c + x] += u * R[i * c + x]; } return o; } };
  }
  function noise(n, d, seed) { var g = K.rng(seed), X = new Float64Array(n * d); for (var i = 0; i < n * d; i++) X[i] = K.gauss(g); return X; }

  /* example clouds in the square from -5 to 5 (the first five as in the older demo pca.html) */
  function rng(seed) { var s = seed >>> 0; return function () { s = (s + 0x6D2B79F5) >>> 0; var t = s; t = Math.imul(t ^ (t >>> 15), t | 1); t ^= t + Math.imul(t ^ (t >>> 7), t | 61); return ((t ^ (t >>> 14)) >>> 0) / 4294967296; }; }
  function gauss(r) { var u = 1 - r(), v = r(); return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v); }
  function cloud(r, X, n, cx, cy, s1, s2, deg) { var u = unit(deg); for (var i = 0; i < n; i++) { var a = s1 * gauss(r), b = s2 * gauss(r); X.push([cx + u[0] * a - u[1] * b, cy + u[1] * a + u[0] * b]); } }
  var DATA = { five: "Five students", correlated: "Stretched cloud", round: "Round cloud", line: "Almost a line", groups: "Two groups", outlier: "Stretched cloud + outlier", stripes: "Two stripes", ring: "Ring", bow: "Bow", empty: "Empty: paint your own" };
  var MAKE = {
    five: function (r, X) { P5.forEach(function (p) { X.push([p[0] - 3, p[1] - 3]); }); },
    correlated: function (r, X) { cloud(r, X, 40, 0.3, 0.2, 1.9, 0.55, 32); }, round: function (r, X) { cloud(r, X, 40, 0, 0, 1.2, 1.2, 0); }, line: function (r, X) { cloud(r, X, 30, 0, 0, 2.2, 0.12, -25); },
    groups: function (r, X) { cloud(r, X, 20, -2, -1.3, 0.6, 0.6, 0); cloud(r, X, 20, 2, 1.3, 0.6, 0.6, 0); }, outlier: function (r, X) { cloud(r, X, 30, -0.5, 0.2, 1.8, 0.4, 10); X.push([1.2, 4.3]); },
    stripes: function (r, X) { cloud(r, X, 40, -0.35, 0.6, 1.9, 0.22, 30); cloud(r, X, 40, 0.35, -0.6, 1.9, 0.22, 30); },
    ring: function (r, X) { range(60).forEach(function (i) { var u = unit(6 * i), q = 3 + 0.18 * gauss(r); X.push([q * u[0], q * u[1]]); }); },
    bow: function (r, X) { range(60).forEach(function (i) { var t = -1 + 2 * i / 59; X.push([3.6 * t + 0.1 * gauss(r), 3.2 * t * t - 1.2 + 0.14 * gauss(r)]); }); },
    empty: function () {},
  };
  function preset(n) { var X = []; MAKE[n](rng(7), X); return X.map(function (p) { return p.map(function (v) { return Math.round(Math.max(-4.9, Math.min(4.9, v)) * 1000) / 1000; }); }); }
  /* a flat fish in space: long along one direction, high along the second, thin along the third, turned to a skew position */
  function fish() {
    var r = rng(4), X = [], T = []; while (X.length < 260) { var x = -1 + 2 * r(), y = -1 + 2 * r(); if (x * x + y * y <= 1) { X.push([2.4 * x + 0.5, 1.05 * y, 0.35 * (r() - 0.5) * 2 * Math.sqrt(1 - x * x)]); T.push(0); } }
    while (X.length < 340) { var a = r(), b = (2 * r() - 1); X.push([-1.7 - 1.3 * a, b * (0.15 + 1.1 * a), 0.08 * (r() - 0.5)]); T.push(1); }
    X.push([1.95, 0.3, 0.12]); T.push(2);
    var Q = rot(0.7, 0.5, 0.9), Y = X.map(function (p) { return mul(Q, p); }); return { X: centre(Y), T: T };
  }
  function rot(a, b, c) { var A = [[Math.cos(a), -Math.sin(a), 0], [Math.sin(a), Math.cos(a), 0], [0, 0, 1]], B = [[Math.cos(b), 0, Math.sin(b)], [0, 1, 0], [-Math.sin(b), 0, Math.cos(b)]], C = [[1, 0, 0], [0, Math.cos(c), -Math.sin(c)], [0, Math.sin(c), Math.cos(c)]]; return mm(A, mm(B, C)); }
  function mm(A, B) { return A.map(function (r) { return B[0].map(function (_, j) { return sum(r.map(function (v, k) { return v * B[k][j]; })); }); }); }

  var API = { K: K, P5: P5, NAMES: NAMES, DATA: DATA, preset: preset, fish: fish, rot: rot, mm: mm, dot: dot, unit: unit, meanOf: meanOf, centre: centre, cov: cov, quad: quad, mul: mul, eig: eig, eigFlat: eigFlat, pca: pca, rebuild: rebuild, angleOf: angleOf, lines: lines, standardize: standardize, big: big, err: err, svd: svd, noise: noise };
  if (typeof module !== "undefined" && module.exports) module.exports = API; else window.PC = API;
})();
