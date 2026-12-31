/* Neighbour embedding: t-SNE (exact) and UMAP (graph, curve and layout), plus small test data. Written for the Hands-on AI Teaching Studio. Licence: MIT.
 * Written from the formulas in van der Maaten and Hinton (2008) and McInnes, Healy and Melville (2018); no code taken. Points are stored row by row in one Float64Array.
 * demo-builds/check_nestep.py compares the results with scikit-learn and umap-learn. Works in the browser (after kmlib.js) and in Node.
 */
(function () {
  "use strict";
  var K = typeof require === "function" && typeof window === "undefined" ? require("./kmlib.js") : window.KM, range = K.range;
  function flat(X) { var d = X[0].length, A = new Float64Array(X.length * d); X.forEach(function (r, i) { for (var j = 0; j < d; j++) A[i * d + j] = r[j]; }); return A; }
  // all squared distances, n x n
  function sqd(A, n, d) { var D = new Float64Array(n * n), i, j, k, s, t; for (i = 0; i < n; i++) for (j = i + 1; j < n; j++) { s = 0; for (k = 0; k < d; k++) { t = A[i * d + k] - A[j * d + k]; s += t * t; } D[i * n + j] = D[j * n + i] = s; } return D; }
  // chances of house i for a given width sigma
  function row(D, n, i, sig) { var p = new Float64Array(n), m = Infinity, s = 0, j, b = 1 / (2 * sig * sig); for (j = 0; j < n; j++) if (j !== i) m = Math.min(m, D[i * n + j]); for (j = 0; j < n; j++) if (j !== i) s += p[j] = Math.exp(-(D[i * n + j] - m) * b); for (j = 0; j < n; j++) p[j] /= s; return p; }
  function entropy(p) { var h = 0; for (var j = 0; j < p.length; j++) if (p[j] > 0) h -= p[j] * Math.log(p[j]); return h; }      // in nats
  function perplexity(p) { return Math.exp(entropy(p)); }
  // every point gets the width that gives the wanted perplexity (bisection on beta = 1 / 2 sigma^2)
  function cond(D, n, perp) {
    var P = new Float64Array(n * n), S = new Float64Array(n), T = Math.log(perp), w = new Float64Array(n), i, j;
    for (i = 0; i < n; i++) {
      var m = Infinity, a = 0, b = Infinity, av = 0; for (j = 0; j < n; j++) if (j !== i) { m = Math.min(m, D[i * n + j]); av += D[i * n + j]; } var beta = (n - 1) / Math.max(av, 1e-12), s, h;
      for (var t = 0; t < 200; t++) { s = 0; h = 0; for (j = 0; j < n; j++) { if (j === i) { w[j] = 0; continue; } var e = D[i * n + j] - m; w[j] = Math.exp(-e * beta); s += w[j]; h += w[j] * e; } h = Math.log(s) + beta * h / s; if (Math.abs(h - T) < 1e-7) break; if (h > T) { a = beta; beta = b === Infinity ? beta * 2 : (beta + b) / 2; } else { b = beta; beta = (a + beta) / 2; } }
      for (j = 0; j < n; j++) P[i * n + j] = w[j] / s; S[i] = Math.sqrt(1 / (2 * beta));
    }
    return { P: P, sigma: S };
  }
  function joint(C, n) { var P = new Float64Array(n * n); for (var i = 0; i < n; i++) for (var j = 0; j < n; j++) P[i * n + j] = (C[i * n + j] + C[j * n + i]) / (2 * n); return P; }
  function affin(X, n, d, perp) { return joint(cond(sqd(X, n, d), n, Math.min(perp, (n - 1) * 0.95)).P, n); }
  // similarities of the map
  function qmat(Y, n) { var Q = new Float64Array(n * n), s = 0, i, j; for (i = 0; i < n; i++) for (j = i + 1; j < n; j++) { var a = Y[2 * i] - Y[2 * j], b = Y[2 * i + 1] - Y[2 * j + 1], q = 1 / (1 + a * a + b * b); Q[i * n + j] = Q[j * n + i] = q; s += 2 * q; } for (i = 0; i < n * n; i++) Q[i] /= s; return { Q: Q, Z: s }; }
  function kl(P, Y, n) { var Q = qmat(Y, n).Q, s = 0; for (var i = 0; i < n * n; i++) if (P[i] > 0) s += P[i] * Math.log(P[i] / Math.max(Q[i], 1e-12)); return s; }
  function grad(P, Y, n, ex, G) {                         // gradient of KL; ex multiplies P (early exaggeration); returns KL without ex
    G = G || new Float64Array(2 * n); G.fill(0); var N = grad.b && grad.b.length === n * n ? grad.b : (grad.b = new Float64Array(n * n)), s = 0, i, j, k = 0; ex = ex || 1;
    for (i = 0; i < n; i++) for (j = i + 1; j < n; j++) { var a = Y[2 * i] - Y[2 * j], b = Y[2 * i + 1] - Y[2 * j + 1]; s += 2 * (N[i * n + j] = 1 / (1 + a * a + b * b)); }
    for (i = 0; i < n; i++) for (j = i + 1; j < n; j++) { var q = N[i * n + j], p = P[i * n + j], f = 4 * (ex * p - q / s) * q, u = f * (Y[2 * i] - Y[2 * j]), v = f * (Y[2 * i + 1] - Y[2 * j + 1]); G[2 * i] += u; G[2 * i + 1] += v; G[2 * j] -= u; G[2 * j + 1] -= v; if (p > 1e-300) k += 2 * p * Math.log(p * s / q); }
    grad.kl = k; return G;
  }
  function start(n, seed, sd) { var g = K.rng(seed), Y = new Float64Array(2 * n); for (var i = 0; i < 2 * n; i++) Y[i] = (sd || 1e-4) * K.gauss(g); return Y; }
  /* one run of t-SNE; o: { Y, lr, ex: 12, stop: 250, seed }. step(k) makes k steps: momentum 0.5, then 0.8, and gains, as in the paper and in scikit-learn */
  function tsne(P, n, o) {
    o = o || {}; var ex = o.ex == null ? 12 : o.ex, stop = o.stop == null ? 250 : o.stop, S = { Y: o.Y ? Float64Array.from(o.Y) : start(n, o.seed || 0), it: 0, kls: [], kl: NaN, n: n }, U = new Float64Array(2 * n), A = new Float64Array(2 * n).fill(1), G = new Float64Array(2 * n), lr = o.lr || Math.max(n / Math.max(ex, 1) / 4, 50);
    S.step = function (k) {
      for (var t = 0; t < (k || 1); t++) {
        var early = S.it < stop, mo = early ? 0.5 : 0.8, i, mx = 0, my = 0; grad(P, S.Y, n, early ? ex : 1, G); S.kl = grad.kl; if (S.it % 10 === 0) S.kls.push([S.it, S.kl]);
        for (i = 0; i < 2 * n; i++) { A[i] = Math.max(0.01, G[i] * U[i] < 0 ? A[i] + 0.2 : A[i] * 0.8); U[i] = mo * U[i] - lr * A[i] * G[i]; S.Y[i] += U[i]; }
        for (i = 0; i < n; i++) { mx += S.Y[2 * i]; my += S.Y[2 * i + 1]; } mx /= n; my /= n; for (i = 0; i < n; i++) { S.Y[2 * i] -= mx; S.Y[2 * i + 1] -= my; } S.it++;
      }
      return S;
    };
    return S;
  }
  // the k nearest other points of every point
  function knn(D, n, k) { var I = []; for (var i = 0; i < n; i++) { var L = []; for (var j = 0; j < n; j++) if (j !== i) L.push(j); L.sort(function (a, b) { return D[i * n + a] - D[i * n + b] || a - b; }); I.push(L.slice(0, k)); } return I; }
  /* UMAP's graph. k = n_neighbors counts the point itself, as in umap-learn. rho = distance to the nearest neighbour; the weights add up to log2(k) */
  function fuzzy(D, n, k) {
    var I = knn(D, n, k - 1), T = Math.log(k) / Math.LN2, R = [], S = [], W = new Float64Array(n * n), i;
    for (i = 0; i < n; i++) {
      var d = I[i].map(function (j) { return Math.sqrt(D[i * n + j]); }), r = 0, a = 0, b = Infinity, m = 1, s, t; for (t = 0; t < d.length; t++) if (d[t] > 0) { r = d[t]; break; }
      for (t = 0; t < 64; t++) { s = 0; d.forEach(function (v) { s += Math.exp(-Math.max(0, v - r) / m); }); if (Math.abs(s - T) < 1e-5) break; if (s > T) { b = m; m = (a + b) / 2; } else { a = m; m = b === Infinity ? m * 2 : (a + b) / 2; } }
      m = Math.max(m, 1e-3 * K.mean(d)); R.push(r); S.push(m); I[i].forEach(function (j, q) { W[i * n + j] = Math.exp(-Math.max(0, d[q] - r) / m); });
    }
    var V = new Float64Array(n * n), E = []; for (i = 0; i < n; i++) for (var j = i + 1; j < n; j++) { var p = W[i * n + j], q = W[j * n + i], v = p + q - p * q; V[i * n + j] = V[j * n + i] = v; if (v > 0) E.push([i, j, v]); }
    return { I: I, rho: R, sigma: S, W: W, V: V, E: E };
  }
  function pieces(E, n) { var p = range(n), c = n; function f(i) { while (p[i] !== i) i = p[i] = p[p[i]]; return i; } E.forEach(function (e) { var a = f(e[0]), b = f(e[1]); if (a !== b) { p[a] = b; c--; } }); return c; }
  // the curve 1 / (1 + a d^(2b)) that is closest to: 1 up to min_dist, then exp(-(d - min_dist)); least squares on 300 points (Levenberg-Marquardt)
  function ab(md) {
    var X = range(300).map(function (i) { return i * 3 / 299; }), T = X.map(function (x) { return x < md ? 1 : Math.exp(-(x - md)); }), a = 1, b = 1, lam = 1e-3;
    function err(a, b) { var s = 0; X.forEach(function (x, i) { var r = 1 / (1 + a * Math.pow(x, 2 * b)) - T[i]; s += r * r; }); return s; } var e = err(a, b);
    for (var t = 0; t < 200; t++) {
      var A = 0, B = 0, C = 0, u = 0, v = 0; X.forEach(function (x, i) { if (!x) return; var p = Math.pow(x, 2 * b), f = 1 / (1 + a * p), r = f - T[i], fa = -p * f * f, fb = -a * p * 2 * Math.log(x) * f * f; A += fa * fa; B += fa * fb; C += fb * fb; u += fa * r; v += fb * r; });
      var A1 = A * (1 + lam), C1 = C * (1 + lam), det = A1 * C1 - B * B, da = -(C1 * u - B * v) / det, db = -(A1 * v - B * u) / det, n = a + da > 0 && b + db > 0 ? err(a + da, b + db) : Infinity;
      if (n < e) { var q = e - n; a += da; b += db; e = n; lam /= 5; if (q < 1e-15) break; } else { lam *= 5; if (lam > 1e12) break; }
    }
    return { a: a, b: b };
  }
  /* the layout by sampling: every edge is pulled as often as its weight says; after each pull five random points are pushed away. The step size falls to 0 */
  function umap(G, n, o) {
    o = o || {}; var c = ab(o.md == null ? 0.1 : o.md), N = o.epochs || 500, g = K.rng((o.seed || 0) + 77), S = { Y: o.Y ? Float64Array.from(o.Y) : start(n, o.seed || 0, 4), it: 0, N: N, n: n, a: c.a, b: c.b }, mx = 0, L = [], Y = S.Y;
    G.E.forEach(function (e) { mx = Math.max(mx, e[2]); }); G.E.forEach(function (e) { if (e[2] / mx * N >= 1) { L.push([e[0], e[1], e[2] / mx, 0]); L.push([e[1], e[0], e[2] / mx, 0]); } }); function clip(v) { return Math.max(-4, Math.min(4, v)); }
    S.step = function (k) {
      for (var t = 0; t < (k || 1) && S.it < N; t++) {
        var al = 1 - S.it / N;
        for (var q = 0; q < L.length; q++) { var e = L[q]; e[3] += e[2]; if (e[3] < 1) continue; e[3] -= 1; var i = e[0], j = e[1], x = Y[2 * i] - Y[2 * j], y = Y[2 * i + 1] - Y[2 * j + 1], r = x * x + y * y, f; if (r > 0) { f = -2 * c.a * c.b * Math.pow(r, c.b - 1) / (1 + c.a * Math.pow(r, c.b)); x = al * clip(f * x); y = al * clip(f * y); Y[2 * i] += x; Y[2 * i + 1] += y; Y[2 * j] -= x; Y[2 * j + 1] -= y; } for (var m = 0; m < 5; m++) { j = Math.floor(g() * n); if (j === i) continue; x = Y[2 * i] - Y[2 * j]; y = Y[2 * i + 1] - Y[2 * j + 1]; r = x * x + y * y; f = 2 * c.b / ((0.001 + r) * (1 + c.a * Math.pow(r, c.b))); Y[2 * i] += al * clip(f * x); Y[2 * i + 1] += al * clip(f * y); } }
        S.it++;
      }
      return S;
    };
    return S;
  }
  // which part of the k nearest neighbours in the data is also among the k nearest in the map?
  function kept(I, Y, n, k) { var J = knn(sqd(Y, n, 2), n, k), s = 0, L = []; for (var i = 0; i < n; i++) { var a = I[i].slice(0, k), c = J[i].filter(function (j) { return a.indexOf(j) >= 0; }).length; L.push(c); s += c; } return { share: s / (n * k), each: L, J: J }; }
  function pca2(A, n, d) {                                 // two components by orthogonal iteration (only used as a start)
    var m = new Float64Array(d), i, j, V = [0, 1].map(function (s) { var g = K.rng(5 + s); return range(d).map(function () { return K.gauss(g); }); }); for (i = 0; i < n; i++) for (j = 0; j < d; j++) m[j] += A[i * d + j] / n;
    function norm(v) { var l = Math.sqrt(K.sum(v.map(function (x) { return x * x; }))) || 1; return v.map(function (x) { return x / l; }); } var Z;
    for (var t = 0; t < 60; t++) { Z = V.map(function (v) { var z = new Float64Array(n); for (var i = 0; i < n; i++) for (var j = 0; j < d; j++) z[i] += (A[i * d + j] - m[j]) * v[j]; return z; }); var W = Z.map(function (z) { var w = range(d).map(function () { return 0; }); for (var i = 0; i < n; i++) for (var j = 0; j < d; j++) w[j] += (A[i * d + j] - m[j]) * z[i]; return w; }); W[0] = norm(W[0]); var c = K.sum(W[0].map(function (x, i) { return x * W[1][i]; })); W[1] = norm(W[1].map(function (x, i) { return x - c * W[0][i]; })); V = W; }
    var Y = new Float64Array(2 * n); for (i = 0; i < n; i++) { Y[2 * i] = Z[0][i]; Y[2 * i + 1] = Z[1][i]; } return Y;
  }
  function scaled(Y, sd) { var n = Y.length / 2, s = 0, i; for (i = 0; i < n; i++) s += Y[2 * i] * Y[2 * i]; s = sd / Math.sqrt(s / n || 1); return Y.map(function (v) { return v * s; }); }

  /* ---------- data ---------- */
  var STREET = [0, 1, 2, 3, 20, 22, 24, 26], NAMES = "ABCDEFGH".split("");
  var DATA = { three: "Three groups in 10-D", sizes: "A tight and a wide group", gaps: "Two near, one far", noise: "Pure noise in 20-D", rings: "Two linked rings in 3-D", nested: "A small ring in a big ring", helix: "A coil in 3-D", line: "A long thin line", grid: "A square grid" };
  function blob(g, n, d, c, s, X) { for (var i = 0; i < n; i++) X.push(range(d).map(function (j) { return (c[j] || 0) + s * K.gauss(g); })); }
  function data(name, seed) {
    var g = K.rng(seed || 3), X = [], L = [], T = 2 * Math.PI, i, j;
    if (name === "three") { blob(g, 50, 10, [0], 1, X); blob(g, 50, 10, [12], 1, X); blob(g, 50, 10, [0, 12], 1, X); L = range(150).map(function (i) { return Math.floor(i / 50); }); }
    else if (name === "sizes") { blob(g, 75, 2, [0, 0], 1, X); blob(g, 75, 2, [60, 0], 10, X); L = range(150).map(function (i) { return i < 75 ? 0 : 1; }); }
    else if (name === "gaps") { blob(g, 50, 2, [0, 0], 1, X); blob(g, 50, 2, [10, 0], 1, X); blob(g, 50, 2, [60, 0], 1, X); L = range(150).map(function (i) { return Math.floor(i / 50); }); }
    else if (name === "noise") { blob(g, 150, 20, [0], 1, X); L = range(150).map(function () { return 0; }); }
    else if (name === "rings") { for (i = 0; i < 75; i++) { X.push([Math.cos(T * i / 75), Math.sin(T * i / 75), 0]); L.push(0); } for (i = 0; i < 75; i++) { X.push([1 + Math.cos(T * i / 75), 0, Math.sin(T * i / 75)]); L.push(1); } }
    else if (name === "nested") { for (i = 0; i < 50; i++) { X.push([Math.cos(T * i / 50), Math.sin(T * i / 50)]); L.push(0); } for (i = 0; i < 100; i++) { X.push([3 * Math.cos(T * i / 100), 3 * Math.sin(T * i / 100)]); L.push(1); } }
    else if (name === "helix") { for (i = 0; i < 150; i++) { X.push([Math.cos(T * i / 37.5), Math.sin(T * i / 37.5), i / 30 - 2.5]); L.push(i / 149); } L.ramp = true; }
    else if (name === "line") { for (i = 0; i < 150; i++) { X.push([i / 15 - 5, 0.15 * K.gauss(g)]); L.push(i / 149); } L.ramp = true; }
    else if (name === "grid") { for (i = 0; i < 12; i++) for (j = 0; j < 12; j++) { X.push([i, j]); L.push((i + j) / 22); } L.ramp = true; }
    return { X: X, L: L, d: X[0].length, n: X.length };
  }
  var NE = { K: K, flat: flat, sqd: sqd, row: row, entropy: entropy, perplexity: perplexity, cond: cond, joint: joint, affin: affin, qmat: qmat, kl: kl, grad: grad, start: start, tsne: tsne, knn: knn, fuzzy: fuzzy, pieces: pieces, ab: ab, umap: umap, kept: kept, pca2: pca2, scaled: scaled, STREET: STREET, NAMES: NAMES, DATA: DATA, data: data };
  if (typeof module !== "undefined" && module.exports) module.exports = NE; else window.NE = NE;
})();
