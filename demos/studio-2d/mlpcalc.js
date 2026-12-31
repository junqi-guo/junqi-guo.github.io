/* The multilayer perceptron: the calculations of mlpstep.html (04-03), without any drawing. Also run in Node by demo-builds/check_mlpstep.py.
 * The lamp network, the three clouds, the training of a small network and the sums of hinges come from the studio's older demo mlpfwd.js.
 * Written for the Hands-on AI Teaching Studio. Licence: MIT. */
(function (root) {
  "use strict";
  function lcg(seed) { var s = seed >>> 0; return function () { s = (s * 1664525 + 1013904223) >>> 0; return s / 4294967296; }; }
  function gauss(r) { var u = Math.max(1e-12, r()), v = r(); return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v); }
  function r2(v) { return Math.round(v * 100) / 100; }
  function relu(z) { return z > 0 ? z : 0; }
  function sig(z) { return z >= 0 ? 1 / (1 + Math.exp(-z)) : Math.exp(z) / (1 + Math.exp(z)); }
  function range(n) { var a = []; for (var i = 0; i < n; i++) a.push(i); return a; }
  function shuffle(n, r) { var a = range(n); for (var i = n - 1; i > 0; i--) { var j = Math.floor(r() * (i + 1)), t = a[i]; a[i] = a[j]; a[j] = t; } return a; }
  /* ---------- data: rows [x1, x2, label 0 or 1] ---------- */
  var LAMP = [[0, 0, 0], [0, 1, 1], [1, 0, 1], [1, 1, 0]];
  var HAND = { W1: [[1, 1], [1, 1]], b1: [0, -1], w2: [1, -2], b2: 0 };                              // Goodfellow, Bengio and Courville, Deep Learning, section 6.1
  var THREE = { W1: [[1, 1, 0], [1, -1, 1]], b1: [-1, 0, -0.2], w2: [1, -1, 2], b2: 0 };           // three units with borders in general position
  function clouds(seed, sd) { var r = lcg(seed), d = []; for (var i = 0; i < 40; i++) { var q = i % 4, cx = q & 1 ? 1 : -1, cy = q & 2 ? 1 : -1; d.push([r2(cx + sd * gauss(r)), r2(cy + sd * gauss(r)), (cx > 0) !== (cy > 0) ? 1 : 0]); } return d; }
  var PRESETS = {
    clouds: { label: "four clouds", make: function () { return clouds(3, 0.35); } },
    ring: { label: "a disc in a ring", make: function () { var r = lcg(8), d = []; for (var i = 0; i < 40; i++) { var inner = i % 2 === 0, a = 2 * Math.PI * r(), q = inner ? 0.75 * Math.sqrt(r()) : 1.3 + 0.45 * r(); d.push([r2(q * Math.cos(a)), r2(q * Math.sin(a)), inner ? 1 : 0]); } return d; } },
    moons: { label: "two moons", make: function () { var r = lcg(12), d = []; for (var i = 0; i < 40; i++) { var up = i % 2 === 0, a = Math.PI * r(), x = up ? Math.cos(a) : 1 - Math.cos(a), y = up ? Math.sin(a) : 0.5 - Math.sin(a); d.push([r2(1.4 * (x - 0.5) + 0.12 * gauss(r)), r2(1.4 * (y - 0.25) + 0.12 * gauss(r)), up ? 1 : 0]); } return d; } },
    board: { label: "a chess board with nine fields", make: function () { var r = lcg(21), d = []; for (var i = 0; i < 90; i++) { var a = i % 3, b = Math.floor(i / 3) % 3; d.push([r2(-1.3 + 1.3 * a + 0.9 * (r() - 0.5)), r2(-1.3 + 1.3 * b + 0.9 * (r() - 0.5)), (a + b) % 2 ? 0 : 1]); } return d; } },
    empty: { label: "empty: paint your own", make: function () { return []; } },
  };
  /* ---------- the hand-made networks: z = W1' x + b1, h = ReLU(z), o = w2 . h + b2 ---------- */
  function hand(N, x, lin) { var z = N.b1.map(function (b, j) { return b + x[0] * N.W1[0][j] + x[1] * N.W1[1][j]; }), h = lin ? z.slice() : z.map(relu), o = N.b2; h.forEach(function (v, j) { o += v * N.w2[j]; }); return { z: z, h: h, o: o }; }
  function mul(A, B) { return A.map(function (r) { return B[0].map(function (_, j) { var s = 0; for (var k = 0; k < r.length; k++) s += r[k] * B[k][j]; return s; }); }); }
  /* ---------- a network of any depth; W[l] is a flat array, entry [i * out + j] = weight from input i to unit j ---------- */
  function net(sizes, act, seed) {
    var r = lcg(seed), W = [], b = [], l, i, j, L = sizes.length - 1;
    for (l = 0; l < L; l++) { W.push(new Float64Array(sizes[l] * sizes[l + 1])); b.push(new Float64Array(sizes[l + 1])); }
    if (L === 2 && sizes[2] === 1) for (j = 0; j < sizes[1]; j++) { for (i = 0; i < sizes[0]; i++) W[0][i * sizes[1] + j] = gauss(r) / Math.sqrt(sizes[0]); W[1][j] = gauss(r) / Math.sqrt(sizes[1]); }   // unit by unit, as in mlpfwd.js
    else for (l = 0; l < L; l++) for (i = 0; i < W[l].length; i++) W[l][i] = gauss(r) / Math.sqrt(sizes[l]);
    return { s: sizes.slice(), act: act, W: W, b: b, A: sizes.map(function (n) { return new Float64Array(n); }), D: sizes.map(function (n) { return new Float64Array(n); }), G: W.map(function (w) { return new Float64Array(w.length); }), g: b.map(function (v) { return new Float64Array(v.length); }) };
  }
  function count(sizes) { var n = 0; for (var l = 1; l < sizes.length; l++) n += (sizes[l - 1] + 1) * sizes[l]; return n; }
  // forward pass for the input X[off .. off + d); all values stay in N.A; returns the output layer (before sigmoid or softmax)
  function fwd(N, X, off) {
    var L = N.W.length, a = N.A[0], l, i, j; for (i = 0; i < a.length; i++) a[i] = X[off + i];
    for (l = 0; l < L; l++) { var p = N.A[l], q = N.A[l + 1], w = N.W[l], n = q.length; q.set(N.b[l]); for (i = 0; i < p.length; i++) { var v = p[i]; if (v !== 0) { var k = i * n; for (j = 0; j < n; j++) q[j] += v * w[k + j]; } } if (l < L - 1) for (j = 0; j < n; j++) q[j] = N.act === "relu" ? (q[j] > 0 ? q[j] : 0) : N.act === "tanh" ? Math.tanh(q[j]) : q[j]; }
    return N.A[L];
  }
  function out(N, x) { return fwd(N, x, 0)[0]; }
  function hidden(N, x) { fwd(N, x, 0); return Array.from(N.A[1]); }
  function softmax(o) { var m = Math.max.apply(null, o), s = 0, p = Array.from(o, function (v) { var e = Math.exp(v - m); s += e; return e; }); return p.map(function (v) { return v / s; }); }
  // add the gradient of one example to N.G and N.g, scaled by c; returns the loss (cross-entropy). One output: sigmoid, several: softmax
  function back(N, X, off, y, c) {
    var o = fwd(N, X, off), L = N.W.length, d = N.D[L], loss, i, j, l;
    if (o.length === 1) { loss = (o[0] > 0 ? o[0] + Math.log(1 + Math.exp(-o[0])) : Math.log(1 + Math.exp(o[0]))) - y * o[0]; d[0] = c * (sig(o[0]) - y); }
    else { var p = softmax(o); loss = -Math.log(Math.max(1e-300, p[y])); for (j = 0; j < p.length; j++) d[j] = c * (p[j] - (j === y ? 1 : 0)); }
    for (l = L - 1; l >= 0; l--) {
      var a = N.A[l], e = N.D[l], w = N.W[l], G = N.G[l], g = N.g[l], n = N.s[l + 1]; d = N.D[l + 1]; for (j = 0; j < n; j++) g[j] += d[j];
      for (i = 0; i < a.length; i++) { var k = i * n, v = a[i], s = 0; if (v !== 0) for (j = 0; j < n; j++) G[k + j] += v * d[j]; if (l > 0) { var f = N.act === "relu" ? (v > 0 ? 1 : 0) : N.act === "tanh" ? 1 - v * v : 1; if (f) for (j = 0; j < n; j++) s += w[k + j] * d[j]; e[i] = s * f; } }
    }
    return loss;
  }
  function update(N, eta) { N.W.forEach(function (w, l) { var G = N.G[l], g = N.g[l], b = N.b[l], i; for (i = 0; i < w.length; i++) { w[i] -= eta * G[i]; G[i] = 0; } for (i = 0; i < b.length; i++) { b[i] -= eta * g[i]; g[i] = 0; } }); }
  // full-batch gradient descent on rows [x1, x2, label]; returns the loss before each step
  function descend(N, d, eta, steps) { var path = []; for (var t = 0; t < steps; t++) { var L = 0; d.forEach(function (p) { L += back(N, p, 0, p[2], 1 / d.length); }); path.push(L / d.length); update(N, eta); } return path; }
  function loss(N, d) { var L = 0; d.forEach(function (p) { var o = out(N, p); L += (o > 0 ? o + Math.log(1 + Math.exp(-o)) : Math.log(1 + Math.exp(o))) - p[2] * o; }); return L / (d.length || 1); }
  function right(N, d) { return d.filter(function (p) { return (out(N, p) > 0 ? 1 : 0) === p[2]; }).length; }
  /* ---------- sums of hinges ---------- */
  function wave(x) { return Math.sin(2 * Math.PI * x) + 0.5 * x; }
  function lsq(A, y) {                  // normal equations with a tiny ridge, Gaussian elimination
    var m = A[0].length, M = [], i, j, k;
    for (i = 0; i < m; i++) { M.push([]); for (j = 0; j < m; j++) { var s = 0; for (k = 0; k < A.length; k++) s += A[k][i] * A[k][j]; M[i].push(s + (i === j ? 1e-10 : 0)); } var t = 0; for (k = 0; k < A.length; k++) t += A[k][i] * y[k]; M[i].push(t); }
    for (i = 0; i < m; i++) { var piv = i; for (k = i + 1; k < m; k++) if (Math.abs(M[k][i]) > Math.abs(M[piv][i])) piv = k; var tt = M[i]; M[i] = M[piv]; M[piv] = tt; for (k = i + 1; k < m; k++) { var c = M[k][i] / M[i][i]; for (j = i; j <= m; j++) M[k][j] -= c * M[i][j]; } }
    var x = new Array(m); for (i = m - 1; i >= 0; i--) { var s2 = M[i][m]; for (j = i + 1; j < m; j++) s2 -= M[i][j] * x[j]; x[i] = s2 / M[i][i]; }
    return x;
  }
  var XS = range(201).map(function (q) { return q / 200; });
  function approx(n) {
    var A = XS.map(function (x) { var r = [1]; for (var k = 0; k < n; k++) r.push(Math.max(0, x - k / n)); return r; }), a = lsq(A, XS.map(wave)), f = A.map(function (r) { return r.reduce(function (s, v, k) { return s + v * a[k]; }, 0); }), err = 0;
    f.forEach(function (v, i) { err = Math.max(err, Math.abs(v - wave(XS[i]))); }); return { a: a, f: f, err: err };
  }
  function polyErr(k) { var e = 0; for (var i = 0; i <= 20000; i++) { var x = i / 20000, c = Math.min(k - 1, Math.floor(x * k)), a = c / k, b = (c + 1) / k, t = (x - a) * k; e = Math.max(e, Math.abs((1 - t) * wave(a) + t * wave(b) - wave(x))); } return e; }   // straight pieces from point to point
  function tent(x) { return 2 * relu(x) - 4 * relu(x - 0.5); }
  function fold(x, k) { for (var i = 0; i < k; i++) x = tent(x); return x; }
  /* ---------- digits: 196 grey levels -> width -> q classes (10 digits, or 2: odd 0 and even 1), batches of 20, step size 0.2; width 0 = no hidden layer ---------- */
  function dnet(width, seed, q) { q = q || 10; var N = net(width ? [196, width, q] : [196, q], "relu", seed); N.r = lcg(seed + 1000); N.ep = 0; return N; }
  function epoch(N, X, Y, ntr, eta) { var O = shuffle(ntr, N.r), L = 0; for (var s = 0; s < ntr; s += 20) { for (var k = s; k < s + 20; k++) L += back(N, X, O[k] * 196, Y[O[k]], 0.05); update(N, eta || 0.2); } N.ep++; return L / ntr; }
  function best(o) { var k = 0; for (var j = 1; j < o.length; j++) if (o[j] > o[k]) k = j; return k; }
  function score(N, X, Y, a, b) { var c = 0; for (var i = a; i < b; i++) if (best(fwd(N, X, i * 196)) === Y[i]) c++; return c / (b - a); }
  var api = { lcg: lcg, gauss: gauss, relu: relu, sig: sig, range: range, shuffle: shuffle, LAMP: LAMP, HAND: HAND, THREE: THREE, PRESETS: PRESETS, hand: hand, mul: mul, net: net, count: count, fwd: fwd, out: out, hidden: hidden, softmax: softmax, back: back, update: update, descend: descend, loss: loss, right: right, wave: wave, XS: XS, approx: approx, polyErr: polyErr, tent: tent, fold: fold, dnet: dnet, epoch: epoch, best: best, score: score };
  if (typeof module !== "undefined" && module.exports) module.exports = api; else root.MlpCalc = api;
})(typeof window !== "undefined" ? window : this);
