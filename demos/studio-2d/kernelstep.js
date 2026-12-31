/* Kernel support vector machines, step by step. Part 1: new features (a line lifted to a parabola, a ring lifted to a bowl, XOR as a
 * product, how many features there are). Part 2: the kernel trick (two ways to one number, the table of kernel values, a solution by
 * hand, the score as a sum, degrees, which functions are kernels). Part 3: the RBF kernel (similarity, bumps, landscape, endless
 * features, kernel averaging). Part 4: width, C, cross-validation, SMO. Part 5: handwritten digits (MNIST, CC BY-SA 3.0).
 * Labs: "Bend your own border" and "Read digits by similarity". Written for the Hands-on AI Teaching Studio. Licence: MIT.
 * URL hash: #step=N, #lab=1 (&data=moons&kernel=rbf&sigma=0.8&C=3&degree=3&map=1), #lab=2 (&kernel=linear&sigma=3).
 */
/* What the signs of each step mean, by step title; stepper.js shows the line below the formulas. */
if (typeof window !== "undefined") window.StepperSymbols = {
  "Lift the line": "$x$ is the place of a point on the line, $\\varphi(x)$ is the list of its features, $\\longmapsto$ means “becomes”, $f$ is the score, and $\\Rightarrow$ means “it follows that”.",
  "Lift the plane": "$x_1$ and $x_2$ are the two inputs of the point $\\mathbf x$, and $\\varphi(\\mathbf x)$ is the list of its features.",
  "XOR needs one product": "$x_1$ and $x_2$ are the two inputs of the point $\\mathbf x$, $f$ is the score, $\\mathbf x_i$ is point $i$, and $y_i$ is its label, $+1$ or $-1$.",
  "Too many features": "$p$ is the number of inputs and $d$ the degree. $\\binom{p+d}{d}$ is a binomial coefficient: the number of ways to choose $d$ things out of $p + d$.",
  "Two ways to one number": "$\\mathbf x$ and $\\mathbf z$ are two points, $x_1$ and $x_2$ are the inputs of $\\mathbf x$, $\\varphi(\\mathbf x)$ is the list of its features, $^\\top$ marks a dot product, and $k(\\mathbf x, \\mathbf z)$ is the kernel.",
  "All the SVM sees is a table": "$k(\\cdot, \\cdot)$ is the kernel value of the two points in the brackets; a to f are the names of the points.",
  "Solve XOR by hand": "$\\alpha_i$ is the price of point $i$, $\\boldsymbol\\alpha$ the list of all prices, and $\\alpha$ the common price. $\\max$ asks for the largest value, $\\sum$ means “add up”, $\\mathbf x_i$ is point $i$, $y_i$ its label, and $k$ the kernel.",
  "The score is a sum over support vectors": "$f$ is the score, $SV$ is the set of the support vectors, $\\sum$ means “add up”, $\\alpha_i$ is the price of support vector $\\mathbf x_i$, $y_i$ its label, $k$ the kernel, and $b$ the offset.",
  "A dial for the degree": "$k$ is the kernel of the two points $\\mathbf x$ and $\\mathbf z$, and $^\\top$ marks a dot product. The power is the degree $d$. $\\gamma$ is a scale factor, here $\\tfrac14$.",
  "Not every function is a kernel": "$\\mathbf K$ is the table of the kernel values, $\\mathbf c$ is any list of numbers $c_i$, one for each point $\\mathbf x_i$, $^\\top$ marks a product of a row and a column, $\\sum$ means “add up”, $\\varphi$ gives the features, and $\\lVert\\cdot\\rVert$ is the length.",
  "Similarity that fades with distance": "$k$ is the kernel, $\\lVert\\mathbf x - \\mathbf z\\rVert$ is the distance of the two points, $\\sigma$ is the width, $\\gamma$ is the same width in the form that libraries use, and $\\exp(a)$ is $e^a$ with $e \\approx 2.718$.",
  "One bump per support vector": "$f$ is the score at the place $x$, $\\sum$ means “add up”, $x_i$ is the place of point $i$, $\\alpha_i$ its price, $y_i$ its label, $\\sigma$ the width, $b$ the offset, and $e \\approx 2.718$.",
  "Endlessly many features": "$\\varphi_j$ is feature number $j$ of the place $x$, $j!$ means $1 \\cdot 2 \\cdots j$, with $0! = 1$, $e \\approx 2.718$, and $\\sum$ means “add up”.",
  "The same kernel elsewhere": "$\\hat y(x)$ is the prediction at the place $x$, $x_i$ and $y_i$ are the place and the value of measurement $i$, $k$ is the kernel, and $\\sum$ means “add up”.",
  "Let the data choose": "$\\text{CV}$ is the grade of the setting, $\\sigma$ the width, and $C$ the price limit. $\\sum$ means “add up”, and $k$ is here the number of the part, not the kernel.",
  "More images, more memory": "$n$ is the number of training images.",
};
function KernelStepDemo() {
  "use strict";
  var U = window.StepperUtil, app = document.getElementById("app");

  /* ---------- random numbers ---------- */
  function lcg(seed) { var s = seed >>> 0; return function () { s = (s * 1664525 + 1013904223) >>> 0; return s / 4294967296; }; }
  function normal(r) { var u1 = r(), u2 = r(); return Math.sqrt(-2 * Math.log(1 - u1)) * Math.cos(2 * Math.PI * u2); }

  /* ---------- data ---------- */
  function rngSet(name, seed, half) {        // the same generators as the studio's click-to-add frame (frame.js); class 1 = +1
    var r = lcg(seed), X = [], Y = [], i; function g() { return normal(r); } function blob(n, cx, cy, s, c) { for (var k = 0; k < n; k++) { X.push([cx + s * g(), cy + s * g()]); Y.push(c); } }
    if (name === "blobs") { blob(20, -2, -1.5, 0.8, -1); blob(20, 2, 1.5, 0.8, 1); }
    else if (name === "overlap") { blob(30, -1, -0.8, 1.3, -1); blob(30, 1, 0.8, 1.3, 1); }
    else if (name === "outlier") { blob(20, -2, -1.5, 0.7, -1); blob(20, 2, 1.5, 0.7, 1); X.push([1.6, 0.9]); Y.push(-1); }
    else if (name === "xor") { for (i = 0; i < 60; i++) { var a = (r() * 2 - 1) * 4.2, b = (r() * 2 - 1) * 4.2; if (Math.abs(a) < 0.3 || Math.abs(b) < 0.3) { i--; continue; } X.push([a, b]); Y.push(a * b > 0 ? 1 : -1); } }
    else if (name === "ring") { for (i = 0; i < 60; i++) { var t = 2 * Math.PI * r(), q = (i % 2 === 0 ? 1.2 : 3.4) + 0.35 * g(); X.push([q * Math.cos(t), q * Math.sin(t)]); Y.push(i % 2 === 0 ? 1 : -1); } }
    else if (name === "moons") { for (i = 0; i < 70; i++) { var u = Math.PI * r(), c = i % 2, x = c ? 1 - Math.cos(u) : Math.cos(u), z = c ? 0.5 - Math.sin(u) : Math.sin(u); X.push([2.8 * (x - 0.5) + 0.62 * g(), 2.8 * (z - 0.25) + 0.62 * g()]); Y.push(c ? 1 : -1); } }
    return { X: X, Y: Y };
  }
  function fresh(name) { var X = [], Y = []; for (var s = 0; s < 15; s++) { var q = rngSet(name, 1000 + s); X = X.concat(q.X); Y = Y.concat(q.Y); } return { X: X, Y: Y }; }   // new points from the same source
  var SEED = { blobs: 3, overlap: 5, outlier: 3, xor: 7, ring: 2, moons: 4 }, SETS = {}, NEWS = {};
  function setOf(n) { return SETS[n] || (SETS[n] = rngSet(n, SEED[n])); }
  function newOf(n) { return NEWS[n] || (NEWS[n] = fresh(n)); }
  var LX = [-3, -2, -1, 0, 1, 2, 3], LY = [-1, -1, 1, 1, 1, -1, -1], CX = [[1, 1], [-1, -1], [1, -1], [-1, 1]], CY = [1, 1, -1, -1];

  /* ---------- kernels and the solver: SMO on a table of kernel values (second-order choice of the pair, as in libsvm) ---------- */
  function dot(a, b) { var s = 0; for (var i = 0; i < a.length; i++) s += a[i] * b[i]; return s; }
  function d2(a, b) { var s = 0; for (var i = 0; i < a.length; i++) s += (a[i] - b[i]) * (a[i] - b[i]); return s; }
  function kern(o) {                         // o.k: lin, poly (o.d, o.c, o.g), rbf (o.s = sigma), lift (x1, x2, x1^2 + x2^2)
    if (o.k === "lin") return dot;
    if (o.k === "poly") return function (a, b) { return Math.pow((o.g || 1) * dot(a, b) + (o.c || 0), o.d); };
    if (o.k === "lift") return function (a, b) { return dot(a, b) + dot(a, a) * dot(b, b); };
    var g = 1 / (2 * o.s * o.s); return function (a, b) { return Math.exp(-g * d2(a, b)); };
  }
  function gram(X, k) { return X.map(function (a) { return Float64Array.from(X, function (b) { return k(a, b); }); }); }
  function ksmo(K, y, C, eps, maxit) {
    var n = y.length, a = new Float64Array(n), G = new Float64Array(n).fill(-1), it, t, i, j; eps = eps || 1e-6; maxit = maxit == null ? 200000 : maxit;
    for (it = 0; it < maxit; it++) {
      var m = -Infinity, M = Infinity, best = Infinity; i = j = -1;
      for (t = 0; t < n; t++) if ((y[t] > 0 ? a[t] < C : a[t] > 0) && -y[t] * G[t] > m) { m = -y[t] * G[t]; i = t; }
      if (i < 0) break; var Ki = K[i];
      for (t = 0; t < n; t++) if (y[t] > 0 ? a[t] > 0 : a[t] < C) { var v = -y[t] * G[t], b = m - v; if (v < M) M = v; if (b > 0) { var q = Math.max(Ki[i] + K[t][t] - 2 * Ki[t], 1e-12), o = -b * b / q; if (o < best) { best = o; j = t; } } }
      if (j < 0 || m - M < eps) break;
      var Kj = K[j], s = (m + y[j] * G[j]) / Math.max(Ki[i] + Kj[j] - 2 * Ki[j], 1e-12), ri = y[i] > 0 ? C - a[i] : a[i], rj = y[j] > 0 ? a[j] : C - a[j]; s = Math.min(s, ri, rj);
      a[i] += y[i] * s; a[j] -= y[j] * s; if (s === ri) a[i] = y[i] > 0 ? C : 0; if (s === rj) a[j] = y[j] > 0 ? 0 : C;
      for (t = 0; t < n; t++) G[t] += y[t] * s * (Ki[t] - Kj[t]);
    }
    var ub = Infinity, lb = -Infinity, fs = 0, nf = 0, nsv = 0, sum = 0, dual = 0;
    for (t = 0; t < n; t++) { var yG = y[t] * G[t]; if (a[t] >= C) { if (y[t] < 0) ub = Math.min(ub, yG); else lb = Math.max(lb, yG); } else if (a[t] <= 0) { if (y[t] > 0) ub = Math.min(ub, yG); else lb = Math.max(lb, yG); } else { fs += yG; nf++; } if (a[t] > 1e-9) nsv++; sum += a[t]; dual += 0.5 * a[t] * (1 - G[t]); }
    var bb = -(nf ? fs / nf : (ub + lb) / 2), F = Array.from(G, function (g, k) { return y[k] * (g + 1) + bb; });   // F: scores of the training points
    return { a: Array.from(a), b: bb, F: F, nsv: nsv, atC: Array.from(a).filter(function (v) { return v >= C - 1e-9; }).length, it: it, D: dual, ww: 2 * (sum - dual) };
  }
  function svmFit(X, Y, o, C, eps, maxit) {
    var k = kern(o), R = ksmo(gram(X, k), Y, C, eps, maxit), S = []; R.a.forEach(function (v, i) { if (v > 1e-9) S.push([X[i], v * Y[i]]); });
    R.f = function (x) { var s = R.b; for (var i = 0; i < S.length; i++) s += S[i][1] * k(S[i][0], x); return s; };
    R.acc = Y.filter(function (y, i) { return y * R.F[i] > 0; }).length / Y.length; R.width = 2 / Math.sqrt(R.ww); return R;
  }
  function accOn(R, D) { var ok = 0; D.X.forEach(function (x, i) { if (D.Y[i] * R.f(x) > 0) ok++; }); return ok / D.X.length; }

  /* ---------- small calculations of the steps ---------- */
  function binom(n, k) { var r = 1; for (var i = 1; i <= k; i++) r = r * (n - k + i) / i; return Math.round(r); }
  function phi2(x) { return [x[0] * x[0], Math.SQRT2 * x[0] * x[1], x[1] * x[1]]; }
  function eig(M) {                          // eigenvalues of a symmetric matrix (Jacobi rotations), largest first
    var n = M.length, A = M.map(function (r) { return Array.from(r); }), s, p, q, i; for (s = 0; s < 60; s++) { var off = 0; for (p = 0; p < n; p++) for (q = p + 1; q < n; q++) { off += A[p][q] * A[p][q]; if (Math.abs(A[p][q]) < 1e-14) continue; var th = (A[q][q] - A[p][p]) / (2 * A[p][q]), t = (th < 0 ? -1 : 1) / (Math.abs(th) + Math.sqrt(th * th + 1)), c = 1 / Math.sqrt(t * t + 1), z = t * c; for (i = 0; i < n; i++) { var u = A[i][p], v = A[i][q]; A[i][p] = c * u - z * v; A[i][q] = z * u + c * v; } for (i = 0; i < n; i++) { u = A[p][i]; v = A[q][i]; A[p][i] = c * u - z * v; A[q][i] = z * u + c * v; } } if (off < 1e-20) break; }
    return A.map(function (r, k) { return r[k]; }).sort(function (a, b) { return b - a; });
  }
  var EP = [[0, 0], [1, 0], [0, 2], [2, 1], [-1, 1], [-2, -1]], CANDK = { lin: dot, poly: function (a, b) { return Math.pow(dot(a, b), 2); }, rbf: kern({ k: "rbf", s: 1 }), dist: function (a, b) { return Math.sqrt(d2(a, b)); }, tanh: function (a, b) { return Math.tanh(dot(a, b) - 1); } };
  function taylor(x, z, M) { var t = 1, s = 0; for (var j = 0; j < M; j++) { s += t; t *= x * z / (j + 1); } return Math.exp(-(x * x + z * z) / 2) * s; }   // the first M features of the RBF kernel with sigma = 1
  var NW = (function () { var r = lcg(21), X = [], Y = []; for (var i = 0; i < 40; i++) X.push(5 * r()); X.sort(function (a, b) { return a - b; }); X.forEach(function (x) { Y.push(2 * Math.sin(x) + x + normal(r)); }); return { X: X, Y: Y }; })();   // the curve is from Dive into Deep Learning
  function nw(x, s) { var W = NW.X.map(function (v) { return Math.exp(-(x - v) * (x - v) / (2 * s * s)); }), t = W.reduce(function (a, b) { return a + b; }, 0); return { y: W.reduce(function (a, w, i) { return a + w * NW.Y[i]; }, 0) / t, W: W.map(function (w) { return w / t; }) }; }
  function nwErr(s) { var e = 0, n = 0; for (var x = 0.02; x < 5; x += 0.05) { var d = nw(x, s).y - 2 * Math.sin(x) - x; e += d * d; n++; } return Math.sqrt(e / n); }

  /* ---------- digits: one kernel machine per pair ---------- */
  var ND = 196, PAIRS = []; (function () { for (var i = 0; i < 10; i++) for (var j = i + 1; j < 10; j++) PAIRS.push([i, j]); })();
  function idot(X, i, Z, j) { var a = i * ND, b = j * ND, s = 0; for (var k = 0; k < ND; k += 4) s += X[a + k] * Z[b + k] + X[a + k + 1] * Z[b + k + 1] + X[a + k + 2] * Z[b + k + 2] + X[a + k + 3] * Z[b + k + 3]; return s; }
  function norms(X) { var n = X.length / ND, o = new Float64Array(n); for (var i = 0; i < n; i++) o[i] = idot(X, i, X, i); return o; }
  function pairK(D, p, q, o, C, n) {         // digit p (+1) against q (-1) on the first n images; o.k = "lin" or "rbf"
    if (!D.nn) D.nn = norms(D.X); var I = [], i, j, g = o.k === "rbf" ? 1 / (2 * o.s * o.s) : 0; for (i = 0; i < n; i++) if (D.y[i] === p || D.y[i] === q) I.push(i);
    var y = I.map(function (t) { return D.y[t] === p ? 1 : -1; }), K = I.map(function () { return new Float32Array(I.length); }); for (i = 0; i < I.length; i++) for (j = 0; j <= i; j++) { var v = idot(D.X, I[i], D.X, I[j]); K[i][j] = K[j][i] = g ? Math.exp(-g * Math.max(0, D.nn[I[i]] + D.nn[I[j]] - 2 * v)) : v; }
    var R = ksmo(K, y, C, 1e-3, 100000), S = []; R.a.forEach(function (a, t) { if (a > 1e-9) S.push([I[t], a * y[t]]); }); return { p: p, q: q, S: S, b: R.b, R: R, I: I, y: y, g: g, tr: R.F.filter(function (v, t) { return v * y[t] > 0; }).length / y.length };
  }
  function kCache(D, X, i) { var n = 0, a = i * ND, k; for (k = 0; k < ND; k++) n += X[a + k] * X[a + k]; var m = {}; return function (t, g) { return m[t] != null ? m[t] : (m[t] = g ? Math.exp(-g * Math.max(0, n + D.nn[t] - 2 * idot(X, i, D.X, t))) : idot(X, i, D.X, t)); }; }
  function pairScore(P, kf) { var s = P.b; for (var t = 0; t < P.S.length; t++) s += P.S[t][1] * kf(P.S[t][0], P.g); return s; }
  function votes(M, D, X, i) { var kf = kCache(D, X, i), v = new Array(10).fill(0), s = new Array(10).fill(0); M.forEach(function (P) { var f = pairScore(P, kf); v[f > 0 ? P.p : P.q]++; s[P.p] += f; s[P.q] -= f; }); return v.map(function (n, k) { return n + 0.49 * Math.tanh(s[k] / 50); }); }
  function argmax(v) { var b = 0; for (var i = 1; i < v.length; i++) if (v[i] > v[b]) b = i; return b; }
  // a drawing (N x N numbers from 0 to 1) treated like the MNIST digits: longer side 20 of 28 pixels, centre of mass at 14.5, then 14 x 14
  function prep(px, N) {
    var x0 = N, x1 = -1, y0 = N, y1 = -1, m = 0, cx = 0, cy = 0, x, y;
    for (y = 0; y < N; y++) for (x = 0; x < N; x++) { var v = px[y * N + x]; if (v > 0.2) { x0 = Math.min(x0, x); x1 = Math.max(x1, x); y0 = Math.min(y0, y); y1 = Math.max(y1, y); } m += v; cx += v * (x + 0.5); cy += v * (y + 0.5); }
    var out = new Float64Array(ND); if (x1 < 0) return out;
    var s = Math.max(x1 - x0 + 1, y1 - y0 + 1) / 20, S = 8; cx /= m; cy /= m;
    for (y = 0; y < 14; y++) for (x = 0; x < 14; x++) {
      var sum = 0; for (var a = 0; a < S; a++) for (var b = 0; b < S; b++) { var u = Math.floor(cx + (2 * (x + (a + 0.5) / S) - 14.5) * s), w = Math.floor(cy + (2 * (y + (b + 0.5) / S) - 14.5) * s); if (u >= 0 && u < N && w >= 0 && w < N) sum += px[w * N + u]; }
      out[y * 14 + x] = 15 * sum / (S * S);
    }
    return out;
  }



  /* ---------- formatting ---------- */
  function f(v, k) { if (!isFinite(v)) return isNaN(v) ? "–" : v < 0 ? "−∞" : "∞"; var s = v.toFixed(k == null ? 3 : k); if (s.indexOf(".") >= 0) s = s.replace(/0+$/, "").replace(/\.$/, ""); return s === "-0" ? "0" : s; }
  function exact(v, k) { return Math.abs(v - +v.toFixed(k == null ? 3 : k)) < 1e-9; }
  function eqT(v, k) {                       // for formulas: = only if nothing was rounded; tiny numbers as powers of ten, never as 0
    if (v !== 0 && Math.abs(v) < 0.5 * Math.pow(10, -(k == null ? 3 : k))) { var e = Math.floor(Math.log10(Math.abs(v))); return "\\approx " + f(v / Math.pow(10, e), 1) + " \\cdot 10^{" + e + "}"; }
    return (exact(v, k) ? "= " : "\\approx ") + f(v, k);
  }
  function two(v) { return Math.abs(v) < 1e-9 ? "0" : v.toFixed(2); }
  function minus(s) { return String(s).replace(/-(?=[\d.])/g, "−"); }       // a real minus sign in pictures and sentences
  function tied(v) { var n = v.map(Math.round), m = Math.max.apply(null, n), c = n.filter(function (q) { return q === m; }).length; return c > 1 ? " " + c + " digits have " + m + " votes each, so the larger sum of scores decides." : ""; }
  function pc(v, k) { return isNaN(v) ? "–" : f(100 * v, k == null ? 1 : k) + "%"; }
  function sg(v, k) { return (v > 0 ? "+" : "") + f(v, k == null ? 3 : k); }
  var INK = "#1f2933", MUTED = "#7b8794", RED = "#c0392b", BLUE = "#1d4ed8", GREEN = "#16a34a", AMBER = "#d97706", PURPLE = "#7c3aed", GREY = "#9aa5b1";

  /* ---------- layout ---------- */
  var NAMES = { blobs: "Two groups", outlier: "Two groups + an outlier", overlap: "Overlapping groups", xor: "XOR (four corners)", ring: "Ring around a centre", moons: "Two moons", empty: "Empty: add your own" };
  app.innerHTML =
    '<div id="sv-steps"><div id="sv-bar"></div><div class="sv-main"><div class="sv-plotbox">' +
    '<svg id="sv-plot" viewBox="0 0 440 376" role="img" aria-label="Picture of the step"></svg><div class="st-legend" id="sv-legend"></div>' +
    '<div id="sv-ctl"></div><div class="sv-out" id="sv-out" aria-live="polite"></div></div>' +
    '<div class="sv-exp"><div id="sv-card"></div></div></div></div>' +
    '<div class="st-sec" id="sv-lab1"><h2>Bend your own border</h2><p>Tap an empty place to add a point, tap a point to remove it, drag a point to move it. The solid line is the border <i>f</i>(<b>x</b>) = 0, the thin grey lines are the kerbs <i>f</i>(<b>x</b>) = ±1, and orange rings mark the support vectors. The SVM is solved again after every change.</p><div class="st-cols"><div>' +
    '<svg id="sv-play" viewBox="0 0 440 390" role="img" aria-label="Plane for your own points"></svg></div><div>' +
    '<div class="s2d-row"><label>Points <select id="sv-data">' + Object.keys(NAMES).map(function (k) { return '<option value="' + k + '">' + NAMES[k] + "</option>"; }).join("") + '</select></label> <button type="button" id="sv-again">Reset the points</button></div>' +
    '<div class="s2d-row"><span class="s2d-label">Tap adds</span><button type="button" id="sv-cp" class="on">+1 (blue)</button><button type="button" id="sv-cm">−1 (red)</button></div>' +
    '<div class="s2d-row"><label>Kernel <select id="sv-kern"><option value="linear">linear</option><option value="poly">polynomial</option><option value="rbf" selected>RBF (Gaussian)</option></select></label></div>' +
    '<div class="s2d-row"><label>C <input type="range" id="sv-C" min="-2" max="3" step="0.1" value="0"> <b id="sv-Cv"></b></label></div>' +
    '<div class="s2d-row" id="sv-srow"><label>RBF σ <input type="range" id="sv-s" min="-1" max="0.7" step="0.05" value="0"> <b id="sv-sv"></b></label></div>' +
    '<div class="s2d-row" id="sv-drow"><label>Degree <select id="sv-deg"><option>1</option><option>2</option><option selected>3</option><option>4</option><option>5</option><option>8</option></select></label></div>' +
    '<div class="s2d-row"><button type="button" id="sv-map">Show the scores as colours</button> <button type="button" id="sv-new">Show new points</button></div>' +
    '<div class="s2d-stats" id="sv-stat" aria-live="polite"></div></div></div></div>' +
    '<div class="st-sec" id="sv-lab2"><h2>Read digits by similarity</h2><p>One kernel machine for every pair of digits, 45 in all. Press <b>Train</b>: the machines are solved one after the other in your browser. Then draw a digit. The answer comes with the training images that spoke loudest for it.</p><div class="st-cols"><div>' +
    '<div class="s2d-row"><label>Kernel <select id="sv-dk"><option value="rbf">RBF (Gaussian)</option><option value="lin">linear</option></select></label> <label id="sv-dsl">σ <select id="sv-ds"><option>1</option><option>2</option><option selected>3</option><option>4</option><option>6</option><option>12</option></select></label></div>' +
    '<div class="s2d-row"><label>C <select id="sv-dC"><option>0.1</option><option>1</option><option selected>10</option><option>100</option></select></label> <label>images <select id="sv-dn"><option>500</option><option selected>1000</option><option>2000</option><option>4000</option></select></label></div>' +
    '<div class="s2d-row"><button type="button" id="sv-learn">▶ Train</button><button type="button" id="sv-forget">Forget all</button></div>' +
    '<div class="s2d-stats" id="sv-dstat" aria-live="polite">Loading the images …</div><svg id="sv-dgrid" viewBox="0 0 340 330" class="sv-small" role="img" aria-label="Support vectors of each pair"></svg><div class="sv-out">Each square is one machine. The number says how many images it keeps as support vectors.</div></div><div>' +
    '<canvas id="sv-draw" width="224" height="224" class="sv-draw" aria-label="Draw a digit here"></canvas>' +
    '<div class="s2d-row" style="margin-top:8px"><button type="button" id="sv-clear">Clear</button><button type="button" id="sv-rand">Show a test image</button><button type="button" id="sv-wrong">Show a mistake</button></div>' +
    '<div class="sv-out" id="sv-dout" aria-live="polite"></div><svg id="sv-dbars" viewBox="0 0 440 210" class="sv-small" role="img" aria-label="Votes for each digit"></svg><svg id="sv-dwhy" viewBox="0 0 440 106" class="sv-small" role="img" aria-label="The training images that count most"></svg></div></div></div>';
  var $ = function (s) { return app.querySelector(s); }, svg = $("#sv-plot"), SVGNS = "http://www.w3.org/2000/svg", H0 = U.readHash();
  if (H0.lab) app.insertBefore($("#sv-lab" + (H0.lab === "2" ? 2 : 1)), $("#sv-steps"));
  function el(t, at, par) { var e = document.createElementNS(SVGNS, t); for (var k in at) e.setAttribute(k, at[k]); (par || svg).appendChild(e); return e; }
  function txt(x, y, s, at, par) { var e = el("text", Object.assign({ x: x, y: y, "font-size": 12.5, fill: INK, "class": "sv-lab" }, at || {}), par); e.textContent = minus(s); return e; }
  function mid(x, y, s, at, par) { return txt(x, y, s, Object.assign({ "text-anchor": "middle" }, at || {}), par); }
  function wipe(e) { while (e.firstChild) e.removeChild(e.firstChild); }
  function pathOf(P) { return P.map(function (p, i) { return (i ? "L" : "M") + p[0].toFixed(1) + "," + p[1].toFixed(1); }).join(""); }
  function line(P, col, w, dash, par) { return el("path", { d: pathOf(P), fill: "none", stroke: col, "stroke-width": w || 2.4, "stroke-dasharray": dash || "none", "stroke-linejoin": "round" }, par); }
  function box(par, x, y, w, h, x0, x1, y0, y1, xt, yt, xl, yl) {   // axes in a box; returns the two scales
    var X = function (v) { return x + (v - x0) / (x1 - x0) * w; }, Y = function (v) { return y + h - (v - y0) / (y1 - y0) * h; };
    el("rect", { x: x, y: y, width: w, height: h, fill: "#fff", stroke: "#cbd2d9" }, par);
    xt.forEach(function (t) { var v = t.length ? t[0] : t, s = t.length ? t[1] : f(t); el("line", { x1: X(v), x2: X(v), y1: y, y2: y + h, stroke: "#eef0f2" }, par); mid(X(v), y + h + 15, s, { fill: MUTED, "font-size": 11.5 }, par); });
    yt.forEach(function (t) { var v = t.length ? t[0] : t, s = t.length ? t[1] : f(t); el("line", { x1: x, x2: x + w, y1: Y(v), y2: Y(v), stroke: "#eef0f2" }, par); txt(x - 5, Y(v) + 4, s, { "text-anchor": "end", fill: MUTED, "font-size": 11.5 }, par); });
    if (xl) mid(x + w / 2, y + h + 31, xl, {}, par); if (yl) txt(x + 4, y - 5, yl, {}, par);
    return { X: X, Y: Y };
  }
  function tbl(cols, rows, hl) { return '<div class="st-wrap"><table class="st-tbl"><tr>' + cols.map(function (c) { return "<th>" + c + "</th>"; }).join("") + "</tr>" + rows.map(function (r, i) { return "<tr" + (hl && hl.indexOf(i) >= 0 ? ' class="hl"' : "") + ">" + r.map(function (c) { return "<td>" + c + "</td>"; }).join("") + "</tr>"; }).join("") + "</table></div>"; }
  function gridImg(par, V, x, y, s, col) { var c = document.createElement("canvas"); c.width = c.height = 14; var g = c.getContext("2d"), im = g.createImageData(14, 14); for (var j = 0; j < ND; j++) { var p = col(V[j]); im.data[4 * j] = p[0]; im.data[4 * j + 1] = p[1]; im.data[4 * j + 2] = p[2]; im.data[4 * j + 3] = 255; } g.putImageData(im, 0, 0); el("image", { x: x, y: y, width: 14 * s, height: 14 * s, href: c.toDataURL(), style: "image-rendering:pixelated" }, par); el("rect", { x: x, y: y, width: 14 * s, height: 14 * s, fill: "none", stroke: "#cbd2d9" }, par); }
  function grey(v) { var g = Math.round(255 - 235 * v); return [g, g, g]; }
  function redblue(v) { var a = Math.min(1, Math.abs(v)); return v > 0 ? [255 - 63 * a, 255 - 198 * a, 255 - 212 * a] : [255 - 226 * a, 255 - 177 * a, 255 - 39 * a]; }
  function legend(L) { $("#sv-legend").innerHTML = (L || []).map(function (q) { return '<span><i style="background:' + q[0] + '"></i>' + q[1] + "</span>"; }).join(""); }

  /* ---------- the plane ---------- */
  function plane(par, R, H) {                // R = [x0, x1, y0, y1]; equal units on both axes; returns the scales
    var l = 30, r = 10, t = 8, b = 26, W = 440, s = Math.min((W - l - r) / (R[1] - R[0]), (H - t - b) / (R[3] - R[2])), cx = (l + W - r) / 2, cy = (t + H - b) / 2, mx = (R[0] + R[1]) / 2, my = (R[2] + R[3]) / 2, g;
    var A = { X: function (v) { return cx + (v - mx) * s; }, Y: function (v) { return cy - (v - my) * s; }, iX: function (p) { return mx + (p - cx) / s; }, iY: function (p) { return my - (p - cy) / s; }, s: s, l: l, r: W - r, t: t, b: H - b };
    A.x0 = A.iX(l); A.x1 = A.iX(W - r); A.y1 = A.iY(t); A.y0 = A.iY(H - b);
    el("rect", { x: l, y: t, width: W - l - r, height: H - t - b, fill: "#fff", stroke: "#cbd2d9" }, par);
    for (g = Math.ceil(A.x0); g <= A.x1; g++) { el("line", { x1: A.X(g), x2: A.X(g), y1: t, y2: H - b, stroke: g === 0 ? "#cbd2d9" : "#eef0f2" }, par); mid(A.X(g), H - b + 14, String(g).replace("-", "−"), { "font-size": 11, fill: MUTED }, par); }
    for (g = Math.ceil(A.y0); g <= A.y1; g++) { el("line", { x1: l, x2: W - r, y1: A.Y(g), y2: A.Y(g), stroke: g === 0 ? "#cbd2d9" : "#eef0f2" }, par); txt(l - 4, A.Y(g) + 4, String(g).replace("-", "−"), { "text-anchor": "end", "font-size": 11, fill: MUTED }, par); }
    return A;
  }
  function points(par, A, X, Y, o) {
    o = o || {}; if (!o.nolab) { txt(A.r - 16, A.b - 6, "x₁", { "font-size": 12.5 }, par); txt(A.l + 5, A.t + 14, "x₂", { "font-size": 12.5 }, par); } X.forEach(function (x, i) {
      var px = A.X(x[0]), py = A.Y(x[1]), c = Y[i] > 0 ? BLUE : RED;
      if (o.alpha && o.alpha[i] > 1e-9) el("circle", { cx: px, cy: py, r: 11, fill: o.alpha[i] >= o.C - 1e-9 ? AMBER : "none", "fill-opacity": 0.45, stroke: AMBER, "stroke-width": 2.6 }, par);
      if (o.hi && o.hi.indexOf(i) >= 0) el("circle", { cx: px, cy: py, r: 15, fill: "none", stroke: PURPLE, "stroke-width": 2.8 }, par);
      if (Y[i] > 0) el("circle", { cx: px, cy: py, r: 6, fill: c, stroke: "#fff", "stroke-width": 1.4 }, par); else el("rect", { x: px - 5.5, y: py - 5.5, width: 11, height: 11, fill: c, stroke: "#fff", "stroke-width": 1.4 }, par);
      if (o.labels) txt(px + 11, py - 8, o.labels[i], { "font-size": 13, "font-weight": 700 }, par);
    });
  }
  function arrow(par, x0, y0, x1, y1, col, w) { var a = Math.atan2(y1 - y0, x1 - x0), h = 9; el("line", { x1: x0, y1: y0, x2: x1 - 5 * Math.cos(a), y2: y1 - 5 * Math.sin(a), stroke: col, "stroke-width": w || 3 }, par); el("polygon", { points: [[x1, y1], [x1 - h * Math.cos(a - 0.45), y1 - h * Math.sin(a - 0.45)], [x1 - h * Math.cos(a + 0.45), y1 - h * Math.sin(a + 0.45)]].map(function (p) { return p[0].toFixed(1) + "," + p[1].toFixed(1); }).join(" "), fill: col }, par); }

  var uid = 0, R5 = [-5.6, 5.6, -4.6, 4.6], ONE = [[BLUE, "class +1 (dots)"], [RED, "class −1 (squares)"]], SVL = [AMBER, "support vector (α &gt; 0)"];
  function height(h) { svg.setAttribute("viewBox", "0 0 440 " + h); }

  /* ---------- curved borders: colours of the score and the lines f = 0, +1, -1 (marching squares) ---------- */
  function field(par, A, fn, o) {
    o = o || {}; var nx = o.n || 101, ny = Math.round(nx * (A.b - A.t) / (A.r - A.l)), V = [], i, j, m = 1e-9; for (j = 0; j <= ny; j++) { var row = new Float64Array(nx + 1), y = A.y1 + (A.y0 - A.y1) * j / ny; for (i = 0; i <= nx; i++) { row[i] = fn([A.x0 + (A.x1 - A.x0) * i / nx, y]); m = Math.max(m, Math.abs(row[i])); } V.push(row); }
    var c = document.createElement("canvas"), W = 2 * nx, H = 2 * ny; c.width = W; c.height = H; var g = c.getContext("2d"), im = g.createImageData(W, H), mm = o.max || Math.min(m, 3);
    for (j = 0; j < H; j++) for (i = 0; i < W; i++) { var u = (i + 0.5) / 2, w = (j + 0.5) / 2, a = Math.min(nx - 1, Math.floor(u)), b = Math.min(ny - 1, Math.floor(w)), fu = u - a, fw = w - b, v = (V[b][a] * (1 - fu) + V[b][a + 1] * fu) * (1 - fw) + (V[b + 1][a] * (1 - fu) + V[b + 1][a + 1] * fu) * fw, p = o.map ? redblue(-0.85 * Math.max(-1, Math.min(1, v / mm))) : redblue(v > 0 ? -0.12 : 0.12), z = 4 * (j * W + i); im.data[z] = p[0]; im.data[z + 1] = p[1]; im.data[z + 2] = p[2]; im.data[z + 3] = 255; }
    g.putImageData(im, 0, 0); el("image", { x: A.l, y: A.t, width: A.r - A.l, height: A.b - A.t, href: c.toDataURL(), preserveAspectRatio: "none" }, par); el("rect", { x: A.l, y: A.t, width: A.r - A.l, height: A.b - A.t, fill: "none", stroke: "#cbd2d9" }, par);
    var X = function (q) { return (A.l + (A.r - A.l) * q / nx).toFixed(1); }, Y = function (q) { return (A.t + (A.b - A.t) * q / ny).toFixed(1); };
    (o.kerbs === false ? [0] : [1, -1, 0]).forEach(function (L) {
      var d = ""; for (j = 0; j < ny; j++) for (i = 0; i < nx; i++) { var q = [V[j][i] - L, V[j][i + 1] - L, V[j + 1][i + 1] - L, V[j + 1][i] - L], P = []; if (q[0] > 0 !== q[1] > 0) P.push([i + q[0] / (q[0] - q[1]), j]); if (q[1] > 0 !== q[2] > 0) P.push([i + 1, j + q[1] / (q[1] - q[2])]); if (q[3] > 0 !== q[2] > 0) P.push([i + q[3] / (q[3] - q[2]), j + 1]); if (q[0] > 0 !== q[3] > 0) P.push([i, j + q[0] / (q[0] - q[3])]); for (var k = 0; k + 1 < P.length; k += 2) d += "M" + X(P[k][0]) + "," + Y(P[k][1]) + "L" + X(P[k + 1][0]) + "," + Y(P[k + 1][1]); }
      if (d) el("path", { d: d, fill: "none", stroke: L ? MUTED : INK, "stroke-width": L ? 1.6 : 2.8, "stroke-linecap": "round", "stroke-dasharray": "none", opacity: L ? 0.75 : 1 }, par);
    });
  }

  /* ---------- a small 3-D view: turn by az, look down by 24 degrees ---------- */
  function view3(az, cx, cy, s) { var a = az * Math.PI / 180, ca = Math.cos(a), sa = Math.sin(a), ce = Math.cos(0.42), se = Math.sin(0.42); return function (x, y, z) { var u = ca * x - sa * y, v = sa * x + ca * y; return [cx + s * u, cy - s * (z * ce + v * se), v]; }; }
  function polyg(P, at) { el("polygon", Object.assign({ points: P.map(function (p) { return p[0].toFixed(1) + "," + p[1].toFixed(1); }).join(" ") }, at)); }
  function mark(x, y, c, r, at) { r = r || 5.5; if (c > 0) el("circle", Object.assign({ cx: x, cy: y, r: r, fill: BLUE, stroke: "#fff", "stroke-width": 1.2 }, at || {})); else el("rect", Object.assign({ x: x - r + 0.5, y: y - r + 0.5, width: 2 * r - 1, height: 2 * r - 1, fill: RED, stroke: "#fff", "stroke-width": 1.2 }, at || {})); }
  function cell(x, y, w, h, s, at, tat) { el("rect", Object.assign({ x: x, y: y, width: w, height: h, rx: 5, fill: "#fff", stroke: "#9aa5b1", "stroke-width": 1.4 }, at || {})); mid(x + w / 2, y + h / 2 + 5, s, Object.assign({ "font-size": 14, "font-weight": 700 }, tat || {})); }
  function table(K, x, y, s, names, fmt) {   // a table of kernel values as a heat map
    var n = K.length, m = 1e-9; K.forEach(function (r) { r.forEach(function (v) { m = Math.max(m, Math.abs(v)); }); });
    K.forEach(function (r, i) { mid(x + s * (i + 0.5), y - 7, names[i], { "font-size": 12.5, "font-weight": 700 }); txt(x - 7, y + s * (i + 0.5) + 4, names[i], { "font-size": 12.5, "font-weight": 700, "text-anchor": "end" }); r.forEach(function (v, j) { var c = redblue(-0.75 * v / m).map(Math.round); el("rect", { x: x + s * j, y: y + s * i, width: s, height: s, fill: "rgb(" + c.join(",") + ")", stroke: "#fff" }); mid(x + s * (j + 0.5), y + s * (i + 0.5) + 4.5, fmt ? fmt(v) : f(v, 2), { "font-size": s > 44 ? 13 : 11.5, "class": "" }); }); });
  }

  /* ---------- state and pictures of the steps ---------- */
  var ang = 30, qp = [2, 1], pick = [], rev = 1, cur = null, show = {}, idx = -1, tm = null, DIG = null, digErr = false, PF = {}, TF = {}, MF = {};
  function digWait() { mid(220, 180, digErr ? "The images could not be loaded." : "Loading the images …"); }
  function imgOf(X, i) { return Array.prototype.slice.call(X, i * ND, (i + 1) * ND); }
  function fitOf(d, o, C) { var k = d + JSON.stringify(o) + C; if (!MF[k]) { MF[k] = svmFit(setOf(d).X, setOf(d).Y, o, C, 1e-5); MF[k].nw = accOn(MF[k], newOf(d)); } return MF[k]; }
  function fourNine(k) { if (!PF[k]) { var P = pairK(DIG, 4, 9, k === "lin" ? { k: "lin" } : { k: "rbf", s: 3 }, k === "lin" ? 0.1 : 10, 4000), ok = 0, n = 0, bad = []; DIG.yt.forEach(function (y, i) { if (y !== 4 && y !== 9) return; n++; if ((pairScore(P, kCache(DIG, DIG.Xt, i)) > 0) === (y === 4)) ok++; else bad.push(i); }); P.te = ok / n; P.n = n; P.bad = bad; PF[k] = P; } return PF[k]; }
  function tenFit(k) { if (!TF[k]) { var M = PAIRS.map(function (p) { return pairK(DIG, p[0], p[1], k === "lin" ? { k: "lin" } : { k: "rbf", s: 3 }, k === "lin" ? 0.1 : 10, 1000); }), bad = []; for (var i = 0; i < 1000; i++) if (argmax(votes(M, DIG, DIG.Xt, i)) !== DIG.yt[i]) bad.push(i); TF[k] = { M: M, bad: bad, acc: 1 - bad.length / 1000 }; } return TF[k]; }
  function testIdx(v, T) { return /^bad/.test(v) ? T.bad[+v.slice(3)] : +v; }
  function loudest(Ms, X, i, sign) {         // training images with the largest contributions a_i y_i k(x_i, x) for the answer
    var kf = kCache(DIG, X, i), o = {}; Ms.forEach(function (P, m) { P.S.forEach(function (s) { var v = s[1] * kf(s[0], P.g) * sign[m]; if (v > 0) o[s[0]] = (o[s[0]] || 0) + v; }); }); return Object.keys(o).map(function (t) { return { t: +t, v: o[t], k: kf(+t, Ms[0].g) }; }).sort(function (a, b) { return b.v - a.v; });
  }
  var SMOP = null; function smoPath() { if (!SMOP) { var D = setOf("moons"), full = svmFit(D.X, D.Y, { k: "rbf", s: 1 }, 1, 1e-4), n = full.it, L = []; for (var t = 0; t <= n; t++) L.push(svmFit(D.X, D.Y, { k: "rbf", s: 1 }, 1, 1e-4, t).D); SMOP = { n: n, D: L }; } return SMOP; }
  var FOLD = {}; function foldOf(k) { if (!FOLD[k]) { var D = setOf("moons"), a = { X: [], Y: [] }, b = { X: [], Y: [] }; D.X.forEach(function (x, i) { var q = Math.floor(i / 2) % 5 === k ? b : a; q.X.push(x); q.Y.push(D.Y[i]); }); var R = svmFit(a.X, a.Y, { k: "rbf", s: 1 }, 1, 1e-5); FOLD[k] = { a: a, b: b, R: R, acc: accOn(R, b) }; } return FOLD[k]; }
  // step 22: right answers on 1,000 test images, trained with the solver above (45 machines, ties decided by the sum of the scores). Step 23: 1,000 other images, trained with scikit-learn
  var GROW = { n: [50, 100, 200, 500, 1000, 2000, 4000], lin: [0.502, 0.61, 0.694, 0.828, 0.852, 0.879, 0.906], rbf: [0.591, 0.641, 0.737, 0.863, 0.894, 0.925, 0.942] };
  var WIDE = { s: [1, 2, 3, 4, 6, 10], tr: [1, 1, 0.9997, 0.9957, 0.978, 0.9507], va: [0.859, 0.96, 0.954, 0.948, 0.94, 0.928], sv: [2647, 1698, 1327, 1185, 1133, 1281] };
  function poly4(d) { return { k: "poly", d: d, c: 1, g: 0.25 }; }
  function curve(a, fn, x0, x1, col, w, dash, par) { var P = []; for (var i = 0; i <= 160; i++) { var x = x0 + (x1 - x0) * i / 160; P.push([a.X(x), a.Y(fn(x))]); } return line(P, col, w, dash, par); }
  var DRAW = {
    lift1: function () {
      height(376); var a = box(svg, 40, 26, 390, 306, -3.6, 3.6, -0.8, 9.8, [-3, -2, -1, 0, 1, 2, 3], [0, 2, 4, 6, 8], "x", "new feature x²"), t = rev < 1 ? rev * rev * (3 - 2 * rev) : 1;
      if (t === 1) { el("rect", { x: 40, y: a.Y(4), width: 390, height: a.Y(1) - a.Y(4), fill: "#fef3c7", opacity: 0.9 }); el("line", { x1: 40, x2: 430, y1: a.Y(2.5), y2: a.Y(2.5), stroke: INK, "stroke-width": 2.8 }); txt(424, a.Y(2.5) - 6, "x² = 2.5", { "text-anchor": "end", "font-weight": 700 }); }
      curve(a, function (x) { return t * Math.min(9.8, x * x); }, -3.13, 3.13, GREY, 1.8, "5 4"); el("line", { x1: 40, x2: 430, y1: a.Y(0), y2: a.Y(0), stroke: MUTED, "stroke-width": 1.6 });
      LX.forEach(function (x, i) { el("line", { x1: a.X(x), x2: a.X(x), y1: a.Y(0), y2: a.Y(t * x * x), stroke: "#cbd2d9" }); mark(a.X(x), a.Y(t * x * x), LY[i], 7); });
    },
    lift2: function (s) {
      height(390); var D = setOf("ring"), R = fitOf("ring", { k: "lift" }, 1), w = [0, 0, 0], P = view3(ang, 220, 312, 32), t = s.anim ? Math.min(1, rev * 1.25) : 1, z = 0.24; if (s.anim) ang = -30 + 60 * rev; P = view3(ang, 220, 312, 32);
      D.X.forEach(function (x, i) { var q = R.a[i] * D.Y[i]; w[0] += q * x[0]; w[1] += q * x[1]; w[2] += q * dot(x, x); }); var hz = function (x, y) { return (-R.b - w[0] * x - w[1] * y) / w[2]; }, g;
      polyg([P(-4.4, -4.4, 0), P(4.4, -4.4, 0), P(4.4, 4.4, 0), P(-4.4, 4.4, 0)], { fill: "#f8fafc", stroke: "#cbd2d9" }); for (g = -4; g <= 4; g += 2) { [[P(g, -4.4, 0), P(g, 4.4, 0)], [P(-4.4, g, 0), P(4.4, g, 0)]].forEach(function (q) { el("line", { x1: q[0][0], y1: q[0][1], x2: q[1][0], y2: q[1][1], stroke: "#e4e7eb" }); }); }
      var C = []; for (g = 0; g <= 72; g++) { var th = g * Math.PI / 36, lo = 0, hi = 5; for (var k = 0; k < 40; k++) { var m = (lo + hi) / 2; if (m * m < hz(m * Math.cos(th), m * Math.sin(th))) lo = m; else hi = m; } C.push(P(lo * Math.cos(th), lo * Math.sin(th), 0)); } if (t === 1) line(C, INK, 2.8);
      var L = D.X.map(function (x, i) { var h = dot(x, x); return { x: x, y: D.Y[i], h: h, p: P(x[0], x[1], t * z * h), up: h > hz(x[0], x[1]) }; }).sort(function (a, b) { return b.p[2] - a.p[2]; }), dr = function (q) { var b = P(q.x[0], q.x[1], 0); el("line", { x1: b[0], y1: b[1], x2: q.p[0], y2: q.p[1], stroke: "#cbd2d9" }); mark(q.p[0], q.p[1], q.y, 5); };
      L.filter(function (q) { return !q.up; }).forEach(dr); if (t === 1) polyg([[-4.4, -4.4], [4.4, -4.4], [4.4, 4.4], [-4.4, 4.4]].map(function (q) { return P(q[0], q[1], z * hz(q[0], q[1])); }), { fill: "#f59e0b", "fill-opacity": 0.32, stroke: AMBER }); L.filter(function (q) { return q.up; }).forEach(dr);
      txt(10, 20, "height = x₁² + x₂²", { "font-weight": 700, "font-size": 14 });
    },
    xor4: function (s) {
      height(366); var A = plane(svg, [-2.4, 2.4, -2, 2], 360); if (s.f) field(svg, A, function (x) { return x[0] * x[1]; }, { map: true, max: 2 }); points(svg, A, CX, CY, {}); CX.forEach(function (x) { txt(A.X(x[0]) + 11, A.Y(x[1]) - 9, "x₁x₂ = " + String(x[0] * x[1]).replace("-", "−"), { "font-size": 12.5, "font-weight": 700 }); });
    },
    count: function (s) {
      height(340); var Q = [1, 2, 3, 4, 5], a = box(svg, 62, 26, 368, 268, 0, 5, 0, 13, [], [[0, "1"], [3, "thousand"], [6, "million"], [9, "billion"], [12, "10¹²"]], "", "number of features (each line: 1,000 times more)"); Q.forEach(function (d) { var n = binom(s.p + d, d), h = Math.log10(n) * Math.min(1, rev * 6 - d + 1), on = d === s.d; if (h > 0) el("rect", { x: a.X(d - 0.8), y: a.Y(h), width: a.X(0.6) - a.X(0), height: a.Y(0) - a.Y(h), fill: on ? PURPLE : GREY }); mid(a.X(d - 0.5), 312, "degree " + d, { "font-size": 12.5, "font-weight": on ? 700 : 400 }); if (rev === 1) mid(a.X(d - 0.5), a.Y(h) - 6, n < 1e6 ? n.toLocaleString("en-US") : n < 1e9 ? f(n / 1e6, 1) + " M" : f(n / 1e9, 1) + " bn", { "font-size": 12, "font-weight": on ? 700 : 400 }); });
    },
    ways: function (s) {
      height(372); var x = s.x, z = s.z, p = phi2(x), q = phi2(z), t = rev * 5, i, on = function (k) { return { opacity: t >= k ? 1 : 0.08 }; }, vis = function (k, fn) { if (t >= k || rev === 1) fn(); };
      txt(12, 20, "The long way: three new features each", { "font-weight": 700, "font-size": 14 }); [["x", x, p, 30, BLUE], ["z", z, q, 84, GREEN]].forEach(function (r) { txt(12, r[3] + 25, r[0], { "font-size": 16, "font-weight": 700, fill: r[4] }); cell(30, r[3] + 4, 88, 32, "(" + f(r[1][0]) + ", " + f(r[1][1]) + ")", { stroke: r[4] }); vis(0.6, function () { arrow(svg, 122, r[3] + 20, 146, r[3] + 20, MUTED, 2); for (i = 0; i < 3; i++) cell(150 + 94 * i, r[3] + 4, 86, 32, f(r[2][i], 3), { stroke: r[4] }); }); });
      vis(1.8, function () { for (i = 0; i < 3; i++) { mid(193 + 94 * i, 136, "×", { "font-size": 14, fill: MUTED }); cell(150 + 94 * i, 144, 86, 32, f(p[i] * q[i], 3), { fill: "#f5f3ff", stroke: PURPLE }); if (i) mid(240 + 94 * (i - 1), 165, "+", { "font-size": 16, "font-weight": 700 }); } }); vis(2.8, function () { txt(150, 204, "sum = " + f(dot(p, q), 3), { "font-size": 17, "font-weight": 700, fill: PURPLE }); });
      el("line", { x1: 12, x2: 428, y1: 226, y2: 226, stroke: "#e4e7eb", "stroke-width": 2 }); txt(12, 252, "The shortcut: one dot product, then square", { "font-weight": 700, "font-size": 14 }); vis(3.4, function () { cell(30, 268, 150, 36, "x · z = " + f(dot(x, z)), { stroke: AMBER }); }); vis(4.2, function () { arrow(svg, 186, 286, 240, 286, MUTED, 2); mid(212, 278, "square", { "font-size": 12 }); cell(248, 268, 150, 36, "(x · z)² = " + f(dot(x, z) * dot(x, z)), { fill: "#fff7ed", stroke: AMBER }); txt(248, 330, "the same number", { "font-weight": 700, fill: GREEN, "font-size": 15 }); });
    },
    gram: function (s) {
      height(470); var N = ["a", "b", "c", "d", "e", "f"], k = CANDK[s.k], K = EP.map(function (a) { return EP.map(function (b) { return k(a, b); }); }), A = plane(svg, [-3, 3, -1.6, 2.6], 176); EP.forEach(function (p, i) { var hi = s.hi && s.hi.indexOf(i) >= 0; el("circle", { cx: A.X(p[0]), cy: A.Y(p[1]), r: hi ? 7 : 5.5, fill: INK }); txt(A.X(p[0]) + 9, A.Y(p[1]) - 6, N[i], { "font-size": 14, "font-weight": 700 }); }); table(K, 90, 206, 43, N, s.k === "rbf" ? two : null);
      if (s.hi) { el("rect", { x: 90 + 43 * s.hi[1], y: 206 + 43 * s.hi[0], width: 43, height: 43, fill: "none", stroke: PURPLE, "stroke-width": 3 }); el("line", { x1: A.X(EP[s.hi[0]][0]), y1: A.Y(EP[s.hi[0]][1]), x2: A.X(EP[s.hi[1]][0]), y2: A.Y(EP[s.hi[1]][1]), stroke: PURPLE, "stroke-width": 2.6, "stroke-dasharray": "5 3" }); }
    },
    xork: function () { height(330); txt(10, 20, "table K: (xᵢ · xⱼ)²", { "font-weight": 700, "font-size": 14 }); table(CX.map(function (a) { return CX.map(function (b) { return Math.pow(dot(a, b), 2); }); }), 118, 58, 60, ["(1,1)", "(−1,−1)", "(1,−1)", "(−1,1)"]); mid(220, 322, "blue points +1: first two · red points −1: last two", { "font-size": 12.5, fill: MUTED }); },
    sum4: function () {
      height(500); var A = plane(svg, [-2.9, 2.9, -2.3, 2.3], 336), T = CX.map(function (x, i) { return CY[i] * Math.pow(dot(x, qp), 2) / 8; }); field(svg, A, function (x) { return x[0] * x[1]; }, {}); CX.forEach(function (x) { el("line", { x1: A.X(x[0]), y1: A.Y(x[1]), x2: A.X(qp[0]), y2: A.Y(qp[1]), stroke: "#cbd2d9", "stroke-dasharray": "3 3" }); }); points(svg, A, CX, CY, { alpha: [1, 1, 1, 1], C: 9 }); el("circle", { cx: A.X(qp[0]), cy: A.Y(qp[1]), r: 9, fill: PURPLE, stroke: "#fff", "stroke-width": 2 }); txt(A.X(qp[0]) + 12, A.Y(qp[1]) - 8, "x", { "font-size": 16, "font-weight": 700, fill: PURPLE });
      var m = Math.max(1, Math.abs(qp[0] * qp[1]), Math.max.apply(null, T.map(Math.abs))) * 1.2, a = box(svg, 34, 362, 396, 104, 0, 5, -m, m, [], [0], "", "parts of the score"); T.concat([T.reduce(function (p, q) { return p + q; }, 0)]).forEach(function (v, i) { el("rect", { x: a.X(i + 0.25), y: Math.min(a.Y(v), a.Y(0)), width: a.X(0.5) - a.X(0), height: Math.max(1, Math.abs(a.Y(v) - a.Y(0))), fill: i === 4 ? PURPLE : v >= 0 ? BLUE : RED }); mid(a.X(i + 0.5), 482, i === 4 ? "f(x) = " + f(v, 2) : f(v, 3), { "font-size": 13, "font-weight": i === 4 ? 700 : 400 }); });
    },
    fit: function (s) { height(396); var A = plane(svg, R5, 390), D = setOf(s.d), R = s.R || fitOf(s.d, s.o, s.C); field(svg, A, R.f, { map: s.map }); points(svg, A, D.X, D.Y, { alpha: s.ring === false ? null : R.a, C: s.C }); },
    eigs: function (s) { height(470); var N = ["a", "b", "c", "d", "e", "f"], K = EP.map(function (a) { return EP.map(function (b) { return CANDK[s.k](a, b); }); }), E = eig(K), hi = Math.max.apply(null, E) * 1.3, lo = Math.min(0, E[5] * 1.6), a = box(svg, 44, 26, 386, 126, 0, 6, lo, hi, [], [0], "", "the six eigenvalues of the table"); E.forEach(function (v, i) { var u = Math.abs(v) < 1e-9 ? 0 : v; el("rect", { x: a.X(i + 0.2), y: Math.min(a.Y(u), a.Y(0)), width: a.X(0.6) - a.X(0), height: Math.max(1.5, Math.abs(a.Y(u) - a.Y(0))), fill: u < 0 ? RED : GREEN }); mid(a.X(i + 0.5), u >= 0 ? a.Y(u) - 4 : a.Y(u) + 12, two(u), { "font-size": 11.5, "font-weight": 700 }); }); table(K, 90, 206, 43, N, s.k === "lin" || s.k === "poly" ? null : two); },
    simil: function (s) { height(376); var a = box(svg, 44, 26, 386, 306, 0, 5, 0, 1.05, [0, 1, 2, 3, 4, 5], [0, 0.25, 0.5, 0.75, 1], "distance between the two points", "similarity k"); [0.5, 1, 2].forEach(function (q) { if (q !== s.s) curve(a, function (x) { return Math.exp(-x * x / (2 * q * q)); }, 0, 5, "#d5dbe1", 2.4); }); var fn = function (x) { return Math.exp(-x * x / (2 * s.s * s.s)); }; curve(a, fn, 0, 5, PURPLE, 3.2); el("line", { x1: a.X(s.s), x2: a.X(s.s), y1: a.Y(0), y2: a.Y(fn(s.s)), stroke: AMBER, "stroke-width": 2, "stroke-dasharray": "5 3" }); txt(a.X(s.s) + 6, a.Y(0.04), "σ", { fill: AMBER, "font-weight": 700, "font-size": 15 }); el("circle", { cx: a.X(s.r), cy: a.Y(fn(s.r)), r: 7, fill: PURPLE, stroke: "#fff", "stroke-width": 1.5 }); txt(a.X(s.r) + 10, a.Y(fn(s.r)) - 8, (f(fn(s.r), 3) === "0" ? "≈ 0" : f(fn(s.r), 3)), { fill: PURPLE, "font-weight": 700, "font-size": 15 }); },
    bumps: function (s) {
      height(376); var X = LX.map(function (x) { return [x]; }), R = svmFit(X, LY, { k: "rbf", s: s.s }, 10, 1e-8), top = Math.max(3.2, 1.08 * Math.max.apply(null, R.a)), a = box(svg, 40, 26, 390, 306, -5, 5, -top, top, [-4, -2, 0, 2, 4], top > 5 ? [-10, -5, 0, 5, 10].filter(function (v) { return Math.abs(v) < top; }) : [-3, -2, -1, 0, 1, 2, 3], "x", "score"), n = rev * (LX.length + 0.999), part = function (x, i) { return R.a[i] * LY[i] * Math.exp(-(x - LX[i]) * (x - LX[i]) / (2 * s.s * s.s)); };
      el("line", { x1: 40, x2: 430, y1: a.Y(0), y2: a.Y(0), stroke: MUTED, "stroke-width": 1.4 }); LX.forEach(function (q, i) { if (i < n && R.a[i] > 1e-6) curve(a, function (x) { return part(x, i); }, -5, 5, LY[i] > 0 ? "#93b4f5" : "#eda79e", 2, "5 3"); }); curve(a, function (x) { var v = R.b; LX.forEach(function (_, i) { if (i < Math.floor(n)) v += part(x, i); }); return Math.max(-top, Math.min(top, v)); }, -5, 5, PURPLE, 3.4); LX.forEach(function (x, i) { mark(a.X(x), a.Y(0), LY[i], 7); });
    },
    land: function (s) {
      height(390); var R = fitOf(s.d, { k: "rbf", s: s.s }, 1), n = 30, P, i, j, Q = [], V = []; if (s.anim) ang = -40 + 70 * rev; P = view3(ang, 218, 232, 34); for (j = 0; j <= n; j++) { V.push([]); for (i = 0; i <= n; i++) V[j].push(R.f([-4.6 + 9.2 * i / n, -4.6 + 9.2 * j / n]) * (s.anim ? Math.min(1, rev * 1.5) : 1)); }
      var pt = function (i, j) { return P(-4.6 + 9.2 * i / n, -4.6 + 9.2 * j / n, 1.5 * V[j][i]); }; for (j = 0; j < n; j++) for (i = 0; i < n; i++) { var c = [pt(i, j), pt(i + 1, j), pt(i + 1, j + 1), pt(i, j + 1)], v = (V[j][i] + V[j][i + 1] + V[j + 1][i + 1] + V[j + 1][i]) / 4; Q.push({ c: c, v: v, d: c[0][2] + c[2][2] }); }
      Q.sort(function (a, b) { return b.d - a.d; }).forEach(function (q) { polyg(q.c, { fill: "rgb(" + redblue(-0.2 * Math.sign(q.v) - 0.5 * Math.max(-1, Math.min(1, q.v / 1.5))).map(Math.round).join(",") + ")", stroke: "#fff", "stroke-width": 0.5 }); }); txt(10, 20, "height = score f(x)", { "font-weight": 700, "font-size": 14 });
    },
    series: function (s) { height(376); var a = box(svg, 44, 26, 386, 306, -2, 5, -0.15, 1.1, [-2, -1, 0, 1, 2, 3, 4, 5], [0, 0.5, 1], "x", "k(x, 2)"); curve(a, function (x) { return Math.exp(-(x - 2) * (x - 2) / 2); }, -2, 5, GREY, 7); curve(a, function (x) { return taylor(x, 2, s.M); }, -2, 5, PURPLE, 2.8); el("circle", { cx: a.X(2), cy: a.Y(taylor(2, 2, s.M)), r: 6, fill: PURPLE }); },
    nwat: function (s) { height(376); var a = box(svg, 44, 26, 386, 306, 0, 5, -1.5, 7, [0, 1, 2, 3, 4, 5], [0, 2, 4, 6], "x", "y"), w = nw(s.q, s.s), m = Math.max.apply(null, w.W); curve(a, function (x) { return 2 * Math.sin(x) + x; }, 0, 5, GREY, 2.2, "6 4"); curve(a, function (x) { return nw(x, s.s).y; }, 0, 5, PURPLE, 3); NW.X.forEach(function (x, i) { el("circle", { cx: a.X(x), cy: a.Y(NW.Y[i]), r: 3 + 5 * w.W[i] / m, fill: AMBER, "fill-opacity": 0.25 + 0.7 * w.W[i] / m, stroke: "#b45309", "stroke-width": 0.8 }); }); el("line", { x1: a.X(s.q), x2: a.X(s.q), y1: 26, y2: 332, stroke: PURPLE, "stroke-dasharray": "3 3" }); el("circle", { cx: a.X(s.q), cy: a.Y(w.y), r: 7, fill: PURPLE, stroke: "#fff", "stroke-width": 1.5 }); },
    fold: function (s) { height(396); var k = s.anim ? Math.min(4, Math.floor(rev * 5)) : 4, A = plane(svg, R5, 390), F; if (!s.anim) k = s.k; else if (pick[0] !== k) sync(k); shownFold = k; F = foldOf(k); field(svg, A, F.R.f, { kerbs: false }); points(svg, A, F.a.X, F.a.Y, {}); F.b.X.forEach(function (x, i) { var ok = F.b.Y[i] * F.R.f(x) > 0; el("circle", { cx: A.X(x[0]), cy: A.Y(x[1]), r: 11, fill: "none", stroke: ok ? GREEN : PURPLE, "stroke-width": ok ? 3 : 4.5 }); }); points(svg, A, F.b.X, F.b.Y, { nolab: true }); txt(A.l + 28, A.t + 16, "fold " + (k + 1) + " is held out", { "font-weight": 700, "font-size": 14 }); },
    train: function (s) { height(530); var L = smoPath(), t = Math.round(L.n * (s.anim ? rev : 1)), D = setOf("moons"), R = svmFit(D.X, D.Y, { k: "rbf", s: 1 }, 1, 1e-4, t), A = plane(svg, R5, 390); field(svg, A, R.f, { n: 70 }); points(svg, A, D.X, D.Y, { alpha: R.a, C: 1 }); shownIt = [t, R.D, R.nsv, R.acc]; var a = box(svg, 40, 414, 390, 82, 0, L.n, 0, L.D[L.n] * 1.1, [0, 20, 40, 60, 80, 100].filter(function (v) { return v <= L.n; }), [0, 10].filter(function (v) { return v < L.D[L.n]; }), "pairs improved", "value of the dual"); line(L.D.slice(0, t + 1).map(function (v, i) { return [a.X(i), a.Y(v)]; }), GREEN, 2.8); el("circle", { cx: a.X(t), cy: a.Y(L.D[t]), r: 5, fill: GREEN }); },
    why: function (s) {
      if (!DIG) return digWait(); height(400); var P = fourNine(s.k), i = testIdx(s.i, P), kf = kCache(DIG, DIG.Xt, i), y = DIG.yt[i], v = pairScore(P, kf); txt(12, 20, "test image: a " + y, { "font-weight": 700, "font-size": 14 }); gridImg(svg, imgOf(DIG.Xt, i), 12, 28, 8, grey); txt(140, 60, "score = " + sg(v, 2), { "font-size": 20, "font-weight": 700, fill: v > 0 ? BLUE : RED }); txt(140, 84, "read as " + (v > 0 ? 4 : 9) + ((v > 0) === (y === 4) ? " (right)" : " (wrong)"), { "font-size": 15 }); txt(140, 108, P.S.length + " support vectors speak", { fill: MUTED });
      [[1, "loudest voices for 4", BLUE], [-1, "loudest voices for 9", RED]].forEach(function (z, r) { var L = loudest([P], DIG.Xt, i, [z[0]]).slice(0, 5); txt(12, 168 + 118 * r, z[1], { "font-weight": 700, fill: z[2], "font-size": 14 }); L.forEach(function (q, k) { if (k / 5 > rev && rev < 1) return; gridImg(svg, imgOf(DIG.X, q.t), 12 + 85 * k, 176 + 118 * r, 5, grey); mid(47 + 85 * k, 262 + 118 * r, (z[0] * q.v < 0 ? "−" : "+") + Math.abs(q.v).toFixed(2), { "font-size": 12.5, "font-weight": 700 }); }); });
    },
    ten: function (s) { if (!DIG) return digWait(); height(390); var T = tenFit(s.k), i = testIdx(s.i, T), v = votes(T.M, DIG, DIG.Xt, i), k = argmax(v), y = DIG.yt[i]; txt(12, 20, "test image: a " + y, { "font-weight": 700, "font-size": 14 }); gridImg(svg, imgOf(DIG.Xt, i), 12, 28, 9, grey); txt(170, 50, "45 machines vote.", { "font-size": 15, "font-weight": 700 }); txt(170, 76, "Trained on 1,000 images in your browser."); txt(170, 98, "Every digit takes part in 9 duels."); scoreBars(svg, v.map(Math.round), k, y, 186, 170, "votes"); },
    grow: function (s) { height(376); var a = box(svg, 48, 26, 380, 306, 1.6, 3.7, 0.4, 1, GROW.n.map(function (n) { return [Math.log10(n), String(n)]; }), [0.4, 0.6, 0.8, 1].map(function (v) { return [v, pc(v, 0)]; }), "training images", "right answers on 1,000 test images"), n = Math.max(1, Math.round(7 * rev)); [["lin", GREY], ["rbf", PURPLE]].forEach(function (q) { var P = GROW.n.slice(0, n).map(function (m, i) { return [a.X(Math.log10(m)), a.Y(GROW[q[0]][i])]; }); line(P, q[1], 3); P.forEach(function (p) { el("circle", { cx: p[0], cy: p[1], r: 4.5, fill: q[1] }); }); }); var x = a.X(Math.log10(s.n)); el("line", { x1: x, x2: x, y1: 26, y2: 332, stroke: INK, "stroke-dasharray": "3 3" }); },
    wide: function (s) { height(376); var a = box(svg, 48, 26, 380, 306, -0.05, 1.05, 0.8, 1.01, WIDE.s.map(function (v) { return [Math.log10(v), String(v)]; }), [0.8, 0.85, 0.9, 0.95, 1].map(function (v) { return [v, pc(v, 0)]; }), "width σ", "right answers"), n = Math.max(1, Math.round(6 * rev)); [["tr", GREY], ["va", AMBER]].forEach(function (q) { var P = WIDE.s.slice(0, n).map(function (m, i) { return [a.X(Math.log10(m)), a.Y(WIDE[q[0]][i])]; }); line(P, q[1], 3); P.forEach(function (p) { el("circle", { cx: p[0], cy: p[1], r: 4.5, fill: q[1] }); }); }); var x = a.X(Math.log10(s.s)); el("line", { x1: x, x2: x, y1: 26, y2: 332, stroke: INK, "stroke-dasharray": "3 3" }); },
  };
  var shownIt = [0, 0, 0, 0], shownFold = 0;
  function scoreBars(par, v, k, y, top, h, lab) {   // ten bars, also negative ones
    var lo = Math.min(0, Math.min.apply(null, v)), hi = Math.max(0.5, Math.max.apply(null, v)), Y = function (u) { return top + 26 + (h - 44) * (hi - u) / (hi - lo); }; txt(12, top + 4, lab, { "font-weight": 700 }, par); el("line", { x1: 12, x2: 430, y1: Y(0), y2: Y(0), stroke: MUTED }, par);
    v.forEach(function (u, d) { var x = 18 + 41 * d; el("rect", { x: x, y: Math.min(Y(0), Y(u)), width: 30, height: Math.max(1, Math.abs(Y(u) - Y(0))), fill: d === k ? AMBER : GREY }, par); mid(x + 15, u >= 0 ? Y(u) - 4 : Y(u) + 12, f(u, 1), { "font-size": 11 }, par); mid(x + 15, top + h + 14, d, { "font-size": 14, "font-weight": d === k || d === y ? 700 : 400, fill: d === y ? GREEN : INK }, par); });
  }

  function draw() { wipe(svg); height(376); DRAW[show.view](show); legend(show.legend); }

  /* ---------- the steps ---------- */
  function tup(v, k) { return "(" + v.map(function (q) { return f(q, k); }).join(",\\ ") + ")"; }
  function par1(v, k) { return v < 0 ? "(" + f(v, k) + ")" : f(v, k); }
  function getSteps() {
    var S = [], PX = [[[1, 2], "(1, 2)"], [[2, -1], "(2, −1)"], [[-1, 1], "(−1, 1)"]], PZ = [[[3, 1], "(3, 1)"], [[1, 1], "(1, 1)"], [[-2, 1], "(−2, 1)"]], byName = function (L, i) { return L[i][0]; }, KN = { lin: "linear", poly: "(x · z)²", rbf: "RBF, σ = 1", dist: "distance", tanh: "tanh(x · z − 1)" };
    /* 1 · new features */
    S.push({ phase: "m", title: "Lift the line", text: "Seven points on a line. The blue ones sit in the middle, the red ones on both sides. No single threshold on $x$ can separate them. Now give every point a <b>second feature</b>, its own square $x^2$. The points rise onto a parabola, and a straight horizontal line does the job. Back on the original line this rule is $x^2 < 2.5$: <b>two</b> thresholds, at about $-1.58$ and $1.58$.",
      ctl: [{ again: "▶ Lift again" }], tex: ["x \\;\\longmapsto\\; \\varphi(x) = (x,\\ x^2)", "f(x) = \\frac{5 - 2x^2}{3} = 0 \\;\\Rightarrow\\; x = \\pm\\sqrt{2.5}"], show: function () { return { view: "lift1", anim: 1800, legend: ONE.concat([["#fde68a", "widest empty street"]]) }; } });
    S.push({ phase: "m", title: "Lift the plane", text: "The same idea with two inputs: a blue centre inside a red ring. As the third feature we take the squared distance from the middle, $x_1^2 + x_2^2$. The ring rises high and the centre stays low, so a flat plane fits in between. Its trace on the floor is a closed <b>curve</b>. <b>Drag</b> sideways to walk around the scene.",
      tex: ["\\varphi(\\mathbf x) = (x_1,\\ x_2,\\ x_1^2 + x_2^2)"], ctl: [{ again: "▶ Lift again" }], show: function () { return { view: "lift2", drag: "turn", anim: replay || !quiet ? 2600 : 0, legend: ONE.concat([[AMBER, "separating plane"], [INK, "its trace on the floor"]]) }; }, read: function () { var R = fitOf("ring", { k: "lift" }, 1); return "A linear SVM in the three features classifies <b>" + pc(R.acc) + "</b> of the points correctly, with only <b>" + R.nsv + "</b> support vectors. Without the third feature: " + pc(fitOf("ring", { k: "lin" }, 1).acc) + "."; } });
    S.push({ phase: "m", title: "XOR needs one product", text: "Four corners, equal signs are blue, different signs are red. This is the famous XOR problem, which no straight line can solve. A single new feature is enough: the <b>product</b> $x_1 x_2$. It is $+1$ for both blue points and $-1$ for both red ones. The border $x_1 x_2 = 0$ is the pair of axes.",
      ctl: [{ label: "show", vals: [[0, "the points"], [1, "the new feature"]], def: 1 }], tex: ["f(\\mathbf x) = x_1 x_2,\\qquad y_i\\, f(\\mathbf x_i) = 1 \\text{ for all four points}"], show: function (k) { return { view: "xor4", f: k, legend: ONE }; } });
    S.push({ phase: "m", title: "Too many features", text: "We cannot know in advance which products help, so why not take <b>all</b> of them? Because there are too many. With $p$ inputs there are $\\binom{p+d}{d}$ products up to degree $d$. For 100 inputs and degree 5 that is almost 100 million numbers <b>for every point</b>. A small digit image has 196 inputs. We need a way to use these features without writing them down.",
      ctl: [{ label: "inputs p", vals: [[2, "2"], [10, "10"], [100, "100"], [196, "196"]], def: 100 }, { label: "degree d", vals: [[1, "1"], [2, "2"], [3, "3"], [4, "4"], [5, "5"]], def: 5 }], texf: function (p, d) { return ["\\binom{p + d}{d} = \\binom{" + (p + d) + "}{" + d + "} = " + binom(p + d, d).toLocaleString("en-US").replace(/,/g, "{,}")]; }, show: function (p, d) { return { view: "count", p: p, d: d, anim: 900, legend: [[PURPLE, "chosen degree"]] }; } });
    /* 2 · the kernel trick */
    S.push({ phase: "d", title: "Two ways to one number", text: "The SVM never asks for the features themselves. It only asks for <b>dot products</b> $\\varphi(\\mathbf x)^\\top \\varphi(\\mathbf z)$. For some features there is a shortcut: take the dot product of the original points and square it. Both ways give the same number. A function that delivers such a dot product directly is called a <b>kernel</b>.",
      ctl: [{ label: "x", vals: PX.map(function (q, i) { return [i, q[1]]; }), def: 0 }, { label: "z", vals: PZ.map(function (q, i) { return [i, q[1]]; }), def: 0 }, { again: "▶ Again" }], texf: function (i, j) { var x = byName(PX, i), z = byName(PZ, j), v = dot(x, z); return ["\\varphi(\\mathbf x) = (x_1^2,\\ \\sqrt2\\,x_1x_2,\\ x_2^2)", "k(\\mathbf x, \\mathbf z) = (" + par1(x[0]) + " \\cdot " + par1(z[0]) + " + " + par1(x[1]) + " \\cdot " + par1(z[1]) + ")^2 = " + par1(v) + "^2 = " + f(v * v)]; }, show: function (i, j) { return { view: "ways", x: byName(PX, i), z: byName(PZ, j), anim: 3200, legend: [[PURPLE, "through the features"], [AMBER, "through the kernel"]] }; } });
    S.push({ phase: "d", title: "All the SVM sees is a table", text: "Take six points and write the kernel value of every pair into a table, the <b>Gram matrix</b>. It is symmetric, and training needs nothing else: neither the coordinates nor the features. Another kernel gives another table, and so another classifier. The solver stays exactly the same.",
      ctl: [{ label: "kernel", vals: [["lin", "x · z"], ["poly", "(x · z)²"], ["rbf", "RBF"]], def: "poly" }, { label: "pair", vals: [[0, "b, d"], [1, "c, d"], [2, "d, f"]], def: 0 }], texf: function (k, q) { var P = [[1, 3], [2, 3], [3, 5]][q], a = EP[P[0]], b = EP[P[1]], v = dot(a, b), t = "k(" + "abcdef"[P[0]] + ", " + "abcdef"[P[1]] + ") = "; return [k === "lin" ? t + par1(a[0]) + " \\cdot " + par1(b[0]) + " + " + par1(a[1]) + " \\cdot " + par1(b[1]) + " = " + f(v) : k === "poly" ? t + par1(v) + "^2 = " + f(v * v) : t + "e^{-" + f(d2(a, b)) + "/2} " + eqT(CANDK.rbf(a, b), 4)]; }, show: function (k, q) { return { view: "gram", k: k, hi: [[1, 3], [2, 3], [3, 5]][q], legend: [["#7ba0e8", "large value"], ["#e08b80", "negative value"]] }; } });
    S.push({ phase: "d", title: "Solve XOR by hand", text: "The dual problem of 03-10 with a kernel in place of the dot product. For the four XOR points the table is simple: 4 for equal or opposite points, 0 for all others. By symmetry all four prices are equal, $\\alpha_i = \\alpha$. The dual becomes a parabola in one unknown. Its top is at $\\alpha = \\tfrac18$, so all four points are support vectors.",
      tex: ["\\max_{\\boldsymbol\\alpha}\\ \\sum_i \\alpha_i - \\tfrac12 \\sum_{i,j} \\alpha_i \\alpha_j\\, y_i y_j\\, k(\\mathbf x_i, \\mathbf x_j)", "4\\alpha - \\tfrac12 \\cdot 8 \\cdot 4\\,\\alpha^2 = 4\\alpha - 16\\alpha^2 \\;\\Rightarrow\\; \\alpha = \\tfrac18"], show: { view: "xork", legend: [["#7ba0e8", "4"], ["#e4e7eb", "0"]] } });
    S.push({ phase: "d", title: "The score is a sum over support vectors", text: "To classify a new point $\\mathbf x$, compare it with every support vector, multiply by $\\alpha_i y_i$ and add up. The weights $\\mathbf w$ in the feature space are never computed. <b>Drag</b> the purple point: blue bars pull the score up, red bars pull it down. The sum is always exactly $x_1 x_2$.",
      texf: function () { return ["f(\\mathbf x) = \\sum_{i \\in SV} \\alpha_i\\, y_i\\, k(\\mathbf x_i, \\mathbf x) + b", "f(" + tup(qp, 2).slice(1, -1) + ") = " + f(qp[0], 2) + " \\cdot " + par1(qp[1], 2) + " = " + f(qp[0] * qp[1], 2)]; }, show: { view: "sum4", drag: "point", legend: ONE.concat([[PURPLE, "new point and its score"]]) }, read: function () { return "The four parts add up to <b>" + f(qp[0] * qp[1], 2) + "</b>: class " + (qp[0] * qp[1] > 0 ? "+1 (blue)." : qp[0] * qp[1] < 0 ? "−1 (red)." : "undecided."); } });
    S.push({ phase: "d", title: "A dial for the degree", text: "The kernel $(\\gamma\\,\\mathbf x^\\top\\mathbf z + 1)^d$ contains all products <b>up to</b> degree $d$; the $+1$ brings in the lower ones. Degree 1 is a straight line. With a higher degree the border may bend more often. The cost of one kernel value hardly changes: one dot product and one power.",
      ctl: [{ label: "degree", vals: [[1, "1"], [2, "2"], [3, "3"], [5, "5"], [8, "8"]], def: 3 }, { label: "points", vals: [["moons", "moons"], ["ring", "ring"], ["xor", "XOR"]], def: "moons" }], texf: function (d) { return ["k(\\mathbf x, \\mathbf z) = \\left(\\tfrac14\\,\\mathbf x^\\top \\mathbf z + 1\\right)^{" + d + "}"]; }, show: function (d, D) { return { view: "fit", d: D, o: poly4(d), C: 1, legend: ONE.concat([SVL]) }; }, read: function (d, D) { var R = fitOf(D, poly4(d), 1); return "Right answers: <b>" + pc(R.acc) + "</b> of the training points, <b>" + pc(R.nw) + "</b> of new points. " + R.nsv + " support vectors."; } });
    S.push({ phase: "d", title: "Not every function is a kernel", text: "A kernel must be a dot product in <b>some</b> space. There, no vector may have a negative squared length. The test: build the table for any set of points and compute its <b>eigenvalues</b>. For a kernel none is negative (Mercer's condition). The plain distance fails, and so does this $\\tanh$. Then the dual need not be a simple hill, and the solver has no guarantee.",
      ctl: [{ label: "function", vals: Object.keys(KN).map(function (k) { return [k, KN[k]]; }), def: "dist" }], tex: ["\\mathbf c^\\top \\mathbf K\\, \\mathbf c = \\Big\\lVert \\sum_i c_i\\, \\varphi(\\mathbf x_i) \\Big\\rVert^2 \\ge 0 \\quad\\text{for every } \\mathbf c"], show: function (k) { return { view: "eigs", k: k, legend: [[GREEN, "zero or positive"], [RED, "negative: not a kernel"]] }; }, read: function (k) { var E = eig(EP.map(function (a) { return EP.map(function (b) { return CANDK[k](a, b); }); })), n = E.filter(function (v) { return v < -1e-9; }).length; return n ? "<b>" + n + "</b> negative eigenvalue" + (n > 1 ? "s" : "") + ": not a kernel." : "No negative eigenvalue: this table passes the test."; } });
    /* 3 · the RBF kernel */
    S.push({ phase: "s", title: "Similarity that fades with distance", text: "The most used kernel asks only one question: how <b>close</b> are the two points? It is 1 for identical points and falls towards 0. The width $\\sigma$ says how far \"close\" reaches. At the distance $\\sigma$ the similarity is about 0.607, at $3\\sigma$ only about 0.011. Libraries write $\\gamma = 1/(2\\sigma^2)$: a large $\\gamma$ means a <b>narrow</b> kernel.",
      ctl: [{ label: "σ", vals: [[0.5, "0.5"], [1, "1"], [2, "2"]], def: 1 }, { label: "distance", vals: [[0.5, "0.5"], [1, "1"], [2, "2"], [3, "3"]], def: 1 }], texf: function (s, r) { return ["k(\\mathbf x, \\mathbf z) = \\exp\\!\\Big(-\\frac{\\lVert \\mathbf x - \\mathbf z\\rVert^2}{2\\sigma^2}\\Big) = e^{-" + f(r * r / (2 * s * s), 5) + "} " + eqT(Math.exp(-r * r / (2 * s * s)), 4), "\\gamma = \\frac{1}{2 \\cdot " + s + "^2} = " + f(1 / (2 * s * s))]; }, show: function (s, r) { return { view: "simil", s: s, r: r, legend: [[PURPLE, "similarity"], [AMBER, "distance σ"]] }; } });
    S.push({ phase: "s", title: "One bump per support vector", text: "Back to the seven points on a line, now with the RBF kernel and without any lifting by hand. Every support vector puts a <b>bump</b> on the line: upwards for blue, downwards for red. The height is $\\alpha_i$, the width is $\\sigma$. The purple curve is the sum of all bumps plus $b$. Where it crosses zero, there is a border.",
      ctl: [{ label: "σ", vals: [[0.5, "0.5"], [1, "1"], [2, "2"]], def: 1 }, { again: "▶ Add the bumps" }], tex: ["f(x) = \\sum_i \\alpha_i y_i\\, e^{-(x - x_i)^2 / 2\\sigma^2} + b"], show: function (s) { return { view: "bumps", s: s, anim: 3200, legend: [["#93b4f5", "blue bumps"], ["#eda79e", "red bumps"], [PURPLE, "their sum, the score"]] }; } });
    S.push({ phase: "s", title: "Hills and valleys", text: "The same with two inputs. The score is a landscape: hills over blue points, valleys over red ones. The border is the <b>shoreline</b> at height zero, and it can have any shape, even several closed islands. <b>Drag</b> sideways to turn the landscape. Far away from all points every bump has faded to almost nothing, and only $b$ decides.",
      ctl: [{ label: "points", vals: [["ring", "ring"], ["xor", "XOR"], ["moons", "moons"]], def: "ring" }, { label: "view", vals: [["land", "landscape"], ["map", "map"]], def: "land" }, { again: "▶ Turn" }], show: function (d, v) { return v === "land" ? { view: "land", d: d, s: 1, drag: "turn", anim: quiet ? 0 : 2600, legend: [[BLUE, "score above 0"], [RED, "score below 0"]] } : { view: "fit", d: d, o: { k: "rbf", s: 1 }, C: 1, map: true, legend: ONE.concat([SVL]) }; }, read: function (d) { var R = fitOf(d, { k: "rbf", s: 1 }, 1); return "RBF kernel with σ = 1, C = 1: <b>" + pc(R.acc) + "</b> of the training points and <b>" + pc(R.nw) + "</b> of new points are right."; } });
    S.push({ phase: "s", title: "Endlessly many features", text: "Is there a feature space behind this kernel? Yes, with <b>infinitely</b> many features. Write the exponential as a power series: every term is one more feature. The purple curve uses only the first $M$ of them. The grey curve is the true kernel around the point 2. Nobody could store all the features, but the kernel needs one line.",
      ctl: [{ label: "features M", vals: [[1, "1"], [2, "2"], [4, "4"], [7, "7"], [12, "12"], [20, "20"]], def: 4 }], texf: function (M) { return ["\\varphi_j(x) = \\frac{x^j}{\\sqrt{j!}}\\, e^{-x^2/2},\\quad j = 0, 1, 2, \\dots", "\\sum_{j=0}^{" + (M - 1) + "} \\varphi_j(2)\\,\\varphi_j(2) " + eqT(taylor(2, 2, M), 4) + "\\quad (\\text{true: } 1)"]; }, show: function (M) { return { view: "series", M: M, legend: [[GREY, "the RBF kernel, σ = 1"], [PURPLE, "the first M features"]] }; } });
    S.push({ phase: "s", title: "The same kernel elsewhere", text: "The Gaussian kernel is older than the SVM. Here it predicts a <b>number</b>: the answer at $x$ is an average of all measured $y$, and near points weigh more. This is kernel regression (Nadaraya and Watson, 1964). Modern <b>attention</b> layers also average with similarities as weights, but there the similarities are learned. The curve comes from Dive into Deep Learning.",
      ctl: [{ label: "σ", vals: [[0.1, "0.1"], [0.2, "0.2"], [0.5, "0.5"], [1, "1"], [5, "5"]], def: 0.2 }, { label: "at x", vals: [[1, "1"], [2.5, "2.5"], [4, "4"]], def: 2.5 }], texf: function (s, x) { return ["\\hat y(x) = \\frac{\\sum_i k(x, x_i)\\, y_i}{\\sum_i k(x, x_i)}", "\\hat y(" + x + ") " + eqT(nw(x, s).y, 2) + ",\\qquad 2\\sin " + x + " + " + x + " " + eqT(2 * Math.sin(x) + x, 2)]; }, show: function (s, x) { return { view: "nwat", s: s, q: x, legend: [[AMBER, "measured points, size = weight"], [PURPLE, "prediction"], [GREY, "true curve"]] }; }, read: function (s) { return "Average distance to the true curve (root mean square): <b>" + f(nwErr(s), 2) + "</b>."; } });
    /* 4 · width and C */
    S.push({ phase: "t", title: "The width σ", text: "Two moons and the RBF kernel. With a very wide kernel every point influences the whole plane, and the border stays almost straight. With a very narrow one every point builds its own island. The training points are then all right, but more of the new points from the same moons are wrong. Watch the <b>second</b> number.",
      ctl: [{ label: "σ", vals: [[5, "5"], [2.5, "2.5"], [0.8, "0.8"], [0.25, "0.25"], [0.1, "0.1"]], def: 0.8 }], show: function (s) { return { view: "fit", d: "moons", o: { k: "rbf", s: s }, C: 1, legend: ONE.concat([SVL]) }; }, read: function (s) { var R = fitOf("moons", { k: "rbf", s: s }, 1); return "C = 1: <b>" + pc(R.acc) + "</b> of the 70 training points, <b>" + pc(R.nw) + "</b> of 1,050 new points. " + R.nsv + " support vectors."; } });
    S.push({ phase: "t", title: "The price limit C", text: "$C$ works as in 03-10: it limits how loud a single point may become, $0 \\le \\alpha_i \\le C$. A small $C$ forgives mistakes and keeps the border calm. A large $C$ bends the border until the last training point is right. Filled orange points have reached the limit $C$.",
      ctl: [{ label: "C", vals: [[0.1, "0.1"], [1, "1"], [10, "10"], [100, "100"], [1000, "1000"]], def: 1 }], show: function (C) { return { view: "fit", d: "moons", o: { k: "rbf", s: 0.8 }, C: C, legend: ONE.concat([SVL]) }; }, read: function (C) { var R = fitOf("moons", { k: "rbf", s: 0.8 }, C); return "σ = 0.8: <b>" + pc(R.acc) + "</b> of the training points, <b>" + pc(R.nw) + "</b> of new points. " + R.nsv + " support vectors, " + R.atC + " at the limit."; } });
    S.push({ phase: "t", title: "Let the data choose", text: "Neither $\\sigma$ nor $C$ is learned by the solver. We compare settings by <b>cross-validation</b>: cut the training points into five parts, train on four of them and test on the fifth, then change places. The average of the five results is the grade of this setting. Repeat it for a grid of settings, take the best, and only then open the test set.",
      ctl: [{ label: "held out", vals: [[0, "1"], [1, "2"], [2, "3"], [3, "4"], [4, "5"]], def: 0 }, { again: "▶ All five" }], tex: ["\\text{CV}(\\sigma, C) = \\frac15 \\sum_{k=1}^{5} \\text{accuracy on part } k"], show: function (k) { return { view: "fold", k: k, anim: replay ? 5000 : 0, done: function () { sync(4); }, legend: [[GREEN, "held out, right"], [PURPLE, "held out, wrong"]] }; }, read: function (k) { var a = [0, 1, 2, 3, 4].map(function (q) { return foldOf(q).acc; }); return "σ = 1, C = 1. The five parts: " + a.map(function (v, q) { return q === shownFold ? "<b>" + pc(v) + "</b>" : pc(v); }).join(", ") + ". Average: <b>" + pc(a.reduce(function (p, q) { return p + q; }, 0) / 5) + "</b>."; } });
    S.push({ phase: "t", title: "Watch the training", text: "The solver is the SMO of 03-10. It picks two points, moves their two prices together to the best values for this pair, and repeats. The only difference: it reads its numbers from the kernel table. First every score is the same; then hills and valleys grow, and the border finds its shape.",
      ctl: [{ again: "▶ Train again" }], show: function () { return { view: "train", anim: 5000, legend: ONE.concat([[GREEN, "value of the dual"]]) }; }, read: function () { return "Pairs improved: <b>" + shownIt[0] + "</b>. Dual " + f(shownIt[1], 2) + ", " + shownIt[2] + " support vectors, " + pc(shownIt[3]) + " of the training points right."; } });
    /* 5 · digits */
    S.push({ phase: "g", title: "Which images speak?", text: "Real data: is this a 4 or a 9? The machine keeps some of its training images as support vectors. For a new image each of them votes with $\\alpha_i y_i k(\\mathbf x_i, \\mathbf x)$. Under the RBF kernel only <b>similar</b> images are loud. So the machine can show its reasons: these are the images it compares with.",
      ctl: [{ label: "kernel", vals: [["rbf", "RBF, σ = 3"], ["lin", "linear"]], def: "rbf" }, { label: "test image", vals: [[4, "a 4"], [6, "another 4"], [7, "a 9"], [9, "another 9"], ["bad0", "a mistake"]], def: 4 }], show: function (k, i) { return { view: "why", k: k, i: i, anim: 900, legend: [[BLUE, "for 4"], [RED, "for 9"]] }; }, read: function (k) { if (!DIG) return ""; var P = fourNine(k); return "Trained on " + P.I.length + " images of 4 and 9: <b>" + P.S.length + "</b> support vectors, <b>" + pc(P.te) + "</b> of " + P.n + " test images right."; } });
    S.push({ phase: "g", title: "Ten digits, 45 machines", text: "One machine per pair of digits, and every machine has one vote, as in 03-10. All 45 are trained in your browser on the first 1,000 images. Switch the kernel and compare: with the same images the RBF machines read more test digits correctly. Curved borders pay off here, although the linear machines are already good.",
      ctl: [{ label: "kernel", vals: [["rbf", "RBF, σ = 3"], ["lin", "linear"]], def: "rbf" }, { label: "test image", vals: [[0, "7"], [1, "2"], [2, "1"], [3, "0"], [4, "4"], ["bad0", "mistake 1"], ["bad1", "mistake 2"]], def: 0 }], show: function (k, i) { return { view: "ten", k: k, i: i, legend: [[AMBER, "the answer"], [GREEN, "green number: the true digit"]] }; }, read: function (k, i) { if (!DIG) return ""; var T = tenFit(k); return "On all 1,000 test images: <b>" + pc(T.acc) + "</b> right." + tied(votes(T.M, DIG, DIG.Xt, testIdx(i, T))); } });
    S.push({ phase: "g", title: "More images, more memory", text: "Both kernels improve with more training images, and the RBF kernel stays ahead. But it must <b>keep</b> its support vectors: more images mean more of them, a bigger table and slower answers. The table for $n$ points has $n^2$ entries. Beyond some ten thousand points, other methods take over.",
      ctl: [{ label: "images", vals: GROW.n.map(function (n) { return [n, n.toLocaleString("en-US")]; }), def: 1000 }, { again: "▶ Draw" }], texf: function (n) { return ["n^2 = " + n.toLocaleString("en-US").replace(/,/g, "{,}") + "^2 = " + (n * n).toLocaleString("en-US").replace(/,/g, "{,}")]; }, show: function (n) { return { view: "grow", n: n, anim: replay ? 1800 : 0, legend: [[PURPLE, "RBF, σ = 3, C = 10"], [GREY, "linear, C = 0.1"]] }; }, read: function (n) { var i = GROW.n.indexOf(n); return n.toLocaleString("en-US") + " images: RBF <b>" + pc(GROW.rbf[i]) + "</b>, linear <b>" + pc(GROW.lin[i]) + "</b>."; } });
    S.push({ phase: "g", title: "The width for digits", text: "Images live in another space, with other distances. A $\\sigma$ that is good for the moons need not be good here, so there is no universal value. A first guess is the typical distance between two points of the data. It is often too wide, so test smaller values too, on images that were not used for training.",
      ctl: [{ label: "σ", vals: WIDE.s.map(function (s) { return [s, String(s)]; }), def: 3 }, { again: "▶ Draw" }], show: function (s) { return { view: "wide", s: s, anim: replay ? 1800 : 0, legend: [[GREY, "3,000 training images"], [AMBER, "1,000 other images"]] }; }, read: function (s) { var i = WIDE.s.indexOf(s); return "σ = " + s + ", C = 10: <b>" + pc(WIDE.tr[i], 2) + "</b> of the training images, <b>" + pc(WIDE.va[i]) + "</b> of the others. " + WIDE.sv[i].toLocaleString("en-US") + " images are support vectors."; } });
    S.push({ phase: "g", title: "In practice", text: "In scikit-learn the kernel is one argument. <b>Scale the inputs first</b>: the RBF kernel compares distances, and a feature measured in large units would drown all others. <code>gamma=\"scale\"</code> is a sensible start: one over the number of inputs times their variance. Then search $C$ and $\\gamma$ on a logarithmic grid.",
      html: '<pre class="sv-code">from sklearn.svm import SVC\nfrom sklearn.preprocessing import StandardScaler\nfrom sklearn.pipeline import make_pipeline\n\nsvm = make_pipeline(StandardScaler(),\n                    SVC(kernel="rbf", C=1, gamma="scale"))\nsvm.fit(X, y)\nrbf = svm[-1]\nprint(rbf.n_support_)        # support vectors per class\nprint(rbf.dual_coef_)        # alpha_i * y_i\nprint(rbf.intercept_)        # b</pre>', show: { view: "fit", d: "moons", o: { k: "rbf", s: 1 }, C: 1, map: true, legend: ONE.concat([SVL]) } });
    return S;
  }

  /* ---------- running a step ---------- */
  function sync(v) { pick[0] = v; $("#sv-ctl").querySelectorAll('[data-z="0"]').forEach(function (b) { b.classList.toggle("on", String(cur.ctl[0].vals[+b.getAttribute("data-k")][0]) === String(v)); }); }   // the buttons follow an animation that has ended
  function apply() {
    show = typeof cur.show === "function" ? cur.show.apply(null, pick) : cur.show; var h = "";
    (cur.ctl || []).forEach(function (c, z) { h += '<div class="sv-btns">' + (c.vals ? "<span>" + c.label + ":</span>" + c.vals.map(function (v, k) { return '<button type="button" data-z="' + z + '" data-k="' + k + '"' + (String(v[0]) === String(pick[z]) ? ' class="on"' : "") + ">" + v[1] + "</button>"; }).join("") : "") + (c.again ? '<button type="button" data-k="again">' + c.again + "</button>" : "") + "</div>"; });
    $("#sv-ctl").innerHTML = h; svg.style.cursor = show.drag ? "grab" : ""; svg.style.touchAction = show.drag ? "none" : "";
    var read = function () { $("#sv-out").innerHTML = cur.read ? minus(cur.read.apply(null, pick)) : ""; };
    clearTimeout(tm); if (!show.anim || quiet) { rev = 1; draw(); read(); return; } var t0 = Date.now(); (function tick() { rev = Math.min(1, (Date.now() - t0) / show.anim); draw(); read(); if (rev < 1) tm = setTimeout(tick, 40); else if (show.done) show.done(); })();
  }
  var quiet = false, stepper = null;
  function texCard() {
    if (!cur.texf) return; var card = $("#sv-card"); card.querySelectorAll(".st-dyn").forEach(function (e) { e.remove(); }); var a = card.querySelector(".st-sym, .st-html, .st-after"), T = cur.texf.apply(null, pick);
    if (!card.querySelector(".st-lbl")) { var l = document.createElement("div"); l.className = "st-lbl st-dyn"; l.textContent = "Formula"; card.insertBefore(l, a); }
    T.forEach(function (t) { var d = U.tex(t); d.classList.add("st-dyn"); card.insertBefore(d, a); }); U.fitTex(card);
  }
  $("#sv-ctl").addEventListener("click", function (ev) { var b = ev.target.closest("button"), k; if (!b) return; stepper.stop(); k = b.getAttribute("data-k"); replay = k === "again"; if (!replay) { var z = +b.getAttribute("data-z"); pick[z] = cur.ctl[z].vals[+k][0]; if (cur.on) cur.on(pick[z]); } texCard(); apply(); replay = false; });
  var replay = false, dragging = null;
  svg.addEventListener("pointerdown", function (ev) { if (!show.drag) return; ev.preventDefault(); stepper.stop(); clearTimeout(tm); dragging = [ev.clientX, ang]; try { svg.setPointerCapture(ev.pointerId); } catch (e) { /* synthetic event */ } dragTo(ev); });
  svg.addEventListener("pointermove", function (ev) { if (dragging) dragTo(ev); }); ["pointerup", "pointercancel"].forEach(function (n) { svg.addEventListener(n, function () { if (dragging && cur.texf) texCard(); dragging = null; }); });
  function dragTo(ev) {
    var r = svg.getBoundingClientRect(), k = 440 / r.width; if (show.drag === "turn") ang = dragging[1] + (ev.clientX - dragging[0]) * k * 0.6; else { var s = 336, u = Math.min(400 / 5.8, (s - 34) / 4.6); qp = [Math.max(-2.8, Math.min(2.8, ((ev.clientX - r.left) * k - 230) / u)), Math.max(-2.2, Math.min(2.2, (159 - (ev.clientY - r.top) * k) / u))].map(function (v) { return Math.round(10 * v) / 10 + 0; }); }
    quiet = true; apply(); quiet = false;
  }

  stepper = Stepper({
    bar: $("#sv-bar"), card: $("#sv-card"), phases: [{ key: "m", label: "1 · New features" }, { key: "d", label: "2 · Kernel trick" }, { key: "s", label: "3 · RBF kernel" }, { key: "t", label: "4 · Width and C" }, { key: "g", label: "5 · Digits" }], getSteps: getSteps, playMs: 7000, cardLabel: "Formula",
    onStep: function (i, s) { if (i !== idx || !cur) { pick = (s.ctl || []).map(function (c) { return c.vals ? c.def : null; }); ang = 30; qp = [2, 1]; } idx = i; cur = s; texCard(); apply(); },
  });

  /* ---------- "Bend your own border" ---------- */
  var play = $("#sv-play"), T = { d: "moons", X: [], Y: [], cls: 1, map: false, nw: false, R: null }, PA = null, grab = null;
  function opt() { var k = $("#sv-kern").value; return { o: k === "linear" ? { k: "lin" } : k === "poly" ? poly4(+$("#sv-deg").value) : { k: "rbf", s: T.sx || Math.pow(10, +$("#sv-s").value) }, C: T.Cx || Math.pow(10, +$("#sv-C").value), k: k }; }   // sx, Cx: exact values of a preset, until the slider moves
  function setData(d) { if (d === "circles") d = "ring"; if (!NAMES[d]) d = "moons"; T.d = d; $("#sv-data").value = d; var D = d === "empty" ? { X: [], Y: [] } : setOf(d); T.X = D.X.map(function (x) { return x.slice(); }); T.Y = D.Y.slice(); solveT(); }
  function solveT(fast) {
    wipe(play); PA = plane(play, R5, 390); var q = opt(), two = T.Y.indexOf(1) >= 0 && T.Y.indexOf(-1) >= 0, st = $("#sv-stat"); $("#sv-Cv").textContent = f(q.C, q.C < 1 ? 2 : 1); $("#sv-sv").textContent = q.o.s ? f(q.o.s, 2) : ""; $("#sv-srow").style.display = q.k === "rbf" ? "" : "none"; $("#sv-drow").style.display = q.k === "poly" ? "" : "none";
    if (!two) { points(play, PA, T.X, T.Y, {}); st.textContent = "Add at least one point of each class." + (T.X.length >= 150 ? " 150 points are the limit: tap a point to remove it." : ""); return; }
    var R = T.R = svmFit(T.X, T.Y, q.o, q.C, 1e-3, 150000); var flat = R.ww < 1e-6; if (!flat) field(play, PA, R.f, { map: T.map, n: fast ? 60 : 100 }); points(play, PA, T.X, T.Y, { alpha: R.a, C: q.C });
    var N = T.d !== "empty" ? newOf(T.d) : null; if (T.nw && N) N.X.forEach(function (x, i) { if (Math.floor(i / 2) % 4) return; el("circle", { cx: PA.X(x[0]), cy: PA.Y(x[1]), r: 2.4, fill: N.Y[i] > 0 ? BLUE : RED, opacity: 0.75 }, play); });
    st.innerHTML = T.X.length + " points: <b>" + pc(R.acc) + "</b> right, <b>" + R.nsv + "</b> support vectors (" + R.atC + " at the limit C)." + (N ? " New points from the same source: <b>" + pc(accOn(R, N)) + "</b> right (" + N.X.length.toLocaleString("en-US") + " points)." : "") + (T.nw && !N ? " There are no new points for your own drawing." : "") + (flat ? " The two classes are mixed so evenly that the score is the same everywhere: there is no border." : "") + (R.it >= 150000 ? " The solver stopped early; the solution is approximate." : "") + (T.X.length >= 150 ? " 150 points are the limit: tap a point to remove it." : "");
  }
  function playPt(ev) { var r = play.getBoundingClientRect(), k = 440 / r.width; return [(ev.clientX - r.left) * k, (ev.clientY - r.top) * k]; }
  function near(q, P, d) { for (var i = 0; i < P.length; i++) if (Math.hypot(PA.X(P[i][0]) - q[0], PA.Y(P[i][1]) - q[1]) < d) return i; return -1; }
  play.addEventListener("pointerdown", function (ev) { var q = playPt(ev), i; ev.preventDefault(); if ((i = near(q, T.X, 11)) >= 0) grab = { i: i, at: q, moved: false }; else { if (q[0] < PA.l || q[0] > PA.r || q[1] < PA.t || q[1] > PA.b || T.X.length >= 150) return; T.X.push([PA.iX(q[0]), PA.iY(q[1])]); T.Y.push(T.cls); solveT(); return; } try { play.setPointerCapture(ev.pointerId); } catch (e) { /* synthetic event */ } });
  play.addEventListener("pointermove", function (ev) { if (!grab) return; var q = playPt(ev); if (!grab.moved && Math.hypot(q[0] - grab.at[0], q[1] - grab.at[1]) < 5) return; grab.moved = true; T.X[grab.i] = [PA.iX(Math.max(PA.l + 3, Math.min(PA.r - 3, q[0]))), PA.iY(Math.max(PA.t + 3, Math.min(PA.b - 3, q[1])))]; solveT(true); });
  play.addEventListener("pointerup", function () { if (grab) { if (!grab.moved) { T.X.splice(grab.i, 1); T.Y.splice(grab.i, 1); } solveT(); } grab = null; }); play.addEventListener("pointercancel", function () { grab = null; });
  function setCls(c) { T.cls = c; $("#sv-cp").classList.toggle("on", c > 0); $("#sv-cm").classList.toggle("on", c < 0); }
  $("#sv-cp").addEventListener("click", function () { setCls(1); }); $("#sv-cm").addEventListener("click", function () { setCls(-1); }); $("#sv-data").addEventListener("change", function () { setData(this.value); }); $("#sv-again").addEventListener("click", function () { setData(T.d); });
  ["#sv-kern", "#sv-deg"].forEach(function (s) { $(s).addEventListener("change", function () { solveT(); }); }); ["#sv-C", "#sv-s"].forEach(function (s) { $(s).addEventListener("input", function () { T[s === "#sv-C" ? "Cx" : "sx"] = 0; solveT(); }); });
  function setMap(v) { T.map = v; $("#sv-map").classList.toggle("on", v); } $("#sv-map").addEventListener("click", function () { setMap(!T.map); solveT(); }); $("#sv-new").addEventListener("click", function () { T.nw = !T.nw; this.classList.toggle("on", T.nw); solveT(); });
  if (H0.lab !== "2") { if (H0.kernel) $("#sv-kern").value = H0.kernel; if (+H0.sigma >= 0.1 && +H0.sigma <= 5) { $("#sv-s").value = Math.log10(+H0.sigma); T.sx = +H0.sigma; } } if (+H0.C >= 0.01 && +H0.C <= 1000 && H0.lab !== "2") { $("#sv-C").value = Math.log10(+H0.C); T.Cx = +H0.C; } if (H0.degree) $("#sv-deg").value = H0.degree; if (H0.map) setMap(true); setData(H0.data || "moons");

  /* ---------- "Read digits by similarity" ---------- */
  function loadDigits() {
    var im = new Image(); im.onerror = function () { digErr = true; $("#sv-dstat").textContent = "The images could not be loaded."; };
    im.onload = function () {
      var c = document.createElement("canvas"); c.width = im.width; c.height = im.height; var x = c.getContext("2d", { willReadFrequently: true }); x.drawImage(im, 0, 0); var p = x.getImageData(0, 0, c.width, c.height).data, Y = window.SOFTMAX_DIGIT_LABELS.split("").map(Number), N = Y.length, X = new Float64Array(N * ND);
      for (var i = 0; i < N; i++) for (var j = 0; j < ND; j++) X[i * ND + j] = Math.round(p[4 * ((Math.floor(i / 100) * 14 + Math.floor(j / 14)) * im.width + (i % 100) * 14 + j % 14)] / 17) / 15;
      DIG = { X: X.slice(0, 4000 * ND), y: Y.slice(0, 4000), Xt: X.slice(4000 * ND), yt: Y.slice(4000) }; DIG.nn = norms(DIG.X); forget(); if (cur.phase === "g") { texCard(); apply(); }
    };
    im.src = "softmax-digits.png";
  }
  var LAB = { M: [], done: false, acc: null }, ltm = null, pad = $("#sv-draw"), pctx = pad.getContext("2d", { willReadFrequently: true }), padX = null, padY = -1, pen = null;
  function forget() { clearTimeout(ltm); LAB = { M: [], done: false, acc: null }; $("#sv-dsl").style.display = $("#sv-dk").value === "rbf" ? "" : "none"; drawLab(); }
  function train() { if (!DIG) return; forget(); var o = $("#sv-dk").value === "lin" ? { k: "lin" } : { k: "rbf", s: +$("#sv-ds").value }, C = +$("#sv-dC").value, n = +$("#sv-dn").value; (function tick() { var p = PAIRS[LAB.M.length]; LAB.M.push(pairK(DIG, p[0], p[1], o, C, n)); drawLab(); if (LAB.M.length < 45) ltm = setTimeout(tick, 20); else ltm = setTimeout(function () { LAB.done = true; for (var i = 0, ok = 0; i < 1000; i++) if (argmax(votes(LAB.M, DIG, DIG.Xt, i)) === DIG.yt[i]) ok++; LAB.acc = ok / 1000; drawLab(); }, 20); })(); }
  function drawLab() {
    if (!DIG) return; var s = $("#sv-dgrid"), M = LAB.M, u = {}, i; M.forEach(function (P) { P.S.forEach(function (q) { u[q[0]] = 1; }); });
    $("#sv-dstat").innerHTML = !M.length ? "Nothing learned yet. Press <b>▶ Train</b>." : "Machine <b>" + M.length + "</b> of 45. They keep <b>" + Object.keys(u).length.toLocaleString("en-US") + "</b> of " + (+$("#sv-dn").value).toLocaleString("en-US") + " images." + (LAB.acc != null ? " Right on 1,000 test images: <b>" + pc(LAB.acc) + "</b>." : LAB.done || M.length === 45 ? " Testing …" : "");
    wipe(s); for (i = 0; i < 10; i++) { mid(38 + 30 * i, 16, i, { "font-weight": 700, "font-size": 13 }, s); txt(16, 41 + 30 * i, i, { "font-weight": 700, "font-size": 13, "text-anchor": "end" }, s); } PAIRS.forEach(function (p, k) { var P = M[k], v = P ? P.S.length / P.I.length : 0, c = P ? redblue(-0.15 - 0.6 * v).map(Math.round) : [240, 242, 245]; el("rect", { x: 23 + 30 * p[1], y: 22 + 30 * p[0], width: 29, height: 29, rx: 3, fill: "rgb(" + c.join(",") + ")" }, s); if (P) mid(37.5 + 30 * p[1], 41 + 30 * p[0], P.S.length, { "font-size": 11, "class": "" }, s); }); drawAnswer();
  }
  function drawAnswer() {
    var o = $("#sv-dout"), s = $("#sv-dbars"), w = $("#sv-dwhy"), ok = padX && LAB.M.length === 45; wipe(s); wipe(w); s.style.display = w.style.display = ok ? "" : "none"; if (!padX) { o.textContent = "Draw one large digit with the mouse or a finger."; return; } if (!ok) { o.innerHTML = LAB.M.length ? "Training …" : "Nothing learned yet. Press <b>▶ Train</b>."; return; }
    var v = votes(LAB.M, DIG, padX, 0), k = argmax(v), n = v.map(Math.round), Ms = LAB.M.filter(function (P) { return P.p === k || P.q === k; }), L = loudest(Ms, padX, 0, Ms.map(function (P) { return P.p === k ? 1 : -1; })).slice(0, 6);
    o.innerHTML = "The answer is <b>" + k + "</b>" + (padY >= 0 ? (padY === k ? " (right)" : " (wrong: it is a " + padY + ")") : "") + ", with " + n[k] + " of 9 possible votes." + tied(v); scoreBars(s, n, k, padY, 14, 170, "votes"); txt(12, 14, "The training images that spoke loudest for " + k, { "font-weight": 700, "font-size": 13 }, w); L.forEach(function (q, i) { gridImg(w, imgOf(DIG.X, q.t), 12 + 71 * i, 24, 4.4, grey); mid(43 + 71 * i, 101, "labelled " + DIG.y[q.t], { "font-size": 11.5 }, w); });
  }
  function clearPad() { pctx.fillStyle = "#000"; pctx.fillRect(0, 0, 224, 224); padX = null; padY = -1; drawAnswer(); }
  function fromPad() { var d = pctx.getImageData(0, 0, 224, 224).data, p = new Float64Array(224 * 224); for (var i = 0; i < p.length; i++) p[i] = d[4 * i] / 255; padX = prep(p, 224).map(function (v) { return v / 15; }); }
  function showTest(i) { padY = DIG.yt[i]; padX = DIG.Xt.slice(i * ND, (i + 1) * ND); for (var j = 0; j < ND; j++) { var g = Math.round(255 * padX[j]); pctx.fillStyle = "rgb(" + g + "," + g + "," + g + ")"; pctx.fillRect((j % 14) * 16, Math.floor(j / 14) * 16, 16, 16); } drawAnswer(); }
  function padPt(ev) { var r = pad.getBoundingClientRect(); return [(ev.clientX - r.left) / r.width * 224, (ev.clientY - r.top) / r.height * 224]; }
  function ink(p) { pctx.strokeStyle = "#fff"; pctx.lineWidth = 18; pctx.lineCap = pctx.lineJoin = "round"; pctx.beginPath(); pctx.moveTo(pen[0], pen[1]); pctx.lineTo(p[0], p[1] + 0.01); pctx.stroke(); pen = p; fromPad(); drawAnswer(); }
  pad.addEventListener("pointerdown", function (ev) { ev.preventDefault(); if (padY >= 0) clearPad(); try { pad.setPointerCapture(ev.pointerId); } catch (e) { /* synthetic event */ } pen = padPt(ev); ink(pen); });
  pad.addEventListener("pointermove", function (ev) { if (pen) ink(padPt(ev)); }); ["pointerup", "pointercancel"].forEach(function (n) { pad.addEventListener(n, function () { pen = null; }); });

  $("#sv-learn").addEventListener("click", train); $("#sv-forget").addEventListener("click", forget); ["#sv-dk", "#sv-ds", "#sv-dC", "#sv-dn"].forEach(function (s) { $(s).addEventListener("change", function () { if (s === "#sv-dk") $("#sv-dC").value = this.value === "lin" ? "0.1" : "10"; forget(); }); }); $("#sv-clear").addEventListener("click", clearPad);
  $("#sv-rand").addEventListener("click", function () { if (DIG) showTest(Math.floor(Math.random() * 1000)); });
  $("#sv-wrong").addEventListener("click", function () { if (!DIG) return; if (LAB.M.length < 45) { $("#sv-dout").textContent = "Train the machines first."; return; } for (var s = Math.floor(Math.random() * 1000), i = 0; i < 1000; i++) { var t = (s + i) % 1000; if (argmax(votes(LAB.M, DIG, DIG.Xt, t)) !== DIG.yt[t]) { showTest(t); return; } } });
  if (H0.lab === "2") { if (H0.kernel === "linear") { $("#sv-dk").value = "lin"; $("#sv-dC").value = "0.1"; } if (H0.sigma) $("#sv-ds").value = H0.sigma; }
  clearPad(); loadDigits();
  window.KernelStepApi = { steps: getSteps, stepper: function () { return stepper; }, lab: function () { return { LAB: LAB, DIG: DIG, T: T }; }, fitOf: fitOf, tenFit: tenFit, fourNine: fourNine, foldOf: foldOf, smoPath: smoPath };
}
