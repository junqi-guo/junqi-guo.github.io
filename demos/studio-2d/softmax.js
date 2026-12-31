/* Softmax regression, step by step: scores -> exponentials -> probabilities, shift invariance and temperature,
 * cross-entropy, the softmax Jacobian and the gradient y_hat - y, gradient-descent training on 2-D points of three
 * classes, straight decision boundaries, curved ones from an extra feature, and ten handwritten digits trained in the
 * browser (softmax-digits.png: MNIST at 14 x 14, CC BY-SA 3.0) with a field to draw your own.
 * Self-written for the Hands-on AI Teaching Studio. Licence: MIT.
 * Every number is recomputed from the current scores and points; the softmax, the losses, the Jacobian, the gradients,
 * gradient-descent paths and the fitted weights are checked against NumPy, SciPy and scikit-learn.
 * URL hash: #step=N, #data=example|blobs|rings|empty, #sq=1 (extra feature r^2), #T=.. (temperature in the scores panel).
 */
/* What the signs of each step mean, by step title; stepper.js shows the line below the formulas. */
if (typeof window !== "undefined") window.StepperSymbols = {
  "Three classes, three scores": "$o_k$ is the score of class $k$, $\\mathbf w_k$ the list of its weights and $b_k$ its bias. $\\mathbf w_k^\\top\\mathbf x$ is a dot product, and $x_1$ and $x_2$ are the two coordinates of $\\mathbf x$.",
  "Labels are names, not numbers": "$\\|\\cdot\\|$ is the length, so $\\|A - C\\|$ is the distance between $A$ and $C$.",
  "Step 1 of the softmax: exponentiate": "$o_A$, $o_B$ and $o_C$ are the scores of the three classes.",
  "Step 2: divide by the sum — the softmax": "$o_k$ is the score and $\\hat y_k$ is the probability of class $k$, $\\hat{\\mathbf y}$ the list of all three, and $j$ runs over all classes.",
  "Only the differences matter": "$o_k$ is the score and $\\hat y_k$ the probability of class $k$, $c$ any number, and $j$ runs over all classes.",
  "Temperature: sharper or flatter": "$o_k$ is the score of class $k$, $\\hat y_k(T)$ its probability at temperature $T$, and $j$ runs over all classes.",
  "A score difference is a log-odds": "$\\hat y_j$ and $\\hat y_k$ are the probabilities of two classes, $\\sigma$ is the sigmoid, and $o_1$ and $o_0$ are the scores of the two classes.",
  "Big scores on a real computer": "$m$ is the largest score, $o_k$ the score and $\\hat y_k$ the probability of class $k$.",
  "Cross-entropy: −log of the right class": "$\\ell$ is the loss of one example, $\\log$ the natural logarithm, $\\hat y_k$ the probability of class $k$, and $y_k$ is entry $k$ of the label $\\mathbf y$.",
  "The loss straight from the scores": "$\\ell$ is the loss, $o_y$ the score of the true class, and $j$ runs over all classes.",
  "How the softmax responds: its Jacobian": "$\\hat y_k$ is the probability of class $k$, $o_j$ the score of class $j$, $J$ the Jacobian, and $\\delta_{kj}$ is 1 if $k = j$ and 0 if not.",
  "The chain rule: ∂ℓ/∂o = ŷ − y": "$\\ell$ is the loss, $o_j$ the score of class $j$, $y_k$ the label (1 for the true class, 0 for the others), $\\hat y_k$ the probability, and $\\delta_{kj}$ is 1 if $k = j$ and 0 if not.",
  "The gradient for the weights": "$\\ell$ is the loss of one point and $\\mathbf x$ the point. $\\mathbf W$ is the matrix with the weights $\\mathbf w_k$ as columns, and $\\mathbf b$ the list of the biases. $\\mathbf X$, $\\hat{\\mathbf Y}$ and $\\mathbf Y$ hold the inputs, the probabilities and the labels of all $n$ points, one row per point.",
  "Every prediction is a point in a triangle": "$\\arg\\max_k o_k$ is the class with the largest score, and the arrow $\\to$ means “comes closer and closer to”.",
  "All the points: how good is the guess?": "$L$ is the mean loss, $n$ the number of points, and $\\hat y_{i,\\,y_i}$ the probability of the true class $y_i$ of point $i$.",
  "The walls between the classes": "$b_k$ is the bias of class $k$ and $w_{1k}$ its weight for input 1; the first index is the input, the second the class. $j$ and $k$ are any two classes.",
  "Train until the gradient vanishes": "$\\mathbf W$ is the table of the weights, $\\mathbf b$ the list of the biases, and $L$ the mean loss.",
  "Straight walls between the classes": "$o_A$, $o_B$ and $o_C$ are the scores of the classes, and $x_1$ and $x_2$ the coordinates of a point.",
  "The softmax always answers": "$\\hat y_k$ is the probability of the digit $k$.",
  "Curved boundaries need new features": "$o_k$ is the score and $b_k$ the bias of class $k$, $w_{1k}$, $w_{2k}$ and $w_{3k}$ are the weights of class $k$, and $r$ is the distance from the middle $(3, 3)$.",
  "Ten classes: handwritten digits": "$L(\\mathbf 0)$ is the loss when all weights and biases are zero.",
  "Which pixels decided?": "$x_j$ is the ink in pixel $j$, $w_{jk}$ the weight of this pixel for class $k$, $o_k$ the score and $b_k$ the bias of the class.",
};
function SoftmaxDemo() {
  "use strict";
  var U = window.StepperUtil;
  var app = document.getElementById("app");

  /* ---------- data ---------- */
  function lcg(seed) { var s = seed >>> 0; return function () { s = (s * 1664525 + 1013904223) >>> 0; return s / 4294967296; }; }
  function gauss(r) { var u = Math.max(1e-12, r()), v = r(); return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v); }
  function r1(v) { return Math.round(v * 10) / 10; }
  var EXAMPLE = [[1, 1, 0], [2, 1, 0], [1, 2, 0], [4, 2, 0], [5, 1, 1], [4, 1, 1], [5, 2, 1], [2, 4, 1], [2, 5, 2], [3, 5, 2], [3, 4, 2], [2, 2, 2]];
  var PRESETS = {
    example: { label: "Twelve points (the running example)", make: function () { return EXAMPLE.map(function (p) { return p.slice(); }); } },
    blobs: { label: "45 points, three overlapping clouds", make: function () {
      var r = lcg(5), c = [[1.8, 1.6], [4.4, 1.8], [3, 4.3]], d = [];
      for (var i = 0; i < 45; i++) { var k = i % 3; d.push([r1(Math.min(5.9, Math.max(0.1, c[k][0] + 1.0 * gauss(r)))), r1(Math.min(5.9, Math.max(0.1, c[k][1] + 1.0 * gauss(r)))), k]); }
      return d; } },
    rings: { label: "Three rings around (3, 3)", make: function () {
      var r = lcg(7), R = [0.9, 1.7, 2.5], d = [];
      for (var i = 0; i < 60; i++) { var k = i % 3, a = 2 * Math.PI * r(), rr = R[k] + 0.3 * gauss(r); d.push([r1(3 + rr * Math.cos(a)), r1(3 + rr * Math.sin(a)), k]); }
      return d; } },
    empty: { label: "Empty: tap to add your own", make: function () { return []; } },
  };
  var hash = U.readHash();
  var dataKey = PRESETS[hash.data] ? hash.data : "example";
  var data = PRESETS[dataKey].make();
  var useSq = hash.sq === "1";
  var K = 3, NAMES = ["A", "B", "C"];
  // the first guess: o_A = 4.5 - x1 - x2, o_B = x1 - x2, o_C = x2 - 1
  var GUESS = { W: [[-1, 1, 0], [-1, -1, 1]], b: [4.5, 0, -1] };
  function guessFor(sq) { return sq ? { W: GUESS.W.concat([[0, 0, 0]]), b: GUESS.b } : GUESS; }   // r^2 gets weight 0
  var XSTAR = [2, 1], YSTAR = 0;            // the point followed by hand: x = (2, 1), class A
  var undo = [];

  /* ---------- the maths ---------- */
  function phi(p, sq) { return sq ? [p[0], p[1], (p[0] - 3) * (p[0] - 3) + (p[1] - 3) * (p[1] - 3)] : [p[0], p[1]]; }
  function softmax(o, T) {
    var t = T || 1, m = -Infinity, i, e = [], s = 0;
    for (i = 0; i < o.length; i++) m = Math.max(m, o[i] / t);
    for (i = 0; i < o.length; i++) { e.push(Math.exp(o[i] / t - m)); s += e[i]; }
    return e.map(function (v) { return v / s; });
  }
  function logsumexp(o) { var m = Math.max.apply(null, o), s = 0; o.forEach(function (v) { s += Math.exp(v - m); }); return m + Math.log(s); }
  function scores(M, f) { var o = M.b.slice(); for (var j = 0; j < f.length; j++) for (var k = 0; k < K; k++) o[k] += f[j] * M.W[j][k]; return o; }
  function zeroModel(d) { var W = []; for (var j = 0; j < d; j++) W.push([0, 0, 0]); return { W: W, b: [0, 0, 0] }; }
  function loss(d, M, sq) {            // mean cross-entropy, -log softmax(o)[y] = logsumexp(o) - o_y
    if (!d.length) return 0;
    var s = 0; d.forEach(function (p) { var o = scores(M, phi(p, sq)); s += logsumexp(o) - o[p[2]]; });
    return s / d.length;
  }
  function grad(d, M, sq) {            // dL/dW = X^T (Y_hat - Y) / n, dL/db = mean (y_hat - y)
    var G = zeroModel(M.W.length), n = d.length || 1;
    d.forEach(function (p) {
      var f = phi(p, sq), q = softmax(scores(M, f));
      for (var k = 0; k < K; k++) { var e = q[k] - (p[2] === k ? 1 : 0); G.b[k] += e / n; for (var j = 0; j < f.length; j++) G.W[j][k] += e * f[j] / n; }
    });
    return G;
  }
  function gnorm(G) { var s = 0; G.W.forEach(function (r) { r.forEach(function (v) { s += v * v; }); }); G.b.forEach(function (v) { s += v * v; }); return Math.sqrt(s); }
  function accuracy(d, M, sq) {
    if (!d.length) return 0;
    var c = 0; d.forEach(function (p) { var o = scores(M, phi(p, sq)), a = 0; for (var k = 1; k < K; k++) if (o[k] > o[a]) a = k; if (a === p[2]) c++; });
    return c / d.length;
  }
  function solve(A, g) {               // Gaussian elimination with partial pivoting
    var n = g.length, M = A.map(function (r, i) { return r.concat([g[i]]); }), i, j, k;
    for (i = 0; i < n; i++) {
      var piv = i; for (k = i + 1; k < n; k++) if (Math.abs(M[k][i]) > Math.abs(M[piv][i])) piv = k;
      var t = M[i]; M[i] = M[piv]; M[piv] = t;
      if (Math.abs(M[i][i]) < 1e-300) return null;
      for (k = i + 1; k < n; k++) { var c = M[k][i] / M[i][i]; for (j = i; j <= n; j++) M[k][j] -= c * M[i][j]; }
    }
    var x = new Array(n);
    for (i = n - 1; i >= 0; i--) { var s = M[i][n]; for (j = i + 1; j < n; j++) s -= M[i][j] * x[j]; x[i] = s / M[i][i]; }
    return x;
  }
  // Newton's method for the maximum-likelihood fit (class C as reference, then centred so that the weights of the
  // three classes add up to zero, the solution gradient descent from zero reaches); flags data with no finite best fit
  function fit(d, sq) {
    if (d.length < 2) return null;
    var seen = [0, 0, 0]; d.forEach(function (p) { seen[p[2]] = 1; }); if (seen[0] + seen[1] + seen[2] < 2) return null;
    var D = phi(d[0], sq).length + 1, P = (K - 1) * D, th = new Array(P).fill(0), n = d.length, it, conv = false, drift = false;
    function model(t) { var M = zeroModel(D - 1); for (var k = 0; k < K - 1; k++) { for (var j = 0; j < D - 1; j++) M.W[j][k] = t[k * D + j]; M.b[k] = t[k * D + D - 1]; } return M; }
    for (it = 0; it < 100; it++) {
      var M = model(th), g = new Array(P).fill(0), H = [], a, c;
      for (a = 0; a < P; a++) H.push(new Array(P).fill(0));
      d.forEach(function (p) {
        var x = phi(p, sq).concat([1]), q = softmax(scores(M, x.slice(0, D - 1)));
        for (var k = 0; k < K - 1; k++) {
          var e = q[k] - (p[2] === k ? 1 : 0);
          for (var j = 0; j < D; j++) {
            g[k * D + j] += e * x[j] / n;
            for (var l = 0; l < K - 1; l++) { var w = q[k] * ((k === l ? 1 : 0) - q[l]) / n; for (var m = 0; m < D; m++) H[k * D + j][l * D + m] += w * x[j] * x[m]; }
          }
        }
      });
      var gn = Math.sqrt(g.reduce(function (s, v) { return s + v * v; }, 0));
      for (a = 0; a < P; a++) H[a][a] += 1e-12;
      var step = solve(H, g);
      // at a finite minimum the Newton step fades away with the gradient; if it does not, some weights can grow for ever
      if (gn < 1e-10) { conv = true; drift = !!step && Math.max.apply(null, step.map(Math.abs)) > 0.05; break; }
      if (!step) break;
      var L0 = loss(d, M, sq), s = 1, tn;
      while (s > 1e-6) { tn = th.map(function (v, i) { return v - s * step[i]; }); if (loss(d, model(tn), sq) <= L0 + 1e-15) break; s /= 2; }
      th = tn;
      if (Math.max.apply(null, th.map(Math.abs)) > 1000) break;
    }
    var Mf = model(th);
    for (var j = 0; j < D - 1; j++) { c = (Mf.W[j][0] + Mf.W[j][1] + Mf.W[j][2]) / 3; for (var k = 0; k < K; k++) Mf.W[j][k] -= c; }
    c = (Mf.b[0] + Mf.b[1] + Mf.b[2]) / 3; for (var k2 = 0; k2 < K; k2++) Mf.b[k2] -= c;
    // No finite best fit exists when some model classifies every point correctly (the classes are separable):
    // larger weights then always lower the loss, and the gradient fades only because every probability nears 0 or 1.
    var acc = accuracy(d, Mf, sq);
    return { M: Mf, L: loss(d, Mf, sq), acc: acc, sep: !conv || drift || acc === 1, iters: it };
  }
  var TOL = 1e-4, MAXSTEPS = 20000;
  function run(d, sq, eta, n, rec) {        // gradient descent from all-zero weights; loss and gradient in one pass per step
    var D = phi([0, 0], sq).length, nd = d.length || 1, Fm = d.map(function (p) { return phi(p, sq); }), ys = d.map(function (p) { return p[2]; });
    var M = zeroModel(D), path = [], status = "running", lim = n === "conv" ? MAXSTEPS : n, G0 = null, j, k;
    var GW = [], gb = [0, 0, 0]; for (j = 0; j < D; j++) GW.push([0, 0, 0]);
    for (var t = 0; ; t++) {
      for (j = 0; j < D; j++) GW[j][0] = GW[j][1] = GW[j][2] = 0;
      gb[0] = gb[1] = gb[2] = 0;
      var L = 0;
      for (var i = 0; i < d.length; i++) {
        var f = Fm[i], o0 = M.b[0], o1 = M.b[1], o2 = M.b[2];
        for (j = 0; j < D; j++) { o0 += f[j] * M.W[j][0]; o1 += f[j] * M.W[j][1]; o2 += f[j] * M.W[j][2]; }
        var m = Math.max(o0, o1, o2), e0 = Math.exp(o0 - m), e1 = Math.exp(o1 - m), e2 = Math.exp(o2 - m), S = e0 + e1 + e2, y = ys[i];
        L += m + Math.log(S) - (y === 0 ? o0 : y === 1 ? o1 : o2);
        var r0 = (e0 / S - (y === 0 ? 1 : 0)) / nd, r1 = (e1 / S - (y === 1 ? 1 : 0)) / nd, r2 = (e2 / S - (y === 2 ? 1 : 0)) / nd;
        gb[0] += r0; gb[1] += r1; gb[2] += r2;
        for (j = 0; j < D; j++) { GW[j][0] += r0 * f[j]; GW[j][1] += r1 * f[j]; GW[j][2] += r2 * f[j]; }
      }
      L /= nd;
      var gn = 0; for (j = 0; j < D; j++) for (k = 0; k < K; k++) gn += GW[j][k] * GW[j][k]; gn = Math.sqrt(gn + gb[0] * gb[0] + gb[1] * gb[1] + gb[2] * gb[2]);
      if (t === 0) G0 = { W: GW.map(function (r) { return r.slice(); }), b: gb.slice() };
      path.push({ t: t, L: L, gn: gn });
      if (rec) rec(t, M, L);
      if (!isFinite(L) || L > 1e6) { status = "diverged"; break; }
      if (gn < TOL) { status = "converged"; break; }
      if (t >= lim) { status = t >= MAXSTEPS ? "max" : "running"; break; }
      for (j = 0; j < D; j++) for (k = 0; k < K; k++) M.W[j][k] -= eta * GW[j][k];
      for (k = 0; k < K; k++) M.b[k] -= eta * gb[k];
    }
    return { M: M, path: path, status: status, G0: G0 };
  }
  function jacobian(q) { var J = []; for (var k = 0; k < K; k++) { J.push([]); for (var j = 0; j < K; j++) J[k].push(q[k] * ((k === j ? 1 : 0) - q[j])); } return J; }

  /* ---------- ten digits: images as 196 numbers from 0 to 1 ---------- */
  var ND = 196, KD = 10;
  function digitModel() { return { W: new Float64Array(ND * KD), b: new Float64Array(KD), t: 0, rnd: lcg(1), idx: null }; }
  function digitScores(M, X, i) {       // scores of image i in the flat array X
    var o = Array.from(M.b), base = i * ND;
    for (var j = 0; j < ND; j++) { var v = X[base + j]; if (v) for (var k = 0; k < KD; k++) o[k] += v * M.W[j * KD + k]; }
    return o;
  }
  function digitStep(M, X, y, eta, B) {  // one mini-batch step; the images are shuffled again at the start of every epoch
    var n = y.length, per = Math.floor(n / B), s = M.t % per, i, j, k;
    if (!M.idx) { M.idx = []; for (i = 0; i < n; i++) M.idx.push(i); }
    if (s === 0) for (i = n - 1; i > 0; i--) { j = Math.floor(M.rnd() * (i + 1)); k = M.idx[i]; M.idx[i] = M.idx[j]; M.idx[j] = k; }
    var G = new Float64Array(ND * KD), g = new Float64Array(KD);
    for (var a = 0; a < B; a++) {
      var ii = M.idx[s * B + a], q = softmax(digitScores(M, X, ii)); q[y[ii]] -= 1;
      for (k = 0; k < KD; k++) { q[k] /= B; g[k] += q[k]; }
      for (j = 0; j < ND; j++) { var v = X[ii * ND + j]; if (v) for (k = 0; k < KD; k++) G[j * KD + k] += v * q[k]; }
    }
    for (j = 0; j < ND * KD; j++) M.W[j] -= eta * G[j];
    for (k = 0; k < KD; k++) M.b[k] -= eta * g[k];
    M.t++;
  }
  function digitEval(M, X, y) {
    var L = 0, ok = 0; for (var i = 0; i < y.length; i++) { var o = digitScores(M, X, i), a = 0; for (var k = 1; k < KD; k++) if (o[k] > o[a]) a = k; L += logsumexp(o) - o[y[i]]; if (a === y[i]) ok++; }
    return { L: L / y.length, acc: ok / y.length, ok: ok };
  }
  // a drawing (N x N numbers from 0 to 1) treated like the MNIST digits: longer side 20 of 28 pixels, centre of mass at 14.5 (measured on MNIST), then 14 x 14
  function prep(px, N) {
    var x0 = N, x1 = -1, y0 = N, y1 = -1, m = 0, cx = 0, cy = 0, x, y;
    for (y = 0; y < N; y++) for (x = 0; x < N; x++) { var v = px[y * N + x]; if (v > 0.2) { x0 = Math.min(x0, x); x1 = Math.max(x1, x); y0 = Math.min(y0, y); y1 = Math.max(y1, y); } m += v; cx += v * (x + 0.5); cy += v * (y + 0.5); }
    var out = new Float64Array(ND); if (x1 < 0) return out;
    var s = Math.max(x1 - x0 + 1, y1 - y0 + 1) / 20, S = 8; cx /= m; cy /= m;   // s: drawing pixels per MNIST pixel
    for (y = 0; y < 14; y++) for (x = 0; x < 14; x++) {
      var sum = 0; for (var a = 0; a < S; a++) for (var b = 0; b < S; b++) { var u = Math.floor(cx + (2 * (x + (a + 0.5) / S) - 14.5) * s), w = Math.floor(cy + (2 * (y + (b + 0.5) / S) - 14.5) * s); if (u >= 0 && u < N && w >= 0 && w < N) sum += px[w * N + u]; }
      out[y * 14 + x] = sum / (S * S);
    }
    return out;
  }

  /* ---------- formatting ---------- */
  function f(v, k) {
    if (!isFinite(v)) return "–";
    if (Math.abs(v) < 5e-13) return "0";
    var s = v.toFixed(k == null ? 4 : k);
    if (s.indexOf(".") >= 0) s = s.replace(/0+$/, "").replace(/\.$/, "");
    if (s === "-0") s = "0";
    return s;
  }
  function rel(v, k) {   // "= 0.5" if the printed digits are the exact value, "≈ 0.333" if they are rounded; v is a number, a list or a table
    var flat = [].concat.apply([], [].concat(v)), ok = flat.every(function (x) { return Math.abs(x - parseFloat(f(x, k))) < 1e-9 * Math.max(1, Math.abs(x)); });
    return (ok ? "= " : "≈ ") + (!Array.isArray(v) ? f(v, k) : "(" + v.map(function (x) { return f(x, k); }).join(", ") + ")");
  }
  function teq(v, k) { return (rel(v, k)[0] === "=" ? "= " : "\\approx ") + (!Array.isArray(v) ? f(v, k) : Array.isArray(v[0]) ? pmat(v, k) : vec(v, k)); }   // the same for formulas
  function minus(s) { return String(s).replace(/(^|[\s(>])-(?=\d)/g, "$1−"); }   // a real minus sign in texts, tables and labels
  function list(a) { return a.length < 2 ? a.join("") : a.slice(0, -1).join(", ") + " and " + a[a.length - 1]; }
  function steps(n) { return n.toLocaleString("en") + (n === 1 ? " step" : " steps"); }
  function jumps(P) { if (P.length > 1000 && P[P.length - 1].gn > 0.01) return true; for (var k = Math.max(1000, P.length - 50); k < P.length; k++) if (P[k].L > P[k - 1].L + 1e-7) return true; return false; }   // still jumping at the end of a long run
  function sciH(v) { return v.toExponential(1).replace(/e-(\d+)/, " × 10<sup>−$1</sup>"); }   // very small numbers
  function fp(v, k) { var s = f(v, k); return v < 0 && s !== "0" ? "(" + s + ")" : s; }
  function vec(a, k) { return "(" + a.map(function (v) { return f(v, k); }).join(",\\ ") + ")"; }
  function pmat(rows, k) { return "\\begin{pmatrix} " + rows.map(function (r) { return r.map(function (v) { return f(v, k); }).join(" & "); }).join(" \\\\ ") + " \\end{pmatrix}"; }
  function lin(w1, w2, b0) {   // "w1 x1 + w2 x2 + b" in TeX
    var s = "", parts = [[w1, "x_1"], [w2, "x_2"]];
    parts.forEach(function (q) { if (Math.abs(q[0]) < 5e-4) return; var a = Math.abs(q[0]), c = Math.abs(a - 1) < 1e-12 ? "" : f(a, 3); s += (s ? (q[0] < 0 ? " - " : " + ") : (q[0] < 0 ? "-" : "")) + c + q[1]; });
    if (Math.abs(b0) >= 5e-4 || !s) s += s ? (b0 < 0 ? " - " : " + ") + f(Math.abs(b0), 3) : f(b0, 3);
    return s;
  }

  /* ---------- layout ---------- */
  var COL = ["#b42318", "#1d4ed8", "#16a34a"], LIGHT = [[244, 200, 196], [196, 212, 246], [196, 232, 204]];
  var INK = "#1f2933", MUTED = "#7b8794", GRID = "#e4e7eb", PURPLE = "#7c3aed", AMBER = "#d97706";
  app.innerHTML =
    '<div id="sm-bar"></div>' +
    '<div class="sm-main">' +
    '  <div class="sm-plotbox"><svg id="sm-plot" viewBox="0 0 420 410" role="img" aria-label="Points of three classes with the model\'s decision regions, or the scores, exponentials and probabilities of one point"></svg>' +
    '    <div class="st-legend" id="sm-legend"></div>' +
    '    <svg id="sm-side" viewBox="0 0 420 190" role="img" aria-label="Loss and number of correct points during training"></svg>' +
    '    <div class="sm-btns" id="sm-ctl"></div><div class="sm-out" id="sm-out"></div></div>' +
    '  <div class="sm-exp"><div id="sm-card"></div></div>' +
    '</div>' +
    '<div class="st-sec" id="sm-scores"><h2>Drag the scores</h2>' +
    '  <p>Set three scores and see what the softmax makes of them. Steps 3–14 use these scores, so the numbers there follow your choice. The temperature T changes this panel and the button that step 8 starts with.</p>' +
    '  <div class="st-cols"><div>' +
    '    <div class="s2d-row s2d-ctrl"><span class="s2d-label" style="color:' + COL[0] + '">Score o<sub>A</sub></span><input type="range" id="sm-o0" min="-5" max="5" step="0.1"><span class="s2d-val" id="sm-o0v"></span></div>' +
    '    <div class="s2d-row s2d-ctrl"><span class="s2d-label" style="color:' + COL[1] + '">Score o<sub>B</sub></span><input type="range" id="sm-o1" min="-5" max="5" step="0.1"><span class="s2d-val" id="sm-o1v"></span></div>' +
    '    <div class="s2d-row s2d-ctrl"><span class="s2d-label" style="color:' + COL[2] + '">Score o<sub>C</sub></span><input type="range" id="sm-o2" min="-5" max="5" step="0.1"><span class="s2d-val" id="sm-o2v"></span></div>' +
    '    <div class="s2d-row s2d-ctrl"><span class="s2d-label">Temperature T</span><input type="range" id="sm-T" min="0" max="100" step="1"><span class="s2d-val" id="sm-Tv"></span></div>' +
    '    <div class="s2d-row"><span class="s2d-label">True class</span><select id="sm-y"><option value="0">A</option><option value="1">B</option><option value="2">C</option></select>' +
    '      <button type="button" id="sm-add1">Add 1 to every score</button><button type="button" id="sm-sreset">Back to the example</button></div>' +
    '  </div><div>' +
    '    <svg id="sm-sbars" viewBox="0 0 340 170" class="sm-small" aria-label="Probabilities and the gradient for the chosen scores"></svg>' +
    '    <div class="s2d-stats" id="sm-sstat"></div>' +
    '  </div></div></div>' +
    '<div class="st-sec" id="sm-play"><h2>Train it yourself</h2>' +
    '  <p>Gradient descent from all-zero weights. The coloured regions show the class the current model predicts; pale where it is unsure. Tap the picture to add points of your own.</p>' +
    '  <div class="st-cols"><div>' +
    '    <div class="s2d-row s2d-ctrl"><span class="s2d-label">Learning rate η</span><input type="range" id="sm-eta" min="0" max="100" step="1"><span class="s2d-val" id="sm-etav"></span></div>' +
    '    <div class="s2d-row"><button type="button" id="sm-conv">▶ Train until it stops</button><button type="button" id="sm-step">One step</button><button type="button" id="sm-100">100 steps</button><button type="button" id="sm-best">Show the best fit</button><button type="button" id="sm-zero">Back to zero</button></div>' +
    '    <div class="s2d-row"><label><input type="checkbox" id="sm-sq"> Add the feature r² = (x₁ − 3)² + (x₂ − 3)²</label></div>' +
    '    <div class="s2d-stats" id="sm-tstat"></div>' +
    '  </div><div>' +
    '    <svg id="sm-mine" viewBox="0 0 420 410" class="sm-small sm-tap" role="img" aria-label="Your points and the regions of your model; tap to add a point"></svg>' +
    '    <svg id="sm-curve" viewBox="0 0 340 150" class="sm-small" aria-label="Training loss against step"></svg>' +
    '  </div></div></div>' +
    '<div class="st-sec"><h2>Your own data</h2>' +
    '  <div class="s2d-row"><span class="s2d-label">Data</span><select id="sm-data"></select></div>' +
    '  <div class="s2d-row"><label><input type="checkbox" id="sm-add" checked> Tap the picture under <b>Train it yourself</b> to add a point of class</label> <select id="sm-cls"><option value="0">A</option><option value="1">B</option><option value="2">C</option></select>' +
    '    <button type="button" id="sm-undo">Undo</button><button type="button" id="sm-reset">Reset data</button></div>' +
    '  <div class="st-hint">The numbers in steps 15–19 are recomputed when the points change.</div>' +
    '</div>' +
    '<div class="st-sec" id="sm-digits"><h2>Train on handwritten digits, then draw your own</h2>' +
    '  <p>The same model with ten classes and 196 inputs: 4,000 small images of digits for training, 1,000 others for testing. Everything runs in your browser. Each small picture shows the weights of one class: <b style="color:#b42318">red</b> pixels speak for the class, <b style="color:#1d4ed8">blue</b> ones against it.</p>' +
    '  <div class="st-cols"><div>' +
    '    <canvas id="sm-tpl" width="350" height="164" class="sm-cv" aria-label="The weights of the ten classes as pictures"></canvas>' +
    '    <div class="s2d-row"><label>Learning rate η <select id="sm-deta"><option>0.02</option><option>0.1</option><option selected>0.5</option><option>3</option></select></label></div>' +
    '    <div class="s2d-row"><button type="button" id="sm-dtrain">▶ Train 20 epochs</button><button type="button" id="sm-dstep">One step</button><button type="button" id="sm-dzero">Back to zero</button></div>' +
    '    <div class="s2d-stats" id="sm-dstat"></div>' +
    '    <svg id="sm-dcurve" viewBox="0 0 340 150" class="sm-small" aria-label="Training and test loss against step"></svg>' +
    '  </div><div>' +
    '    <canvas id="sm-draw" width="224" height="224" class="sm-draw" aria-label="Draw a digit here"></canvas>' +
    '    <div class="s2d-row"><button type="button" id="sm-clear">Clear</button><button type="button" id="sm-rand">Show a test image</button><button type="button" id="sm-wrong">Show a mistake</button></div>' +
    '    <div class="sm-out" id="sm-dout"></div>' +
    '    <svg id="sm-dbars" viewBox="0 0 340 150" class="sm-small" aria-label="Probability of each digit"></svg>' +
    '    <canvas id="sm-what" width="340" height="132" class="sm-cv" aria-label="What the model sees, the weights of the winner and their product"></canvas>' +
    '  </div></div></div>';
  var svg = app.querySelector("#sm-plot"), card = app.querySelector("#sm-card"), sel = app.querySelector("#sm-data");
  Object.keys(PRESETS).forEach(function (k) { var o = document.createElement("option"); o.value = k; o.textContent = PRESETS[k].label; sel.appendChild(o); });
  sel.value = dataKey; app.querySelector("#sm-sq").checked = useSq;
  var NS = "http://www.w3.org/2000/svg";
  function el(tag, at, parent) { var e = document.createElementNS(NS, tag); for (var k in at) e.setAttribute(k, at[k]); (parent || svg).appendChild(e); return e; }
  function txt(x, y, s, at, parent) { var t = el("text", Object.assign({ x: x, y: y }, at || {}), parent); t.textContent = minus(s); return t; }

  /* ---------- state of the scores panel ---------- */
  var SC0 = scores(GUESS, XSTAR);                // (1.5, 1, 0)
  var sc = SC0.slice(), yT = YSTAR;
  var Temp = isFinite(parseFloat(hash.T)) ? Math.min(10, Math.max(0.1, parseFloat(hash.T))) : 1;

  /* ---------- view ---------- */
  var PW = 420, PH = 410, ML = 44, MR = 12, MT = 12, MB = 38, D0 = 0, D1 = 6;
  function X(x) { return ML + (x - D0) / (D1 - D0) * (PW - ML - MR); }
  function Y(y) { return PH - MB - (y - D0) / (D1 - D0) * (PH - MT - MB); }
  function invX(px) { return D0 + (px - ML) / (PW - ML - MR) * (D1 - D0); }
  function invY(py) { return D0 + (PH - MB - py) / (PH - MT - MB) * (D1 - D0); }

  /* ---------- the steps ---------- */
  var F = null, show = {};
  function tbl(cols, rows, sumRow) {
    var n = rows.length, sh = rows, cut = false;
    if (n > 12) { sh = rows.slice(0, 8); cut = true; }
    var h = '<div class="st-wrap"><table class="st-tbl"><tr>' + cols.map(function (c) { return "<th>" + c + "</th>"; }).join("") + "</tr>";
    sh.forEach(function (r) { h += "<tr>" + r.map(function (c) { return "<td>" + minus(c) + "</td>"; }).join("") + "</tr>"; });
    if (cut) h += "<tr>" + cols.map(function () { return "<td>⋮</td>"; }).join("") + "</tr>";
    if (sumRow) h += '<tr class="sum">' + sumRow.map(function (c) { return "<td>" + c + "</td>"; }).join("") + "</tr>";
    return h + "</table></div>" + (cut ? '<div class="st-hint">Showing 8 of ' + n + " rows.</div>" : "");
  }
  function span(v, k) { return '<span class="' + (v > 1e-12 ? "st-pos" : v < -1e-12 ? "st-neg" : "") + '">' + f(v, k) + "</span>"; }
  function cname(k) { return '<b style="color:' + COL[k] + '">' + NAMES[k] + "</b>"; }
  function argmax(a) { var m = 0; for (var k = 1; k < a.length; k++) if (a[k] > a[m]) m = k; return m; }

  var trainCache = {};          // the step texts' training runs, per data set: dragging a score must not retrain
  function trainedFor() {
    var key = JSON.stringify(data) + useSq;
    if (!trainCache[key]) {
      var R1 = run(data, useSq, 0.5, 1), Rc = run(data, useSq, 0.5, "conv"), etaC = 0.5;
      if (Rc.status !== "converged") { var Rs = run(data, useSq, 0.1, "conv"); if (Rs.status === "converged" || Rs.path[Rs.path.length - 1].L < Rc.path[Rc.path.length - 1].L) { Rc = Rs; etaC = 0.1; } }
      var R3 = F && F.sep ? run(data, useSq, etaC, 3000) : null;
      if (Object.keys(trainCache).length > 20) trainCache = {};
      var T0 = Rc.path.length - 1, want = {}, FR = [], q = 0; for (q = 0; q <= 60; q++) want[Math.round(Math.exp(q / 60 * Math.log(T0 + 1)) - 1)] = 1;
      run(data, useSq, etaC, T0, function (t, M, L) { if (want[t]) FR.push({ t: t, L: L, M: { W: M.W.map(function (r) { return r.slice(); }), b: M.b.slice() }, ok: Math.round(accuracy(data, M, useSq) * data.length) }); });
      trainCache[key] = { R1: R1, Rc: Rc, etaC: etaC, R3: R3, F: F, FR: FR };
    }
    return trainCache[key];
  }
  var fitCache = {};
  function getSteps() {
    var fk = JSON.stringify(data) + useSq;
    if (!(fk in fitCache)) { if (Object.keys(fitCache).length > 20) fitCache = {}; fitCache[fk] = fit(data, useSq); }
    F = fitCache[fk];
    var st = [], o = sc, ex = o.map(Math.exp), S = ex.reduce(function (a, v) { return a + v; }, 0), q = softmax(o), pred = argmax(q);
    var yv = [0, 0, 0]; yv[yT] = 1;
    var tiny = Math.min.apply(null, q) < 5e-5 ? " (With these scores some numbers are printed as 0. They are not exactly 0, only too small for four decimals.)" : "";
    var e = q.map(function (v, k) { return v - yv[k]; }), J = jacobian(q), ell = -Math.log(q[yT]);
    var tDef = [0.1, 0.5, 1, 2, 10].reduce(function (a, v) { return Math.abs(Math.log(v / Temp)) < Math.abs(Math.log(a / Temp)) ? v : a; }, 1);
    var fromGuess = o.every(function (v, k) { return Math.abs(v - SC0[k]) < 1e-9; });
    var oTex = "o = " + vec(o, 3), mo = Math.max.apply(null, o), tops = [0, 1, 2].filter(function (k) { return o[k] > mo - 1e-9; });   // more than one class: a tie
    var sumEx = teq(ex)[0] === "=";
    var isEx = !useSq && JSON.stringify(data) === JSON.stringify(EXAMPLE);

    st.push({ phase: "s", title: "Three classes, three scores",
      text: "The picture shows " + (isEx ? "twelve points" : data.length ? data.length + (data.length === 1 ? " point" : " points") : "no points yet") + "; the three classes are " + cname(0) + ", " + cname(1) + " and " + cname(2) + ". Softmax regression gives every class its own straight-line <b>score</b>, $o_k = \\mathbf w_k^\\top \\mathbf x + b_k$. Our first guess: $o_A = 4.5 - x_1 - x_2$ (high at the lower left), $o_B = x_1 - x_2$ (high at the lower right) and $o_C = x_2 - 1$ (high at the top). " +
        (fromGuess ? "Follow the point $\\mathbf x = (2, 1)$ of class A (ringed): its scores are $1.5$, $1$ and $0$." : "You have changed the scores in <i>Drag the scores</i>; the next steps use $" + oTex + "$ with true class " + NAMES[yT] + "."),
      tex: ["\\begin{aligned} o_A &= 4.5 - 2 - 1 = 1.5 \\\\ o_B &= 2 - 1 = 1 \\\\ o_C &= 1 - 1 = 0 \\end{aligned}"],
      show: { view: "points", model: "guess", star: true } });
    st.push({ phase: "s", title: "Labels are names, not numbers",
      text: "Why not code the classes as 1, 2 and 3 and fit one line as in 03-01? Because then C would be “twice as far” from A as B is, and a prediction of 2 could mean “B” or “half A, half C”. Give every class its own coordinate instead. In these <b>one-hot</b> vectors all classes are equally far apart, and each vector is already a list of probabilities: 100% for the true class.",
      tex: ["\\begin{aligned} A &= (1, 0, 0) \\\\ B &= (0, 1, 0) \\\\ C &= (0, 0, 1) \\end{aligned}", "\\|A - C\\| = \\sqrt{1 + 1} = \\sqrt 2"],
      ctl: { label: "code the classes as", vals: [["num", "1, 2, 3"], ["hot", "one-hot vectors"]], def: "hot" },
      show: function (v) { return { view: "onehot", hot: v === "hot" }; },
      read: function (v) { return v === "hot" ? "Every pair of classes has the distance √2 = <b>1.414</b>." : "A to B: distance 1. A to C: distance <b>2</b>, squared error 4 times as large. Nothing in the data says so."; } });
    st.push({ phase: "s", title: "Step 1 of the softmax: exponentiate",
      text: "Scores can be any real numbers, even negative, but probabilities must be positive. The exponential $e^{o}$ makes every score positive and keeps their order: the largest score stays the largest. Each extra point of score multiplies $e^{o}$ by $e \\approx 2.718$.",
      tex: ["e^{o_A} = e^{" + f(o[0], 3) + "} " + teq(ex[0]) + ", \\quad e^{o_B} = e^{" + f(o[1], 3) + "} " + teq(ex[1]) + ", \\quad e^{o_C} = e^{" + f(o[2], 3) + "} " + teq(ex[2])],
      show: { view: "bars", stage: 2 } });
    st.push({ phase: "s", title: "Step 2: divide by the sum — the softmax",
      text: "Divide each exponential by their sum, so that the three numbers add up to 1. The result is the <b>softmax</b> of the scores: the predicted probability of each class. The largest score gets the largest probability, but every class keeps some. The prediction is the most probable class" + (tops.length > 1 ? "; here " + list(tops.map(cname)) + " are equally probable, and this demo then takes the first of them." : ", here " + cname(pred) + ".") + tiny,
      tex: ["\\sum_j e^{o_j} " + (sumEx ? "= " : "\\approx ") + ex.map(function (v) { return f(v, StepperUtil.digits(ex, 4, 4, function (z) { return z[0] + z[1] + z[2]; })); }).join(" + ") + (sumEx ? " = " : " \\approx ") + f(S),
        "\\hat y_k = \\frac{e^{o_k}}{\\sum_{j} e^{o_j}}: \\quad \\hat{\\mathbf y} " + teq(q)],
      html: tbl(["class", "score o", "e^o", "ŷ = e^o / sum"], [0, 1, 2].map(function (k) { return [cname(k), f(o[k], 3), f(ex[k]), f(q[k])]; }), ["sum", "", f(S), f(q[0] + q[1] + q[2])]),
      show: { view: "bars", stage: 3 } });
    var mx = Math.max.apply(null, o), sh = o.map(function (v) { return v - mx; });
    st.push({ phase: "s", title: "Only the differences matter",
      text: "Add the same number $c$ to every score: every $e^{o_k}$ is multiplied by $e^{c}$, which cancels in the fraction, so the probabilities do not change. Implementations use this to subtract the largest score first. Then the largest exponential is $e^0 = 1$ and nothing overflows: $e^{1000}$ is too large for a computer, but the softmax of $(1000, 999, 998)$ is simply that of $(2, 1, 0)$. Try it with the buttons: the exponentials change, the probabilities do not.",
      tex: ["\\frac{e^{o_k + c}}{\\sum_j e^{o_j + c}} = \\frac{e^{c}\\,e^{o_k}}{e^{c}\\sum_j e^{o_j}} = \\hat y_k",
        "o - \\max_j o_j = " + vec(sh, 3) + " \\;\\Rightarrow\\; \\hat{\\mathbf y} " + teq(softmax(sh))],
      ctl: { label: "add to every score", vals: [[-3, "−3"], [0, "0"], [1, "1"], [3, "3"]], def: 0 },
      show: function (c) { return { view: "bars", stage: 3, shift: c }; },
      read: function (c) { return "Sum of the exponentials " + rel(S * Math.exp(c), 3) + ". Probabilities: (" + q.map(function (v) { return f(v, 4); }).join(", ") + "), unchanged."; } });
    var PR = [[0, 1], [0, 2], [1, 2]];
    st.push({ phase: "s", title: "A score difference is a log-odds",
      text: "Divide two probabilities: the sum below cancels, and only the difference of the two scores is left. So $o_j - o_k$ is the logarithm of the <b>odds</b> of $j$ against $k$, whatever the other classes do. With only two classes this is the sigmoid of 03-06: logistic regression is the softmax with two classes.",
      tex: ["\\frac{\\hat y_j}{\\hat y_k} = \\frac{e^{o_j}}{e^{o_k}} = e^{o_j - o_k}", "\\begin{aligned} \\frac{e^{o_1}}{e^{o_1} + e^{o_0}} &= \\frac{1}{1 + e^{-(o_1 - o_0)}} \\\\ &= \\sigma(o_1 - o_0) \\end{aligned}"],
      ctl: { label: "compare", vals: [[0, "A : B"], [1, "A : C"], [2, "B : C"]], def: 0 },
      show: function (i) { return { view: "bars", stage: 3, pair: PR[i] }; },
      read: function (i) { var a = PR[i][0], c = PR[i][1], d = o[a] - o[c]; return "o<sub>" + NAMES[a] + "</sub> − o<sub>" + NAMES[c] + "</sub> = " + f(d, 3) + ", so " + NAMES[a] + " is e<sup>" + f(d, 3) + "</sup> " + (Math.exp(d) < 0.001 ? "≈ " + sciH(Math.exp(d)) : rel(Math.exp(d), 3)) + " times as probable as " + NAMES[c] + ". Between these two alone: σ(" + f(d, 3) + ") " + rel(1 / (1 + Math.exp(-d)), 3) + "."; } });
    st.push({ phase: "s", title: "Big scores on a real computer",
      text: "Neural networks usually calculate with 32-bit numbers. The largest is about $3.4 \\cdot 10^{38}$, so $e^{o}$ overflows as soon as a score exceeds 88.7. The plain formula then divides infinity by infinity. The sum of several large exponentials can overflow even a little earlier. Subtract the largest score first, and the same probabilities come out for any size of scores. Add a number to all three scores and compare.",
      tex: ["\\hat y_k = \\frac{e^{o_k - m}}{\\sum_j e^{o_j - m}}, \\quad m = \\max_j o_j"],
      ctl: { label: "add to every score", vals: [[0, "0"], [50, "50"], [87, "87"], [100, "100"], [1000, "1000"]], def: 100 },
      show: function (c) { return { view: "overflow", c: c }; },
      read: function (c) { var v = naive32(o, c); return v.some(function (x) { return x !== x; }) ? "Plain formula: <b>not a number</b>. After the shift: correct." : v.some(function (x, k) { return Math.abs(x - q[k]) > 1e-3; }) ? "Plain formula: <b>wrong</b>, the probabilities do not add up to 1. After the shift: correct." : "Both ways give the same probabilities."; } });
    var Ts = [0.5, 1, 2], qT = Ts.map(function (t) { return softmax(o, t); });
    st.push({ phase: "s", title: "Temperature: sharper or flatter",
      text: "Dividing all scores by a <b>temperature</b> $T$ before the softmax changes how sure the model sounds without changing its ranking. With $T < 1$ the differences grow and the largest class takes almost everything; with $T > 1$ they shrink and the probabilities move towards $1/3$ each. Language models use this to make their sampling more or less adventurous. Training normally uses $T = 1$.",
      tex: ["\\hat y_k(T) = \\frac{e^{o_k / T}}{\\sum_j e^{o_j / T}}"],
      html: tbl(["T", "ŷ_A", "ŷ_B", "ŷ_C"], Ts.map(function (t, i) { return [t, f(qT[i][0]), f(qT[i][1]), f(qT[i][2])]; })),
      ctl: { label: "T", vals: [0.1, 0.5, 1, 2, 10].map(function (v) { return [v, String(v)]; }), def: tDef },
      show: function (v) { return { view: "bars", stage: 3, T: v }; },
      read: function (v) { return "T = " + v + ": ŷ ≈ " + rel(softmax(o, v), 4).slice(2); } });
    st.push({ phase: "s", title: "Every prediction is a point in a triangle",
      text: "Three probabilities that add up to 1 have only two free numbers, so every prediction is one point of a triangle. A corner means “certain”, the middle means “no idea”. The one-hot labels are the corners. When $T$ falls from large to small, our prediction " + (tops.length === 1 ? "walks from the middle to the corner of the largest score. It never crosses a border between the coloured areas, so the predicted class stays the same." : tops.length === 2 ? "walks from the middle to the point halfway between the corners of " + list(tops.map(cname)) + ", because these two scores are equal." : "stays in the middle, because all three scores are equal."),
      tex: ["T \\to \\infty:\\ \\hat{\\mathbf y} \\to \\big(\\tfrac13, \\tfrac13, \\tfrac13\\big)", ].concat(tops.length === 1 ? ["T \\to 0:\\ \\hat{\\mathbf y} \\to \\text{one-hot vector of } \\arg\\max_k o_k"] : []),
      ctl: { again: "▶ Cool down from T = 20 to 0.05" },
      show: function () { return { view: "simplex", anim: 5000 }; } });
    st.push({ phase: "l", title: "Cross-entropy: −log of the right class",
      text: "Training should give the correct class a high probability. As in 03-06, take the likelihood and its negative logarithm: with the true class written as a one-hot vector $\\mathbf y$ (1 for the right class, 0 elsewhere), the <b>cross-entropy</b> keeps only $-\\log$ of the right class's probability. The true class here is " + cname(yT) + ". A confident right answer costs almost nothing, a confident wrong one a lot." + tiny,
      tex: ["\\ell = -\\sum_{k} y_k \\log \\hat y_k = -\\log \\hat y_{" + NAMES[yT] + "} \\approx -\\log " + f(q[yT], StepperUtil.digits([q[yT]], 4, 4, function (z) { return -Math.log(z[0]); })) + " \\approx " + f(ell)],
      html: tbl(["if the true class were", "ŷ of that class", "loss −log ŷ"], [0, 1, 2].map(function (k) { return [cname(k), q[k] < 5e-5 ? sciH(q[k]) : f(q[k]), f(-Math.log(q[k]))]; })),
      show: { view: "bars", stage: 4 } });
    st.push({ phase: "l", title: "The loss straight from the scores",
      text: "Put the softmax into the logarithm: the exponential cancels, and the loss needs no probabilities at all. It is a “soft maximum” of all scores, the <b>log-sum-exp</b>, minus the score of the true class. The curve shows the loss when only the true score moves. Its slope is always $\\hat y - 1$: steep while the model is wrong, flat once it is right. Libraries calculate the loss in this form because it is safe for large scores, once the largest score is subtracted first (step 7).",
      tex: ["\\begin{aligned} \\ell &= -\\log\\frac{e^{o_y}}{\\sum_j e^{o_j}} \\\\ &= \\log\\sum_j e^{o_j} - o_y \\\\ &\\approx " + f(logsumexp(o)) + " - " + fp(o[yT], 3) + " \\approx " + f(ell) + " \\end{aligned}"],
      ctl: { label: "true class", vals: [[0, "A"], [1, "B"], [2, "C"]], def: yT, setsClass: true },
      show: function (k) { return { view: "lse", k: k }; },
      read: function (k) { return "True class " + NAMES[k] + ": loss <b>" + f(-Math.log(q[k])) + "</b>, slope ŷ − 1 " + rel(q[k] - 1); } });
    st.push({ phase: "g", title: "How the softmax responds: its Jacobian",
      text: "To train we need the derivative of the loss with respect to each score. First, how does each probability change when one score changes? Raising $o_j$ raises $\\hat y_j$ and lowers all the others, because they share a sum. The derivatives form a $3 \\times 3$ matrix, the <b>Jacobian</b>: positive on the diagonal, negative elsewhere, and every column adds up to zero (the probabilities always add up to 1)." + tiny,
      tex: ["\\frac{\\partial \\hat y_k}{\\partial o_j} = \\hat y_k(\\delta_{kj} - \\hat y_j) = \\begin{cases} \\hat y_k(1 - \\hat y_k) & k = j \\\\ -\\hat y_k \\hat y_j & k \\ne j \\end{cases}",
        "J " + teq(J)],
      ctl: { label: "raise by 0.1 the score of", vals: [[0, "A"], [1, "B"], [2, "C"]], def: 0 },
      show: function (j) { return { view: "jac", j: j }; },
      read: function (j) { var o2 = o.slice(); o2[j] += 0.1; var q2 = softmax(o2); return "Real change of ŷ: (" + q2.map(function (v, k) { return f(v - q[k], 4); }).join(", ") + ")<br>0.1 × column " + NAMES[j] + ": (" + [0, 1, 2].map(function (k) { return f(0.1 * J[k][j], 4); }).join(", ") + ")"; } });
    st.push({ phase: "g", title: "The chain rule: ∂ℓ/∂o = ŷ − y",
      text: "The loss depends on the scores through the probabilities. The chain rule multiplies $\\partial \\ell/\\partial \\hat y_k = -y_k/\\hat y_k$ by the Jacobian and sums over $k$, and almost everything cancels: the derivative with respect to each score is <b>predicted probability minus label</b>, exactly as for logistic regression. Gradient descent lowers the scores with a positive entry and raises the true class's score. Among the wrong classes, the one with the highest probability is pushed down hardest.",
      tex: ["\\begin{aligned} \\frac{\\partial \\ell}{\\partial o_j} &= \\sum_k \\Big(-\\frac{y_k}{\\hat y_k}\\Big)\\hat y_k(\\delta_{kj} - \\hat y_j) \\\\ &= -y_j + \\hat y_j \\sum_k y_k = \\hat y_j - y_j \\end{aligned}",
        "\\begin{aligned} \\hat{\\mathbf y} - \\mathbf y &" + teq(q) + " - " + vec(yv, 0) + " \\\\ &" + teq(e) + " \\end{aligned}"],
      show: { view: "bars", stage: 5 } });
    var Gx = XSTAR.map(function (xj) { return e.map(function (v) { return xj * v; }); });
    st.push({ phase: "g", title: "The gradient for the weights",
      text: "One more chain-rule step: $o_k = \\mathbf w_k^\\top \\mathbf x + b_k$, so $\\partial o_k/\\partial \\mathbf w_k = \\mathbf x$ and $\\partial o_k/\\partial b_k = 1$. For the point $\\mathbf x = (2, 1)$ the gradient of the weight matrix is $\\mathbf x$ times $(\\hat{\\mathbf y} - \\mathbf y)$: one column per class. For a batch we average over the points: $\\frac{1}{n}\\mathbf X^\\top(\\hat{\\mathbf Y} - \\mathbf Y)$, the same form as linear and logistic regression.",
      tex: ["\\begin{aligned} \\frac{\\partial \\ell}{\\partial \\mathbf W} &= \\mathbf x\\,(\\hat{\\mathbf y} - \\mathbf y)^\\top \\\\ &\\approx \\begin{pmatrix} 2 \\\\ 1 \\end{pmatrix} " + "\\begin{pmatrix} " + e.map(function (v) { return f(v); }).join(" & ") + " \\end{pmatrix} \\\\ &\\approx " + pmat(Gx) + " \\end{aligned}",
        "\\frac{\\partial \\ell}{\\partial \\mathbf b} = \\hat{\\mathbf y} - \\mathbf y " + teq(e)],
      ctl: { again: "▶ Forward and back" },
      show: function () { return { view: "chain", anim: 4500 }; } });

    // ---------------- points, training and regions ----------------
    var n = data.length;
    if (n < 2 || !F) {
      st.push({ phase: "t", title: "Add some points", text: "Tap the picture under <i>Train it yourself</i> to add points (choose the class under <i>Your own data</i>). You need points of at least two classes.", show: { view: "points" } });
      digitSteps(st); return st;
    }
    var GM = guessFor(useSq), Lg = loss(data, GM, useSq), ag = accuracy(data, GM, useSq);
    var TR = trainedFor(), R1 = TR.R1, Rc = TR.Rc, etaC = TR.etaC;
    var last = Rc.path[Rc.path.length - 1], G0 = R1.G0, L1 = (R1.path[1] || R1.path[0]).L;
    var nm = useSq ? ["x_1", "x_2", "r^2"] : ["x_1", "x_2"];
    var counts = [0, 0, 0]; data.forEach(function (p) { counts[p[2]]++; });
    st.push({ phase: "t", title: "All the points: how good is the guess?",
      text: "Now all " + (isEx ? "twelve" : n) + " points at once. The colours show the class with the highest score under the first guess; the colour is pale where the model is unsure. The guess gets " + Math.round(ag * n) + " of " + n + " right. Its mean cross-entropy over all points is $L " + teq(Lg) + "$: the average of $-\\log \\hat y_{\\text{true}}$, one number per point.",
      tex: ["L = \\frac{1}{n}\\sum_{i=1}^{n} -\\log \\hat y_{i,\\,y_i} " + teq(Lg) + ", \\qquad \\text{accuracy } " + Math.round(ag * n) + "/" + n],
      html: tbl(["i", "x₁", "x₂", "class", "ŷ of its class"], data.map(function (p, i) { return [i + 1, f(p[0]), f(p[1]), cname(p[2]), f(softmax(scores(GM, phi(p, useSq)))[p[2]])]; })),
      show: { view: "points", model: "guess" } });
    st.push({ phase: "t", title: "Training: the first step from zero",
      text: "Start with all weights and biases at zero: every score is 0, every probability is $1/3$, and the loss is $\\log 3 \\approx " + f(Math.log(3)) + "$. The gradient is the batch formula with $\\hat y = 1/3$ everywhere" + (useSq ? " (three features: $x_1$, $x_2$ and $r^2$)" : "") + "; one step with $\\eta = 0.5$ " + (L1 < R1.path[0].L - 1e-9 ? "lowers the loss to " + f(L1) + "." : L1 > R1.path[0].L + 1e-9 ? "raises the loss to " + f(L1) + ": for these points the step is too long." : "changes nothing, because the gradient is already zero.") + (counts[0] === counts[1] && counts[1] === counts[2] ? " The bias gradient is zero because every class has the same number of points (" + counts[0] + ")." : ""),
      tex: ["\\frac{\\partial L}{\\partial \\mathbf W}\\Big|_{0} = \\frac{1}{n}\\mathbf X^\\top\\big(\\tfrac13 \\mathbf 1 - \\mathbf Y\\big)", "\\frac{\\partial L}{\\partial \\mathbf W}\\Big|_{0} " + teq(G0.W, 3),
        "\\frac{\\partial L}{\\partial \\mathbf b}\\Big|_{0} = \\Big(\\tfrac13 - \\tfrac{n_A}{n},\\ \\tfrac13 - \\tfrac{n_B}{n},\\ \\tfrac13 - \\tfrac{n_C}{n}\\Big) " + teq(G0.b, 3),
        "L: \\ \\log 3 \\approx " + f(Math.log(3)) + " \\;\\to\\; " + f(L1)],
      after: "The mark $|_{0}$ means “taken at zero weights”, $\\mathbf 1$ is a table of ones, and $n_A$, $n_B$, $n_C$ count the points of each class.",
      show: { view: "points", model: "train1" } });
    var Mf = F.M, gone = [0, 1, 2].filter(function (k) { return !counts[k]; });
    var flat = !F.sep && Mf.W.every(function (r) { return r.every(function (v) { return Math.abs(v) < 1e-6; }); });
    var left = TR.R3 ? n - Math.round(accuracy(data, TR.R3.M, useSq) * n) : 0;
    // why the weights can grow for ever
    var noFit = F.acc === 1 ? "<b>Here the classes can be separated perfectly</b>, so larger weights always lower the loss and there is no finite best fit (03-06, the prior)." :
      gone.length ? "There are no points of class " + cname(gone[0]) + ", so training pushes its score down for ever, and there is no finite best fit." :
      "Some classes can be separated perfectly from the others here, so some weights can grow for ever and there is no finite best fit (03-06, the prior).";
    st.push({ phase: "t", title: "Train until the gradient vanishes",
      text: (etaC !== 0.5 ? "With η = 0.5 the steps overshoot on these points, so we use η = " + etaC + ". " : "") +
        (Rc.status === "converged" ? "After <b>" + steps(last.t) + "</b> (η = " + etaC + ") the gradient is shorter than " + TOL + "." :
          jumps(Rc.path) ? "After " + steps(last.t) + " the loss still jumps up and down: even η = " + etaC + " is too large for these points." :
          F.sep ? "After " + steps(last.t) + " the loss is about " + f(last.L) + " and still falling." :
          "After " + steps(last.t) + " the loss is about " + f(last.L) + "; the best possible is about " + f(F.L) + ". The last part takes long, because the valley is long and narrow (03-02).") +
        " As in 03-06 there is no formula for the answer, but the cross-entropy is convex in all the weights together, so there are no side valleys. " +
        (F.sep ? noFit : flat ? "Here the best weights are all zero: the two coordinates do not help to tell the classes apart, so there are no walls. The lowest possible loss is $L " + teq(F.L) + "$." + (Mf.b.some(function (v) { return Math.abs(v) > 1e-6; }) ? " Only the biases help, because the classes have different numbers of points." : "") :
          "The matrices show the exact minimum, which the steps approach. There the model has $L " + teq(F.L) + "$ and gets " + Math.round(F.acc * n) + " of " + n + " points right" +
          (F.acc < ag - 1e-9 ? " — <b>fewer than the guess</b> (" + Math.round(ag * n) + "). Training minimises the cross-entropy, not the number of mistakes" + (isEx ? ": it gives up one point, and in return the two stray points 4 and 8 cost far less. With straight walls the stray points cannot all be right." : ".") : ".")),
      tex: F.sep ? [] : ["\\mathbf W " + teq(Mf.W, 3), "\\mathbf b " + teq(Mf.b, 3) + ", \\qquad L " + teq(F.L)],
      html: F.sep ? "" : '<div class="st-hint">Columns: classes A, B, C; rows: ' + nm.map(function (s) { return s.replace("_1", "₁").replace("_2", "₂").replace("^2", "²"); }).join(", ") + ". Each row adds up to zero: adding the same number to every class's score changes nothing, and gradient descent from zero keeps it that way.</div>",
      ctl: { again: "▶ Watch the training" },
      show: function () { return { view: "points", train: true, anim: 6000 }; } });
    if (flat) {
      st.push({ phase: "r", title: "No walls between the classes", text: "The best weights are all zero, so the score of each class is the same at every place: it is just the bias of the class. The model gives the same answer everywhere, and there is no wall to draw.", show: { view: "points", model: "fit" } });
    } else if (useSq || F.sep) {
      st.push({ phase: "r", title: "The walls between the classes",
        text: F.sep ? noFit + " The picture shows the model after 3,000 steps" + (left ? "; it still makes " + left + (left === 1 ? " mistake. " : " mistakes. ") : ". ") + (useSq ? "With the extra feature $r^2$ the walls are curved." : "Every wall is straight: it is where two straight-line scores are equal.")
          : "With the extra feature $r^2$ the scores are no longer straight-line functions of $x_1$ and $x_2$, so the walls $o_j = o_k$ are no longer straight: each one is part of a circle. The weights of $x_1$ and $x_2$ move the centre of the circle away from $(3, 3)$. In the space of the three features $(x_1, x_2, r^2)$ they are still flat planes.",
        tex: ["o_j = o_k:", "\\begin{aligned} & (w_{1j} - w_{1k})\\,x_1 + (w_{2j} - w_{2k})\\,x_2 \\\\ &" + (useSq ? " + (w_{3j} - w_{3k})\\,r^2" : "") + " + b_j - b_k = 0 \\end{aligned}"],
        show: { view: "points", model: "fit" } });
    } else {
      var same = [];     // pairs of classes whose scores differ by the same amount everywhere: no wall
      var pairs = [[0, 1], [1, 2], [0, 2]].filter(function (pr) { var no = Mf.W.every(function (r) { return Math.abs(r[pr[0]] - r[pr[1]]) < 5e-4; }); if (no) same.push(pr); return !no; }), ltex = pairs.map(function (pr) {
        var a = pr[0], c = pr[1]; return "o_" + NAMES[a] + " = o_" + NAMES[c] + ":\\ \\ " + lin(Mf.W[0][a] - Mf.W[0][c], Mf.W[1][a] - Mf.W[1][c], Mf.b[a] - Mf.b[c]) + " = 0";
      });
      // the point where all three scores are equal
      var a11 = Mf.W[0][0] - Mf.W[0][1], a12 = Mf.W[1][0] - Mf.W[1][1], c1 = Mf.b[1] - Mf.b[0], a21 = Mf.W[0][1] - Mf.W[0][2], a22 = Mf.W[1][1] - Mf.W[1][2], c2 = Mf.b[2] - Mf.b[1];
      var det = a11 * a22 - a12 * a21, tp = !same.length && Math.abs(det) > 1e-3 * Math.hypot(a11, a12) * Math.hypot(a21, a22) ? [(c1 * a22 - a12 * c2) / det, (a11 * c2 - a21 * c1) / det] : null;
      st.push({ phase: "r", title: "Straight walls between the classes",
        text: "Between two classes the boundary is where their scores are equal. The difference of two straight-line scores is again a straight line, so every wall is straight and every region is convex (it has no dents). " + (tp ? "The three lines " + (tp[0] > D0 && tp[0] < D1 && tp[1] > D0 && tp[1] < D1 ? "meet at one point, about " : "meet outside the picture, at about ") + minus(vec(tp, 2).replace(/\\ /g, " ")) + ", where all three scores are equal. " : same.length ? "The scores of " + list(same[0].map(cname)) + " differ by the same amount everywhere, so there is no wall between these two classes. " : "Here the lines are parallel, or so nearly parallel that they do not meet near the picture. ") + "The dashed lines continue each equation across the picture; only the part next to both regions is a wall, because elsewhere the third class has the highest score. Softmax regression is a <b>linear classifier</b>, like logistic regression.",
        tex: ltex,
        show: { view: "points", model: "fit", walls: true } });
    }
    var withR = dataKey === "rings";
    st.push({ phase: "r", title: "Curved boundaries need new features",
      text: withR ? (useSq ? "With the extra feature $r^2 = (x_1 - 3)^2 + (x_2 - 3)^2$, the squared distance from the centre, each score is linear in $(x_1, x_2, r^2)$, but in the picture its level lines are circles. The walls become circles too, and " + Math.round(F.acc * n) + " of " + n + " points are right. The model is still linear; only its inputs are new. Hidden layers (04-03) learn such features by themselves."
        : "Rings cannot be separated by straight walls: at the lowest loss the model gets only " + Math.round(F.acc * n) + " of " + n + " right, and longer training does not help. Add the feature $r^2$ with the button and look again.")
        : "Straight walls cannot separate classes that surround each other. Load the three rings with the buttons below and compare training without and with the extra feature $r^2$.",
      tex: ["o_k = w_{1k} x_1 + w_{2k} x_2 + w_{3k}\\,r^2 + b_k", "r^2 = (x_1 - 3)^2 + (x_2 - 3)^2"],
      html: '<button type="button" data-go="rings">Three rings, straight walls</button> <button type="button" data-go="rings2">Three rings with r²</button> <button type="button" data-go="example">Back to the twelve points</button>',
      ctl: { again: "▶ Watch the training" },
      show: function () { return { view: "points", train: true, anim: 6000 }; } });
    digitSteps(st);
    return st;
  }

  function digitSteps(st) {
    st.push({ phase: "r", title: "Ten classes: handwritten digits",
      text: "The same model on images. Each picture has $14 \\times 14 = 196$ pixels, so $\\mathbf W$ has 196 rows and ten columns. We train with mini-batches of 100 images (03-03) and the same gradient $\\hat{\\mathbf y} - \\mathbf y$. Watch the ten columns, drawn as pictures: each becomes a <b>template</b> of its digit. Red pixels raise the score of the class, blue ones lower it. The 0 has a blue centre: ink there speaks against it.",
      tex: ["196 \\times 10 + 10 = 1970 \\text{ numbers to learn}", "L(\\mathbf 0) = \\log 10 \\approx 2.3026"],
      ctl: { again: "▶ Train on 4,000 digits" },
      show: function () { return { view: "digits", anim: 7000 }; },
      read: function () { return "Learning rate 0.5, 20 epochs of 40 steps. The 1,000 test images are never used for training."; } });
    st.push({ phase: "r", title: "Which pixels decided?",
      text: "Every score is a sum, so a decision can be taken apart. Multiply each pixel by its weight for the winning class: the last picture shows which pixels spoke for the decision (red) and which against it (blue). Their sum plus the bias is the score. The bars show all ten probabilities.",
      tex: ["o_k = \\sum_{j=1}^{196} x_j\\,w_{jk} + b_k"],
      ctl: { label: "test image", vals: [[0, "a 7"], [1, "a 2"], [3, "a 0"], ["bad", "a mistake"]], def: 0 },
      show: function (v) { return { view: "why", img: v }; },
      read: function (v) { return whyText(v); } });
    st.push({ phase: "r", title: "The softmax always answers",
      text: "Show the model something that is not a digit. The probabilities still add up to 1, so some digit has to win, sometimes with great confidence. The softmax answers “<b>which</b> of my classes?”, never “<b>is it</b> one of my classes?”. A high probability is no proof that the question made sense.",
      tex: ["\\sum_{k=0}^{9} \\hat y_k = 1 \\quad \\text{for every input}"],
      ctl: { label: "show it", vals: [["x", "a cross"], ["house", "a house"], ["smile", "a face"], ["blank", "nothing"]], def: "x" },
      show: function (v) { return { view: "why", img: v }; },
      read: function (v) { return whyText(v); } });
  }

  /* ---------- drawing: regions ---------- */
  var regCache = {};
  function regionURL(M, sq) {
    var key = JSON.stringify(M) + sq;
    if (regCache[key]) return regCache[key];
    var N = 150, cv = document.createElement("canvas"); cv.width = N; cv.height = N;
    var ctx = cv.getContext("2d"), img = ctx.createImageData(N, N), lab = new Int8Array(N * N), conf = new Float32Array(N * N), i, j;
    for (j = 0; j < N; j++) for (i = 0; i < N; i++) {
      var x = D0 + (i + 0.5) / N * (D1 - D0), y = D1 - (j + 0.5) / N * (D1 - D0), q = softmax(scores(M, phi([x, y], sq))), a = argmax(q);
      lab[j * N + i] = a; conf[j * N + i] = q[a];
    }
    for (j = 0; j < N; j++) for (i = 0; i < N; i++) {
      var k = j * N + i, a2 = lab[k], t = Math.min(1, Math.max(0, (conf[k] - 1 / 3) / (2 / 3))), s = 0.25 + 0.75 * t;
      var edge = (i + 1 < N && lab[k + 1] !== a2) || (j + 1 < N && lab[k + N] !== a2);
      var c = LIGHT[a2], r = 255 - (255 - c[0]) * s, g = 255 - (255 - c[1]) * s, b = 255 - (255 - c[2]) * s;
      if (edge) { r *= 0.55; g *= 0.55; b *= 0.55; }
      img.data[4 * k] = r; img.data[4 * k + 1] = g; img.data[4 * k + 2] = b; img.data[4 * k + 3] = 255;
    }
    ctx.putImageData(img, 0, 0);
    var url = cv.toDataURL();
    var keys = Object.keys(regCache); if (keys.length > 160) delete regCache[keys[0]];
    regCache[key] = url; return url;
  }
  function modelFor(which) {
    if (which === "guess") return guessFor(useSq);
    if (which === "train1") return trainedFor().R1.M;
    if (which === "fit" && F) return F.sep ? trainedFor().R3.M : F.M;
    return cur;
  }
  function drawPoints() {
    var fr = show.train ? trainFrame() : null, M = fr ? fr.M : show.model ? modelFor(show.model) : cur;
    var g = el("g", {});
    el("image", { href: regionURL(M, useSq), x: X(D0), y: Y(D1), width: X(D1) - X(D0), height: Y(D0) - Y(D1), preserveAspectRatio: "none" }, g);
    for (var t = D0; t <= D1; t++) {
      el("line", { x1: X(t), x2: X(t), y1: Y(D0), y2: Y(D1), stroke: "rgba(255,255,255,.5)" }, g); el("line", { x1: X(D0), x2: X(D1), y1: Y(t), y2: Y(t), stroke: "rgba(255,255,255,.5)" }, g);
      txt(X(t), PH - MB + 15, t, { "text-anchor": "middle", "font-size": 11, fill: MUTED }); txt(ML - 6, Y(t) + 4, t, { "text-anchor": "end", "font-size": 11, fill: MUTED });
    }
    el("rect", { x: X(D0), y: Y(D1), width: X(D1) - X(D0), height: Y(D0) - Y(D1), fill: "none", stroke: "#9aa5b1" });
    txt((ML + PW - MR) / 2, PH - 6, "x₁", { "text-anchor": "middle", "font-size": 13, fill: INK });
    txt(14, (MT + PH - MB) / 2, "x₂", { "text-anchor": "middle", "font-size": 13, fill: INK });
    if (show.walls && F && !F.sep && !useSq) {
      [[0, 1], [1, 2], [0, 2]].forEach(function (pr) {
        var a = pr[0], c = pr[1], w1 = F.M.W[0][a] - F.M.W[0][c], w2 = F.M.W[1][a] - F.M.W[1][c], b0 = F.M.b[a] - F.M.b[c], pts = [];
        if (Math.max(Math.abs(w1), Math.abs(w2)) < 5e-4) return;   // no wall between these two classes
        if (Math.abs(w2) > 1e-9) { pts = [[D0, -(b0 + w1 * D0) / w2], [D1, -(b0 + w1 * D1) / w2]]; } else if (Math.abs(w1) > 1e-9) { pts = [[-b0 / w1, D0], [-b0 / w1, D1]]; }
        if (pts.length) el("line", { x1: X(pts[0][0]), y1: Y(pts[0][1]), x2: X(pts[1][0]), y2: Y(pts[1][1]), stroke: INK, "stroke-width": 1.2, "stroke-dasharray": "5 4", opacity: 0.7, "clip-path": "url(#" + clipId + ")" });
      });
    }
    var defs = el("defs", {}), cp = el("clipPath", { id: clipId }, defs); el("rect", { x: X(D0), y: Y(D1), width: X(D1) - X(D0), height: Y(D0) - Y(D1) }, cp);
    data.forEach(function (p, i) {
      var o = scores(M, phi(p, useSq)), wrong = argmax(o) !== p[2];
      el("circle", { cx: X(p[0]), cy: Y(p[1]), r: data.length > 30 ? 5 : 7, fill: COL[p[2]], stroke: wrong ? "#111" : "#fff", "stroke-width": wrong ? 2.6 : 1.8 });
      if (data.length <= 12) txt(X(p[0]) + 9, Y(p[1]) - 7, i + 1, { "font-size": 10.5, fill: INK, class: "sm-lab" });
    });
    if (show.star) {
      el("circle", { cx: X(XSTAR[0]), cy: Y(XSTAR[1]), r: 13, fill: "none", stroke: PURPLE, "stroke-width": 2.4 });
      txt(X(XSTAR[0]) + 16, Y(XSTAR[1]) + 26, "x = (2, 1): o = " + vec(SC0, 2).replace(/\\ /g, " "), { "font-size": 12, fill: PURPLE, "font-weight": 700, class: "sm-lab" });
    }
  }

  var clipId = "sm-clip";

  /* ---------- drawing: bars for one point ---------- */
  function short(v) {   // compact bar labels: 3 significant digits, powers of ten for large numbers
    var a = Math.abs(v); if (a >= 1000) { var ex2 = Math.floor(Math.log10(a)); return f(v / Math.pow(10, ex2), 2) + "e" + ex2; }
    return a < 0.005 ? "0" : f(v, 2);
  }
  function drawBars() {
    var T = show.T || 1, o = sc.map(function (v) { return v + (show.shift || 0); }), ex = o.map(function (v) { return Math.exp(v / T); }), q = softmax(o, T), yv = [0, 0, 0]; yv[yT] = 1;
    var e = q.map(function (v, k) { return v - yv[k]; }), stage = show.stage || 3;
    var groups = [
      { t: T !== 1 ? "o / T" : "o", sub: "scores", v: o.map(function (v) { return v / T; }), lo: Math.min(-5 / Math.min(T, 1), Math.min.apply(null, o) / T), hi: Math.max(5 / Math.min(T, 1), Math.max.apply(null, o) / T), s: 1 },
      { t: T !== 1 ? "e^(o/T)" : "e^o", sub: "exponentiate", v: ex, lo: 0, hi: Math.max(1, Math.max.apply(null, ex)), s: 2 },
      { t: "ŷ", sub: "÷ sum", v: q, lo: 0, hi: 1, s: 3 },
      { t: "−log ŷ", sub: "loss", v: [0, 1, 2].map(function (k) { return k === yT ? -Math.log(q[k]) : 0; }), lo: 0, hi: Math.max(1, -Math.log(q[yT])), s: 4 },
      { t: "ŷ − y", sub: "gradient", v: e, lo: -1, hi: 1, s: 5 },
    ];
    var gw = (PW - 20) / groups.length, top = 86, bot = PH - 84, H = bot - top;
    txt(PW / 2, 24, "One point, true class " + NAMES[yT] + (T !== 1 ? ",  T = " + f(T, 2) : ""), { "text-anchor": "middle", "font-size": 14, fill: INK, "font-weight": 700 });
    groups.forEach(function (G, gi) {
      var x0 = 10 + gi * gw, on = G.s <= stage, op = on ? 1 : 0.18;
      var Yv = function (v) { return bot - (Math.max(G.lo, Math.min(G.hi, v)) - G.lo) / (G.hi - G.lo) * H; };
      var g = el("g", { opacity: op });
      txt(x0 + gw / 2, 50, G.t, { "text-anchor": "middle", "font-size": 13, fill: INK, "font-weight": 700 }, g);
      txt(x0 + gw / 2, 66, G.sub, { "text-anchor": "middle", "font-size": 10.5, fill: MUTED }, g);
      el("line", { x1: x0 + 6, x2: x0 + gw - 6, y1: Yv(0), y2: Yv(0), stroke: "#9aa5b1" }, g);
      var bw = (gw - 18) / 3;
      G.v.forEach(function (v, k) {
        var bx = x0 + 9 + k * bw, y1 = Yv(Math.max(0, v)), y2 = Yv(Math.min(0, v));
        el("rect", { x: bx + 2, y: y1, width: bw - 4, height: Math.max(0.5, y2 - y1), fill: COL[k], opacity: G.s === 4 && k !== yT ? 0 : 0.85, rx: 2 }, g);
        if (!(G.s === 4 && k !== yT)) txt(bx + bw / 2, (v >= 0 ? y1 - 4 : y2 + 12), short(v), { "text-anchor": "middle", "font-size": 10.5, fill: INK }, g);
        txt(bx + bw / 2, bot + 16, NAMES[k], { "text-anchor": "middle", "font-size": 11, fill: COL[k], "font-weight": 700 }, g);
      });
      if (G.s === 3 && on) { // stacked bar: the probabilities add up to 1
        var sy = bot + 26, acc = 0;
        q.forEach(function (v, k) { el("rect", { x: x0 + 9 + acc * (gw - 18), y: sy, width: v * (gw - 18), height: 9, fill: COL[k], opacity: 0.85 }, g); acc += v; });
        if (stage < 5) txt(x0 + gw / 2, sy + 21, "sum = 1", { "text-anchor": "middle", "font-size": 10, fill: MUTED }, g);
      }
      if (gi && on) txt(x0, 52, "→", { "text-anchor": "middle", "font-size": 15, fill: MUTED });
    });
    if (stage >= 5) { txt(PW / 2, PH - 26, "Gradient descent moves every score against ŷ − y:", { "text-anchor": "middle", "font-size": 11.5, fill: PURPLE }); txt(PW / 2, PH - 10, "the true class up, the others down.", { "text-anchor": "middle", "font-size": 11.5, fill: PURPLE }); }
  }
  function trainFrame() { var FR = trainedFor().FR; return FR[Math.min(FR.length - 1, Math.floor(rev * FR.length))]; }
  function naive32(o, c) {               // the plain formula in 32-bit arithmetic
    var fr = Math.fround, e = o.map(function (v) { return fr(Math.exp(fr(v + c))); }), s = e.reduce(function (a, v) { return fr(a + v); }, 0);
    return e.map(function (v) { return fr(v / s); });
  }
  function box(x, y, w, h, on, col) { el("rect", { x: x, y: y, width: w, height: h, rx: 6, fill: on ? "#eff6ff" : "#fff", stroke: on ? col || COL[1] : "#cbd2d9", "stroke-width": 1.5 }); }
  function mid(x, y, s, size, col, bold) { return txt(x, y, s, { "text-anchor": "middle", "font-size": size || 12, fill: col || INK, "font-weight": bold ? 700 : 400 }); }
  var TRI = [[70, 340], [350, 340], [210, 97.5]];    // equilateral: corners A, B, C
  function inTri(q) { return [0, 1].map(function (c) { return q[0] * TRI[0][c] + q[1] * TRI[1][c] + q[2] * TRI[2][c]; }); }
  function triangle() {
    var ct = inTri([1 / 3, 1 / 3, 1 / 3]);
    [0, 1, 2].forEach(function (k) { var a = TRI[k], b = TRI[(k + 1) % 3], c = TRI[(k + 2) % 3]; el("polygon", { points: [a, [(a[0] + b[0]) / 2, (a[1] + b[1]) / 2], ct, [(a[0] + c[0]) / 2, (a[1] + c[1]) / 2]].map(function (p) { return p[0].toFixed(1) + "," + p[1].toFixed(1); }).join(" "), fill: "rgb(" + LIGHT[k].join(",") + ")", stroke: "#fff", "stroke-width": 2 }); });
    [0, 1, 2].forEach(function (k) { el("circle", { cx: TRI[k][0], cy: TRI[k][1], r: 8, fill: COL[k], stroke: "#fff", "stroke-width": 2 }); });
    mid(TRI[0][0], 366, "A = (1, 0, 0)", 13, COL[0], 1); mid(TRI[1][0], 366, "B = (0, 1, 0)", 13, COL[1], 1); mid(TRI[2][0], 82, "C = (0, 0, 1)", 13, COL[2], 1);
  }
  var DRAW = {
    onehot: function () {
      if (show.hot) {
        mid(210, 30, "One coordinate per class: all pairs are equally far apart", 14, INK, 1); triangle();
        [[210, 332, "√2"], [120, 215, "√2"], [300, 215, "√2"]].forEach(function (p) { txt(p[0], p[1], p[2], { "text-anchor": "middle", "font-size": 15, "font-weight": 700, fill: PURPLE, class: "sm-lab" }); }); return;
      }
      mid(210, 30, "One number per class: a false order", 14, INK, 1); el("line", { x1: 50, x2: 370, y1: 210, y2: 210, stroke: INK, "stroke-width": 1.6 });
      [0, 1, 2].forEach(function (k) { el("circle", { cx: 80 + 130 * k, cy: 210, r: 10, fill: COL[k] }); mid(80 + 130 * k, 245, NAMES[k] + " = " + (k + 1), 15, COL[k], 1); });
      [[80, 210, 120, "distance 1"], [80, 340, 70, "distance 2"]].forEach(function (a) { el("path", { d: "M" + a[0] + ",196 Q" + (a[0] + a[1]) / 2 + "," + (a[2] - 30) + " " + a[1] + ",196", fill: "none", stroke: PURPLE, "stroke-width": 2 }); txt((a[0] + a[1]) / 2, a[2], a[3], { "text-anchor": "middle", "font-size": 13, "font-weight": 700, fill: PURPLE, class: "sm-lab" }); });
      mid(210, 310, "A prediction of 2: is it B, or half A and half C?", 13, MUTED);
    },
    simplex: function () {
      mid(210, 30, "The prediction for the scores " + vec(sc, 2).replace(/\\ /g, " "), 14, INK, 1); triangle();
      var Tn = 20 * Math.pow(0.05 / 20, rev), D = "";
      for (var u = 0; u <= rev + 1e-9; u += 0.01) { var p = inTri(softmax(sc, 20 * Math.pow(0.05 / 20, u))); D += (D ? "L" : "M") + p[0].toFixed(1) + "," + p[1].toFixed(1); }
      el("path", { d: D, fill: "none", stroke: INK, "stroke-width": 2.4 }); var q = softmax(sc, Tn), z = inTri(q), one = inTri(softmax(sc));
      if (Tn < 1) { el("circle", { cx: one[0], cy: one[1], r: 4, fill: "#fff", stroke: INK, "stroke-width": 1.6 }); txt(one[0] - 8, one[1] - 5, "T = 1", { "text-anchor": "end", "font-size": 11.5, fill: INK, class: "sm-lab" }); }
      el("circle", { cx: z[0], cy: z[1], r: 7, fill: PURPLE, stroke: "#fff", "stroke-width": 2 });
      mid(210, 396, "T " + (Math.abs(Tn - 0.05) < 1e-9 ? "= " : "≈ ") + Tn.toFixed(2) + ":  ŷ ≈ (" + q.map(function (v) { return v.toFixed(3); }).join(", ") + ")", 14, PURPLE, 1);
    },
    overflow: function () {
      var c = show.c, s1 = sc.map(function (v) { return Math.fround(Math.exp(Math.fround(v + c))); }), nv = naive32(sc, c), mx = Math.max.apply(null, sc), ok = softmax(sc);
      function big(v) { return !isFinite(v) ? (v !== v ? "NaN" : "∞") : v >= 1e4 ? v.toExponential(2).replace("e+", "e") : f(v, 3); }
      [["Plain formula, 32-bit numbers", 60, ["score", "e^o", "÷ sum"], [sc.map(function (v) { return f(v + c, 2); }), s1.map(big), nv.map(big)]], ["Subtract the largest score first", 240, ["score − max", "e^(o − max)", "÷ sum"], [sc.map(function (v) { return f(v - mx, 2); }), sc.map(function (v) { return f(Math.exp(v - mx), 3); }), ok.map(function (v) { return f(v, 3); })]]].forEach(function (P) {
        mid(210, P[1] - 22, P[0], 14, INK, 1);
        P[2].forEach(function (h, j) { mid(110 + 115 * j, P[1], h, 12.5, MUTED); });
        [0, 1, 2].forEach(function (k) { txt(24, P[1] + 28 + 28 * k, NAMES[k], { "font-size": 14, "font-weight": 700, fill: COL[k] }); P[3].forEach(function (col, j) { var bad = /∞|NaN/.test(col[k]) || (P[1] === 60 && j === 2 && Math.abs(nv[k] - ok[k]) > 1e-3); mid(110 + 115 * j, P[1] + 28 + 28 * k, col[k], 14, bad ? COL[0] : INK, bad || j === 2); }); });
      });
      el("line", { x1: 20, x2: 400, y1: 180, y2: 180, stroke: GRID });
    },
    lse: function () {
      var k = show.k, L = function (z) { var o = sc.slice(); o[k] = z; return logsumexp(o) - z; }, x0 = Math.min(-5, sc[k] - 1), x1 = Math.max(6, sc[k] + 1), ym = Math.ceil(L(x0)), XX = function (v) { return 46 + (v - x0) / (x1 - x0) * 360; }, YY = function (v) { return 350 - v / ym * 290; }, D = "", z;
      for (z = Math.ceil(x0); z <= x1; z++) { el("line", { x1: XX(z), x2: XX(z), y1: 60, y2: 350, stroke: GRID }); mid(XX(z), 365, z, 11, MUTED); }
      for (z = 0; z <= ym; z++) { el("line", { x1: 46, x2: 406, y1: YY(z), y2: YY(z), stroke: GRID }); txt(40, YY(z) + 4, z, { "text-anchor": "end", "font-size": 11, fill: MUTED }); }
      for (var j = 0; j <= 120; j++) { z = x0 + j / 120 * (x1 - x0); D += (j ? "L" : "M") + XX(z).toFixed(1) + "," + YY(L(z)).toFixed(1); } el("path", { d: D, fill: "none", stroke: COL[k], "stroke-width": 3 });
      var s0 = sc[k], sl = softmax(sc)[k] - 1; el("line", { x1: XX(s0 - 1.5), y1: YY(L(s0) - 1.5 * sl), x2: XX(s0 + 1.5), y2: YY(L(s0) + 1.5 * sl), stroke: PURPLE, "stroke-width": 2, "stroke-dasharray": "6 4" }); el("circle", { cx: XX(s0), cy: YY(L(s0)), r: 6, fill: PURPLE, stroke: "#fff", "stroke-width": 1.5 });
      mid(210, 28, "Loss when only the score of the true class " + NAMES[k] + " moves", 14, INK, 1); mid(226, 390, "score of class " + NAMES[k], 12.5); mid(226, 48, "dashed: the slope ŷ − 1 " + rel(sl, 3), 12, PURPLE);
    },
    jac: function () {
      var q = softmax(sc), J = jacobian(q), S = 88, x0 = 98, y0 = 92; mid(210, 26, "How much ŷ changes per point of score", 14, INK, 1);
      [0, 1, 2].forEach(function (j) { mid(x0 + S * (j + 0.5), y0 - 12, "raise o_" + NAMES[j], 12, COL[j], j === show.j); txt(x0 - 10, y0 + S * (j + 0.5) + 4, "ŷ_" + NAMES[j], { "text-anchor": "end", "font-size": 13, "font-weight": 700, fill: COL[j] });
        [0, 1, 2].forEach(function (k) { var v = J[k][j], a = Math.min(1, Math.abs(v) / 0.25); el("rect", { x: x0 + S * j + 1, y: y0 + S * k + 1, width: S - 2, height: S - 2, fill: v > 0 ? "rgba(180,35,24," + 0.75 * a + ")" : "rgba(29,78,216," + 0.75 * a + ")", stroke: GRID }); txt(x0 + S * (j + 0.5), y0 + S * (k + 0.5) + 5, f(v), { "text-anchor": "middle", "font-size": 14, "font-weight": 700, fill: INK, class: "sm-lab" }); }); });
      el("rect", { x: x0 + S * show.j - 1, y: y0 - 2, width: S + 2, height: 3 * S + 4, fill: "none", stroke: PURPLE, "stroke-width": 3, rx: 4 }); mid(210, y0 + 3 * S + 26, "Every column adds up to 0: what one class wins, the others lose.", 12.5, PURPLE);
    },
    chain: function () {
      var q = softmax(sc), e = q.map(function (v, k) { return v - (k === yT ? 1 : 0); }), on = Math.min(4, Math.floor(rev * 9) + 1), bk = rev >= 1 ? 3 : Math.max(0, Math.floor(rev * 9) - 4), xs = [8, 100, 205, 322], wd = [66, 80, 92, 90];
      mid(210, 28, "Point x = (2, 1), true class " + NAMES[yT], 14, INK, 1);
      [["input x", ["2", "1"]], ["scores o", sc.map(function (v) { return f(v, 2); })], ["softmax ŷ", q.map(function (v) { return f(v, 3); })], ["loss ℓ", [f(-Math.log(q[yT]), 3)]]].forEach(function (b, i) {
        var y = i < on; box(xs[i], 52, wd[i], 98, y); mid(xs[i] + wd[i] / 2, 70, b[0], 12);
        if (y) b[1].forEach(function (v, k) { mid(xs[i] + wd[i] / 2, (b[1].length === 1 ? 112 : b[1].length === 2 ? 98 : 92) + 22 * k, v, 14, i === 1 || i === 2 ? COL[k] : INK, 1); });
        if (i) mid((xs[i - 1] + wd[i - 1] + xs[i]) / 2, 105, "→", 16, y ? COL[1] : "#cbd2d9");
      });
      [[2, "∂ℓ/∂ŷ = −y/ŷ", q.map(function (v, k) { return k === yT ? f(-1 / v, 3) : "0"; })], [1, "∂ℓ/∂o = ŷ − y", e.map(function (v) { return f(v, 3); })]].forEach(function (b, i) {
        if (i >= bk) return; var x = xs[b[0]], w = wd[b[0]]; box(x, 186, w, 98, true, COL[0]); mid(x + w / 2, 204, b[1], 10.5); b[2].forEach(function (v, k) { mid(x + w / 2, 226 + 22 * k, v, 14, COL[0], 1); });
        mid(b[0] === 2 ? 312 : 194, 240, "←", 16, COL[0]);
      });
      if (bk >= 3) { box(8, 306, 404, 74, true, COL[0]); mid(210, 325, "∂ℓ/∂W: input × (ŷ − y), one column per class", 12); XSTAR.forEach(function (v, j) { txt(20, 347 + 22 * j, "x" + "₁₂"[j] + " = " + v, { "font-size": 13, fill: INK }); e.forEach(function (u, k) { mid(150 + 95 * k, 347 + 22 * j, f(v * u, 3), 14, COL[0], 1); }); }); }
      mid(210, 402, "blue: forward, from the input to the loss.   red: backward", 11.5, MUTED);
    },
    digits: function () {
      if (!DIG) { mid(210, 200, digErr ? "The images could not be loaded." : "Loading the images …", 14, MUTED); return; }
      var R = digitRun(), F1 = R[Math.min(R.length - 1, Math.floor(rev * R.length))];
      mid(210, 24, "The weights of the ten classes, drawn as pictures", 14, INK, 1); el("image", { href: tplURL(F1), x: 5, y: 40, width: 410, height: 192 });
      var last = R[R.length - 1], XX = function (t) { return 46 + t / last.t * 360; }, YY = function (L) { return 372 - L / 2.4 * 118; };
      [0, 1, 2].forEach(function (v) { el("line", { x1: 46, x2: 406, y1: YY(v), y2: YY(v), stroke: GRID }); txt(40, YY(v) + 4, v, { "text-anchor": "end", "font-size": 11, fill: MUTED }); }); [0, 200, 400, 600, 800].forEach(function (v) { mid(XX(v), 386, v, 11, MUTED); });
      [["tr", COL[1]], ["te", AMBER]].forEach(function (s) { var D = ""; R.forEach(function (r) { if (r.t <= F1.t) D += (D ? "L" : "M") + XX(r.t).toFixed(1) + "," + YY(r[s[0]].L).toFixed(1); }); el("path", { d: D, fill: "none", stroke: s[1], "stroke-width": 2.4 }); });
      txt(404, 262, "step " + F1.t + ":  training loss " + F1.tr.L.toFixed(3) + ", " + (100 * F1.tr.acc).toFixed(1) + "% right", { "text-anchor": "end", "font-size": 12, "font-weight": 700, fill: COL[1], class: "sm-lab" }); txt(404, 279, "test loss " + F1.te.L.toFixed(3) + ", " + (100 * F1.te.acc).toFixed(1) + "% right", { "text-anchor": "end", "font-size": 12, "font-weight": 700, fill: AMBER, class: "sm-lab" });
      mid(226, 402, "step", 12);
    },
    why: function () {
      if (!DIG) { mid(210, 200, digErr ? "The images could not be loaded." : "Loading the images …", 14, MUTED); return; }
      var w = whyOf(show.img); el("image", { href: whyURL(w), x: 5, y: 10, width: 410, height: 159 }); probBars(svg, w.q, 420, 205, 380, w.y);
      mid(210, 192, w.y >= 0 ? "probabilities; the true digit is " + w.y : "probabilities", 13, INK, 1);
    },
  };
  function drawPlot() {
    while (svg.firstChild) svg.removeChild(svg.firstChild);
    var lg = app.querySelector("#sm-legend"); drawSide();
    if (DRAW[show.view]) { DRAW[show.view](); lg.innerHTML = show.view === "digits" ? '<span><i style="background:' + COL[1] + '"></i>training images</span><span><i style="background:' + AMBER + '"></i>test images</span>' : ""; return; }
    if (show.view === "bars") drawBars(); else drawPoints();
    if (show.view === "bars") { lg.innerHTML = [0, 1, 2].map(function (k) { return '<span><i class="sq" style="background:' + COL[k] + '"></i>class ' + NAMES[k] + "</span>"; }).join("") + '<span class="st-hint">Change the scores under <em>Drag the scores</em>.</span>'; return; }
    var which = show.train ? "the model during training" : show.model === "guess" ? "first guess" : show.model === "train1" ? "after one step from zero" : show.model === "fit" ? (F && F.sep ? "after 3,000 steps (no finite best fit)" : "trained (maximum likelihood)") : "the model of Train it yourself";
    lg.innerHTML = [0, 1, 2].map(function (k) { return '<span><i class="sq" style="background:' + COL[k] + '"></i>class ' + NAMES[k] + "</span>"; }).join("") +
      '<span>regions: ' + which + '</span><span><i class="sq" style="background:#fff;border:2px solid #111"></i>misclassified</span>' +
      (show.walls ? '<span><i style="background:' + INK + '"></i>o<sub>j</sub> = o<sub>k</sub></span>' : "") +
      "";
  }
  var side = app.querySelector("#sm-side");
  function drawSide() {                   // loss and number of correct points while the regions move
    while (side.firstChild) side.removeChild(side.firstChild); side.style.display = show.train ? "" : "none"; if (!show.train) return;
    var FR = trainedFor().FR, now = trainFrame(), T = Math.max(2, FR[FR.length - 1].t + 1), n = data.length, lo = Math.min(FR[FR.length - 1].L, 1), lo0 = Math.max(0, lo - 0.1), XX = function (t) { return 46 + Math.log(t + 1) / Math.log(T || 2) * 362; }, YL = function (L) { return 88 - (L - lo0) / (1.15 - lo0) * 70; }, YA = function (k) { return 168 - k / n * 60; };
    [[16, 88, "loss"], [106, 168, "right"]].forEach(function (a) { el("rect", { x: 46, y: a[0], width: 362, height: a[1] - a[0], fill: "#fcfcfd", stroke: "#cbd2d9" }, side); txt(12, (a[0] + a[1]) / 2, a[2], { "text-anchor": "middle", "font-size": 11.5, fill: INK, transform: "rotate(-90 12 " + (a[0] + a[1]) / 2 + ")" }, side); });
    [1, 10, 100, 1000, 10000].forEach(function (v) { if (v < T) txt(XX(v), 181, v, { "text-anchor": "middle", "font-size": 10.5, fill: MUTED }, side); });
    [[YL(1.0986), "1.10"], [YL(lo), f(lo, 2)], [YA(n) + 4, n], [YA(0), 0]].forEach(function (a) { txt(42, a[0] + 3, a[1], { "text-anchor": "end", "font-size": 10, fill: MUTED }, side); });
    var a = "", b = ""; FR.forEach(function (r) { if (r.t > now.t) return; a += (a ? "L" : "M") + XX(r.t).toFixed(1) + "," + YL(Math.min(1.15, r.L)).toFixed(1); b += b ? "H" + XX(r.t).toFixed(1) + "V" + YA(r.ok).toFixed(1) : "M" + XX(r.t).toFixed(1) + "," + YA(r.ok).toFixed(1); });
    el("path", { d: a, fill: "none", stroke: AMBER, "stroke-width": 2.4 }, side); el("path", { d: b, fill: "none", stroke: COL[1], "stroke-width": 2.4 }, side);
    txt(402, 32, "step " + now.t + ": loss " + now.L.toFixed(4), { "text-anchor": "end", "font-size": 12, "font-weight": 700, fill: AMBER, class: "sm-lab" }, side); txt(402, 160, now.ok + " of " + n + " right", { "text-anchor": "end", "font-size": 12, "font-weight": 700, fill: COL[1], class: "sm-lab" }, side); txt(227, 189, "training step (log scale)", { "text-anchor": "middle", "font-size": 10.5, fill: INK }, side);
  }

  /* ---------- the digits: pictures and explanations ---------- */
  var DIG = null, digErr = false, DM = digitModel(), DH = [], RUN = null, dtm = null;
  function loadDigits() {
    var im = new Image(); im.onerror = function () { digErr = true; drawDigits(); if (cur_) apply(); };
    im.onload = function () {
      var c = document.createElement("canvas"); c.width = im.width; c.height = im.height; var x = c.getContext("2d", { willReadFrequently: true }); x.drawImage(im, 0, 0); var p = x.getImageData(0, 0, c.width, c.height).data, y = window.SOFTMAX_DIGIT_LABELS, N = y.length, X = new Float64Array(N * ND);
      for (var i = 0; i < N; i++) for (var j = 0; j < ND; j++) X[i * ND + j] = Math.round(p[4 * ((Math.floor(i / 100) * 14 + Math.floor(j / 14)) * im.width + (i % 100) * 14 + j % 14)] / 17) / 15;
      var Y = y.split("").map(Number); DIG = { X: X.subarray(0, 4000 * ND), y: Y.slice(0, 4000), Xt: X.subarray(4000 * ND), yt: Y.slice(4000) };
      drawDigits(); if (cur_) apply(); if (ready) ready();
    };
    im.src = "softmax-digits.png";
  }
  var ready = null;
  function snap(M) { return { t: M.t, W: M.W.slice(), b: M.b.slice(), tr: digitEval(M, DIG.X, DIG.y), te: digitEval(M, DIG.Xt, DIG.yt) }; }
  function digitRun() {                   // the run of the steps: learning rate 0.5, 20 epochs, with 30 snapshots
    if (RUN) return RUN; var M = digitModel(), at = {}; for (var i = 0; i <= 29; i++) at[Math.round(800 * Math.pow(i / 29, 2))] = 1;
    RUN = [snap(M)]; while (M.t < 800) { digitStep(M, DIG.X, DIG.y, 0.5, 100); if (at[M.t]) RUN.push(snap(M)); } return RUN;
  }
  function paint(ctx, V, off, st, x, y, s, mx, grey) { for (var j = 0; j < ND; j++) { var v = V[off + j * st] / mx, a = Math.min(1, Math.abs(v)); ctx.fillStyle = grey ? "rgb(" + [0, 0, 0].map(function () { return Math.round(255 - 235 * a); }).join(",") + ")" : v > 0 ? "rgb(" + Math.round(255 - 75 * a) + "," + Math.round(255 - 220 * a) + "," + Math.round(255 - 231 * a) + ")" : "rgb(" + Math.round(255 - 226 * a) + "," + Math.round(255 - 177 * a) + "," + Math.round(255 - 39 * a) + ")"; ctx.fillRect(x + (j % 14) * s, y + Math.floor(j / 14) * s, s, s); } ctx.strokeStyle = "#cbd2d9"; ctx.lineWidth = 1; ctx.strokeRect(x - 0.5, y - 0.5, 14 * s + 1, 14 * s + 1); }
  function amax(V) { var m = 0; for (var i = 0; i < V.length; i++) m = Math.max(m, Math.abs(V[i])); return m || 1; }
  function templates(c, M) { var x = c.getContext("2d"), m = Math.max(0.05, 0.75 * amax(M.W)); x.fillStyle = "#fff"; x.fillRect(0, 0, c.width, c.height); x.font = "700 13px system-ui, sans-serif"; x.textAlign = "center"; for (var k = 0; k < 10; k++) { var px = 7 + (k % 5) * 69, py = 18 + Math.floor(k / 5) * 82; paint(x, M.W, k, KD, px, py, 4, m * 1.0001); x.fillStyle = INK; x.fillText(k, px + 28, py - 5); } }
  function hi(w, h) { var c = document.createElement("canvas"); c.width = w; c.height = h; return c; }
  var tplC = {}; function tplURL(M) { if (!tplC[M.t]) { var c = hi(350, 164); templates(c, M); tplC[M.t] = c.toDataURL(); } return tplC[M.t]; }
  function explain(M, X, i, y) {
    var o = digitScores(M, X, i), q = softmax(o), k = argmax(q), x = Array.prototype.slice.call(X, i * ND, (i + 1) * ND), w = [], e = []; for (var j = 0; j < ND; j++) { w.push(M.W[j * KD + k]); e.push(w[j] * x[j]); }
    return { o: o, q: q, k: k, y: y, x: x, w: w, e: e, b: M.b[k], M: M };
  }
  function whyPaint(c, w) { var x = c.getContext("2d"); x.fillStyle = "#fff"; x.fillRect(0, 0, 340, 132); x.font = "12px system-ui, sans-serif"; x.textAlign = "center"; x.fillStyle = INK; ["what it sees", "× weights of " + w.k, "= evidence for " + w.k].forEach(function (s, i) { x.fillText(s, 55 + 115 * i, 14); }); paint(x, w.x, 0, 1, 6, 24, 7, 1, true); paint(x, w.w, 0, 1, 121, 24, 7, Math.max(0.05, 0.75 * amax(w.M.W))); paint(x, w.e, 0, 1, 236, 24, 7, Math.max(0.05, 0.75 * amax(w.M.W))); }
  function whyURL(w) { var c = hi(340, 132); whyPaint(c, w); return c.toDataURL(); }
  function probBars(s, q, W, top, bot, y) { var bw = (W - 20) / 10; q.forEach(function (v, k) { var x = 10 + k * bw, h = v * (bot - top - 34); el("rect", { x: x + 3, y: bot - 18 - h, width: bw - 6, height: Math.max(0.6, h), rx: 2, fill: k === argmax(q) ? AMBER : "#94a3b8" }, s); txt(x + bw / 2, bot - 22 - h, v < 0.005 ? "<0.01" : v > 0.995 ? ">0.99" : v.toFixed(2), { "text-anchor": "middle", "font-size": 10.5, fill: INK }, s); txt(x + bw / 2, bot - 4, k, { "text-anchor": "middle", "font-size": 13, "font-weight": k === y ? 700 : 400, fill: k === y ? COL[2] : INK }, s); }); }
  var SHAPES = { x: [[[50, 50], [170, 170]], [[170, 50], [50, 170]]], house: [[[50, 180], [50, 100], [112, 45], [174, 100], [174, 180], [50, 180]]], smile: [[[80, 70], [80, 90]], [[145, 70], [145, 90]], [[60, 130], [85, 160], [112, 168], [140, 160], [165, 130]]], blank: [] };
  function rasterize(lines) { var c = hi(224, 224), x = c.getContext("2d"); x.fillStyle = "#000"; x.fillRect(0, 0, 224, 224); x.strokeStyle = "#fff"; x.lineWidth = 18; x.lineCap = x.lineJoin = "round"; lines.forEach(function (l) { x.beginPath(); l.forEach(function (p, i) { if (i) x.lineTo(p[0], p[1]); else x.moveTo(p[0], p[1]); }); x.stroke(); }); return x.getImageData(0, 0, 224, 224).data; }
  function fromRGBA(d) { var p = new Float64Array(224 * 224); for (var i = 0; i < p.length; i++) p[i] = d[4 * i] / 255; return prep(p, 224); }
  var mistakes = null;
  function whyOf(v) {
    var M = digitRun(); M = M[M.length - 1];
    if (v === "bad") { if (!mistakes) { mistakes = []; for (var i = 0; i < 1000; i++) { var q = softmax(digitScores(M, DIG.Xt, i)), a = argmax(q); if (a !== DIG.yt[i]) mistakes.push(i); } } return explain(M, DIG.Xt, mistakes[0], DIG.yt[mistakes[0]]); }
    return SHAPES[v] ? explain(M, fromRGBA(rasterize(SHAPES[v])), 0, -1) : explain(M, DIG.Xt, v, DIG.yt[v]);
  }
  function whyText(v) { if (!DIG) return ""; var w = whyOf(v), s = w.e.reduce(function (a, b) { return a + b; }, 0), kd = StepperUtil.digits([s, w.b], 2, 2, function (z) { return z[0] + z[1]; }); return "Answer <b>" + w.k + "</b> with probability " + f(w.q[w.k], 3) + (w.y >= 0 ? (w.y === w.k ? " (right)" : " (wrong, it is a " + w.y + ")") : "") + ". Score: " + minus(f(s, kd)) + (w.b < 0 ? " − " : " + ") + f(Math.abs(w.b), kd) + " ≈ " + minus(f(s + w.b, 2)) + "."; }

  /* ---------- the digits lab ---------- */
  var pad = app.querySelector("#sm-draw"), pctx = pad.getContext("2d", { willReadFrequently: true }), padX = new Float64Array(ND), padY = -1, inked = false;
  function drawDigits() {
    templates(app.querySelector("#sm-tpl"), DM); var stat = app.querySelector("#sm-dstat");
    if (!DIG) { stat.textContent = digErr ? "The images could not be loaded." : "Loading the images …"; return; }
    if (!DH.length || DH[DH.length - 1].t !== DM.t) DH.push({ t: DM.t, tr: digitEval(DM, DIG.X, DIG.y), te: digitEval(DM, DIG.Xt, DIG.yt) });
    var h = DH[DH.length - 1]; stat.innerHTML = "Step " + h.t + " (epoch " + f(h.t / 40, 3) + "): training loss <b>" + h.tr.L.toFixed(3) + "</b>, " + (100 * h.tr.acc).toFixed(1) + "% right &nbsp;·&nbsp; test loss <b>" + h.te.L.toFixed(3) + "</b>, " + (100 * h.te.acc).toFixed(1) + "% right" + (h.t ? "" : "<br>Untrained: every digit gets 10%. Press ▶ Train.");
    var c = app.querySelector("#sm-dcurve"); while (c.firstChild) c.removeChild(c.firstChild); el("rect", { x: 34, y: 10, width: 298, height: 118, fill: "#fcfcfd", stroke: "#cbd2d9" }, c); txt(170, 146, "step (blue: training loss, orange: test loss)", { "text-anchor": "middle", "font-size": 10.5, fill: INK }, c);
    var T = Math.max(1, h.t), ym = Math.max(2.4, Math.min(6, Math.max.apply(null, DH.map(function (r) { return r.te.L; })))); [0, 1, 2].forEach(function (v) { txt(30, 128 - v / ym * 118 + 4, v, { "text-anchor": "end", "font-size": 10, fill: MUTED }, c); }); txt(332, 140, h.t, { "text-anchor": "end", "font-size": 10, fill: MUTED }, c);
    [["tr", COL[1]], ["te", AMBER]].forEach(function (s) { el("path", { d: DH.map(function (r, i) { return (i ? "L" : "M") + (34 + r.t / T * 298).toFixed(1) + "," + (128 - Math.min(ym, r[s[0]].L) / ym * 118).toFixed(1); }).join(""), fill: "none", stroke: s[1], "stroke-width": 2 }, c); });
    drawGuess();
  }
  function drawGuess() {
    var s = app.querySelector("#sm-dbars"), o = app.querySelector("#sm-dout"), wc = app.querySelector("#sm-what"); while (s.firstChild) s.removeChild(s.firstChild);
    if (!inked) { o.textContent = "Draw one large digit with the mouse or a finger."; wc.style.display = "none"; return; }
    var w = explain(DM, padX, 0, padY); probBars(s, w.q, 340, 0, 150, padY); wc.style.display = ""; whyPaint(wc, w);
    o.innerHTML = DM.t ? "The model says <b>" + w.k + "</b> with probability " + f(w.q[w.k], 3) + (padY >= 0 ? (padY === w.k ? " (right)." : " (wrong: it is a " + padY + ").") : ".") : "Not trained yet: all ten digits get 10%. Press <b>▶ Train 20 epochs</b>.";
  }
  function clearPad() { pctx.fillStyle = "#000"; pctx.fillRect(0, 0, 224, 224); inked = false; padY = -1; drawGuess(); }
  function dTrain(n) { clearTimeout(dtm); if (!DIG) return; var goal = DM.t + n, eta = parseFloat(app.querySelector("#sm-deta").value); (function tick() { var k = n === 1 ? 1 : DM.t < 40 ? 2 : 20; while (k-- > 0 && DM.t < goal) digitStep(DM, DIG.X, DIG.y, eta, 100); drawDigits(); if (DM.t < goal) dtm = setTimeout(tick, 60); })(); }
  app.querySelector("#sm-dtrain").addEventListener("click", function () { dTrain(800); }); app.querySelector("#sm-dstep").addEventListener("click", function () { dTrain(1); });
  function dReset() { clearTimeout(dtm); DM = digitModel(); DH = []; drawDigits(); }
  app.querySelector("#sm-dzero").addEventListener("click", dReset); app.querySelector("#sm-deta").addEventListener("change", dReset);
  app.querySelector("#sm-clear").addEventListener("click", clearPad);
  function showTest(i) { padY = DIG.yt[i]; padX = DIG.Xt.slice(i * ND, (i + 1) * ND); inked = true; for (var j = 0; j < ND; j++) { var g = Math.round(255 * padX[j]); pctx.fillStyle = "rgb(" + g + "," + g + "," + g + ")"; pctx.fillRect((j % 14) * 16, Math.floor(j / 14) * 16, 16, 16); } drawGuess(); }
  app.querySelector("#sm-rand").addEventListener("click", function () { if (DIG) showTest(Math.floor(Math.random() * 1000)); });
  app.querySelector("#sm-wrong").addEventListener("click", function () { if (!DIG) return; if (!DM.t) { app.querySelector("#sm-dout").textContent = "Train the model first."; return; } var i = Math.floor(Math.random() * 1000); for (var k = 0; k < 1000; k++, i = (i + 1) % 1000) if (argmax(digitScores(DM, DIG.Xt, i)) !== DIG.yt[i]) { showTest(i); return; } });
  var pen = null;
  function padPt(ev) { var r = pad.getBoundingClientRect(); return [(ev.clientX - r.left) / r.width * 224, (ev.clientY - r.top) / r.height * 224]; }
  pad.addEventListener("pointerdown", function (ev) { ev.preventDefault(); if (padY >= 0) clearPad(); try { pad.setPointerCapture(ev.pointerId); } catch (e) { /* synthetic event */ } pen = padPt(ev); ink(pen); });
  pad.addEventListener("pointermove", function (ev) { if (pen) ink(padPt(ev)); });
  ["pointerup", "pointercancel"].forEach(function (n) { pad.addEventListener(n, function () { pen = null; }); });
  function ink(p) { pctx.strokeStyle = "#fff"; pctx.lineWidth = 18; pctx.lineCap = pctx.lineJoin = "round"; pctx.beginPath(); pctx.moveTo(pen[0], pen[1]); pctx.lineTo(p[0], p[1] + 0.01); pctx.stroke(); pen = p; inked = true; padX = fromRGBA(pctx.getImageData(0, 0, 224, 224).data); drawGuess(); }

  /* ---------- the "Drag the scores" panel ---------- */
  var sO = [0, 1, 2].map(function (k) { return app.querySelector("#sm-o" + k); }), sT = app.querySelector("#sm-T"), sY = app.querySelector("#sm-y");
  function tFromSlider(v) { return parseFloat((0.1 * Math.pow(10, v / 50)).toPrecision(2)); }       // 0.1 ... 10
  function sliderFromT(t) { return Math.round(50 * Math.log10(t / 0.1)); }
  function drawScores() {
    sO.forEach(function (s, k) { s.value = sc[k]; app.querySelector("#sm-o" + k + "v").textContent = minus(f(sc[k], 2)); });
    if (tFromSlider(+sT.value) !== Temp) sT.value = sliderFromT(Temp);   // leave the slider alone if it already shows this value
    var add1 = app.querySelector("#sm-add1"); add1.disabled = Math.max.apply(null, sc) > 4 + 1e-9; add1.title = add1.disabled ? "The largest score would leave its slider (at most 5)." : "";
    app.querySelector("#sm-Tv").textContent = f(Temp, 2); sY.value = yT;
    var q = softmax(sc, Temp), s = app.querySelector("#sm-sbars"); while (s.firstChild) s.removeChild(s.firstChild);
    var W = 340, H = 170, half = W / 2;
    [["probabilities ŷ (T = " + f(Temp, 2) + ")", q, 0, 1, 0], ["ŷ − y", q.map(function (v, k) { return v - (k === yT ? 1 : 0); }), -1, 1, half]].forEach(function (G) {
      var x0 = G[4] + 8, w = half - 16, top = 30, bot = H - 26, Yv = function (v) { return bot - (v - G[2]) / (G[3] - G[2]) * (bot - top); };
      txt(x0 + w / 2, 14, G[0], { "text-anchor": "middle", "font-size": 11, fill: INK, "font-weight": 700 }, s);
      el("line", { x1: x0, x2: x0 + w, y1: Yv(0), y2: Yv(0), stroke: "#9aa5b1" }, s);
      G[1].forEach(function (v, k) {
        var bx = x0 + k * w / 3 + 6, bw = w / 3 - 12, y1 = Yv(Math.max(0, v)), y2 = Yv(Math.min(0, v));
        el("rect", { x: bx, y: y1, width: bw, height: Math.max(0.5, y2 - y1), fill: COL[k], opacity: 0.85, rx: 2 }, s);
        txt(bx + bw / 2, v >= 0 ? y1 - 3 : y2 + 11, f(v, 3), { "text-anchor": "middle", "font-size": 10, fill: INK }, s);
        txt(bx + bw / 2, H - 8, NAMES[k], { "text-anchor": "middle", "font-size": 11, fill: COL[k], "font-weight": 700 }, s);
      });
    });
    app.querySelector("#sm-sstat").innerHTML = "ŷ ≈ " + rel(q, 4).slice(2) + " &nbsp;·&nbsp; loss −log ŷ<sub>" + NAMES[yT] + "</sub> " + rel(-Math.log(q[yT])) +
      (Temp !== 1 ? "<br>At T = 1: ŷ ≈ " + rel(softmax(sc), 4).slice(2) : "");
  }
  function scoresChanged() { drawScores(); stepper.refresh(); }
  sO.forEach(function (s, k) { s.addEventListener("input", function () { sc[k] = parseFloat(s.value); scoresChanged(); }); });
  sT.addEventListener("input", function () { Temp = tFromSlider(parseFloat(sT.value)); scoresChanged(); });
  sY.addEventListener("change", function () { yT = parseInt(sY.value, 10); scoresChanged(); });
  app.querySelector("#sm-add1").addEventListener("click", function () { sc = sc.map(function (v) { return r1(v + 1); }); scoresChanged(); });
  app.querySelector("#sm-sreset").addEventListener("click", function () { sc = SC0.slice(); yT = YSTAR; Temp = 1; scoresChanged(); });

  /* ---------- the "Train it yourself" panel ---------- */
  var sE = app.querySelector("#sm-eta"), ETA = 0.5, train = null, cur = zeroModel(useSq ? 3 : 2);
  function etaFromSlider(v) { return parseFloat((0.02 * Math.pow(10, v / 50)).toPrecision(2)); }        // 0.02 ... 2
  function sliderFromEta(e) { return Math.round(50 * Math.log10(e / 0.02)); }
  function drawTrain() {
    if (etaFromSlider(+sE.value) !== ETA) sE.value = sliderFromEta(ETA); app.querySelector("#sm-etav").textContent = f(ETA, 3);
    app.querySelector("#sm-undo").disabled = !undo.length;
    var n = data.length, s = "There are no points yet. Tap the picture to add some.", best = app.querySelector("#sm-best"); best.disabled = !F || F.sep; best.title = best.disabled ? "There is no finite best fit for these points." : "";
    if (n) {
      var Lc = loss(data, cur, useSq); s = "Current model: loss <b>" + (Lc > 0 && Lc < 5e-5 ? "&lt; 0.0001" : f(Lc)) + "</b>, " + Math.round(accuracy(data, cur, useSq) * n) + " of " + n + " right";
      if (F && !F.sep) s += " &nbsp;·&nbsp; best possible loss " + f(F.L);
      else s += " &nbsp;·&nbsp; no finite best fit" + (F ? "" : ": it needs points of at least two classes");
      if (train) { var last = train.path[train.path.length - 1]; s += "<br>Gradient descent (η = " + f(ETA, 3) + "): " + (train.status === "converged" ? "stopped after " + steps(last.t) : train.status === "diverged" ? "diverged after " + steps(last.t) : train.status !== "max" ? steps(last.t) + " so far" : jumps(train.path) ? steps(last.t) + "; the loss jumps up and down, the learning rate is too large" : "stopped at the limit of " + steps(last.t) + "; the gradient is not yet close to zero") + "."; }
    }
    app.querySelector("#sm-tstat").innerHTML = s;
    var c = app.querySelector("#sm-curve"); while (c.firstChild) c.removeChild(c.firstChild);
    var W = 340, H = 150, ml = 34, mb = 22, mt = 10, mr = 8;
    el("rect", { x: ml, y: mt, width: W - ml - mr, height: H - mt - mb, fill: "#fcfcfd", stroke: "#cbd2d9" }, c);
    txt(W / 2, H - 4, "step", { "text-anchor": "middle", "font-size": 10.5, fill: INK }, c);
    txt(10, (mt + H - mb) / 2, "loss", { "text-anchor": "middle", "font-size": 10.5, fill: INK, transform: "rotate(-90 10 " + (mt + H - mb) / 2 + ")" }, c);
    if (!train || train.path.length < 2) { txt(W / 2, H / 2, "Press One step or ▶ Train to see the loss", { "text-anchor": "middle", "font-size": 11, fill: MUTED }, c); return; }
    var P = train.path, T = P.length - 1, Lmax = Math.max(P[0].L, Math.log(3)), Lmin = F && !F.sep ? Math.min(F.L, P[T].L) : 0;
    Lmin = Math.max(0, Lmin - 0.05 * (Lmax - Lmin));
    function xx(t) { return ml + t / T * (W - ml - mr); } function yy(L) { return H - mb - (Math.min(Lmax, L) - Lmin) / (Lmax - Lmin || 1) * (H - mt - mb); }
    var d = "", stride = Math.max(1, Math.floor(P.length / 300));
    for (var i = 0; i < P.length; i += stride) d += (d ? "L" : "M") + xx(P[i].t).toFixed(1) + "," + yy(P[i].L).toFixed(1);
    d += "L" + xx(P[T].t).toFixed(1) + "," + yy(P[T].L).toFixed(1);
    if (F && !F.sep) { el("line", { x1: ml, x2: W - mr, y1: yy(F.L), y2: yy(F.L), stroke: COL[2], "stroke-dasharray": "4 3" }, c); txt(W - mr - 4, yy(F.L) - 4, "best " + f(F.L, 3), { "text-anchor": "end", "font-size": 10, fill: COL[2] }, c); }
    el("path", { d: d, fill: "none", stroke: AMBER, "stroke-width": 2 }, c);
    txt(ml - 4, yy(Lmax) + 4, (P.some(function (q) { return q.L > Lmax + 1e-9; }) ? "≥ " : "") + f(Lmax, 2), { "text-anchor": "end", "font-size": 9.5, fill: MUTED }, c); txt(ml - 4, yy(Lmin) + 4, f(Lmin, 2), { "text-anchor": "end", "font-size": 9.5, fill: MUTED }, c);
    txt(W - mr, H - mb + 12, T, { "text-anchor": "end", "font-size": 9.5, fill: MUTED }, c);
  }
  var mine = app.querySelector("#sm-mine"), ltm = null;
  function drawMine() { var s0 = svg, sh = show; svg = mine; while (mine.firstChild) mine.removeChild(mine.firstChild); show = { view: "points" }; clipId = "sm-clip2"; drawPoints(); clipId = "sm-clip"; svg = s0; show = sh; }
  function setModel(M) { cur = M; drawTrain(); drawMine(); }
  function trainTo(nn) {
    clearTimeout(ltm);
    var c0 = train ? train.path.length - 1 : 0, S = {}, full = run(data, useSq, ETA, nn === "conv" ? "conv" : c0 + nn), N = full.path.length - 1;
    function done() { train = full; setModel(full.M); }
    if (N - c0 < 3) { done(); return; }
    var want = {}, at = []; for (var q = 0; q <= 40; q++) { var k = c0 + Math.round(Math.exp(q / 40 * Math.log(N - c0))); if (!want[k]) { want[k] = 1; at.push(k); } }
    run(data, useSq, ETA, N, function (t, M) { if (want[t]) S[t] = { W: M.W.map(function (r) { return r.slice(); }), b: M.b.slice() }; });
    var i = 0; (function tick() { if (i >= at.length || !S[at[i]]) { done(); return; } train = { path: full.path.slice(0, at[i] + 1), status: "running" }; setModel(S[at[i]]); i++; ltm = setTimeout(tick, 70); })();
  }
  function toZero() { clearTimeout(ltm); train = null; setModel(zeroModel(useSq ? 3 : 2)); }
  sE.addEventListener("input", function () { ETA = etaFromSlider(parseFloat(sE.value)); toZero(); });
  app.querySelector("#sm-step").addEventListener("click", function () { trainTo(1); });
  app.querySelector("#sm-100").addEventListener("click", function () { trainTo(100); });
  app.querySelector("#sm-conv").addEventListener("click", function () { train = null; trainTo("conv"); });
  app.querySelector("#sm-best").addEventListener("click", function () { clearTimeout(ltm); if (F && !F.sep) { train = null; setModel(F.M); } });
  app.querySelector("#sm-zero").addEventListener("click", toZero);
  app.querySelector("#sm-sq").addEventListener("change", function () { useSq = this.checked; changedData(); });

  /* ---------- events ---------- */
  function changedData() { stepper.refresh(); toZero(); }
  function svgPt(ev) { var r = mine.getBoundingClientRect(); return [(ev.clientX - r.left) / r.width * PW, (ev.clientY - r.top) / r.height * PH]; }
  mine.addEventListener("pointerdown", function (ev) {
    if (!app.querySelector("#sm-add").checked) return;
    ev.preventDefault();
    var p = svgPt(ev); if (p[0] < X(D0) || p[0] > X(D1) || p[1] < Y(D1) || p[1] > Y(D0)) return;
    undo.push(JSON.stringify(data));
    data.push([r1(invX(p[0])), r1(invY(p[1])), parseInt(app.querySelector("#sm-cls").value, 10)]);
    changedData();
  });
  sel.addEventListener("change", function () { loadPreset(sel.value); });
  app.querySelector("#sm-undo").addEventListener("click", function () { if (undo.length) { data = JSON.parse(undo.pop()); changedData(); } });
  app.querySelector("#sm-reset").addEventListener("click", function () { loadPreset(dataKey); });
  card.addEventListener("click", function (ev) { var t = ev.target.closest("[data-go]"); if (!t) return; var k = t.getAttribute("data-go"); useSq = k === "rings2"; app.querySelector("#sm-sq").checked = useSq; loadPreset(k.replace("2", "")); });
  function loadPreset(k) { dataKey = k; sel.value = k; undo = []; data = PRESETS[k].make(); changedData(); }

  /* ---------- running a step ---------- */
  var rev = 1, tm = null, cur_ = null, pick = null, ctl = app.querySelector("#sm-ctl"), out = app.querySelector("#sm-out");
  function play() { clearTimeout(tm); var t0 = Date.now(), dur = show.anim; if (!dur) { rev = 1; drawPlot(); return; } (function tick() { rev = Math.min(1, (Date.now() - t0) / dur); drawPlot(); if (rev < 1) tm = setTimeout(tick, 50); })(); }
  function apply() {
    show = typeof cur_.show === "function" ? cur_.show(pick) : cur_.show || {};
    var c = cur_.ctl, h = "";
    if (c && c.vals) h += "<span>" + c.label + ":</span>" + c.vals.map(function (v, k) { return '<button type="button" data-k="' + k + '"' + (v[0] === pick ? ' class="on"' : "") + ">" + v[1] + "</button>"; }).join("");
    if (c && c.again) h += '<button type="button" data-k="again">' + c.again + "</button>";
    ctl.innerHTML = h; out.innerHTML = cur_.read ? minus(cur_.read(pick)) : ""; play();
  }
  ctl.addEventListener("click", function (ev) { var b = ev.target.closest("button"); if (!b) return; stepper.stop(); if (b.getAttribute("data-k") !== "again") pick = cur_.ctl.vals[+b.getAttribute("data-k")][0]; if (cur_.ctl.setsClass) { yT = pick; scoresChanged(); return; } apply(); });

  var stepper = Stepper({
    bar: app.querySelector("#sm-bar"), card: card,
    phases: [{ key: "s", label: "1 · Softmax" }, { key: "l", label: "2 · Loss" }, { key: "g", label: "3 · Gradient" }, { key: "t", label: "4 · Training" }, { key: "r", label: "5 · Boundaries & digits" }],
    getSteps: getSteps,
    onStep: function (i, s) { var keep = cur_ && s.title === cur_.title && s.ctl && s.ctl.vals && s.ctl.def === cur_.ctl.def && s.ctl.vals.some(function (v) { return v[0] === pick; }); cur_ = s; if (!keep) pick = s.ctl && s.ctl.vals ? s.ctl.def : null; apply(); },
    playMs: 7500, cardLabel: "Formula",
  });
  window.addEventListener("hashchange", function () {
    var h = U.readHash(), ch = false;
    if (h.data && PRESETS[h.data] && h.data !== dataKey) { dataKey = h.data; sel.value = dataKey; data = PRESETS[dataKey].make(); ch = true; }
    if ((h.sq === "1") !== useSq && h.sq != null) { useSq = h.sq === "1"; app.querySelector("#sm-sq").checked = useSq; ch = true; }
    if (h.T != null && isFinite(parseFloat(h.T)) && parseFloat(h.T) !== Temp) { Temp = Math.min(10, Math.max(0.1, parseFloat(h.T))); drawScores(); if (!ch) stepper.refresh(); }
    if (ch) changedData();
  });
  drawScores(); drawTrain(); drawMine(); clearPad(); drawDigits(); loadDigits();
  window.SoftmaxApi = { digit: function () { return { DIG: DIG, DM: DM, hist: DH, train: dTrain, run: digitRun }; }, prep: prep, digitStep: digitStep, digitModel: digitModel, digitEval: digitEval, digitScores: digitScores, softmax: softmax, loss: loss, grad: grad, fit: fit, run: run, accuracy: accuracy, jacobian: jacobian, scores: scores,
    getData: function () { return data; }, setData: function (d) { data = d; changedData(); }, steps: function () { return getSteps(); }, stepper: function () { return stepper; },
    setScores: function (o, y, T) { sc = o.slice(); if (y != null) yT = y; if (T != null) Temp = T; scoresChanged(); }, useSq: function () { return useSq; } };
}
