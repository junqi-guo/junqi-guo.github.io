/* L1 and L2 regularisation, step by step: six fields (fertiliser and watering coded -1/+1, yield in tonnes) and two weights,
 * so every loss contour, constraint shape and path can be drawn in the (w1, w2) plane. Ridge as one linear system and as
 * shrinkage along the eigenvectors; the circle view; lasso with one weight and the derivation of soft thresholding; why the
 * kink gives exact zeros; training with weight decay and with proximal steps; coordinate descent; the diamond view; whole paths
 * (six fields, ten diabetes features); twins and the elastic net; bias and variance; the choice of alpha. Two thermometers and the
 * problem with 200 features follow Dive into Deep Learning, "Weight Decay" (CC BY-SA 4.0; own numbers and code).
 * Self-written for the Hands-on AI Teaching Studio. Licence: MIT.
 * The numbers were checked against NumPy and scikit-learn (Ridge, Lasso).
 * URL hash: #step=N, #pen=l1|l2|en|none, #alpha=0.8, #rho=0.33, #w=2,1 (settings of "Train it yourself").
 */
/* What the signs of each step mean, by step title; stepper.js shows the line below the formulas. */
if (typeof window !== "undefined") window.StepperSymbols = {
  "Six fields, two weights": "$X$ is the table of the features with $n$ rows, $^\\top$ swaps rows and columns, and $\\bar y$ is the mean yield. $G$ holds the products of the features with each other, $c$ the products with the centred yield, both divided by $n$. $w_{\\text{LS}}$ are the least-squares weights, and $G^{-1}$ is the inverse of $G$.",
  "Two thermometers: why weights explode": "$\\sigma^2$ is the variance of the noise, here 1, and $n$ is the number of readings. $\\alpha$ is the strength of the ridge penalty, which the next step explains. Bias² and variance are the two parts of the expected error of the weights (03-04).",
  "A price on large weights": "$L(w)$ is the loss, $\\alpha$ the strength of the penalty, $|w_1|$ the size of $w_1$ without its sign, and $\\min_w$ asks for the weights with the smallest value.",
  "Ridge: one linear system": "$G$ and $c$ come from step 1, $\\alpha$ is the strength of the penalty, and $I$ is the matrix with ones on the diagonal and zeros elsewhere.",
  "Ridge shrinks along the eigenvectors": "$\\lambda_k$ is eigenvalue number $k$ of $G$, and $\\alpha$ the strength of the penalty.",
  "The circle view": "$\\lVert w\\rVert_2$ is the length of $w$, $r$ is the radius of the circle, and $\\nabla L$ is the gradient of the loss.",
  "Weight decay: ridge during training": "$\\eta$ is the learning rate, $\\nabla L$ the gradient of the loss, and $\\leftarrow$ means “is replaced by”.",
  "Why a wrong answer can be the better one": "$\\sigma^2$ is the variance of the noise, $n$ the number of fields, and $\\lambda_k$ eigenvalue number $k$ of $G$.",
  "Lasso with one weight": "$f$ is the objective, $S$ is the name of the soft-thresholding rule, and $w^*$ is the best weight.",
  "Subtract, or divide": "$S$ is soft thresholding from the last step.",
  "Why exactly zero: the kink": "$f'(0^-)$ and $f'(0^+)$ are the slopes of the objective $f$ just left and just right of zero, and $w^*$ is the best weight.",
  "Training with a kink": "$S$ is soft thresholding, $\\eta$ the learning rate, $\\nabla L$ the gradient of the loss, and $\\leftarrow$ means “is replaced by”.",
  "Coordinate descent: one weight at a time": "$c_j$ and $G_{jk}$ are the entries of $c$ and $G$ from step 1, and $S$ is soft thresholding.",
  "The diamond view": "$t$ sets the size of the diamond, and $\\lVert w\\rVert_2$ is the length of $w$.",
  "The whole lasso path, exactly": "$G$ and $c$ come from step 1.",
  "Ten features: the diabetes data": "$\\alpha_{\\max}$ is the smallest $\\alpha$ at which all weights are zero, and $c_j$ is the average product of feature $j$ with the target.",
  "Ridge on the same ten features": "$\\text{df}(\\alpha)$ is the effective number of weights, and $\\lambda_k$ are the eigenvalues of $G$ for the ten features.",
  "Twins: share, choose, or both": "$\\lVert w\\rVert_1$ adds up the sizes of the weights, and $\\lVert w\\rVert_2^2$ adds up their squares.",
  "What the penalties believe": "$\\mathcal N(0, \\tau^2)$ is the bell curve with mean 0 and variance $\\tau^2$, and $\\sim$ means “is distributed as”. $p(w_j)$ is the density of a weight, $\\propto$ means “proportional to”, and $b$ is the width of the Laplace density. $\\sigma^2$ is the variance of the noise and $n$ the number of examples.",
};
function RegPathDemo() {
  "use strict";
  var U = window.StepperUtil;
  var app = document.getElementById("app");

  /* ---------- data ---------- */
  var FX = [[-1, -1], [-1, -1], [-1, 1], [1, -1], [1, 1], [1, 1]], FY = [7.5, 6.5, 9, 11, 12.5, 13.5], N = 6;
  var YBAR = FY.reduce(function (s, v) { return s + v; }, 0) / N;
  // the ten diabetes features (scikit-learn's copy of Efron et al. 2004), standardised: G = X^T X / n, c = X^T (y - mean y) / n
  var DIAB = {"names": ["age", "sex", "bmi", "bp", "s1", "s2", "s3", "s4", "s5", "s6"], "G": [[1.0, 0.173737100564, 0.185084666147, 0.335427587067, 0.26006082015, 0.219243139848, -0.0751809748751, 0.203840899729, 0.270774241418, 0.301731007633], [0.173737100564, 1.0, 0.0881613990228, 0.241010486649, 0.0352768191755, 0.142637257033, -0.379089629227, 0.332115093083, 0.149916136496, 0.2081332162], [0.185084666147, 0.0881613990228, 1.0, 0.395410898718, 0.249777421742, 0.261169911164, -0.366810978405, 0.413806601831, 0.446156538573, 0.3886799939], [0.335427587067, 0.241010486649, 0.395410898718, 1.0, 0.242464022707, 0.185548462613, -0.178761631226, 0.257650053284, 0.393480109045, 0.390430023116], [0.26006082015, 0.0352768191755, 0.249777421742, 0.242464022707, 1.0, 0.89666295781, 0.0515193643148, 0.542207280523, 0.515502924369, 0.325716753061], [0.219243139848, 0.142637257033, 0.261169911164, 0.185548462613, 0.89666295781, 1.0, -0.196455123744, 0.659816888667, 0.318356665142, 0.290600375497], [-0.0751809748751, -0.379089629227, -0.366810978405, -0.178761631226, 0.0515193643148, -0.196455123744, 1.0, -0.738492729258, -0.398577293429, -0.273697301476], [0.203840899729, 0.332115093083, 0.413806601831, 0.257650053284, 0.542207280523, 0.659816888667, -0.738492729258, 1.0, 0.617858973994, 0.417212113712], [0.270774241418, 0.149916136496, 0.446156538573, 0.393480109045, 0.515502924369, 0.318356665142, -0.398577293429, 0.617858973994, 1.0, 0.464668846691], [0.301731007633, 0.2081332162, 0.3886799939, 0.390430023116, 0.325716753061, 0.290600375497, -0.273697301476, 0.417212113712, 0.464668846691, 1.0]], "c": [14.4685133896, 3.31602130939, 45.1600300205, 33.9966321059, 16.3269492916, 13.4031262858, -30.4010407092, 33.1473454514, 43.5762111056, 29.4534259873], "n": 442};
  // 200 features, 300 examples, true weights 0.1, noise variance 1: errors of ridge on the training and on 1,000 new examples
  var VAL = {"a": [0.001, 0.001259, 0.001585, 0.001995, 0.002512, 0.003162, 0.003981, 0.005012, 0.00631, 0.007943, 0.01, 0.012589, 0.015849, 0.019953, 0.025119, 0.031623, 0.039811, 0.050119, 0.063096, 0.079433, 0.1, 0.125893, 0.158489, 0.199526, 0.251189, 0.316228, 0.398107, 0.501187, 0.630957, 0.794328, 1.0, 1.258925, 1.584893, 1.995262, 2.511886, 3.162278, 3.981072, 5.011872, 6.309573, 7.943282, 10.0, 12.589254, 15.848932, 19.952623, 25.118864, 31.622777], "train": [0.3488, 0.3488, 0.3488, 0.3488, 0.3489, 0.349, 0.3491, 0.3493, 0.3495, 0.3499, 0.3506, 0.3515, 0.3528, 0.3547, 0.3575, 0.3613, 0.3665, 0.3736, 0.3831, 0.3954, 0.4112, 0.4314, 0.4567, 0.488, 0.5264, 0.573, 0.6289, 0.6954, 0.7736, 0.8643, 0.9682, 1.0852, 1.2144, 1.3541, 1.5017, 1.6538, 1.8065, 1.9557, 2.0979, 2.23, 2.35, 2.4568, 2.55, 2.63, 2.6978, 2.7546], "val": [2.9716, 2.9633, 2.9529, 2.9401, 2.9243, 2.9048, 2.8811, 2.8523, 2.8177, 2.7765, 2.7282, 2.6722, 2.6084, 2.5371, 2.4592, 2.376, 2.2896, 2.2024, 2.1173, 2.0372, 1.9651, 1.9036, 1.855, 1.821, 1.8028, 1.801, 1.8155, 1.8458, 1.8911, 1.95, 2.0209, 2.1017, 2.1904, 2.2844, 2.381, 2.4778, 2.5722, 2.6621, 2.7457, 2.8217, 2.8896, 2.949, 3.0002, 3.0438, 3.0803, 3.1108], "marks": {"0.001": [0.3488, 2.9716, 199.3916, 1.9546], "0.03": [0.3603, 2.3954, 185.1951, 1.7245], "0.1": [0.4112, 1.9651, 163.4716, 1.4554], "0.333": [0.5849, 1.8029, 126.2575, 1.1006], "1": [0.9682, 2.0209, 83.2706, 0.7472], "10": [2.35, 2.8896, 17.085, 0.172]}};
  var hash = U.readHash();

  /* ---------- the maths ---------- */
  function gram(X) { var p = X[0].length, G = []; for (var a = 0; a < p; a++) { G.push([]); for (var b = 0; b < p; b++) { var s = 0; for (var i = 0; i < X.length; i++) s += X[i][a] * X[i][b]; G[a].push(s / X.length); } } return G; }
  var G6 = gram(FX);
  var C6 = [0, 1].map(function (j) { var s = 0; for (var i = 0; i < N; i++) s += FX[i][j] * (FY[i] - YBAR); return s / N; });
  function solve(A, b) {               // Gaussian elimination with partial pivoting
    var n = b.length, M = A.map(function (r, i) { return r.slice().concat([b[i]]); });
    for (var i = 0; i < n; i++) {
      var p = i; for (var k = i + 1; k < n; k++) if (Math.abs(M[k][i]) > Math.abs(M[p][i])) p = k;
      var t = M[i]; M[i] = M[p]; M[p] = t;
      for (k = i + 1; k < n; k++) { var f = M[k][i] / M[i][i]; for (var j = i; j <= n; j++) M[k][j] -= f * M[i][j]; }
    }
    var x = new Array(n).fill(0);
    for (i = n - 1; i >= 0; i--) { var s = M[i][n]; for (j = i + 1; j < n; j++) s -= M[i][j] * x[j]; x[i] = s / M[i][i]; }
    return x;
  }
  var WLS = solve(G6, C6);
  function ridge(G, c, alpha) { return solve(G.map(function (r, i) { return r.map(function (v, j) { return v + (i === j ? alpha : 0); }); }), c); }
  function soft(z, t) { return z > t ? z - t : z < -t ? z + t : 0; }
  // lasso by cyclic coordinate descent on (1/2) w^T G w - c^T w + alpha |w|_1 (= (1/2n)|y - Xw|^2 + alpha |w|_1 + const)
  function lasso(G, c, alpha, w0, rec, a2) {
    var p = c.length, w = w0 ? w0.slice() : new Array(p).fill(0), log = rec ? [{ w: w.slice() }] : null;
    for (var sweep = 1; sweep <= 100000; sweep++) {
      var big = 0;
      for (var j = 0; j < p; j++) {
        var r = c[j]; for (var k = 0; k < p; k++) if (k !== j) r -= G[j][k] * w[k];
        var nw = soft(r, alpha) / (G[j][j] + (a2 || 0)); big = Math.max(big, Math.abs(nw - w[j])); w[j] = nw;
        if (log && log.length < rec) log.push({ j: j, z: r, w: w.slice() });
      }
      if (big < 1e-14) return { w: w, sweeps: sweep, log: log };
    }
    return { w: w, sweeps: sweep, log: log };
  }
  function quad(G, d) { var s = 0; for (var a = 0; a < d.length; a++) for (var b = 0; b < d.length; b++) s += d[a] * G[a][b] * d[b]; return s; }
  var LMIN = (function () { var s = 0; for (var i = 0; i < N; i++) { var e = FY[i] - YBAR - FX[i][0] * WLS[0] - FX[i][1] * WLS[1]; s += e * e; } return s / (2 * N); })();
  function loss6(w, wls, G) { return 0.5 * quad(G || G6, [w[0] - wls[0], w[1] - wls[1]]) + LMIN; }
  function twin(r) { return [[1, r], [r, 1]]; }
  function cFor(wls, G) { G = G || G6; return [G[0][0] * wls[0] + G[0][1] * wls[1], G[1][0] * wls[0] + G[1][1] * wls[1]]; }
  function fit6(pen, alpha, wls, G) { G = G || G6; var c = cFor(wls, G); return pen === "l1" ? lasso(G, c, alpha).w : pen === "en" ? lasso(G, c, alpha / 2, null, 0, alpha / 2).w : pen === "l2" ? ridge(G, c, alpha) : wls.slice(); }
  // (proximal) gradient descent on L + a1 |w|_1 + a2/2 |w|^2
  function walk(G, c, a1, a2, eta, w0, steps) { var w = w0.slice(), L = [w]; for (var k = 0; k < steps; k++) { w = w.map(function (v, j) { var g = -c[j]; for (var q = 0; q < w.length; q++) g += G[j][q] * w[q]; return soft((1 - eta * a2) * v - eta * g, eta * a1); }); L.push(w); } return L; }
  function chatter(z, alpha, eta, w0, steps) { var a = w0, b = w0, S = [a], P = [b]; for (var k = 0; k < steps; k++) { a = a - eta * (a - z + alpha * Math.sign(a)); b = soft(b - eta * (b - z), eta * alpha); S.push(a); P.push(b); } return { sub: S, prox: P }; }
  // expected squared distance of ridge from the true weights, [bias^2, variance]; components along the eigenvectors
  function ridgeErr(a, lam, beta, s2, n) { var b = 0, v = 0; lam.forEach(function (l, k) { b += Math.pow(a * beta[k] / (l + a), 2); v += s2 / n * l / Math.pow(l + a, 2); }); return [b, v]; }
  var FI = { lam: [4 / 3, 2 / 3], beta: [3 / Math.SQRT2, 1 / Math.SQRT2], s2: 4, n: 6 }, TW = { lam: [1.98, 0.02], beta: [Math.SQRT2, 0], s2: 1, n: 20 };
  function df(G, a) { var s = 0, p = G.length; for (var j = 0; j < p; j++) s += ridge(G, G.map(function (r) { return r[j]; }), a)[j]; return s; }   // trace of (G + aI)^-1 G
  function rng(s) { return function () { s |= 0; s = s + 0x6D2B79F5 | 0; var t = Math.imul(s ^ s >>> 15, 1 | s); t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t; return ((t ^ t >>> 14) >>> 0) / 4294967296; }; }
  function cloud(center, rho, s2, n, count) {    // least-squares solutions of many data sets: exact distribution N(center, s2/n G^-1)
    var u = rng(7), o = [];
    for (var k = 0; k < count; k++) { var m = Math.sqrt(-2 * Math.log(1 - u())), a = 2 * Math.PI * u(), s = Math.sqrt(s2 / n), p = s * m * Math.cos(a) / Math.sqrt(1 + rho), q = s * m * Math.sin(a) / Math.sqrt(1 - rho); o.push([center[0] + (p + q) / Math.SQRT2, center[1] + (p - q) / Math.SQRT2]); }
    return o;
  }
  function ridgeForRadius(rad, wls) {   // alpha with |ridge solution|_2 = rad (bisection; the norm falls as alpha grows)
    var c = cFor(wls), lo = 0, hi = 1e6;
    for (var it = 0; it < 200; it++) { var mid = (lo + hi) / 2, w = ridge(G6, c, mid); if (Math.hypot(w[0], w[1]) > rad) lo = mid; else hi = mid; }
    return (lo + hi) / 2;
  }
  // diabetes paths
  var DPATH = null;
  function diabPaths() {
    if (DPATH) return DPATH;
    var amax = Math.max.apply(null, DIAB.c.map(Math.abs)), las = [], rid = [], w = null;
    for (var k = 0; k <= 80; k++) { var a = amax * Math.pow(10, -3 * k / 80); w = lasso(DIAB.G, DIAB.c, a, w).w; las.push({ a: a, w: w.slice() }); }
    for (k = 0; k <= 80; k++) { var b = Math.pow(10, -3 + 7 * k / 80); rid.push({ a: b, w: ridge(DIAB.G, DIAB.c, b) }); }
    var ols = solve(DIAB.G, DIAB.c);
    return (DPATH = { amax: amax, lasso: las, ridge: rid, ols: ols });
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
  function vec(a, k) { return "(" + a.map(function (v) { return f(v, k); }).join(",\\ ") + ")"; }
  // "=" when the printed digits are the exact value, "≈" (or "\\approx") when they are rounded
  function exact(v, k) { return [].concat(v).every(function (x) { return Math.abs(x - parseFloat(f(x, k))) < 1e-9; }); }
  function rel(v, k) { return exact(v, k) ? "= " : "≈ "; }
  function minus(s) { return String(s).replace(/(^|[\s(>])-(?=\d)/g, "$1−"); }   // a real minus sign in texts, tables and labels
  function tbl(cols, rows) {
    return '<div class="st-wrap"><table class="st-tbl"><tr>' + cols.map(function (c) { return "<th>" + c + "</th>"; }).join("") + "</tr>" +
      rows.map(function (r) { return "<tr>" + r.map(function (c) { return "<td>" + minus(c) + "</td>"; }).join("") + "</tr>"; }).join("") + "</table></div>";
  }

  /* ---------- layout ---------- */
  var INK = "#1f2933", MUTED = "#7b8794", RED = "#b42318", BLUE = "#1d4ed8", GREEN = "#16a34a", AMBER = "#d97706", PURPLE = "#7c3aed";
  var DCOL = ["#1d4ed8", "#b42318", "#16a34a", "#d97706", "#7c3aed", "#0891b2", "#be185d", "#4d7c0f", "#92400e", "#475569"];
  app.innerHTML =
    '<div id="rp-bar"></div>' +
    '<div class="rp-main">' +
    '  <div class="rp-plotbox"><svg id="rp-plot" viewBox="0 0 420 420" role="img" aria-label="Loss contours in the plane of the two weights, with constraint shapes and solutions"></svg>' +
    '    <div class="st-legend" id="rp-legend"></div>' +
    '    <svg id="rp-side" viewBox="0 0 420 230" class="rp-side" role="img" aria-label="Second plot: data, one-weight curves or regularisation paths"></svg>' +
    '    <div class="rp-btns" id="rp-ctl"></div><div class="rp-out" id="rp-out"></div></div>' +
    '  <div class="rp-exp"><div id="rp-card"></div></div>' +
    '</div>' +
    '<div class="st-sec"><h2>Train it yourself</h2>' +
    '  <p><b>Drag the black cross</b> (least squares) to change the data. <b>Tap anywhere else</b> in the left picture: training starts there and walks to the penalised solution. In the results, |w|₁ adds up the sizes of the two weights, and |w|₂ is the length of w.</p>' +
    '  <div class="rp-row"><label>Penalty <select id="lab-pen"><option value="l1">L1 (lasso)</option><option value="l2">L2 (ridge)</option><option value="en">elastic net (half L1, half L2)</option><option value="none">none</option></select></label></div>' +
    '  <div class="rp-row"><label for="lab-alpha">Strength α</label><input type="range" id="lab-alpha" min="0" max="300" step="1"><b id="lab-av"></b></div>' +
    '  <div class="rp-row"><label for="lab-rho">Correlation of the features</label><input type="range" id="lab-rho" min="-95" max="95" step="1"><b id="lab-rv"></b></div>' +
    '  <div class="rp-row"><button type="button" id="lab-train">▶ Train</button><button type="button" id="lab-cloud">40 noisy data sets</button><button type="button" id="lab-reset">Reset</button></div>' +
    '  <div class="rp-pair"><div><svg id="lab-plot" viewBox="0 0 420 420" role="img" aria-label="Your loss contours, penalty and solution; drag the cross or tap to train"></svg><div class="st-legend" id="lab-legend"></div></div>' +
    '    <div><svg id="lab-side" viewBox="0 0 420 230" role="img" aria-label="Weights against the penalty strength, or the objective during training"></svg><div id="lab-out" class="rp-out"></div></div></div></div>';
  var svg = app.querySelector("#rp-plot"), side = app.querySelector("#rp-side"), card = app.querySelector("#rp-card");
  var NS = "http://www.w3.org/2000/svg";
  function el(tag, at, parent) { var e = document.createElementNS(NS, tag); for (var k in at) e.setAttribute(k, at[k]); (parent || svg).appendChild(e); return e; }
  function txt(x, y, s, at, parent) { var t = el("text", Object.assign({ x: x, y: y }, at || {}), parent); t.textContent = minus(s); return t; }

  /* ---------- the plane ---------- */
  var PW = 420, PH = 420, ML = 40, MT = 10, MR = 10, MB = 36, VW = { x0: -1.4, x1: 3.2, y0: -1.6, y1: 3.0 };
  var SC = (PW - ML - MR) / (VW.x1 - VW.x0);
  function X(v) { return ML + (v - VW.x0) * SC; }
  function Y(v) { return PH - MB - (v - VW.y0) * SC; }
  function iX(px) { return VW.x0 + (px - ML) / SC; }
  function iY(py) { return VW.y0 + (PH - MB - py) / SC; }
  var LAM = [4 / 3, 2 / 3];             // eigenvalues of G6 along (1,1)/sqrt2 and (1,-1)/sqrt2
  function ellipse(wls, delta, at, parent) { // contour L - Lmin = delta
    var a = Math.sqrt(2 * delta / LAM[0]) * SC, b = Math.sqrt(2 * delta / LAM[1]) * SC;
    return el("ellipse", Object.assign({ cx: X(wls[0]), cy: Y(wls[1]), rx: a, ry: b, transform: "rotate(-45 " + X(wls[0]) + " " + Y(wls[1]) + ")" }, at), parent);
  }
  function shape(pen, size, at, parent) {
    if (pen === "l1") return el("path", Object.assign({ d: "M" + X(size) + "," + Y(0) + "L" + X(0) + "," + Y(size) + "L" + X(-size) + "," + Y(0) + "L" + X(0) + "," + Y(-size) + "Z" }, at), parent);
    return el("circle", Object.assign({ cx: X(0), cy: Y(0), r: size * SC }, at), parent);
  }
  function arrow(from, to, col, parent) {
    return el("line", { x1: X(from[0]), y1: Y(from[1]), x2: X(to[0]), y2: Y(to[1]), stroke: col, "stroke-width": 2.4, "marker-end": "url(#" + svg.id + "-ah-" + col.slice(1) + ")" }, parent);
  }
  var TH = ["w₁ (thermometer 1)", "w₂ (thermometer 2)"], PCOL = { l1: RED, l2: BLUE, en: PURPLE, none: INK };
  function ridgePath(wls, G) { var c = cFor(wls, G), pts = []; for (var k = 0; k <= 120; k++) { var a = k < 60 ? k / 20 : 3 * Math.pow(10, (k - 60) / 15); pts.push(ridge(G, c, a)); } pts.push([0, 0]); return pts; }
  function lassoPath(wls, G, en) { var c = cFor(wls, G), pts = [], amax = (en ? 2 : 1) * Math.max(Math.abs(c[0]), Math.abs(c[1])) + 0.01, w = null; for (var k = 0; k <= 200; k++) { w = en ? lasso(G, c, amax * k / 400, w, 0, amax * k / 400).w : lasso(G, c, amax * k / 200, w).w; pts.push(w.slice()); } return pts; }
  function poly(pts) { return pts.map(function (p, i) { return (i ? "L" : "M") + X(p[0]).toFixed(1) + "," + Y(p[1]).toFixed(1); }).join(""); }
  function drawPlane(tgt, sh, rev) {
    svg = tgt.svg; while (svg.firstChild) svg.removeChild(svg.firstChild);
    var wls = sh.wls || WLS, GM = sh.rho == null ? G6 : twin(sh.rho), nm = sh.names || ["w₁ (fertiliser)", "w₂ (watering)"];
    LAM = [GM[0][0] + GM[0][1], GM[0][0] - GM[0][1]];
    var defs = el("defs", {});
    [RED, BLUE, GREEN, INK, AMBER, PURPLE].forEach(function (c) { var m = el("marker", { id: svg.id + "-ah-" + c.slice(1), viewBox: "0 0 10 10", refX: 9, refY: 5, markerWidth: 6, markerHeight: 6, orient: "auto" }, defs); el("path", { d: "M0,0 L10,5 L0,10 z", fill: c }, m); });
    var cp = el("clipPath", { id: svg.id + "-clip" }, defs); el("rect", { x: ML, y: MT, width: PW - ML - MR, height: PH - MT - MB }, cp);
    el("rect", { x: ML, y: MT, width: PW - ML - MR, height: PH - MT - MB, fill: "#fcfcfd", stroke: "#9aa5b1" });
    var g = el("g", { "clip-path": "url(#" + svg.id + "-clip)" });
    for (var v = -1; v <= 3; v++) { el("line", { x1: X(v), x2: X(v), y1: MT, y2: PH - MB, stroke: "#eef0f2" }, g); el("line", { x1: ML, x2: PW - MR, y1: Y(v), y2: Y(v), stroke: "#eef0f2" }, g); }
    el("line", { x1: X(0), x2: X(0), y1: MT, y2: PH - MB, stroke: "#9aa5b1" }, g); el("line", { x1: ML, x2: PW - MR, y1: Y(0), y2: Y(0), stroke: "#9aa5b1" }, g);
    [0.03, 0.12, 0.27, 0.5, 0.8, 1.2, 1.7, 2.3, 3, 3.8, 4.7].forEach(function (d, k) { ellipse(wls, d, { fill: "none", stroke: "#93a8d6", "stroke-width": 1 }, g); });
    if (sh.eig) {
      [[1, 1], [1, -1]].forEach(function (d, k) { el("line", { x1: X(-3 * d[0]), y1: Y(-3 * d[1]), x2: X(3 * d[0]), y2: Y(3 * d[1]), stroke: k ? PURPLE : GREEN, "stroke-dasharray": "5 4", "stroke-width": 1.3 }, g); });
      var w1 = ridge(GM, cFor(wls, GM), sh.alpha);
      [[1, 1], [1, -1]].forEach(function (d, k) {
        var u = [d[0] / Math.SQRT2, d[1] / Math.SQRT2], pl = wls[0] * u[0] + wls[1] * u[1], pr = w1[0] * u[0] + w1[1] * u[1];
        el("circle", { cx: X(pl * u[0]), cy: Y(pl * u[1]), r: 4, fill: "#fff", stroke: k ? PURPLE : GREEN, "stroke-width": 2 }, g);
        el("circle", { cx: X(pr * u[0]), cy: Y(pr * u[1]), r: 4, fill: k ? PURPLE : GREEN }, g);
        el("line", { x1: X(wls[0]), y1: Y(wls[1]), x2: X(pl * u[0]), y2: Y(pl * u[1]), stroke: "#cbd2d9", "stroke-dasharray": "2 3" }, g);
        el("line", { x1: X(w1[0]), y1: Y(w1[1]), x2: X(pr * u[0]), y2: Y(pr * u[1]), stroke: "#cbd2d9", "stroke-dasharray": "2 3" }, g);
      });
    }
    if (sh.paths) {
      if (sh.paths.indexOf("l2") >= 0) el("path", { d: poly(ridgePath(wls, GM)), fill: "none", stroke: BLUE, "stroke-width": 2, opacity: sh.faint ? 0.35 : 0.9 }, g);
      if (sh.paths.indexOf("l1") >= 0) el("path", { d: poly(lassoPath(wls, GM)), fill: "none", stroke: RED, "stroke-width": 2, opacity: sh.faint ? 0.35 : 0.9 }, g);
    }
    if (sh.paths && sh.paths.indexOf("en") >= 0) el("path", { d: poly(lassoPath(wls, GM, true)), fill: "none", stroke: PURPLE, "stroke-width": 2, opacity: 0.6 }, g);
    if (sh.cloud) {
      var C = sh.cloud, pn = C.pen || "l2", L = cloud(wls, GM[0][1], C.s2, C.n, C.count), upto = Math.max(1, Math.round(rev * C.count)), pen = C.alpha > 0 && pn !== "none";
      L.slice(0, upto).forEach(function (w) { el("circle", { cx: X(w[0]), cy: Y(w[1]), r: 3.2, fill: "#8794a3", opacity: pen ? 0.45 : 0.9 }, g); });
      if (pen) L.slice(0, upto).forEach(function (w) { var q = fit6(pn, C.alpha, w, GM); el("circle", { cx: X(q[0]), cy: Y(q[1]), r: 3.4, fill: PCOL[pn], opacity: 0.8 }, g); });
    }
    if (sh.walk) {
      var W = sh.walk, pos = rev * (W.length - 1), kk = Math.min(W.length - 1, Math.floor(pos)), pts = W.slice(0, kk + 1), now = W[kk];
      if (kk < W.length - 1) { var u = pos - kk; now = [W[kk][0] + u * (W[kk + 1][0] - W[kk][0]), W[kk][1] + u * (W[kk + 1][1] - W[kk][1])]; pts = pts.concat([now]); }
      el("path", { d: poly(pts), fill: "none", stroke: AMBER, "stroke-width": 2 }, g);
      W.slice(0, kk + 1).forEach(function (w) { el("circle", { cx: X(w[0]), cy: Y(w[1]), r: 3, fill: AMBER }, g); });
      if (sh.decay) W.slice(0, Math.min(2, kk + 1)).forEach(function (w, k) { if (k + 1 < W.length) { var s = [0.6 * w[0], 0.6 * w[1]]; arrow(w, s, INK, g); arrow(s, W[k + 1], GREEN, g); } });
      el("circle", { cx: X(now[0]), cy: Y(now[1]), r: 5, fill: AMBER, stroke: "#fff", "stroke-width": 1.5 }, g);
    }
    if (sh.run) {
      var ar = rev * sh.run.max;
      ["l1", "l2"].forEach(function (p) {
        var w = fit6(p, ar, wls, GM), size = p === "l1" ? Math.abs(w[0]) + Math.abs(w[1]) : Math.hypot(w[0], w[1]);
        if (sh.run.shapes && size > 1e-9) shape(p, size, { fill: PCOL[p], "fill-opacity": 0.07, stroke: PCOL[p], "stroke-width": 1.5 }, g);
        el("circle", { cx: X(w[0]), cy: Y(w[1]), r: 6, fill: PCOL[p], stroke: "#fff", "stroke-width": 1.5 }, g);
      });
      txt(PW - MR - 10, PH - MB - 12, "α = " + ar.toFixed(2), { "text-anchor": "end", "font-size": 14, "font-weight": 700, fill: INK, class: "rp-lab" }, g);
    }
    if (sh.cd) {
      var logc = sh.cd.slice(0, Math.max(1, Math.round(rev * sh.cd.length)));
      var d = "M" + X(sh.cd[0].w[0]) + "," + Y(sh.cd[0].w[1]);
      logc.forEach(function (s) { d += "L" + X(s.w[0]).toFixed(1) + "," + Y(s.w[1]).toFixed(1); });
      el("path", { d: d, fill: "none", stroke: AMBER, "stroke-width": 2 }, g);
      logc.forEach(function (s) { el("circle", { cx: X(s.w[0]), cy: Y(s.w[1]), r: 3, fill: AMBER }, g); });
    }
    (sh.sols || []).forEach(function (s) {
      var w = fit6(s.pen, s.alpha, wls, GM), col = PCOL[s.pen];
      if (s.touch && s.pen !== "none") {
        var size = s.pen === "l1" ? Math.abs(w[0]) + Math.abs(w[1]) : Math.hypot(w[0], w[1]);
        if (size > 1e-9) shape(s.pen, size, { fill: col, "fill-opacity": 0.1, stroke: col, "stroke-width": 1.8 }, g);
        var dl = loss6(w, wls, GM) - LMIN; if (dl > 1e-9) ellipse(wls, dl, { fill: "none", stroke: col, "stroke-width": 1.6, "stroke-dasharray": "6 4" }, g);
      }
      if (s.grad) {
        var gr = cFor([w[0] - wls[0], w[1] - wls[1]], GM);
        // both arrows are equal at the solution: drawn side by side, 4 px to each side of the true line
        var wl = Math.hypot(w[0], w[1]) || 1, ox = -w[1] / wl * 4 / SC, oy = w[0] / wl * 4 / SC;
        arrow([w[0] + ox, w[1] + oy], [w[0] + ox - 0.8 * gr[0], w[1] + oy - 0.8 * gr[1]], GREEN, g);
        arrow([w[0] - ox, w[1] - oy], [w[0] - ox + 0.8 * s.alpha * w[0], w[1] - oy + 0.8 * s.alpha * w[1]], INK, g);
      }
      el("circle", { cx: X(w[0]), cy: Y(w[1]), r: 5.5, fill: col, stroke: "#fff", "stroke-width": 1.5 }, g);
      if (s.label) txt(X(w[0]) + (s.left ? -10 : 8), Y(w[1]) + (s.left ? 4 : s.below ? 18 : -8), s.label, { "text-anchor": s.left ? "end" : "start", "font-size": 12, "font-weight": 700, fill: col, class: "rp-lab" }, g);
    });
    // least-squares point (draggable in "Try it yourself")
    el("path", { d: "M" + (X(wls[0]) - 7) + "," + Y(wls[1]) + "h14M" + X(wls[0]) + "," + (Y(wls[1]) - 7) + "v14", stroke: INK, "stroke-width": 3 }, g);
    var atEdge = X(wls[0]) > 330;
    txt(X(wls[0]) + (atEdge ? -8 : 8), Y(wls[1]) + 16, sh.center || "least squares", { "text-anchor": atEdge ? "end" : "start", "font-size": 11, fill: INK, class: "rp-lab" }, g);
    for (v = -1; v <= 3; v++) { txt(X(v), PH - MB + 15, v, { "text-anchor": "middle", "font-size": 11, fill: MUTED }); txt(ML - 6, Y(v) + 4, v, { "text-anchor": "end", "font-size": 11, fill: MUTED }); }
    txt((ML + PW - MR) / 2, PH - 6, nm[0], { "text-anchor": "middle", "font-size": 12, fill: INK });
    txt(12, (MT + PH - MB) / 2, nm[1], { "text-anchor": "middle", "font-size": 12, fill: INK, transform: "rotate(-90 12 " + (MT + PH - MB) / 2 + ")" });
    if (sh.title) txt(PW / 2, MT + 18, sh.title, { "text-anchor": "middle", "font-size": 13, "font-weight": 700, fill: INK, class: "rp-lab" });
    var lg = ['<span><i style="background:#93a8d6"></i>loss contours</span>'];
    if (sh.paths && sh.paths.indexOf("l2") >= 0) lg.push('<span><i style="background:' + BLUE + '"></i>ridge path (α from 0 to ∞)</span>');
    if (sh.paths && sh.paths.indexOf("l1") >= 0) lg.push('<span><i style="background:' + RED + '"></i>lasso path</span>');
    if (sh.eig) lg.push('<span><i style="background:' + GREEN + '"></i>eigenvector (1, 1)</span><span><i style="background:' + PURPLE + '"></i>eigenvector (1, −1)</span>');
    if (sh.paths && sh.paths.indexOf("en") >= 0) lg.push('<span><i style="background:' + PURPLE + '"></i>elastic-net path</span>');
    if (sh.cloud) lg.push('<span><i class="sq" style="background:#8794a3"></i>least squares</span>' + (sh.cloud.alpha > 0 && (sh.cloud.pen || "l2") !== "none" ? '<span><i class="sq" style="background:' + PCOL[sh.cloud.pen || "l2"] + '"></i>with penalty</span>' : ""));
    if (sh.walk) lg.push('<span><i style="background:' + AMBER + '"></i>training steps</span>' + (sh.decay ? '<span><i style="background:' + INK + '"></i>decay</span><span><i style="background:' + GREEN + '"></i>data step</span>' : ""));
    if (sh.cd) lg.push('<span><i style="background:' + AMBER + '"></i>coordinate-descent steps</span>');
    if ((sh.sols || []).some(function (s) { return s.grad; })) lg.push('<span><i style="background:' + GREEN + '"></i>−∇L (downhill)</span><span><i style="background:' + INK + '"></i>αw (outward)</span>');
    tgt.legend.innerHTML = lg.join("");
  }

  /* ---------- the second plot ---------- */
  function sideAxes(x0, x1, y0, y1, xl, yl, logx) {
    var W = 420, H = 230, l = 44, r = 12, t = 12, b = 34;
    var A = { X: function (v) { var u = logx ? (Math.log10(v) - Math.log10(x0)) / (Math.log10(x1) - Math.log10(x0)) : (v - x0) / (x1 - x0); return l + u * (W - l - r); }, Y: function (v) { return H - b - (v - y0) / (y1 - y0) * (H - t - b); }, l: l, r: W - r, t: t, b: H - b };
    el("rect", { x: l, y: t, width: W - l - r, height: H - t - b, fill: "#fcfcfd", stroke: "#cbd2d9" }, side);
    el("rect", { x: l, y: t, width: W - l - r, height: H - t - b }, el("clipPath", { id: side.id + "-clip" }, side));
    txt((l + W - r) / 2, H - 4, xl, { "text-anchor": "middle", "font-size": 11.5, fill: INK }, side);
    txt(11, (t + H - b) / 2, yl, { "text-anchor": "middle", "font-size": 11.5, fill: INK, transform: "rotate(-90 11 " + (t + H - b) / 2 + ")" }, side);
    return A;
  }
  function ticks(A, xs, ys, fx, fy) {
    xs.forEach(function (v) { el("line", { x1: A.X(v), x2: A.X(v), y1: A.t, y2: A.b, stroke: "#eef0f2" }, side); txt(A.X(v), A.b + 13, fx ? fx(v) : f(v, 2), { "text-anchor": "middle", "font-size": 10, fill: MUTED }, side); });
    ys.forEach(function (v) { el("line", { x1: A.l, x2: A.r, y1: A.Y(v), y2: A.Y(v), stroke: v === 0 ? "#9aa5b1" : "#eef0f2" }, side); txt(A.l - 4, A.Y(v) + 3.5, fy ? fy(v) : f(v, 2), { "text-anchor": "end", "font-size": 10, fill: MUTED }, side); });
  }
  function line(A, xs, fn, at) { return el("path", Object.assign({ d: xs.map(function (x, i) { return (i ? "L" : "M") + A.X(x).toFixed(1) + "," + A.Y(fn(x)).toFixed(1); }).join(""), fill: "none", "clip-path": "url(#" + side.id + "-clip)" }, at), side); }
  function range(a, b, n) { var o = []; for (var i = 0; i <= n; i++) o.push(a + (b - a) * i / n); return o; }
  function labels(items, A) {           // right/left labels pushed apart vertically
    items.sort(function (p, q) { return p.y - q.y; });
    for (var i = 1; i < items.length; i++) if (items[i].y - items[i - 1].y < 11) items[i].y = items[i - 1].y + 11;
    items.forEach(function (it) { txt(it.x, it.y + 3.5, it.s, { "text-anchor": it.anchor || "start", "font-size": 10.5, "font-weight": 700, fill: it.col }, side); });
  }
  function drawSide(tgt, sh, rev) {
    side = tgt.side; while (side.firstChild) side.removeChild(side.firstChild);
    var s = sh.side, A, xs; if (!s) return;
    side.setAttribute("viewBox", "0 0 420 230");
    if (s.type === "data") {
      A = sideAxes(-1.6, 1.6, 5, 15, "fertiliser x₁ (−1 = low, +1 = high)", "yield y"); ticks(A, [-1, 0, 1], [6, 8, 10, 12, 14]);
      [[-1, BLUE, "watering low (x₂ = −1)"], [1, GREEN, "watering high (x₂ = +1)"]].forEach(function (q) {
        line(A, [-1.3, 1.3], function (x) { return YBAR + WLS[0] * x + WLS[1] * q[0]; }, { stroke: q[1], "stroke-width": 1.6 });
        txt(A.X(1.32), A.Y(YBAR + WLS[0] * 1.32 + WLS[1] * q[0]) + (q[0] < 0 ? 12 : -6), q[2], { "text-anchor": "end", "font-size": 10.5, fill: q[1] }, side);
      });
      FX.forEach(function (x, i) { el("circle", { cx: A.X(x[0]) + (i % 2 ? 5 : -5), cy: A.Y(FY[i]), r: 5, fill: x[1] < 0 ? BLUE : GREEN, stroke: "#fff", "stroke-width": 1.2 }, side); });
      txt(A.l + 6, A.t + 14, "ŷ = 10 + 2x₁ + 1x₂", { "font-size": 11.5, fill: INK, "font-weight": 700 }, side);
    } else if (s.type === "curve") {
      A = sideAxes(-1.5, 3, 0, 5, "weight w", "objective f(w)"); ticks(A, [-1, 0, 1, 2, 3], [0, 1, 2, 3, 4, 5]); xs = range(-1.5, 3, 300);
      var as = (s.alphas || [s.alpha]).slice().sort(function (p, q) { return (p === s.alpha) - (q === s.alpha) || p - q; });   // the chosen curve on top
      as.forEach(function (a) {
        var col = s.kink ? RED : a === s.alpha ? RED : MUTED;
        var fn = s.pen === "l2" ? function (w) { return 0.5 * (w - s.z) * (w - s.z) + 0.5 * a * w * w; } : function (w) { return 0.5 * (w - s.z) * (w - s.z) + a * Math.abs(w); };
        line(A, xs, fn, { stroke: col, "stroke-width": a === s.alpha ? 2.6 : 1.3, opacity: a === s.alpha ? 1 : 0.55 });
        var wm = s.pen === "l2" ? s.z / (1 + a) : soft(s.z, a);
        el("circle", { cx: A.X(wm), cy: A.Y(fn(wm)), r: a === s.alpha ? 5 : 3.5, fill: col, stroke: "#fff" }, side);
        // curves with the same minimum share one label
        var same = s.kink ? [] : as.filter(function (q) { return soft(s.z, q) === wm; }).sort(function (p, q) { return p - q; });
        if (!s.kink && (a === s.alpha || same.indexOf(s.alpha) < 0) && (a === s.alpha || a === same[0])) txt(A.X(wm) + (same.length > 1 ? -7 : 7), A.Y(fn(wm)) + 13, "α = " + same.map(function (q) { return f(q); }).join(", "), { "text-anchor": same.length > 1 ? "end" : "start", "font-size": 10, fill: col, class: "rp-lab" }, side);
      });
      if (s.also) { var fr = function (w) { return 0.5 * (w - s.z) * (w - s.z) + 0.5 * s.alpha * w * w; }; line(A, xs, fr, { stroke: BLUE, "stroke-width": 1.8, "stroke-dasharray": "5 3" }); el("circle", { cx: A.X(s.z / (1 + s.alpha)), cy: A.Y(fr(s.z / (1 + s.alpha))), r: 4.5, fill: BLUE, stroke: "#fff" }, side); }
      if (s.kink) {                     // one-sided slopes of the lasso objective at 0
        var f0 = 0.5 * s.z * s.z, sl = -s.z - s.alpha, sr = -s.z + s.alpha;
        line(A, [-1, 0], function (w) { return f0 + sl * w; }, { stroke: GREEN, "stroke-width": 1.6, "stroke-dasharray": "4 3" });
        line(A, [0, 1], function (w) { return f0 + sr * w; }, { stroke: GREEN, "stroke-width": 1.6, "stroke-dasharray": "4 3" });
        txt(A.X(-1.45), A.Y(f0 - sl) + 16, "slope " + f(sl, 2), { "font-size": 10.5, fill: GREEN, class: "rp-lab" }, side);
        txt(A.X(1.05), A.Y(f0 + sr) + 16, "slope " + f(sr, 2), { "font-size": 10.5, fill: GREEN, class: "rp-lab" }, side);
      }
      var wz = "f(w) = ½(w " + (s.z < 0 ? "+ " : "− ") + f(Math.abs(s.z)) + ")² + ";
      txt(A.l + 6, A.t + 13, wz + (s.pen === "l2" ? "½αw²" : "α|w|"), { "font-size": 11.5, fill: INK, "font-weight": 700, class: "rp-lab" }, side);
      side.querySelectorAll("text.rp-lab").forEach(function (t) { side.appendChild(t); });   // labels above the curves
    } else if (s.type === "maps") {
      A = sideAxes(-3, 3, -3, 3, "least-squares weight z", "penalised weight w"); ticks(A, [-3, -2, -1, 0, 1, 2, 3], [-3, -2, -1, 0, 1, 2, 3]); xs = range(-3, 3, 240);
      line(A, xs, function (z) { return z; }, { stroke: "#9aa5b1", "stroke-dasharray": "4 3" });
      line(A, xs, function (z) { return z / (1 + s.alpha); }, { stroke: BLUE, "stroke-width": 2.4 });
      line(A, xs, function (z) { return soft(z, s.alpha); }, { stroke: RED, "stroke-width": 2.4 });
      el("rect", { x: A.X(-s.alpha), y: A.t, width: A.X(s.alpha) - A.X(-s.alpha), height: A.b - A.t, fill: RED, "fill-opacity": 0.06 }, side);
      txt(A.l + 6, A.t + 14, "lasso: S(z, α)", { "font-size": 11, fill: RED, "font-weight": 700 }, side);
      txt(A.l + 6, A.t + 28, "ridge: z / (1 + α)", { "font-size": 11, fill: BLUE, "font-weight": 700 }, side);
      txt(A.r - 4, A.b - 6, "α = " + f(s.alpha) + "; shaded: |z| ≤ α → w = 0", { "text-anchor": "end", "font-size": 10.5, fill: MUTED }, side);
    } else if (s.type === "path6") {
      A = sideAxes(0, 3, -0.2, 2.2, "penalty strength α", "weight"); ticks(A, [0, 0.5, 1, 1.5, 2, 2.5, 3], [0, 0.5, 1, 1.5, 2]); xs = range(0, 3, 300);
      var ls = xs.map(function (a) { return lasso(G6, C6, a).w; }), rs = xs.map(function (a) { return ridge(G6, C6, a); });
      [0, 1].forEach(function (j) {
        if (s.l2) line(A, xs, function (a) { return rs[Math.round(a / 3 * 300)][j]; }, { stroke: BLUE, "stroke-width": 2, "stroke-dasharray": j ? "6 3" : "" });
        if (s.l1) line(A, xs, function (a) { return ls[Math.round(a / 3 * 300)][j]; }, { stroke: RED, "stroke-width": 2.2, "stroke-dasharray": j ? "6 3" : "" });
      });
      if (s.l1) [4 / 3, 7 / 3].forEach(function (a) { el("line", { x1: A.X(a), x2: A.X(a), y1: A.t, y2: A.b, stroke: RED, "stroke-opacity": 0.4, "stroke-dasharray": "2 3" }, side); txt(A.X(a), A.t + 12, a < 2 ? "4/3" : "7/3", { "text-anchor": "middle", "font-size": 10, fill: RED }, side); });
      if (s.mark != null) el("line", { x1: A.X(s.mark * (s.move ? rev : 1)), x2: A.X(s.mark * (s.move ? rev : 1)), y1: A.t, y2: A.b, stroke: INK, "stroke-opacity": 0.5 }, side);
      txt(A.r - 4, A.t + 26, "solid: w₁   dashed: w₂", { "text-anchor": "end", "font-size": 10.5, fill: MUTED, class: "rp-lab" }, side);
      txt(A.r - 4, A.t + 40, (s.l1 ? "red: lasso  " : "") + (s.l2 ? "blue: ridge" : ""), { "text-anchor": "end", "font-size": 10.5, fill: MUTED }, side);
    } else if (s.type === "pathD") {
      var P = diabPaths(), isL = s.pen === "l1", rows = isL ? P.lasso : P.ridge, x0 = rows[rows.length - 1].a, x1 = rows[0].a;
      if (!isL) { x0 = rows[0].a; x1 = rows[rows.length - 1].a; }
      side.setAttribute("viewBox", "0 0 420 260");
      var H2 = 260, W2 = 420, l = 44, r = 52, t = 12, b = 34, lo = -40, hi = 47;
      var AX = function (v) { return l + (Math.log10(x1) - Math.log10(v)) / (Math.log10(x1) - Math.log10(x0)) * (W2 - l - r); }, AY = function (v) { return H2 - b - (v - lo) / (hi - lo) * (H2 - t - b); };
      el("rect", { x: l, y: t, width: W2 - l - r, height: H2 - t - b, fill: "#fcfcfd", stroke: "#cbd2d9" }, side);
      for (var e = Math.ceil(Math.log10(x0)); e <= Math.floor(Math.log10(x1)); e++) { el("line", { x1: AX(Math.pow(10, e)), x2: AX(Math.pow(10, e)), y1: t, y2: H2 - b, stroke: "#eef0f2" }, side); txt(AX(Math.pow(10, e)), H2 - b + 13, ["0.001", "0.01", "0.1", "1", "10", "100", "1000", "10⁴"][e + 3], { "text-anchor": "middle", "font-size": 10, fill: MUTED }, side); }
      [-30, -15, 0, 15, 30, 45].forEach(function (v) { el("line", { x1: l, x2: W2 - r, y1: AY(v), y2: AY(v), stroke: v === 0 ? "#9aa5b1" : "#eef0f2" }, side); txt(l - 4, AY(v) + 3.5, v, { "text-anchor": "end", "font-size": 10, fill: MUTED }, side); });
      txt((l + W2 - r) / 2, H2 - 4, "penalty strength α (log scale) — weaker to the right →", { "text-anchor": "middle", "font-size": 11.5, fill: INK }, side);
      txt(11, (t + H2 - b) / 2, "coefficient", { "text-anchor": "middle", "font-size": 11.5, fill: INK, transform: "rotate(-90 11 " + (t + H2 - b) / 2 + ")" }, side);
      var lab = [];
      DIAB.names.forEach(function (nm, j) {
        el("path", { d: rows.map(function (q, i) { return (i ? "L" : "M") + AX(q.a).toFixed(1) + "," + AY(q.w[j]).toFixed(1); }).join(""), fill: "none", stroke: DCOL[j], "stroke-width": 1.7 }, side);
        var left = isL ? rows[rows.length - 1] : rows[0];
        lab.push({ x: W2 - r + 4, y: AY(left.w[j]), s: nm, col: DCOL[j] });
      });
      labels(lab.map(function (q) { return q; }), null);
      if (s.mark) s.mark.forEach(function (a, k) { el("line", { x1: AX(a), x2: AX(a), y1: t, y2: H2 - b, stroke: INK, "stroke-opacity": 0.45, "stroke-dasharray": "3 3" }, side); txt(AX(a) + (k || AX(a) < l + 60 ? 3 : -3), H2 - b - 6, "α = " + f(a, 3), { "text-anchor": k || AX(a) < l + 60 ? "start" : "end", "font-size": 10, fill: INK, class: "rp-lab" }, side); });
    } else if (s.type === "steps") {
      var n = s.w.length - 1, m = Math.floor(rev * n); A = sideAxes(0, n, -0.2, 2.7, "training step", "weight"); ticks(A, [0, 2, 4, 6, 8, 10, 12], [0, 0.5, 1, 1.5, 2, 2.5]);
      [0, 1].forEach(function (j) { var col = j ? PURPLE : AMBER; line(A, [0, n], function () { return s.goal[j]; }, { stroke: col, "stroke-dasharray": "4 3", opacity: 0.6 }); if (m) line(A, range(0, m, m), function (k) { return s.w[Math.round(k)][j]; }, { stroke: col, "stroke-width": 2 }); for (var k = 0; k <= m; k++) el("circle", { cx: A.X(k), cy: A.Y(s.w[k][j]), r: 3, fill: col }, side); });
      txt(A.r - 6, A.t + 14, "orange: w₁   purple: w₂   dashed: ridge solution", { "text-anchor": "end", "font-size": 10.5, fill: MUTED, class: "rp-lab" }, side);
    } else if (s.type === "bv") {
      A = sideAxes(0, 2, 0, 2.2, "penalty strength α", "expected squared error of w"); ticks(A, [0, 0.5, 1, 1.5, 2], [0, 0.5, 1, 1.5, 2]); xs = range(0, 2, 100);
      [[function (a) { return ridgeErr(a, FI.lam, FI.beta, 4, 6)[0]; }, BLUE, "bias²", 1.7], [function (a) { return ridgeErr(a, FI.lam, FI.beta, 4, 6)[1]; }, RED, "variance", 1.7], [function (a) { var e = ridgeErr(a, FI.lam, FI.beta, 4, 6); return e[0] + e[1]; }, INK, "sum", 0.9]].forEach(function (q) { line(A, xs, q[0], { stroke: q[1], "stroke-width": 2.2 }); txt(A.X(q[3]), A.Y(q[0](q[3])) + (q[2] === "bias²" ? 17 : -7), q[2], { "text-anchor": "middle", "font-size": 11, "font-weight": 700, fill: q[1], class: "rp-lab" }, side); });
      el("line", { x1: A.X(s.mark), x2: A.X(s.mark), y1: A.t, y2: A.b, stroke: INK, "stroke-opacity": 0.5 }, side);
    } else if (s.type === "chat") {
      var K = s.d.sub.length - 1, M = Math.floor(rev * K); A = sideAxes(0, K, -0.4, 1.1, "training step", "weight w"); ticks(A, [0, 2, 4, 6, 8, 10, 12, 14], [-0.25, 0, 0.25, 0.5, 0.75, 1]);
      [["sub", MUTED], ["prox", RED]].forEach(function (q) { if (M) line(A, range(0, M, M), function (k) { return s.d[q[0]][Math.round(k)]; }, { stroke: q[1], "stroke-width": 2 }); for (var k = 0; k <= M; k++) el("circle", { cx: A.X(k), cy: A.Y(s.d[q[0]][k]), r: 3, fill: q[1] }, side); });
      txt(A.r - 6, A.t + 14, "grey: sign step · red: proximal step", { "text-anchor": "end", "font-size": 10.5, fill: MUTED, class: "rp-lab" }, side);
    } else if (s.type === "prior") {
      A = sideAxes(-4, 4, 0, 0.8, "weight wⱼ", "density before the data"); ticks(A, [-4, -2, 0, 2, 4], [0, 0.2, 0.4, 0.6, 0.8]); xs = range(-4, 4, 400);
      line(A, xs, function (v) { return Math.exp(-v * v / 2) / Math.sqrt(2 * Math.PI); }, { stroke: BLUE, "stroke-width": 2.4 }); line(A, xs, function (v) { return Math.exp(-Math.abs(v) * Math.SQRT2) / Math.SQRT2; }, { stroke: RED, "stroke-width": 2.4 });
      txt(A.X(0.5), A.Y(0.62), "Laplace (lasso)", { "font-size": 11.5, "font-weight": 700, fill: RED }, side); txt(A.X(1.05), A.Y(0.27), "Gaussian (ridge)", { "font-size": 11.5, "font-weight": 700, fill: BLUE, class: "rp-lab" }, side); txt(A.l + 6, A.t + 14, "same variance, 1", { "font-size": 10.5, fill: MUTED }, side);
    } else if (s.type === "valid") {
      A = sideAxes(0.001, Math.pow(10, 1.5), 0, 3.4, "penalty strength α (log scale)", "mean squared error", true); ticks(A, [0.001, 0.01, 0.1, 1, 10], [0, 1, 2, 3], function (v) { return String(v); });
      line(A, [0.001, 30], function () { return 1; }, { stroke: MUTED, "stroke-dasharray": "3 3" }); txt(A.l + 5, A.Y(1) - 5, "noise 1", { "font-size": 10, fill: MUTED }, side);
      [["train", BLUE, "training"], ["val", AMBER, "new data"]].forEach(function (q) { line(A, VAL.a, function (a) { return VAL[q[0]][VAL.a.indexOf(a)]; }, { stroke: q[1], "stroke-width": 2.4 }); txt(A.X(0.013), A.Y(q[0] === "val" ? 2.85 : 0.5), q[2], { "font-size": 11.5, "font-weight": 700, fill: q[1], class: "rp-lab" }, side); });
      el("line", { x1: A.X(s.mark), x2: A.X(s.mark), y1: A.t, y2: A.b, stroke: INK, "stroke-opacity": 0.5 }, side);
    } else if (s.type === "pathLab") {
      var GL = twin(sh.rho), cl = cFor(sh.wls, GL); A = sideAxes(0, 3, -1.6, 3.1, "penalty strength α", "weight"); ticks(A, [0, 0.5, 1, 1.5, 2, 2.5, 3], [-1, 0, 1, 2, 3]); xs = range(0, 3, 150);
      var wv = xs.map(function (a) { return fit6(s.pen, a, sh.wls, GL); });
      [0, 1].forEach(function (j) { line(A, xs, function (a) { return wv[Math.round(a * 50)][j]; }, { stroke: PCOL[s.pen], "stroke-width": 2.2, "stroke-dasharray": j ? "6 3" : "" }); });
      el("line", { x1: A.X(s.mark), x2: A.X(s.mark), y1: A.t, y2: A.b, stroke: INK, "stroke-opacity": 0.5 }, side); txt(A.r - 4, A.t + 13, "solid: w₁   dashed: w₂", { "text-anchor": "end", "font-size": 10.5, fill: MUTED }, side);
    } else if (s.type === "obj") {
      var GO = twin(sh.rho), J = function (w) { return loss6(w, sh.wls, GO) + s.a[0] * (Math.abs(w[0]) + Math.abs(w[1])) + s.a[1] / 2 * (w[0] * w[0] + w[1] * w[1]); }, vals = s.w.map(J), lo = J(s.best), hi = vals[0] + 1e-6, nn = s.w.length - 1, mm = Math.floor(rev * nn);
      A = sideAxes(0, nn, lo - 0.05 * (hi - lo), hi + 0.08 * (hi - lo), "training step", "loss + penalty"); ticks(A, [0, 10, 20, 30, 40], [lo, (lo + hi) / 2, hi]);
      line(A, [0, nn], function () { return lo; }, { stroke: MUTED, "stroke-dasharray": "4 3" }); if (mm) line(A, range(0, mm, mm), function (k) { return vals[Math.round(k)]; }, { stroke: AMBER, "stroke-width": 2.2 });
      txt(A.r - 6, A.t + 14, "dashed: lowest possible value", { "text-anchor": "end", "font-size": 10.5, fill: MUTED }, side);
    }
  }

  /* ---------- the steps ---------- */
  var ACH = [[0.25, "0.25"], [1, "1"], [3, "3"]];
  function sq(v) { return v < 0 ? "(" + f(v) + ")" : f(v); }
  // how many of the 40 solutions lie outside the picture
  function outside(wls, G, C) {
    var pen = C.pen || "l2", out = function (w) { return w[0] < VW.x0 || w[0] > VW.x1 || w[1] < VW.y0 || w[1] > VW.y1; };
    var L = cloud(wls, G[0][1], C.s2, C.n, C.count), a = L.filter(out).length, b = C.alpha > 0 && pen !== "none" ? L.filter(function (w) { return out(fit6(pen, C.alpha, w, G)); }).length : 0;
    if (!a && !b) return "";
    return " " + [a ? a + " grey" : "", b ? b + " coloured" : ""].filter(Boolean).join(" and ") + (a + b === 1 ? " point lies" : " points lie") + " outside the picture.";
  }
  function bvT(alpha, t) { return ridgeErr(alpha, t.lam, t.beta, t.s2, t.n); }
  function getSteps() {
    var st = [], r1 = ridge(G6, C6, 1);
    // ---------------- 1 · the problem ----------------
    st.push({ phase: "a", title: "Six fields, two weights",
      text: "A farmer tried low and high fertiliser $x_1$ and low and high watering $x_2$ on six fields and measured the yield $y$ in tonnes. Coded as $-1$ and $+1$, both features have mean 0 and variance 1: they are already standardised (03-02). Least squares gives $\\hat y = 10 + 2x_1 + 1x_2$. With two weights, every model is a point $(w_1, w_2)$ in the plot, and the loss is a bowl around the least-squares point. Its contours are ellipses because the two features are correlated ($\\tfrac13$).",
      tex: ["G = \\tfrac1n X^\\top X = \\begin{pmatrix} 1 & \\tfrac13 \\\\ \\tfrac13 & 1 \\end{pmatrix}", "c = \\tfrac1n X^\\top (y - \\bar y) = (\\tfrac73,\\ \\tfrac53)", "w_{\\text{LS}} = G^{-1}c = (2,\\ 1), \\qquad \\bar y = 10"],
      html: tbl(["field", "x₁", "x₂", "yield y"], FX.map(function (x, i) { return [i + 1, x[0] > 0 ? "+1" : "−1", x[1] > 0 ? "+1" : "−1", FY[i]]; })),
      show: { side: { type: "data" }, title: "the loss bowl over (w₁, w₂)" } });
    st.push({ phase: "a", title: "Two thermometers: why weights explode",
      text: "Now two thermometers side by side. Their readings are almost equal (correlation 0.98), so the loss has a long valley: $w_1 + w_2$ is well determined, $w_1 - w_2$ hardly at all. The truth is $(1, 1)$. Forty data sets with 20 readings each give forty least-squares solutions (grey), scattered all along the valley. Switch the penalty on: the same data sets now give the blue points.",
      tex: ["\\text{typical error of } w:\\quad \\sqrt{\\frac{\\sigma^2}{n}\\Big(\\frac{1}{1.98} + \\frac{1}{0.02}\\Big)} \\approx \\sqrt{2.525} \\approx 1.59"],
      ctl: { label: "Ridge α", vals: [[0, "off"], [0.05, "0.05"], [0.2, "0.2"], [1, "1"]], def: 0, again: "▶ New look at the 40 data sets" },
      show: function (a) { return { rho: 0.98, wls: [1, 1], names: TH, center: "truth", anim: 2500, cloud: { s2: 1, n: 20, count: 40, alpha: a }, title: a ? "ridge with α = " + a : "least squares, 40 data sets" }; },
      read: function (a) { var e = bvT(a, TW); return "Expected squared distance from the truth: bias² " + f(e[0], 3) + " + variance " + f(e[1], 3) + " " + rel(e, 3) + "<b>" + f(e[0] + e[1], 3) + "</b>" + (a ? " instead of 2.525." : ".") + outside([1, 1], twin(0.98), { s2: 1, n: 20, count: 40, alpha: a }); } });
    st.push({ phase: "a", title: "A price on large weights",
      text: "Regularisation adds a penalty on the size of the weights, with a strength $\\alpha \\ge 0$. <b>Ridge</b> (L2) charges the sum of squares, <b>lasso</b> (L1) the sum of absolute values. At $\\alpha = 0$ both give least squares. As $\\alpha$ grows, the solutions travel from $(2, 1)$ to $(0, 0)$ on different paths. The intercept is not penalised (it stays $\\bar y = 10$), and the features must be standardised first, or the penalty would depend on their units.",
      tex: ["\\text{ridge: } \\min_w\\ L(w) + \\frac{\\alpha}{2}\\,(w_1^2 + w_2^2)", "\\text{lasso: } \\min_w\\ L(w) + \\alpha\\,(|w_1| + |w_2|)"],
      ctl: { again: "▶ Let α grow again" },
      show: function () { return { paths: ["l1", "l2"], anim: 5000, run: { max: 2.6 }, title: "the two regularisation paths" }; } });
    // ---------------- 2 · ridge ----------------
    st.push({ phase: "r", title: "Ridge: one linear system",
      text: "The ridge objective is a smooth bowl, so set its gradient to zero. The loss contributes $Gw - c$, the penalty $\\alpha w$. The result is the normal equation with $\\alpha$ added to the diagonal. This also makes the matrix invertible when features are perfectly dependent (03-01). The second plot shows both weights against $\\alpha$: they approach zero but never reach it.",
      tex: ["Gw - c + \\alpha w = 0 \\iff (G + \\alpha I)\\,w = c", "\\alpha = 1:\\ \\begin{pmatrix} 2 & \\tfrac13 \\\\ \\tfrac13 & 2 \\end{pmatrix} w = \\begin{pmatrix} \\tfrac73 \\\\ \\tfrac53 \\end{pmatrix}", "w = (\\tfrac{37}{35},\\ \\tfrac{23}{35}) \\approx " + vec(r1)],
      ctl: { label: "α", vals: ACH, def: 1 },
      show: function (a) { return { paths: ["l2"], sols: [{ pen: "l2", alpha: a, label: "α = " + a }], side: { type: "path6", l2: true, mark: a }, title: "ridge with α = " + a }; },
      read: function (a) { var w = ridge(G6, C6, a); return "α = " + a + ": w " + rel(w) + "(<b>" + f(w[0]) + ", " + f(w[1]) + "</b>)"; } });
    st.push({ phase: "r", title: "Ridge shrinks along the eigenvectors",
      text: "Why does the path curve? Along each eigenvector of $G$ (dashed lines), ridge multiplies the least-squares component by $\\lambda_k/(\\lambda_k + \\alpha)$. The direction in which the data say less (small $\\lambda$) shrinks more. Open circles: components of $w_{\\text{LS}}$. Filled: components of the ridge solution. No factor is ever 0, so ridge removes no component. A single weight can pass through zero at one $\\alpha$, but it does not stay there.",
      tex: ["\\lambda_1 = \\tfrac43 \\text{ along } (1, 1), \\qquad \\lambda_2 = \\tfrac23 \\text{ along } (1, -1)", "\\alpha = 1:\\ \\ \\frac{4/3}{7/3} = \\tfrac47, \\qquad \\frac{2/3}{5/3} = \\tfrac25", "w = \\tfrac47\\cdot\\tfrac32\\,(1, 1) + \\tfrac25\\cdot\\tfrac12\\,(1, -1)"],
      ctl: { label: "α", vals: ACH, def: 1 },
      show: function (a) { return { eig: true, alpha: a, paths: ["l2"], faint: true, sols: [{ pen: "l2", alpha: a }], side: { type: "path6", l2: true, mark: a }, title: "shrinkage along the eigenvectors" }; },
      read: function (a) { return "α = " + a + ": factors <b>" + f(4 / 3 / (4 / 3 + a), 3) + "</b> along (1, 1) and <b>" + f(2 / 3 / (2 / 3 + a), 3) + "</b> along (1, −1). Their sum, " + f(4 / 3 / (4 / 3 + a) + 2 / 3 / (2 / 3 + a), 3) + ", counts the weights that are still free."; } });
    st.push({ phase: "r", title: "The circle view",
      text: "The same solution has a second reading: the point of smallest loss inside a circle $\\lVert w\\rVert_2 \\le r$. Picture the loss contours growing from the least-squares point until one first touches the circle (dashed). There the downhill direction $-\\nabla L$ (green) points straight out of the circle, along $w$ itself (black). That is exactly the ridge equation. The two arrows are equal; they are drawn side by side so that you can see both. A larger $\\alpha$ means a smaller circle.",
      tex: ["-\\nabla L(w) = c - Gw = \\alpha\\, w", "\\alpha = 1:\\ \\ c - Gw = w \\approx " + vec(r1)],
      ctl: { label: "α", vals: ACH, def: 1 },
      show: function (a) { return { sols: [{ pen: "l2", alpha: a, touch: true, grad: true }], side: { type: "path6", l2: true, mark: a }, title: "the smallest loss inside the circle" }; },
      read: function (a) { var w = ridge(G6, C6, a); return "α = " + a + ": radius r " + rel(Math.hypot(w[0], w[1])) + "<b>" + f(Math.hypot(w[0], w[1])) + "</b>"; } });
    var wk = walk(G6, C6, 0, 1, 0.4, [0, 2.5], 12);
    st.push({ phase: "r", title: "Weight decay: ridge during training",
      text: "Train by gradient descent and look at one step. The penalty contributes $-\\eta\\alpha w$, so every step first multiplies all weights by $1 - \\eta\\alpha$ and then makes the usual data step. That is why the L2 penalty is called <b>weight decay</b> in deep learning. With $\\eta = 0.4$ and $\\alpha = 1$ the weights lose 40% per step (black), and the data push them back (green). Where both balance, the walk has arrived at the ridge solution.",
      tex: ["w \\leftarrow w - \\eta(\\nabla L + \\alpha w) = (1 - \\eta\\alpha)\\,w - \\eta\\nabla L", "0.6\\,(0,\\ 2.5) - 0.4\\,\\nabla L = (0,\\ 1.5) + (0.6,\\ -\\tfrac13)"],
      html: tbl(["step", "w₁", "w₂"], wk.slice(0, 6).map(function (w, k) { return [k, f(w[0]), f(w[1])]; })),
      ctl: { again: "▶ Watch the training" },
      show: function () { return { anim: 5000, walk: wk, decay: true, sols: [{ pen: "l2", alpha: 1, label: "ridge, α = 1", below: true }], side: { type: "steps", w: wk, goal: r1 }, title: "gradient descent with weight decay" }; } });
    var BA = 0.38;
    st.push({ phase: "r", title: "Why a wrong answer can be the better one",
      text: "Suppose the true weights are $(2, 1)$ and each yield is off by about 2 tonnes ($\\sigma^2 = 4$). Least squares is right on average, but single experiments scatter. Ridge moves the average away from the truth (bias) and pulls the cloud together (variance). This is the trade-off of 03-04 with a continuous dial. For a small $\\alpha$ the variance always falls faster than the bias² rises.",
      tex: ["\\text{bias}^2 = \\sum_k \\Big(\\frac{\\alpha\\,\\beta_k}{\\lambda_k + \\alpha}\\Big)^2", "\\text{variance} = \\frac{\\sigma^2}{n}\\sum_k \\frac{\\lambda_k}{(\\lambda_k + \\alpha)^2}"],
      after: "$\\beta_k$: true component along eigenvector $k$, here $3/\\sqrt2$ and $1/\\sqrt2$.",
      ctl: { label: "α", vals: [[0, "0"], [0.1, "0.1"], [BA, "0.38"], [1, "1"], [2, "2"]], def: BA, again: "▶ 40 experiments" },
      show: function (a) { return { center: "truth", anim: 2000, cloud: { s2: 4, n: 6, count: 40, alpha: a }, side: { type: "bv", mark: a }, title: "40 experiments, α = " + a }; },
      read: function (a) { var e = bvT(a, FI); return "bias² " + f(e[0], 3) + " + variance " + f(e[1], 3) + " " + rel(e, 3) + "<b>" + f(e[0] + e[1], 3) + "</b> (least squares 1.5, best 0.996 at α = 0.38)." + outside(WLS, G6, { s2: 4, n: 6, count: 40, alpha: a }); } });
    // ---------------- 3 · lasso ----------------
    st.push({ phase: "l", title: "Lasso with one weight",
      text: "The lasso objective has a corner at $w = 0$. Start with one standardised feature: the loss is $\\tfrac12(w - z)^2$ plus a constant, where $z$ is the least-squares weight. For $w > 0$ the derivative of the objective is $w - z + \\alpha$, zero at $w = z - \\alpha$. This is on the correct side only if $z > \\alpha$. For $w < 0$ it is the mirror image. Otherwise the minimum is the corner itself. Together this is <b>soft thresholding</b>: move $z$ towards zero by $\\alpha$, and stop at zero.",
      tex: ["f(w) = \\tfrac12 (w - z)^2 + \\alpha|w|", "w^* = S(z, \\alpha) = \\begin{cases} z - \\alpha & z > \\alpha \\\\ 0 & |z| \\le \\alpha \\\\ z + \\alpha & z < -\\alpha \\end{cases}"],
      ctl: { label: "z = 2, α", vals: [0, 0.5, 1, 1.5, 2, 3].map(function (a) { return [a, String(a)]; }), def: 1 },
      show: function (a) { return { hidePlane: true, side: { type: "curve", pen: "l1", z: 2, alpha: a, alphas: [0, a].filter(function (v, i, q) { return q.indexOf(v) === i; }) } }; },
      read: function (a) { return "z = 2, α = " + a + ": w* = S(2, " + a + ") = <b>" + f(soft(2, a)) + "</b>"; } });
    st.push({ phase: "l", title: "Subtract, or divide",
      text: "Do the same for ridge with one weight: the minimum of $\\tfrac12(w - z)^2 + \\tfrac{\\alpha}{2}w^2$ is $w = z/(1 + \\alpha)$. The plot draws both rules as maps from the least-squares weight $z$ to the penalised weight. Ridge <b>divides</b>: with one weight, every $z$ shrinks by the same factor. Lasso <b>subtracts</b> a fixed amount, and every $|z| \\le \\alpha$ (shaded) becomes exactly 0.",
      tex: ["\\text{ridge: } \\frac{z}{1 + \\alpha}, \\qquad \\text{lasso: } S(z, \\alpha)", "\\alpha = 1,\\ z = 0.6:\\quad 0.3 \\ \\text{ and }\\ 0", "\\alpha = 1,\\ z = 2.5:\\quad 1.25 \\ \\text{ and }\\ 1.5"],
      ctl: { label: "α", vals: [[0.5, "0.5"], [1, "1"], [2, "2"]], def: 1 },
      show: function (a) { return { hidePlane: true, side: { type: "maps", alpha: a } }; },
      read: function (a) { return "α = " + a + ": both rules give the same weight at |z| = " + f(1 + a) + ". Below it lasso shrinks more, above it ridge does."; } });
    st.push({ phase: "l", title: "Why exactly zero: the kink",
      text: "Look closely at $w = 0$ with $\\alpha = 1$. The penalty $\\alpha|w|$ has a kink there: its slope jumps from $-\\alpha$ to $+\\alpha$. The squared part has slope $-z$. With $z = 0.6$ the objective (red) rises to the right with slope 0.4, and it rises to the left as well, because its slope there is $-1.6$. So zero is the minimum. The ridge objective (blue, dashed) has slope $-z$ at the origin, so any pull moves its minimum away from zero.",
      tex: ["f'(0^-) = -z - \\alpha, \\qquad f'(0^+) = -z + \\alpha", "w^* = 0 \\iff f'(0^-) \\le 0 \\le f'(0^+)", "\\iff |z| \\le \\alpha"],
      ctl: { label: "z", vals: [[0.6, "0.6"], [1, "1"], [1.6, "1.6"], [-0.6, "−0.6"]], def: 0.6 },
      show: function (z) { return { hidePlane: true, side: { type: "curve", pen: "l1", z: z, alpha: 1, kink: true, also: true } }; },
      read: function (z) { return "z = " + f(z) + ": slopes " + f(-z - 1, 2) + " and " + f(1 - z, 2) + " at zero; lasso weight <b>" + f(soft(z, 1)) + "</b>, ridge weight " + f(z / 2) + "."; } });
    var ch = chatter(0.6, 1, 0.3, 1, 14);
    st.push({ phase: "l", title: "Training with a kink",
      text: "Can plain gradient descent find this zero? With the slope $\\operatorname{sign}(w)$ of $|w|$, the weight jumps over zero and is thrown back, again and again (grey). The cure: make the gradient step on the loss only, and then apply soft thresholding with $\\eta\\alpha$. This <b>proximal</b> step lands on zero and stays there (red). Here $z = 0.6$, $\\alpha = 1$, $\\eta = 0.3$, start at 1.",
      tex: ["w \\leftarrow S\\big(w - \\eta\\nabla L(w),\\ \\eta\\alpha\\big)", "\\text{step 4: } S(0.23614,\\ 0.3) = 0"],
      html: tbl(["step", "sign step", "proximal step"], [0, 1, 2, 3, 4, 5, 6].map(function (k) { return [k, f(ch.sub[k], 3), f(ch.prox[k], 3)]; })),
      ctl: { again: "▶ Run again" },
      show: function () { return { hidePlane: true, anim: 4000, side: { type: "chat", d: ch } }; } });
    var cd = lasso(G6, C6, 0.5, [0, 0], 9), cdf = lasso(G6, C6, 0.5);
    st.push({ phase: "l", title: "Coordinate descent: one weight at a time",
      text: "With two weights, hold $w_2$ fixed: minimising over $w_1$ is a one-weight problem with $z = c_1 - G_{12}w_2$. So update $w_1$ by soft thresholding, then $w_2$, and repeat. Each update can only lower the objective, and the steps run parallel to the axes (orange). With $\\alpha = 0.5$ they converge to $" + vec(cdf.w) + "$. scikit-learn's <code>Lasso</code> works this way.",
      tex: ["w_j \\leftarrow \\frac{S\\big(c_j - \\sum_{k \\ne j} G_{jk} w_k,\\ \\alpha\\big)}{G_{jj}}", "w_1 \\leftarrow S(\\tfrac73,\\ 0.5) = \\tfrac{11}{6}", "w_2 \\leftarrow S(\\tfrac53 - \\tfrac13 \\cdot \\tfrac{11}{6},\\ 0.5) = \\tfrac59 \\approx " + f(cd.log[2].w[1])],
      html: tbl(["update", "weight", "z", "new w"], cd.log.slice(1).map(function (s, k) { return [k + 1, "w" + (s.j === 0 ? "₁" : "₂"), f(s.z), f(s.w[s.j])]; })),
      ctl: { again: "▶ Watch the steps" },
      show: function () { return { anim: 5000, cd: cd.log, sols: [{ pen: "l1", alpha: 0.5, label: "α = 0.5", left: true }], side: { type: "path6", l1: true, mark: 0.5 }, title: "coordinate descent, α = 0.5" }; } });
    st.push({ phase: "l", title: "The diamond view",
      text: "Lasso also has a constraint reading: the smallest loss inside the diamond $|w_1| + |w_2| \\le t$. For $\\alpha = \\tfrac43$ the growing contours first touch it at its <b>corner</b> $(1, 0)$ (red), so $w_2$ is exactly zero. A circle with the same limit 1 (blue) is touched where both weights are non-zero. The corners stick out along the axes, so an ellipse often meets a corner first. A circle has no corners.",
      tex: ["\\text{lasso, } \\alpha = \\tfrac43:\\ \\ (1,\\ 0), \\quad |w_1| + |w_2| = 1", "\\text{ridge, same limit: } \\approx " + vec(ridge(G6, C6, ridgeForRadius(1, WLS)), 3) + ", \\quad \\lVert w\\rVert_2 = 1"],
      ctl: { label: "lasso α", vals: [[1, "1"], [4 / 3, "4/3"], [2, "2"]], def: 4 / 3 },
      show: function (a) { var w = fit6("l1", a, WLS), t = Math.abs(w[0]) + Math.abs(w[1]); return { sols: [{ pen: "l1", alpha: a, touch: true, label: "lasso" }, { pen: "l2", alpha: ridgeForRadius(t, WLS), touch: true, label: "ridge" }], side: { type: "path6", l1: true, mark: a }, title: "same limit: diamond and circle" }; },
      read: function (a) { var w = fit6("l1", a, WLS), t = Math.abs(w[0]) + Math.abs(w[1]), r = ridge(G6, C6, ridgeForRadius(t, WLS)); return "lasso α = " + (a === 4 / 3 ? "4/3" : a) + ", limit " + f(t, 3) + ": lasso (<b>" + f(w[0], 3) + ", " + f(w[1], 3) + "</b>), ridge (" + f(r[0], 3) + ", " + f(r[1], 3) + ")"; } });
    // ---------------- 4 · paths and choices ----------------
    st.push({ phase: "p", title: "The whole lasso path, exactly",
      text: "While both weights are positive, the lasso condition is $Gw = c - \\alpha(1, 1)$, so the solution moves on a straight line. It reaches the axis at $\\alpha = \\tfrac43$. From there $w_2$ stays 0 and $w_1 = \\tfrac73 - \\alpha$ until $\\alpha = \\tfrac73$. The lasso path is <b>piecewise linear</b>, and weights leave one by one. The ridge path is a smooth curve that reaches zero only at infinity.",
      tex: ["\\alpha \\le \\tfrac43:\\ \\ w = (2,\\ 1) - \\tfrac34\\alpha\\,(1,\\ 1)", "\\tfrac43 \\le \\alpha \\le \\tfrac73:\\ \\ w = (\\tfrac73 - \\alpha,\\ 0)"],
      ctl: { again: "▶ Let α grow from 0 to 2.6" },
      show: function () { return { anim: 6000, paths: ["l1", "l2"], run: { max: 2.6, shapes: true }, side: { type: "path6", l1: true, l2: true, mark: 2.6, move: true }, title: "lasso and ridge paths" }; } });
    var P = diabPaths();
    function keep(a) { var w = lasso(DIAB.G, DIAB.c, a).w; return DIAB.names.filter(function (nm, j) { return Math.abs(w[j]) > 1e-12; }); }
    st.push({ phase: "p", title: "Ten features: the diabetes data",
      text: "A real problem: 442 patients, ten standardised features (age, sex, body-mass index bmi, blood pressure bp, six blood measurements s1–s6), and the disease progression after one year (03-01). Read the lasso path from left to right: at the largest $\\alpha$ every weight is zero. As the penalty relaxes, the first features enter one at a time, bmi and s5 before the others. A feature can also leave again: near $\\alpha = 0.1$ the weight of s3 is zero once more, and then it comes back with the other sign. On the right the weights approach least squares, where s1 and s2 have large opposite weights: they are strongly correlated (0.90), like the two thermometers.",
      tex: ["\\alpha_{\\max} = \\max_j |c_j| \\approx " + f(P.amax, 2), "\\text{least squares: } w_{\\text{s1}} \\approx " + f(P.ols[4], 1) + ", \\ \\ w_{\\text{s2}} \\approx " + f(P.ols[5], 1)],
      ctl: { label: "α", vals: [40, 30, 20, 10, 5, 1, 0.1].map(function (a) { return [a, String(a)]; }), def: 20 },
      show: function (a) { return { hidePlane: true, side: { type: "pathD", pen: "l1", mark: [a] } }; },
      read: function (a) { var k = keep(a); return "α = " + a + ": <b>" + k.length + "</b> feature" + (k.length === 1 ? "" : "s") + " kept (" + k.join(", ") + ")"; } });
    st.push({ phase: "p", title: "Ridge on the same ten features",
      text: "Along the ridge path all ten weights change smoothly, and for a large $\\alpha$ all of them go towards zero. The large least-squares weights of s1 and s2 collapse first, because they live in a direction with a tiny eigenvalue. Some weights change their sign on the way, for example s1, and some grow for a while, for example s6. None of the weights stays at zero. The factors $\\lambda_k/(\\lambda_k + \\alpha)$ add up to the <b>effective number of weights</b>, which falls from 10 towards 0.",
      tex: ["\\text{df}(\\alpha) = \\sum_{k=1}^{10} \\frac{\\lambda_k}{\\lambda_k + \\alpha}"],
      ctl: { label: "α", vals: [0.001, 0.01, 0.1, 1, 10, 100].map(function (a) { return [a, String(a)]; }), def: 0.1 },
      show: function (a) { return { hidePlane: true, side: { type: "pathD", pen: "l2", mark: [a] } }; },
      read: function (a) { var w = ridge(DIAB.G, DIAB.c, a); return "α = " + a + ": s1 ≈ " + f(w[4], 1) + ", s2 ≈ " + f(w[5], 1) + ", bmi ≈ " + f(w[2], 1) + "; effective number of weights <b>" + f(df(DIAB.G, a), 2) + "</b>"; } });
    st.push({ phase: "p", title: "Twins: share, choose, or both",
      text: "Two features with correlation 0.95 and a least-squares solution of $(1.6, 0.2)$. Ridge cares about the difference: it moves both weights towards each other. Lasso drops the weaker twin. The <b>elastic net</b> uses both penalties at once: it can set weights to zero and still keeps strong twins closer together.",
      tex: ["\\min_w\\ L(w) + \\alpha\\Big(\\rho\\lVert w\\rVert_1 + \\frac{1 - \\rho}{2}\\lVert w\\rVert_2^2\\Big)"],
      after: "$\\rho$ mixes the two penalties. Here $\\rho = \\tfrac12$.",
      ctl: { label: "α = 0.5", vals: [["l2", "ridge"], ["l1", "lasso"], ["en", "elastic net"]], def: "l2" },
      show: function (p) { return { rho: 0.95, wls: [1.6, 0.2], names: ["w₁ (twin 1)", "w₂ (twin 2)"], paths: [p], sols: [{ pen: p, alpha: 0.5, touch: p !== "en" }], title: { l2: "ridge", l1: "lasso", en: "elastic net" }[p] + ", α = 0.5" }; },
      read: function (p) { var w = fit6(p, 0.5, [1.6, 0.2], twin(0.95)); return "w " + rel(w, 3) + "(<b>" + f(w[0], 3) + ", " + f(w[1], 3) + "</b>)"; } });
    st.push({ phase: "p", title: "What the penalties believe",
      text: "A penalty can be read as an opinion about the weights before any data arrive (03-06 explains the method). Ridge belongs to a bell curve: weights are probably small, and very large ones are almost impossible. Lasso belongs to the Laplace density: a sharp peak at zero with heavier tails. The more noise and the fewer data, the more the opinion counts.",
      tex: ["w_j \\sim \\mathcal N(0, \\tau^2):\\quad \\alpha = \\frac{\\sigma^2}{n\\,\\tau^2}", "p(w_j) \\propto e^{-|w_j|/b}:\\quad \\alpha = \\frac{\\sigma^2}{n\\,b}"],
      show: { hidePlane: true, side: { type: "prior" } } });
    st.push({ phase: "p", title: "Choose α with data the model has not seen",
      text: "200 features, 300 examples, every true weight 0.1, noise variance 1. The training error (blue) is smallest without a penalty, so it cannot choose $\\alpha$. The error on 1,000 new examples (orange) has the U shape of 03-04. The opinion of the last step suggests $\\alpha = 1/(300 \\cdot 0.1^2) = \\tfrac13$, close to the lowest point. In practice nobody knows $\\tau$, so $\\alpha$ is chosen with validation data or cross-validation (03-15).",
      ctl: { label: "α", vals: [[0.001, "0.001"], [0.03, "0.03"], [0.1, "0.1"], [1 / 3, "1/3"], [1, "1"], [10, "10"]], def: 1 / 3 },
      show: function (a) { return { hidePlane: true, side: { type: "valid", mark: a } }; },
      read: function (a) { var v = VAL.marks[f(a, 3)]; return "α = " + (a === 1 / 3 ? "1/3" : a) + ": training error " + f(v[0], 2) + ", new data <b>" + f(v[1], 2) + "</b>, effective weights " + f(v[2], 0) + " of 200, |w| ≈ " + f(v[3], 2) + " (truth 1.41)"; } });
    return st;
  }

  /* ---------- "Train it yourself" ---------- */
  function clamp(v, a, b) { return Math.min(b, Math.max(a, v)); }
  function fresh() { return { pen: "l1", alpha: 0.8, rho: 1 / 3, wls: WLS.slice(), start: null, cloud: false }; }
  var T = fresh(), LT = { svg: app.querySelector("#lab-plot"), side: app.querySelector("#lab-side"), legend: app.querySelector("#lab-legend") }, ltm = null, lrev = 1;
  if (["l1", "l2", "en", "none"].indexOf(hash.pen) >= 0) T.pen = hash.pen;
  if (hash.alpha && isFinite(parseFloat(hash.alpha))) T.alpha = clamp(parseFloat(hash.alpha), 0, 3);
  if (hash.rho && isFinite(parseFloat(hash.rho))) T.rho = clamp(parseFloat(hash.rho), -0.95, 0.95);
  if (hash.w) { var ww = hash.w.split(",").map(parseFloat); if (ww.length === 2 && ww.every(isFinite)) T.wls = [clamp(ww[0], -1.2, 3), clamp(ww[1], -1.4, 2.8)]; }
  var PN = { l1: "L1 (lasso)", l2: "L2 (ridge)", en: "elastic net", none: "no penalty" };
  function pens() { return T.pen === "l1" ? [T.alpha, 0] : T.pen === "l2" ? [0, T.alpha] : T.pen === "en" ? [T.alpha / 2, T.alpha / 2] : [0, 0]; }
  function fw(v) { return Math.abs(v) > 1e-12 && Math.abs(v) < 5e-4 ? "≈ 0" : f(v, 3); }   // a tiny weight is not exactly zero
  function labWalk() { var q = pens(); return walk(twin(T.rho), cFor(T.wls, twin(T.rho)), q[0], q[1], 1 / (1 + Math.abs(T.rho) + q[1]), T.start, 40); }
  function drawLab() {
    var GR = twin(T.rho), w = fit6(T.pen, T.alpha, T.wls, GR), zeros = w.filter(function (v) { return Math.abs(v) < 1e-12; }).length, q = pens(), n1 = Math.abs(w[0]) + Math.abs(w[1]), n2 = Math.hypot(w[0], w[1]);
    var sh = { rho: T.rho, wls: T.wls, names: ["w₁", "w₂"], paths: T.pen === "none" ? [] : [T.pen], faint: true, sols: [{ pen: T.pen, alpha: T.alpha, touch: T.pen === "l1" || T.pen === "l2" }], title: PN[T.pen] + (T.pen === "none" ? "" : ", α = " + f(T.alpha, 2)) };
    if (T.cloud) { sh.cloud = { s2: 4, n: 20, count: 40, pen: T.pen, alpha: T.alpha }; sh.center = "truth"; }
    if (T.start) { sh.walk = labWalk(); sh.side = { type: "obj", w: sh.walk, best: w, a: q }; } else sh.side = { type: "pathLab", pen: T.pen, mark: T.alpha };
    drawPlane(LT, sh, lrev); drawSide(LT, sh, lrev);
    app.querySelector("#lab-pen").value = T.pen; app.querySelector("#lab-alpha").value = Math.round(T.alpha * 100); app.querySelector("#lab-av").textContent = f(T.alpha, 2);
    app.querySelector("#lab-rho").value = Math.round(T.rho * 100); app.querySelector("#lab-rv").textContent = minus(f(T.rho, 2));
    app.querySelector("#lab-out").innerHTML = minus((T.cloud ? "Truth (" : "Least squares (") + f(T.wls[0], 2) + ", " + f(T.wls[1], 2) + ")" + (T.pen === "none" ? ", no penalty. " : (T.cloud ? ". Without noise, the penalised solution would be (<b>" : ", penalised solution (<b>") + fw(w[0]) + ", " + fw(w[1]) + "</b>), <b>" + zeros + "</b> weight" + (zeros === 1 ? "" : "s") + " exactly zero. ") + "|w|₁ " + rel(n1, 3) + f(n1, 3) + ", |w|₂ " + rel(n2, 3) + f(n2, 3) + "." +
      (T.start ? (function () { var W = sh.walk, k = 0; while (k < W.length - 1 && Math.hypot(W[k][0] - w[0], W[k][1] - w[1]) > 0.01) k++; return "<br>Training from (" + f(T.start[0], 2) + ", " + f(T.start[1], 2) + "): " + (Math.hypot(W[k][0] - w[0], W[k][1] - w[1]) <= 0.01 ? "within 0.01 of the solution after <b>" + k + "</b> step" + (k === 1 ? "." : "s.") : "not there after 40 steps."); })() : "") +
      (T.cloud ? "<br>Grey: least squares on 40 noisy data sets (20 examples, σ = 2)." + (T.pen !== "none" && T.alpha > 0 ? " Coloured: the penalised solutions." : "") + outside(T.wls, GR, sh.cloud) : ""));
  }
  function runLab() { clearTimeout(ltm); var t0 = Date.now(); (function tick() { lrev = Math.min(1, (Date.now() - t0) / 3500); drawLab(); if (lrev < 1) ltm = setTimeout(tick, 40); })(); }
  function still() { clearTimeout(ltm); lrev = 1; drawLab(); }
  app.querySelector("#lab-pen").addEventListener("change", function () { T.pen = this.value; still(); });
  app.querySelector("#lab-alpha").addEventListener("input", function () { T.alpha = parseInt(this.value, 10) / 100; still(); });
  app.querySelector("#lab-rho").addEventListener("input", function () { T.rho = parseInt(this.value, 10) / 100; still(); });
  app.querySelector("#lab-train").addEventListener("click", function () { T.cloud = false; T.start = T.start || [-1, 2.5]; runLab(); });
  app.querySelector("#lab-cloud").addEventListener("click", function () { T.start = null; T.cloud = true; runLab(); });
  app.querySelector("#lab-reset").addEventListener("click", function () { T = fresh(); still(); });
  var dragging = false;
  function ptr(ev) { var r = LT.svg.getBoundingClientRect(); return [iX((ev.clientX - r.left) / r.width * PW), iY((ev.clientY - r.top) / r.height * PH)]; }
  LT.svg.addEventListener("pointerdown", function (ev) {
    var p = ptr(ev); ev.preventDefault();
    if (Math.hypot(p[0] - T.wls[0], p[1] - T.wls[1]) * SC <= 24) { dragging = true; try { LT.svg.setPointerCapture(ev.pointerId); } catch (e) { /* synthetic events */ } return; }
    if (p[0] < VW.x0 || p[0] > VW.x1 || p[1] < VW.y0 || p[1] > VW.y1) return;
    T.start = p; T.cloud = false; runLab();
  });
  LT.svg.addEventListener("pointermove", function (ev) { if (!dragging) return; var p = ptr(ev); T.wls = [clamp(p[0], -1.2, 3), clamp(p[1], -1.4, 2.8)]; still(); });
  ["pointerup", "pointercancel"].forEach(function (k) { LT.svg.addEventListener(k, function () { dragging = false; }); });

  /* ---------- running a step ---------- */
  var MT_ = { svg: app.querySelector("#rp-plot"), side: app.querySelector("#rp-side"), legend: app.querySelector("#rp-legend") };
  var ctl = app.querySelector("#rp-ctl"), out = app.querySelector("#rp-out"), show = {}, rev = 1, tm = null, cur = null, pick = null;
  function draw() { if (!show.hidePlane) drawPlane(MT_, show, rev); drawSide(MT_, show, rev); }
  function play() { clearTimeout(tm); var t0 = Date.now(), dur = show.anim; if (!dur) { rev = 1; draw(); return; } (function tick() { rev = Math.min(1, (Date.now() - t0) / dur); draw(); if (rev < 1) tm = setTimeout(tick, 40); })(); }
  function apply() {
    show = typeof cur.show === "function" ? cur.show(pick) : cur.show || {};
    app.querySelector(".rp-plotbox").classList.toggle("rp-sideonly", !!show.hidePlane);
    MT_.side.style.display = show.side ? "" : "none";
    var c = cur.ctl, h = "";
    if (c && c.vals) h += "<span>" + c.label + ":</span>" + c.vals.map(function (v, k) { return '<button type="button" data-k="' + k + '"' + (v[0] === pick ? ' class="on"' : "") + ">" + v[1] + "</button>"; }).join("");
    if (c && c.again) h += '<button type="button" data-k="again">' + c.again + "</button>";
    ctl.innerHTML = h; out.innerHTML = cur.read ? minus(cur.read(pick)) : "";
    play();
  }
  ctl.addEventListener("click", function (ev) { var b = ev.target.closest("button"); if (!b) return; stepper.stop(); if (b.getAttribute("data-k") !== "again") pick = cur.ctl.vals[+b.getAttribute("data-k")][0]; apply(); });
  drawLab();
  var stepper = Stepper({
    bar: app.querySelector("#rp-bar"), card: card,
    phases: [{ key: "a", label: "1 · The problem" }, { key: "r", label: "2 · Ridge (L2)" }, { key: "l", label: "3 · Lasso (L1)" }, { key: "p", label: "4 · Paths & choices" }],
    getSteps: getSteps, cardLabel: "Formula",
    onStep: function (i, s) { cur = s; pick = s.ctl && s.ctl.vals ? s.ctl.def : null; apply(); },
    playMs: 7000,
  });
  window.RegPathApi = { lab: function () { return T; }, steps: getSteps, stepper: function () { return stepper; } };
}
