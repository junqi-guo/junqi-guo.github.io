/* Stochastic and mini-batch gradient descent, step by step: twelve points and a line y = w u + c (u = centred input).
 * Part 1: the gradient is an average; every C(12, B) batch enumerated; random draws; the 1/B law; signal against noise.
 * Part 2: animated walks with B = 1, 4 and 12, one epoch and a fair race per example processed.
 * Part 3: the noise floor, by hand for the intercept alone, then measured; decaying rates; growing batches.
 * Part 4: the largest stable learning rate per batch size, the linear scaling rule, shuffling, real training loops.
 * Self-written for the Hands-on AI Teaching Studio. Licence: MIT.
 * demo-builds/check_sgd.py checks every number against NumPy.
 * URL hash: #step=N, #b=1|2|3|4|6|12, #eta=0.05, #decay=1, #order=shuffle.
 */
/* What the signs of each step mean, by step title; stepper.js shows the line below the formulas. */
if (typeof window !== "undefined") window.StepperSymbols = {
  "The gradient is an average of twelve": "$x$ is the input, $\\hat y$ the prediction, $w$ the slope and $c$ the intercept. $e_i$ is the error of example $i$, $\\nabla\\ell_i$ its gradient, $\\eta$ the learning rate, and $\\nabla L$ the gradient of the whole loss $L$.",
  "A mini-batch estimates the average": "$\\mathcal B$ is the batch, $g_{\\mathcal B}$ the mean gradient of its examples, and $\\lVert\\cdot\\rVert$ the length.",
  "Right on average: all 220 batches": "$\\sum_{\\mathcal B}$ adds up over all batches, and $g_{\\mathcal B}$ is the mean gradient of one batch.",
  "The scatter shrinks like 1/B": "$\\mathbb E$ is the average over all batches, $g_{\\mathcal B}$ is the mean gradient of one batch, and $n$ is the number of examples.",
  "Signal against noise": "$\\sigma^2$ is the mean squared miss of a single example at the current point, and $\\lVert\\cdot\\rVert$ is the length.",
  "One epoch of SGD: twelve noisy steps": "$\\theta$ stands for both parameters, $\\nabla\\ell_i$ is the gradient of example $i$, and $\\leftarrow$ means “is replaced by”.",
  "Mini-batches: fewer, steadier steps": "$n$ is the number of examples and $B$ the batch size.",
  "A fair race: per example processed": "$L^*$ is the smallest possible loss, and $w^*$ and $c^*$ are the parameters that reach it.",
  "The best first step depends on the batch": "$\\mathbb E[L_{\\text{new}}]$ is the average loss after the step, over all possible batches. $H$ is the matrix of the second derivatives, and $\\Sigma$ is the covariance matrix of the per-example gradients. $\\operatorname{tr}$ adds up the numbers on the diagonal of a matrix.",
  "At the minimum the noise does not stop": "$w^*$ and $c^*$ are the best slope and intercept. $\\Sigma$ is the covariance matrix of the per-example gradients, and $\\operatorname{tr}$ adds up the numbers on its diagonal.",
  "Pull against kick, with one parameter": "$V$ is the variance of $d$, and $s^2$ is the variance of the gradient of one example for the intercept. $L^*$ is the smallest possible loss.",
  "The noise floor grows with η/B": "$\\mathbb E[L]$ is the average loss, $L^*$ the smallest possible one, and $\\operatorname{tr}\\Sigma$ the noise of step 11.",
  "Way out 1: shrink the step": "$\\eta_t$ is the learning rate at the moment, and $\\eta_0$ is the first one.",
  "The ideal decay is a running average": "$c_t$ is the intercept after $t$ steps, $c^*$ the best one, and $a_i$ the value that example $i$ asks for. $\\mathbb E$ is the average over all possible runs, and $L^*$ is the smallest possible loss.",
  "Bigger batches tolerate bigger steps": "$\\lambda_{\\max}$ is the largest curvature. $k_i$ is the curvature of example $i$ along the slope, $\\mathbb E[k]$ the mean and $\\operatorname{Var}[k]$ the variance of these numbers.",
  "Double the batch, double the rate": "$\\eta$ is the learning rate and $B$ the batch size.",
  "Draw at random, or shuffle?": "$n$ is the number of examples, and $e \\approx 2.718$.",
  "What real training loops do": "$g_{\\mathcal B}(\\theta)$ is the mean gradient of the batch, and $\\eta_t$ the learning rate of the step.",
};
function SgdDemo() {
  "use strict";
  var U = window.StepperUtil;
  var app = document.getElementById("app");

  /* ---------- data ---------- */
  var XS = [1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7], YS = [3, 5, 3, 6, 4, 6, 7, 6, 8, 9, 7, 10], N = XS.length;
  var XM = XS.reduce(function (s, v) { return s + v; }, 0) / N;
  var US = XS.map(function (x) { return x - XM; });
  var YM = YS.reduce(function (s, v) { return s + v; }, 0) / N;
  var SUU = US.reduce(function (s, v) { return s + v * v; }, 0);
  var WSTAR = US.reduce(function (s, v, i) { return s + v * (YS[i] - YM); }, 0) / SUU, CSTAR = YM;
  var TH0 = [-1, 4];                     // the starting guess (w, c)
  var hash = U.readHash();

  /* ---------- the maths ---------- */
  function lcg(seed) { var s = seed >>> 0; return function () { s = (s * 1664525 + 1013904223) >>> 0; return s / 4294967296; }; }
  function mix(k) { k = Math.imul(k ^ (k >>> 16), 0x45d9f3b); k = Math.imul(k ^ (k >>> 16), 0x45d9f3b); return (k ^ (k >>> 16)) >>> 0; }   // run number -> seed: neighbouring seeds of lcg start with the same example
  function loss(th) { var s = 0; for (var i = 0; i < N; i++) { var e = th[0] * US[i] + th[1] - YS[i]; s += e * e; } return s / N; }
  var LSTAR = loss([WSTAR, CSTAR]);
  function gradOf(th, idx) {            // mean gradient of the squared errors over the examples idx
    var gw = 0, gc = 0;
    for (var k = 0; k < idx.length; k++) { var i = idx[k], e = th[0] * US[i] + th[1] - YS[i]; gw += 2 * e * US[i]; gc += 2 * e; }
    return [gw / idx.length, gc / idx.length];
  }
  var ALL = []; for (var q = 0; q < N; q++) ALL.push(q);
  function combos(B) {                  // every batch of B different examples
    var out = [], cur = [];
    (function rec(start) { if (cur.length === B) { out.push(cur.slice()); return; } for (var i = start; i < N; i++) { cur.push(i); rec(i + 1); cur.pop(); } })(0);
    return out;
  }
  function spread(th, B) {              // enumerate all batches: mean, mean squared error to the full gradient, formula
    var g = gradOf(th, ALL), C = combos(B), m = [0, 0], v = 0, gs = [];
    C.forEach(function (b) { var gb = gradOf(th, b); gs.push(gb); m[0] += gb[0]; m[1] += gb[1]; v += Math.pow(gb[0] - g[0], 2) + Math.pow(gb[1] - g[1], 2); });
    m = [m[0] / C.length, m[1] / C.length]; v /= C.length;
    var s2 = 0; ALL.forEach(function (i) { var gi = gradOf(th, [i]); s2 += Math.pow(gi[0] - g[0], 2) + Math.pow(gi[1] - g[1], 2); }); s2 /= N;
    return { g: g, mean: m, count: C.length, v: v, s2: s2, formula: s2 * (N - B) / (B * (N - 1)), gs: gs };
  }
  // one run: batches drawn at random from all N examples ("random") or a fresh permutation every epoch ("shuffle")
  function walk(o) {
    var r = lcg(o.seed), th = (o.th || TH0).slice(), path = [{ th: th.slice(), L: loss(th), seen: 0 }], seen = 0, t = 0, perm = [], pos = N;
    var steps = Math.round(o.epochs * N / o.B);
    for (var s = 0; s < steps; s++) {
      var idx = [];
      if (o.order === "shuffle") {
        for (var k = 0; k < o.B; k++) {
          if (pos >= N) { perm = ALL.slice(); for (var j = N - 1; j > 0; j--) { var jj = Math.floor(r() * (j + 1)), tmp = perm[j]; perm[j] = perm[jj]; perm[jj] = tmp; } pos = 0; }
          idx.push(perm[pos++]);
        }
      } else for (var k2 = 0; k2 < o.B; k2++) idx.push(Math.floor(r() * N));
      var eta = o.decay ? o.eta / (1 + t * o.B / (o.tau * N)) : o.eta, g = gradOf(th, idx);
      th = [th[0] - eta * g[0], th[1] - eta * g[1]]; t++; seen += o.B;
      var L = loss(th);
      path.push({ th: th.slice(), L: L, seen: seen, idx: idx, g: g, eta: eta });
      if (!isFinite(L) || L > 1e8) break;
    }
    return path;
  }
  // gradient noise at the minimum: Sigma = mean g_i g_i^T (the g_i average to zero there)
  var GSTAR = ALL.map(function (i) { return gradOf([WSTAR, CSTAR], [i]); });
  var TRSIG = GSTAR.reduce(function (s, g) { return s + g[0] * g[0] + g[1] * g[1]; }, 0) / N;
  function floorApprox(eta, B) { return eta * TRSIG / (4 * B); }
  function floorMeasured(eta, B, decay) { // average of L - L* after every update, epochs 50-850, five runs
    var tot = 0, cnt = 0;
    for (var sd = 1; sd <= 5; sd++) {
      var P = walk({ B: B, eta: eta, epochs: 850, seed: 100 + sd, th: [WSTAR, CSTAR], order: "random", decay: decay, tau: 20 });
      for (var k = Math.round(50 * N / B); k < P.length; k++) { tot += P[k].L - LSTAR; cnt++; }
    }
    return tot / cnt;
  }
  // mean-square stability of sampling with replacement: E[(I - eta K) S (I - eta K)^T], K = (2/B) sum_b a_b a_b^T
  var A = ALL.map(function (i) { return [US[i], 1]; });
  var M = [[SUU / N, 0], [0, 1]];       // mean a a^T (u is centred)
  function phiMatrix(eta, B) {          // the linear map on (S11, S12, S22) as a 3 x 3 matrix
    var cols = [[1, 0, 0], [0, 1, 0], [0, 0, 1]].map(function (e) {
      var S = [[e[0], e[1]], [e[1], e[2]]], H = [[2 * M[0][0], 0], [0, 2 * M[1][1]]];
      var HS = mm(H, S), SH = mm(S, H), HSH = mm(HS, H), E4 = [[0, 0], [0, 0]];
      A.forEach(function (a) { var aSa = a[0] * (S[0][0] * a[0] + S[0][1] * a[1]) + a[1] * (S[1][0] * a[0] + S[1][1] * a[1]); for (var p = 0; p < 2; p++) for (var r = 0; r < 2; r++) E4[p][r] += 4 * a[p] * a[r] * aSa / N; });
      var R = [[0, 0], [0, 0]];
      for (var p = 0; p < 2; p++) for (var r = 0; r < 2; r++) R[p][r] = S[p][r] - eta * (HS[p][r] + SH[p][r]) + eta * eta * (E4[p][r] / B + (1 - 1 / B) * HSH[p][r]);
      return [R[0][0], R[0][1], R[1][1]];
    });
    return [[cols[0][0], cols[1][0], cols[2][0]], [cols[0][1], cols[1][1], cols[2][1]], [cols[0][2], cols[1][2], cols[2][2]]];
  }
  function mm(X, Y) { return [[X[0][0] * Y[0][0] + X[0][1] * Y[1][0], X[0][0] * Y[0][1] + X[0][1] * Y[1][1]], [X[1][0] * Y[0][0] + X[1][1] * Y[1][0], X[1][0] * Y[0][1] + X[1][1] * Y[1][1]]]; }
  function specRad(P) {                 // spectral radius of a 3 x 3 matrix by power iteration
    var v = [1, 0.7, 0.3], lam = 0;
    for (var it = 0; it < 400; it++) {
      var w = [0, 1, 2].map(function (i) { return P[i][0] * v[0] + P[i][1] * v[1] + P[i][2] * v[2]; }), nr = Math.hypot(w[0], w[1], w[2]);
      if (nr === 0) return 0; lam = nr / Math.hypot(v[0], v[1], v[2]); v = w.map(function (x) { return x / nr; });
    }
    return lam;
  }
  function stableLimit(B) {             // largest eta with spectral radius < 1 (bisection)
    var lo = 0, hi = 1;
    for (var it = 0; it < 60; it++) { var mid = (lo + hi) / 2; if (specRad(phiMatrix(mid, B)) < 1) lo = mid; else hi = mid; }
    return lo;
  }
  function solve3(P, rhs) { // (I - P) s = rhs
    var Mx = [0, 1, 2].map(function (i) { return [0, 1, 2].map(function (j) { return (i === j ? 1 : 0) - P[i][j]; }).concat([rhs[i]]); });
    for (var i = 0; i < 3; i++) { var p = i; for (var k = i + 1; k < 3; k++) if (Math.abs(Mx[k][i]) > Math.abs(Mx[p][i])) p = k; var t = Mx[i]; Mx[i] = Mx[p]; Mx[p] = t; for (k = i + 1; k < 3; k++) { var c = Mx[k][i] / Mx[i][i]; for (var j = i; j < 4; j++) Mx[k][j] -= c * Mx[i][j]; } }
    var x = [0, 0, 0]; for (i = 2; i >= 0; i--) { var s = Mx[i][3]; for (j = i + 1; j < 3; j++) s -= Mx[i][j] * x[j]; x[i] = s / Mx[i][i]; }
    return x;
  }
  function floorExact(eta, B) {         // stationary E[L - L*] = tr(M S) for sampling with replacement
    var Q = [0, 0, 0];
    ALL.forEach(function (i) { var e = WSTAR * US[i] + CSTAR - YS[i], a = A[i]; Q[0] += 4 * e * e * a[0] * a[0] / N; Q[1] += 4 * e * e * a[0] * a[1] / N; Q[2] += 4 * e * e * a[1] * a[1] / N; });
    var s = solve3(phiMatrix(eta, B), Q.map(function (v) { return eta * eta * v / B; }));
    return M[0][0] * s[0] + M[1][1] * s[2];
  }

  // signal |grad L|^2, noise sigma^2 (single examples) and the batch size at which they are equal
  function noise(th) {
    var g = gradOf(th, ALL), s2 = 0; ALL.forEach(function (i) { var gi = gradOf(th, [i]); s2 += Math.pow(gi[0] - g[0], 2) + Math.pow(gi[1] - g[1], 2); });
    s2 /= N; var g2 = g[0] * g[0] + g[1] * g[1]; return { g2: g2, s2: s2, b: s2 / g2 };
  }
  // one step with a random batch (drawn with replacement): E L(th - eta g_B) = L - eta |g|^2 + eta^2/2 (g'Hg + tr(H Sigma)/B)
  function oneStep(th, B) {
    var g = gradOf(th, ALL), h = [2 * SUU / N, 2], q = h[0] * g[0] * g[0] + h[1] * g[1] * g[1], t = 0;
    ALL.forEach(function (i) { var gi = gradOf(th, [i]); t += h[0] * Math.pow(gi[0] - g[0], 2) + h[1] * Math.pow(gi[1] - g[1], 2); });
    var c = q + t / N / B, g2 = g[0] * g[0] + g[1] * g[1], L = loss(th);
    return { at: function (eta) { return L - eta * g2 + eta * eta / 2 * c; }, best: g2 / c, low: L - g2 * g2 / (2 * c), curv: c, g2: g2 };
  }
  // the intercept alone (w = w*): c <- c - eta (2 (c - c*) + xi), xi = -2 r_i, r_i = y_i - w* u_i - c*
  var RES = ALL.map(function (i) { return YS[i] - WSTAR * US[i] - CSTAR; });
  var S2C = 4 * RES.reduce(function (s, r) { return s + r * r; }, 0) / N;
  function ballVar(eta) { return eta * S2C / (2 * (2 - 2 * eta)); }     // stationary variance of c, lambda = 2
  function walkC(etaAt, n, seed, c0) {
    var r = lcg(seed), c = c0, out = [c];
    for (var t = 1; t <= n; t++) { var i = Math.floor(r() * N); c -= etaAt(t) * 2 * (c - CSTAR - RES[i]); out.push(c); }
    return out;
  }
  function meanLoss(B, eta, epochs) {   // average final loss over all possible runs (batches drawn at random): exact first and second moments of theta - theta*
    var m = [TH0[0] - WSTAR, TH0[1] - CSTAR], S = [m[0] * m[0], m[0] * m[1], m[1] * m[1]], h = [2 * SUU / N, 2];
    for (var t = Math.round(epochs * N / B); t > 0; t--) {
      var G = [0, 0, 0], HH = [h[0] * h[0] * S[0], h[0] * h[1] * S[1], h[1] * h[1] * S[2]], lin = [2 * h[0] * S[0], (h[0] + h[1]) * S[1], 2 * h[1] * S[2]];
      ALL.forEach(function (i) { var u = US[i], q = u * u * S[0] + 2 * u * S[1] + S[2] - 2 * RES[i] * (u * m[0] + m[1]) + RES[i] * RES[i]; G[0] += 4 * u * u * q / N; G[1] += 4 * u * q / N; G[2] += 4 * q / N; });
      S = S.map(function (v, j) { return v - eta * lin[j] + eta * eta * (G[j] / B + (1 - 1 / B) * HH[j]); });
      m = [m[0] * (1 - eta * h[0]), m[1] * (1 - eta * h[1])];
    }
    return LSTAR + SUU / N * S[0] + S[2];
  }
  function floorShuffle(eta, B) {                       // as floorMeasured, reshuffled every epoch, loss at the end of every epoch and after every update
    var a = 0, n = 0, b = 0, m = 0;
    for (var sd = 1; sd <= 5; sd++) {
      var P = walk({ B: B, eta: eta, epochs: 850, seed: 100 + sd, th: [WSTAR, CSTAR], order: "shuffle" });
      for (var k = Math.round(50 * N / B); k < P.length; k++) { a += P[k].L - LSTAR; n++; if (k % (N / B) === 0) { b += P[k].L - LSTAR; m++; } }
    }
    return { all: a / n, end: b / m };
  }
  function grow(eta, sizes, each, seed) {               // the batch grows: `each` epochs with every size
    var th = TH0.slice(), out = [{ th: th, L: loss(th), seen: 0 }], seen = 0;
    sizes.forEach(function (B, k) {
      walk({ B: B, eta: eta, epochs: each, seed: seed + k, th: th, order: "random" }).slice(1).forEach(function (p) { out.push({ th: p.th, L: p.L, seen: seen + p.seen, idx: p.idx, B: B }); th = p.th; });
      seen += each * N;
    });
    return out;
  }
  // the slope alone: error factor 1 - eta k_B, k_i = 2 u_i^2; stable in mean square for eta < 2 E[k] / E[k_B^2]
  function limitSlope(B) { var k = US.map(function (u) { return 2 * u * u; }), m = k.reduce(function (s, v) { return s + v; }, 0) / N, v = k.reduce(function (s, q) { return s + (q - m) * (q - m); }, 0) / N; return 2 * m / (m * m + v / B); }

  /* ---------- formatting ---------- */
  function f(v, k) {
    if (!isFinite(v)) return "–";
    if (Math.abs(v) < 5e-13) return "0";
    var s = v.toFixed(k == null ? 4 : k);
    if (s.indexOf(".") >= 0) s = s.replace(/0+$/, "").replace(/\.$/, "");
    if (s === "-0") s = "0";
    return s;
  }
  // "=" when the printed digits are the exact value, "\\approx" when they are rounded
  function rel(v, k) { return [].concat(v).some(function (x) { return isFinite(x) && Math.abs(x - parseFloat(f(x, k))) > 1e-9 * Math.max(1e-3, Math.abs(x)); }) ? "\\approx " : "= "; }
  function eq(v, k) { return rel(v, k) + (Array.isArray(v) ? vec(v, k) : f(v, k)); }
  function fp(v, k) { var s = f(v, k); return v < 0 && s !== "0" ? "(" + s + ")" : s; }
  function vec(a, k) { return "(" + f(a[0], k) + ",\\ " + f(a[1], k) + ")"; }
  function tbl(cols, rows) {
    return '<div class="st-wrap"><table class="st-tbl"><tr>' + cols.map(function (c) { return "<th>" + c + "</th>"; }).join("") + "</tr>" +
      rows.map(function (r) { return "<tr>" + r.map(function (c) { return "<td>" + c + "</td>"; }).join("") + "</tr>"; }).join("") + "</table></div>";
  }

  /* ---------- layout ---------- */
  var INK = "#1f2933", MUTED = "#7b8794", AMBER = "#d97706", RED = "#b42318", BLUE = "#1d4ed8", GREEN = "#16a34a", PURPLE = "#7c3aed";
  app.innerHTML =
    '<div id="sg-bar"></div>' +
    '<div class="sg-main">' +
    '  <div class="sg-plotbox"><svg id="sg-plot" role="img" aria-label="Loss contours over the slope w and the intercept c, with gradients and paths"></svg>' +
    '    <div class="st-legend" id="sg-legend"></div>' +
    '    <div class="sg-scrub" id="sg-scrubbox"><button type="button" id="sg-again">▶ Watch the walk</button><input type="range" id="sg-scrub" min="0" step="1" aria-label="Move along the walk"><div id="sg-now"></div></div>' +
    '    <svg id="sg-data" class="sg-data" role="img" aria-label="The twelve points and the current line"></svg><div class="sg-pick" id="sg-pick"></div>' +
    '    <svg id="sg-loss" class="sg-data" role="img" aria-label="Loss above the minimum against epochs, on a log scale"></svg></div>' +
    '  <div class="sg-exp"><div id="sg-card"></div></div>' +
    '</div>' +
    '<div class="st-sec"><h2>Train it yourself</h2>' +
    '  <p>Mini-batch gradient descent on the twelve points. Choose the batch size, the learning rate and how batches are drawn, then run epochs (one epoch = twelve examples processed). Click or tap the map above to choose another start.</p>' +
    '  <div class="st-cols"><div>' +
    '    <div class="s2d-row"><label class="s2d-label" for="sg-b">Batch size B</label><select id="sg-b"><option>1</option><option>2</option><option>3</option><option>4</option><option>6</option><option>12</option></select>' +
    '      <label class="s2d-label" for="sg-order">Batches</label><select id="sg-order"><option value="random">drawn at random</option><option value="shuffle">reshuffled every epoch</option></select></div>' +
    '    <div class="s2d-row s2d-ctrl"><label class="s2d-label" for="sg-eta">η</label><input type="range" id="sg-eta" min="0" max="300" step="1"><span class="s2d-val" id="sg-etav"></span></div>' +
    '    <div class="sg-lim" id="sg-lim"></div>' +
    '    <div class="s2d-row"><label><input type="checkbox" id="sg-decay"> decay: η / (1 + epoch / 20)</label></div>' +
    '    <div class="s2d-row"><button type="button" id="sg-1">1 epoch</button><button type="button" id="sg-10">10 epochs</button><button type="button" id="sg-100">100 epochs</button><button type="button" id="sg-walk">▶ Watch it walk</button></div>' +
    '    <div class="s2d-row"><button type="button" id="sg-new">New random run</button><button type="button" id="sg-keep">Keep for comparison</button><button type="button" id="sg-reset">Back to the start</button></div>' +
    '    <div class="s2d-stats" id="sg-stat"></div>' +
    '  </div><div><svg id="sg-curve" class="sg-small" role="img" aria-label="Loss above the minimum of your run, log scale"></svg></div></div></div>';
  function $(id) { return app.querySelector("#sg-" + id); }
  var svg = $("plot"), dsvg = $("data"), lsvg = $("loss"), card = $("card");
  var NS = "http://www.w3.org/2000/svg", still = window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  function el(tag, at, parent) { var e = document.createElementNS(NS, tag); for (var k in at) e.setAttribute(k, at[k]); (parent || svg).appendChild(e); return e; }
  function txt(x, y, s, at, parent) { var t = el("text", Object.assign({ x: x, y: y }, at || {}), parent); t.textContent = s; return t; }
  function clear(s) { while (s.firstChild) s.removeChild(s.firstChild); }

  /* ---------- the contour plot ---------- */
  var PW = 0, PH, DW, ML = 46, MR = 12, MT = 12, MB = 40, VW = { x0: -2, x1: 2.6, y0: 2.9, y1: 7.5 }, layer = null;
  function setSize() {                   // a smaller drawing on phones, so that the labels stay readable
    var w = window.innerWidth < 520 ? 340 : 440; if (w === PW) return false;
    PW = PH = DW = w; svg.setAttribute("viewBox", "0 0 " + w + " " + w); dsvg.setAttribute("viewBox", "0 0 " + w + " 190"); lsvg.setAttribute("viewBox", "0 0 " + w + " 160"); $("curve").setAttribute("viewBox", "0 0 340 170");
    drawBase(); return true;
  }
  function X(v) { return ML + (v - VW.x0) / (VW.x1 - VW.x0) * (PW - ML - MR); }
  function Y(v) { return PH - MB - (v - VW.y0) / (VW.y1 - VW.y0) * (PH - MT - MB); }
  function px(v) { return Math.max(-3000, Math.min(4000, v)).toFixed(1); }
  function contourURL() {
    var c = document.createElement("canvas"), W = PW - ML - MR, H = PH - MT - MB; c.width = W; c.height = H;
    var ctx = c.getContext("2d"), img = ctx.createImageData(W, H), sc = 0.12, den = Math.log(1 + 40 / sc), levs = new Array(W * H);
    for (var py = 0; py < H; py++) for (var qx = 0; qx < W; qx++) {
      var w = VW.x0 + (qx + 0.5) / W * (VW.x1 - VW.x0), cc = VW.y1 - (py + 0.5) / H * (VW.y1 - VW.y0);
      levs[py * W + qx] = Math.min(13, Math.floor(Math.log(1 + Math.max(0, loss([w, cc]) - LSTAR) / sc) / den * 14));
    }
    for (py = 0; py < H; py++) for (qx = 0; qx < W; qx++) {
      var k = py * W + qx, L0 = levs[k], edge = (qx + 1 < W && levs[k + 1] !== L0) || (py + 1 < H && levs[k + W] !== L0), t = L0 / 13;
      var r = Math.round(36 + 214 * t), g = Math.round(84 + 166 * t), bl = Math.round(160 + 92 * t);
      if (edge) { r = Math.round(r * 0.78); g = Math.round(g * 0.78); bl = Math.round(bl * 0.82); }
      img.data[4 * k] = r; img.data[4 * k + 1] = g; img.data[4 * k + 2] = bl; img.data[4 * k + 3] = 255;
    }
    ctx.putImageData(img, 0, 0);
    return c.toDataURL();
  }
  function drawBase() {                  // everything that does not move
    clear(svg);
    var defs = el("defs", {});
    [AMBER, RED, "#334e68", "#ffffff"].forEach(function (c) { var m = el("marker", { id: "sg-ah-" + c.slice(1), viewBox: "0 0 10 10", refX: 9, refY: 5, markerWidth: 6, markerHeight: 6, orient: "auto" }, defs); el("path", { d: "M0,0 L10,5 L0,10 z", fill: c }, m); });
    var cp = el("clipPath", { id: "sg-clip" }, defs); el("rect", { x: ML, y: MT, width: PW - ML - MR, height: PH - MT - MB }, cp);
    el("image", { href: contourURL(), x: ML, y: MT, width: PW - ML - MR, height: PH - MT - MB, preserveAspectRatio: "none" });
    for (var v = -2; v <= 2.6; v += 1) { el("line", { x1: X(v), x2: X(v), y1: MT, y2: PH - MB, stroke: "rgba(255,255,255,.25)" }); txt(X(v), PH - MB + 15, f(v, 1), { "text-anchor": "middle", "font-size": 11, fill: MUTED }); }
    for (v = 3; v <= 7.5; v += 1) { el("line", { x1: ML, x2: PW - MR, y1: Y(v), y2: Y(v), stroke: "rgba(255,255,255,.25)" }); txt(ML - 6, Y(v) + 4, f(v, 1), { "text-anchor": "end", "font-size": 11, fill: MUTED }); }
    el("rect", { x: ML, y: MT, width: PW - ML - MR, height: PH - MT - MB, fill: "none", stroke: "#9aa5b1" });
    txt((ML + PW - MR) / 2, PH - 8, "slope w", { "text-anchor": "middle", "font-size": 12, fill: INK });
    txt(14, (MT + PH - MB) / 2, "intercept c", { "text-anchor": "middle", "font-size": 12, fill: INK, transform: "rotate(-90 14 " + (MT + PH - MB) / 2 + ")" });
    layer = el("g", {});
  }
  function arrow(from, to, col, wdt, parent, op) {
    var a = el("line", { x1: px(X(from[0])), y1: px(Y(from[1])), x2: px(X(to[0])), y2: px(Y(to[1])), stroke: col, "stroke-width": wdt || 2, "marker-end": "url(#sg-ah-" + col.slice(1) + ")" }, parent);
    if (op != null) a.setAttribute("opacity", op);
  }
  var show = {}, rev = 1, timer = null;  // rev: how much of the walk is drawn, 0 to 1
  function maxSeen() { return (show.paths || []).reduce(function (m, p) { return Math.max(m, p.path[p.path.length - 1].seen); }, 0); }
  function upto(P) { var lim = rev * maxSeen() + 1e-9, a = 0, b = P.length - 1; while (a < b) { var m = (a + b + 1) >> 1; if (P[m].seen <= lim) a = m; else b = m - 1; } return a; }
  function lead() { var ps = show.paths || []; return ps.length ? ps[show.follow || 0].path : null; }
  function drawPlot() {
    clear(layer);
    var g = el("g", { "clip-path": "url(#sg-clip)" }, layer), sh = show, base = sh.at || TH0, eta = sh.eta || 0.05;
    el("path", { d: "M" + (X(WSTAR) - 7) + "," + Y(CSTAR) + "h14M" + X(WSTAR) + "," + (Y(CSTAR) - 7) + "v14", stroke: GREEN, "stroke-width": 3 }, g);
    function to(v) { return [base[0] - eta * v[0], base[1] - eta * v[1]]; }
    function votes() { if (sh.perEx) ALL.slice(0, sh.anim ? Math.ceil(rev * N) : N).forEach(function (i) { arrow(base, to(gradOf(base, [i])), sh.paths ? "#ffffff" : "#334e68", 1.6, g, 0.95); }); }
    if (!sh.paths) votes();
    if (sh.cloud) sh.cloud.forEach(function (gb) { var q = to(gb); el("circle", { cx: px(X(q[0])), cy: px(Y(q[1])), r: 2.4, fill: AMBER, opacity: 0.75 }, g); });
    if (sh.batch && sh.batch.length && !sh.paths) arrow(base, to(gradOf(base, sh.batch)), AMBER, 3, g);
    if (sh.full && !(sh.perEx && sh.anim && rev < 1)) arrow(base, to(gradOf(base, ALL)), RED, 3, g);
    if (sh.mean) { var mq = to(sh.mean); el("circle", { cx: X(mq[0]), cy: Y(mq[1]), r: 6, fill: "none", stroke: INK, "stroke-width": 2.4 }, g); }
    (sh.paths || []).forEach(function (p) {
      var P = p.path, n = upto(P), stride = Math.max(1, Math.floor(P.length / 1500)), d = "";
      for (var k = 0; k <= n; k += stride) d += (k ? "L" : "M") + px(X(P[k].th[0])) + "," + px(Y(P[k].th[1]));
      if (n % stride) d += "L" + px(X(P[n].th[0])) + "," + px(Y(P[n].th[1]));
      el("path", { d: d, fill: "none", stroke: p.col, "stroke-width": p.w || 1.8, opacity: p.op || 1 }, g);
      if (p.dots) P.slice(0, n + 1).forEach(function (pt) { el("circle", { cx: px(X(pt.th[0])), cy: px(Y(pt.th[1])), r: 2.8, fill: p.col }, g); });
      el("circle", { cx: px(X(P[n].th[0])), cy: px(Y(P[n].th[1])), r: 4.6, fill: p.col, stroke: "#fff", "stroke-width": 1.4 }, g);
    });
    if (sh.paths) votes();
    el("circle", { cx: X(base[0]), cy: Y(base[1]), r: 5, fill: INK, stroke: "#fff", "stroke-width": 1.5 }, g);
    if (sh.label) txt((ML + PW - MR) / 2, MT + 18, sh.label, { "text-anchor": "middle", "font-size": 13, "font-weight": 700, fill: INK, style: "paint-order:stroke;stroke:#fff;stroke-width:4px;stroke-linejoin:round" }, layer);
    drawData(); drawLoss(); drawNow();
  }
  function drawLegend() {
    var lg = ['<span><b style="color:' + GREEN + '">✚</b> minimum (w*, c*)</span>'], sh = show;
    if (sh.perEx) lg.push('<span><i style="background:' + (sh.paths ? "#cbd2d9" : "#334e68") + '"></i>steps of single examples' + (sh.paths ? " (white)" : "") + '</span>');
    if (sh.full) lg.push('<span><i style="background:' + RED + '"></i>full-batch step −η∇L</span>');
    if (sh.batch && sh.batch.length && !sh.paths) lg.push('<span><i style="background:' + AMBER + '"></i>mini-batch step</span>');
    if (sh.cloud && sh.cloud.length) lg.push('<span><i class="sq" style="background:' + AMBER + '"></i>' + (sh.mean ? "batches drawn so far" : "where every possible batch would step") + "</span>");
    if (sh.mean) lg.push('<span><i class="sq" style="background:' + INK + '"></i>their average (ring)</span>');
    (sh.paths || []).forEach(function (p) { if (p.name) lg.push('<span><i style="background:' + p.col + '"></i>' + p.name + "</span>"); });
    $("legend").innerHTML = lg.join("");
  }
  /* ---------- the twelve points ---------- */
  function DX(v) { return 34 + v / 8 * (DW - 46); } function DY(v) { return 154 - v / 12 * 144; }
  function ptX(i) { return DX(XS[i]) + (i % 2 ? 4 : -4); }
  function current() { var P = lead(); return P ? P[upto(P)] : null; }
  function drawData() {
    clear(dsvg);
    el("rect", { x: 34, y: 10, width: DW - 46, height: 144, fill: "#fcfcfd", stroke: "#cbd2d9" }, dsvg);
    for (var v = 0; v <= 8; v += 1) txt(DX(v), 168, v, { "text-anchor": "middle", "font-size": 10.5, fill: MUTED }, dsvg);
    for (v = 0; v <= 12; v += 4) txt(29, DY(v) + 4, v, { "text-anchor": "end", "font-size": 10.5, fill: MUTED }, dsvg);
    txt(DW / 2 + 10, 184, "x (u = x − " + f(XM) + ")", { "text-anchor": "middle", "font-size": 11, fill: INK }, dsvg);
    var cur = current(), th = show.line && rev >= 1 ? show.line : cur ? cur.th : show.at || TH0, sel = cur ? (show.steps ? cur.idx || [] : []) : show.batch || [];
    var bad = !(Math.abs(th[0]) < 1e3 && Math.abs(th[1]) < 1e3);
    var g = el("g", { style: "clip-path:inset(0)" }, dsvg), cp = el("clipPath", { id: "sg-dclip" }, dsvg); el("rect", { x: 34, y: 10, width: DW - 46, height: 144 }, cp); g.setAttribute("style", ""); g.setAttribute("clip-path", "url(#sg-dclip)");
    if (!bad) {
      ALL.forEach(function (i) { var on = sel.indexOf(i) >= 0; el("line", { x1: ptX(i), x2: ptX(i), y1: DY(YS[i]), y2: DY(th[0] * US[i] + th[1]), stroke: on ? AMBER : "#cbd2d9", "stroke-width": on ? 2.6 : 1.2 }, g); });
      el("line", { x1: DX(0), y1: DY(-th[0] * XM + th[1]), x2: DX(8), y2: DY(th[0] * (8 - XM) + th[1]), stroke: INK, "stroke-width": 2 }, g);
    }
    ALL.forEach(function (i) {
      var on = sel.indexOf(i) >= 0;
      el("circle", { cx: ptX(i), cy: DY(YS[i]), r: on ? 6.5 : 5, fill: on ? AMBER : "#334e68", stroke: "#fff", "stroke-width": 1.2, style: show.pick ? "cursor:pointer" : "" }, dsvg);
      if (show.numbers || on) txt(ptX(i) + (i % 2 ? 9 : -9), DY(YS[i]) + 4, i + 1, { "text-anchor": i % 2 ? "start" : "end", "font-size": 10, fill: MUTED }, dsvg);
    });
    txt(DX(0) + 8, DY(12) + 14, bad ? "the parameters have run off (diverged)" : "ŷ = " + f(th[0], 2) + "·u " + (th[1] < 0 ? "− " : "+ ") + f(Math.abs(th[1]), 2), { "text-anchor": "start", "font-size": 11.5, fill: bad ? RED : INK, style: "paint-order:stroke;stroke:#fff;stroke-width:3px" }, dsvg);
  }
  /* ---------- loss curves ---------- */
  function lossChart(s, W, H, paths, E, frac) {
    var l = 48, r = 10, t = 10, b = 30, lo = -3, hi = 2; clear(s);
    el("rect", { x: l, y: t, width: W - l - r, height: H - t - b, fill: "#fcfcfd", stroke: "#cbd2d9" }, s);
    function cy(L) { var v = Math.log10(Math.max(1e-3, L - LSTAR)); return H - b - (Math.min(hi, isFinite(v) ? v : hi) - lo) / (hi - lo) * (H - t - b); }
    ["≤ 0.001", "0.01", "0.1", "1", "10", "≥ 100"].forEach(function (q, k) { var y = H - b - k / 5 * (H - t - b); el("line", { x1: l, x2: W - r, y1: y, y2: y, stroke: "#eef0f2" }, s); txt(l - 4, y + 4, q, { "text-anchor": "end", "font-size": 10, fill: MUTED }, s); });
    [0, 0.25, 0.5, 0.75, 1].forEach(function (q) { txt(l + q * (W - l - r), H - b + 12, f(q * E, 2), { "text-anchor": q === 1 ? "end" : "middle", "font-size": 10, fill: MUTED }, s); });
    txt((l + W - r) / 2, H - 4, "epochs   (height: loss above the minimum, log scale)", { "text-anchor": "middle", "font-size": 10.5, fill: INK }, s);
    paths.forEach(function (p) {
      var P = p.path, bins = Math.min(P.length - 1, 220), d = "";
      if (p.mean) { P = p.mean; bins = P.length - 1; } if (bins < 1) return;
      for (var k = 0; k <= bins; k++) { var a = Math.round((k - 1) / bins * (P.length - 1)) + 1, z = Math.round(k / bins * (P.length - 1)), m = 0, c = 0; for (var j = Math.max(0, Math.min(a, z)); j <= z; j++) { m += P[j].L; c++; } if (P[z].seen > frac * E * N + 1e-9) break; d += (d ? "L" : "M") + (l + P[z].seen / N / E * (W - l - r)).toFixed(1) + "," + cy(m / c).toFixed(1); }
      el("path", { d: d, fill: "none", stroke: p.col, "stroke-width": 1.8, opacity: p.op ? Math.max(0.7, p.op) : 1 }, s);
    });
  }
  function drawLoss() { var ps = show.paths; lsvg.style.display = ps ? "" : "none"; if (ps) lossChart(lsvg, DW, 160, ps, Math.max(maxSeen() / N, 1e-9), rev); }
  function drawNow() {
    var P = lead(); $("scrubbox").style.display = P && P.length > 1 ? "" : "none"; if (!P) return;
    var k = upto(P), p = P[k], sc = $("scrub"); sc.max = P.length - 1; if (document.activeElement !== sc || timer) sc.value = k;
    $("now").innerHTML = "Step <b>" + k + "</b> of " + (P.length - 1) + " · epoch " + f(p.seen / N, 2) + (p.idx && show.steps && p.idx.length < N ? " · example" + (p.idx.length > 1 ? "s " : " ") + p.idx.map(function (i) { return i + 1; }).join(", ") : "") + " · loss " + (p.L < 1e6 ? f(p.L, 3) : "beyond 10⁶");
  }
  function stopAnim() { if (timer) { clearInterval(timer); timer = null; } }
  function animate() {
    stopAnim(); var P = lead(), n = P ? P.length - 1 : N; if (still || n < 1) { rev = 1; drawPlot(); return; }
    var ms = n <= 16 ? 330 : 40, frames = n <= 16 ? n : 100, k = 0; rev = 0; drawPlot();
    timer = setInterval(function () { k++; rev = k / frames; if (k >= frames) { rev = 1; stopAnim(); } drawPlot(); }, ms);
  }
  function display(s, move) { stopAnim(); show = s; rev = 1; drawLegend(); drawPick(); if (move) animate(); else drawPlot(); }

  /* ---------- the steps ---------- */
  var BATCH = [2, 7, 10], pick = BATCH.slice(), pr = lcg(4);   // the batch of step 2 (points 3, 8 and 11)
  var bShow = 3, DR = { r: lcg(12), g: [] };                    // batch size of step 5, draws of step 4
  var cache = {};
  function memo(k, fn) { return cache[k] || (cache[k] = fn()); }
  function W(o) { return memo(JSON.stringify(o), function () { return walk({ B: o.B, eta: o.eta, epochs: o.e, seed: o.s, order: o.o || "random", decay: o.d, tau: 20, th: o.min ? [WSTAR, CSTAR] : o.th }); }); }
  function fin(P) { return P[P.length - 1]; }
  function tail(P, ep) { var from = fin(P).seen - ep * N, s = 0, c = 0; P.forEach(function (p) { if (p.seen > from) { s += p.L - LSTAR; c++; } }); return s / c; }
  function plain(v, k) { return vec(v, k).replace(/\\ /g, " "); }
  function drawPick() {
    $("pick").innerHTML = show.pick ? 'Click points to put them in the batch or take them out. <button type="button" data-rand="1">Draw 3 at random</button>' : show.mine ? 'The pictures show your own run. The card still describes its step. <button type="button" data-back="1">Show the step again</button>' : "";
  }
  function chart(W0, H0, x0, x1, y0, y1, xl, curves, marks) {   // small line chart for the card
    var l = 40, r = 10, t = 10, b = 32; function x(v) { return l + (v - x0) / (x1 - x0) * (W0 - l - r); } function y(v) { return H0 - b - (v - y0) / (y1 - y0) * (H0 - t - b); }
    var s = '<svg class="sg-small" viewBox="0 0 ' + W0 + " " + H0 + '" role="img" aria-label="' + xl + '"><rect x="' + l + '" y="' + t + '" width="' + (W0 - l - r) + '" height="' + (H0 - t - b) + '" fill="#fcfcfd" stroke="#cbd2d9"/>';
    function tx(X0, Y0, q, an, c) { return '<text x="' + X0.toFixed(1) + '" y="' + Y0.toFixed(1) + '" text-anchor="' + (an || "middle") + '" font-size="10.5" fill="' + (c || MUTED) + '">' + q + "</text>"; }
    for (var k = 0; k <= 4; k++) { var a = x0 + k / 4 * (x1 - x0), c = y0 + k / 4 * (y1 - y0); s += tx(x(a), H0 - b + 13, f(a, 3)) + '<line x1="' + l + '" x2="' + (W0 - r) + '" y1="' + y(c) + '" y2="' + y(c) + '" stroke="#eef0f2"/>' + tx(l - 4, y(c) + 4, f(c, 2), "end"); }
    s += tx((l + W0 - r) / 2, H0 - 4, xl, "middle", INK);
    curves.forEach(function (cv) { var pts = cv.p.filter(function (q) { return q[1] <= y1 && q[1] >= y0; }).map(function (q) { return x(q[0]).toFixed(1) + "," + y(q[1]).toFixed(1); }); s += '<polyline points="' + pts.join(" ") + '" fill="none" stroke="' + cv.c + '" stroke-width="' + (cv.w || 2) + '"' + (cv.d ? ' stroke-dasharray="5 4"' : "") + "/>"; });
    (marks || []).forEach(function (m) { s += '<circle cx="' + x(m[0]) + '" cy="' + y(m[1]) + '" r="4.5" fill="' + m[2] + '" stroke="#fff"/>'; });
    return s + "</svg>";
  }
  function key(items) { return '<div class="st-legend">' + items.map(function (i) { return '<span><i style="background:' + i[0] + '"></i>' + i[1] + "</span>"; }).join("") + "</div>"; }
  function getSteps() {
    var st = [], g0 = gradOf(TH0, ALL), L0 = loss(TH0), M0 = [WSTAR, CSTAR];
    /* ---- 1 · the estimate ---- */
    st.push({ phase: "a", title: "The gradient is an average of twelve",
      text: "Twelve points and the line $\\hat y = w\\,u + c$, with the input centred, $u = x - " + f(XM) + "$ (03-02). The loss is the mean of twelve squared errors, so its gradient is the mean of twelve <b>per-example gradients</b>. At the start $(w, c) = (-1, 4)$ each dark blue arrow is the step that one example asks for, $-\\eta\\nabla\\ell_i$ with $\\eta = 0.05$. They disagree a lot. Their average is the red full-batch step.",
      tex: ["\\nabla\\ell_i = 2e_i\\,(u_i,\\ 1), \\qquad e_i = w u_i + c - y_i", "\\nabla L = \\frac1{12}\\sum_i \\nabla\\ell_i " + eq(g0), "L(-1, 4) " + eq(L0)],
      html: tbl(["i", "u", "y", "e", "∇ℓᵢ"], ALL.map(function (i) { return [i + 1, f(US[i]), YS[i], f(TH0[0] * US[i] + TH0[1] - YS[i]), plain(gradOf(TH0, [i]), 2)]; })),
      show: { perEx: true, full: true, numbers: true, anim: true, label: "what each example asks for" } });
    var gB = pick.length ? gradOf(TH0, pick) : [0, 0], miss = Math.pow(gB[0] - g0[0], 2) + Math.pow(gB[1] - g0[1], 2);
    st.push({ phase: "a", title: "A mini-batch estimates the average",
      text: "Computing all $n$ per-example gradients for every step is expensive when $n$ is in the millions. A random <b>mini-batch</b> of $B$ examples is a cheap estimate. " + (pick.length ? "Your batch now holds " + (pick.length === 1 ? "point " : "points ") + pick.map(function (i) { return i + 1; }).join(", ") + ". Its average is the orange arrow, the truth is the red one." : "Your batch is empty now, so it has no average and no arrow. The red arrow is the truth.") + " Click points in the picture of the data, or draw three at random. Can you find a batch that misses the red arrow by a lot?",
      tex: pick.length ? ["g_{\\mathcal B} = \\frac1{" + pick.length + "}\\sum_{i \\in \\mathcal B}\\nabla\\ell_i " + eq(gB), "\\nabla L " + eq(g0), "\\lVert g_{\\mathcal B} - \\nabla L\\rVert^2 " + eq(miss, 2)] : [],
      show: { batch: pick, full: true, numbers: true, pick: true, label: "your batch against the full gradient" } });
    var S3 = memo("s3", function () { return spread(TH0, 3); });
    st.push({ phase: "a", title: "Right on average: all 220 batches",
      text: "There are $\\binom{12}{3} = 220$ different batches of three. The orange dots show where each of them would step. Their average is <b>exactly</b> the full-batch step, so the mini-batch gradient is an <b>unbiased</b> estimate. Every example belongs to the same number of batches, " + (55) + " of the 220, so averaging over all batches is averaging over all examples.",
      tex: ["\\frac1{220}\\sum_{\\mathcal B} g_{\\mathcal B} = \\nabla L " + eq(S3.mean)],
      show: { cloud: S3.gs, full: true, label: "all 220 batches of three" } });
    var nd = DR.g.length, dm = [0, 0], dv = 0; DR.g.forEach(function (g) { dm[0] += g[0] / nd; dm[1] += g[1] / nd; dv += (Math.pow(g[0] - g0[0], 2) + Math.pow(g[1] - g0[1], 2)) / nd; });
    st.push({ phase: "a", title: "Draw some yourself",
      text: "Nobody can list all batches of a real data set. Training simply draws them. Press a button to draw random batches of three, and watch the ring, their average, settle on the tip of the red arrow. The mean squared miss settles too, near $" + f(S3.v, 2) + "$, the value for all 220 batches.",
      tex: nd ? ["\\text{average of " + nd + "}: \\ " + vec(dm, 2), "\\text{mean squared miss}: \\ " + f(dv, 2)] : [],
      html: '<div class="sg-btns">Draw: <button type="button" data-draw="1">1 batch</button><button type="button" data-draw="20">20 batches</button><button type="button" data-draw="500">500 batches</button><button type="button" data-draw="0">Clear</button></div>',
      show: { cloud: DR.g, full: true, mean: nd ? dm : null, label: nd.toLocaleString("en-US") + (nd === 1 ? " batch drawn" : " batches drawn") + (nd >= 5000 ? " (the most)" : "") } });
    var SB = memo("sb" + bShow, function () { return spread(TH0, bShow); }), sizes = [1, 2, 3, 4, 6, 12];
    st.push({ phase: "a", title: "The scatter shrinks like 1/B",
      text: "The average squared miss of a single example is $\\sigma^2 " + eq(SB.s2, 2) + "$. Averaging $B$ examples divides it by $B$, and by a little more, because no example is drawn twice: the factor $\\frac{n - B}{n - 1}$ makes it exactly 0 for $B = n$. The table compares the formula with the list of all batches. Choose $B$ to see its cloud.",
      tex: ["\\mathbb E\\,\\lVert g_{\\mathcal B} - \\nabla L\\rVert^2 = \\frac{\\sigma^2}{B}\\cdot\\frac{n - B}{n - 1}", "\\frac{" + f(SB.s2, 2) + "}{" + bShow + "}\\cdot\\frac{" + (N - bShow) + "}{11} " + eq(SB.formula, 2)],
      html: '<div class="sg-btns">Batch size: ' + sizes.map(function (B) { return '<button type="button" data-b="' + B + '"' + (B === bShow ? ' class="on"' : "") + ">" + B + "</button>"; }).join("") + "</div>" +
        tbl(["B", "batches", "measured", "formula"], sizes.map(function (B) { var s = memo("sb" + B, function () { return spread(TH0, B); }); return [B, s.count, f(s.v, 2), f(s.formula, 2)]; })),
      show: { cloud: SB.gs, full: true, label: (SB.count === 1 ? "the only batch of 12" : "all " + SB.count + " batches of " + bShow) } });
    var gdp = W({ B: 12, eta: 0.05, e: 40, s: 1, o: "shuffle" }), marks = [0, 1, 2, 5, 10, 20, 40], nz = marks.map(function (t) { return noise(gdp[t].th); });
    st.push({ phase: "a", title: "Signal against noise",
      text: "A batch is useful when the <b>signal</b>, the squared length of the true gradient, is large compared with the <b>noise</b>, $\\sigma^2/B$. They are equal at the batch size $B_{\\text{noise}} = \\sigma^2/\\lVert\\nabla L\\rVert^2$. Follow full-batch descent: at the start $B_{\\text{noise}} " + eq(nz[0].b, 2) + "$, so a batch of two already has more signal than noise. Close to the minimum the signal dies and the noise does not, so ever larger batches would be needed to see the way.",
      tex: ["B_{\\text{noise}} = \\frac{\\sigma^2}{\\lVert\\nabla L\\rVert^2} \\approx \\frac{" + f(nz[0].s2, 2) + "}{" + f(nz[0].g2, 2) + "} " + eq(nz[0].b, 2)],
      html: tbl(["step", "signal", "noise σ²", "B<sub>noise</sub>"], marks.map(function (t, k) { return [t, f(nz[k].g2, nz[k].g2 < 0.1 ? 4 : 2), f(nz[k].s2, 2), nz[k].b < 100 ? f(nz[k].b, 1) : Math.round(nz[k].b).toLocaleString("en-US")]; })),
      show: { paths: [{ path: gdp, col: RED, dots: true, name: "full batch, 40 steps", w: 2.2 }], label: "full-batch descent, η = 0.05" }, move: true });
    /* ---- 2 · walking with noisy steps ---- */
    var gd1 = W({ B: 12, eta: 0.05, e: 1, s: 1, o: "shuffle" }), sgd1 = W({ B: 1, eta: 0.05, e: 1, s: 7 }), used = sgd1.slice(1).map(function (p) { return p.idx[0] + 1; });
    st.push({ phase: "w", title: "One epoch of SGD: twelve noisy steps",
      text: "<b>Stochastic gradient descent</b> (SGD) uses $B = 1$: one example, one step. An <b>epoch</b> means that as many examples are processed as the data set has, here twelve. SGD takes twelve steps in that time, full-batch descent one. Watch the orange point in the data: the line jumps towards it, then the next example pulls it elsewhere. The examples drawn were " + used.join(", ") + ". Drag the slider to replay any step.",
      tex: ["\\theta \\leftarrow \\theta - \\eta\\,\\nabla\\ell_i(\\theta), \\qquad \\eta = 0.05", "L_{\\text{SGD}} " + eq(fin(sgd1).L) + ", \\qquad L_{\\text{full}} " + eq(gd1[1].L)],
      show: { paths: [{ path: sgd1, col: AMBER, dots: true, name: "SGD, B = 1 (12 steps)" }, { path: gd1, col: RED, dots: true, name: "full batch (1 step)", w: 2.4 }], steps: true, label: "one epoch, η = 0.05" }, move: true });
    var mb = W({ B: 4, eta: 0.05, e: 1, s: 7 });
    st.push({ phase: "w", title: "Mini-batches: fewer, steadier steps",
      text: "With $B = 4$ an epoch has three steps, and each averages four examples. The steps are steadier than with $B = 1$, but there are fewer of them. In this run the epoch ends at a loss of " + f(fin(mb).L) + ". Practice uses mini-batches of tens to thousands. In the notebook you measure how long they take on your own computer.",
      tex: ["\\text{steps per epoch} = \\frac nB = \\frac{12}{4} = 3"],
      html: tbl(["B", "steps", "loss after one epoch"], [[1, 12, f(fin(sgd1).L)], [4, 3, f(fin(mb).L)], [12, 1, f(gd1[1].L)]]),
      show: { paths: [{ path: mb, col: PURPLE, dots: true, name: "B = 4 (3 steps)", w: 2.4 }, { path: sgd1, col: AMBER, op: 0.45, name: "B = 1" }, { path: gd1, col: RED, dots: true, name: "B = 12 (1 step)", w: 2.2 }], steps: true, label: "one epoch with B = 1, 4 and 12" }, move: true });
    var Bs = [1, 4, 12], race = memo("race", function () { return Bs.map(function (B) { return [1, 2, 5, 20].map(function (E) { return B === 12 ? fin(W({ B: 12, eta: 0.05, e: E, s: 1, o: "shuffle" })).L : meanLoss(B, 0.05, E); }); }); });
    st.push({ phase: "w", title: "A fair race: per example processed",
      text: "One run proves nothing, so the table gives the average over all possible random runs, calculated exactly. (For $B = 12$, here the full batch, all runs are the same.) All rows use $\\eta = 0.05$ and are compared after the same number of examples. Early on, many rough steps beat a few exact ones. Then look at the last column: after 20 epochs full-batch descent has passed $B = 1$, and $B = 4$ is ahead of both. The noise that did no harm early now gets in the way.",
      html: tbl(["B", "1 epoch", "2", "5", "20 epochs"], Bs.map(function (B, k) { return [B].concat(race[k].map(function (v) { return f(v, 3); })); })),
      tex: ["\\text{lowest possible: } L^* " + eq(LSTAR), "(w^*, c^*) " + eq(M0)],
      show: { paths: [{ path: W({ B: 1, eta: 0.05, e: 20, s: 7 }), col: AMBER, name: "B = 1", w: 1.2 }, { path: W({ B: 4, eta: 0.05, e: 20, s: 7 }), col: PURPLE, name: "B = 4", w: 1.6 }, { path: W({ B: 12, eta: 0.05, e: 20, s: 1, o: "shuffle" }), col: RED, name: "full batch", w: 2.4 }], steps: true, label: "20 epochs, one run each" }, move: true });
    var os = [1, 4, 12].map(function (B) { return oneStep(TH0, B); }), cols = [AMBER, PURPLE, RED];
    st.push({ phase: "w", title: "The best first step depends on the batch",
      text: "How large should the very first step be? The chart shows the loss to expect after one step from the start, for every learning rate. A noisy gradient pays for its noise with an extra term that grows with $\\eta^2$, so its curve turns up earlier. Small batches need smaller steps and gain less per step. (Batches are drawn at random here, so $B = 12$ is not quite the full batch.)",
      tex: ["\\mathbb E[L_{\\text{new}}] = L - \\eta\\lVert\\nabla L\\rVert^2 + \\frac{\\eta^2}2\\Big(\\nabla L^\\top H\\nabla L + \\frac{\\operatorname{tr}(H\\Sigma)}B\\Big)"],
      html: chart(340, 190, 0, 0.32, 0, 40, "learning rate η   (height: expected loss after one step)", os.map(function (o, k) { var p = []; for (var e = 0; e <= 0.3201; e += 0.004) p.push([e, o.at(e)]); return { p: p, c: cols[k] }; }), os.map(function (o, k) { return [o.best, o.low, cols[k]]; })) + key([[AMBER, "B = 1"], [PURPLE, "B = 4"], [RED, "B = 12"]]) +
        tbl(["B", "best η", "expected loss"], os.map(function (o, k) { return [Bs[k], f(o.best, 4), f(o.low, 2)]; })),
      show: { perEx: true, full: true, eta: 0.05, label: "the choices at the start" } });
    /* ---- 3 · the noise floor ---- */
    st.push({ phase: "f", title: "At the minimum the noise does not stop",
      text: "Start exactly at the minimum. The full gradient is zero there, so full-batch descent would stay put. But every single example still has a gradient of its own, the white arrows. Only their average is zero. So SGD keeps stepping and wanders around the minimum without ever settling. The strength of this noise is the mean squared length of the twelve gradients.",
      tex: ["\\nabla L(w^*, c^*) = 0, \\qquad \\nabla\\ell_i(w^*, c^*) \\ne 0", "\\operatorname{tr}\\Sigma = \\frac1n\\sum_i \\lVert\\nabla\\ell_i(w^*, c^*)\\rVert^2 " + eq(TRSIG)],
      show: { perEx: true, at: M0, eta: 0.05, paths: [{ path: W({ B: 1, eta: 0.05, e: 5, s: 3, min: 1 }), col: AMBER, dots: true, name: "SGD from the minimum, 5 epochs" }], steps: true, label: "starting at the minimum" }, move: true });
    var V = ballVar(0.05), hist = memo("hist", function () { var c = walkC(function () { return 0.05; }, 60000, 5, CSTAR), h = new Array(31).fill(0), v = 0, n = 0; for (var k = 500; k < c.length; k++) { var d = c[k] - CSTAR; v += d * d; n++; var j = Math.floor((d + 0.775) / 0.05); if (j >= 0 && j < 31) h[j]++; } return { v: v / n, p: h.map(function (q, j) { return [-0.75 + 0.05 * j, q / n]; }) }; });
    st.push({ phase: "f", title: "Pull against kick, with one parameter",
      text: "Freeze the slope at $w^*$ and let only the intercept move. Then every step does two things to the distance $d = c - c^*$. The bowl <b>pulls</b>: it multiplies $d$ by $1 - 2\\eta$. The example <b>kicks</b>: it adds a random push. Square and average, and the variance settles where shrinking and pushing balance. The chart shows where $c$ was during 60,000 steps. The measured variance is " + f(hist.v, 4) + ".",
      tex: ["V = (1 - 2\\eta)^2\\,V + \\eta^2 s^2, \\qquad s^2 = 4L^* " + eq(S2C), "V = \\frac{\\eta s^2}{4(1 - \\eta)} " + rel(S2C) + "\\frac{0.05 \\times " + f(S2C) + "}{4 \\times 0.95} " + eq(V)],
      html: chart(340, 170, -0.75, 0.75, 0, Math.ceil(Math.max.apply(null, hist.p.map(function (q) { return q[1]; })) * 25) / 25, "c − c*   (height: share of the steps)", [{ p: hist.p, c: AMBER }]),
      show: { paths: [{ path: memo("cpath", function () { return walkC(function () { return 0.05; }, 360, 5, 4).map(function (c, t) { return { th: [WSTAR, c], L: loss([WSTAR, c]), seen: t }; }); }), col: AMBER, w: 1.4, name: "only the intercept moves, 30 epochs" }], at: [WSTAR, 4], label: "w stays at its best value" }, move: true });
    var fl = memo("floors", function () { return [[0.01, 1], [0.02, 1], [0.05, 1], [0.05, 2], [0.05, 4]].map(function (c) { return { eta: c[0], B: c[1], m: floorMeasured(c[0], c[1], false), a: floorApprox(c[0], c[1]) }; }); });
    st.push({ phase: "f", title: "The noise floor grows with η/B",
      text: "With both parameters free the same balance holds in every direction. Every batch is drawn at random. With a constant learning rate the loss settles at a <b>noise floor</b> above $L^*$, and for small $\\eta$ its height is $\\eta\\operatorname{tr}\\Sigma/(4B)$. The table compares this estimate with the loss measured over 800 epochs. For larger $\\eta$ the floor is higher than the estimate, because the noise also grows as the parameters move away from the minimum.",
      tex: ["\\mathbb E[L] - L^* \\approx \\frac{\\eta\\,\\operatorname{tr}\\Sigma}{4B}", "\\frac{0.05 \\times " + f(TRSIG) + "}{4} " + eq(floorApprox(0.05, 1))],
      html: tbl(["η", "B", "measured", "estimate"], fl.map(function (r) { return [f(r.eta), r.B, f(r.m), f(r.a)]; })),
      show: { paths: [{ path: W({ B: 1, eta: 0.05, e: 200, s: 11, min: 1 }), col: AMBER, w: 0.8, op: 0.8, name: "B = 1, 200 epochs" }, { path: W({ B: 4, eta: 0.05, e: 200, s: 11, min: 1 }), col: PURPLE, w: 0.8, name: "B = 4, 200 epochs" }], at: M0, label: "two clouds around the minimum, η = 0.05" }, move: true });
    var cst = W({ B: 1, eta: 0.05, e: 200, s: 11 }), dc = W({ B: 1, eta: 0.05, e: 200, s: 11, d: true });
    st.push({ phase: "f", title: "Way out 1: shrink the step",
      text: "Let the learning rate decay. Early steps are as large as before, so progress is fast. Later steps shrink, and so do the kicks. The table gives the average loss above the minimum over the last 20 of 200 epochs. Learning-rate schedules are the subject of 04-06.",
      tex: ["\\eta_t = \\frac{\\eta_0}{1 + \\text{epoch}/20}, \\qquad \\eta_0 = 0.05"],
      html: tbl(["learning rate", "above the minimum"], [["constant", f(tail(cst, 20))], ["decaying", f(tail(dc, 20))]]),
      show: { paths: [{ path: dc, col: BLUE, w: 1.4, name: "decaying η" }, { path: cst, col: AMBER, w: 0.7, op: 0.6, name: "constant η" }], label: "200 epochs from the start" }, move: true });
    var rm = memo("rm", function () {
      var a = walkC(function (t) { return 1 / (2 * t); }, 240, 8, 4), b = walkC(function () { return 0.1; }, 240, 8, 4), ts = [12, 60, 240], v = ts.map(function () { return [0, 0]; }), R = 2000;
      for (var s = 1; s <= R; s++) { var p = walkC(function (t) { return 1 / (2 * t); }, 240, mix(s), 4), q = walkC(function () { return 0.1; }, 240, mix(s), 4); ts.forEach(function (t, k) { v[k][0] += Math.pow(p[t] - CSTAR, 2) / R; v[k][1] += Math.pow(q[t] - CSTAR, 2) / R; }); }
      return { a: a, b: b, ts: ts, v: v };
    });
    st.push({ phase: "f", title: "The ideal decay is a running average",
      text: "Once more with the intercept alone. Example $i$ on its own would put the intercept at $a_i = y_i - w^* u_i$. Choose $\\eta_t = 1/(2t)$ and the update becomes the rule for a <b>running average</b>: after $t$ steps, $c$ is exactly the mean of the $a_i$ seen so far. Its squared error falls like $1/t$, as for any average. With a constant rate it stops falling. The blue curve uses the running average, the orange one $\\eta = 0.1$, both with the same examples.",
      tex: ["c_t = c_{t-1} - \\frac{1}{2t}\\cdot 2\\,(c_{t-1} - a_i) = c_{t-1} + \\frac{a_i - c_{t-1}}{t}", "\\mathbb E\\,(c_t - c^*)^2 = \\frac{L^*}{t}"],
      html: chart(340, 180, 0, 240, 4, 8, "steps t   (height: intercept c)", [{ p: rm.b.map(function (c, t) { return [t, c]; }), c: AMBER, w: 1.2 }, { p: rm.a.map(function (c, t) { return [t, c]; }), c: BLUE }, { p: [[0, CSTAR], [240, CSTAR]], c: GREEN, d: true, w: 1.4 }]) +
        tbl(["t", "L*/t", "measured", "constant η"], rm.ts.map(function (t, k) { return [t, f(LSTAR / t), f(rm.v[k][0]), f(rm.v[k][1])]; })),
      show: { paths: [{ path: rm.a.map(function (c, t) { return { th: [WSTAR, c], L: loss([WSTAR, c]), seen: t }; }), col: BLUE, w: 2, name: "η = 1/(2t)" }, { path: rm.b.map(function (c, t) { return { th: [WSTAR + 0.12, c], L: loss([WSTAR, c]), seen: t }; }), col: AMBER, w: 1, name: "constant η = 0.1 (drawn a little to the right)" }], at: [WSTAR, 4], label: "only the intercept moves, 20 epochs" }, move: true });
    var gr = memo("grow", function () { return grow(0.05, [1, 2, 4, 6, 12], 40, 31); }), upd = gr.length - 1;
    st.push({ phase: "f", title: "Way out 2: grow the batch",
      text: "The floor depends on $\\eta/B$, so a larger batch does the same job as a smaller step. Here the batch size climbs from 1 to 12, with 40 epochs each, while $\\eta = 0.05$ never changes. The number of steps falls from 12 per epoch to one. Over the 200 epochs this run makes " + upd.toLocaleString("en-US") + " updates instead of 2,400, and it also ends far below the constant run. (Batches are drawn at random and an example can come up twice, so $B = 12$ is not quite the full batch.)",
      html: tbl(["batch size", "updates", "above min."], [["1", "2,400", f(tail(cst, 20))], ["1 to 12", upd.toLocaleString("en-US"), f(tail(gr, 20))]]),
      show: { paths: [{ path: gr, col: GREEN, w: 1.4, name: "growing batch" }, { path: cst, col: AMBER, w: 0.7, op: 0.6, name: "B = 1" }], label: "200 epochs, η = 0.05" }, move: true });
    /* ---- 4 · batch size and learning rate ---- */
    var lim = memo("lim", function () { return sizes.map(function (B) { return [B, stableLimit(B), limitSlope(B)]; }); }), full = 2 / (2 * SUU / N);
    var div = W({ B: 1, eta: 0.22, e: 8, s: 5 }), okF = W({ B: 12, eta: 0.22, e: 8, s: 5, o: "shuffle" });
    st.push({ phase: "s", title: "Bigger batches tolerate bigger steps",
      text: "Full-batch descent is stable for $\\eta < 2/\\lambda_{\\max} " + eq(full) + "$ (03-02). With noisy steps the limit is lower, because a single example with a large $|u_i|$ can throw the parameters far. The table gives the largest $\\eta$ for which the average squared distance from the minimum stays bounded. This is an average over many runs: a single run just above the limit can still look fine. The batches in the table are drawn at random, so $B = 12$ is not the full batch. With $\\eta = 0.22$ full-batch descent converges, at a loss of " + f(fin(okF).L) + " after eight epochs. SGD is thrown far off: its loss passes a million.",
      tex: ["\\text{slope alone: } \\eta < \\frac{2\\,\\mathbb E[k]}{\\mathbb E[k]^2 + \\operatorname{Var}[k]/B}, \\quad k_i = 2u_i^2"],
      html: tbl(["B", "limit, slope alone", "limit, both"], lim.map(function (r) { return [r[0], f(r[2]), f(r[1])]; })),
      show: { paths: [{ path: div, col: AMBER, dots: true, name: "B = 1" }, { path: okF, col: RED, dots: true, name: "full batch", w: 2.2 }], steps: true, label: "η = 0.22: SGD against full batch" }, move: true });
    var sc = memo("scale", function () { return [[1, 0.01], [2, 0.02], [4, 0.04], [12, 0.12]].map(function (c) { return [c[0], c[1], meanLoss(c[0], c[1], 1), meanLoss(c[0], c[1], 5), floorExact(c[1], c[0])]; }); });
    st.push({ phase: "s", title: "Double the batch, double the rate",
      text: "Two steps with batches of size $B$ and rate $\\eta$ go about as far as one step with a batch of size $2B$ and rate $2\\eta$, and use the same examples. So $\\eta/B$ is the number to keep constant when the batch size changes. This <b>linear scaling rule</b> holds while the steps are small. All rows below have $\\eta/B = 0.01$ (average over all possible runs, all batches drawn at random, also for $B = 12$). The first three agree closely. In the last one the steps are no longer small: it gets ahead early and ends on a higher floor.",
      html: tbl(["B", "η", "1 epoch", "5 epochs", "floor"], sc.map(function (r) { return [r[0], f(r[1]), f(r[2], 2), f(r[3], 3), f(r[4], 3)]; })),
      tex: ["\\frac{\\eta}{B} = \\frac{0.01}{1} = \\frac{0.02}{2} = \\frac{0.04}{4} = \\frac{0.12}{12}"],
      show: { paths: [{ path: W({ B: 1, eta: 0.01, e: 5, s: 7 }), col: AMBER, name: "B = 1, η = 0.01" }, { path: W({ B: 4, eta: 0.04, e: 5, s: 7 }), col: PURPLE, dots: true, name: "B = 4, η = 0.04" }, { path: W({ B: 12, eta: 0.12, e: 5, s: 7 }), col: RED, dots: true, name: "B = 12, η = 0.12" }], steps: true, label: "η/B = 0.01, five epochs" }, move: true });
    var sh2 = memo("shuf", function () { return [0.02, 0.05].map(function (e) { return [e, floorMeasured(e, 1, false), floorShuffle(e, 1).all]; }); }), miss1 = Math.pow(11 / 12, 12);
    st.push({ phase: "s", title: "Draw at random, or shuffle?",
      text: "Until now every batch was drawn from all twelve points. In one epoch some are then used twice and others not at all: a given point is missed with probability $(11/12)^{12} " + eq(miss1, 3) + "$. Real training loops <b>shuffle</b> the data once per epoch and walk through them, so every example is used exactly once. The errors of the steps in one epoch then partly cancel. On twelve points that lowers the floor clearly.",
      tex: ["\\Big(1 - \\frac1n\\Big)^n \\to \\frac1e \\approx 0.368"],
      html: tbl(["η", "drawn at random", "reshuffled"], sh2.map(function (r) { return [f(r[0]), f(r[1]), f(r[2])]; })),
      show: { paths: [{ path: W({ B: 1, eta: 0.05, e: 3, s: 9, o: "shuffle" }), col: AMBER, dots: true, name: "B = 1, reshuffled every epoch" }], steps: true, label: "three epochs, every point once per epoch" }, move: true });
    var real = W({ B: 4, eta: 0.05, e: 30, s: 21, o: "shuffle", d: true });
    st.push({ phase: "s", title: "What real training loops do",
      text: "Everything together: shuffle, cut into mini-batches, step, and let the learning rate decay. On millions of examples nobody computes the full gradient. Every neural network in this studio is trained by this loop, with gradients from backpropagation (04-05) and refinements such as momentum and Adam (04-06). Now build your own run below.",
      tex: ["\\text{for each epoch: shuffle the examples}", "\\text{for each batch } \\mathcal B:\\ \\ \\theta \\leftarrow \\theta - \\eta_t\\, g_{\\mathcal B}(\\theta)"],
      show: { paths: [{ path: real, col: PURPLE, w: 1.6, name: "B = 4, reshuffled, decaying η, 30 epochs" }], steps: true, label: "a typical run" }, move: true });
    return st;
  }

  /* ---------- the "Train it yourself" panel ---------- */
  var ETA_LO = 0.002, ETA_HI = 0.4;
  var T = { B: 1, eta: 0.05, decay: false, order: "random", seed: 1, path: null, epochs: 0, th: TH0.slice(), kept: null };
  if (hash.b && [1, 2, 3, 4, 6, 12].indexOf(parseInt(hash.b, 10)) >= 0) T.B = parseInt(hash.b, 10);
  if (hash.eta && isFinite(parseFloat(hash.eta))) T.eta = Math.min(ETA_HI, Math.max(ETA_LO, parseFloat(hash.eta)));
  if (hash.decay === "1") T.decay = true;
  if (hash.order === "shuffle") T.order = "shuffle";
  function etaToSlider(e) { return Math.round((Math.log(e) - Math.log(ETA_LO)) / (Math.log(ETA_HI) - Math.log(ETA_LO)) * 300); }
  function sliderToEta(v) { var e = Math.exp(Math.log(ETA_LO) + v / 300 * (Math.log(ETA_HI) - Math.log(ETA_LO)));   // the roundest number that belongs to this position, so that 0.05 and 0.15 can be set exactly
    var h = Math.log(ETA_HI / ETA_LO) / 600;
    for (var d = 1; d < 6; d++) { var r = parseFloat(e.toPrecision(d)); if (Math.abs(Math.log(r / e)) <= h) return r; }
    return e; }
  function retrain() { T.path = walk({ B: T.B, eta: T.eta, epochs: T.epochs, seed: mix(T.seed), order: T.order, decay: T.decay, tau: 20, th: T.th }); }
  function tName() { return "B = " + T.B + ", η = " + f(T.eta, 5) + (T.decay ? " (decaying)" : "") + (T.order === "shuffle" ? ", reshuffled" : "") + (T.th[0] === TH0[0] && T.th[1] === TH0[1] ? "" : ", from (" + f(T.th[0], 1) + ", " + f(T.th[1], 1) + ")"); }
  function drawTrain() {
    $("b").value = T.B; $("order").value = T.order; $("decay").checked = T.decay; $("eta").value = etaToSlider(T.eta); $("etav").textContent = f(T.eta, 5);
    var L = T.B === 12 && T.order === "shuffle" ? 1 / (SUU / N) : stableLimit(T.B), P = T.path, last = fin(P), stopped = !(last.L <= 1e8), blown = !(last.L <= 1e6);
    $("lim").innerHTML = "Largest stable η for B = " + T.B + (T.B === 12 && T.order === "shuffle" ? " (the full batch)" : ", drawn at random") + ": " + f(L, 4) + (T.eta > L ? ' <b style="color:' + RED + '">— your η ' + (T.decay ? "starts" : "is") + " above it</b>" : "") + (T.B === 12 && T.order === "shuffle" ? "" : "<br>It is a limit for the average of many runs. A single run just above it can still look fine.");
    $("stat").innerHTML = (N / T.B) + " step" + (T.B === 12 ? "" : "s") + " per epoch, " + (T.B === 12 && T.order === "shuffle" ? "always the full batch, so every run is the same" : "random run no. " + T.seed) + ".<br>After <b>" + (stopped ? f(last.seen / N, 1) : T.epochs) + "</b> epoch" + (!stopped && T.epochs === 1 ? "" : "s") + " (" + (P.length - 1).toLocaleString("en-US") + " step" + (P.length === 2 ? "" : "s") + (T.epochs >= 2000 && !stopped ? ", the most this demo runs" : "") + "): " +
      (blown ? (stopped ? "<b>diverged</b>. The loss passed 10⁸, so the run was stopped." : "loss beyond 10⁶.") : "(w, c) = (" + f(last.th[0], 3) + ", " + f(last.th[1], 3) + "), loss <b>" + f(last.L) + "</b>, minimum " + f(LSTAR) + "." + (T.epochs >= 20 ? "<br>Average above the minimum in the last 10 epochs: <b>" + (tail(P, 10) < 5e-5 ? "below 0.0001" : f(tail(P, 10))) + "</b>." : ""));
    var ps = [{ path: P, col: AMBER }]; if (T.kept) ps.unshift({ path: T.kept.path, col: PURPLE });
    var c = $("curve");
    if (P.length < 2) { clear(c); el("rect", { x: 1, y: 1, width: 338, height: 168, fill: "#fcfcfd", stroke: "#cbd2d9" }, c); txt(170, 88, "Press 1 epoch to start", { "text-anchor": "middle", "font-size": 12, fill: MUTED }, c); }
    else lossChart(c, 340, 170, ps, Math.max(T.epochs, T.kept ? fin(T.kept.path).seen / N : 0), 1);
  }
  function showTrain(move) {
    var ps = [{ path: T.path, col: AMBER, w: T.epochs > 30 ? 0.9 : 1.8, dots: T.epochs <= 3, name: "your run: " + tName() }];
    if (T.kept) ps.push({ path: T.kept.path, col: PURPLE, w: 1, op: 0.7, name: "kept: " + T.kept.name });
    display({ paths: ps, at: T.th, steps: true, mine: true, label: "your run" }, move);
  }
  function addEpochs(k) { T.epochs = Math.min(2000, T.epochs + k); retrain(); drawTrain(); showTrain(T.epochs <= 2); }
  $("1").addEventListener("click", function () { addEpochs(1); });
  $("10").addEventListener("click", function () { addEpochs(10); });
  $("100").addEventListener("click", function () { addEpochs(100); });
  $("walk").addEventListener("click", function () { if (!T.epochs) { T.epochs = 5; retrain(); drawTrain(); } showTrain(true); });
  $("new").addEventListener("click", function () { T.seed++; retrain(); drawTrain(); showTrain(); });
  $("keep").addEventListener("click", function () { if (T.path.length > 1) { T.kept = { path: T.path, name: tName() }; T.seed++; retrain(); drawTrain(); showTrain(); } else $("stat").innerHTML = "There is no run to keep yet. Press <b>1 epoch</b> first."; });
  $("reset").addEventListener("click", function () { T.epochs = 0; T.kept = null; T.th = TH0.slice(); retrain(); drawTrain(); showTrain(); });
  function changed() { retrain(); drawTrain(); if (T.epochs > 0) showTrain(); }
  $("b").addEventListener("change", function () { T.B = parseInt(this.value, 10); changed(); });
  $("order").addEventListener("change", function () { T.order = this.value; changed(); });
  $("decay").addEventListener("change", function () { T.decay = this.checked; changed(); });
  $("eta").addEventListener("input", function () { T.eta = sliderToEta(parseInt(this.value, 10)); changed(); });

  /* ---------- pointing at the pictures ---------- */
  svg.addEventListener("click", function (ev) {
    var r = svg.getBoundingClientRect(), a = (ev.clientX - r.left) / r.width * PW, b = (ev.clientY - r.top) / r.height * PH;
    if (a < ML || a > PW - MR || b < MT || b > PH - MB) return;
    T.th = [VW.x0 + (a - ML) / (PW - ML - MR) * (VW.x1 - VW.x0), VW.y0 + (PH - MB - b) / (PH - MT - MB) * (VW.y1 - VW.y0)];
    if (!T.epochs) T.epochs = 3; retrain(); drawTrain(); showTrain(true);
  });
  dsvg.addEventListener("click", function (ev) {
    if (!show.pick) return; var r = dsvg.getBoundingClientRect(), a = (ev.clientX - r.left) / r.width * DW, b = (ev.clientY - r.top) / r.height * 190, best = 22, hit = -1;
    ALL.forEach(function (i) { var d = Math.hypot(ptX(i) - a, DY(YS[i]) - b); if (d < best) { best = d; hit = i; } });
    if (hit < 0) return; var k = pick.indexOf(hit); if (k >= 0) pick.splice(k, 1); else pick.push(hit); pick.sort(function (p, q) { return p - q; }); stepper.refresh();
  });
  $("pick").addEventListener("click", function (ev) { if (ev.target.closest("[data-back]")) { stepper.refresh(); return; } if (!ev.target.closest("[data-rand]")) return; pick = []; while (pick.length < 3) { var i = Math.floor(pr() * N); if (pick.indexOf(i) < 0) pick.push(i); } pick.sort(function (p, q) { return p - q; }); stepper.refresh(); });
  card.addEventListener("click", function (ev) {
    var b = ev.target.closest("[data-b]"), d = ev.target.closest("[data-draw]");
    if (b) { bShow = parseInt(b.getAttribute("data-b"), 10); stepper.refresh(); }
    if (d) { var n = parseInt(d.getAttribute("data-draw"), 10); if (!n) DR.g = []; for (; n > 0 && DR.g.length < 5000; n--) { var s = []; while (s.length < 3) { var i = Math.floor(DR.r() * N); if (s.indexOf(i) < 0) s.push(i); } DR.g.push(gradOf(TH0, s)); } stepper.refresh(); }
  });
  $("again").addEventListener("click", animate);
  $("scrub").addEventListener("input", function () { stopAnim(); var P = lead(); rev = P[parseInt(this.value, 10)].seen / maxSeen(); drawPlot(); });
  window.addEventListener("resize", function () { if (setSize()) { drawPlot(); drawTrain(); } });

  setSize(); retrain();
  var stepper = Stepper({
    bar: $("bar"), card: card,
    phases: [{ key: "a", label: "1 · Estimate" }, { key: "w", label: "2 · Walk" }, { key: "f", label: "3 · Noise floor" }, { key: "s", label: "4 · Batch & rate" }],
    getSteps: getSteps, cardLabel: "Formula",
    onStep: function (i, s) { display(s.show || {}, !!s.move || !!(s.show && s.show.anim)); },
    playMs: 8000,
  });
  drawTrain();
  window.SgdApi = { loss: loss, gradOf: gradOf, spread: spread, walk: walk, floorExact: floorExact, stableLimit: stableLimit, steps: getSteps, stepper: function () { return stepper; }, state: T };
}
