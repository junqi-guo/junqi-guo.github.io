/* Naive Bayes, step by step: six short messages by hand, a filter with two words, real text messages (nb-model.json, nb.js,
 * nb-scores.js), evidence that is counted twice, Gaussian naive Bayes, LDA and logistic regression in the plane, learning
 * curves, and handwritten digits read by counting pixels (softmax-digits.png: MNIST at 14 x 14, CC BY-SA 3.0).
 * Below the steps: a spam filter to train with your own messages, and a digit reader trained live by counting.
 * Self-written for the Hands-on AI Teaching Studio. Licence: MIT.
 * The numbers were compared with NumPy and scikit-learn. URL hash: #step=N, #lab=1, #lab=2.
 */
/* What the signs of each step mean, by step title; stepper.js shows the line below the formulas. */
if (typeof window !== "undefined") window.StepperSymbols = {
  "Turn the question around": "$P(c \\mid \\text{msg})$ is the probability of class $c$ if the message is known, and $c'$ runs over both classes.",
  "Training is counting": "$w$ is a word, $N_{c,w}$ the number of times it occurs in class $c$, and $N_c$ the number of all words in class $c$. The hat marks an estimate, and $\\prod$ means “multiply”.",
  "Evidence adds up": "$\\ln$ is the natural logarithm, and $\\sigma$ is the sigmoid.",
  "The same clue, stored several times": "$P$ is the probability of class 1 that naive Bayes claims.",
  "Two ways to find the weights": "$\\mathbf x$ is the message, $x_w$ the number of times word $w$ occurs in it, $\\beta_w$ the weight of this word and $\\beta_0$ the constant. NB stands for naive Bayes.",
  "Measured numbers: a bell curve per class": "$p(x \\mid c)$ is the height of the bell of class $c$ at the value $x$. $\\mu_c$ is its mean, $\\sigma_c^2$ its variance, $\\pi \\approx 3.14$ and $e \\approx 2.718$.",
  "Features that go together: LDA": "$\\mathbf w$ is the list of the weights, $\\boldsymbol\\mu_1$ and $\\boldsymbol\\mu_0$ are the two means, and $\\Sigma^{-1}$ is the inverse of $\\Sigma$.",
  "When the description is wrong": "$\\mathbf w_{\\text{LDA}}$ and $\\mathbf w_{\\text{LR}}$ are the weights of LDA and of logistic regression.",
  "Few messages: counting learns faster": "$n$ is the number of training messages.",
  "Count pixels instead of words": "$\\hat\\theta_{y,j}$ is the estimated probability that pixel $j$ is inked in digit $y$.",
  "Every pixel has a say": "$\\hat P(y)$ is the share of digit $y$ in the training images, and $x_j$ is 1 if pixel $j$ is inked and 0 if not.",
};
function NbStepDemo() {
  "use strict";
  var U = window.StepperUtil, app = document.getElementById("app");

  /* ---------- random numbers ---------- */
  function LCG(seed) { var s = seed >>> 0; return function () { s = (Math.imul(s, 1664525) + 1013904223) >>> 0; return s / 4294967296; }; }
  function normal(r) { var u1 = r(), u2 = r(); return Math.sqrt(-2 * Math.log(1 - u1)) * Math.cos(2 * Math.PI * u2); }
  var L11 = Math.sqrt(1.5), L21 = 0.6 / Math.sqrt(1.5), L22 = Math.sqrt(1 - 0.36 / 1.5);
  function gen(n, seed, outl) {                          // two Gaussian classes with a shared covariance; optional far points in class 1
    var r = LCG(seed), X = [], Y = [];
    for (var i = 0; i < n; i++) {
      var y = i % 2, z1 = normal(r), z2 = normal(r), s = y ? 1 : -1;
      var x = [1.2 * s + L11 * z1, 0.6 * s + L21 * z1 + L22 * z2];
      if (outl && y === 1 && i % 10 === 1) { x[0] += 8; x[1] += 5; }
      X.push(x); Y.push(y);
    }
    return { X: X, Y: Y };
  }

  /* ---------- naive Bayes on the six messages ---------- */
  var TOY = [["Win cash now", 1], ["Win free prize now", 1], ["See you now", 0], ["Lunch at noon", 0], ["See you at lunch", 0], ["Call you later", 0]];
  var TEST = "Free lunch now";
  function toks(t) { return (t.toLowerCase().match(/[a-z0-9_]{2,}/g) || []); }
  var VOC = []; TOY.forEach(function (m) { toks(m[0]).forEach(function (w) { if (VOC.indexOf(w) < 0) VOC.push(w); }); });
  var CNT = [VOC.map(function () { return 0; }), VOC.map(function () { return 0; })], NMSG = [0, 0];
  TOY.forEach(function (m) { NMSG[m[1]]++; toks(m[0]).forEach(function (w) { CNT[m[1]][VOC.indexOf(w)]++; }); });
  var TOT = [CNT[0].reduce(function (a, b) { return a + b; }, 0), CNT[1].reduce(function (a, b) { return a + b; }, 0)];
  function theta(c, j, a) { var d = TOT[c] + a * VOC.length; return d > 0 ? (CNT[c][j] + a) / d : 0; }
  function posterior(text, a) {                          // returns the two joint scores and P(spam | text)
    var js = [NMSG[0] / 6, NMSG[1] / 6], rows = [];
    toks(text).forEach(function (w) { var j = VOC.indexOf(w); if (j < 0) return; js[0] *= theta(0, j, a); js[1] *= theta(1, j, a); rows.push({ w: w, j: j, t0: theta(0, j, a), t1: theta(1, j, a) }); });
    var z = js[0] + js[1];
    return { j0: js[0], j1: js[1], p: z > 0 ? js[1] / z : NaN, rows: rows };
  }

  /* ---------- LDA and logistic regression in two dimensions ---------- */
  function solve3(A, b) {                                // Gaussian elimination with partial pivoting
    var M = A.map(function (r, i) { return r.concat([b[i]]); }), n = 3, i, j, k;
    for (i = 0; i < n; i++) {
      var p = i; for (k = i + 1; k < n; k++) if (Math.abs(M[k][i]) > Math.abs(M[p][i])) p = k;
      var t = M[i]; M[i] = M[p]; M[p] = t;
      for (k = i + 1; k < n; k++) { var f = M[k][i] / M[i][i]; for (j = i; j <= n; j++) M[k][j] -= f * M[i][j]; }
    }
    var x = [0, 0, 0];
    for (i = n - 1; i >= 0; i--) { var s = M[i][n]; for (j = i + 1; j < n; j++) s -= M[i][j] * x[j]; x[i] = s / M[i][i]; }
    return x;
  }
  function lda(D) {                                      // shared covariance = within-class scatter / n (scikit-learn, solver lsqr)
    var n = D.X.length, m = [[0, 0], [0, 0]], c = [0, 0], i;
    for (i = 0; i < n; i++) { var y = D.Y[i]; m[y][0] += D.X[i][0]; m[y][1] += D.X[i][1]; c[y]++; }
    m = m.map(function (v, k) { return [v[0] / c[k], v[1] / c[k]]; });
    var S = [0, 0, 0];
    for (i = 0; i < n; i++) { var d0 = D.X[i][0] - m[D.Y[i]][0], d1 = D.X[i][1] - m[D.Y[i]][1]; S[0] += d0 * d0; S[1] += d0 * d1; S[2] += d1 * d1; }
    S = S.map(function (v) { return v / n; });
    var det = S[0] * S[2] - S[1] * S[1], Si = [S[2] / det, -S[1] / det, S[0] / det];
    var mul = function (v) { return [Si[0] * v[0] + Si[1] * v[1], Si[1] * v[0] + Si[2] * v[1]]; };
    var a1 = mul(m[1]), a0 = mul(m[0]);
    var w = [a1[0] - a0[0], a1[1] - a0[1]];
    var b = -0.5 * (m[1][0] * a1[0] + m[1][1] * a1[1]) + 0.5 * (m[0][0] * a0[0] + m[0][1] * a0[1]) + Math.log(c[1] / c[0]);
    return { w: w, b: b, mu: m, S: S };
  }
  function logreg(D, C) {                                // minimise 1/2 |w|^2 + C sum log(1 + exp(-(2y-1)(w.x + b))) by Newton's method
    var w = [0, 0, 0], n = D.X.length;
    for (var it = 0; it < 100; it++) {
      var g = [w[0], w[1], 0], H = [[1, 0, 0], [0, 1, 0], [0, 0, 1e-12]];
      for (var i = 0; i < n; i++) {
        var x = [D.X[i][0], D.X[i][1], 1], z = w[0] * x[0] + w[1] * x[1] + w[2], p = 1 / (1 + Math.exp(-z)), e = C * (p - D.Y[i]), h = C * p * (1 - p);
        for (var a = 0; a < 3; a++) { g[a] += e * x[a]; for (var b2 = 0; b2 < 3; b2++) H[a][b2] += h * x[a] * x[b2]; }
      }
      var st = solve3(H, g);
      w = [w[0] - st[0], w[1] - st[1], w[2] - st[2]];
      if (Math.abs(st[0]) + Math.abs(st[1]) + Math.abs(st[2]) < 1e-12) break;
    }
    return { w: [w[0], w[1]], b: w[2] };
  }
  function errOf(m, D) { var e = 0; for (var i = 0; i < D.X.length; i++) if (((m.w[0] * D.X[i][0] + m.w[1] * D.X[i][1] + m.b) > 0 ? 1 : 0) !== D.Y[i]) e++; return e / D.X.length; }
  var TE = [gen(4000, 99, false), gen(4000, 99, true)];
  var NS = [6, 10, 20, 50, 100, 200, 500, 2000], DRAWS = 30, CURVES = [null, null];
  function curves(o) {
    if (CURVES[o]) return CURVES[o];
    CURVES[o] = NS.map(function (n) {
      var el = 0, er = 0;
      for (var d = 0; d < DRAWS; d++) { var D = gen(n, 1000 + d * 7 + n, !!o); el += errOf(lda(D), TE[o]); er += errOf(logreg(D, 1), TE[o]); }
      return { n: n, lda: el / DRAWS, lr: er / DRAWS };
    });
    return CURVES[o];
  }
  // Naive Bayes against logistic regression (C = 10) on the SMS Spam Collection: mean test accuracy and F1 for spam over 10 random
  // training subsets of each size (1 for all 4,459), 1,115 test messages. Measured once with scikit-learn.
  var SMS = { n: [20, 50, 100, 200, 500, 1000, 4459],
    nbF1: [0.474, 0.748, 0.852, 0.897, 0.916, 0.929, 0.945], lrF1: [0.050, 0.369, 0.681, 0.788, 0.882, 0.913, 0.940],
    nbAcc: [0.8967, 0.9448, 0.9641, 0.9740, 0.9787, 0.9818, 0.9857], lrAcc: [0.8693, 0.8981, 0.9359, 0.9530, 0.9715, 0.9783, 0.9848] };


  var BAYES = (function () { var d = [2.4, 1.2], det = 1.5 - 0.36, q = (d[0] * d[0] * 1 - 2 * 0.6 * d[0] * d[1] + 1.5 * d[1] * d[1]) / det, x = -Math.sqrt(q) / 2;
    var t = 1 / (1 + 0.2316419 * Math.abs(x)), y = 1 - Math.exp(-x * x / 2) / Math.sqrt(2 * Math.PI) * t * (0.319381530 + t * (-0.356563782 + t * (1.781477937 + t * (-1.821255978 + t * 1.330274429)))); return x < 0 ? 1 - y : y; })();

  /* ---------- the filter with two words (counts from Dive into Deep Learning) ---------- */
  var TWO = { n: [6, 4], free: [1, 3], meeting: [4, 0] };   // [ordinary, spam]
  function twoWords(free, meeting, smooth) {                // the factors of the odds spam : ordinary
    function th(w, c) { return smooth ? (TWO[w][c] + 1) / (TWO.n[c] + 2) : TWO[w][c] / TWO.n[c]; }
    function p(w, on, c) { return on ? th(w, c) : 1 - th(w, c); }
    function q(w, on, c) { var k = on ? TWO[w][c] : TWO.n[c] - TWO[w][c]; return smooth ? (k + 1) + "/" + (TWO.n[c] + 2) : k + "/" + TWO.n[c]; }   // the same share as a fraction
    var F = [["prior", 0.4, 0.6, "4/10", "6/10"], [free ? "free" : "no free", p("free", free, 1), p("free", free, 0), q("free", free, 1), q("free", free, 0)], [meeting ? "meeting" : "no meeting", p("meeting", meeting, 1), p("meeting", meeting, 0), q("meeting", meeting, 1), q("meeting", meeting, 0)]];
    var s = F.reduce(function (a, q) { return a * q[1]; }, 1), o = F.reduce(function (a, q) { return a * q[2]; }, 1);
    return { F: F, s: s, o: o, p: s / (s + o) };
  }

  /* ---------- normal distributions for measured features ---------- */
  // ten pieces of fruit from 03-08: width and height in cm, class 0 = lemon, 1 = apple
  var FRUIT = [[8, 8, 0], [6, 10, 0], [4, 8, 0], [4, 10, 0], [6, 12, 0], [6, 7, 1], [7, 6, 1], [9, 10, 1], [10, 9, 1], [11, 10, 1]];
  // mode: "own" = one variance per class and feature, "shared" = one variance per feature, "lda" = one full covariance, "qda" = full, per class
  function fitGauss(D, mode) {
    var n = [0, 0], mu = [[0, 0], [0, 0]], S = [[0, 0, 0], [0, 0, 0]], c;
    D.forEach(function (a) { n[a[2]]++; mu[a[2]][0] += a[0]; mu[a[2]][1] += a[1]; });
    mu = mu.map(function (m, k) { return [m[0] / n[k], m[1] / n[k]]; });
    D.forEach(function (a) { var m = mu[a[2]], s = S[a[2]], u = a[0] - m[0], v = a[1] - m[1]; s[0] += u * u; s[1] += u * v; s[2] += v * v; });
    var P = S[0].map(function (v, i) { return (v + S[1][i]) / D.length; });
    S = S.map(function (s, k) { return s.map(function (v) { return v / n[k]; }); });
    if (mode === "shared" || mode === "lda") S = [P, P];
    if (mode === "own" || mode === "shared") S = S.map(function (s) { return [s[0], 0, s[2]]; });
    return { mu: mu, S: S, pi: [n[0] / D.length, n[1] / D.length] };
  }
  function logGauss(z, m, S) { var u = z[0] - m[0], v = z[1] - m[1], d = S[0] * S[2] - S[1] * S[1]; return -Math.log(2 * Math.PI) - 0.5 * Math.log(d) - (S[2] * u * u - 2 * S[1] * u * v + S[0] * v * v) / (2 * d); }
  function gaussOdds(M, z) { return Math.log(M.pi[1] / M.pi[0]) + logGauss(z, M.mu[1], M.S[1]) - logGauss(z, M.mu[0], M.S[0]); }   // log-odds of class 1
  function bell(x, m, v) { return Math.exp(-(x - m) * (x - m) / (2 * v)) / Math.sqrt(2 * Math.PI * v); }
  function Phi(x) { var a = Math.abs(x), t = 1 / (1 + 0.2316419 * a), y = 1 - Math.exp(-a * a / 2) / Math.sqrt(2 * Math.PI) * t * (0.319381530 + t * (-0.356563782 + t * (1.781477937 + t * (-1.821255978 + t * 1.330274429)))); return x < 0 ? 1 - y : y; }
  // two classes with means (1, 0) and (-1, 0), variances 1 and correlation r: errors of naive Bayes (r ignored) and of LDA
  function tiltErrors(r) { return { nb: Phi(-1), lda: Phi(-1 / Math.sqrt(1 - r * r)) }; }
  function tiltData(r, n) { var g = LCG(12), D = []; for (var i = 0; i < n; i++) { var a = normal(g), b = normal(g), y = i % 2; D.push([(y ? 1 : -1) + a, r * a + Math.sqrt(1 - r * r) * b, y]); } return D; }

  /* ---------- digits: 196 pixels, a pixel counts as inked from grey level 3 of 15 ---------- */
  var ND = 196, INKLEVEL = 2.5;
  function binar(X) { var B = new Uint8Array(X.length); for (var i = 0; i < B.length; i++) B[i] = X[i] >= INKLEVEL ? 1 : 0; return B; }
  function newCounts() { return { n: 0, ny: new Array(10).fill(0), c: new Float64Array(10 * ND) }; }
  function count(M, B, y, from, to) { for (var i = from; i < to; i++) { var a = i * ND, b = y[i] * ND; M.ny[y[i]]++; for (var j = 0; j < ND; j++) M.c[b + j] += B[a + j]; } M.n += to - from; return M; }
  function weights(M) {                                      // score of class y = b_y + sum over the inked pixels of w_yj
    var w = new Float64Array(10 * ND), b = new Array(10), th = new Float64Array(10 * ND);
    for (var y = 0; y < 10; y++) { b[y] = M.ny[y] ? Math.log(M.ny[y] / M.n) : -Infinity; for (var j = 0; j < ND; j++) { var t = (M.c[y * ND + j] + 1) / (M.ny[y] + 2); th[y * ND + j] = t; w[y * ND + j] = Math.log(t / (1 - t)); b[y] += Math.log(1 - t); } }
    return { w: w, b: b, th: th };
  }
  function scores(W, B, i) { var s = W.b.slice(), a = i * ND; for (var j = 0; j < ND; j++) if (B[a + j]) for (var y = 0; y < 10; y++) s[y] += W.w[y * ND + j]; return s; }
  function argmax(v) { var a = 0; for (var i = 1; i < v.length; i++) if (v[i] > v[a] + 1e-9) a = i; return a; }   // a tie goes to the smaller number
  function softmax(s) { var m = Math.max.apply(null, s), e = s.map(function (v) { return Math.exp(v - m); }), z = e.reduce(function (a, b) { return a + b; }, 0); return e.map(function (v) { return v / z; }); }
  function accuracy(W, B, y) { var ok = 0; for (var i = 0; i < y.length; i++) if (argmax(scores(W, B, i)) === y[i]) ok++; return ok / y.length; }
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
  function fx(v, k) { if (!isFinite(v)) return f(v); var s = v.toFixed(k == null ? 3 : k); return /^-0\.?0*$/.test(s) ? s.slice(1) : s; }      // always k decimals
  function pc(v, k) { return isNaN(v) ? "–" : fx(100 * v, k == null ? 1 : k) + "%"; }
  function exact(v, k) { return Math.abs(v - +v.toFixed(k == null ? 3 : k)) < 1e-9; }
  function eqT(v, k) { return (exact(v, k) ? "= " : "\\approx ") + f(v, k); }                    // for formulas: = only if nothing was rounded
  function eqH(v, k) { return (exact(v, k) ? "= " : "≈ ") + f(v, k); }                          // the same for text
  function frac(v) { for (var d = 1; d < 100; d++) { var n = Math.round(v * d); if (Math.abs(v * d - n) < 1e-9) return d === 1 ? String(n) : "\\tfrac{" + n + "}{" + d + "}"; } return f(v, 5); }
  function a_(d) { return (d === 8 ? "an " : "a ") + d; }
  function int(n) { return n.toLocaleString("en-US"); }
  function images(n) { return int(n) + (n === 1 ? " image" : " images"); }
  function sg(v, k) { return (v > 0 ? "+" : "") + fx(v, k); }
  function pr(p) { return p > 0.9999 ? "&gt; 0.9999" : p < 0.0001 ? "&lt; 0.0001" : eqH(p, 4); }
  function prt(p) { return p > 0.9999 ? "> 0.9999" : p < 0.0001 ? "< 0.0001" : eqH(p, 4); }
  function sciT(e10) { var e = Math.floor(e10), m = Math.pow(10, e10 - e); return fx(m, 2) + " \\times 10^{" + e + "}"; }      // from a base-10 logarithm
  function pow10(e) { return "10" + String(e).split("").map(function (c) { return c === "-" ? "⁻" : "⁰¹²³⁴⁵⁶⁷⁸⁹"[+c]; }).join(""); }
  function sciS(v) { var p = v.toExponential(3).split("e"); return p[0] + " · " + pow10(+p[1]); }
  function esc(s) { return s.replace(/[&<>"]/g, function (c) { return { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]; }); }
  var INK = "#1f2933", MUTED = "#7b8794", RED = "#c0392b", BLUE = "#1d4ed8", GREEN = "#16a34a", AMBER = "#d97706", PURPLE = "#7c3aed", GREY = "#9aa5b1";
  var FN = ["lemon", "apple"], FC = ["#a16207", "#c0392b"], FF = ["#facc15", "#dc2626"], LIGHT = [[253, 243, 196], [250, 208, 203]];
  function ftag(c) { return '<b style="color:' + FC[c] + '">' + FN[c] + "</b>"; }

  /* ---------- layout ---------- */
  app.innerHTML =
    '<div id="nb-steps"><div id="nb-bar"></div><div class="nb-main"><div class="nb-plotbox">' +
    '<svg id="nb-plot" viewBox="0 0 440 376" role="img" aria-label="Picture of the step"></svg><div class="st-legend" id="nb-legend"></div>' +
    '<div id="nb-ctl"></div><div class="nb-out" id="nb-out" aria-live="polite"></div></div>' +
    '<div class="nb-exp"><div id="nb-card"></div></div></div></div>' +
    '<div class="st-sec" id="nb-lab1"><h2>Train your own spam filter</h2><p>Type a message and see every word\'s evidence. Then <b>teach</b> the filter: tell it what the message is, and it adds the words to its counts and recalculates everything at once. Start from the 4,459 real messages, from the six short ones, or from nothing at all.</p><div class="st-cols"><div>' +
    '<div class="s2d-row"><label>Start with <select id="nb-base"><option value="real">4,459 real messages</option><option value="six">the six short messages</option><option value="none">an empty filter</option></select></label></div>' +
    '<textarea id="nb-msg" rows="3" spellcheck="false" aria-label="Your message"></textarea><div class="nb-btns" id="nb-ex"></div>' +
    '<div class="nb-btns"><button type="button" id="nb-spam">Teach: this is spam</button><button type="button" id="nb-ham">Teach: this is normal</button><button type="button" id="nb-forget">Forget my messages</button></div>' +
    '<div class="nb-out" id="nb-taught" aria-live="polite"></div></div><div>' +
    '<div class="nb-verdict" id="nb-verdict"></div><div class="nb-out" id="nb-stat" aria-live="polite"></div><svg id="nb-play" viewBox="0 0 440 280" class="nb-small" style="max-width:520px" role="img" aria-label="Evidence of your message"></svg></div></div></div>' +
    '<div class="st-sec" id="nb-lab2"><h2>Teach it digits by counting pixels</h2><p>Training means counting here, too: how often is each pixel inked in the images of a 0, of a 1, and so on? One pass over 4,000 images is enough. The ten pictures show what has been learned so far. Everything runs in your browser.</p><div class="st-cols"><div>' +
    '<div class="s2d-row"><button type="button" id="nb-learn">▶ Count the images</button><button type="button" id="nb-reset">Forget all</button> <label>images <select id="nb-dn"><option>0</option><option>10</option><option>50</option><option>100</option><option>300</option><option value="1000">1,000</option><option value="2000">2,000</option><option value="4000">4,000</option></select></label></div>' +
    '<div class="s2d-stats" id="nb-dstat">Loading the images …</div><canvas id="nb-tpl" width="840" height="360" class="nb-tpl" aria-label="The ten learned templates"></canvas><svg id="nb-dcurve" viewBox="0 0 340 176" class="nb-small" role="img" aria-label="Correct answers against the number of images"></svg></div><div>' +
    '<canvas id="nb-draw" width="224" height="224" class="nb-draw" aria-label="Draw a digit here"></canvas>' +
    '<div class="s2d-row" style="margin-top:8px"><button type="button" id="nb-clear">Clear</button><button type="button" id="nb-rand">Show a test image</button><button type="button" id="nb-wrong">Show a mistake</button></div>' +
    '<div class="nb-out" id="nb-dout" aria-live="polite"></div><svg id="nb-dbars" viewBox="0 0 440 210" class="nb-small" role="img" aria-label="Probability of each digit"></svg></div></div></div>';
  var $ = function (s) { return app.querySelector(s); }, svg = $("#nb-plot"), SVGNS = "http://www.w3.org/2000/svg", H0 = U.readHash();
  if (H0.lab) app.insertBefore($("#nb-lab" + (H0.lab === "2" ? 2 : 1)), $("#nb-steps"));
  function el(t, at, par) { var e = document.createElementNS(SVGNS, t); for (var k in at) e.setAttribute(k, at[k]); (par || svg).appendChild(e); return e; }
  function txt(x, y, s, at, par) { var e = el("text", Object.assign({ x: x, y: y, "font-size": 12.5, fill: INK, "class": "nb-lab" }, at || {}), par); e.textContent = s; return e; }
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
  function clip(id, x, y, w, h) { var c = el("clipPath", { id: id }); el("rect", { x: x, y: y, width: w, height: h }, c); return "url(#" + id + ")"; }
  var mapC = {};
  function mapURL(key, fn, x0, x1, y0, y1, nx, ny) {
    if (key && mapC[key]) return mapC[key]; var c = document.createElement("canvas"); c.width = nx; c.height = ny; var x = c.getContext("2d"), im = x.createImageData(nx, ny);
    for (var i = 0; i < ny; i++) for (var j = 0; j < nx; j++) { var p = 1 / (1 + Math.exp(-fn([x0 + (x1 - x0) * (j + 0.5) / nx, y1 - (y1 - y0) * (i + 0.5) / ny]))), g = LIGHT[p > 0.5 ? 1 : 0], s = Math.min(1, 0.25 + 1.5 * Math.abs(p - 0.5)), t = 4 * (i * nx + j); for (var z = 0; z < 3; z++) im.data[t + z] = 255 - s * (255 - g[z]); im.data[t + 3] = 255; }
    x.putImageData(im, 0, 0); return mapC[key || "_"] = c.toDataURL();
  }
  function piece(x, y, c, r) { return el("ellipse", { cx: x, cy: y, rx: c ? r : r * 0.8, ry: c ? r : r * 1.15, fill: FF[c], stroke: "#222", "stroke-width": 1.3 }); }
  function star(x, y) { mid(x, y + 9, "★", { "font-size": 27, fill: "#111", stroke: "#fff", "stroke-width": 3 }); }
  function ellipse(a, m, S, k, col, cp, dash) { var l = Math.sqrt(S[0]), b = S[1] / l, c = Math.sqrt(Math.max(0, S[2] - b * b)), P = []; for (var t = 0; t <= 64; t++) { var u = k * Math.cos(t * Math.PI / 32), v = k * Math.sin(t * Math.PI / 32); P.push([a.X(m[0] + l * u), a.Y(m[1] + b * u + c * v)]); } el("path", { d: pathOf(P), fill: "none", stroke: col, "stroke-width": 1.8, "stroke-dasharray": dash || "none", "clip-path": cp || "none" }); }
  function border(a, w, b, x0, x1, y0, y1, col, dash, cp) { var P = Math.abs(w[1]) > 1e-9 ? [[x0, -(b + w[0] * x0) / w[1]], [x1, -(b + w[0] * x1) / w[1]]] : [[-b / w[0], y0], [-b / w[0], y1]]; el("line", { x1: a.X(P[0][0]), y1: a.Y(P[0][1]), x2: a.X(P[1][0]), y2: a.Y(P[1][1]), stroke: col, "stroke-width": dash ? 1.8 : 2.8, "stroke-dasharray": dash || "none", "clip-path": cp }); }

  // running total of the evidence: items [{label, v}], the first is the prior; upto = number of items shown
  function waterfall(par, items, H, upto, last) {
    var n = items.length + 1, l = 46, r = 432, t = 34, b = H - 70, run = 0, lo = 0, hi = 0, bw = (r - l) / n, k; if (upto == null) upto = n;
    items.forEach(function (q) { var v = isFinite(q.v) ? q.v : q.v < 0 ? -8 : 8; run += v; lo = Math.min(lo, run); hi = Math.max(hi, run); }); lo = Math.floor(lo - 0.5); hi = Math.ceil(hi + 0.5);
    var Y = function (v) { return b - (v - lo) / (hi - lo) * (b - t); }, step = hi - lo > 100 ? Math.pow(10, Math.floor(Math.log10((hi - lo) / 5))) * ((hi - lo) / 5 / Math.pow(10, Math.floor(Math.log10((hi - lo) / 5))) > 5 ? 10 : (hi - lo) / 5 / Math.pow(10, Math.floor(Math.log10((hi - lo) / 5))) > 2 ? 5 : 2) : hi - lo > 40 ? 10 : hi - lo > 16 ? 4 : hi - lo > 8 ? 2 : 1;
    el("rect", { x: l, y: t, width: r - l, height: b - t, fill: "#fff", stroke: "#cbd2d9" }, par);
    for (var g = Math.ceil(lo / step) * step; g <= hi; g += step) { el("line", { x1: l, x2: r, y1: Y(g), y2: Y(g), stroke: g === 0 ? INK : "#eef0f2", "stroke-width": g === 0 ? 1.4 : 1 }, par); txt(l - 5, Y(g) + 4, g, { "text-anchor": "end", "font-size": 11, fill: MUTED }, par); }
    run = 0; var inf = false;
    for (k = 0; k < items.length; k++) {
      var q = items[k], v = isFinite(q.v) ? q.v : q.v < 0 ? -8 : 8, y0 = run, x0 = l + k * bw, xc = x0 + bw / 2; run += v; inf = inf || !isFinite(q.v);
      txt(xc + 3, b + 12, q.label, { "font-size": n > 11 ? 10.5 : 12, "text-anchor": "end", transform: "rotate(-45 " + (xc + 3) + " " + (b + 12) + ")" }, par);
      if (k >= upto) continue;
      el("rect", { x: x0 + 2, y: Math.min(Y(y0), Y(run)), width: Math.max(2, bw - 4), height: Math.max(1.5, Math.abs(Y(run) - Y(y0))), fill: k === 0 ? MUTED : v > 0 ? RED : BLUE, opacity: 0.88 }, par);
      if (k < items.length) el("line", { x1: x0 + 2, x2: x0 + bw + 4, y1: Y(run), y2: Y(run), stroke: MUTED, "stroke-dasharray": "2 2" }, par);
      mid(xc, Math.min(Y(y0), Y(run)) - 4, isFinite(q.v) ? sg(q.v, n > 11 ? 1 : 2) : q.v < 0 ? "−∞" : "+∞", { "font-size": n > 11 ? 10 : 11.5 }, par);
    }
    var xe = l + items.length * bw; txt(xe + bw / 2 + 3, b + 12, last || "total", { "font-size": 12, "font-weight": 700, "text-anchor": "end", transform: "rotate(-45 " + (xe + bw / 2 + 3) + " " + (b + 12) + ")" }, par);
    if (upto > items.length) {
      el("rect", { x: xe + 2, y: Math.min(Y(0), Y(run)), width: bw - 4, height: Math.max(1.5, Math.abs(Y(run) - Y(0))), fill: Math.abs(run) < 1e-9 ? MUTED : run > 0 ? RED : BLUE, stroke: INK, "stroke-width": 1.6 }, par);
      txt(r, 20, inf ? "log-odds " + (run < 0 ? "−∞ → P(spam) = 0" : "+∞ → P(spam) = 1") : "log-odds " + fx(run, 3) + " → P(spam) " + prt(1 / (1 + Math.exp(-run))), { "text-anchor": "end", "font-size": 13.5, "font-weight": 700, fill: Math.abs(run) < 1e-9 ? INK : run > 0 ? RED : BLUE }, par);
    }
    txt(4, 20, "log-odds of spam", { "font-size": 12 }, par);
  }

  /* ---------- the real text model ---------- */
  var model = null, SC = window.NB_SCORES;
  function realRows(text, mod) {
    var M = mod || model; if (!M) return null; var e = M.explain(text), m = M.m, V = m.words.length, ts = 0, th = 0, k; for (k = 0; k < V; k++) { ts += m.count_spam[k]; th += m.count_ham[k]; }
    var ord = []; NBSpam.tokenize(text).forEach(function (t) { if (ord.indexOf(t) < 0) ord.push(t); }); var by = {}; e.rows.forEach(function (q) { by[q.word] = q; });
    var rows = ord.map(function (w) { var i = M.index.get(w); if (i === undefined) return { w: w, unknown: true }; return { w: w, cs: m.count_spam[i], ch: m.count_ham[i], ps: (m.count_spam[i] + 1) / (ts + V), ph: (m.count_ham[i] + 1) / (th + V), d: m.delta[i], n: by[w].count, v: by[w].contrib }; });
    return { e: e, rows: rows, known: rows.filter(function (q) { return !q.unknown; }), ts: ts, th: th, V: V, prior: m.prior_log_odds, nt: m.n_train };
  }
  function items(R, max) { return [{ label: "prior", v: R.prior }].concat((max ? R.known.slice(0, max) : R.known).map(function (q) { return { label: (q.w.length > 14 ? q.w.slice(0, 13) + "…" : q.w) + (q.n > 1 ? " ×" + q.n : ""), v: q.v }; })); }
  // base-10 logarithm of the class score after each word of a message that is repeated again and again (c: 1 spam, 0 normal)
  var LONGMSG = "Call now to claim your free prize";
  function logScores(nWords, c) { var R = realRows(LONGMSG), t = NBSpam.tokenize(LONGMSG), by = {}, s = Math.log10(R.nt[c] / (R.nt[0] + R.nt[1])), out = [s]; R.known.forEach(function (q) { by[q.w] = Math.log10(c ? q.ps : q.ph); }); for (var i = 0; i < nWords; i++) { s += by[t[i % t.length]]; out.push(s); } return out; }
  function rawProduct(nWords, c, single) { var R = realRows(LONGMSG), t = NBSpam.tokenize(LONGMSG), by = {}, p = R.nt[c] / (R.nt[0] + R.nt[1]), fr = single ? Math.fround : function (v) { return v; }; p = fr(p); R.known.forEach(function (q) { by[q.w] = fr(c ? q.ps : q.ph); }); for (var i = 0; i < nWords; i++) p = fr(p * by[t[i % t.length]]); return p; }
  function confusion(t) { var miss = SC.spam.filter(function (v) { return v <= t; }).length, fa = SC.ham.filter(function (v) { return v > t; }).length, hit = SC.spam.length - miss, P = hit / (hit + fa), R = hit / SC.spam.length; return { miss: miss, fa: fa, hit: hit, P: P, R: R, F: 2 * P * R / (P + R) }; }
  function copies(k, prior, r) { var o = prior * Math.pow(r, k); return o / (1 + o); }

  /* ---------- state of the steps ---------- */
  var Q0 = [7, 8], q = Q0.slice(), pick = [], rev = 1, cur = null, show = {}, idx = -1, tm = null, DIG = null, digErr = false, FULL = null, sampleSeed = 1;
  function digWait() { mid(220, 180, digErr ? "The images could not be loaded." : "Loading the images …"); }
  function counted(n) { return n === 4000 ? FULL : count(newCounts(), DIG.B, DIG.y, 0, n); }
  function gridImg(par, V, x, y, s, col) { var c = document.createElement("canvas"); c.width = c.height = 14; var g = c.getContext("2d"), im = g.createImageData(14, 14); for (var j = 0; j < ND; j++) { var p = col(V[j]); im.data[4 * j] = p[0]; im.data[4 * j + 1] = p[1]; im.data[4 * j + 2] = p[2]; im.data[4 * j + 3] = 255; } g.putImageData(im, 0, 0); el("image", { x: x, y: y, width: 14 * s, height: 14 * s, href: c.toDataURL(), style: "image-rendering:pixelated" }, par); el("rect", { x: x, y: y, width: 14 * s, height: 14 * s, fill: "none", stroke: "#cbd2d9" }, par); }
  function grey(v) { var g = Math.round(255 - 235 * v); return [g, g, g]; }
  function redblue(v) { var a = Math.min(1, Math.abs(v)); return v > 0 ? [255 - 63 * a, 255 - 198 * a, 255 - 212 * a] : [255 - 226 * a, 255 - 177 * a, 255 - 39 * a]; }
  var DRAW = {
    cards: function (s) {
      txt(10, 20, "six training messages", { "font-size": 13, "font-weight": 700 });
      TOY.forEach(function (m, k) { var x = 10 + (k % 2) * 213, y = 30 + Math.floor(k / 2) * 64, sp = m[1] === 1; el("rect", { x: x, y: y, width: 206, height: 54, rx: 8, fill: sp ? "#fde2e1" : "#dbeafe", stroke: sp ? RED : BLUE, "stroke-width": 1.5 }); txt(x + 10, y + 20, sp ? "spam" : "normal", { "font-size": 12, fill: sp ? RED : BLUE, "font-weight": 700 }); txt(x + 10, y + 42, m[0], { "font-size": 15 }); });
      el("rect", { x: 10, y: 234, width: 419, height: 56, rx: 8, fill: "#ede9fe", stroke: PURPLE, "stroke-width": 1.6, "stroke-dasharray": "5 3" }); txt(22, 254, "new message: spam or normal?", { "font-size": 12, fill: PURPLE, "font-weight": 700 }); txt(22, 278, TEST, { "font-size": 18, "font-weight": 700 });
      txt(10, 318, "prior:"); el("rect", { x: 60, y: 304, width: 123, height: 22, fill: RED, opacity: 0.85 }); el("rect", { x: 183, y: 304, width: 246, height: 22, fill: BLUE, opacity: 0.85 }); mid(121, 319, "spam 1/3", { fill: "#fff", "class": "nb-in", "font-weight": 700 }); mid(306, 319, "normal 2/3", { fill: "#fff", "class": "nb-in", "font-weight": 700 });
    },
    bars: function (s) {                                     // counts (alpha null) or smoothed probabilities per word
      var l = 46, r = 432, t = 40, b = 292, n = VOC.length, bw = (r - l) / n, mx, k, C = [CNT[0], CNT[1]], nm = 6;
      if (s.a == null && rev < 1) { nm = Math.floor(rev * 6.99); C = [VOC.map(function () { return 0; }), VOC.map(function () { return 0; })]; TOY.slice(0, nm).forEach(function (m) { toks(m[0]).forEach(function (w) { C[m[1]][VOC.indexOf(w)]++; }); }); }
      var val = function (c, j) { return s.a == null ? C[c][j] : theta(c, j, s.a); }; mx = 0; for (k = 0; k < n; k++) mx = Math.max(mx, val(0, k), val(1, k)); mx = s.a == null ? 3 : 0.3;
      var a = box(svg, l, t, r - l, b - t, 0, n, 0, mx, [], s.a == null ? [0, 1, 2, 3] : [0, 0.1, 0.2, 0.3], "", s.a == null ? "how often the word occurs" : "P(word | class)"), tw = toks(TEST);
      if (s.a == null) txt(r, 20, nm ? "message " + nm + ": " + TOY[nm - 1][0] : "nothing counted yet", { "text-anchor": "end", "font-size": 14, "font-weight": 700, fill: nm ? (TOY[nm - 1][1] ? RED : BLUE) : MUTED }); else txt(r, 34, "α = " + f(s.a), { "text-anchor": "end", "font-size": 14, "font-weight": 700 });
      for (k = 0; k < n; k++) { var x0 = l + k * bw, h = tw.indexOf(VOC[k]) >= 0; if (h) el("rect", { x: x0 + 1, y: t + 1, width: bw - 2, height: b - t - 2, fill: "#f3e8ff" }); [1, 0].forEach(function (c, i) { var v = val(c, k); el("rect", { x: x0 + 4 + i * (bw - 8) / 2, y: a.Y(v), width: (bw - 8) / 2 - 1, height: b - a.Y(v), fill: c ? RED : BLUE, opacity: 0.88 }); }); var xm = x0 + bw / 2 + 4; txt(xm, b + 12, VOC[k], { "font-size": 13, fill: h ? PURPLE : INK, "font-weight": h ? 700 : 400, "text-anchor": "end", transform: "rotate(-55 " + xm + " " + (b + 12) + ")" }); }
    },
    belief: function () {                                    // the posterior after each word
      var L = ["prior", "free", "lunch", "now"], s1 = 1 / 3, s0 = 2 / 3, n = Math.floor(rev * 4.999); txt(12, 22, "what we believe after each word", { "font-size": 14, "font-weight": 700 });
      L.forEach(function (w, i) {
        if (i) { var j = VOC.indexOf(w); s1 *= theta(1, j, 1); s0 *= theta(0, j, 1); } if (i >= Math.max(1, n)) return; var p = s1 / (s1 + s0), y = 40 + 82 * i, W = 330;
        txt(12, y + 26, i ? "+ " + w : w, { "font-size": 15, "font-weight": 700, fill: i ? PURPLE : INK }); el("rect", { x: 82, y: y, width: W * p, height: 40, fill: RED, opacity: 0.88 }); el("rect", { x: 82 + W * p, y: y, width: W * (1 - p), height: 40, fill: BLUE, opacity: 0.88 }); mid(82 + W * p / 2, y + 25, pc(p), { fill: "#fff", "class": "nb-in", "font-weight": 700 }); mid(82 + W * (1 + p) / 2, y + 25, pc(1 - p), { fill: "#fff", "class": "nb-in", "font-weight": 700 });
        txt(82, y + 56, "spam " + sciS(s1), { "font-size": 11.5, fill: RED }); txt(412, y + 56, "normal " + sciS(s0), { "font-size": 11.5, fill: BLUE, "text-anchor": "end" });
      });
    },
    wf: function (s) { if (!s.items) { mid(220, 180, "Loading the model …"); return; } waterfall(svg, s.items, 366, s.anim ? Math.floor(rev * (s.items.length + 1.999)) : null, s.last); },
    underflow: function (s) {
      if (!model) { mid(220, 180, "Loading the model …"); return; }
      var N = s.n, S = [logScores(N, 0), logScores(N, 1)], y0 = Math.min(-60, S[0][N] * 1.08), a = box(svg, 56, 26, 374, 304, 0, N, y0, 0, [0, N / 2, N].map(function (v) { return [v, String(Math.round(v))]; }), [0, y0 / 4, y0 / 2, y0 * 3 / 4].map(function (v) { return [v, pow10(Math.round(v))]; }), "words read so far", "size of the product"), m = Math.max(1, Math.round(N * rev));
      [[-45, "32-bit numbers end here", AMBER], [-323.3, "64-bit numbers end here", PURPLE]].forEach(function (z) { if (z[0] > y0) { el("rect", { x: 56, y: a.Y(z[0]), width: 374, height: 330 - a.Y(z[0]), fill: z[2], opacity: 0.07 }); el("line", { x1: 56, x2: 430, y1: a.Y(z[0]), y2: a.Y(z[0]), stroke: z[2], "stroke-width": 1.8, "stroke-dasharray": "6 4" }); var left = z[0] !== -45 || N <= 20; txt(left ? 62 : 426, a.Y(z[0]) + (left ? 16 : -6), z[1], { "text-anchor": left ? "start" : "end", fill: z[2], "font-weight": 700 }); } });
      [[0, BLUE], [1, RED]].forEach(function (z) { line(S[z[0]].slice(0, m + 1).map(function (v, i) { return [a.X(i), a.Y(v)]; }), z[1], 2.8); });
    },
    copies: function (s) {
      var a = box(svg, 46, 30, 384, 292, 0, 5, 0, 1.08, [1, 2, 3, 4, 5].map(function (k) { return [k - 0.5, k === 1 ? "once" : k + " times"]; }), [0, 0.25, 0.5, 0.75, 1], "how often the same clue is stored", "probability of class 1"), t = copies(1, s.prior, 4);
      for (var k = 1; k <= s.k; k++) { var p = copies(k, s.prior, 4), y = a.Y(p * (k === s.k ? rev : 1)); el("rect", { x: a.X(k - 0.82), y: y, width: 49, height: 322 - y, fill: p > 0.5 ? RED : BLUE, opacity: 0.85 }); if (k < s.k || rev === 1) mid(a.X(k - 0.5), a.Y(p) + (p > 0.4 && p < 0.5 ? 34 : -5), fx(p, 3), Object.assign({ "font-weight": 700 }, p > 0.4 && p < 0.5 ? { fill: "#fff", "class": "nb-in" } : {})); }
      el("line", { x1: 46, x2: 430, y1: a.Y(0.5), y2: a.Y(0.5), stroke: INK, "stroke-width": 1.2 }); el("line", { x1: 46, x2: 430, y1: a.Y(t), y2: a.Y(t), stroke: GREEN, "stroke-width": 2.6, "stroke-dasharray": "7 4" }); txt(430, 22, "correct probability: " + fx(t, 3), { fill: GREEN, "font-weight": 700, "text-anchor": "end" });
    },
    hist: function (s) {
      var lo = -80, hi = 60, B = 35, h = [new Array(B).fill(0), new Array(B).fill(0)], bin = function (v) { return Math.max(0, Math.min(B - 1, Math.floor((v - lo) / (hi - lo) * B))); }; SC.ham.forEach(function (v) { h[0][bin(v)]++; }); SC.spam.forEach(function (v) { h[1][bin(v)]++; });
      var a = box(svg, 40, 30, 390, 292, lo, hi, 0, Math.sqrt(250), [-80, -60, -40, -20, 0, 20, 40, 60], [0, 10, 50, 100, 200].map(function (v) { return [Math.sqrt(v), String(v)]; }), "log-odds of spam", "test messages (stretched scale)"), w = 390 / B;
      for (var i = 0; i < B; i++) [0, 1].forEach(function (c) { if (h[c][i]) el("rect", { x: 40 + w * i + 0.6, y: a.Y(Math.sqrt(h[c][i])), width: w - 1.2, height: 322 - a.Y(Math.sqrt(h[c][i])), fill: c ? RED : BLUE, opacity: 0.6 }); });
      el("line", { x1: a.X(s.t), x2: a.X(s.t), y1: 30, y2: 322, stroke: INK, "stroke-width": 2.6 }); txt(a.X(s.t) + 6, 48, "called spam →", { "font-weight": 700, fill: RED }); txt(a.X(s.t) - 6, 48, "← called normal", { "font-weight": 700, fill: BLUE, "text-anchor": "end" });
    },
    weights: function () {
      txt(12, 20, "weight of one occurrence of a word", { "font-size": 14, "font-weight": 700 }); var X = function (v) { return 230 + v * 30; }; el("line", { x1: X(0), x2: X(0), y1: 30, y2: 366, stroke: INK });
      SC.words.forEach(function (w, i) { var y = 34 + 33 * i; txt(8, y + 17, w, { "font-size": 14, "font-weight": 700 }); [[SC.nb[i], RED], [SC.lr[i], GREEN]].forEach(function (z, k) { var v = z[0] * rev; el("rect", { x: Math.min(X(0), X(v)), y: y + 12 * k, width: Math.abs(v) * 30, height: 11, fill: z[1], opacity: 0.88 }); txt(X(z[0]) + (z[0] > 0 ? 4 : -4), y + 10 + 12 * k, fx(z[0], 2), { "font-size": 11, "text-anchor": z[0] > 0 ? "start" : "end" }); }); });
    },
    bell: function (s) {
      var G = fitGauss(FRUIT, "own"), j = s.j, x0 = j ? 3 : 0, x1 = j ? 15 : 14, a = box(svg, 46, 30, 384, 270, x0, x1, 0, 0.3, j ? [4, 6, 8, 10, 12, 14] : [0, 2, 4, 6, 8, 10, 12, 14], [0, 0.1, 0.2, 0.3], (j ? "height" : "width") + " (cm)", "density");
      [0, 1].forEach(function (c) { var P = []; for (var i = 0; i <= 200; i++) { var x = x0 + (x1 - x0) * i / 200; P.push([a.X(x), a.Y(bell(x, G.mu[c][j], G.S[c][2 * j]) * rev)]); } line(P, FC[c], 2.8); });
      FRUIT.forEach(function (u, i) { piece(a.X(u[j]), u[2] ? 288 : 270, u[2], 7); }); var h = [0, 1].map(function (c) { return bell(q[j], G.mu[c][j], G.S[c][2 * j]); }); el("line", { x1: a.X(q[j]), x2: a.X(q[j]), y1: 40, y2: 300, stroke: INK, "stroke-dasharray": "5 4" }); star(a.X(q[j]), 44);
      if (rev === 1) [0, 1].forEach(function (c) { el("circle", { cx: a.X(q[j]), cy: a.Y(h[c]), r: 5.5, fill: FC[c], stroke: "#fff" }); var left = a.X(q[j]) > 340 || (a.X(q[j]) > 96 && h[c] > h[1 - c]); txt(a.X(q[j]) + (left ? -9 : 9), a.Y(h[c]) + ((a.X(q[j]) > 340 || a.X(q[j]) <= 96) && h[c] > h[1 - c] && Math.abs(a.Y(h[0]) - a.Y(h[1])) < 24 ? -20 : h[c] < 0.004 ? -8 : 4), h[c] < 0.0001 ? "< 0.0001" : fx(h[c], 4), { fill: FC[c], "font-weight": 700, "text-anchor": left ? "end" : "start" }); });
    },
    plane: function (s) {                                    // the fruit with fitted ellipses: 34 pixels per cm in both directions
      var M = fitGauss(FRUIT, s.mode), a = box(svg, 34, 12, 396, 324, 2, 13, 4, 13, [2, 4, 6, 8, 10, 12], [4, 6, 8, 10, 12], "width (cm)", ""), cp = clip("nb-c1", 34, 12, 396, 324);
      el("image", { x: 34, y: 12, width: 396, height: 324, href: mapURL("p" + s.mode, function (z) { return gaussOdds(M, z); }, 2, 13, 4, 13, 132, 108), style: "image-rendering:pixelated" }); txt(40, 26, "height (cm)");
      [0, 1].forEach(function (c) { [1, 2].forEach(function (k) { ellipse(a, M.mu[c], M.S[c], k, FC[c], cp, k === 2 ? "5 4" : ""); }); }); FRUIT.forEach(function (u) { piece(a.X(u[0]), a.Y(u[1]), u[2], 8); }); [0, 1].forEach(function (c) { mid(a.X(M.mu[c][0]), a.Y(M.mu[c][1]) + 6, "+", { "font-size": 20, "font-weight": 700, fill: FC[c] }); }); star(a.X(q[0]), a.Y(q[1]));
    },
    tilt: function (s) {
      var r = s.r, a = box(svg, 48, 12, 344, 324, -4.3, 4.3, -4.05, 4.05, [-4, -2, 0, 2, 4], [-4, -2, 0, 2, 4], "feature 1", ""), cp = clip("nb-c2", 48, 12, 344, 324); txt(54, 26, "feature 2");
      tiltData(r, 300).forEach(function (u) { el("circle", { cx: a.X(u[0]), cy: a.Y(u[1]), r: 2.6, fill: u[2] ? BLUE : AMBER, opacity: 0.55, "clip-path": cp }); });
      [[-1, AMBER], [1, BLUE]].forEach(function (z) { ellipse(a, [z[0], 0], [1, 0, 1], 1.5, z[1], cp, "5 4"); if (r) ellipse(a, [z[0], 0], [1, r, 1], 1.5, z[1], cp); });
      border(a, [1, 0], 0, -4.3, 4.3, -4.05, 4.05, RED, "", cp); if (r) border(a, [1, -r], 0, -4.3, 4.3, -4.05, 4.05, PURPLE, "", cp);
    },
    out: function (s) {
      var a = box(svg, 32, 12, 400, 300, -5, 11, -4.5, 7.5, [-4, -2, 0, 2, 4, 6, 8, 10], [-4, -2, 0, 2, 4, 6], "feature 1", ""), cp = clip("nb-c3", 32, 12, 400, 300), D = gen(s.n, 5, !!s.o), big = D.X.length > 300; txt(38, 26, "feature 2");
      D.X.forEach(function (x, i) { if (D.Y[i]) el("circle", { cx: a.X(x[0]), cy: a.Y(x[1]), r: big ? 2 : 3.8, fill: BLUE, opacity: 0.7, "clip-path": cp }); else el("rect", { x: a.X(x[0]) - (big ? 1.6 : 3.2), y: a.Y(x[1]) - (big ? 1.6 : 3.2), width: big ? 3.2 : 6.4, height: big ? 3.2 : 6.4, fill: AMBER, opacity: 0.8, "clip-path": cp }); });
      var L = lda(D), R = logreg(D, 1); border(a, [2.4 / 1.14 - 0.72 / 1.14, -1.44 / 1.14 + 1.8 / 1.14], 0, -5, 11, -4.5, 7.5, MUTED, "6 4", cp); border(a, L.w, L.b, -5, 11, -4.5, 7.5, PURPLE, "", cp); border(a, R.w, R.b, -5, 11, -4.5, 7.5, GREEN, "", cp);
    },
    curves: function (s) {
      var lg = Math.log10, T = s.text, xs = T ? SMS.n : NS, C = T ? null : curves(s.o), y1 = T ? SMS.nbF1 : C.map(function (z) { return z.lda; }), y2 = T ? SMS.lrF1 : C.map(function (z) { return z.lr; }), a = box(svg, 48, 30, 372, 292, lg(xs[0]), lg(xs[xs.length - 1]), T ? 0 : 0.13, T ? 1 : 0.33, xs.map(function (n) { return [lg(n), int(n)]; }), T ? [0, 0.25, 0.5, 0.75, 1] : [0.15, 0.2, 0.25, 0.3], T ? "training messages" : "training points", T ? "F₁ for spam (higher is better)" : "share of wrong answers (lower is better)"), lim = lg(xs[0]) + (lg(xs[xs.length - 1]) - lg(xs[0])) * rev + 1e-9;
      if (!T) { el("line", { x1: 48, x2: 420, y1: a.Y(BAYES), y2: a.Y(BAYES), stroke: MUTED, "stroke-dasharray": "6 4", "stroke-width": 1.6 }); txt(416, a.Y(BAYES) + (s.o ? -6 : 16), (s.o ? "best on clean data " : "best possible ") + pc(BAYES), { "text-anchor": "end", fill: MUTED }); }
      [[y1, T ? RED : PURPLE], [y2, GREEN]].forEach(function (z) { var P = z[0].map(function (v, i) { return [lg(xs[i]), v]; }).filter(function (p) { return p[0] <= lim; }).map(function (p) { return [a.X(p[0]), a.Y(p[1])]; }); if (P.length > 1) line(P, z[1], 2.8); P.forEach(function (p) { el("circle", { cx: p[0], cy: p[1], r: 4, fill: z[1], stroke: "#fff" }); }); });
    },
    templates: function (s) {
      if (!DIG) return digWait(); var n = Math.max(1, Math.round(s.n * rev * rev)), M = counted(n), W = weights(M); txt(12, 22, images(n) + " counted", { "font-size": 15, "font-weight": 700 });
      for (var y = 0; y < 10; y++) { var x = 8 + 86 * (y % 5), yy = 36 + 168 * Math.floor(y / 5); gridImg(svg, W.th.slice(y * ND, (y + 1) * ND), x, yy, 5.7, grey); mid(x + 40, yy + 98, "“" + y + "”", { "font-weight": 700, "font-size": 14 }); mid(x + 40, yy + 115, images(M.ny[y]), { "font-size": 11.5, fill: MUTED }); }
    },
    evidence: function (s) {
      if (!DIG) return digWait(); var i = s.i, W = weights(FULL), S = scores(W, DIG.Bt, i), o = S.map(function (v, k) { return k; }).sort(function (a, b) { return S[b] - S[a]; }), a = o[0], b = a === DIG.yt[i] ? o[1] : DIG.yt[i], E = new Float64Array(ND), j;
      for (j = 0; j < ND; j++) { var u = W.th[a * ND + j], v = W.th[b * ND + j]; E[j] = DIG.Bt[i * ND + j] ? Math.log(u / v) : Math.log((1 - u) / (1 - v)); }
      txt(12, 20, "test image: " + a_(DIG.yt[i]), { "font-weight": 700, "font-size": 14 }); gridImg(svg, DIG.Bt.slice(i * ND, (i + 1) * ND), 12, 30, 10, grey); txt(228, 20, "each pixel: " + a + " (red) or " + b + " (blue)?", { "font-weight": 700, "font-size": 13 }); gridImg(svg, E.map(function (v) { return v / 2.5; }), 228, 30, 10, redblue); for (j = 0; j < ND; j++) if (DIG.Bt[i * ND + j]) el("rect", { x: 228 + 10 * (j % 14) + 3.5, y: 30 + 10 * Math.floor(j / 14) + 3.5, width: 3, height: 3, fill: INK });
      txt(12, 200, "score of each digit compared with the winner"); var mn = Math.min.apply(null, S) - S[a]; S.forEach(function (v, k) { var h = 118 * (1 - (v - S[a]) / mn) * rev + 3; el("rect", { x: 18 + 41 * k, y: 338 - h, width: 32, height: h, fill: k === a ? AMBER : GREY }); mid(34 + 41 * k, 355, k, { "font-weight": k === DIG.yt[i] ? 700 : 400, "font-size": 14, fill: k === DIG.yt[i] ? GREEN : INK }); if (rev === 1) mid(34 + 41 * k, 334 - h, f(v - S[a], 1), { "font-size": 11 }); });
    },
    sample: function (s) {
      if (!DIG) return digWait(); var W = weights(FULL), d = s.d, T = W.th.slice(d * ND, (d + 1) * ND), r = LCG(1000 * sampleSeed + d), upto = Math.round(rev * ND), i, j; txt(12, 20, "template", { "font-weight": 700 }); gridImg(svg, T, 12, 28, 6, grey); txt(110, 20, "invented by the model: one coin per pixel", { "font-weight": 700, fill: PURPLE });
      for (i = 0; i < 6; i++) { var V = new Float64Array(ND); for (j = 0; j < ND; j++) { var z = r() < T[j] ? 1 : 0; V[j] = j < upto ? z : 0; } gridImg(svg, V, 110 + 108 * (i % 3), 28 + 94 * Math.floor(i / 3), 6, grey); }
      txt(110, 238, "real images of the same digit", { "font-weight": 700, fill: GREEN }); for (i = 0, j = 0; j < 3; i++) if (DIG.y[i] === d) { gridImg(svg, DIG.B.slice(i * ND, (i + 1) * ND), 110 + 108 * j, 246, 6, grey); j++; }
    },
    reliab: function () {
      if (!DIG) return digWait(); var R = reliability(), a = box(svg, 46, 30, 384, 292, 0, 5, 0, 1, R.bins.map(function (b, i) { return [i + 0.5, b.name]; }), [0, 0.25, 0.5, 0.75, 1], "how sure the model says it is", "");
      R.bins.forEach(function (b, i) { el("rect", { x: a.X(i + 0.12), y: a.Y(b.conf), width: 28, height: 322 - a.Y(b.conf), fill: GREY }); el("rect", { x: a.X(i + 0.5), y: a.Y(b.acc * rev), width: 28, height: 322 - a.Y(b.acc * rev), fill: GREEN }); mid(a.X(i + 0.5), a.Y(Math.max(b.conf, b.acc)) - 5, images(b.n), { "font-size": 10.5 }); mid(a.X(i + 0.5) + 14, a.Y(b.acc) + 15, pc(b.acc, 0), { "font-size": 11, fill: "#fff", "class": "nb-in", "font-weight": 700 }); });
    },
    pipe: function () {
      var P = [["“Free lunch now”", "a text", "#ede9fe", PURPLE], ["free 1 · lunch 1 · now 1", "count the words", "#fff", INK], ["+0.97  −0.82  +0.68", "one learned weight per word", "#fff", INK], ["−0.69 + 0.82 ≈ 0.13", "add the prior", "#fff", INK], ["P(spam) ≈ 0.53", "sigmoid", "#fde2e1", RED]];
      P.forEach(function (p, i) { if (rev * 5.99 < i) return; var y = 10 + 73 * i; el("rect", { x: 100, y: y, width: 240, height: 46, rx: 8, fill: p[2], stroke: p[3], "stroke-width": 1.6 }); mid(220, y + 28, p[0], { "font-size": 15, "font-weight": 700, "class": "nb-in" }); if (i) { el("path", { d: "M220," + (y - 25) + "V" + (y - 5) + "M214," + (y - 11) + "L220," + (y - 4) + "L226," + (y - 11), fill: "none", stroke: MUTED, "stroke-width": 2 }); txt(232, y - 10, p[1], { fill: MUTED }); } });
    },
  };
  var relC = null;
  function reliability() { if (relC) return relC; var W = weights(FULL), E = [0, 0.6, 0.9, 0.99, 0.999, 1.01], B = ["below 60%", "60–90%", "90–99%", "99–99.9%", "> 99.9%"].map(function (n) { return { name: n, n: 0, conf: 0, acc: 0 }; }), c = 0, ok = 0; DIG.yt.forEach(function (y, i) { var p = softmax(scores(W, DIG.Bt, i)), k = argmax(p), b = 0; while (p[k] >= E[b + 1]) b++; B[b].n++; B[b].conf += p[k]; c += p[k]; if (k === y) { B[b].acc++; ok++; } }); B.forEach(function (b) { b.conf /= b.n; b.acc /= b.n; }); return relC = { bins: B, conf: c / 1000, acc: ok / 1000 }; }
  function lg(c, t, sq) { return "<span><i" + (sq ? ' class="sq"' : "") + ' style="background:' + c + '"></i>' + t + "</span>"; }
  var LEG = { bars: lg(RED, "spam", 1) + lg(BLUE, "normal", 1) + lg("#e9d5ff", "words of the new message", 1), belief: lg(RED, "spam", 1) + lg(BLUE, "normal", 1), wf: lg(MUTED, "prior", 1) + lg(RED, "towards spam", 1) + lg(BLUE, "towards normal", 1), underflow: lg(RED, "product for spam") + lg(BLUE, "product for normal"), copies: lg(RED, "answer: class 1", 1) + lg(BLUE, "answer: class 0", 1) + lg(GREEN, "correct probability"), hist: lg(BLUE, "966 normal", 1) + lg(RED, "149 spam", 1), weights: lg(RED, "naive Bayes: counted", 1) + lg(GREEN, "logistic regression: fitted", 1),
    bell: lg(FC[0], "lemons") + lg(FC[1], "apples") + "<span>★ the unknown fruit</span>", plane: lg(FF[0], "lemon", 1) + lg(FF[1], "apple", 1) + "<span>ellipses: 1 and 2 standard deviations</span>", tilt: lg(RED, "naive Bayes") + lg(PURPLE, "LDA") + "<span>dashed ellipse: what naive Bayes believes</span>", out: lg(PURPLE, "LDA") + lg(GREEN, "logistic regression") + lg(MUTED, "best line without outliers"), curves: "", templates: "<span>dark: often inked in this digit</span>", evidence: lg(AMBER, "the answer", 1) + "<span>dots: inked pixels · green number: the true digit</span>", sample: "", reliab: lg(GREY, "claimed", 1) + lg(GREEN, "really right", 1) };
  function draw() { wipe(svg); svg.style.touchAction = show.drag ? "none" : "auto"; DRAW[show.view](show); $("#nb-legend").innerHTML = show.view === "curves" ? (show.text ? lg(RED, "naive Bayes") : lg(PURPLE, "LDA")) + lg(GREEN, "logistic regression") : LEG[show.view] || ""; }

  /* ---------- the steps ---------- */
  function tbl(cols, rows, hl) { return '<div class="st-wrap"><table class="st-tbl"><tr>' + cols.map(function (c) { return "<th>" + c + "</th>"; }).join("") + "</tr>" + rows.map(function (r, i) { return "<tr" + (hl && hl.indexOf(i) >= 0 ? ' class="hl"' : "") + ">" + r.map(function (c) { return "<td>" + c + "</td>"; }).join("") + "</tr>"; }).join("") + "</table></div>"; }
  var MSGS = ["Call now to claim your free prize", "Sorry, I'll call you later", "Are we still meeting for lunch tomorrow? Call now, free prize!", "Guess what, I won the office quiz! Free pizza for everyone tomorrow, call me later."];
  var PHRASES = ["prize", "claim prize", "claim your prize", "claim your prize claim your prize"], WAITS = "The word counts are still loading.";
  function getSteps() {
    var S = [], jf = VOC.indexOf("free"), jl = VOC.indexOf("lunch"), jn = VOC.indexOf("now"), LO = [Math.log(1 / 2)].concat([jf, jl, jn].map(function (j) { return Math.log(theta(1, j, 1) / theta(0, j, 1)); })), at = "(" + f(q[0], 1) + ",\\ " + f(q[1], 1) + ")";
    /* 1 · by hand */
    S.push({ phase: "b", title: "Turn the question around", text: "Six short messages, two of them spam, and a new one: <b>Free lunch now</b>. We want $P(\\text{spam} \\mid \\text{message})$, but this message has never been seen before. What we <i>can</i> count is the other direction: how often each word appears <i>in</i> spam and <i>in</i> normal messages. <b>Bayes' rule</b> turns one into the other. It starts from the <b>prior</b>: before we read a word, two of six messages are spam.",
      tex: ["P(c \\mid \\text{msg}) = \\frac{P(c)\\, P(\\text{msg} \\mid c)}{\\sum_{c'} P(c')\\, P(\\text{msg} \\mid c')}", "P(\\text{spam}) = \\tfrac{2}{6} = \\tfrac{1}{3}"], show: { view: "cards" } });
    S.push({ phase: "b", title: "Training is counting", text: "The naive idea: once we know the class, treat the words as <b>independent</b>. Then the probability of a message is a product with one factor per word, and every factor can be counted. The two spam messages have 7 words, the four normal ones 13, and there are $V = 12$ different words. This table is the complete training. No gradient, no learning rate, one pass over the data.",
      tex: ["P(\\text{msg} \\mid c) \\approx \\prod_{\\text{words } w} P(w \\mid c)", "\\hat P(w \\mid c) = \\frac{N_{c,w}}{N_c}, \\quad N_{\\text{spam}} = 7, \\ N_{\\text{normal}} = 13"], html: tbl(["word", "spam", "normal"], VOC.map(function (w, j) { return [w, CNT[1][j], CNT[0][j]]; }), [jf, jl, jn]), ctl: [{ again: "▶ Count the messages" }], show: function () { return { view: "bars", a: null, anim: 5000 }; } });
    S.push({ phase: "b", title: "One zero spoils everything", text: "<i>lunch</i> never occurs in spam, so its share is 0, and a product with a zero is zero, whatever the other words say. Here <i>free</i> never occurs in normal messages either: both products are 0 and the answer is $0/0$. <b>Laplace smoothing</b> adds $\\alpha$ imaginary occurrences of every word. Usually $\\alpha = 1$. A large $\\alpha$ makes all words alike.",
      tex: ["\\hat P(w \\mid c) = \\frac{N_{c,w} + \\alpha}{N_c + \\alpha V}"], ctl: [{ label: "α", vals: [[0, "0"], [0.1, "0.1"], [1, "1"], [10, "10"]], def: 1 }], show: function (a) { return { view: "bars", a: a }; }, texf: function (a) { return ["\\begin{aligned} \\hat P(\\text{lunch} \\mid \\text{spam}) &= \\frac{0 + " + a + "}{7 + " + a + " \\cdot 12} " + eqT(theta(1, jl, a), 4) + " \\\\ \\hat P(\\text{free} \\mid \\text{normal}) &= \\frac{0 + " + a + "}{13 + " + a + " \\cdot 12} " + eqT(theta(0, jf, a), 4) + " \\end{aligned}"]; },
      read: function (a) { var p = posterior(TEST, a).p; return "α = " + a + ": P(spam | Free lunch now) " + (isFinite(p) ? "≈ <b>" + f(p, 4) + "</b>" : "= 0/0, <b>undefined</b>"); } });
    S.push({ phase: "b", title: "The answer by hand", text: "Now multiply, with $\\alpha = 1$. Start with the prior and take one word after the other. <i>free</i> speaks for spam, <i>lunch</i> strongly for normal, <i>now</i> for spam again. The two products are tiny, but only their ratio matters: divide each by their sum. The result is a close call.",
      tex: ["\\begin{aligned} \\text{spam: } & \\tfrac13 \\cdot \\tfrac{2}{19} \\cdot \\tfrac{1}{19} \\cdot \\tfrac{3}{19} = \\tfrac{2}{6859} \\\\ \\text{normal: } & \\tfrac23 \\cdot \\tfrac{1}{25} \\cdot \\tfrac{3}{25} \\cdot \\tfrac{2}{25} = \\tfrac{4}{15625} \\end{aligned}", "P(\\text{spam} \\mid \\text{msg}) = \\frac{2/6859}{2/6859 + 4/15625} \\approx 0.5325"], ctl: [{ again: "▶ Read word by word" }], show: function () { return { view: "belief", anim: 4200 }; } });
    S.push({ phase: "b", title: "Evidence adds up", text: "Take the logarithm of the ratio of both products. Multiplying becomes <b>adding</b>: start with the log-odds of the prior and add one number per word. Positive numbers push towards spam, negative ones towards normal. The sigmoid turns the sum back into the same probability as before.",
      tex: ["\\begin{aligned} & \\ln\\frac{1/3}{2/3} + \\ln\\frac{2/19}{1/25} + \\ln\\frac{1/19}{3/25} + \\ln\\frac{3/19}{2/25} \\\\ &\\approx " + f(LO[0], 4) + " + " + f(LO[1], 4) + " - " + f(-LO[2], 4) + " + 0.6799 = 0.1302 \\end{aligned}", "\\sigma(0.1302) \\approx 0.5325"], ctl: [{ again: "▶ Add word by word" }], show: function () { return { view: "wf", anim: 3500, items: ["prior", "free", "lunch", "now"].map(function (w, i) { return { label: w, v: LO[i] }; }) }; } });
    S.push({ phase: "b", title: "Missing words can count, too", text: "A second kind of model only asks <b>whether</b> a word occurs, not how often. Then a word that is <i>absent</i> is evidence as well. A tiny filter knows two words. Among 4 spam messages 3 contain “free” and none “meeting”; among 6 normal ones 1 contains “free” and 4 “meeting”. Each fact multiplies the odds. This is the <b>Bernoulli</b> model; steps 2 to 5 used the <b>multinomial</b> model.",
      ctl: [{ label: "message has", vals: [["10", "free"], ["11", "free, meeting"], ["01", "meeting"], ["00", "neither"]], def: "10" }, { label: "smoothing", vals: [[0, "off"], [1, "+1 / +2"]], def: 0 }], show: function (m, s) { var T = twoWords(+m[0], +m[1], s); return { view: "wf", items: T.F.map(function (z) { return { label: z[0], v: Math.log(z[1] / z[2]) }; }) }; },
      texf: function (m, s) { var T = twoWords(+m[0], +m[1], s); return ["\\begin{aligned} \\text{odds} &= " + T.F.map(function (z) { return "\\frac{" + z[3] + "}{" + z[4] + "}"; }).join(" \\cdot ") + " \\\\ &= " + T.F.map(function (z) { return frac(z[1] / z[2]); }).join(" \\cdot ") + " " + eqT(T.s / T.o, 3) + " \\end{aligned}"]; }, read: function (m, s) { var T = twoWords(+m[0], +m[1], s); return "P(spam) " + eqH(T.p, 4) + (T.p === 0 ? ". A single zero vetoes everything else: switch the smoothing on." : ""); } });
    /* 2 · real messages */
    S.push({ phase: "s", title: "A real filter, word by word", text: "The same arithmetic with 4,459 real text messages, 598 of them spam. The model has counted 7,390 different words. Only 13% of the messages are spam, so every message starts at $\\ln(598/3861) \\approx -1.865$. Words the model has never seen are ignored.",
      ctl: [{ label: "message", vals: [[0, "1"], [1, "2"], [2, "3"], [3, "4"]], def: 0, again: "▶ Again" }], show: function (i) { var R = realRows(MSGS[i]); return { view: "wf", items: R && items(R), anim: 3500 }; },
      read: function (i) { var R = realRows(MSGS[i]); if (!R) return WAITS; var run = R.prior; return "<b>“" + esc(MSGS[i]) + "”</b>" + tbl(["word", "in spam", "in normal", "log-ratio", "running"], [["(prior)", int(R.nt[1]), int(R.nt[0]), sg(R.prior), fx(R.prior)]].concat(R.rows.map(function (z) { if (z.unknown) return [esc(z.w), "–", "–", "unknown", fx(run)]; run += z.v; return [esc(z.w) + (z.n > 1 ? " ×" + z.n : ""), int(z.cs), int(z.ch), sg(z.d) + (z.n > 1 ? " each" : ""), fx(run)]; }))); } });
    S.push({ phase: "s", title: "Why computers need the logarithm", text: "Each word multiplies the score by a small number. Here a seven-word message is repeated again and again. Soon the product is smaller than the smallest number a computer can store, and it becomes exactly 0: for both classes after 22 words in 32 bits and after 157 words in 64 bits. Then nothing can be compared any more. The sums of logarithms stay harmless numbers: after 200 words $\\ln$ gives about $-1{,}404$ for the normal class.",
      ctl: [{ label: "words", vals: [[7, "7"], [20, "20"], [50, "50"], [200, "200"]], def: 20, again: "▶ Read on" }], show: function (n) { return { view: "underflow", n: n, anim: 1500 }; }, texf: function (n) { if (!model) return []; return ["\\text{product for spam} \\approx " + sciT(logScores(n, 1)[n])]; },
      read: function (n) { if (!model) return WAITS; function z(v) { return v === 0 ? "<b>0</b>" : "fine"; } return "Products stored in 32 bits: spam " + z(rawProduct(n, 1, true)) + ", normal " + z(rawProduct(n, 0, true)) + ". In 64 bits: spam " + z(rawProduct(n, 1)) + ", normal " + z(rawProduct(n, 0)) + "."; } });
    S.push({ phase: "s", title: "The naive part: evidence counted twice", text: "The words are <i>not</i> independent. <i>claim</i> and <i>prize</i> usually come together in spam. Whoever has read one is hardly surprised by the other. But the model adds the full evidence of both. And if a phrase is repeated, it counts again, although nothing new was said.",
      ctl: [{ label: "phrase", vals: PHRASES.map(function (p, i) { return [i, i === 3 ? "twice" : p]; }), def: 1 }], show: function (i) { var R = realRows(PHRASES[i]); return { view: "wf", items: R && items(R) }; }, read: function (i) { var R = realRows(PHRASES[i]); return R ? "“" + PHRASES[i] + "”: log-odds <b>" + fx(R.e.logOdds) + "</b>, P(spam) " + pr(R.e.p) : WAITS; } });
    S.push({ phase: "s", title: "The same clue, stored several times", text: "A clue is active in 80% of class 1 and in 20% of class 0, so it multiplies the odds of class 1 by 4. Now somebody stores it several times. Nothing new is learned, so the correct probability (green) stays. Naive Bayes multiplies the ratio again and again and becomes surer. With equal priors the <i>answer</i> stays right. With a prior of 1 : 5 even the answer flips.",
      ctl: [{ label: "stored", vals: [[1, "once"], [2, "2×"], [3, "3×"], [5, "5×"]], def: 3 }, { label: "prior", vals: [[1, "1 : 1"], [0.2, "1 : 5"]], def: 1 }], show: function (k, p) { return { view: "copies", k: k, prior: p, anim: 600 }; }, texf: function (k, p) { var o = p * Math.pow(4, k); return ["\\text{odds} = " + (p === 1 ? "1" : "\\tfrac15") + " \\cdot 4^{" + k + "} = " + f(o, 1) + " \\;\\Rightarrow\\; P " + eqT(o / (1 + o), 3)]; } });
    S.push({ phase: "s", title: "1,115 new messages and a threshold", text: "How good is the filter on messages it has never seen? Each one gets its log-odds. The two groups separate well. Where should we cut? At 0 the likelier class wins. But a lost normal message hurts more than one spam in the inbox, so a mail program may cut further to the right. <b>Precision</b>: how many of the messages called spam are spam. <b>Recall</b>: how much of the spam was found. $F_1$ combines both: twice the caught spam, divided by the same number plus all mistakes. This equals the formula with precision and recall in the Theory section.",
      ctl: [{ label: "threshold", vals: [[-5, "−5"], [0, "0"], [3, "3"], [10, "10"]], def: 0 }], show: function (t) { return { view: "hist", t: t }; }, texf: function (t) { var C = confusion(t); return ["\\begin{aligned} \\text{precision} &= \\frac{" + C.hit + "}{" + C.hit + " + " + C.fa + "} " + eqT(C.P) + " \\\\ \\text{recall} &= \\frac{" + C.hit + "}{149} " + eqT(C.R) + " \\\\ F_1 &= \\frac{2 \\cdot " + C.hit + "}{2 \\cdot " + C.hit + " + " + C.fa + " + " + C.miss + "} " + eqT(C.F) + " \\end{aligned}"]; }, read: function (t) { var C = confusion(t); return "Missed spam: <b>" + C.miss + "</b> of 149. Normal messages lost: <b>" + C.fa + "</b> of 966."; } });
    /* 3 · numbers and borders */
    S.push({ phase: "g", title: "Two ways to find the weights", text: "The log-odds is a constant plus, for every word, a weight times its count. That is exactly the formula of <b>logistic regression</b> (03-06). Only the way to the weights differs. Naive Bayes describes how messages of each class are made, so it is a <b>generative</b> model; it finds each weight alone, by counting. Logistic regression is <b>discriminative</b>: it adjusts all weights together so that the training labels become as probable as possible, with a small penalty for large weights. It has noticed that <i>claim</i> and <i>prize</i> come together, and gives them less. The penalty keeps the weights small as well.",
      tex: ["\\ln\\frac{P(\\text{spam} \\mid \\mathbf x)}{P(\\text{normal} \\mid \\mathbf x)} = \\beta_0 + \\sum_w x_w\\, \\beta_w", "\\beta_w^{\\text{NB}} = \\ln \\frac{\\hat P(w \\mid \\text{spam})}{\\hat P(w \\mid \\text{normal})}"], show: function () { return { view: "weights", anim: 900 }; }, ctl: [{ again: "▶ Again" }] });
    var G = fitGauss(FRUIT, "own");
    S.push({ phase: "g", title: "Measured numbers: a bell curve per class", text: "The fruit of 03-08: width and height in cm. A width cannot be counted like a word. Instead, describe the widths of each class by a <b>normal distribution</b> with the mean $\\mu$ and the variance $\\sigma^2$ of that class. The height of the bell at the star says how well the star fits. Multiply over the features: <b>Gaussian naive Bayes</b>.",
      ctl: [{ label: "feature", vals: [[0, "width"], [1, "height"]], def: 0, again: "▶ Draw the curves" }], show: function (j) { return { view: "bell", j: j, anim: 900 }; }, texf: function (j) { return ["p(x \\mid c) = \\frac{1}{\\sqrt{2\\pi\\sigma_c^2}}\\, e^{-(x - \\mu_c)^2 / (2\\sigma_c^2)}", "\\begin{aligned} " + [0, 1].map(function (c) { return "p(" + f(q[j], 1) + " \\mid \\text{" + FN[c] + "}) &: \\mu = " + f(G.mu[c][j], 2) + ", \\sigma^2 = " + f(G.S[c][2 * j], 2) + ": \\text{height } " + (bell(q[j], G.mu[c][j], G.S[c][2 * j]) < 0.0001 ? "< 0.0001" : eqT(bell(q[j], G.mu[c][j], G.S[c][2 * j]), 4)); }).join(" \\\\ ") + " \\end{aligned}"]; } });
    S.push({ phase: "g", title: "The map of the bells", text: "Both features together. The ellipses show what the model believes about each class. They lie <b>parallel to the axes</b>, because naive Bayes ignores that a wide apple is usually also high. If each class has its own variances, the border is curved. If the classes share them, the squares cancel and the border is a straight line. <b>LDA</b> also learns the tilt, one for both classes. <b>Own, tilted</b> gives each class a tilt of its own, and the border is curved again. Drag the star.",
      ctl: [{ label: "model", vals: [["own", "own variances"], ["shared", "shared"], ["lda", "LDA"], ["qda", "own, tilted"]], def: "own" }], show: function (m) { return { view: "plane", mode: m, drag: 1 }; }, read: function (m) { var M = fitGauss(FRUIT, m), p = 1 / (1 + Math.exp(-gaussOdds(M, q))), ok = FRUIT.filter(function (u) { return (gaussOdds(M, u) > 0 ? 1 : 0) === u[2]; }).length; return "Star at (" + f(q[0], 1) + ", " + f(q[1], 1) + "): " + ftag(p > 0.5 ? 1 : 0) + ", P(apple) <b>" + eqH(p, 3) + "</b>. Right on " + ok + " of the 10 known pieces."; } });
    S.push({ phase: "g", title: "Features that go together: LDA", text: "Two classes with the means $(-1, 0)$ and $(1, 0)$ and the correlation $\\rho$ inside each class. Feature 2 has the same mean in both classes, so naive Bayes finds it useless: its border is always vertical. <b>Linear discriminant analysis</b> (LDA) uses the full covariance $\\Sigma$ and tilts the border along the clouds. Feature 2 tells it how much of feature 1 is just the common swing.",
      ctl: [{ label: "ρ", vals: [[0, "0"], [0.5, "0.5"], [0.8, "0.8"], [0.95, "0.95"]], def: 0.8 }], show: function (r) { return { view: "tilt", r: r }; }, texf: function (r) { var d = 1 - r * r; return ["\\mathbf w = \\Sigma^{-1}(\\boldsymbol\\mu_1 - \\boldsymbol\\mu_0)", "\\mathbf w = \\frac{1}{" + f(d, 4) + "} \\begin{pmatrix} 1 & " + f(-r, 2) + " \\\\ " + f(-r, 2) + " & 1 \\end{pmatrix} \\begin{pmatrix} 2 \\\\ 0 \\end{pmatrix} " + (exact(2 / d, 2) && exact(2 * r / d, 2) ? "=" : "\\approx") + " \\begin{pmatrix} " + f(2 / d, 2) + " \\\\ " + f(-2 * r / d, 2) + " \\end{pmatrix}"]; }, read: function (r) { var e = tiltErrors(r); return "Share of wrong answers: naive Bayes <b>" + pc(e.nb) + "</b>, LDA <b>" + pc(e.lda) + "</b> (best possible)."; } });
    S.push({ phase: "g", title: "When the description is wrong", text: "LDA describes the clouds, logistic regression only looks for a border. Both get the same points. Switch on the <b>outliers</b>: every tenth training point, always a blue one, is moved far out on its own side. These points are easy to classify, but they drag the mean and the covariance of LDA, and with them the border. Logistic regression hardly moves: those points are already right by a wide margin.",
      ctl: [{ label: "points", vals: [[10, "10"], [50, "50"], [200, "200"], [2000, "2,000"]], def: 200 }, { label: "data", vals: [[0, "clean"], [1, "outliers"]], def: 0 }], show: function (n, o) { return { view: "out", n: n, o: o }; }, texf: function (n, o) { var D = gen(n, 5, !!o), L = lda(D), R = logreg(D, 1); return ["\\begin{aligned} \\mathbf w_{\\text{LDA}} &\\approx (" + fx(L.w[0]) + ",\\ " + fx(L.w[1]) + ") \\\\ \\mathbf w_{\\text{LR}} &\\approx (" + fx(R.w[0]) + ",\\ " + fx(R.w[1]) + ") \\end{aligned}"]; }, read: function (n, o) { var D = gen(n, 5, !!o); return "Wrong on 4,000 new points: LDA <b>" + pc(errOf(lda(D), TE[o])) + "</b>, logistic regression <b>" + pc(errOf(logreg(D, 1), TE[o])) + "</b>."; } });
    S.push({ phase: "g", title: "More data helps, if the description fits", text: "One data set can be lucky, so these curves are averages over 30 training sets per size. With clean data both models come close to the best possible error. With outliers LDA stops improving: its description of the blue class stays wrong, no matter how many points it sees. With 6 points, LDA must estimate a whole covariance matrix from almost nothing.",
      ctl: [{ label: "data", vals: [[0, "clean"], [1, "outliers"]], def: 0, again: "▶ Draw the curves" }], show: function (o) { return { view: "curves", o: o, anim: 1500 }; }, read: function (o) { var C = curves(o), z = C[C.length - 1]; return "With 6 points: LDA " + pc(C[0].lda) + ", logistic regression " + pc(C[0].lr) + ". With 2,000 points: LDA <b>" + pc(z.lda) + "</b>, logistic regression <b>" + pc(z.lr) + "</b>."; } });
    S.push({ phase: "g", title: "Few messages: counting learns faster", text: "The same race on text, averaged over ten random selections of messages. With 50 messages naive Bayes is already useful and logistic regression is not. Counting needs only a few examples per word, while the other must balance thousands of weights at once. With all 4,459 messages the two are almost equal. Ng and Jordan described this pattern in 2002.",
      ctl: [{ again: "▶ Draw the curves" }], tex: ["\\begin{aligned} n = 50: \\ & F_1 \\approx 0.748 \\text{ (NB)}, \\ 0.369 \\text{ (LR)} \\\\ n = 4{,}459: \\ & F_1 \\approx 0.945 \\text{ (NB)}, \\ 0.940 \\text{ (LR)} \\end{aligned}"], show: function () { return { view: "curves", text: 1, anim: 1500 }; } });
    /* 4 · digits */
    S.push({ phase: "d", title: "Count pixels instead of words", text: "MNIST digits with $14 \\times 14$ pixels. A pixel is either inked or not, like a word that occurs or not. Training counts, for each digit and each pixel, how often it is inked, with one imaginary image with ink and one without. The ten pictures are the counts: the learned <b>templates</b>. A single pass is enough. In the formula $N_y$ is the number of images of digit $y$, and $N_{y,j}$ is the number of those with ink in pixel $j$.",
      tex: ["\\hat\\theta_{y,j} = \\frac{N_{y,j} + 1}{N_y + 2}"], ctl: [{ label: "images", vals: [[10, "10"], [100, "100"], [1000, "1,000"], [4000, "4,000"]], def: 4000, again: "▶ Count" }], show: function (n) { return { view: "templates", n: n, anim: 3500 }; }, read: function (n) { if (!DIG) return ""; var M = counted(n), no = M.ny.map(function (v, d) { return v ? "" : d; }).filter(String); return "After " + images(n) + " it reads <b>" + pc(accuracy(weights(M), DIG.Bt, DIG.yt)) + "</b> of 1,000 test images correctly." + (no.length ? " It has not seen any " + no.join(", ") + " yet, so it never gives " + (no.length > 1 ? "these answers." : "this answer.") : ""); } });
    S.push({ phase: "d", title: "Every pixel has a say", text: "To read an image, each of the 196 pixels adds its evidence. Red pixels speak for the winner, blue ones for its rival. Pixels without ink count as well: an empty place where a digit usually has ink is strong evidence against it. The bars compare the scores $s_y$ of all ten digits; the best one gets 0.",
      tex: ["s_y = \\ln \\hat P(y) + \\sum_{j=1}^{196} \\ln \\hat P(x_j \\mid y)"], ctl: [{ label: "test image", vals: [[0, "7"], [1, "2"], [2, "1"], [3, "0"], [4, "4"], ["bad0", "mistake 1"], ["bad1", "mistake 2"]], def: 0 }], show: function (v) { return { view: "evidence", i: testIndex(v), anim: 700 }; }, read: function (v) { if (!DIG) return ""; var i = testIndex(v), p = softmax(scores(weights(FULL), DIG.Bt, i)), k = argmax(p); return "Answer <b>" + k + "</b>" + (k === DIG.yt[i] ? " (right)" : " (wrong, it is " + a_(DIG.yt[i]) + ")") + ". The model claims a probability " + pr(p[k]) + "."; } });
    S.push({ phase: "d", title: "A generative model can draw", text: "Naive Bayes describes how a digit comes about, so it can invent new ones: throw a coin for every pixel, with the probability of ink from the template. The amount of ink is right, but the lines are ragged. In a real digit, neighbours agree: next to ink there is usually ink. The coins know nothing about each other. Here you <i>see</i> the naive assumption.",
      ctl: [{ label: "digit", vals: [0, 1, 2, 3, 4, 5, 6, 7, 8, 9].map(function (d) { return [d, String(d)]; }), def: 3, again: "▶ Throw the coins again" }], show: function (d) { return { view: "sample", d: d, anim: 1600 }; } });
    S.push({ phase: "d", title: "Too sure of itself", text: "How reliable are the claimed probabilities? Sort the 1,000 test images by how sure the model says it is (grey) and count how often it is right (green). A <b>calibrated</b> model would have equal bars. Neighbouring pixels repeat the same clue, and the model counts it again and again, as in step 10. So its probabilities are useful for ranking, not for taking literally.",
      show: function () { return { view: "reliab", anim: 900 }; }, ctl: [{ again: "▶ Again" }], read: function () { if (!DIG) return ""; var R = reliability(); return "On average it claims <b>" + pc(R.conf) + "</b> and is right in <b>" + pc(R.acc) + "</b>."; } });
    S.push({ phase: "d", title: "Naive Bayes in practice", text: "A few lines of scikit-learn do all of this. <code>MultinomialNB</code> takes word counts, <code>BernoulliNB</code> yes/no features, <code>GaussianNB</code> measured numbers, and <code>LinearDiscriminantAnalysis</code> learns the tilt. Naive Bayes is a fast first model: it learns in one pass, can go on learning message by message, and explains every decision. Now train your own filter below.",
      html: '<pre class="nb-code">from sklearn.feature_extraction.text import CountVectorizer\nfrom sklearn.naive_bayes import MultinomialNB\nfrom sklearn.pipeline import make_pipeline\n\nspam_filter = make_pipeline(CountVectorizer(),\n                            MultinomialNB(alpha=1.0))\nspam_filter.fit(train_texts, train_labels)\nspam_filter.predict_proba(["Free lunch now"])\n\nnb = spam_filter[-1]          # one weight per word:\nnb.feature_log_prob_[1] - nb.feature_log_prob_[0]</pre>', show: function () { return { view: "pipe", anim: 2500 }; }, ctl: [{ again: "▶ Again" }] });
    return S;
  }
  var bad = null;
  function testIndex(v) { if (!/^bad/.test(v)) return +v; if (!DIG) return 0; if (!bad) { bad = []; var W = weights(FULL); for (var t = 0; t < 1000 && bad.length < 2; t++) if (argmax(scores(W, DIG.Bt, t)) !== DIG.yt[t]) bad.push(t); } return bad[+v.slice(3)]; }

  /* ---------- running a step ---------- */
  function apply() {
    show = typeof cur.show === "function" ? cur.show.apply(null, pick) : cur.show; var h = "";
    (cur.ctl || []).forEach(function (c, z) { h += '<div class="nb-btns">' + (c.vals ? "<span>" + c.label + ":</span>" + c.vals.map(function (v, k) { return '<button type="button" data-z="' + z + '" data-k="' + k + '"' + (String(v[0]) === String(pick[z]) ? ' class="on"' : "") + ">" + v[1] + "</button>"; }).join("") : "") + (c.again ? '<button type="button" data-k="again">' + c.again + "</button>" : "") + "</div>"; });
    if ((show.drag || show.view === "bell") && (q[0] !== Q0[0] || q[1] !== Q0[1])) h += '<div class="nb-btns"><button type="button" data-k="home">Star back to (7, 8)</button></div>';
    $("#nb-ctl").innerHTML = h; $("#nb-out").innerHTML = cur.read ? cur.read.apply(null, pick) : "";
    clearTimeout(tm); if (!show.anim || quiet) { rev = 1; draw(); return; } var t0 = Date.now(); (function tick() { rev = Math.min(1, (Date.now() - t0) / show.anim); draw(); if (rev < 1) tm = setTimeout(tick, 40); })();
  }
  var quiet = false, stepper = null;
  function texCard() {
    if (!cur.texf) return; var card = $("#nb-card"); card.querySelectorAll(".st-dyn").forEach(function (e) { e.remove(); }); var a = card.querySelector(".st-sym, .st-html, .st-after"), T = cur.texf.apply(null, pick);
    if (!card.querySelector(".st-lbl")) { var l = document.createElement("div"); l.className = "st-lbl st-dyn"; l.textContent = "Formula for the chosen setting"; card.insertBefore(l, a); }
    T.forEach(function (t) { var d = U.tex(t); d.classList.add("st-dyn"); card.insertBefore(d, a); }); U.fitTex(card);
  }
  $("#nb-ctl").addEventListener("click", function (ev) { var b = ev.target.closest("button"), k; if (!b) return; stepper.stop(); k = b.getAttribute("data-k"); if (k === "home") { q = Q0.slice(); stepper.refresh(); return; } if (k === "again") { if (show.view === "sample") sampleSeed++; } else { var z = +b.getAttribute("data-z"); pick[z] = cur.ctl[z].vals[+k][0]; } texCard(); apply(); });
  var dragging = false;
  function dragTo(ev) { var r = svg.getBoundingClientRect(), x = 2 + ((ev.clientX - r.left) / r.width * 440 - 34) / 36, y = 4 + (336 - (ev.clientY - r.top) / r.height * 376) / 36; q = [Math.max(2.2, Math.min(12.8, Math.round(10 * x) / 10)), Math.max(4.2, Math.min(12.8, Math.round(10 * y) / 10))]; quiet = true; stepper.refresh(); quiet = false; }
  svg.addEventListener("pointerdown", function (ev) { if (!show.drag) return; ev.preventDefault(); stepper.stop(); dragging = true; try { svg.setPointerCapture(ev.pointerId); } catch (e) { /* synthetic event */ } dragTo(ev); });
  svg.addEventListener("pointermove", function (ev) { if (dragging) dragTo(ev); });
  ["pointerup", "pointercancel"].forEach(function (n) { svg.addEventListener(n, function () { dragging = false; }); });
  stepper = Stepper({
    bar: $("#nb-bar"), card: $("#nb-card"), phases: [{ key: "b", label: "1 · By hand" }, { key: "s", label: "2 · Real messages" }, { key: "g", label: "3 · Numbers and borders" }, { key: "d", label: "4 · Digits" }], getSteps: getSteps, playMs: 7000,
    onStep: function (i, s) { if (i !== idx || !cur) pick = (s.ctl || []).map(function (c) { return c.vals ? c.def : null; }); idx = i; cur = s; texCard(); apply(); },
  });

  /* ---------- "Train your own spam filter" ---------- */
  var EX = [["Prize", "Congratulations! You have been selected to win a £1000 cash prize. Text WIN to 80000 now to claim. T&Cs apply."], ["Competition", "FREE entry to our weekly competition! Reply YES to win a new mobile phone. 150p per message."], ["Lunch", "Hey, are we still meeting for lunch tomorrow? Let me know what time works for you."], ["Running late", "Sorry I'll be late, the bus is stuck in traffic. See you at 7."], ["Mixed", MSGS[3]], ["Free lunch now", TEST]];
  var raw = null, mine = null, taught = [], msg = $("#nb-msg");
  function emptyModel() { return new NBSpam.Model({ words: [], delta: [], count_spam: [], count_ham: [], prior_log_odds: 0, n_train: [0, 0], tot: [0, 0] }); }
  function newBase() { var b = $("#nb-base").value; taught = []; if (b === "real") mine = raw ? new NBSpam.Model(JSON.parse(raw)) : null; else { mine = emptyModel(); if (b === "six") TOY.forEach(function (m) { mine.teach(m[0], m[1]); }); } drawMine(); }
  function drawMine() {
    var v = $("#nb-verdict"), st = $("#nb-stat"), p = $("#nb-play"), L = $("#nb-taught"); wipe(p); p.style.display = "none"; if (!mine) { v.textContent = ""; st.textContent = "Loading the word counts …"; return; } var n = mine.m.n_train;
    L.innerHTML = "The filter has counted <b>" + (n[0] + n[1]).toLocaleString("en-US") + "</b> message" + (n[0] + n[1] === 1 ? "" : "s") + " (" + int(n[1]) + " spam, " + int(n[0]) + " normal) with " + int(mine.m.words.length) + " different word" + (mine.m.words.length === 1 ? "" : "s") + "." + (taught.length ? '<ul class="nb-list">' + taught.map(function (t) { return "<li><b style=\"color:" + (t[1] ? RED : BLUE) + '">' + (t[1] ? "spam" : "normal") + "</b>: " + esc(t[0]) + "</li>"; }).join("") + "</ul>" : "");
    if (!n[0] || !n[1]) { v.textContent = "No answer yet"; v.style.color = MUTED; st.innerHTML = "The filter needs at least one spam message and one normal message. Type one and teach it."; return; }
    var R = realRows(msg.value, mine), unk = R.rows.filter(function (z) { return z.unknown; }).map(function (z) { return z.w; }), tie = Math.abs(R.e.logOdds) < 1e-9, sp = R.e.logOdds > 0; v.textContent = tie ? "Undecided: both classes are equally probable" : sp ? "Spam" : "Normal"; v.style.color = tie ? INK : sp ? RED : BLUE;
    st.innerHTML = "P(spam) " + pr(R.e.p) + ", log-odds <b>" + fx(R.e.logOdds) + "</b>." + (R.known.length ? "" : " There is no known word, so only the prior counts.") + (R.known.length > 11 ? " The picture shows the 11 strongest words." : "") + (unk.length ? "<br>Never seen, so ignored: " + esc(unk.join(", ")) + "." : "");
    var K = R.known; if (K.length > 11) { var keep = K.slice().sort(function (a, b) { return Math.abs(b.v) - Math.abs(a.v); }).slice(0, 11), rest = 0; K.forEach(function (z) { if (keep.indexOf(z) < 0) rest += z.v; }); K = K.filter(function (z) { return keep.indexOf(z) >= 0; }).concat([{ w: "others", n: 1, v: rest }]); }
    p.style.display = ""; waterfall(p, items({ prior: R.prior, known: K }), 280);
  }
  function teach(label) { if (!mine) return; if (!NBSpam.tokenize(msg.value).length) { $("#nb-stat").textContent = "Type a message with at least one word of two or more letters, then say what it is."; return; } mine.teach(msg.value, label); taught.unshift([msg.value.length > 70 ? msg.value.slice(0, 67) + "…" : msg.value, label]); drawMine(); }
  EX.forEach(function (e) { var b = document.createElement("button"); b.type = "button"; b.textContent = e[0]; b.addEventListener("click", function () { msg.value = e[1]; drawMine(); }); $("#nb-ex").appendChild(b); });
  msg.value = EX[4][1]; msg.addEventListener("input", drawMine); $("#nb-base").addEventListener("change", newBase); $("#nb-spam").addEventListener("click", function () { teach(1); }); $("#nb-ham").addEventListener("click", function () { teach(0); }); $("#nb-forget").addEventListener("click", newBase); drawMine();
  if (H0.base) { $("#nb-base").value = H0.base; newBase(); }
  fetch("nb-model.json").then(function (r) { return r.text(); }).then(function (t) { raw = t; model = new NBSpam.Model(JSON.parse(t)); if ($("#nb-base").value === "real") newBase(); if (/wf|underflow/.test(show.view)) stepper.refresh(); }).catch(function () { $("#nb-stat").textContent = "The word counts could not be loaded."; });

  /* ---------- "Teach it digits by counting pixels" ---------- */
  function loadDigits() {
    var im = new Image(); im.onerror = function () { digErr = true; $("#nb-dstat").textContent = "The images could not be loaded."; };
    im.onload = function () {
      var c = document.createElement("canvas"); c.width = im.width; c.height = im.height; var x = c.getContext("2d", { willReadFrequently: true }); x.drawImage(im, 0, 0); var p = x.getImageData(0, 0, c.width, c.height).data, Y = window.SOFTMAX_DIGIT_LABELS.split("").map(Number), N = Y.length, X = new Float64Array(N * ND);
      for (var i = 0; i < N; i++) for (var j = 0; j < ND; j++) X[i * ND + j] = Math.round(p[4 * ((Math.floor(i / 100) * 14 + Math.floor(j / 14)) * im.width + (i % 100) * 14 + j % 14)] / 17);
      var B = binar(X); DIG = { B: B.slice(0, 4000 * ND), y: Y.slice(0, 4000), Bt: B.slice(4000 * ND), yt: Y.slice(4000), Xt: X.slice(4000 * ND) }; FULL = count(newCounts(), DIG.B, DIG.y, 0, 4000); forget(); if (cur.phase === "d") stepper.refresh();
    };
    im.src = "softmax-digits.png";
  }
  var LAB = null, ltm = null, pad = $("#nb-draw"), pctx = pad.getContext("2d", { willReadFrequently: true }), padB = null, padY = -1, pen = null;
  function forget() { clearTimeout(ltm); LAB = { M: newCounts(), W: null, H: [] }; drawLab(); }
  function countTo(goal) { clearTimeout(ltm); if (!DIG) return; if (goal < LAB.M.n) forget(); (function tick() { var n = LAB.M.n; if (n >= goal) return; count(LAB.M, DIG.B, DIG.y, n, Math.min(goal, n + (n < 100 ? 10 : n < 1000 ? 50 : 200))); LAB.W = weights(LAB.M); LAB.H.push([LAB.M.n, accuracy(LAB.W, DIG.Bt, DIG.yt)]); drawLab(); ltm = setTimeout(tick, 60); })(); }
  function drawLab() {
    if (!DIG) return; var n = LAB.M.n, s = $("#nb-dcurve"), H = LAB.H, x = $("#nb-tpl").getContext("2d"), y, j; $("#nb-dn").value = String(n); if ($("#nb-dn").selectedIndex < 0) $("#nb-dn").value = "";
    $("#nb-dstat").innerHTML = n ? "Counted: <b>" + int(n) + "</b> images. It reads <b>" + pc(H[H.length - 1][1]) + "</b> of 1,000 test images correctly." : "Nothing counted yet. Press <b>▶ Count the images</b>."; x.fillStyle = "#fff"; x.fillRect(0, 0, 840, 360);
    for (y = 0; y < 10; y++) { var px = 6 + 167 * (y % 5), py = 6 + 178 * Math.floor(y / 5); for (j = 0; j < ND; j++) { var g = Math.round(255 - 235 * (LAB.W ? LAB.W.th[y * ND + j] : 0.5)); x.fillStyle = "rgb(" + g + "," + g + "," + g + ")"; x.fillRect(px + (j % 14) * 11, py + Math.floor(j / 14) * 11, 11, 11); } x.fillStyle = RED; x.font = "bold 24px system-ui, sans-serif"; x.fillText(String(y), px + 5, py + 24); }
    wipe(s); var a = box(s, 40, 20, 278, 118, 1, Math.log10(4000), 0, 1, [10, 100, 1000, 4000].map(function (v) { return [Math.log10(v), int(v)]; }), [0, 0.5, 1].map(function (v) { return [v, pc(v, 0)]; }), "counted images", "right answers on 1,000 test images"); if (H.length) { line(H.map(function (h) { return [a.X(Math.log10(h[0])), a.Y(h[1])]; }), BLUE, 2.6, "", s); y = H[H.length - 1]; el("circle", { cx: a.X(Math.log10(y[0])), cy: a.Y(y[1]), r: 4, fill: BLUE }, s); } drawAnswer();
  }
  function drawAnswer() {
    var o = $("#nb-dout"), s = $("#nb-dbars"); wipe(s); s.style.display = padB && LAB && LAB.W ? "" : "none"; if (!padB) { o.textContent = "Draw one large digit with the mouse or a finger."; return; } if (!LAB || !LAB.W) { o.innerHTML = "Nothing counted yet. Press <b>▶ Count the images</b>."; return; }
    var p = softmax(scores(LAB.W, padB, 0)), k = argmax(p); o.innerHTML = "The answer is <b>" + k + "</b>" + (padY >= 0 ? (padY === k ? " (right)" : " (wrong: it is " + a_(padY) + ")") : "") + ". The model claims a probability " + pr(p[k]) + ".";
    var j, r = p.map(function (v, d) { return [v, d]; }).filter(function (z) { return z[1] !== k; }).sort(function (u, v) { return v[0] - u[0]; })[0][1], T = LAB.W.th, E = []; if (padY >= 0 && padY !== k) r = padY;
    for (j = 0; j < ND; j++) E.push((padB[j] ? Math.log(T[k * ND + j] / T[r * ND + j]) : Math.log((1 - T[k * ND + j]) / (1 - T[r * ND + j]))) / 2.5);
    txt(8, 14, "it sees", {}, s); gridImg(s, padB, 8, 20, 5.5, grey); txt(8, 116, k + " (red) or " + r + " (blue)?", { "font-size": 11.5 }, s); gridImg(s, E, 8, 122, 5.5, redblue); txt(130, 14, "claimed probability", {}, s); p.forEach(function (v, d) { var h = 130 * v; el("rect", { x: 124 + 31 * d, y: 170 - h, width: 24, height: Math.max(1, h), fill: d === k ? AMBER : GREY }, s); mid(136 + 31 * d, 188, d, { "font-weight": d === k ? 700 : 400 }, s); if (v > 0.01) mid(136 + 31 * d, 165 - h, pc(v, 0), { "font-size": 11 }, s); });
  }
  function clearPad() { pctx.fillStyle = "#000"; pctx.fillRect(0, 0, 224, 224); padB = null; padY = -1; drawAnswer(); }
  function fromPad() { var d = pctx.getImageData(0, 0, 224, 224).data, p = new Float64Array(224 * 224); for (var i = 0; i < p.length; i++) p[i] = d[4 * i] / 255; padB = binar(prep(p, 224)); }
  function showTest(i) { padY = DIG.yt[i]; padB = DIG.Bt.slice(i * ND, (i + 1) * ND); for (var j = 0; j < ND; j++) { var g = Math.round(17 * DIG.Xt[i * ND + j]); pctx.fillStyle = "rgb(" + g + "," + g + "," + g + ")"; pctx.fillRect((j % 14) * 16, Math.floor(j / 14) * 16, 16, 16); } drawAnswer(); }
  function padPt(ev) { var r = pad.getBoundingClientRect(); return [(ev.clientX - r.left) / r.width * 224, (ev.clientY - r.top) / r.height * 224]; }
  function ink(p) { pctx.strokeStyle = "#fff"; pctx.lineWidth = 18; pctx.lineCap = pctx.lineJoin = "round"; pctx.beginPath(); pctx.moveTo(pen[0], pen[1]); pctx.lineTo(p[0], p[1] + 0.01); pctx.stroke(); pen = p; fromPad(); drawAnswer(); }
  pad.addEventListener("pointerdown", function (ev) { ev.preventDefault(); if (padY >= 0) clearPad(); try { pad.setPointerCapture(ev.pointerId); } catch (e) { /* synthetic event */ } pen = padPt(ev); ink(pen); });
  pad.addEventListener("pointermove", function (ev) { if (pen) ink(padPt(ev)); }); ["pointerup", "pointercancel"].forEach(function (n) { pad.addEventListener(n, function () { pen = null; }); });
  $("#nb-learn").addEventListener("click", function () { if (!DIG) return; forget(); countTo(4000); }); $("#nb-reset").addEventListener("click", function () { if (DIG) forget(); }); $("#nb-dn").addEventListener("change", function () { if (!DIG) return; var n = +this.value; if (n === 0) forget(); else countTo(n); }); $("#nb-clear").addEventListener("click", clearPad);
  $("#nb-rand").addEventListener("click", function () { if (DIG) showTest(Math.floor(Math.random() * 1000)); });
  $("#nb-wrong").addEventListener("click", function () { if (!DIG) return; if (!LAB.W) { $("#nb-dout").textContent = "Count some images first."; return; } for (var s = Math.floor(Math.random() * 1000), i = 0; i < 1000; i++) { var t = (s + i) % 1000; if (argmax(scores(LAB.W, DIG.Bt, t)) !== DIG.yt[t]) { showTest(t); return; } } });
  clearPad(); loadDigits();
  window.NbStepApi = { steps: getSteps, stepper: function () { return stepper; }, lab: function () { return { LAB: LAB, DIG: DIG, mine: mine }; }, countTo: countTo, reliability: reliability, realRows: realRows, confusion: confusion, logScores: logScores };
}
