/* Model evaluation, step by step. Part 1: ten scored examples, the four kinds of answers, metrics, costs. Part 2: every threshold at once (ROC,
 * AUC as pairs, precision-recall, rare positives, two bell curves). Part 3: probabilities, several classes, numbers. Part 4: an honest
 * number (one split, interval, bootstrap, folds, learning curve). Part 5: choosing a model (search, optimism, leaks, grid or random, two
 * models on the same examples). Part 6: a digit reader is examined. Labs: "Be the threshold" and "Examine a digit reader" (trained in the
 * browser). All 13 steps of the older version are kept.
 * Digits: MNIST, CC BY-SA 3.0. Written for the Hands-on AI Teaching Studio. Licence: MIT.
 * demo-builds/check_evalstep.py repeats the numbers with scikit-learn and NumPy.
 * URL hash: #step=N, #lab=1 (&data=ten&t=0.5&miss=1&alarm=1), #lab=2 (&model=soft&images=4000).
 */
/* What the signs of each step mean, by step title; stepper.js shows the line below the formulas. */
if (typeof window !== "undefined") window.StepperSymbols = {
  "Four kinds of answers": "$TP$, $FN$, $FP$ and $TN$ are the numbers of examples in the four boxes: true positives, false negatives, false positives and true negatives.",
  "Metrics from the four boxes": "$TP$, $FN$, $FP$ and $TN$ are the counts of the four boxes, and FPR is the false positive rate.",
  "Rare positives": "FPR is the false positive rate, the share of the negatives that get an alarm.",
  "More than two classes": "F1 joins precision and recall of one class (step 3).",
  "The bootstrap": "The two numbers in the bracket $[\\ ]$ are the ends of the middle 95% of the 1,000 copies.",
  "One number for precision and recall": "$P$ is the precision and $R$ the recall. $\\beta$ says how much more recall counts.",
  "The threshold is a choice": "$t$ is the threshold. The arrows mean “falls” and “rises”.",
  "Let the costs decide": "$FN$ and $FP$ count the misses and the false alarms. $p$ is the predicted probability, and $c_{FP}$ and $c_{FN}$ are the prices of a false alarm and of a miss.",
  "The ROC curve: every threshold at once": "TPR is the true positive rate, the same as recall, and FPR the false positive rate. $TP(t)$ and $FP(t)$ are the counts at the threshold $t$.",
  "AUC: pairs in the right order": "$\\sum$ means “add up”, here over every positive $i$ and every negative $j$. $n_+$ and $n_-$ are the numbers of positives and negatives, and $s_i$ is the score of example $i$. The bracket $[\\ ]$ is 1 if its statement is true and 0 if not. A pair with equal scores would count one half; there is none here.",
  "The precision–recall curve": "$\\sum_k$ adds up over the list. $P_k$ and $R_k$ are precision and recall after the first $k$ examples of the list.",
  "Two bell curves": "$d$ is the distance of the two hills. $\\Phi(z)$ is the probability that a standard normal number is below $z$.",
  "The price of a probability": "$p$ is the stated probability, $y$ the truth (1 or 0), and $\\ln$ the natural logarithm.",
  "Does 70% mean 70%?": "$p_i$ is the forecast for day $i$, $y_i$ is 1 if it rained and 0 if not, and $n$ is the number of days.",
  "When the answer is a number": "$\\sum$ means “add up”, and $|e_i|$ is the size without the sign. $e_i$ is the error of prediction $i$, $y_i$ the true value, and $\\bar y$ the mean of the true values.",
  "One test split is not enough": "SE is the standard error, $a$ the accuracy, and $n$ the number of test points.",
  "How many test examples?": "$n$ is the number of test answers, $\\ln$ the natural logarithm, and $\\pm$ gives the distance to both sides.",
  "Cross-validation": "$K$ is the number of folds, and $\\text{acc}_q$ is the accuracy on fold $q$.",
  "Stratified folds": "$\\#$ means “the number of”, $q$ is the number of the fold, $y$ is the class of a point, and $n$ is the number of all points.",
  "Would more data help?": "$k$ is the number of neighbours.",
  "Choose a setting by cross-validation": "$\\text{CV}(k)$ is the mean accuracy over the five folds, and $\\pm$ its standard deviation over the folds. $\\arg\\max_k$ gives the $k$ with the largest value, and $\\hat k$ is this choice.",
  "The winner was also lucky": "$\\mathbb E$ is the average over many data sets, $\\text{CV}(k)$ the score of setting $k$, and $\\max_k$ takes the largest.",
  "Is A really better than B?": "$p$ is here the p-value: how often fair coins would give a difference at least as large. The bracket with two numbers, one above the other, counts the ways to choose $j$ of the points where the models differ.",
  "Other shares, other precision": "$p$ is the share of ill people. $\\mathbf C$ is the table of the rates for each class, $\\mathbf p$ the list of the shares of the classes, and $\\boldsymbol\\mu$ the list of the shares of the answers.",
};
function EvalStepDemo() {
  "use strict";
  var U = window.StepperUtil, app = document.getElementById("app");

  /* ---------- random numbers ---------- */
  function LCG(seed) { var s = seed >>> 0; return function () { s = (Math.imul(s, 1664525) + 1013904223) >>> 0; return s / 4294967296; }; }
  function gen(n, seed) {                                // P(y = 1 | x) = sigmoid(8 (x2 - 0.5 sin 3 x1)) on the square [-1, 1]^2
    var r = LCG(seed), X = [], Y = [];
    for (var i = 0; i < n; i++) {
      var x1 = 2 * r() - 1, x2 = 2 * r() - 1, p = 1 / (1 + Math.exp(-8 * (x2 - 0.5 * Math.sin(3 * x1))));
      X.push([x1, x2]); Y.push(r() < p ? 1 : 0);
    }
    return { X: X, Y: Y };
  }
  function shuffle(a, r) { for (var i = a.length - 1; i > 0; i--) { var j = Math.floor(r() * (i + 1)), t = a[i]; a[i] = a[j]; a[j] = t; } return a; }
  function stratFolds(Y, K, seed) {                      // shuffle each class, then deal its points to the folds in turn
    var r = LCG(seed), f = Y.map(function () { return 0; });
    [0, 1].forEach(function (c) { var idx = []; Y.forEach(function (y, i) { if (y === c) idx.push(i); }); shuffle(idx, r).forEach(function (i, k) { f[i] = k % K; }); });
    return f;
  }
  function randFolds(n, K, seed) { var r = LCG(seed), idx = []; for (var i = 0; i < n; i++) idx.push(i); var f = []; shuffle(idx, r).forEach(function (i, k) { f[i] = k % K; }); return f; }

  /* ---------- k nearest neighbours ---------- */
  function knnPredict(TX, TY, x, k) {                    // majority of the k nearest training points (k odd, two classes)
    var bd = [], bi = [];                              // the k smallest distances so far, ties by index (as a stable sort)
    for (var i = 0; i < TX.length; i++) {
      var a = TX[i][0] - x[0], b = TX[i][1] - x[1], d = a * a + b * b;
      if (bd.length === k && d >= bd[k - 1]) continue;
      var p = bd.length; while (p > 0 && bd[p - 1] > d) p--;
      bd.splice(p, 0, d); bi.splice(p, 0, i); if (bd.length > k) { bd.pop(); bi.pop(); }
    }
    var s = 0; for (var j = 0; j < k; j++) s += TY[bi[j]];
    return 2 * s > k ? 1 : 0;
  }
  function acc(TX, TY, VX, VY, k) { var c = 0; for (var i = 0; i < VX.length; i++) if (knnPredict(TX, TY, VX[i], k) === VY[i]) c++; return c / VX.length; }
  function split(D, mask) { var X = [], Y = []; D.X.forEach(function (x, i) { if (mask(i)) { X.push(x); Y.push(D.Y[i]); } }); return { X: X, Y: Y }; }
  function cvScores(D, f, K, k) { var out = []; for (var q = 0; q < K; q++) { var tr = split(D, function (i) { return f[i] !== q; }), va = split(D, function (i) { return f[i] === q; }); out.push(acc(tr.X, tr.Y, va.X, va.Y, k)); } return out; }
  function mean(a) { return a.reduce(function (s, v) { return s + v; }, 0) / a.length; }
  function sd(a) { var m = mean(a); return Math.sqrt(a.reduce(function (s, v) { return s + (v - m) * (v - m); }, 0) / a.length); }

  /* ---------- ten scored examples ---------- */
  var IDS = "ABCDEFGHIJ".split(""), S10 = [0.95, 0.85, 0.78, 0.70, 0.62, 0.55, 0.48, 0.40, 0.30, 0.15], Y10 = [1, 1, 0, 1, 0, 0, 1, 0, 0, 0];
  function confusion(S, Y, t) { var c = { tp: 0, fn: 0, fp: 0, tn: 0 }; S.forEach(function (s, i) { if (s >= t) { if (Y[i]) c.tp++; else c.fp++; } else { if (Y[i]) c.fn++; else c.tn++; } }); return c; }
  function metrics(c) {
    var P = c.tp + c.fn, N = c.fp + c.tn, prec = c.tp + c.fp ? c.tp / (c.tp + c.fp) : NaN, rec = P ? c.tp / P : NaN;
    return { acc: (c.tp + c.tn) / (P + N), prec: prec, rec: rec, fpr: N ? c.fp / N : NaN, spec: N ? c.tn / N : NaN, f1: 2 * c.tp + c.fp + c.fn ? 2 * c.tp / (2 * c.tp + c.fp + c.fn) : NaN };
  }
  function roc(S, Y) {                                   // staircase over the distinct scores, highest first
    var o = S.map(function (s, i) { return i; }).sort(function (a, b) { return S[b] - S[a] || a - b; });
    var P = Y.filter(function (y) { return y; }).length, N = Y.length - P, tp = 0, fp = 0, pts = [{ fpr: 0, tpr: 0, t: Infinity }];
    o.forEach(function (i, k) { if (Y[i]) tp++; else fp++; if (k === o.length - 1 || S[o[k + 1]] !== S[i]) pts.push({ fpr: fp / N, tpr: tp / P, t: S[i], tp: tp, fp: fp, prec: tp / (tp + fp), rec: tp / P }); });
    return pts;
  }
  function aucTrap(pts) { var a = 0; for (var k = 1; k < pts.length; k++) a += (pts[k].fpr - pts[k - 1].fpr) * (pts[k].tpr + pts[k - 1].tpr) / 2; return a; }
  function aucPairs(S, Y) { var c = 0, n = 0; S.forEach(function (s, i) { if (!Y[i]) return; S.forEach(function (u, j) { if (Y[j]) return; n++; c += s > u ? 1 : s === u ? 0.5 : 0; }); }); return { c: c, n: n, auc: n ? c / n : NaN }; }
  function ap(pts) { var a = 0, prev = 0; pts.slice(1).forEach(function (p) { a += (p.rec - prev) * p.prec; prev = p.rec; }); return a; }
  function times10(S, Y) { var s = [], y = []; S.forEach(function (v, i) { var m = Y[i] ? 1 : 10; for (var k = 0; k < m; k++) { s.push(v); y.push(Y[i]); } }); return { S: s, Y: y }; }

  /* ---------- the two-dimensional data and the searches ---------- */
  var D = gen(100, 3), KF = 5, FOLD = stratFolds(D.Y, KF, 11), RFOLD = randFolds(100, KF, 11), KS = [1, 3, 5, 7, 9, 11, 15, 21, 31, 41, 51, 61];
  var TEST = gen(4000, 77), cache = {};
  function holdout() {                                    // 200 random 80/20 splits, k = 5
    if (cache.ho) return cache.ho;
    var r = LCG(9), out = [];
    for (var t = 0; t < 200; t++) {
      var idx = []; for (var i = 0; i < 100; i++) idx.push(i); shuffle(idx, r);
      var te = {}; idx.slice(0, 20).forEach(function (i) { te[i] = 1; });
      var tr = split(D, function (i) { return !te[i]; }), va = split(D, function (i) { return te[i]; });
      out.push(acc(tr.X, tr.Y, va.X, va.Y, 5));
    }
    return (cache.ho = out);
  }
  function search() {
    if (cache.se) return cache.se;
    var rows = KS.map(function (k) { var s = cvScores(D, FOLD, KF, k); return { k: k, cv: mean(s), sd: sd(s), folds: s, train: acc(D.X, D.Y, D.X, D.Y, k) }; });
    var b = 0; rows.forEach(function (q, i) { if (q.cv > rows[b].cv + 1e-12) b = i; });
    return (cache.se = { rows: rows, best: b, test: acc(D.X, D.Y, TEST.X, TEST.Y, rows[b].k) });
  }
  function optimism() {                                   // 100 new data sets: best cross-validated accuracy against test accuracy
    if (cache.op) return cache.op;
    var out = [];
    for (var d = 0; d < 100; d++) {
      var Dd = gen(100, 1000 + d), f = stratFolds(Dd.Y, KF, 11), best = -1, bk = 0;
      KS.forEach(function (k) { var m = mean(cvScores(Dd, f, KF, k)); if (m > best + 1e-12) { best = m; bk = k; } });
      out.push({ cv: best, k: bk, test: acc(Dd.X, Dd.Y, TEST.X, TEST.Y, bk) });
    }
    return (cache.op = out);
  }
  function regions(k) {
    var key = "rg" + k; if (cache[key]) return cache[key];
    var G = 48, out = [];
    for (var a = 0; a < G; a++) for (var b = 0; b < G; b++) { var x = [-1 + (a + 0.5) * 2 / G, -1 + (b + 0.5) * 2 / G]; out.push([x[0], x[1], knnPredict(D.X, D.Y, x, k)]); }
    return (cache[key] = out);
  }

  /* ---------- more maths ---------- */
  function range(n) { var a = []; for (var i = 0; i < n; i++) a.push(i); return a; }
  function sum(a) { var s = 0; for (var i = 0; i < a.length; i++) s += a[i]; return s; }
  function argmax(a) { var b = 0; for (var i = 1; i < a.length; i++) if (a[i] > a[b]) b = i; return b; }
  function fbeta(p, r, b) { return p + r > 0 ? (1 + b * b) * p * r / (b * b * p + r) : 0; }
  function erf(x) { var s = x < 0 ? -1 : 1, t; x = Math.abs(x); if (x < 3) { var a = x, q = x; for (var n = 1; n < 80; n++) { q *= -x * x / n; a += q / (2 * n + 1); } return s * a * 2 / Math.sqrt(Math.PI); } t = 0; for (var k = 60; k > 0; k--) t = k / 2 / (x + t); return s * (1 - Math.exp(-x * x) / Math.sqrt(Math.PI) / (x + t)); }
  function Phi(x) { return (1 + erf(x / Math.SQRT2)) / 2; }
  function normal(r) { return Math.sqrt(-2 * Math.log(1 - r())) * Math.cos(2 * Math.PI * r()); }
  function wilson(a, n, z) { var d = 1 + z * z / n, m = (a + z * z / (2 * n)) / d, h = z * Math.sqrt(a * (1 - a) / n + z * z / (4 * n * n)) / d; return [m - h, m + h]; }
  function hoeffding(n, del) { return Math.sqrt(Math.log(2 / del) / (2 * n)); }
  function logloss(p, y) { return -(y ? Math.log(p) : Math.log(1 - p)); }
  // 100 days in five groups of 20; the number of rainy days in each group, and the chance that each of three forecasters names there
  var WET = [2, 6, 10, 14, 18], SAY = { honest: [0.1, 0.3, 0.5, 0.7, 0.9], bold: [0.02, 0.15, 0.5, 0.85, 0.98], shy: [0.3, 0.4, 0.5, 0.6, 0.7] };
  function forecast(k) { var b = 0, l = 0; SAY[k].forEach(function (p, i) { var h = WET[i]; b += h * (1 - p) * (1 - p) + (20 - h) * p * p; l += h * logloss(p, 1) + (20 - h) * logloss(p, 0); }); return { brier: b / 100, log: l / 100 }; }
  // three classes: rows = truth, columns = answer
  var C3 = [[45, 4, 1], [6, 22, 2], [3, 3, 4]], N3 = ["cat", "dog", "rabbit"];
  function perClass(C) {
    var K = C.length, n = 0, ok = 0, rows = range(K).map(function (k) { var r = sum(C[k]), c = sum(C.map(function (q) { return q[k]; })); n += r; ok += C[k][k]; var p = c ? C[k][k] / c : 0, q = r ? C[k][k] / r : NaN; return { n: r, calls: c, tp: C[k][k], prec: p, rec: q, f1: r ? fbeta(p, q, 1) : NaN }; }), there = rows.filter(function (q) { return q.n; });   // a class without examples has no recall and does not enter the means
    var av = function (m) { return there.length ? mean(there.map(function (q) { return q[m]; })) : NaN; };
    return { rows: rows, n: n, acc: ok / n, prec: av("prec"), rec: av("rec"), f1: av("f1"), wf1: sum(there.map(function (q) { return q.n * q.f1; })) / n };
  }
  // eight numbers to predict; the error of the last one can be changed
  var RY = [2, 4, 5, 7, 8, 10, 12, 16], RE = [0.5, -1, 1, 0, -0.5, 1, -1, 1];
  function regr(last) { var e = RE.slice(0, 7).concat([last]), m = mean(RY), se = sum(e.map(function (v) { return v * v; })), st = sum(RY.map(function (y) { return (y - m) * (y - m); })); return { e: e, mae: mean(e.map(Math.abs)), mse: se / 8, rmse: Math.sqrt(se / 8), r2: 1 - se / st, mape: mean(e.map(function (v, i) { return Math.abs(v) / RY[i]; })) }; }
  // sixty scored examples, twenty of them positive, and the bootstrap of their AUC
  function sixty() { if (cache.s60) return cache.s60; var r = LCG(21), S = [], Y = []; for (var i = 0; i < 60; i++) { var y = i < 20 ? 1 : 0; Y.push(y); S.push(Math.min(0.99, Math.max(0.01, Math.round(100 * ((y ? 0.62 : 0.42) + 0.17 * normal(r))) / 100))); } return (cache.s60 = { S: S, Y: Y }); }
  function boot(B) { if (cache.bt) return cache.bt; var d = sixty(), r = LCG(5), out = []; while (out.length < (B || 1000)) { var s = [], y = []; for (var i = 0; i < 60; i++) { var j = Math.floor(r() * 60); s.push(d.S[j]); y.push(d.Y[j]); } if (sum(y) > 0 && sum(y) < 60) out.push(aucPairs(s, y).auc); } return (cache.bt = out); }
  function quant(a, q) { var s = a.slice().sort(function (x, y) { return x - y; }), h = q * (s.length - 1), i = Math.floor(h); return s[i] + (h - i) * ((i + 1 < s.length ? s[i + 1] : s[i]) - s[i]); }
  // how many folds? 200 data sets of 40 points, k = 5 neighbours
  var KFS = [2, 5, 10, 40];
  function manyFolds() {
    if (cache.mf) return cache.mf; var r = KFS.map(function () { return []; }), t = [], T = { X: TEST.X.slice(0, 1000), Y: TEST.Y.slice(0, 1000) };
    for (var d = 0; d < 200; d++) { var Q = gen(40, 2000 + d); KFS.forEach(function (K, i) { var fo = K === 40 ? range(40) : stratFolds(Q.Y, K, 11), ok = 0; for (var j = 0; j < 40; j++) { var tr = split(Q, function (z) { return fo[z] !== fo[j]; }); ok += knnPredict(tr.X, tr.Y, Q.X[j], 5) === Q.Y[j]; } r[i].push(ok / 40); }); t.push(acc(Q.X, Q.Y, T.X, T.Y, 5)); }
    return (cache.mf = { cv: r, test: t });
  }
  // learning curve: mean of 30 data sets, 500 new points
  var LN = [10, 20, 40, 80, 160, 320];
  function learnCurve(k) { var key = "lc" + k; if (cache[key]) return cache[key]; var T = { X: TEST.X.slice(0, 500), Y: TEST.Y.slice(0, 500) }; return (cache[key] = LN.map(function (n) { var a = [], b = []; for (var d = 0; d < 30; d++) { var Q = gen(n, 3000 + d), q = Math.min(k, n - 1 + n % 2); a.push(acc(Q.X, Q.Y, Q.X, Q.Y, q)); b.push(acc(Q.X, Q.Y, T.X, T.Y, q)); } return { n: n, train: mean(a), test: mean(b) }; })); }
  // pure noise: 50 rows, p random columns, labels by coin; keep the 20 columns that go best with the labels, then nearest class mean
  function noise(seed, p) { var r = LCG(seed), X = [], Y = []; for (var i = 0; i < 50; i++) { var x = new Float64Array(p); for (var j = 0; j < p; j++) x[j] = normal(r); X.push(x); Y.push(i % 2); } return { X: X, Y: Y }; }
  function classMeans(Q, rows, cols) { var m = [new Float64Array(cols.length), new Float64Array(cols.length)], n = [0, 0]; rows.forEach(function (i) { n[Q.Y[i]]++; cols.forEach(function (c, z) { m[Q.Y[i]][z] += Q.X[i][c]; }); }); return m.map(function (v, k) { return v.map(function (q) { return q / n[k]; }); }); }
  function pickCols(Q, rows) { var all = range(Q.X[0].length), m = classMeans(Q, rows, all); return all.map(function (c) { return [Math.abs(m[1][c] - m[0][c]), c]; }).sort(function (a, b) { return b[0] - a[0] || a[1] - b[1]; }).slice(0, 20).map(function (q) { return q[1]; }); }
  function noiseCV(Q, inside) { var all = range(50), cols = inside ? null : pickCols(Q, all), ok = 0; for (var q = 0; q < 5; q++) { var tr = all.filter(function (i) { return Math.floor(i / 2) % 5 !== q; }), cs = cols || pickCols(Q, tr), m = classMeans(Q, tr, cs); all.forEach(function (i) { if (Math.floor(i / 2) % 5 !== q) return; var a = 0, b = 0; cs.forEach(function (c, z) { a += Math.pow(Q.X[i][c] - m[0][z], 2); b += Math.pow(Q.X[i][c] - m[1][z], 2); }); ok += (b < a ? 1 : 0) === Q.Y[i]; }); } return ok / 50; }
  function leak(p) { var key = "lk" + p; if (cache[key]) return cache[key]; return (cache[key] = range(10).map(function (d) { var Q = noise(500 + d, p); return [noiseCV(Q, false), noiseCV(Q, true)]; })); }
  // two settings, only one of them matters much: nine tries on a grid or nine random tries
  function hill(x, y) { return 0.7 + 0.22 * Math.exp(-Math.pow((x - 0.37) / 0.1, 2)) + 0.03 * Math.exp(-Math.pow((y - 0.6) / 0.3, 2)); }
  var GRID9 = [];[1 / 6, 0.5, 5 / 6].forEach(function (x) { [1 / 6, 0.5, 5 / 6].forEach(function (y) { GRID9.push([x, y]); }); });
  function rand9(s) { var r = LCG(900 + s); return range(9).map(function () { var x = r(); return [x, r()]; }); }
  function bestOf(P) { return Math.max.apply(null, P.map(function (p) { return hill(p[0], p[1]); })); }
  function randWins() { if (cache.rw) return cache.rw; var g = bestOf(GRID9), b = range(1000).map(function (s) { return bestOf(rand9(s)); }); return (cache.rw = { grid: g, mean: mean(b), wins: b.filter(function (v) { return v > g; }).length }); }
  // two models on the same new points: who is right alone? exact sign test (McNemar)
  function duel(ka, kb, n) { var a = 0, b = 0, c = 0, d = 0; for (var i = 0; i < n; i++) { var p = knnPredict(D.X, D.Y, TEST.X[i], ka) === TEST.Y[i], q = knnPredict(D.X, D.Y, TEST.X[i], kb) === TEST.Y[i]; if (p && q) a++; else if (p) b++; else if (q) c++; else d++; } return { both: a, onlyA: b, onlyB: c, none: d, p: signTest(b, c) }; }
  function signTest(b, c) { var n = b + c, k = Math.min(b, c), l = -n * Math.LN2, s = 0; if (!n) return 1; for (var i = 0; i <= k; i++) { s += Math.exp(l); l += Math.log((n - i) / (i + 1)); } return Math.min(1, 2 * s); }

  /* ---------- digits: softmax regression (03-07), nearest mean, nearest neighbours ---------- */
  var ND = 196;
  function newSoft(X, y, n, seed) { return { kind: "soft", X: X, y: y, n: n, W: new Float64Array(10 * (ND + 1)), ep: 0, r: LCG(seed || 1) }; }
  function probsOf(M, X, i) {
    var z = new Float64Array(10), j, k, o = i * ND, s = 0;
    if (M.kind === "soft") { for (k = 0; k < 10; k++) { var w = k * (ND + 1), a = M.W[w + ND]; for (j = 0; j < ND; j++) if (X[o + j]) a += M.W[w + j] * X[o + j] / 15; z[k] = a; } }
    else if (M.kind === "mean") { for (k = 0; k < 10; k++) { var d = 0; for (j = 0; j < ND; j++) { var q = X[o + j] / 15 - M.m[k][j]; d += q * q; } z[k] = -d; } }
    else { var bd = [], bi = []; for (var t = 0; t < M.n; t++) { var e = 0, u = t * ND, lim = bd.length === 5 ? bd[4] : Infinity; for (j = 0; j < ND && e < lim; j++) { var v = X[o + j] - M.X[u + j]; e += v * v; } if (e >= lim) continue; var p = bd.length; while (p > 0 && bd[p - 1] > e) p--; bd.splice(p, 0, e); bi.splice(p, 0, t); if (bd.length > 5) { bd.pop(); bi.pop(); } } for (j = 0; j < 5; j++) z[M.y[bi[j]]] += 0.2 + 1e-9 * (5 - j); return z; }
    var m = Math.max.apply(null, z); for (k = 0; k < 10; k++) { z[k] = Math.exp(z[k] - m); s += z[k]; } for (k = 0; k < 10; k++) z[k] /= s; return z;
  }
  function epoch(M) {                                    // one pass, mini-batches of 50, learning rate 0.3 falling with the passes
    var ix = shuffle(range(M.n), M.r), lr = (M.lr || 0.3) / (1 + 0.5 * M.ep), G = new Float64Array(M.W.length);
    for (var b = 0; b < M.n; b += 50) { G.fill(0); var e = Math.min(M.n, b + 50); for (var q = b; q < e; q++) { var i = ix[q], p = probsOf(M, M.X, i), o = i * ND; p[M.y[i]] -= 1; for (var k = 0; k < 10; k++) { var w = k * (ND + 1); for (var j = 0; j < ND; j++) if (M.X[o + j]) G[w + j] += p[k] * M.X[o + j] / 15; G[w + ND] += p[k]; } } for (q = 0; q < G.length; q++) M.W[q] -= lr * G[q] / (e - b); }
    M.ep++;
  }
  function newMean(X, y, n) { var m = range(10).map(function () { return new Float64Array(ND); }), c = new Float64Array(10); for (var i = 0; i < n; i++) { c[y[i]]++; for (var j = 0; j < ND; j++) m[y[i]][j] += X[i * ND + j] / 15; } for (var k = 0; k < 10; k++) for (j = 0; j < ND; j++) m[k][j] /= Math.max(1, c[k]); return { kind: "mean", m: m, n: n }; }
  function newNear(X, y, n) { return { kind: "near", X: X, y: y, n: n }; }
  function allProbs(M, X, a, b) { var o = []; for (var i = a; i < b; i++) o.push(probsOf(M, X, i)); return o; }
  function confK(P, y) { var C = range(10).map(function () { return range(10).map(function () { return 0; }); }); P.forEach(function (p, i) { C[y[i]][argmax(p)]++; }); return C; }
  function aucFast(S, Y) { var o = range(S.length).sort(function (a, b) { return S[a] - S[b]; }), r = 0, np = 0, i = 0; while (i < o.length) { var j = i; while (j + 1 < o.length && S[o[j + 1]] === S[o[i]]) j++; for (var k = i; k <= j; k++) if (Y[o[k]]) { r += (i + j) / 2 + 1; np++; } i = j + 1; } return (r - np * (np + 1) / 2) / (np * (S.length - np)); }
  function coverage(P, y, t) { var n = 0, ok = 0; P.forEach(function (p, i) { var a = argmax(p); if (p[a] >= t) { n++; ok += a === y[i]; } }); return { n: n, acc: n ? ok / n : NaN, cov: n / P.length }; }
  function changeImg(X, i, how) {                        // the test images as a new scanner might deliver them
    var o = new Uint8Array(ND), r = LCG(7000 + i), a, b; for (a = 0; a < 14; a++) for (b = 0; b < 14; b++) { var g = function (u, v) { return u >= 0 && u < 14 && v >= 0 && v < 14 ? X[i * ND + u * 14 + v] : 0; }, v = g(a, b);
      if (how === "shift1") v = g(a, b - 1); else if (how === "shift2") v = g(a, b - 2); else if (how === "bold") v = Math.max(v, g(a - 1, b), g(a, b - 1), g(a - 1, b - 1)); else if (how === "pale") v = Math.round(0.4 * v); else if (how === "noise") v = Math.max(0, Math.min(15, Math.round(v + 5 * normal(r)))); else if (how === "negative") v = 15 - v; o[a * 14 + b] = v; } return o;
  }
  function changed(X, n, how) { var o = new Uint8Array(n * ND); for (var i = 0; i < n; i++) o.set(changeImg(X, i, how), i * ND); return o; }
  // label shift with two classes: found = recall * p + fpr * (1 - p), solved for the true share p
  function trueShare(found, tpr, fpr) { return (found - fpr) / (tpr - fpr); }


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
  function eq(v, k) { var d = k == null ? 3 : k; return (isFinite(v) && Math.abs(v - +v.toFixed(d)) > 1e-9 ? "\\approx " : "= ") + f(v, d); }   // "=" only if nothing is rounded away
  function f(v, k) { if (!isFinite(v)) return isNaN(v) ? "–" : v < 0 ? "−∞" : "∞"; var s = v.toFixed(k == null ? 3 : k); if (s.indexOf(".") >= 0) s = s.replace(/0+$/, "").replace(/\.$/, ""); return s === "-0" ? "0" : s; }
  function pc(v, k) { return isNaN(v) ? "–" : f(100 * v, k == null ? 1 : k) + "%"; }
  function sg(v, k) { return (v > 0 ? "+" : "") + f(v, k == null ? 3 : k); }
  var INK = "#1f2933", MUTED = "#7b8794", RED = "#c0392b", BLUE = "#1d4ed8", GREEN = "#16a34a", AMBER = "#d97706", PURPLE = "#7c3aed", GREY = "#9aa5b1";

  /* ---------- layout ---------- */
  var SETS = { ten: "Ten examples", good: "Good model", weak: "Weak model", random: "Guessing", perfect: "Perfect ranking", rare: "Rare positives", empty: "Empty: add your own" };
  function opts(L, d) { return L.map(function (q) { q = q.length && typeof q !== "string" ? q : [q, q]; return '<option value="' + q[0] + '"' + (String(q[0]) === String(d) ? " selected" : "") + ">" + q[1] + "</option>"; }).join(""); }
  function pairs(o) { return Object.keys(o).map(function (k) { return [k, o[k]]; }); }
  var KINDS = { soft: "softmax regression (03-07)", mean: "nearest mean image", near: "5 nearest neighbours (03-08)" }, HOW = { none: "as in training", shift1: "1 pixel to the right", shift2: "2 pixels to the right", bold: "thicker pen", pale: "paler ink", noise: "noisy scanner", negative: "black and white swapped" };
  app.innerHTML =
    '<div id="sv-steps"><div id="sv-bar"></div><div class="sv-main"><div class="sv-plotbox"><svg id="sv-plot" viewBox="0 0 440 400" role="img" aria-label="Picture of this step"></svg><div class="st-legend" id="sv-legend"></div>' +
    '<div id="sv-ctl"></div><div class="sv-out" id="sv-out" aria-live="polite"></div></div>' +
    '<div class="sv-exp"><div id="sv-card"></div></div></div></div>' +
    '<div class="st-sec" id="sv-lab1"><h2>Be the threshold</h2><p>Tap the score line to add an example of the chosen class. Tap an example to remove it, drag it to change its score. Move the threshold, or tap a corner of one of the two curves to jump to that threshold.</p><div class="st-cols"><div>' +
    '<svg id="sv-play" viewBox="0 0 440 455" role="img" aria-label="Your scored examples, the ROC curve and the precision-recall curve"></svg></div><div>' +
    '<div class="s2d-row"><label>Examples <select id="sv-data">' + opts(pairs(SETS), "ten") + '</select></label> <button type="button" id="sv-again">Reset</button></div>' +
    '<div class="s2d-row">Add: <button type="button" data-cls="1" class="on">positive</button> <button type="button" data-cls="0">negative</button></div>' +
    '<div class="s2d-row"><label>Threshold <input type="range" id="sv-t" min="0" max="1" step="0.01" value="0.5"> <b id="sv-tv"></b></label></div>' +
    '<div class="s2d-row"><label>A miss costs <select id="sv-cm">' + opts([1, 2, 5, 20], 1) + '</select></label> <label>A false alarm costs <select id="sv-ca">' + opts([1, 2, 5, 20], 1) + '</select></label></div>' +
    '<div class="s2d-row"><button type="button" id="sv-best">Cheapest threshold here</button> <button type="button" id="sv-x10">Every negative ten times</button></div>' +
    '<div class="s2d-stats" id="sv-stat" aria-live="polite"></div></div></div></div>' +
    '<div class="st-sec" id="sv-lab2"><h2>Examine a digit reader</h2><p>Press <b>Train and test</b>. Your browser trains a model on MNIST digits and examines it on 1,000 images it has never seen. Tap a cell of the table to see the images in it. Then change the scanner, or let the model say “I do not know”.</p><div class="st-cols"><div>' +
    '<div class="s2d-row"><label>model <select id="sv-dk">' + opts(pairs(KINDS), "soft") + '</select></label></div><div class="s2d-row"><label>images <select id="sv-dn">' + opts([100, 500, 2000, 4000], 4000) + '</select></label> <label>passes <select id="sv-de">' + opts([1, 5, 20, 60], 20) + '</select></label></div>' +
    '<div class="s2d-row"><button type="button" id="sv-learn">▶ Train and test</button> <button type="button" id="sv-forget">Forget all</button></div>' +
    '<div class="s2d-row"><label>new images arrive <select id="sv-dh">' + opts(pairs(HOW), "none") + '</select></label></div>' +
    '<div class="s2d-row"><label>answer only if at least <select id="sv-ds">' + opts([[0, "0%"], [0.5, "50%"], [0.6, "60%"], [0.8, "80%"], [0.9, "90%"], [0.99, "99%"]], 0) + '</select> sure</label></div>' +
    '<div class="s2d-stats" id="sv-dstat" aria-live="polite">Loading the images …</div><svg id="sv-dgrid" viewBox="0 0 440 420" class="sv-small sv-wide" role="img" aria-label="Table of true digits and answers"></svg></div><div>' +
    '<div class="sv-out" id="sv-dcell" aria-live="polite"></div><svg id="sv-dimg" viewBox="0 0 440 150" class="sv-small sv-wide" role="img" aria-label="Images of the chosen cell"></svg>' +
    '<p style="margin:10px 0 6px"><b>Your own test image</b></p><canvas id="sv-draw" width="224" height="224" class="sv-draw" aria-label="Draw a digit here"></canvas>' +
    '<div class="s2d-row" style="margin-top:8px"><button type="button" id="sv-clear">Clear</button></div><div class="sv-out" id="sv-dout" aria-live="polite"></div><svg id="sv-dbar" viewBox="0 0 440 236" class="sv-small sv-wide" role="img" aria-label="Probabilities for your digit"></svg></div></div><div id="sv-dtab"></div></div>';
  var $ = function (s) { return app.querySelector(s); }, svg = $("#sv-plot"), SVGNS = "http://www.w3.org/2000/svg", H0 = U.readHash();
  if (H0.lab) app.insertBefore($("#sv-lab" + (H0.lab === "2" ? 2 : 1)), $("#sv-steps"));
  function el(t, at, par) { var e = document.createElementNS(SVGNS, t); for (var k in at) e.setAttribute(k, at[k]); (par || svg).appendChild(e); return e; }
  function txt(x, y, s, at, par) { var e = el("text", Object.assign({ x: x, y: y, "font-size": 12.5, fill: INK, "class": "sv-lab" }, at || {}), par); e.textContent = s; return e; }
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

  function arrow(par, x0, y0, x1, y1, col, w) { var a = Math.atan2(y1 - y0, x1 - x0), h = 9; el("line", { x1: x0, y1: y0, x2: x1 - 5 * Math.cos(a), y2: y1 - 5 * Math.sin(a), stroke: col, "stroke-width": w || 3 }, par); el("polygon", { points: [[x1, y1], [x1 - h * Math.cos(a - 0.45), y1 - h * Math.sin(a - 0.45)], [x1 - h * Math.cos(a + 0.45), y1 - h * Math.sin(a + 0.45)]].map(function (p) { return p[0].toFixed(1) + "," + p[1].toFixed(1); }).join(" "), fill: col }, par); }

  function height(h) { svg.setAttribute("viewBox", "0 0 440 " + h); }
  function pl(par, R, y, h) { var a = [], b = [], st = R[1] - R[0] > 6 ? 2 : 1, g; for (g = Math.ceil(R[0]); g <= R[1]; g += st) a.push([g, String(g).replace("-", "−")]); for (g = Math.ceil(R[2]); g <= R[3]; g += st) b.push([g, String(g).replace("-", "−")]); var A = box(par, 34, y, 396, h, R[0], R[1], R[2], R[3], a, b, "", ""); A.R = R; A.l = 34; A.r = 430; A.t = y; A.b = y + h; return A; }
  function axl(par, A) { txt(A.r - 18, A.b - 7, "x₁", { "font-size": 13, "font-weight": 700 }, par); txt(A.l + 6, A.t + 16, "x₂", { "font-size": 13, "font-weight": 700 }, par); }
  function qline(par, A, fe, t, col, w, B, dash) { B = B || A.R; var at = fe === 0 ? { x1: A.X(t), x2: A.X(t), y1: A.Y(B[2]), y2: A.Y(B[3]) } : { x1: A.X(B[0]), x2: A.X(B[1]), y1: A.Y(t), y2: A.Y(t) }; el("line", Object.assign(at, { stroke: col, "stroke-width": w, "stroke-dasharray": dash || "none" }), par); }
  function sym(par, X, Y, c, r, op) { var o = op == null ? 1 : op; if (c > 0) return el("circle", { cx: X, cy: Y, r: r, fill: BLUE, stroke: "#fff", "stroke-width": 1.2, opacity: o }, par); return el("rect", { x: X - r * 0.89, y: Y - r * 0.89, width: r * 1.78, height: r * 1.78, fill: RED, stroke: "#fff", "stroke-width": 1.2, opacity: o }, par); }
  /* ---------- drawing helpers ---------- */
  function m2(v, k) { return f(v, k).replace("-", "−"); }
  function V(L) { return L.map(function (v) { return [v, String(v).replace("-", "−")]; }); }
  function dot(X, Y, col, r, par, op) { return el("circle", { cx: X, cy: Y, r: r || 5, fill: col, stroke: "#fff", "stroke-width": 1.2, opacity: op == null ? 1 : op }, par); }
  function rect(x, y, w, h, fill, at, par) { return el("rect", Object.assign({ x: x, y: y, width: Math.max(0, w), height: Math.max(0, h), fill: fill }, at || {}), par); }
  function part(k, n) { return Math.max(0, Math.min(1, rev * n - k)); }                  // the k-th of n pieces of an animation
  function shown(n) { return Math.round(rev * n); }
  function mark(x, y, c, r, at, par) { return c ? el("circle", Object.assign({ cx: x, cy: y, r: r, fill: BLUE, stroke: "#fff", "stroke-width": 1 }, at || {}), par) : el("rect", Object.assign({ x: x - r * 0.9, y: y - r * 0.9, width: r * 1.8, height: r * 1.8, fill: RED, stroke: "#fff", "stroke-width": 1 }, at || {}), par); }
  function strip(t, y, par) {                            // the ten examples on the score line, with the threshold
    var X = function (v) { return 22 + 396 * v; }; rect(X(t), y - 48, X(1) - X(t) + 8, 96, "#fff3e0", null, par); line([[22, y], [418, y]], MUTED, 1.4, null, par);
    [0, 0.25, 0.5, 0.75, 1].forEach(function (v) { line([[X(v), y - 4], [X(v), y + 4]], MUTED, 1, null, par); mid(X(v), y + 63, f(v), { fill: MUTED, "font-size": 11.5 }, par); });
    S10.forEach(function (s, i) { var c = Y10[i], ok = (s >= t) === !!c, q = y + (c ? -15 : 15); mark(X(s), q, c, 8, ok ? {} : { stroke: AMBER, "stroke-width": 3.5 }, par); mid(X(s), c ? q - 14 : q + 25, IDS[i], { "font-weight": 700 }, par); });
    line([[X(t), y - 52], [X(t), y + 50]], AMBER, 2.6, "6 3", par); mid(Math.max(30, Math.min(410, X(t))), y - 57, "t = " + f(t, 2), { fill: AMBER, "font-weight": 700 }, par);
  }
  function cells(c, x, y, w, h, par) {
    [["TP", c.tp, "#dbeafe", "found"], ["FN", c.fn, "#fde2e1", "missed"], ["FP", c.fp, "#fde2e1", "false alarm"], ["TN", c.tn, "#dbeafe", "left alone"]].forEach(function (q, k) { var a = x + (k % 2) * w, b = y + Math.floor(k / 2) * h; rect(a, b, w, h, q[2], { stroke: "#fff", "stroke-width": 3 }, par); mid(a + w / 2, b + h / 2 + 2, q[0] + " " + q[1], { "font-size": 17, "font-weight": 700 }, par); mid(a + w / 2, b + h / 2 + 18, q[3], { "font-size": 11.5, fill: MUTED }, par); });
    mid(x + w / 2, y - 7, "answer +", { "font-size": 12 }, par); mid(x + 1.5 * w, y - 7, "answer −", { "font-size": 12 }, par); txt(x - 7, y + h / 2 + 4, "truth +", { "text-anchor": "end", fill: BLUE, "font-size": 12 }, par); txt(x - 7, y + 1.5 * h + 4, "truth −", { "text-anchor": "end", fill: RED, "font-size": 12 }, par);
  }
  function hbar(x, y, w, v, name, col, val, par) { txt(x, y - 4, name, { "font-size": 12 }, par); rect(x, y, w, 11, "#eef0f2", null, par); rect(x, y, w * Math.max(0, Math.min(1, isFinite(v) ? v : 0)), 11, col, null, par); txt(x + w, y - 4, val == null ? f(v) : val, { "text-anchor": "end", "font-weight": 700, "font-size": 12 }, par); }
  var T01 = [0, 0.5, 1];
  function rocBox(x, y, w, h, par) { var a = box(par || svg, x, y, w, h, 0, 1, 0, 1, T01, T01, "false positive rate", "true positive rate"); line([[a.X(0), a.Y(0)], [a.X(1), a.Y(1)]], GREY, 1.4, "4 4", par); return a; }
  function rocLine(a, P, col, w, par) { line(P.map(function (p) { return [a.X(p.fpr), a.Y(p.tpr)]; }), col, w, null, par); }
  function prBox(x, y, w, h, base, par) { var a = box(par || svg, x, y, w, h, 0, 1, 0, 1, T01, T01, "recall", "precision"); line([[a.X(0), a.Y(base)], [a.X(1), a.Y(base)]], GREY, 1.4, "4 4", par); return a; }
  function prLine(a, P, n, par) { var L = [], r = 0; P.slice(1, n == null ? P.length : n + 1).forEach(function (p) { if (p.rec > r) rect(a.X(r), a.Y(p.prec), a.X(p.rec) - a.X(r), a.Y(0) - a.Y(p.prec), "#ede9fe", null, par); L.push([a.X(r), a.Y(p.prec)], [a.X(p.rec), a.Y(p.prec)]); r = p.rec; }); if (L.length) line(L, PURPLE, 2.6, null, par); P.slice(1, n == null ? P.length : n + 1).forEach(function (p) { dot(a.X(p.rec), a.Y(p.prec), PURPLE, 3.6, par); }); }
  function plane(x, y, s, opt) {                         // the 100 points, folds, regions
    var a = box(svg, x, y, s, s, -1, 1, -1, 1, [-1, 0, 1], [-1, 0, 1], "", ""), c = s / 48, L = [];
    if (opt.k) regions(opt.k).forEach(function (q) { rect(a.X(q[0]) - c / 2, a.Y(q[1]) - c / 2, c + 0.4, c + 0.4, q[2] ? "#dbeafe" : "#fde2e1"); });
    for (var v = -1; v <= 1.001; v += 0.04) L.push([a.X(v), a.Y(0.5 * Math.sin(3 * v))]); line(L, INK, 1.4, "5 4");
    D.X.forEach(function (p, i) { var on = !opt.out || opt.out(i); mark(a.X(p[0]), a.Y(p[1]), D.Y[i], 4.4, opt.folds ? { stroke: FC[opt.folds[i]], "stroke-width": 2.4, opacity: on ? 1 : 0.28 } : { opacity: on ? 1 : 0.28 }); }); return a;
  }
  var FC = ["#0f766e", "#d97706", "#16a34a", "#7c3aed", "#db2777"];
  function hist(a, L, w, col) { var b = {}, n = Math.max(1, L.length); L.forEach(function (v) { var k = Math.round(v / w); b[k] = (b[k] || 0) + 1; }); for (var k in b) rect(a.X((+k - 0.45) * w), a.Y(b[k]), a.X(0.9 * w) - a.X(0), a.Y(0) - a.Y(b[k]), col); return n; }
  function digit(X, i, x, y, s, par, col) { var v = Array.prototype.slice.call(X, i * ND, (i + 1) * ND).map(function (q) { return q / 15; }); gridImg(par || svg, v, x, y, s, grey); if (col) rect(x, y, 14 * s, 14 * s, "none", { stroke: col, "stroke-width": 2.5 }, par); }
  function grid10(C, x, y, s, sel, par, tap) {           // ten by ten: truth in rows, answers in columns
    var i, j; for (i = 0; i < 10; i++) { mid(x + (i + 0.5) * s, y - 5, i, { "font-size": 12, "font-weight": 700 }, par); txt(x - 6, y + (i + 0.5) * s + 4, i, { "text-anchor": "end", "font-size": 12, "font-weight": 700 }, par); }
    for (i = 0; i < 10; i++) for (j = 0; j < 10; j++) { var v = C[i][j], q = i === j ? Math.min(1, v / 130) : Math.min(1, v / 12), col = !v ? "#fff" : i === j ? "rgb(" + Math.round(235 - 120 * q) + "," + Math.round(243 - 90 * q) + ",255)" : "rgb(255," + Math.round(235 - 120 * q) + "," + Math.round(230 - 130 * q) + ")", r = rect(x + j * s, y + i * s, s, s, col, Object.assign({ stroke: "#e4e7eb" }, tap ? { "data-c": i + "," + j, style: "cursor:pointer" } : {}), par); if (v) mid(x + (j + 0.5) * s, y + (i + 0.5) * s + 4, v, { "font-size": 12, "class": "", "pointer-events": "none" }, par); if (sel && (sel[0] === i && (sel[1] == null || sel[1] === j))) rect(x + j * s + 1, y + i * s + 1, s - 2, s - 2, "none", { stroke: PURPLE, "stroke-width": 2, "pointer-events": "none" }, par); }
    txt(x, y - 21, "answer of the model →", { fill: MUTED, "font-size": 12 }, par); var e = mid(0, 0, "truth →", { fill: MUTED, "font-size": 12 }, par); e.setAttribute("transform", "translate(" + (x - 24) + "," + (y + 5 * s) + ") rotate(90)");
  }

  /* ---------- digits ---------- */
  var DIG = null, digErr = false, MD = null;
  function need() { if (DIG) { model(); return true; } height(120); mid(220, 60, digErr ? "The images could not be loaded." : "Loading the images …", { fill: MUTED }); return false; }
  function model() { if (MD) return MD; var M = newSoft(DIG.V, DIG.y, 4000, 1); M.lr = 1; for (var e = 0; e < 20; e++) epoch(M); MD = { M: M, P: allProbs(M, DIG.U, 0, 1000) }; MD.C = confK(MD.P, DIG.t); MD.s = perClass(MD.C); MD.ch = {}; return MD; }
  function moved(how) { model(); if (!MD.ch[how]) { var X = how === "none" ? DIG.U : changed(DIG.U, 1000, how), P = how === "none" ? MD.P : allProbs(MD.M, X, 0, 1000); MD.ch[how] = { X: X, P: P, s: perClass(confK(P, DIG.t)) }; } return MD.ch[how]; }
  function rocOf(k) { model(); var key = "roc" + k; if (!MD[key]) { var S = MD.P.map(function (p) { return p[k]; }), Y = Array.prototype.map.call(DIG.t, function (v) { return v === k ? 1 : 0; }); MD[key] = { pts: roc(S, Y), auc: aucFast(S, Y) }; } return MD[key]; }

  /* ---------- the pictures of the steps ---------- */
  var DR = {
    cells: function (s) { height(340); strip(s.t, 78); cells(confusion(S10, Y10, s.t), 120, 190, 140, 62); },
    bars: function (s) { height(372); strip(s.t, 78); var c = confusion(S10, Y10, s.t), m = metrics(c); cells(c, 70, 184, 88, 50); [["accuracy", m.acc, INK], ["recall", m.rec, BLUE], ["precision", m.prec, PURPLE], ["false positive rate", m.fpr, RED], ["F1", m.f1, GREEN]].forEach(function (q, i) { hbar(276, 186 + 38 * i, 146, q[1], q[0], q[2]); }); },
    fb: function (s) {
      height(380); var a = box(svg, 44, 24, 310, 310, 0, 1, 0, 1, T01, T01, "recall", "precision"), G = 40, i, j; for (i = 0; i < G; i++) for (j = 0; j < G; j++) { var v = fbeta((j + 0.5) / G, (i + 0.5) / G, s.b); rect(a.X(i / G), a.Y((j + 1) / G), 310 / G + 0.4, 310 / G + 0.4, "rgb(" + Math.round(255 - 95 * v) + "," + Math.round(255 - 35 * v) + "," + Math.round(255 - 85 * v) + ")"); }
      [0.2, 0.4, 0.6, 0.8].forEach(function (F) { var L = [], b2 = s.b * s.b; for (var r = 0.01; r <= 1.0001; r += 0.01) { var d = (1 + b2) * r - F * b2, p = F * r / d; if (d > 0 && p <= 1) L.push([a.X(r), a.Y(p)]); } if (L.length > 1) { line(L, GREEN, 1.4); txt(L[L.length - 1][0] - 24, L[L.length - 1][1] - 5, f(F, 1), { fill: GREEN, "font-size": 11.5 }); } });
      roc(S10, Y10).slice(1).forEach(function (p) { dot(a.X(p.rec), a.Y(p.prec), PURPLE, 4, null, 0.55); }); var m = metrics(confusion(S10, Y10, s.t)); dot(a.X(m.rec), a.Y(m.prec), AMBER, 8); txt(362, 60, "F = " + f(fbeta(m.prec, m.rec, s.b), 3), { "font-weight": 700, "font-size": 14 }); txt(362, 80, "at t = " + f(s.t, 2), { fill: MUTED });
    },
    thr: function (s) {
      height(410); strip(s.t, 78); var a = box(svg, 44, 180, 386, 180, 0, 1, 0, 1, [0, 0.25, 0.5, 0.75, 1], T01, "threshold t", ""); [["acc", INK], ["prec", PURPLE], ["rec", BLUE], ["fpr", RED]].forEach(function (q) { var L = [], last = 1.0001 * rev; for (var t = 0; t <= last; t += 0.0025) { var v = metrics(confusion(S10, Y10, t))[q[0]]; if (isFinite(v)) L.push([a.X(Math.min(1, t)), a.Y(v)]); } if (L.length) line(L, q[1], 2.4); }); line([[a.X(s.t), 180], [a.X(s.t), 360]], AMBER, 2.4, "6 3");
    },
    cost: function (s) {
      height(410); strip(s.t, 78); var K = function (t) { var c = confusion(S10, Y10, t); return s.m * c.fn + s.a * c.fp; }, top = Math.max(K(0), K(1)), a = box(svg, 44, 180, 386, 180, 0, 1, 0, top * 1.08, [0, 0.25, 0.5, 0.75, 1], [0, top / 2, top], "threshold t", "cost of all mistakes"), L = [], mn = Infinity, t; for (t = 0; t <= 1.0001; t += 0.0025) { mn = Math.min(mn, K(t)); L.push([a.X(Math.min(1, t)), a.Y(K(t))]); }
      for (t = 0; t <= 1; t += 0.0025) if (K(t) === mn) rect(a.X(t), 180, a.X(0.0025) - a.X(0) + 0.3, 180, "#dcfce7"); line(L, RED, 2.8); line([[a.X(s.t), 180], [a.X(s.t), 360]], AMBER, 2.4, "6 3"); dot(a.X(s.t), a.Y(K(s.t)), AMBER, 7);
    },
    roc: function (s) {
      height(410); var P = roc(S10, Y10), n = s.t == null ? 10 : S10.filter(function (v) { return v >= s.t; }).length, k = Math.min(n, shown(n)), a = rocBox(48, 24, 320, 320); rocLine(a, P, "#dbe4f5", 2); rocLine(a, P.slice(0, k + 1), BLUE, 3.4); P.slice(0, k + 1).forEach(function (p, i) { dot(a.X(p.fpr), a.Y(p.tpr), BLUE, 4.4); if (i) { var up = Y10[i - 1]; txt(a.X(p.fpr) + (up ? 7 : -8), a.Y(p.tpr) + (up ? 20 : 17), IDS[i - 1], { "font-weight": 700, fill: up ? BLUE : RED }); } }); dot(a.X(P[k].fpr), a.Y(P[k].tpr), AMBER, 8);
      IDS.forEach(function (c, i) { mark(394, 36 + 31 * i, Y10[i], 7, { opacity: i < k ? 1 : 0.3 }); txt(408, 41 + 31 * i, c, { "font-weight": 700, fill: i < k ? INK : GREY }); }); txt(48, 400, "passed: " + k + " of 10", { fill: MUTED });
    },
    pairs: function () {
      height(290); var pos = [0, 1, 3, 6], neg = [2, 4, 5, 7, 8, 9], k = 0, n = shown(24), won = 0; mid(258, 18, "negatives", { fill: RED, "font-weight": 700 }); txt(8, 44, "positives", { fill: BLUE, "font-weight": 700 }); neg.forEach(function (j, b) { mid(130 + 50 * b, 42, IDS[j] + " " + f(S10[j], 2), { "font-size": 11.5 }); });
      pos.forEach(function (i, r) { var w = 0; txt(96, 78 + 50 * r, IDS[i] + " " + f(S10[i], 2), { "text-anchor": "end" }); neg.forEach(function (j, b) { var ok = S10[i] > S10[j], on = k++ < n; if (on && ok) { won++; w++; } rect(107 + 50 * b, 51 + 50 * r, 46, 44, on ? ok ? "#dcfce7" : "#fde2e1" : "#f5f7fa", { rx: 6, stroke: on ? ok ? GREEN : RED : "#e4e7eb" }); if (on) mid(130 + 50 * b, 79 + 50 * r, ok ? "✓" : "✗", { "font-size": 17, fill: ok ? GREEN : RED }); }); txt(410, 78 + 50 * r, w, { "font-weight": 700 }); });
      mid(220, 278, won + " of " + n + " pairs in the right order", { "font-weight": 700, "font-size": 14 });
    },
    pr: function () { height(392); var P = roc(S10, Y10), n = shown(10), a = prBox(48, 24, 310, 310, 0.4); prLine(a, P, n); P.slice(1, n + 1).forEach(function (p, i) { if (Y10[i]) txt(a.X(p.rec) - 14, a.Y(p.prec) - 8, IDS[i], { "font-weight": 700, fill: BLUE }); }); IDS.forEach(function (c, i) { mark(394, 36 + 31 * i, Y10[i], 7, { opacity: i < n ? 1 : 0.3 }); txt(408, 41 + 31 * i, c, { "font-weight": 700, fill: i < n ? INK : GREY }); }); },
    rare: function (s) {
      height(372); var Q = s.x ? times10(S10, Y10) : { S: S10, Y: Y10 }, P = roc(Q.S, Q.Y), c = confusion(Q.S, Q.Y, 0.5), m = metrics(c), a = rocBox(36, 24, 176, 176); el("path", { d: pathOf(P.map(function (p) { return [a.X(p.fpr), a.Y(p.tpr)]; })) + "L" + a.X(1) + "," + a.Y(0) + "Z", fill: "#dbeafe", opacity: 0.6 }); rocLine(a, P, BLUE, 2.8); dot(a.X(m.fpr), a.Y(m.rec), AMBER, 7); var b = prBox(252, 24, 176, 176, 4 / Q.Y.length); prLine(b, P); dot(b.X(m.rec), b.Y(m.prec), AMBER, 7);
      txt(8, 256, "all positive answers at t = 0.5:", { "font-weight": 700 }); for (var i = 0; i < c.tp + c.fp; i++) mark(18 + 22 * (i % 19), 278 + 24 * Math.floor(i / 19), i < c.tp ? 1 : 0, 7.5); txt(8, 336, "AUC " + f(aucTrap(P), 4) + "      AP " + f(ap(P), 4), { "font-weight": 700, "font-size": 14 }); txt(8, 358, "precision " + c.tp + "/" + (c.tp + c.fp) + " = " + f(m.prec, 3), { "font-size": 14 });
    },
    bells: function (s) {
      height(398); var a = box(svg, 14, 20, 412, 130, -3.4, 6.4, 0, 0.46, V([-2, 0, 2, 4, 6]), [], "score", ""), G = function (x, m) { return Math.exp(-(x - m) * (x - m) / 2) / Math.sqrt(2 * Math.PI); }, area = function (m, x0, col, op) { var L = [[a.X(x0), a.Y(0)]]; for (var x = x0; x <= 6.41; x += 0.05) L.push([a.X(x), a.Y(G(x, m))]); L.push([a.X(6.4), a.Y(0)]); el("path", { d: pathOf(L) + "Z", fill: col, opacity: op }); };
      area(0, s.t, RED, 0.35); area(s.gap, s.t, BLUE, 0.35); [[0, RED], [s.gap, BLUE]].forEach(function (q) { var L = []; for (var x = -3.4; x <= 6.41; x += 0.05) L.push([a.X(x), a.Y(G(x, q[0]))]); line(L, q[1], 2.6); }); line([[a.X(s.t), 20], [a.X(s.t), 150]], AMBER, 2.6, "6 3");
      var b = rocBox(60, 212, 150, 150), L = []; for (var t = 8; t >= -5; t -= 0.05) L.push([b.X(1 - Phi(t)), b.Y(1 - Phi(t - s.gap))]); L.push([b.X(1), b.Y(1)]); line(L, BLUE, 3); dot(b.X(1 - Phi(s.t)), b.Y(1 - Phi(s.t - s.gap)), AMBER, 7); hbar(256, 230, 166, 1 - Phi(s.t - s.gap), "true positive rate", BLUE); hbar(256, 274, 166, 1 - Phi(s.t), "false positive rate", RED); hbar(256, 318, 166, Phi(s.gap / Math.SQRT2), "AUC", PURPLE);
    },
    loss: function (s) { height(330); var a = box(svg, 40, 24, 390, 250, 0, 1, 0, 4, [0, 0.25, 0.5, 0.75, 1], [0, 1, 2, 3, 4], "probability given to “positive”", "price of one answer"), q = function (fn, col) { var L = []; for (var p = 0.002; p <= 0.9981; p += 0.002) { var v = fn(p); if (v <= 4) L.push([a.X(p), a.Y(v)]); } line(L, col, 2.8); }; q(function (p) { return logloss(p, s.y); }, RED); q(function (p) { return (p - s.y) * (p - s.y); }, BLUE); dot(a.X(s.p), a.Y(Math.min(4, logloss(s.p, s.y))), RED, 7); dot(a.X(s.p), a.Y((s.p - s.y) * (s.p - s.y)), BLUE, 7); line([[a.X(s.p), 24], [a.X(s.p), 274]], AMBER, 2, "6 3"); },
    rain: function (s) { height(392); var a = box(svg, 48, 24, 230, 230, 0, 1, 0, 1, T01, T01, "chance that was named", "share of rainy days"); line([[a.X(0), a.Y(0)], [a.X(1), a.Y(1)]], GREY, 1.6, "4 4"); var P = SAY[s.k].map(function (p, i) { return [a.X(p), a.Y(WET[i] / 20)]; }); line(P, PURPLE, 2.6); P.forEach(function (p) { dot(p[0], p[1], PURPLE, 6); }); SAY[s.k].forEach(function (p, i) { txt(300, 44 + 46 * i, "“" + f(100 * p) + "%”", { "font-weight": 700 }); for (var j = 0; j < 20; j++) rect(346 + 8.2 * (j % 10), 32 + 46 * i + 12 * Math.floor(j / 10), 6.6, 10, j < WET[i] ? BLUE : "#e4e7eb"); }); txt(300, 282, "blue: a rainy day", { fill: MUTED, "font-size": 12 }); ["honest", "bold", "shy"].forEach(function (k, i) { var v = forecast(k); hbar(48, 316 + 26 * i, 230, v.brier / 0.25, k + ": Brier score", k === s.k ? PURPLE : "#c4b5fd", f(v.brier, 4)); }); },
    three: function (s) {
      height(350); var r = perClass(C3), k = s.k, i, j; mid(172, 18, "answer of the model", { fill: MUTED }); N3.forEach(function (n, q) { mid(100 + 72 * q, 36, n, { "font-weight": 700 }); txt(56, 70 + 50 * q, n, { "text-anchor": "end", "font-weight": 700 }); });
      for (i = 0; i < 3; i++) for (j = 0; j < 3; j++) { rect(64 + 72 * j, 42 + 50 * i, 72, 50, i === j ? "#dbeafe" : "#fde2e1", { stroke: "#fff", "stroke-width": 3 }); mid(100 + 72 * j, 73 + 50 * i, C3[i][j], { "font-size": 17, "font-weight": 700 }); } if (k >= 0) { rect(64, 42 + 50 * k, 216, 50, "none", { stroke: BLUE, "stroke-width": 3 }); rect(64 + 72 * k, 42, 72, 150, "none", { stroke: PURPLE, "stroke-width": 3 }); }
      txt(296, 60, "row: recall", { fill: BLUE, "font-weight": 700 }); txt(296, 82, "column: precision", { fill: PURPLE, "font-weight": 700 }); N3.forEach(function (n, q) { var y = 232 + 40 * q, o = k < 0 || k === q ? 1 : 0.35; txt(8, y + 5, n, { "font-weight": 700, opacity: o }); [["recall", r.rows[q].rec, BLUE], ["precision", r.rows[q].prec, PURPLE], ["F1", r.rows[q].f1, GREEN]].forEach(function (m, z) { hbar(66 + 124 * z, y, 112, m[1], m[0], m[2]); }); });
    },
    regr: function (s) { height(368); var R = regr(s.e), a = box(svg, 34, 24, 396, 190, 0.4, 8.6, 0, 25, range(8).map(function (i) { return i + 1; }), [0, 10, 20], "example", "true value and prediction"); RY.forEach(function (y, i) { line([[a.X(i + 1), a.Y(y)], [a.X(i + 1), a.Y(y + R.e[i])]], RED, 3); dot(a.X(i + 1), a.Y(y), BLUE, 6); dot(a.X(i + 1), a.Y(y + R.e[i]), AMBER, 5); }); hbar(34, 280, 180, R.mae / 3, "MAE", GREEN, f(R.mae)); hbar(240, 280, 190, R.rmse / 3, "RMSE", RED, f(R.rmse)); hbar(34, 330, 180, R.r2, "R²", BLUE); hbar(240, 330, 190, R.mape, "MAPE", PURPLE, pc(R.mape)); },
    hold: function (s) { height(520); var r = LCG(9), te = {}, ix; for (var i = 0; i <= s.i; i++) { ix = shuffle(range(100), r); } ix.slice(0, 20).forEach(function (j) { te[j] = 1; }); plane(90, 12, 250, { out: function (j) { return te[j]; } }); var n = Math.max(1, shown(200)), H = holdout().slice(0, n), a = box(svg, 44, 318, 386, 150, 0.62, 1.03, 0, 60, [0.7, 0.8, 0.9, 1], [0, 30, 60], "accuracy on the 20 held-out points", n + " different splits"); hist(a, H, 0.05, BLUE); line([[a.X(holdout()[s.i]), 318], [a.X(holdout()[s.i]), 468]], AMBER, 2.6, "6 3"); },
    ci: function (s) {
      height(330); var a = box(svg, 76, 24, 354, 130, 0.6, 1.05, 0, 3, [0.6, 0.7, 0.8, 0.9, 1], [], "accuracy", s.n + " test examples, 90% right"), h = 1.96 * Math.sqrt(0.09 / s.n), w = wilson(0.9, s.n, 1.96), g = hoeffding(s.n, 0.05); line([[a.X(0.9), 24], [a.X(0.9), 154]], INK, 1.6, "4 3");
      [["normal", [0.9 - h, 0.9 + h], BLUE], ["Wilson", w, GREEN], ["Hoeffding", [0.9 - g, 0.9 + g], RED]].forEach(function (q, i) { var y = 48 + 42 * i, x0 = Math.max(a.X(0.6), a.X(q[1][0])), x1 = Math.min(430, a.X(q[1][1])); line([[x0, y], [x1, y]], q[2], 6); dot(a.X(0.9), y, q[2], 7); txt(70, y + 4, q[0], { "text-anchor": "end", "font-size": 11, fill: q[2], "font-weight": 700 }); });
      var N = [20, 50, 100, 200, 500, 1000, 2000, 5000, 10000], b = box(svg, 76, 212, 354, 76, Math.log(16), Math.log(12000), 0, 0.35, [20, 100, 1000, 10000].map(function (v) { return [Math.log(v), String(v)]; }), [0, [0.3, "±0.3"]], "number of test examples", "half of the width"); line(N.map(function (n) { return [b.X(Math.log(n)), b.Y(1.96 * Math.sqrt(0.09 / n))]; }), BLUE, 2.6); line(N.map(function (n) { return [b.X(Math.log(n)), b.Y(hoeffding(n, 0.05))]; }), RED, 2.6); dot(b.X(Math.log(s.n)), b.Y(h), AMBER, 6);
    },
    boot: function () { height(300); var n = Math.max(1, shown(1000)), B = boot(1000), a = box(svg, 44, 24, 386, 220, 0.47, 1, 0, 150, [0.5, 0.6, 0.7, 0.8, 0.9, 1], [0, 50, 100, 150], "AUC", n + " copies drawn"); hist(a, B.slice(0, n), 0.02, BLUE); if (rev === 1) { var q = [quant(B, 0.025), quant(B, 0.975)]; q.forEach(function (v) { line([[a.X(v), 24], [a.X(v), 244]], GREEN, 2.6, "6 3"); }); } var d = sixty(), v = aucPairs(d.S, d.Y).auc; line([[a.X(v), 24], [a.X(v), 244]], AMBER, 2.8); },
    folds: function (s) { height(410); var q = s.q < 0 ? Math.min(4, Math.floor(rev * 5)) : s.q, all = s.q < 0 && rev === 1, sc = cvScores(D, FOLD, 5, 5); plane(90, 12, 250, { folds: FOLD, out: function (i) { return all || FOLD[i] === q; } }); range(5).forEach(function (k) { var y = 302 + 21 * k; txt(8, y + 12, "round " + (k + 1), { "font-size": 12 }); range(5).forEach(function (j) { rect(70 + 54 * j, y, 51, 16, j === k ? FC[k] : "#e4e7eb"); }); if (all || k <= q && s.q < 0 || k === s.q) txt(350, y + 13, f(sc[k], 3), { "font-weight": 700, fill: FC[k] }); }); },
    strat: function () { height(330); var sh = function (F) { return range(5).map(function (q) { var a = 0, b = 0; D.Y.forEach(function (y, i) { if (F[i] === q) { a++; b += y; } }); return b / a; }); }, tot = mean(D.Y); [["stratified folds", sh(FOLD), GREEN], ["folds cut at random", sh(RFOLD), RED]].forEach(function (z, i) { var a = box(svg, 44, 24 + 150 * i, 386, 104, 0.4, 5.6, 0, 1, [1, 2, 3, 4, 5].map(function (v) { return [v, "fold " + v]; }), T01, "", z[0] + ": share of class 1"); z[1].forEach(function (v, k) { v *= part(k, 5) || (rev === 1 ? 1 : 0); rect(a.X(k + 0.7), a.Y(v), a.X(0.6) - a.X(0), a.Y(0) - a.Y(v), z[2]); if (v) mid(a.X(k + 1), a.Y(v) - 4, f(v, 2), { "font-weight": 700, "font-size": 12 }); }); line([[44, a.Y(tot)], [430, a.Y(tot)]], INK, 1.6, "5 4"); }); },
    manyk: function (s) { height(320); var m = manyFolds(), a = box(svg, 48, 24, 382, 232, 0.5, 4.5, 0.55, 1.02, KFS.map(function (K, i) { return [i + 1, K === 40 ? "40 (all)" : String(K)]; }), [0.6, 0.7, 0.8, 0.9, 1], "number of folds K", "accuracy in 200 small worlds (40 points each)"); KFS.forEach(function (K, i) { m.cv[i].slice(0, shown(200)).forEach(function (v, d) { dot(a.X(i + 1 + 0.32 * ((d * 0.618) % 1 - 0.5) * 2), a.Y(v) + (d % 5) - 2, K === s.K ? BLUE : "#b6c6ea", 2.4, null, 0.75); }); var u = mean(m.cv[i]), q = sd(m.cv[i]); line([[a.X(i + 1), a.Y(u - q)], [a.X(i + 1), a.Y(Math.min(1.02, u + q))]], INK, 3); dot(a.X(i + 1), a.Y(u), AMBER, 7); }); line([[48, a.Y(mean(m.test))], [430, a.Y(mean(m.test))]], GREEN, 2, "6 4"); },
    curve: function (s) { height(320); var L = learnCurve(s.k), a = box(svg, 48, 24, 382, 232, Math.log(9), Math.log(360), 0.5, 1.02, LN.map(function (n) { return [Math.log(n), String(n)]; }), [0.5, 0.6, 0.7, 0.8, 0.9, 1], "training points", "accuracy"), n = Math.max(2, shown(6)); [["train", BLUE], ["test", PURPLE]].forEach(function (q) { var P = L.slice(0, n).map(function (v) { return [a.X(Math.log(v.n)), a.Y(v[q[0]])]; }); line(P, q[1], 3); P.forEach(function (p) { dot(p[0], p[1], q[1], 5); }); }); },
    search: function (s) { height(500); var S = search(), lk = Math.log; plane(90, 12, 230, { k: s.k }); var a = box(svg, 48, 300, 382, 152, lk(0.9), lk(68), 0.6, 1.02, [1, 3, 5, 11, 21, 61].map(function (k) { return [lk(k), String(k)]; }), [0.6, 0.8, 1], "neighbours k", "accuracy"); el("path", { d: pathOf(S.rows.map(function (q) { return [a.X(lk(q.k)), a.Y(Math.min(1.02, q.cv + q.sd))]; }).concat(S.rows.slice().reverse().map(function (q) { return [a.X(lk(q.k)), a.Y(Math.max(0.6, q.cv - q.sd))]; }))) + "Z", fill: "#dcfce7" }); [["train", GREY], ["cv", GREEN]].forEach(function (q) { line(S.rows.map(function (r) { return [a.X(lk(r.k)), a.Y(r[q[0]])]; }), q[1], 2.6); }); S.rows.forEach(function (r) { dot(a.X(lk(r.k)), a.Y(r.cv), r.k === s.k ? AMBER : GREEN, r.k === s.k ? 7 : 4); }); },
    optim: function () { height(400); if (!cache.op) { mid(220, 150, "100 searches are running …", { fill: MUTED }); setTimeout(function () { optimism(); if (show.d === "optim") apply(); }, 30); return; } var O = optimism(), a = box(svg, 52, 24, 330, 330, 0.7, 1, 0.7, 1, [0.7, 0.8, 0.9, 1], [0.7, 0.8, 0.9, 1], "best score in cross-validation", "same model on 4,000 new points"); line([[a.X(0.7), a.Y(0.7)], [a.X(1), a.Y(1)]], GREY, 1.6, "4 4"); O.slice(0, shown(100)).forEach(function (q) { dot(a.X(q.cv), a.Y(q.test), q.test < q.cv ? RED : GREEN, 4.6, null, 0.7); }); if (rev === 1) dot(a.X(mean(O.map(function (q) { return q.cv; }))), a.Y(mean(O.map(function (q) { return q.test; }))), INK, 7); },
    leak: function (s) { height(310); var L = leak(s.p), a = box(svg, 48, 24, 382, 210, 0.4, 2.6, 0, 1.04, [[1, "columns chosen first"], [2, "chosen in each fold"]], [0, 0.5, 1], "", "accuracy in cross-validation, pure noise"); line([[48, a.Y(0.5)], [430, a.Y(0.5)]], INK, 1.8, "6 4"); [0, 1].forEach(function (k) { L.slice(0, Math.max(1, shown(10))).forEach(function (q, d) { dot(a.X(k + 1 + 0.05 * (d - 4.5)), a.Y(q[k]), k ? GREEN : RED, 6, null, 0.75); }); var m = mean(L.map(function (q) { return q[k]; })); line([[a.X(k + 0.62), a.Y(m)], [a.X(k + 1.38), a.Y(m)]], k ? GREEN : RED, 3); mid(a.X(k + 1), 272, "mean " + f(m, 3), { "font-weight": 700, fill: k ? GREEN : RED }); }); },
    grid: function (s) { height(430); var P = s.k ? rand9(s.s) : GRID9, n = shown(9), a = box(svg, 100, 110, 270, 270, 0, 1, 0, 1, T01, T01, "setting 1 (matters much)", ""), G = 30, i, j; for (i = 0; i < G; i++) for (j = 0; j < G; j++) { var v = (hill((i + 0.5) / G, (j + 0.5) / G) - 0.7) / 0.25; rect(a.X(i / G), a.Y((j + 1) / G), 270 / G + 0.4, 270 / G + 0.4, "rgb(" + Math.round(255 - 110 * v) + "," + Math.round(255 - 45 * v) + "," + Math.round(255 - 100 * v) + ")"); }
      var L = []; for (var x = 0; x <= 1.001; x += 0.02) L.push([a.X(x), 96 - 320 * (hill(x, 0.6) - 0.7)]); line(L, GREEN, 2.6); txt(8, 60, "score if", { fill: MUTED, "font-size": 12 }); txt(8, 76, "setting 2", { fill: MUTED, "font-size": 12 }); txt(8, 92, "is right", { fill: MUTED, "font-size": 12 }); var e = mid(0, 0, "setting 2 (matters little)", {}); e.setAttribute("transform", "translate(64,245) rotate(-90)"); var b = P.slice(0, n), m = b.length ? argmax(b.map(function (p) { return hill(p[0], p[1]); })) : -1; b.forEach(function (p, q) { line([[a.X(p[0]), a.Y(p[1])], [a.X(p[0]), 96 - 320 * (hill(p[0], 0.6) - 0.7)]], "#9aa5b1", 1, "2 3"); dot(a.X(p[0]), a.Y(p[1]), q === m ? AMBER : INK, q === m ? 8 : 5.5); }); if (m >= 0) txt(378, 130, "best", { "font-weight": 700 }), txt(378, 148, f(hill(b[m][0], b[m][1]), 3), { "font-weight": 700, fill: AMBER }); },
    duel: function (s) { height(330); var q = duel(s.a, s.b, s.n), M = [[q.both, "both right", "#eef0f2"], [q.onlyA, "only A right", "#dbeafe"], [q.onlyB, "only B right", "#fde2e1"], [q.none, "both wrong", "#eef0f2"]]; M.forEach(function (c, i) { var x = 60 + 160 * (i % 2), y = 16 + 66 * Math.floor(i / 2); rect(x, y, 156, 62, c[2], { rx: 6 }); mid(x + 78, y + 30, c[0], { "font-size": 20, "font-weight": 700 }); mid(x + 78, y + 49, c[1], { "font-size": 12, fill: MUTED }); }); var n = q.onlyA + q.onlyB, w = 400; txt(20, 180, "the " + n + " points where they differ:", { "font-weight": 700 }); if (n) { rect(20, 190, w * q.onlyA / n, 26, BLUE); rect(20 + w * q.onlyA / n, 190, w * q.onlyB / n, 26, RED); } line([[220, 184], [220, 222]], INK, 2, "4 3"); mid(220, 240, "half: no difference", { fill: MUTED, "font-size": 12 }); hbar(20, 284, 400, q.p, "p-value: chance of such a gap between equally good models", PURPLE, q.p < 0.001 ? "below 0.001" : f(q.p, 3)); },
    conf: function (s) { if (!need()) return; height(520); grid10(MD.C, 56, 44, 34, [s.k]); var W = []; MD.P.forEach(function (p, i) { if (DIG.t[i] === s.k && argmax(p) !== s.k) W.push(i); }); txt(10, 410, "read wrongly (" + W.length + "), with the answer given:", { "font-weight": 700 }); W.slice(0, 8).forEach(function (i, z) { digit(DIG.U, i, 10 + 53 * z, 420, 3.4); mid(34 + 53 * z, 486, "“" + argmax(MD.P[i]) + "”", { fill: RED, "font-weight": 700 }); }); },
    one: function (s) { if (!need()) return; height(400); var a = rocBox(48, 24, 320, 320); range(10).forEach(function (k) { if (k !== s.k) rocLine(a, rocOf(k).pts, "#cbd5e8", 1.4); }); rocLine(a, rocOf(s.k).pts, BLUE, 3); range(10).forEach(function (k) { txt(380, 36 + 32 * k, k + ": " + f(rocOf(k).auc, 3), { "font-weight": k === s.k ? 700 : 400, fill: k === s.k ? BLUE : INK, "font-size": 12 }); }); },
    sure: function (s) { if (!need()) return; height(400); var a = box(svg, 48, 24, 370, 210, 0, 1, 0.8, 1.005, [[0, "0%"], [0.5, "50%"], [1, "100%"]], [[0.8, "80%"], [0.9, "90%"], [1, "100%"]], "share of the images that get an answer", "right among the answers"), L = []; for (var t = 0; t < 0.995; t += 0.01) { var q = coverage(MD.P, DIG.t, t); if (q.n > 9) L.push([a.X(q.cov), a.Y(q.acc)]); } line(L, PURPLE, 3); var c = coverage(MD.P, DIG.t, s.t); dot(a.X(c.cov), a.Y(c.acc), AMBER, 8); txt(10, 306, "sent to a person (the least sure ones):", { "font-weight": 700 }); var o = range(1000).sort(function (x, y) { return MD.P[x][argmax(MD.P[x])] - MD.P[y][argmax(MD.P[y])]; }).filter(function (i) { return MD.P[i][argmax(MD.P[i])] < s.t; }); o.slice(0, 8).forEach(function (i, z) { digit(DIG.U, i, 10 + 53 * z, 316, 3.4); mid(34 + 53 * z, 382, pc(MD.P[i][argmax(MD.P[i])], 0), { fill: MUTED, "font-size": 12 }); }); if (!o.length) txt(10, 330, "nobody", { fill: MUTED }); },
    scan: function (s) { if (!need()) return; height(360); var M = moved(s.h), ix = [0, 1, 2, 3, 4, 7]; txt(10, 18, "training images look like this:", { "font-weight": 700 }); ix.forEach(function (i, z) { digit(DIG.U, i, 10 + 71 * z, 26, 4.6); }); txt(10, 116, "the new images:", { "font-weight": 700 }); ix.forEach(function (i, z) { var a = argmax(M.P[i]), ok = a === DIG.t[i]; digit(M.X, i, 10 + 71 * z, 124, 4.6, null, ok ? GREEN : RED); mid(42 + 71 * z, 206, "“" + a + "”", { "font-weight": 700, fill: ok ? GREEN : RED }); }); hbar(10, 246, 420, MD.s.acc, "right, images as in training", GREY, pc(MD.s.acc)); hbar(10, 290, 420, M.s.acc, "right, new images", s.h === "none" ? GREY : RED, pc(M.s.acc)); var u = mean(M.P.map(function (p) { return p[argmax(p)]; })); hbar(10, 334, 420, u, "how sure the model feels (mean)", PURPLE, pc(u)); },
    share: function (s) { height(330); var tp = 0.9 * s.p, fp = 0.2 * (1 - s.p), W = 400, y = 34; txt(20, y - 8, "the people: " + f(100 * s.p) + "% are ill", { "font-weight": 700 }); rect(20, y, W * s.p, 40, BLUE); rect(20 + W * s.p, y, W * (1 - s.p), 40, "#f5c6c1"); txt(20, 112, "the test calls " + pc(tp + fp) + " ill:", { "font-weight": 700 }); rect(20, 120, W * tp, 40, BLUE); rect(20 + W * tp, 120, W * fp, 40, RED); rect(20 + W * (tp + fp), 120, W * (1 - tp - fp), 40, "#eef0f2"); hbar(20, 206, 400, tp / (tp + fp), "really ill among the alarms (precision)", PURPLE, pc(tp / (tp + fp))); hbar(20, 256, 400, tp + fp, "share of alarms", GREY, pc(tp + fp)); hbar(20, 306, 400, trueShare(tp + fp, 0.9, 0.2), "share of ill people, computed back", GREEN, pc(trueShare(tp + fp, 0.9, 0.2))); },
    last: function () { height(350); [["1", "Ask: what does each mistake cost?", RED], ["2", "Lock a test set away", INK], ["3", "Choose folds: stratified, grouped, by time", GREEN], ["4", "Put every preparation inside the folds", GREEN], ["5", "Compare models and settings on the same folds", GREEN], ["6", "Choose the threshold on the held-out folds", AMBER], ["7", "Open the test set once, report an interval", BLUE], ["8", "Keep watching after the launch", PURPLE]].forEach(function (q, i) { var y = 10 + 42 * i; el("circle", { cx: 26, cy: y + 17, r: 14, fill: q[2] }); mid(26, y + 22, q[0], { fill: "#fff", "font-weight": 700, "class": "" }); txt(50, y + 22, q[1], { "font-size": 14 }); if (i < 7) line([[26, y + 32], [26, y + 44]], GREY, 2); }); },
  };
  /* ---------- the steps ---------- */
  var cur = null, show = {}, pick = [], idx = 0, rev = 1, tm = null;
  function draw() { wipe(svg); DR[show.d](show); legend(show.leg); }
  function AG(s) { return { again: s || "▶ Play again" }; }
  function code(s) { return '<pre class="sv-code">' + s + "</pre>"; }
  var TS = V([0.9, 0.8, 0.7, 0.6, 0.5, 0.45, 0.35, 0.1]), PN = [[BLUE, "really positive"], [RED, "really negative"]], TH = [AMBER, "threshold"], KSV = V([1, 3, 5, 9, 15, 21, 41, 61]), DGT = V(range(10));
  function M10(t) { return metrics(confusion(S10, Y10, t)); }
  function fr(a, b) { return "\\frac{" + a + "}{" + b + "}"; }
  function getSteps() {
    return [
      { phase: "t", title: "Four kinds of answers", ctl: [{ label: "Threshold t", vals: TS, def: 0.5 }], show: function (t) { return { d: "cells", t: t, leg: PN.concat([[AMBER, "threshold; thick edge: a mistake"]]) }; },
        text: "A classifier gives every example a <b>score</b>. Here are ten examples, A to J. Four are really positive. We answer “positive” when the score is at least the <b>threshold</b> $t$ (the orange zone). Then every example falls into one of four boxes: found (TP), missed (FN), false alarm (FP), rightly left alone (TN).", texf: function (t) { var c = confusion(S10, Y10, t); return ["\\begin{aligned} TP + FN &= " + c.tp + " + " + c.fn + " = 4 \\\\ FP + TN &= " + c.fp + " + " + c.tn + " = 6 \\end{aligned}"]; }, after: "The four numbers form the <b>confusion matrix</b>. Move the threshold: no example moves, only the answers change." },
      { phase: "t", title: "Metrics from the four boxes", ctl: [{ label: "Threshold t", vals: TS, def: 0.5 }], show: function (t) { return { d: "bars", t: t, leg: PN.concat([TH]) }; },
        text: "Each metric asks another question. <b>Accuracy</b>: how many answers are right? <b>Recall</b>: how many of the real positives do we find? <b>Precision</b>: how many of our alarms are right? <b>False positive rate</b>: how many of the negatives do we alarm?", texf: function (t) { var c = confusion(S10, Y10, t), m = metrics(c), n = c.tp + c.fp; return ["\\text{accuracy} = " + fr(c.tp + " + " + c.tn, 10) + eq(m.acc), "\\text{recall} = " + fr("TP", "TP + FN") + " = " + fr(c.tp, 4) + eq(m.rec), "\\text{precision} = " + fr("TP", "TP + FP") + " = " + fr(c.tp, n) + (n ? eq(m.prec) : ""), "\\text{FPR} = " + fr("FP", "FP + TN") + " = " + fr(c.fp, 6) + eq(m.fpr)]; }, after: "Look at the divisor. Recall and FPR divide by a row of the table, the <i>true</i> yes or the <i>true</i> no. Precision divides by our own <i>alarms</i>. The green bar, F1, joins precision and recall; the next step explains it." },
      { phase: "t", title: "One number for precision and recall", ctl: [{ label: "Threshold t", vals: TS, def: 0.5 }, { label: "β", vals: V([0.5, 1, 2]), def: 1 }], show: function (t, b) { return { d: "fb", t: t, b: b, leg: [[PURPLE, "other thresholds"], [AMBER, "this threshold"], [GREEN, "lines of equal F"]] }; },
        text: "The <b>F1 score</b> is the harmonic mean of precision and recall. The harmonic mean stays near the smaller of the two, so F1 is high only if both are high. With $\\beta = 2$ recall counts more, with $\\beta = 0.5$ precision counts more.", texf: function (t, b) { var m = M10(t); return ["F_\\beta = \\frac{(1 + \\beta^2)\\, P R}{\\beta^2 P + R}", "F_{" + b + "} = \\frac{" + f(1 + b * b) + " \\cdot " + f(m.prec) + " \\cdot " + f(m.rec) + "}{" + f(b * b) + " \\cdot " + f(m.prec) + " + " + f(m.rec) + "} " + (eq(m.prec)[0] === "=" && eq(m.rec)[0] === "=" ? eq(fbeta(m.prec, m.rec, b)) : "\\approx " + f(fbeta(m.prec, m.rec, b)))]; }, after: "F1 never looks at the true negatives. That is good for a search engine, and bad if leaving people alone is also a success." },
      { phase: "t", title: "The threshold is a choice", ctl: [{ label: "Threshold t", vals: TS, def: 0.5 }, AG()], show: function (t) { return { d: "thr", t: t, anim: 1800, leg: [[INK, "accuracy"], [PURPLE, "precision"], [BLUE, "recall"], [RED, "false positive rate"]] }; },
        text: "The model stays the same. Only the rule at the end changes. Lower the threshold: recall goes up, but the false alarms go up too. Precision jumps up and down.", tex: ["t \\downarrow \\;\\Rightarrow\\; \\text{recall} \\uparrow, \\;\\; \\text{FPR} \\uparrow"], read: function (t) { var m = M10(t); return "t = " + f(t, 2) + ": accuracy " + f(m.acc) + ", precision " + f(m.prec) + ", recall " + f(m.rec) + ", false positive rate " + f(m.fpr) + "."; }, after: "A cancer screening must miss nobody: high recall. A spam filter must not swallow real mail: high precision." },
      { phase: "t", title: "Let the costs decide", ctl: [{ label: "Cost of a miss : of a false alarm", vals: [["1:1", "1 : 1"], ["5:1", "5 : 1"], ["20:1", "20 : 1"], ["1:5", "1 : 5"]], def: "5:1" }, { label: "Threshold t", vals: TS, def: 0.5 }], show: function (r, t) { var q = r.split(":").map(Number); return { d: "cost", m: q[0], a: q[1], t: t, leg: [[RED, "cost"], ["#86efac", "cheapest thresholds"], TH] }; },
        text: "Say what each mistake costs, and add up. A miss may be five times as bad as a false alarm. Then the cheapest threshold is not the one with the most right answers.", texf: function (r, t) { var q = r.split(":").map(Number), c = confusion(S10, Y10, t); return ["\\begin{aligned} \\text{cost} &= " + q[0] + " \\cdot FN + " + q[1] + " \\cdot FP \\\\ &= " + q[0] + " \\cdot " + c.fn + " + " + q[1] + " \\cdot " + c.fp + " = " + (q[0] * c.fn + q[1] * c.fp) + " \\end{aligned}"]; }, after: "If the scores are true probabilities, there is a formula: say “positive” when $p \\ge \\dfrac{c_{FP}}{c_{FP} + c_{FN}}$. For 5 : 1 this is $1/6$." },
      { phase: "r", title: "The ROC curve: every threshold at once", ctl: [{ label: "Stop at t", vals: [[-1, "the end"]].concat(TS), def: -1 }, AG()], show: function (t) { return { d: "roc", t: t < 0 ? null : t, anim: 3200, leg: [[BLUE, "a positive: one step up"], [RED, "a negative: one step right"], [GREY, "guessing"]] }; },
        text: "Begin with a threshold above all scores: no alarm at all, the point $(0, 0)$. Now let it sink past one example after the other. A positive moves the point <b>up</b> by $1/4$. A negative moves it to the <b>right</b> by $1/6$. The staircase is the <b>ROC curve</b>.", tex: ["\\text{TPR}(t) = \\frac{TP(t)}{4}, \\quad \\text{FPR}(t) = \\frac{FP(t)}{6}"], after: "A curve near the upper left corner is good: many hits, few false alarms. The dashed diagonal is what a coin would do." },
      { phase: "r", title: "AUC: pairs in the right order", ctl: [AG()], show: { d: "pairs", anim: 3000, leg: [[GREEN, "positive has the higher score"], [RED, "negative has the higher score"]] },
        text: "The <b>area under the ROC curve</b> (AUC) has a simple meaning. Take one positive and one negative by chance. AUC is the probability that the positive has the higher score. There are $4 \\cdot 6 = 24$ pairs: count them.", tex: ["\\text{AUC} = \\frac{1}{n_+ n_-} \\sum_{i \\in +} \\sum_{j \\in -} [\\,s_i > s_j\\,]", "= \\frac{6 + 6 + 5 + 3}{24} = \\frac{20}{24} \\approx 0.8333"], after: "Every pair is one small rectangle under the staircase, so counting pairs and measuring the area give the same number. A tie counts ½." },
      { phase: "r", title: "The precision–recall curve", ctl: [AG()], show: { d: "pr", anim: 3000, leg: [[PURPLE, "precision–recall curve"], [GREY, "share of positives: guessing"]] },
        text: "Go down the same sorted list and note precision against recall. A and B are positive: precision 1. C is a false alarm, D is a hit: 3 of 4. After E and F comes G: 4 of 7. The violet area is the <b>average precision</b> (AP).", tex: ["\\text{AP} = \\sum_k (R_k - R_{k-1})\\, P_k", "= \\tfrac14 \\left(1 + 1 + \\tfrac34 + \\tfrac47\\right) \\approx 0.8304"], after: "Guessing does not give a diagonal here. It gives a flat line at the share of positives, 0.4." },
      { phase: "r", title: "Rare positives", ctl: [{ label: "Negatives", vals: [[0, "6"], [1, "60 (each ten times)"]], def: 1 }], show: function (x) { return { d: "rare", x: x, leg: [[BLUE, "ROC"], [PURPLE, "precision–recall"], [AMBER, "t = 0.5"]] }; },
        text: "With the button “60” every negative appears ten times: 4 positives among 64, as with a rare disease. The ROC curve does not move at all, because hits and false alarms are divided by their own group. But precision counts <i>people with an alarm</i>, and there the false ones win.", texf: function (x) { return x ? ["\\text{FPR} = \\frac{30}{60} = 0.5 \\;\\text{(as before)}", "\\text{precision} = \\frac{3}{3 + 30} \\approx 0.091"] : ["\\text{FPR} = \\frac{3}{6} = 0.5", "\\text{precision} = \\frac{3}{3 + 3} = 0.5"]; }, after: "With 60 negatives, a model that always says “negative” is 93.75% accurate and finds nobody. For rare positives look at precision and recall." },
      { phase: "r", title: "Two bell curves", ctl: [{ label: "Distance d", vals: V([0, 0.5, 1, 2, 3]), def: 1 }, { label: "Threshold", vals: V([-1, 0, 0.5, 1, 2, 3]), def: 0.5 }], show: function (d, t) { return { d: "bells", gap: d, t: t, leg: PN.concat([TH]) }; },
        text: "With many examples the staircase becomes smooth. Let the scores of both groups be bell curves with a distance $d$. The coloured areas right of the threshold are the hits and the false alarms. A better model pushes the curves apart.", texf: function (d) { return ["\\text{AUC} = \\Phi\\!\\left(\\frac{d}{\\sqrt 2}\\right) " + (d ? "\\approx" : "=") + " \\Phi(" + f(d / Math.SQRT2, 3) + ") " + eq(Phi(d / Math.SQRT2), 3)]; }, after: "The threshold only moves the point <i>along</i> the curve. To get a better <i>curve</i>, you need a better model." },
      { phase: "o", title: "The price of a probability", ctl: [{ label: "Probability p", vals: V([0.02, 0.1, 0.3, 0.5, 0.7, 0.9, 0.98]), def: 0.3 }, { label: "Truth", vals: [[1, "positive"], [0, "negative"]], def: 1 }], show: function (p, y) { return { d: "loss", p: p, y: y, leg: [[RED, "log loss"], [BLUE, "squared error (Brier)"]] }; },
        text: "Accuracy only asks on which side of the threshold a score lies. A <b>proper score</b> judges the probability itself. The <b>log loss</b> of 03-06 and the <b>Brier score</b> (squared error) both have their best mean when you say what you really believe.", texf: function (p, y) { var q = y ? p : 1 - p; return ["-\\ln " + f(q) + " " + eq(-Math.log(q)), "(" + f(p) + " - " + y + ")^2 = " + f((p - y) * (p - y), 4)]; }, after: "Being sure and wrong costs very much under log loss: it has no upper limit. The Brier score never costs more than 1." },
      { phase: "o", title: "Does 70% mean 70%?", ctl: [{ label: "Forecaster", vals: [["honest", "honest"], ["bold", "too bold"], ["shy", "too careful"]], def: "bold" }], show: function (k) { return { d: "rain", k: k, leg: [[PURPLE, "forecaster"], [GREY, "perfect"]] }; },
        text: "Three forecasters look at the same 100 days. Put the days with the same forecast together and count the rain. If it rains on 70% of the “70%” days, the forecaster is <b>calibrated</b>. This picture is a <b>reliability diagram</b>.", tex: ["\\text{Brier} = \\frac1n \\sum_i (p_i - y_i)^2"], read: function (k) { var v = forecast(k); return "Brier score <b>" + f(v.brier, 4) + "</b>, log loss <b>" + f(v.log, 4) + "</b> (smaller is better)."; }, after: "Too bold: the curve is flatter than the diagonal. Too careful: it is steeper. Exercise B2 examines two real models in this way." },
      { phase: "o", title: "More than two classes", ctl: [{ label: "Class", vals: [[-1, "all"], [0, "cat"], [1, "dog"], [2, "rabbit"]], def: 2 }], show: function (k) { return { d: "three", k: k, leg: null }; },
        text: "With three classes the table has three rows (truth) and three columns (answer). Look at one class at a time: its row gives recall, its column gives precision. The <b>macro</b> mean treats every class alike. The <b>weighted</b> mean counts big classes more.", texf: function (k) { var r = perClass(C3), q = r.rows[k]; return k < 0 ? ["\\text{accuracy} = \\frac{45 + 22 + 4}{90} \\approx 0.789", "\\text{macro F1} \\approx \\frac{0.865 + 0.746 + 0.471}{3} \\approx 0.694", "\\text{weighted F1} \\approx 0.782"] : ["\\text{recall} = \\frac{" + q.tp + "}{" + q.n + "} " + eq(q.rec), "\\text{precision} = \\frac{" + q.tp + "}{" + q.calls + "} " + eq(q.prec)]; }, after: "The accuracy of 0.789 looks fine. But six of ten rabbits are not found, and only the macro mean makes this loud." },
      { phase: "o", title: "When the answer is a number", ctl: [{ label: "Error of example 8", vals: V([0, 1, 4, 8]), def: 4 }], show: function (e) { return { d: "regr", e: e, leg: [[BLUE, "true value"], [AMBER, "prediction"], [RED, "error"]] }; },
        text: "For regression there are other yardsticks. <b>MAE</b> is the mean size of the error. <b>RMSE</b> squares first, so one big error weighs more. <b>R²</b> compares with a model that always says the mean (03-01). <b>MAPE</b> measures in percent of the true value.", texf: function (e) { var r = regr(e); return ["\\text{MAE} = \\frac18 \\sum |e_i| " + eq(r.mae), "\\text{RMSE} = \\sqrt{\\tfrac18 \\textstyle\\sum e_i^2} " + eq(r.mse, 4).replace(/(\S+)$/, "\\sqrt{$1}") + " " + eq(r.rmse), "R^2 = 1 - \\frac{\\sum e_i^2}{\\sum (y_i - \\bar y)^2} " + eq(r.r2)]; }, after: "RMSE is never smaller than MAE. A big gap between them says: a few errors are very large. MAPE breaks when a true value is near zero." },
      { phase: "c", title: "One test split is not enough", ctl: [{ label: "Split", vals: V([1, 2, 3, 4, 5, 6]), def: 1 }, AG()], show: function (i) { return { d: "hold", i: i - 1, anim: 1800, leg: [[BLUE, "class 1, bars: number of splits"], [RED, "class 0"], [AMBER, "this split"]] }; },
        text: "New data: 100 points, and the 5 nearest neighbours of 03-08 as the model. Hide 20 points (strong colours), learn from the other 80, and test. Then do it again with 20 <i>other</i> points. The result depends on luck.", texf: function () { return ["\\text{SE} \\approx \\sqrt{\\frac{a(1-a)}{n}} = \\sqrt{\\frac{0.857 \\cdot 0.143}{20}} \\approx 0.078"]; }, read: function (i) { var H = holdout(); return "This split: <b>" + f(H[i - 1], 2) + "</b>. All 200 splits: " + f(Math.min.apply(null, H), 2) + " to " + f(Math.max.apply(null, H), 2) + ", mean " + f(mean(H)) + ", standard deviation " + f(sd(H)) + "."; }, after: "Twenty test points are few. One more mistake changes the accuracy by 0.05." },
      { phase: "c", title: "How many test examples?", ctl: [{ label: "Test examples n", vals: V([20, 100, 1000, 10000]), def: 100 }], show: function (n) { return { d: "ci", n: n, leg: [[BLUE, "normal interval, 95%"], [GREEN, "Wilson, 95%"], [RED, "Hoeffding: always valid"]] }; },
        text: "Suppose 90% of the test answers are right. How far may the true accuracy be away? The interval shrinks only with $\\sqrt n$: for half the width you need <b>four times</b> as many examples.", texf: function (n) { return ["0.9 \\pm 1.96 \\sqrt{\\frac{0.9 \\cdot 0.1}{" + n + "}} \\approx 0.9 \\pm " + f(1.96 * Math.sqrt(0.09 / n), 4), "\\text{Hoeffding: } \\pm \\sqrt{\\frac{\\ln (2/0.05)}{2 \\cdot " + n + "}} \\approx \\pm " + f(hoeffding(n, 0.05), 4)]; }, after: "Near 0 or 1 and for small $n$ use the Wilson interval: it cannot leave the range from 0 to 1. Hoeffding's bound needs no assumption about the accuracy, so it is wider." },
      { phase: "c", title: "The bootstrap", ctl: [AG()], show: { d: "boot", anim: 3000, leg: [[BLUE, "AUC of the copies"], [AMBER, "AUC of the test set"], [GREEN, "middle 95%"]] },
        text: "For AUC there is no simple formula like this. So let the computer play. From 60 test examples draw 60 <b>with putting back</b>, compute the AUC, and repeat 1,000 times. The spread of these numbers shows how uncertain the first one is.", texf: function () { var d = sixty(), B = boot(1000); return ["\\text{AUC} " + eq(aucPairs(d.S, d.Y).auc), "\\text{middle } 95\\%\\text{: about } [" + f(quant(B, 0.025)) + ", \\; " + f(quant(B, 0.975)) + "]"]; }, after: "This works for every metric: F1, AP, the mean error. It is the same trick that gives each tree of a random forest its own data (03-13)." },
      { phase: "c", title: "Cross-validation", ctl: [{ label: "Hold out", vals: [[-1, "all in turn"], [0, "fold 1"], [1, "fold 2"], [2, "fold 3"], [3, "fold 4"], [4, "fold 5"]], def: -1 }, AG()], show: function (q) { return { d: "folds", q: q, anim: q < 0 ? 4000 : 0, leg: [[BLUE, "class 1"], [RED, "class 0"], [MUTED, "edge colour: the fold"]] }; },
        text: "Cut the data into five <b>folds</b>. Learn from four, test on the fifth, and go round. Five models are trained, and every point is tested exactly once, by a model that has never seen it.", tex: ["\\text{CV} = \\frac1K \\sum_{q=1}^{K} \\text{acc}_q", "\\approx \\tfrac15 (1 + 0.905 + 0.8 + 0.842 + 0.842)", "\\approx 0.878"], after: "Use the mean as the estimate and the spread as a warning. The final model is then trained once more on all data." },
      { phase: "c", title: "Stratified folds", ctl: [AG()], show: { d: "strat", anim: 1400, leg: [[GREEN, "stratified"], [RED, "by chance"], [INK, "all data"]] },
        text: "Folds cut by chance can be unfair: here one has 30% of class 1, another 75%. <b>Stratified</b> folds deal out each class separately, like cards. Then every fold looks like the whole data set.", tex: ["\\frac{\\#\\{y = 1 \\text{ in fold } q\\}}{\\#\\text{fold } q} \\approx \\frac{\\#\\{y = 1\\}}{n}"], after: "With rare classes this is a must: a fold without any positive has no recall at all. Other data need other folds: all pictures of one person in the same fold, and for time series always test on later days." },
      { phase: "c", title: "How many folds?", ctl: [{ label: "K", vals: [[2, "2"], [5, "5"], [10, "10"], [40, "40 (leave one out)"]], def: 5 }, AG()], show: function (K) { return { d: "manyk", K: K, anim: 1800, leg: [[AMBER, "mean, with one standard deviation"], [GREEN, "model trained on all 40"]] }; },
        text: "Five folds are not the only choice. With $K = 2$ each model sees only half of the data, so the estimate is too low. With many folds this error disappears, but you train many models. Here are 200 small data sets of 40 points.", read: function (K) { var m = manyFolds(), i = KFS.indexOf(K); return "K = " + K + ": " + K + " models, each trained on " + (40 - 40 / K) + " points. Mean <b>" + f(mean(m.cv[i])) + "</b>, standard deviation " + f(sd(m.cv[i])) + ". The model trained on all 40 points really has " + f(mean(m.test)) + "."; }, after: "Five or ten folds are the usual choice. For five folds each model sees 80% of the data." },
      { phase: "c", title: "Would more data help?", ctl: [{ label: "Neighbours k", vals: V([1, 5, 15]), def: 5 }, AG()], show: function (k) { return { d: "curve", k: k, anim: 1600, leg: [[BLUE, "on the training points"], [PURPLE, "on new points"]] }; },
        text: "A <b>learning curve</b> shows the accuracy for more and more training points. If the two curves are still far apart, more data will probably help. If they have met at a low level, you need a better model, not more data.", read: function (k) { var L = learnCurve(k), a = L[0], b = L[5]; return "k = " + k + ", new points: " + f(a.test) + " with 10 training points, <b>" + f(b.test) + "</b> with 320."; }, after: "Only 10 points cannot give 15 neighbours, so 9 are used there. With $k = 1$ the training accuracy is always 1. It tells you nothing. This is the overfitting of 03-04 in another dress." },
      { phase: "h", title: "Choose a setting by cross-validation", ctl: [{ label: "Neighbours k", vals: KSV, def: 3 }], show: function (k) { return { d: "search", k: k, leg: [[GREY, "training accuracy"], [GREEN, "cross-validation ± 1 sd"], [AMBER, "this k"]] }; },
        text: "The number of neighbours is a <b>hyperparameter</b>: we choose it, the training does not. The training accuracy would always choose $k = 1$. Cross-validation is a fairer judge. Trying every value of a list is called <b>grid search</b>.", texf: function (k) { var r = search().rows[KS.indexOf(k)]; return ["\\text{CV}(" + k + ") " + eq(r.cv) + " \\pm " + f(r.sd), "\\hat k = \\arg\\max_k \\text{CV}(k) = 3"]; }, after: "Small $k$ follows every noisy point, large $k$ rubs out the wave. The green band shows one standard deviation of the five folds. A common rule: take the simplest model, so the largest $k$, within one <i>standard error</i> of the best score. That is $0.070/\\sqrt5 \\approx 0.031$ here, and the rule stays with $k = 3$." },
      { phase: "h", title: "The winner was also lucky", ctl: [AG()], show: { d: "optim", anim: 1500, leg: [[RED, "worse than promised"], [GREEN, "at least as good"], [INK, "mean"]] },
        text: "The winner of twelve noisy numbers is partly good and partly lucky. So its score is <b>too good</b>. Each dot is a whole search on a new data set: the promise of the winner (to the right) and the truth (upwards).", tex: ["\\mathbb E\\big[\\max_k \\text{CV}(k)\\big] \\ge \\max_k \\mathbb E\\big[\\text{CV}(k)\\big]"], read: function () { if (!cache.op) return ""; var O = optimism(); return "Promise <b>" + f(mean(O.map(function (q) { return q.cv; }))) + "</b>, truth <b>" + f(mean(O.map(function (q) { return q.test; }))) + "</b>. In " + O.filter(function (q) { return q.test < q.cv; }).length + " of 100 searches the promise was too high."; }, after: "So keep a <b>test set</b> that takes no part in any choice, and open it once. Or put a second cross-validation around the whole search (<b>nested</b> cross-validation)." },
      { phase: "h", title: "A leak", ctl: [{ label: "Random columns", vals: V([20, 100, 1000]), def: 1000 }, AG()], show: function (p) { return { d: "leak", p: p, anim: 1200, leg: [[RED, "wrong way"], [GREEN, "right way"], [INK, "the truth: a coin"]] }; },
        text: "This data set is pure noise. Nothing can be learned. Choose the 20 columns that go best with the labels, and then cross-validate: with 1,000 columns the result looks great! (With 20 columns all are taken, so there is no choice and no leak.) The mistake: the choice has already seen the labels of the test folds. This is a <b>leak</b>.", read: function (p) { var L = leak(p); return "Accuracy: columns chosen first <b>" + f(mean(L.map(function (q) { return q[0]; }))) + "</b>, chosen inside each fold <b>" + f(mean(L.map(function (q) { return q[1]; }))) + "</b>."; }, after: "Everything that learns from data belongs <i>inside</i> the folds: scaling, choosing columns, filling gaps. A <code>Pipeline</code> does this for you." },
      { phase: "h", title: "Grid or random search?", ctl: [{ label: "Nine tries", vals: [[0, "on a grid"], [1, "at random"]], def: 1 }, { label: "Draw", vals: V([1, 2, 3, 4, 5]), def: 1 }, AG()], show: function (k, s) { return { d: "grid", k: k, s: s - 1, anim: 1500, leg: [[GREEN, "good settings"], [AMBER, "best of the nine tries"]] }; },
        text: "Two settings, but only one matters much. Nine tries on a grid test only <b>three</b> different values of the important setting. Nine random tries test nine. So the random search often comes closer to the top.", read: function () { var r = randWins(); return "Best of nine: grid <b>" + f(r.grid) + "</b>, random <b>" + f(r.mean) + "</b> in the mean of 1,000 draws. Random was better in " + r.wins + " of them."; }, after: "This idea is from Bergstra and Bengio (2012). In scikit-learn: <code>GridSearchCV</code> and <code>RandomizedSearchCV</code>." },
      { phase: "h", title: "Is A really better than B?", ctl: [{ label: "A: k", vals: V([1, 5, 15]), def: 1 }, { label: "B: k", vals: V([3, 15, 61]), def: 15 }, { label: "New points", vals: V([50, 200, 1000]), def: 200 }], show: function (a, b, n) { return { d: "duel", a: a, b: b, n: n, leg: null }; },
        text: "Test both models on the <b>same</b> new points. Where both are right or both are wrong, you learn nothing about the difference. Only the points where they differ count. If the models were equally good, each side would win about half of them.", texf: function (a, b, n) { var q = duel(a, b, n), m = q.onlyA + q.onlyB, k = Math.min(q.onlyA, q.onlyB); return ["\\text{accuracies: } " + f((q.both + q.onlyA) / n) + ", \\; " + f((q.both + q.onlyB) / n), m ? "p = " + (m === 2 * k ? "1 \\;\\text{(an exact tie)}" : "2 \\sum_{j=0}^{" + k + "} \\binom{" + m + "}{j} \\frac{1}{2^{" + m + "}} " + (q.p < 5e-7 ? "< 0.000001" : q.p < 0.001 ? eq(q.p, 6) : eq(q.p))) : "\\text{they never differ: no decision}"]; }, after: "This is <b>McNemar's test</b> in its exact form. A large $p$ does not prove that the models are equal. It says: these points cannot decide it." },
      { phase: "a", title: "Ten classes: where does it go wrong?", dig: true, ctl: [{ label: "True digit", vals: DGT, def: 5 }], show: function (k) { return { d: "conf", k: k, leg: [[BLUE, "right"], [RED, "wrong"]] }; },
        text: "Now a real exam. Your browser has trained the softmax regression of 03-07 on 4,000 digits and tests it on 1,000 new ones. Each row is a true digit, each column an answer. Read the red cells: which digits are mixed up?", read: function (k) { if (!DIG) return ""; var r = model().s.rows[k], c = MD.C[k].slice(), w; c[k] = -1; w = Math.max.apply(null, c); return "Accuracy <b>" + pc(MD.s.acc) + "</b>, macro F1 " + f(MD.s.f1) + ". Digit " + k + ": recall " + f(r.rec) + ", precision " + f(r.prec) + ". " + (w ? "Most often read as " + range(10).filter(function (q) { return c[q] === w; }).join(" or ") + " instead (" + (w === 1 ? "once" : w + " times") + (c.filter(function (v) { return v === w; }).length > 1 ? " each" : "") + ")." : "Never read wrongly."); }, after: "The table is a list of work: collect more examples of the pairs that are mixed up, or look for wrong labels among them." },
      { phase: "a", title: "One digit against the rest", dig: true, ctl: [{ label: "Digit", vals: DGT, def: 8 }], show: function (k) { return { d: "one", k: k, leg: [[BLUE, "this digit against all others"], ["#cbd5e8", "the other nine"]] }; },
        text: "ROC needs two classes. With ten classes ask ten questions: “Is it an 8, or not?” The probability for “8” is the score. This gives ten curves and ten AUC values.", read: function (k) { return DIG ? "AUC for digit " + k + ": <b>" + f(rocOf(k).auc, 4) + "</b>. Mean of all ten: " + f(mean(range(10).map(function (j) { return rocOf(j).auc; })), 4) + "." : ""; }, after: "These AUC values look better than the accuracy. Each question has nine times more negatives, and most of them are easy." },
      { phase: "a", title: "“I do not know”", dig: true, ctl: [{ label: "Answer only if at least", vals: [[0, "0%"], [0.5, "50%"], [0.7, "70%"], [0.9, "90%"], [0.98, "98%"]], def: 0.7 }], show: function (t) { return { d: "sure", t: t, leg: [[PURPLE, "all limits"], [AMBER, "this limit"]] }; },
        text: "A model may stay silent. Let it answer only if its largest probability is high enough, and give the other images to a person. Fewer answers, but better ones.", read: function (t) { if (!DIG) return ""; var c = coverage(model().P, DIG.t, t); return "It answers <b>" + pc(c.cov) + "</b> of the images, and <b>" + pc(c.acc) + "</b> of these answers are right."; }, after: "This is again a threshold, and again a choice: how much work can the people do, and what does a mistake cost?" },
      { phase: "a", title: "The world changes", dig: true, ctl: [{ label: "New scanner", vals: Object.keys(HOW).map(function (k) { return [k, HOW[k]]; }), def: "shift1" }], show: function (h) { return { d: "scan", h: h, leg: [[GREEN, "read rightly"], [RED, "read wrongly"]] }; },
        text: "A test score is a promise for data <i>like the test data</i>. Let the images change a little: a new scanner, a thicker pen. The digits are the same for us, but the model has never seen such pixels. This is called <b>covariate shift</b>.", read: function (h) { return DIG ? "Right: <b>" + pc(moved(h).s.acc) + "</b> instead of " + pc(MD.s.acc) + "." : ""; }, after: "Compare the last two bars: the model may still feel sure while it is wrong. Convolutional networks and changed training images help against small shifts." },
      { phase: "a", title: "Other shares, other precision", ctl: [{ label: "Ill people", vals: [[0.5, "50%"], [0.2, "20%"], [0.05, "5%"], [0.01, "1%"]], def: 0.05 }], show: function (p) { return { d: "share", p: p, leg: [[BLUE, "ill"], [RED, "healthy, but alarm"], ["#f5c6c1", "healthy"]] }; },
        text: "A test finds 90% of the ill people and alarms 20% of the healthy ones. These two rates stay the same everywhere. But the share $p$ of ill people differs from place to place: <b>label shift</b>. Then precision changes completely.", texf: function (p) { var a = 0.9 * p, b = 0.2 * (1 - p); return ["\\text{precision} = \\frac{0.9\\,p}{0.9\\,p + 0.2\\,(1-p)} " + eq(a / (a + b)), "p = \\frac{\\text{alarms} - 0.2}{0.9 - 0.2} = \\frac{" + f(a + b, 4) + " - 0.2}{0.7} = " + f(p)]; }, after: "The second formula runs backwards: from the share of alarms you find the share of ill people, <i>without any label</i>. With $K$ classes it becomes the equation $\\mathbf C\\, \\mathbf p = \\boldsymbol\\mu$." },
      { phase: "a", title: "In practice", show: { d: "last", leg: null }, text: "scikit-learn bundles these steps. A <code>Pipeline</code> keeps every preparation inside the folds. <code>GridSearchCV</code> tries the settings on stratified folds and trains the winner on all training data. <code>scoring</code> names the metric.",
        html: code("from sklearn.datasets import load_breast_cancer\nfrom sklearn.model_selection import (\n    GridSearchCV, StratifiedKFold,\n    train_test_split)\nfrom sklearn.pipeline import make_pipeline\nfrom sklearn.preprocessing import StandardScaler\nfrom sklearn.neighbors import KNeighborsClassifier\n\nX, y = load_breast_cancer(return_X_y=True)\nX_tr, X_te, y_tr, y_te = train_test_split(\n    X, y, test_size=0.25, stratify=y,\n    random_state=0)\nmodel = make_pipeline(\n    StandardScaler(), KNeighborsClassifier())\ngrid = GridSearchCV(\n    model,\n    {\"kneighborsclassifier__n_neighbors\":\n     [1, 3, 5, 11, 21]},\n    cv=StratifiedKFold(5, shuffle=True,\n                       random_state=0),\n    scoring=\"roc_auc\")\ngrid.fit(X_tr, y_tr)\ngrid.best_params_      # chosen by the folds\ngrid.score(X_te, y_te) # test set, once") },
    ];
  }
  /* ---------- running a step ---------- */
  function apply() {
    show = typeof cur.show === "function" ? cur.show.apply(null, pick) : cur.show; var h = "";
    (cur.ctl || []).forEach(function (c, z) { h += '<div class="sv-btns">' + (c.vals ? "<span>" + c.label + ":</span>" + c.vals.map(function (v, k) { return '<button type="button" data-z="' + z + '" data-k="' + k + '"' + (String(v[0]) === String(pick[z]) ? ' class="on"' : "") + ">" + v[1] + "</button>"; }).join("") : "") + (c.again ? '<button type="button" data-k="again">' + c.again + "</button>" : "") + "</div>"; });
    $("#sv-ctl").innerHTML = h;
    var read = function () { $("#sv-out").innerHTML = cur.read ? cur.read.apply(null, pick) : ""; };
    clearTimeout(tm); if (!show.anim || quiet) { rev = 1; draw(); read(); return; } var t0 = Date.now(); (function tick() { rev = Math.min(1, (Date.now() - t0) / show.anim); draw(); read(); if (rev < 1) tm = setTimeout(tick, 40); else if (show.done) show.done(); })();
  }
  var quiet = false, stepper = null;
  function texCard() {
    if (!cur.texf) return; var card = $("#sv-card"); card.querySelectorAll(".st-dyn").forEach(function (e) { e.remove(); }); var a = card.querySelector(".st-sym, .st-html, .st-after"), T = cur.texf.apply(null, pick);
    if (!card.querySelector(".st-lbl")) { var l = document.createElement("div"); l.className = "st-lbl st-dyn"; l.textContent = "Formula"; card.insertBefore(l, a); }
    T.forEach(function (t) { var d = U.tex(t); d.classList.add("st-dyn"); card.insertBefore(d, a); }); U.fitTex(card);
  }
  $("#sv-ctl").addEventListener("click", function (ev) { var b = ev.target.closest("button"), k; if (!b) return; stepper.stop(); k = b.getAttribute("data-k"); replay = k === "again"; if (!replay) { var z = +b.getAttribute("data-z"); pick[z] = cur.ctl[z].vals[+k][0]; if (cur.on) cur.on(pick[z]); } texCard(); apply(); replay = false; });
  var replay = false;
  stepper = Stepper({
    bar: $("#sv-bar"), card: $("#sv-card"), phases: [{ key: "t", label: "1 · Count the mistakes" }, { key: "r", label: "2 · Every threshold" }, { key: "o", label: "3 · Other yardsticks" }, { key: "c", label: "4 · An honest number" }, { key: "h", label: "5 · Choose a model" }, { key: "a", label: "6 · At work" }], getSteps: getSteps, playMs: 7000, cardLabel: "Formula",
    onStep: function (i, s) { if (i !== idx || !cur) { pick = (s.ctl || []).map(function (c) { return c.vals ? c.def : null; }); } idx = i; cur = s; texCard(); apply(); },
  });


  /* ---------- "Be the threshold" ---------- */
  var play = $("#sv-play"), my = { S: [], Y: [], d: "ten" }, cls = 1, tMy = 0.5, grab = null, QA = null, QB = null, mR = null;
  function makeSet(k) {
    if (k === "ten") return { S: S10.slice(), Y: Y10.slice() }; if (k === "empty") return { S: [], Y: [] };
    var r = LCG(77), S = [], Y = [], q = { good: [0.68, 0.32, 0.13, 25, 35], weak: [0.55, 0.45, 0.17, 25, 35], random: [0.5, 0.5, 0.2, 25, 35], perfect: [0.76, 0.26, 0.08, 25, 35], rare: [0.68, 0.36, 0.13, 6, 90] }[k];
    for (var i = 0; i < q[3] + q[4]; i++) { var y = i < q[3] ? 1 : 0; S.push(Math.min(0.98, Math.max(0.02, Math.round(100 * ((y ? q[0] : q[1]) + q[2] * normal(r))) / 100))); Y.push(y); } return { S: S, Y: Y };
  }
  function setSet(k) { if (!SETS[k]) k = "ten"; var q = makeSet(k); my = { S: q.S, Y: q.Y, d: k }; $("#sv-data").value = k; drawMy(); }
  function setMy(t) { tMy = Math.max(0, Math.min(1, t)); $("#sv-t").value = tMy; drawMy(); }
  var XM = function (v) { return 20 + 400 * v; };
  function costs() { return [+$("#sv-cm").value, +$("#sv-ca").value]; }
  function drawMy() {
    wipe(play); $("#sv-tv").textContent = tMy.toFixed(2); var lane = {}, y0 = 104, big = my.S.length > 30, r = big ? 4.6 : 7, st = $("#sv-stat"), key = function (s, c) { return (big ? Math.round(s * 40) : Math.round(s * 25)) + (c ? "a" : "b"); }, full = {}, most = 1; my.S.forEach(function (s, i) { var k = key(s, my.Y[i]); most = Math.max(most, full[k] = (full[k] || 0) + 1); }); var gap = Math.min(big ? 7.5 : 15, 76 / Math.max(1, most - 1));   // tall columns move closer together and stay in their zone
    rect(XM(tMy), 14, 430 - XM(tMy), 180, "#fff3e0", null, play); line([[20, y0], [420, y0]], MUTED, 1.4, null, play); [0, 0.25, 0.5, 0.75, 1].forEach(function (v) { line([[XM(v), y0 - 4], [XM(v), y0 + 4]], MUTED, 1, null, play); mid(XM(v), 210, f(v), { fill: MUTED, "font-size": 11.5 }, play); });
    my.S.forEach(function (s, i) { var c = my.Y[i], k = key(s, c), n = lane[k] = (lane[k] || 0) + 1, ok = (s >= tMy) === !!c; mark(XM(s), y0 + (c ? -1 : 1) * (4 + r + (n - 1) * gap), c, r, { "data-i": i, stroke: ok ? "#fff" : AMBER, "stroke-width": ok ? 1 : big ? 2 : 3, style: "cursor:grab" }, play); });
    line([[XM(tMy), 14], [XM(tMy), 194]], AMBER, 2.6, "6 3", play); txt(20, 12, "tap the line: " + (cls ? "a positive (blue)" : "a negative (red)") + " is added", { fill: MUTED, "font-size": 12 }, play); QA = QB = mR = null;
    var P = sum(my.Y), N = my.Y.length - P; if (!P || !N) { st.innerHTML = "Add at least one positive and one negative example."; return; }
    var c = confusion(my.S, my.Y, tMy), m = metrics(c), q = costs(); mR = roc(my.S, my.Y); QA = rocBox(38, 248, 165, 165, play); rocLine(QA, mR, BLUE, 2.8, play); QB = prBox(258, 248, 165, 165, P / my.Y.length, play); prLine(QB, mR, null, play); dot(QA.X(m.fpr), QA.Y(m.rec), AMBER, 7, play); if (isFinite(m.prec)) dot(QB.X(m.rec), QB.Y(m.prec), AMBER, 7, play);
    st.innerHTML = tbl(["", "answer +", "answer −"], [["truth +", "TP <b>" + c.tp + "</b>", "FN <b>" + c.fn + "</b>"], ["truth −", "FP <b>" + c.fp + "</b>", "TN <b>" + c.tn + "</b>"]]) + "accuracy " + f(m.acc) + ", precision " + f(m.prec) + ", recall " + f(m.rec) + ", false positive rate " + f(m.fpr) + ", F1 " + f(m.f1) + ".<br><b>AUC " + f(aucPairs(my.S, my.Y).auc, 4) + "</b>, <b>AP " + f(ap(mR), 4) + "</b>. Cost: " + q[0] + " · " + c.fn + " + " + q[1] + " · " + c.fp + " = <b>" + (q[0] * c.fn + q[1] * c.fp) + "</b>.";
  }
  function playPt(ev) { var r = play.getBoundingClientRect(), k = 440 / r.width; return [(ev.clientX - r.left) * k, (ev.clientY - r.top) * k]; }
  function sAt(q) { return Math.round(100 * Math.max(0, Math.min(0.99, (q[0] - 20) / 400))) / 100; }
  play.addEventListener("pointerdown", function (ev) {
    var q = playPt(ev), p = ev.target.closest("[data-i]"); ev.preventDefault();
    if (p) { grab = { i: +p.getAttribute("data-i"), at: q, moved: false }; try { play.setPointerCapture(ev.pointerId); } catch (e) { /* synthetic event */ } return; }
    if (q[1] < 200) { if (my.S.length < 200) { my.S.push(sAt(q)); my.Y.push(cls); drawMy(); } else $("#sv-stat").innerHTML = "200 examples are enough here. Remove some, or choose another set."; return; }
    if (!mR || q[1] < 240) return; var b = null; mR.forEach(function (z) { [[QA.X(z.fpr), QA.Y(z.tpr)], z.t < 2 ? [QB.X(z.rec), QB.Y(z.prec)] : null].forEach(function (w) { if (w) { var d = Math.hypot(w[0] - q[0], w[1] - q[1]); if (!b || d < b[0]) b = [d, z.t]; } }); }); if (b && b[0] < 40) setMy(Math.min(1, b[1]));
  });
  play.addEventListener("pointermove", function (ev) { if (!grab) return; var q = playPt(ev); if (!grab.moved && Math.abs(q[0] - grab.at[0]) < 5) return; grab.moved = true; my.S[grab.i] = sAt(q); drawMy(); });
  play.addEventListener("pointerup", function () { if (grab) { if (!grab.moved) { my.S.splice(grab.i, 1); my.Y.splice(grab.i, 1); } grab = null; drawMy(); } }); play.addEventListener("pointercancel", function () { grab = null; });
  $("#sv-data").addEventListener("change", function () { setSet(this.value); }); $("#sv-again").addEventListener("click", function () { setSet(my.d); }); $("#sv-t").addEventListener("input", function () { setMy(+this.value); }); ["#sv-cm", "#sv-ca"].forEach(function (s) { $(s).addEventListener("change", drawMy); });
  app.querySelectorAll("[data-cls]").forEach(function (b) { b.addEventListener("click", function () { cls = +b.getAttribute("data-cls"); app.querySelectorAll("[data-cls]").forEach(function (q) { q.classList.toggle("on", q === b); }); drawMy(); }); });
  $("#sv-best").addEventListener("click", function () { if (!mR) return; var q = costs(), b = null; mR.forEach(function (z) { var t = Math.min(1, z.t), c = confusion(my.S, my.Y, t), k = q[0] * c.fn + q[1] * c.fp; if (!b || k < b[0]) b = [k, t]; }); setMy(b[1]); });
  $("#sv-x10").addEventListener("click", function () { if (my.S.length > 60) { $("#sv-stat").innerHTML = "There are already many examples. Choose another set first."; return; } var q = times10(my.S, my.Y); my.S = q.S; my.Y = q.Y; drawMy(); });
  if (H0.lab !== "2") { if (H0.miss) $("#sv-cm").value = H0.miss; if (H0.alarm) $("#sv-ca").value = H0.alarm; if (H0.t) { tMy = +H0.t; $("#sv-t").value = H0.t; } } setSet(H0.lab !== "2" && H0.data || "ten");

  /* ---------- "Examine a digit reader" ---------- */
  function loadDigits() {
    var im = new Image(); im.onerror = function () { digErr = true; $("#sv-dstat").textContent = "The images could not be loaded."; };
    im.onload = function () {
      var c = document.createElement("canvas"); c.width = im.width; c.height = im.height; var x = c.getContext("2d", { willReadFrequently: true }); x.drawImage(im, 0, 0); var p = x.getImageData(0, 0, c.width, c.height).data, Y = window.SOFTMAX_DIGIT_LABELS.split("").map(Number), N = Y.length, X = new Uint8Array(N * ND);
      for (var i = 0; i < N; i++) for (var j = 0; j < ND; j++) X[i * ND + j] = Math.round(p[4 * ((Math.floor(i / 100) * 14 + Math.floor(j / 14)) * im.width + (i % 100) * 14 + j % 14)] / 17);
      DIG = { V: X.slice(0, 4000 * ND), y: Y.slice(0, 4000), U: X.slice(4000 * ND), t: Y.slice(4000) }; forget(); if (cur.dig) apply();
    };
    im.src = "softmax-digits.png";
  }
  var LAB = null, ltm = null, cell = null, pad = $("#sv-draw"), pctx = pad.getContext("2d", { willReadFrequently: true }), padX = null, pen = null;
  function forget() { clearTimeout(ltm); LAB = null; cell = null; drawLab(); }
  function train() {
    if (!DIG) return; forget(); var k = $("#sv-dk").value, n = +$("#sv-dn").value, E = +$("#sv-de").value; LAB = { k: k, n: n, E: k === "soft" ? E : 0, P: [], X: null, ready: false };
    if (k === "soft") { LAB.M = newSoft(DIG.V, DIG.y, n, 1); LAB.M.lr = 1; } else LAB.M = k === "mean" ? newMean(DIG.V, DIG.y, n) : newNear(DIG.V, DIG.y, n);
    (function tick() { if (LAB.M.ep < LAB.E) { epoch(LAB.M); $("#sv-dstat").innerHTML = "Training: pass " + LAB.M.ep + " of " + LAB.E; ltm = setTimeout(tick, 15); } else exam(); })();
  }
  function exam() {                                      // the 1,000 test images in small portions, so that the page stays quick
    if (!LAB) return; clearTimeout(ltm); var L = LAB, h = $("#sv-dh").value; L.X = h === "none" ? DIG.U : changed(DIG.U, 1000, h); L.P = []; L.ready = false;
    (function tick() { for (var t0 = performance.now(); L.P.length < 1000 && performance.now() - t0 < 40;) L.P.push(probsOf(L.M, L.X, L.P.length)); if (L.P.length < 1000) { $("#sv-dstat").innerHTML = "Exam: image " + L.P.length + " of 1,000"; ltm = setTimeout(tick, 5); } else { L.ready = true; drawLab(); } })();
  }
  function drawLab() {
    if (!DIG) return; var s = $("#sv-dgrid"), q = $("#sv-dimg"), L = LAB, ok = L && L.ready, tab = $("#sv-dtab"); wipe(s); wipe(q); s.style.display = ok ? "" : "none"; q.style.display = "none"; tab.innerHTML = ""; $("#sv-dcell").innerHTML = ""; if (!ok) { $("#sv-dstat").innerHTML = "Nothing learned yet. Press <b>▶ Train and test</b>."; drawAnswer(); return; }
    var lim = +$("#sv-ds").value, on = L.P.map(function (p) { return Math.max.apply(null, p) >= lim; }), C = range(10).map(function () { return range(10).map(function () { return 0; }); }); L.P.forEach(function (p, i) { if (on[i]) C[DIG.t[i]][argmax(p)]++; });
    var c = coverage(L.P, DIG.t, lim), w = c.n ? wilson(c.acc, c.n, 1.96) : [NaN, NaN], r = perClass(C), gone = r.rows.filter(function (q) { return !q.n; }).length; $("#sv-dstat").innerHTML = !c.n ? "No image gets an answer at this limit." : "<b>" + pc(c.acc) + "</b> right (95% interval: " + pc(w[0]) + " to " + pc(w[1]) + "). Macro F1 " + f(r.f1) + ". Answers given: " + c.n.toLocaleString("en-US") + " of 1,000." + (gone ? " No image of " + gone + (gone === 1 ? " digit" : " digits") + " gets an answer; the macro mean leaves " + (gone === 1 ? "it" : "them") + " out." : "");
    grid10(C, 56, 44, 36, cell, s, true);
    tab.innerHTML = tbl(["digit", "images", "recall", "precision", "F1", "AUC"], r.rows.map(function (z, k) { return [k, z.n, f(z.rec), f(z.prec), f(z.f1), f(aucFast(L.P.map(function (p) { return p[k]; }), DIG.t.map(function (v) { return v === k ? 1 : 0; })))]; }), cell ? [cell[0]] : []) + '<p class="sv-out">AUC uses all 1,000 images, the other columns only the answers given.</p>';
    if (cell) { var W = []; L.P.forEach(function (p, i) { if (on[i] && DIG.t[i] === cell[0] && argmax(p) === cell[1]) W.push(i); }); $("#sv-dcell").innerHTML = "True digit <b>" + cell[0] + "</b>, answer <b>" + cell[1] + "</b>: " + W.length + (W.length === 1 ? " image" : " images") + (W.length > 16 ? " (the first 16)" : "") + ". Below each: how sure the model was."; q.style.display = W.length ? "" : "none"; W.slice(0, 16).forEach(function (i, z) { var x = 6 + 54 * (z % 8), y = 4 + 74 * Math.floor(z / 8); digit(L.X, i, x, y, 3.5, q); mid(x + 24, y + 64, pc(Math.max.apply(null, L.P[i]), 0), { "font-size": 11.5, fill: MUTED }, q); }); } else $("#sv-dcell").innerHTML = "Tap a cell of the table to see its images."; drawAnswer();
  }
  $("#sv-dgrid").addEventListener("click", function (ev) { var g = ev.target.closest("[data-c]"); if (!g) return; cell = g.getAttribute("data-c").split(",").map(Number); drawLab(); });
  function drawAnswer() {
    var o = $("#sv-dout"), w = $("#sv-dbar"), ok = padX && LAB && LAB.ready; wipe(w); w.style.display = ok ? "" : "none"; if (!padX) { o.textContent = "Draw one large digit with the mouse or a finger."; return; } if (!ok) { o.innerHTML = "Nothing learned yet. Press <b>▶ Train and test</b>."; return; }
    var p = probsOf(LAB.M, padX, 0), a = argmax(p), lim = +$("#sv-ds").value; o.innerHTML = p[a] >= lim ? "The answer is <b>" + a + "</b> with " + pc(p[a]) + "." : "<b>I do not know.</b> The best guess is " + a + " with only " + pc(p[a]) + ".";
    range(10).forEach(function (k) { var y = 4 + 23 * k; mid(12, y + 14, k, { "font-weight": 700 }, w); rect(28, y, 330, 18, "#eef0f2", null, w); rect(28, y, 330 * Math.min(1, p[k]), 18, k === a ? PURPLE : "#c4b5fd", null, w); txt(366, y + 14, pc(p[k]), { "font-size": 12 }, w); });
  }
  function clearPad() { pctx.fillStyle = "#000"; pctx.fillRect(0, 0, 224, 224); padX = null; drawAnswer(); }
  function fromPad() { var d = pctx.getImageData(0, 0, 224, 224).data, p = new Float64Array(224 * 224); for (var i = 0; i < p.length; i++) p[i] = d[4 * i] / 255; padX = Array.prototype.map.call(prep(p, 224), Math.round); }
  function padPt(ev) { var r = pad.getBoundingClientRect(); return [(ev.clientX - r.left) / r.width * 224, (ev.clientY - r.top) / r.height * 224]; }
  function ink(p) { pctx.strokeStyle = "#fff"; pctx.lineWidth = 18; pctx.lineCap = pctx.lineJoin = "round"; pctx.beginPath(); pctx.moveTo(pen[0], pen[1]); pctx.lineTo(p[0], p[1] + 0.01); pctx.stroke(); pen = p; fromPad(); drawAnswer(); }
  pad.addEventListener("pointerdown", function (ev) { ev.preventDefault(); try { pad.setPointerCapture(ev.pointerId); } catch (e) { /* synthetic event */ } pen = padPt(ev); ink(pen); });
  pad.addEventListener("pointermove", function (ev) { if (pen) ink(padPt(ev)); }); ["pointerup", "pointercancel"].forEach(function (n) { pad.addEventListener(n, function () { pen = null; }); });
  $("#sv-learn").addEventListener("click", train); $("#sv-forget").addEventListener("click", forget); ["#sv-dk", "#sv-dn", "#sv-de"].forEach(function (s) { $(s).addEventListener("change", forget); }); $("#sv-dh").addEventListener("change", function () { if (LAB) exam(); }); $("#sv-ds").addEventListener("change", drawLab); $("#sv-clear").addEventListener("click", clearPad);
  if (H0.lab === "2") [["model", "#sv-dk"], ["images", "#sv-dn"], ["passes", "#sv-de"], ["scanner", "#sv-dh"]].forEach(function (p) { if (H0[p[0]]) $(p[1]).value = H0[p[0]]; });
  clearPad(); loadDigits();
  window.EvalStepApi = { steps: getSteps, stepper: function () { return stepper; }, lab: function () { return { LAB: LAB, DIG: DIG, my: my, MD: MD, t: tMy }; } };
}
