/* Decision trees, step by step. Part 1: impurity (questions, Gini, two draws, entropy in questions, why not the error rate). Part 2: one
 * split by hand (twelve points, every threshold of both features, the gain, sort once and slide, the blind spot of XOR). Part 3: growing
 * (recursion, rules, stairs, trees for numbers, too deep on 150 noisy "moons" points). Part 4: cost-complexity pruning (weakest link, price
 * per leaf, the path, cross-validation). Part 5: trees at work (instability, handwritten digits, importance). Labs: "Grow a tree, or ask
 * the questions yourself" and "A digit in a dozen questions". Digits: MNIST, CC BY-SA 3.0.
 * Written for the Hands-on AI Teaching Studio. Licence: MIT.
 * demo-builds/check_treestep.py repeats the numbers and compares the trees and the pruning path with scikit-learn.
 * URL hash: #step=N, #lab=1 (&data=moons&depth=3&leaf=1&prune=4&crit=entropy&own=1), #lab=2 (&depth=8&leaf=5).
 */
/* What the signs of each step mean, by step title; stepper.js shows the line below the formulas. */
if (typeof window !== "undefined") window.StepperSymbols = {
  "How mixed is a group?": "$G$ is the Gini impurity, $H$ the entropy in bits, $p_k$ the share of colour $k$, $\\sum_k$ adds up over the colours, and $\\log_2$ is the logarithm with base 2.",
  "Gini: draw two labels": "$G$ is the Gini impurity, $p_{\\text{red}}$ and $p_{\\text{blue}}$ are the shares of the two colours, $p_k$ is the share of colour $k$, and $\\sum_k$ adds up over the colours.",
  "Entropy: count the questions": "$p$ is the share of a letter, $H$ the entropy in bits, and $\\log_2$ the logarithm with base 2.",
  "Why not simply count mistakes?": "The arrow leads from the value before the split to the value after it. Each side is weighted by its share of the 8 points.",
  "Try every threshold of x₁": "$x_1$ is the first coordinate. $G_L$ and $G_R$ are the Gini impurities of the left and the right side.",
  "…and every threshold of x₂": "$x_2$ is the second coordinate. $G_L$ belongs to the points below the threshold, $G_R$ to those above it.",
  "What the question gains": "$n$ is the number of points, $n_L$ and $n_R$ are the numbers on the two sides, $p_L$ and $p_R$ the shares of blue there, $\\Delta G$ is the gain in Gini impurity and $\\Delta H$ the gain in entropy.",
  "Sort once, then slide": "$n$ is the number of points and $d$ the number of features. $O(n)$ means that the work grows at most like $n$, and $\\log n$ is the logarithm of $n$.",
  "The same search again": "The two fractions are the shares of the seven points on the two sides; 0.5 and 0 are the Gini impurities there.",
  "The finished tree": "$P$ is the probability that the leaf gives to class $k$.",
  "Trees that predict numbers": "$x_i$ and $y_i$ are the input and the value of point $i$, $t$ is the threshold, $\\bar y_L$ and $\\bar y_R$ are the means on the two sides, $\\sum$ adds up over the points of one side, and $\\min_t$ takes the smallest value over all thresholds.",
  "The weakest link": "$t$ is a node, $T_t$ the branch below it, $|T_t|$ the number of its leaves, and $R(T_t)$ the sum of the numbers $R$ of these leaves.",
  "A price for every leaf": "$T$ is a tree, $R(T)$ the sum of the Gini impurities of its leaves, each weighted by its share of the points, and $\\alpha$ the price of one leaf. Each line shows $R(T)$ plus $\\alpha$ times the number of leaves.",
  "The pruning path": "$g$ is the rise of the impurity per saved leaf, as two steps before.",
  "Which questions matter?": "$n_t$ is the number of points that reach question $t$, $\\Delta G_t$ is its gain, and $\\sum$ adds up over the questions: above those about feature $j$, below all of them.",
};
function TreeStepDemo() {
  "use strict";
  var U = window.StepperUtil, app = document.getElementById("app");

  /* ---------- random numbers ---------- */
  function lcg(seed) { var s = seed >>> 0; return function () { s = (s * 1664525 + 1013904223) >>> 0; return s / 4294967296; }; }
  function normal(r) { var u1 = r(), u2 = r(); return Math.sqrt(-2 * Math.log(1 - u1)) * Math.cos(2 * Math.PI * u2); }

  /* ---------- data ---------- */
  var HX = [[1, 6], [2, 3], [3, 7], [4, 5], [5, 6], [7, 7], [2, 1], [4, 2], [5, 3], [6, 1], [7, 4], [3, 4]];
  var HY = [1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0];         // 1 = blue, 0 = red
  function moons(n, seed, noise) {                       // two interleaved half circles, classes alternate
    var r = lcg(seed), X = [], Y = [];
    for (var i = 0; i < n; i++) {
      var c = i % 2, th = Math.PI * r(), x = c ? 1 - Math.cos(th) : Math.cos(th), y = c ? 0.5 - Math.sin(th) : Math.sin(th);
      X.push([x + noise * normal(r), y + noise * normal(r)]); Y.push(c);
    }
    return { X: X, Y: Y };
  }
  var TR = moons(150, 2, 0.4), TE = moons(1000, 99, 0.4), NTR = 150;

  /* ---------- CART with the Gini impurity (as scikit-learn: midpoints, smallest weighted impurity, first found wins) ---------- */
  function counts(Y, idx) { var c = [0, 0]; idx.forEach(function (i) { c[Y[i]]++; }); return c; }
  function gini(c) { var n = c[0] + c[1]; return n ? 1 - (c[0] / n) * (c[0] / n) - (c[1] / n) * (c[1] / n) : 0; }
  function entropy(c) { var n = c[0] + c[1], h = 0; c.forEach(function (k) { if (k) h -= k / n * Math.log2(k / n); }); return h; }
  function errRate(c) { var n = c[0] + c[1]; return n ? Math.min(c[0], c[1]) / n : 0; }
  function table(X, Y, idx, f, imp) {                    // every threshold of feature f: counts left/right, impurities
    imp = imp || gini;
    var ord = idx.slice().sort(function (a, b) { return X[a][f] - X[b][f]; }), n = ord.length, rows = [];
    var cl = [0, 0], ctot = counts(Y, idx);
    for (var k = 0; k < n - 1; k++) {
      cl[Y[ord[k]]]++;
      var v0 = X[ord[k]][f], v1 = X[ord[k + 1]][f];
      if (v1 <= v0) continue;                            // no threshold between equal values
      var L = cl.slice(), R = [ctot[0] - L[0], ctot[1] - L[1]], nl = k + 1, nr = n - nl;
      rows.push({ t: (v0 + v1) / 2, L: L, R: R, gL: imp(L), gR: imp(R), w: nl / n * imp(L) + nr / n * imp(R) });
    }
    return rows;
  }
  function bestSplit(X, Y, idx, o) {
    var best = null, ml = o && o.minLeaf || 1;
    for (var f = 0; f < X[0].length; f++) table(X, Y, idx, f, o && o.imp).forEach(function (r) { if (r.L[0] + r.L[1] < ml || r.R[0] + r.R[1] < ml) return; if (!best || r.w < best.w - 1e-12) best = { f: f, t: r.t, w: r.w, L: r.L, R: r.R }; });
    return best;
  }
  function grow(X, Y, idx, maxDepth, depth, ids, o) {
    ids = ids || { n: 0 }; depth = depth || 0;
    var c = counts(Y, idx), node = { id: ids.n++, n: idx.length, c: c, g: (o && o.imp || gini)(c), depth: depth, idx: idx };
    var b = (c[0] && c[1] && depth < maxDepth) ? bestSplit(X, Y, idx, o) : null;
    if (!b) { node.leaf = true; return node; }
    node.f = b.f; node.t = b.t;
    node.left = grow(X, Y, idx.filter(function (i) { return X[i][b.f] <= b.t; }), maxDepth, depth + 1, ids, o);
    node.right = grow(X, Y, idx.filter(function (i) { return X[i][b.f] > b.t; }), maxDepth, depth + 1, ids, o);
    return node;
  }
  function range(n) { var a = []; for (var i = 0; i < n; i++) a.push(i); return a; }
  function cls(node) { return node.c[1] > node.c[0] ? 1 : 0; }          // ties go to class 0, as argmax does
  function predict(node, x, cut) { while (!node.leaf && !(cut && cut[node.id])) node = x[node.f] <= node.t ? node.left : node.right; return cls(node); }
  function acc(tree, D, cut) { var k = 0; D.X.forEach(function (x, i) { if (predict(tree, x, cut) === D.Y[i]) k++; }); return k / D.X.length; }
  function walk(node, fn) { fn(node); if (!node.leaf) { walk(node.left, fn); walk(node.right, fn); } }
  function depthOf(node) { return node.leaf ? 0 : 1 + Math.max(depthOf(node.left), depthOf(node.right)); }
  function nLeaves(node, cut) { return node.leaf || (cut && cut[node.id]) ? 1 : nLeaves(node.left, cut) + nLeaves(node.right, cut); }

  /* ---------- cost-complexity pruning (weakest link, one node at a time, as scikit-learn) ---------- */
  function ccpPath(tree, N) {
    var cut = {}, path = [], nodes = [];
    walk(tree, function (t) { nodes.push(t); });
    function Rt(t) { return t.n / N * t.g; }                                  // R(t): weighted impurity of t as a leaf
    function branch(t) { return t.leaf || cut[t.id] ? { R: Rt(t), L: 1 } : (function () { var a = branch(t.left), b = branch(t.right); return { R: a.R + b.R, L: a.L + b.L }; })(); }
    path.push({ alpha: 0, R: branch(tree).R, leaves: branch(tree).L, cut: {} });
    while (!cut[tree.id] && !tree.leaf) {
      var best = null, bestA = Infinity;
      (function visit(t) {                                                    // pre-order over the current tree
        if (t.leaf || cut[t.id]) return;
        var br = branch(t), a = (Rt(t) - br.R) / (br.L - 1);
        if (a < bestA) { bestA = a; best = t; }
        visit(t.left); visit(t.right);
      })(tree);
      cut[best.id] = true;
      var nc = {}; for (var k in cut) nc[k] = true;
      path.push({ alpha: bestA, R: branch(tree).R, leaves: branch(tree).L, cut: nc, node: best.id });
    }
    return path;
  }
  function gTable(tree, N, cut) {                                             // effective alpha of every internal node
    var out = [];
    function Rt(t) { return t.n / N * t.g; }
    function branch(t) { if (t.leaf || (cut && cut[t.id])) return { R: Rt(t), L: 1 }; var a = branch(t.left), b = branch(t.right); return { R: a.R + b.R, L: a.L + b.L }; }
    (function visit(t) { if (t.leaf || (cut && cut[t.id])) return; var br = branch(t); out.push({ id: t.id, Rt: Rt(t), RT: br.R, L: br.L, g: (Rt(t) - br.R) / (br.L - 1), node: t }); visit(t.left); visit(t.right); })(tree);
    return out;
  }

  var HT = grow(HX, HY, range(12), 99);
  var FULL = grow(TR.X, TR.Y, range(NTR), 99), FULLD = depthOf(FULL);
  var DACC = [];
  for (var d = 1; d <= FULLD; d++) { var t = grow(TR.X, TR.Y, range(NTR), d); DACC.push({ d: d, tr: acc(t, TR), te: acc(t, TE), L: nLeaves(t) }); }
  var PATH = ccpPath(FULL, NTR);
  PATH.forEach(function (p) { p.tr = acc(FULL, TR, p.cut); p.te = acc(FULL, TE, p.cut); });

  /* ---------- more points ---------- */
  function mk(n, seed, fn) { var r = lcg(seed), X = [], Y = []; for (var i = 0; i < n; i++) { var q = fn(r, i); X.push(q[0]); Y.push(q[1]); } return { X: X, Y: Y }; }
  var GEN = {                                            // number of points -> points of one source; seed 2 trains, seed 99 tests
    moons: function (n, s) { return moons(n, s, 0.4); },
    xor: function (n, s) { return mk(n, s, function (r) { var x = [4 * r() - 2, 4 * r() - 2]; return [x, x[0] * x[1] > 0 ? 1 : 0]; }); },
    ring: function (n, s) { return mk(n, s, function (r, i) { var c = i % 2, a = 2 * Math.PI * r(), d = (c ? 0.6 : 1.5) + 0.22 * normal(r); return [[d * Math.cos(a), d * Math.sin(a)], c]; }); },
    diag: function (n, s) { return mk(n, s, function (r) { var x = [4 * r() - 2, 4 * r() - 2]; return [x, x[0] + x[1] > 0 ? 1 : 0]; }); },
    blobs: function (n, s) { return mk(n, s, function (r, i) { var c = i % 2, m = c ? 0.75 : -0.75; return [[m + 0.75 * normal(r), m + 0.75 * normal(r)], c]; }); },
  };
  var XC = [[1, 1], [-1, -1], [1, -1], [-1, 1]], XCY = [1, 1, 0, 0];
  var SETS = { moons: { tr: TR, te: TE } };
  function setOf(k) { if (!SETS[k]) SETS[k] = { tr: GEN[k](k === "diag" ? 200 : 150, 2), te: GEN[k](1000, 99) }; return SETS[k]; }
  function atDepth(node, x, d) { while (!node.leaf && node.depth < d) node = x[node.f] <= node.t ? node.left : node.right; return node; }

  /* ---------- the tree of the pruning path that belongs to a price, cross-validation of the price ---------- */
  function atAlpha(path, a) { var k = 0; path.forEach(function (p, i) { if (p.alpha <= a) k = i; }); return path[k]; }
  function part(D, idx) { return { X: idx.map(function (i) { return D.X[i]; }), Y: idx.map(function (i) { return D.Y[i]; }) }; }
  function crossVal() {
    var A = [], res = [], k; for (k = 0; k + 1 < PATH.length; k++) A.push(k ? Math.sqrt(PATH[k].alpha * PATH[k + 1].alpha) : 0);
    for (var q = 0; q < 5; q++) { var a = part(TR, range(NTR).filter(function (i) { return Math.floor(i / 2) % 5 !== q; })), b = part(TR, range(NTR).filter(function (i) { return Math.floor(i / 2) % 5 === q; })), T = grow(a.X, a.Y, range(a.X.length), 99), P = ccpPath(T, a.X.length); res.push(A.map(function (v) { return acc(T, b, atAlpha(P, v).cut); })); }
    var m = A.map(function (_, i) { return res.reduce(function (s, r) { return s + r[i]; }, 0) / 5; }), best = 0; m.forEach(function (v, i) { if (v >= m[best] - 1e-12) best = i; });
    return { A: A, folds: res, mean: m, best: best };
  }
  function bootstrap(seed) { var r = lcg(seed); return part(TR, range(NTR).map(function () { return Math.floor(r() * NTR); })); }

  /* ---------- a regression tree for one input: smallest sum of squared errors ---------- */
  var RG = (function () { var r = lcg(5), P = []; for (var i = 0; i < 60; i++) { var x = 5 * r(); P.push([x, 2 * Math.sin(x) + x + 0.5 * normal(r)]); } return P.sort(function (a, b) { return a[0] - b[0]; }); })();
  function truth(x) { return 2 * Math.sin(x) + x; }
  function growReg(P, maxD, d) {                         // P sorted by x
    d = d || 0; var n = P.length, s = 0, q = 0, k; P.forEach(function (p) { s += p[1]; q += p[1] * p[1]; });
    var nd = { n: n, m: s / n, sse: Math.max(0, q - s * s / n), depth: d }, best = null, sl = 0, ql = 0;
    if (d < maxD && n > 1) for (k = 0; k < n - 1; k++) { sl += P[k][1]; ql += P[k][1] * P[k][1]; if (P[k + 1][0] <= P[k][0]) continue; var w = ql - sl * sl / (k + 1) + (q - ql) - (s - sl) * (s - sl) / (n - k - 1); if (!best || w < best.w - 1e-12) best = { w: w, t: (P[k][0] + P[k + 1][0]) / 2, k: k + 1 }; }
    if (!best) { nd.leaf = true; return nd; }
    nd.t = best.t; nd.w = best.w; nd.left = growReg(P.slice(0, best.k), maxD, d + 1); nd.right = growReg(P.slice(best.k), maxD, d + 1); return nd;
  }
  function predReg(nd, x) { while (!nd.leaf) nd = x <= nd.t ? nd.left : nd.right; return nd.m; }
  function rmse(nd) { var s = 0; for (var i = 0; i < 500; i++) { var x = 5 * (i + 0.5) / 500, e = predReg(nd, x) - truth(x); s += e * e; } return Math.sqrt(s / 500); }

  /* ---------- importance: summed decreases of the impurity ---------- */
  function importance(root, p) { var v = range(p).map(function () { return 0; }), s = 0; walk(root, function (t) { if (t.leaf) return; var g = t.n * t.g - t.left.n * t.left.g - t.right.n * t.right.g; v[t.f] += g; s += g; }); return v.map(function (x) { return x / s; }); }
  function withNoise(D, seed) { var r = lcg(seed); return { X: D.X.map(function (x) { return [x[0], x[1], r()]; }), Y: D.Y }; }

  /* ---------- ten classes, 196 pixels with 16 grey levels ---------- */
  var ND = 196;
  function gini10(c, n) { var s = 0; for (var k = 0; k < 10; k++) s += c[k] * c[k]; return 1 - s / (n * n); }
  function argmax(v) { var k = 0; for (var i = 1; i < v.length; i++) if (v[i] > v[k]) k = i; return k; }
  function splitDigits(V, y, idx, ml) {                  // for every pixel count (grey level, class) once, then slide the threshold
    var n = idx.length, best = { s: -1 }, H = new Int32Array(160), tot = new Int32Array(10), L = new Int32Array(10), i, j, v, k; for (i = 0; i < n; i++) tot[y[idx[i]]]++;
    for (j = 0; j < ND; j++) {
      H.fill(0); for (i = 0; i < n; i++) H[10 * V[idx[i] * ND + j] + y[idx[i]]]++; L.fill(0); var nl = 0, last = -1;
      for (v = 0; v < 16; v++) {
        var m = 0; for (k = 0; k < 10; k++) m += H[10 * v + k]; if (!m) continue;
        if (last >= 0 && nl >= ml && n - nl >= ml) { var a = 0, b = 0; for (k = 0; k < 10; k++) { a += L[k] * L[k]; b += (tot[k] - L[k]) * (tot[k] - L[k]); } var s = a / nl + b / (n - nl); if (s > best.s + 1e-9) best = { s: s, f: j, t: (last + v) / 2 }; }
        for (k = 0; k < 10; k++) L[k] += H[10 * v + k]; nl += m; last = v;
      }
    }
    return best.s < 0 ? null : best;
  }
  function growDigits(V, y, idx, maxD, ml, d) {
    d = d || 0; var c = range(10).map(function () { return 0; }), n = idx.length; idx.forEach(function (i) { c[y[i]]++; }); var nd = { n: n, c: c, g: gini10(c, n), depth: d }, b = d < maxD && nd.g > 0 && n >= 2 * ml ? splitDigits(V, y, idx, ml) : null;
    if (!b) { nd.leaf = true; return nd; } nd.f = b.f; nd.t = b.t; nd.left = growDigits(V, y, idx.filter(function (i) { return V[i * ND + b.f] <= b.t; }), maxD, ml, d + 1); nd.right = growDigits(V, y, idx.filter(function (i) { return V[i * ND + b.f] > b.t; }), maxD, ml, d + 1); return nd;
  }
  function pathDigits(nd, V, i, d) { var P = [nd]; while (!nd.leaf && nd.depth < d) { nd = V[i * ND + nd.f] <= nd.t ? nd.left : nd.right; P.push(nd); } return P; }
  function accDigits(root, V, y, d) { var ok = 0; for (var i = 0; i < y.length; i++) { var P = pathDigits(root, V, i, d); if (argmax(P[P.length - 1].c) === y[i]) ok++; } return ok / y.length; }
  function leavesAt(nd, d) { return nd.leaf || nd.depth >= d ? 1 : leavesAt(nd.left, d) + leavesAt(nd.right, d); }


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
  function pc(v, k) { return isNaN(v) ? "–" : f(100 * v, k == null ? 1 : k) + "%"; }
  function sg(v, k) { return (v > 0 ? "+" : "") + f(v, k == null ? 3 : k); }
  var INK = "#1f2933", MUTED = "#7b8794", RED = "#c0392b", BLUE = "#1d4ed8", GREEN = "#16a34a", AMBER = "#d97706", PURPLE = "#7c3aed", GREY = "#9aa5b1";

  /* ---------- layout ---------- */
  var NAMES = { twelve: "Twelve points", moons: "Two moons (noisy)", xor: "XOR (four fields)", ring: "Ring around a centre", diag: "Slanted border", blobs: "Two groups", empty: "Empty: add your own" };
  function opts(L, d) { return L.map(function (q) { q = q.length ? q : [q, q]; return '<option value="' + q[0] + '"' + (String(q[0]) === String(d) ? " selected" : "") + ">" + q[1] + "</option>"; }).join(""); }
  app.innerHTML =
    '<div id="sv-steps"><div id="sv-bar"></div><div class="sv-main"><div class="sv-plotbox">' +
    '<svg id="sv-plot" viewBox="0 0 440 376" role="img" aria-label="Picture of the step"></svg><div class="st-legend" id="sv-legend"></div>' +
    '<div id="sv-ctl"></div><div class="sv-out" id="sv-out" aria-live="polite"></div></div>' +
    '<div class="sv-exp"><div id="sv-card"></div></div></div></div>' +
    '<div class="st-sec" id="sv-lab1"><h2>Grow a tree, or ask the questions yourself</h2><p>Two ways to play. <b>CART grows</b>: tap an empty place to add a point, tap a point to remove it, drag a point to move it; the tree is grown again after every change. <b>I choose the questions</b>: tap a box, choose a feature and a threshold, and try to beat CART.</p>' +
    '<div class="s2d-row"><button type="button" id="sv-mc" class="on">CART grows</button> <button type="button" id="sv-mo">I choose the questions</button></div><div class="st-cols"><div>' +
    '<svg id="sv-play" viewBox="0 0 440 390" role="img" aria-label="Plane for your own points"></svg></div><div>' +
    '<div class="s2d-row"><label>Points <select id="sv-data">' + Object.keys(NAMES).map(function (k) { return '<option value="' + k + '">' + NAMES[k] + "</option>"; }).join("") + '</select></label> <button type="button" id="sv-again">Reset</button></div>' +
    '<div id="sv-cart"><div class="s2d-row"><span class="s2d-label">Tap adds</span><button type="button" id="sv-cp" class="on">blue</button><button type="button" id="sv-cm">red</button></div>' +
    '<div class="s2d-row"><label>Depth <select id="sv-d">' + opts([1, 2, 3, 4, 5, 6, 8, [99, "no limit"]], 3) + '</select></label> <label>smallest leaf <select id="sv-ml">' + opts([1, 2, 5, 10, 20], 1) + '</select></label></div>' +
    '<div class="s2d-row"><label>Measure <select id="sv-imp">' + opts([["gini", "Gini"], ["entropy", "entropy"], ["error", "error rate"]], "gini") + '</select></label></div>' +
    '<div class="s2d-row"><label>Prune <input type="range" id="sv-pr" min="0" max="10" step="1" value="0"> <b id="sv-prv"></b></label></div></div>' +
    '<div id="sv-own"><div class="s2d-row"><span class="s2d-label">Ask about</span><button type="button" id="sv-f0" class="on">x₁</button><button type="button" id="sv-f1">x₂</button> <label><input type="range" id="sv-t" min="0" max="100" step="1" value="50"> <b id="sv-tv"></b></label></div>' +
    '<div class="s2d-row"><button type="button" id="sv-ask">Ask this question</button> <button type="button" id="sv-best">Show the best one</button> <button type="button" id="sv-undo">Undo</button></div><div class="sv-out" id="sv-gain" aria-live="polite"></div></div>' +
    '<div class="s2d-row"><button type="button" id="sv-new">Show new points</button></div>' +
    '<div class="s2d-stats" id="sv-stat" aria-live="polite"></div></div></div><svg id="sv-ptree" viewBox="0 0 440 200" class="sv-small sv-wide" role="img" aria-label="The tree"></svg><div id="sv-roots"></div></div>' +
    '<div class="st-sec" id="sv-lab2"><h2>A digit in a dozen questions</h2><p>A tree reads a handwritten digit by asking about single pixels: is there ink at this place? Press <b>Grow</b> to grow the tree in your browser, level by level. Then draw a digit and follow the questions.</p><div class="st-cols"><div>' +
    '<div class="s2d-row"><label>images <select id="sv-dn">' + opts([500, 1000, 2000, 4000], 4000) + '</select></label> <label>depth <select id="sv-dd">' + opts([2, 4, 6, 8, 10, [99, "no limit"]], 99) + '</select></label> <label>smallest leaf <select id="sv-dl">' + opts([1, 5, 20, 50], 1) + '</select></label></div>' +
    '<div class="s2d-row"><button type="button" id="sv-learn">▶ Grow</button><button type="button" id="sv-forget">Forget all</button></div>' +
    '<div class="s2d-stats" id="sv-dstat" aria-live="polite">Loading the images …</div><svg id="sv-dgrid" viewBox="0 0 440 250" class="sv-small" role="img" aria-label="Right answers at each depth"></svg></div><div>' +
    '<canvas id="sv-draw" width="224" height="224" class="sv-draw" aria-label="Draw a digit here"></canvas>' +
    '<div class="s2d-row" style="margin-top:8px"><button type="button" id="sv-clear">Clear</button><button type="button" id="sv-rand">Show a test image</button><button type="button" id="sv-wrong">Show a mistake</button></div>' +
    '<div class="sv-out" id="sv-dout" aria-live="polite"></div></div></div><svg id="sv-dwhy" viewBox="0 0 440 300" class="sv-small sv-wide" role="img" aria-label="The questions asked about your digit"></svg></div>';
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
  var LEG = [[BLUE, "blue (dots)"], [RED, "red (squares)"]], FN = ["x₁", "x₂", "x₃"], HR = [0, 8, 0, 8], TEN = ["#1d4ed8", "#0e7490", "#16a34a", "#65a30d", "#ca8a04", "#d97706", "#c0392b", "#be185d", "#7c3aed", "#52606d"];
  function cc(c) { return '<span class="tr-r">' + c[0] + '</span>:<span class="tr-b">' + c[1] + "</span>"; }

  /* ---------- the plane, its boxes and points ---------- */
  function pl(par, R, y, h) { var a = [], b = [], st = R[1] - R[0] > 6 ? 2 : 1, g; for (g = Math.ceil(R[0]); g <= R[1]; g += st) a.push([g, String(g).replace("-", "−")]); for (g = Math.ceil(R[2]); g <= R[3]; g += st) b.push([g, String(g).replace("-", "−")]); var A = box(par, 34, y, 396, h, R[0], R[1], R[2], R[3], a, b, "", ""); A.R = R; A.l = 34; A.r = 430; A.t = y; A.b = y + h; return A; }
  function axl(par, A) { txt(A.r - 18, A.b - 7, "x₁", { "font-size": 13, "font-weight": 700 }, par); txt(A.l + 6, A.t + 16, "x₂", { "font-size": 13, "font-weight": 700 }, par); }
  function split(B, nd) { var l = B.slice(), r = B.slice(); if (nd.f === 0) { l[1] = Math.max(B[0], Math.min(B[1], nd.t)); r[0] = l[1]; } else { l[3] = Math.max(B[2], Math.min(B[3], nd.t)); r[2] = l[3]; } return [l, r]; }
  function regions(par, A, nd, o, B, L) {   // coloured boxes, then the lines of the questions
    o = o || {}; var top = !B; B = B || A.R.slice(); L = L || []; if (nd.leaf || (o.cut && o.cut[nd.id]) || (o.d != null && nd.depth >= o.d)) { var p = nd.n ? nd.c[1] / nd.n : 0.5, hi = o.hi === nd.id; el("rect", { x: A.X(B[0]), y: A.Y(B[3]), width: Math.max(0, A.X(B[1]) - A.X(B[0])), height: Math.max(0, A.Y(B[2]) - A.Y(B[3])), fill: p === 0.5 && o.even ? "#e4e7eb" : cls(nd) ? BLUE : RED, opacity: hi ? 0.3 : 0.12 }, par); if (hi) L.push(["r", B]); }
    else { var S = split(B, nd); regions(par, A, nd.left, o, S[0], L); regions(par, A, nd.right, o, S[1], L); L.push(["l", nd, B]); }
    if (top) L.forEach(function (q) { if (q[0] === "r") el("rect", { x: A.X(q[1][0]) + 1.5, y: A.Y(q[1][3]) + 1.5, width: A.X(q[1][1]) - A.X(q[1][0]) - 3, height: A.Y(q[1][2]) - A.Y(q[1][3]) - 3, fill: "none", stroke: PURPLE, "stroke-width": 3 }, par); else qline(par, A, q[1].f, q[1].t, INK, Math.max(1, 3.2 - 0.55 * q[1].depth), q[2]); });
  }
  function qline(par, A, fe, t, col, w, B, dash) { B = B || A.R; var at = fe === 0 ? { x1: A.X(t), x2: A.X(t), y1: A.Y(B[2]), y2: A.Y(B[3]) } : { x1: A.X(B[0]), x2: A.X(B[1]), y1: A.Y(t), y2: A.Y(t) }; el("line", Object.assign(at, { stroke: col, "stroke-width": w, "stroke-dasharray": dash || "none" }), par); }
  function dots(par, A, D, o) { o = o || {}; var r = o.r || (D.X.length > 40 ? 3.8 : 6); D.X.forEach(function (x, i) { var op = o.only && o.only.indexOf(i) < 0 ? 0.18 : 1, X = A.X(x[0]), Y = A.Y(x[1]); if (x[0] < A.R[0] || x[0] > A.R[1] || x[1] < A.R[2] || x[1] > A.R[3]) return; sym(par, X, Y, D.Y[i], r, op); if (o.names) txt(X + 9, Y - 6, "(" + x[0] + ", " + x[1] + ")", { "font-size": 11, fill: MUTED }, par); }); axl(par, A); }
  function sym(par, X, Y, c, r, op) { if (c) el("circle", { cx: X, cy: Y, r: r, fill: BLUE, stroke: "#fff", "stroke-width": 1.2, opacity: op == null ? 1 : op }, par); else el("rect", { x: X - r + 0.5, y: Y - r + 0.5, width: 2 * r - 1, height: 2 * r - 1, fill: RED, stroke: "#fff", "stroke-width": 1.2, opacity: op == null ? 1 : op }, par); }

  /* ---------- the tree as a picture ---------- */
  function drawTree(par, root, o) {          // o: y, h, w, hi (id), path (ids), cut, d (depth limit), big, sub(node) second line, q(node) question
    o = o || {}; var stop = function (t) { return t.leaf || (o.cut && o.cut[t.id]) || (o.d != null && t.depth >= o.d); }, L = [], pos = [], md = 0, y0 = o.y || 0, W = o.w || 440;
    (function lay(t) { md = Math.max(md, t.depth); if (stop(t)) { L.push(t); return; } lay(t.left); lay(t.right); })(root); var n = L.length, small = n > 5, g = (W - 12) / n, xs = new Map(); L.forEach(function (t, k) { xs.set(t, 6 + g * (k + 0.5)); }); (function px(t) { if (xs.has(t)) return xs.get(t); var v = (px(t.left) + px(t.right)) / 2; xs.set(t, v); return v; })(root);
    var dy = Math.min(68, ((o.h || 200) - 40) / Math.max(1, md)), Y = function (t) { return y0 + 22 + dy * t.depth; }, on = function (t) { return o.path && o.path.indexOf(t.id) >= 0; };
    (function ln(t) { if (stop(t)) return; [t.left, t.right].forEach(function (c, k) { var h = on(t) && on(c); el("line", { x1: xs.get(t), y1: Y(t), x2: xs.get(c), y2: Y(c), stroke: h ? PURPLE : GREY, "stroke-width": h ? 3.4 : 1.4 }, par); if (!small || md <= 3) txt((xs.get(t) + xs.get(c)) / 2 + (k ? 6 : -6), (Y(t) + Y(c)) / 2 + 4, k ? "no" : "yes", { "text-anchor": k ? "start" : "end", "font-size": 11.5, fill: h ? PURPLE : MUTED }, par); ln(c); }); })(root);
    (function bx(t) {
      var s = stop(t), x = xs.get(t), y = Y(t), hi = o.hi === t.id || on(t), nar = small && (n > 8 || md > 4);
      if (nar) { if (s) sym(par, x, y, cls(t), Math.max(2.5, Math.min(6, g / 2.4))); else el("circle", { cx: x, cy: y, r: 4, fill: "#fff", stroke: hi ? PURPLE : INK, "stroke-width": hi ? 2.6 : 1.4 }, par); }
      else { var w = s ? Math.min(72, g - 4) : 86, h = 34; x = Math.max(w / 2 + 2, Math.min(W - w / 2 - 2, x)); el("rect", { x: x - w / 2, y: y - 17, width: w, height: h, rx: 6, fill: s ? (cls(t) ? "#dbeafe" : "#fde2e0") : "#fff", stroke: hi ? PURPLE : GREY, "stroke-width": hi ? 3 : 1.4 }, par); mid(x, y - 2, s ? (cls(t) ? "blue" : "red") : FN[t.f] + " ≤ " + f(t.t, 2), { "font-size": 13, "font-weight": 700, "class": "" }, par); mid(x, y + 12, o.sub ? o.sub(t) : t.c[0] + " : " + t.c[1], { "font-size": 11, fill: MUTED, "class": "" }, par); }
      if (!s) { bx(t.left); bx(t.right); }
    })(root);
    return { md: md, n: n };
  }
  function digTree() { if (!DT) DT = growDigits(DIG.V, DIG.y, range(4000), 99, 1); return DT; }
  var DT = null, DIG = null, digErr = false, rev = 1, cur = null, show = {}, idx = -1, tm = null, pick = [], ang = 0, CVR = null, RT = {}, BT = {};
  function cv() { return CVR || (CVR = crossVal()); }
  function boot(k) { if (!BT[k]) { var D = k ? bootstrap(k) : TR; BT[k] = { D: D, T: grow(D.X, D.Y, range(NTR), 99) }; } return BT[k]; }
  function treeOf(k, d) { var q = k + d; if (!RT[q]) { var S = setOf(k).tr; RT[q] = grow(S.X, S.Y, range(S.X.length), d); } return RT[q]; }
  function digWait() { height(376); mid(220, 180, digErr ? "The images could not be loaded." : "Loading the images …"); }
  function img(par, V, i, x, y, s) { gridImg(par, Array.prototype.slice.call(V, i * ND, (i + 1) * ND).map(function (v) { return v / 15; }), x, y, s, grey); }
  var MR = [-2, 3.5, -1.75, 2.25], BR = [-2.3, 2.3, -2, 2], MIX = { "6:6": [6, 6], "9:3": [9, 3], "12:0": [12, 0], "3:9": [3, 9] }, HD = { X: HX, Y: HY }, T12 = table;
  function curveBox(y, h) { return box(svg, 44, y, 386, h, 0, 1, 0, 1.04, [0, 0.25, 0.5, 0.75, 1], [0, 0.25, 0.5, 0.75, 1], "share of blue", "impurity"); }
  function impCurves(a, m) { var P = range(101).map(function (k) { return k / 100; }), c = function (p) { return [100 * (1 - p), 100 * p]; }; line(P.map(function (p) { return [a.X(p), a.Y(Math.min(p, 1 - p))]; }), AMBER, m === "e" ? 3.4 : 2, "6 4"); line(P.map(function (p) { return [a.X(p), a.Y(entropy(c(p)))]; }), GREEN, m === "h" ? 3.4 : 2); line(P.map(function (p) { return [a.X(p), a.Y(2 * p * (1 - p))]; }), PURPLE, m === "g" ? 3.4 : 2); }
  function thrPlot(y, h, fe, sel, upto) {
    var a = box(svg, 44, y, 386, h, 0, 8, 0, 0.58, range(9), [0, 0.1, 0.2, 0.3, 0.4, 0.5], "threshold", "weighted Gini of the two sides"), k = 0; el("line", { x1: 44, x2: 430, y1: a.Y(0.5), y2: a.Y(0.5), stroke: MUTED, "stroke-dasharray": "5 4" }); txt(426, a.Y(0.5) - 5, "before: 0.5", { "text-anchor": "end", fill: MUTED, "font-size": 11.5 });
    [[0, AMBER], [1, PURPLE]].forEach(function (q) { if (q[0] > fe) return; var R = table(HX, HY, range(12), q[0]); if (q[0] === fe) R = R.slice(0, Math.ceil(upto * R.length)); if (R.length > 1) line(R.map(function (r) { return [a.X(r.t), a.Y(r.w)]; }), q[1], 2.4); R.forEach(function (r) { var on = q[0] === fe && r.t === sel; el("circle", { cx: a.X(r.t), cy: a.Y(r.w), r: on ? 8 : 4.5, fill: q[1], stroke: "#fff", "stroke-width": 1.5 }); if (on) mid(a.X(r.t), a.Y(r.w) + (r.w > 0.3 ? 24 : -14), f(r.w, 4), { "font-weight": 700 }); }); });
  }
  function accPlot(y, h, xs, L, mk, xl, y0, xt) { var a = box(svg, 48, y, 382, h, xs[0], xs[xs.length - 1], y0, 1.005, xt || xs, range(Math.round((1 - y0) * 10) + 1).map(function (k) { var v = Math.round(10 * (y0 + k / 10)) / 10; return [v, pc(v, 0)]; }), xl, "right answers"); L.forEach(function (q) { line(xs.map(function (x, i) { return [a.X(x), a.Y(q[1][i])]; }), q[0], 2.6); xs.forEach(function (x, i) { el("circle", { cx: a.X(x), cy: a.Y(q[1][i]), r: x === mk ? 7 : 3, fill: q[0], stroke: "#fff" }); }); }); return a; }

  /* ---------- pictures of the steps ---------- */
  var DRAW = {
    drop: function (s) {
      height(470); var A = pl(svg, HR, 8, 220), x = HX[s.i], P = [HT], nd = HT; while (!nd.leaf) { nd = x[nd.f] <= nd.t ? nd.left : nd.right; P.push(nd); } var k = Math.min(P.length, 1 + Math.floor(rev * P.length)), at = P[k - 1]; if (rev === 1) k = P.length, at = P[k - 1];
      regions(svg, A, HT, { hi: rev === 1 ? at.id : null }); dots(svg, A, HD, {}); el("circle", { cx: A.X(x[0]), cy: A.Y(x[1]), r: 12, fill: "none", stroke: PURPLE, "stroke-width": 3.4 }); drawTree(svg, HT, { y: 250, h: 220, path: P.slice(0, k).map(function (t) { return t.id; }) });
    },
    mix: function (s) { height(420); var c = MIX[s.m], p = c[1] / 12, a; range(12).forEach(function (i) { sym(svg, 30 + 34 * i, 28, i >= c[0] ? 1 : 0, 11); }); a = curveBox(76, 294); impCurves(a); [[gini(c), PURPLE, "G"], [entropy(c), GREEN, "H"]].forEach(function (q, i) { el("circle", { cx: a.X(p), cy: a.Y(q[0]), r: 7, fill: q[1], stroke: "#fff", "stroke-width": 1.5 }); if (q[0] > 0 || !i) txt(a.X(p) + (p > 0.6 ? -11 : 11), a.Y(q[0]) + (q[0] ? 18 : -10), (q[0] ? q[2] : "G = H") + " = " + f(q[0], 3), { "font-weight": 700, "font-size": 14, fill: q[0] ? q[1] : INK, "text-anchor": p > 0.6 ? "end" : "start" }); }); },
    pairs: function (s) {
      height(420); var c = MIX[s.m], Z = 27, x0 = 74, y0 = 56, k, n = Math.floor(rev * 144 + 0.001), col = function (i) { return i >= c[0] ? 1 : 0; }; txt(74, 20, "second draw", { "font-weight": 700 }); txt(8, 50, "first", { "font-weight": 700 }); txt(8, 66, "draw", { "font-weight": 700 });
      range(12).forEach(function (i) { sym(svg, x0 + Z * (i + 0.5), 40, col(i), 7); sym(svg, x0 - 16, y0 + Z * (i + 0.5), col(i), 7); }); for (k = 0; k < 144; k++) { var i = Math.floor(k / 12), j = k % 12, d = col(i) !== col(j); el("rect", { x: x0 + Z * j, y: y0 + Z * i, width: Z - 1.5, height: Z - 1.5, rx: 3, fill: k >= n ? "#f5f7fa" : d ? PURPLE : "#d5dbe1", opacity: d && k < n ? 0.8 : 1 }); } mid(236, 404, "purple: the two labels differ", { fill: PURPLE, "font-weight": 700 });
    },
    bits: function (s) {
      height(400); var P = s.p, N = ["a", "b", "c", "d"], q = s.code, t = Math.floor(rev * 4 + 0.001), H = -P.reduce(function (u, v) { return u + v * Math.log2(v); }, 0); txt(14, 20, "share", { fill: MUTED }); txt(196, 20, "questions with this plan", { fill: MUTED }); txt(364, 20, "log₂(1/p)", { fill: MUTED });
      P.forEach(function (p, i) { var y = 34 + 52 * i; txt(14, y + 24, N[i], { "font-size": 18, "font-weight": 700 }); el("rect", { x: 36, y: y + 6, width: 140 * p / 0.7, height: 26, rx: 4, fill: TEN[2 * i] }); txt(42 + 140 * p / 0.7, y + 25, s.lab[i], { "font-size": 13 }); q[i].split("").forEach(function (b, k) { if (k >= t && rev < 1) return; el("rect", { x: 210 + 40 * k, y: y + 4, width: 36, height: 30, rx: 6, fill: b === "1" ? "#dcfce7" : "#fff", stroke: b === "1" ? GREEN : GREY, "stroke-width": 1.6 }); mid(228 + 40 * k, y + 24, b === "1" ? "yes" : "no", { "font-size": 12.5, "font-weight": 700, "class": "" }); }); txt(376, y + 25, f(-Math.log2(p), 2), { "font-size": 14, "font-weight": 700 }); });
      var a = box(svg, 130, 270, 290, 92, 0, 2.2, 0, 2, [0, 0.5, 1, 1.5, 2], [], "questions or bits, on average", ""), av = P.reduce(function (u, p, i) { return u + p * q[i].length; }, 0); [[av, AMBER, "this plan"], [H, GREEN, "entropy H"]].forEach(function (r, i) { el("rect", { x: 130, y: 278 + 40 * i, width: a.X(r[0]) - 130, height: 32, fill: r[1] }); txt(124, 299 + 40 * i, r[2], { "text-anchor": "end" }); txt(a.X(r[0]) - 6, 299 + 40 * i, f(r[0], 3), { "text-anchor": "end", "font-weight": 700, fill: "#fff", "class": "" }); });
    },
    chord: function (s) {
      height(420); var a = curveBox(76, 294), g = s.m === "g", q = function (p) { return g ? 2 * p * (1 - p) : Math.min(p, 1 - p); }, C = g ? PURPLE : AMBER; range(8).forEach(function (i) { sym(svg, 34 + 26 * i, 28, i >= 6 ? 1 : 0, 9); }); txt(256, 33, "→", { "font-size": 18 }); range(4).forEach(function (i) { sym(svg, 290 + 17 * i, 28, 0, 7); sym(svg, 375 + 17 * i, 28, i >= 2 ? 1 : 0, 7); });
      impCurves(a, s.m); el("line", { x1: a.X(0), y1: a.Y(0), x2: a.X(0.5), y2: a.Y(0.5), stroke: INK, "stroke-width": 2.4, "stroke-dasharray": "4 3" }); el("circle", { cx: a.X(0), cy: a.Y(0), r: 6, fill: C }); el("circle", { cx: a.X(0.5), cy: a.Y(q(0.5)), r: 6, fill: C }); el("circle", { cx: a.X(0.25), cy: a.Y(q(0.25)), r: 8, fill: C, stroke: "#fff", "stroke-width": 1.5 }); if (g) { arrow(svg, a.X(0.25), a.Y(0.375) + 9, a.X(0.25), a.Y(0.25) - 7, INK, 2.4); } el("circle", { cx: a.X(0.25), cy: a.Y(0.25), r: 6, fill: "#fff", stroke: INK, "stroke-width": 2.6 }); txt(a.X(0.25) - 10, a.Y(q(0.25)) - 10, "before " + f(q(0.25)), { "text-anchor": "end", "font-weight": 700, fill: C }); txt(a.X(0.25) + 12, a.Y(0.25) + 16, "after 0.25", { "font-weight": 700 });
    },
    thr: function (s) { height(478); var A = pl(svg, HR, 8, 232), R = table(HX, HY, range(12), s.f), k = rev < 1 ? Math.floor(rev * R.length) : -1, t = k >= 0 ? R[k].t : s.t, r = R.filter(function (q) { return q.t === t; })[0]; dots(svg, A, HD, {}); qline(svg, A, s.f, t, PURPLE, 3, null, "7 4"); if (s.f === 0) { txt(A.X(t) - 7, 26, r.L[0] + ":" + r.L[1], { "text-anchor": "end", "font-weight": 700, fill: PURPLE }); txt(A.X(t) + 7, 26, r.R[0] + ":" + r.R[1], { "font-weight": 700, fill: PURPLE }); } else { txt(424, A.Y(t) + 16, r.L[0] + ":" + r.L[1], { "text-anchor": "end", "font-weight": 700, fill: PURPLE }); txt(424, A.Y(t) - 7, r.R[0] + ":" + r.R[1], { "text-anchor": "end", "font-weight": 700, fill: PURPLE }); } thrPlot(286, 148, s.f, t, rev); },
    gain: function (s) {
      height(410); var imp = s.m === "g" ? gini : entropy, r = table(HX, HY, range(12), 1, imp)[3], P = imp([6, 6]), C = s.m === "g" ? PURPLE : GREEN, a = box(svg, 48, 206, 382, 150, 0, 3, 0, 1.22 * P, [], s.m === "g" ? [0, 0.25, 0.5] : [0, 0.25, 0.5, 0.75, 1], "", s.m === "g" ? "Gini impurity" : "entropy in bits"), t = Math.min(1, rev * 1.2); drawTree(svg, grow(HX, HY, range(12), 1), { y: 8, h: 116, sub: function (n) { return n.c[0] + ":" + n.c[1] + " · " + f(imp(n.c), 3); } });
      [["before", P, C], ["after", r.w, C], ["gain", P - r.w, AMBER]].forEach(function (q, i) { var h = q[1] * (i === 2 ? Math.max(0, 2 * t - 1) : t); el("rect", { x: a.X(i + 0.2), y: i === 2 ? a.Y(P) : a.Y(h), width: a.X(0.6) - a.X(0), height: a.Y(0) - a.Y(h), fill: q[2], opacity: i === 1 ? 0.6 : 1 }); mid(a.X(i + 0.5), 374, q[0], { "font-weight": 700 }); if (rev === 1) mid(a.X(i + 0.5), i === 2 ? a.Y(P - q[1]) + 18 : a.Y(q[1]) - 7, f(q[1], 4), { "font-weight": 700 }); }); if (rev === 1) el("line", { x1: a.X(1), x2: a.X(3), y1: a.Y(P), y2: a.Y(P), stroke: MUTED, "stroke-dasharray": "4 3" });
      mid(220, 398, "after = 7/12 × " + f(r.gL) + " + 5/12 × 0", { fill: MUTED });
    },
    slide: function () {
      height(400); var o = range(12).sort(function (p, q) { return HX[p][1] - HX[q][1]; }), k = rev === 1 ? 12 : Math.floor(rev * 13), W = 33, x0 = 24, L = [0, 0], a = box(svg, 48, 220, 382, 132, 0, 12, 0, 0.58, [], [0, 0.25, 0.5], "", "weighted Gini"), best = 0.5, bk = 0; txt(12, 22, "sorted once by x₂", { "font-weight": 700 });
      o.forEach(function (i, j) { if (j < k) { L[HY[i]]++; } var y = j < k ? 92 : 58; sym(svg, x0 + W * (j + 0.5), y, HY[i], 10); mid(x0 + W * (j + 0.5), 124, HX[i][1], { "font-size": 13 }); }); mid(220, 142, "value of x₂", { fill: MUTED, "font-size": 11.5 }); txt(12, 178, "left side: " + L[0] + " red, " + L[1] + " blue", { "font-weight": 700, "font-size": 15 }); txt(232, 178, "right side: " + (6 - L[0]) + " red, " + (6 - L[1]) + " blue", { "font-weight": 700, "font-size": 15 });
      var l = [0, 0], Q = []; o.forEach(function (i, j) { l[HY[i]]++; if (j < k && j < 11 && HX[o[j + 1]][1] > HX[i][1]) { var r = [6 - l[0], 6 - l[1]], w = (j + 1) / 12 * gini(l) + (11 - j) / 12 * gini(r); Q.push([a.X(j + 1), a.Y(w)]); if (w < best - 1e-12) { best = w; bk = j + 1; } } }); if (Q.length > 1) line(Q, PURPLE, 2.4); Q.forEach(function (q) { el("circle", { cx: q[0], cy: q[1], r: 5, fill: PURPLE }); }); if (bk) { el("circle", { cx: a.X(bk), cy: a.Y(best), r: 10, fill: "none", stroke: GREEN, "stroke-width": 3 }); mid(a.X(bk), a.Y(best) + 24, "best so far " + f(best, 4), { fill: GREEN, "font-weight": 700 }); } mid(239, 374, "points moved to the left side", {});
    },
    blind: function (s) {
      height(410); var four = s.k === "4", D = four ? { X: XC, Y: XCY } : setOf("xor").tr, A = pl(svg, BR, 8, 370), T = four ? grow(XC, XCY, range(4), s.dep) : treeOf("xor", s.dep); regions(svg, A, T, { even: true }); dots(svg, A, D, { r: four ? 10 : 4 });
    },
    child: function () { height(470); var A = pl(svg, HR, 8, 220), T1 = grow(HX, HY, range(12), 1), L = HT.left; regions(svg, A, T1, {}); dots(svg, A, HD, { only: L.idx, names: false }); qline(svg, A, L.f, L.t, PURPLE, 3.2, [0, 8, 0, 4.5], "7 4"); drawTree(svg, grow(HX, HY, range(12), 2), { y: 254, h: 190, hi: L.id }); },
    whole: function (s) { height(470); var A = pl(svg, HR, 8, 220), d = Math.min(3, Math.floor(rev * 4)); if (rev === 1) d = 3; regions(svg, A, HT, { d: d }); dots(svg, A, HD, {}); drawTree(svg, HT, { y: 250, h: 216, d: d }); },
    stairs: function (s) { height(410); var S = setOf("diag"), A = pl(svg, BR, 8, 370); regions(svg, A, treeOf("diag", s.dep), {}); el("line", { x1: A.X(-2), y1: A.Y(2), x2: A.X(2), y2: A.Y(-2), stroke: GREEN, "stroke-width": 2.6, "stroke-dasharray": "7 4" }); dots(svg, A, S.tr, { r: 3.6 }); },
    reg: function (s) { height(390); var T = growReg(RG, s.dep), a = box(svg, 40, 26, 390, 314, 0, 5, -0.8, 6, range(6), [0, 1, 2, 3, 4, 5, 6], "x", "y"), P = [], i, last = null; line(range(121).map(function (k) { return [a.X(k / 24), a.Y(truth(k / 24))]; }), GREY, 2.4, "6 4"); RG.forEach(function (p) { el("circle", { cx: a.X(p[0]), cy: a.Y(p[1]), r: 3.6, fill: AMBER, opacity: 0.8 }); }); (function w(nd, l, r) { if (nd.leaf) { P.push([a.X(l), a.Y(nd.m)], [a.X(r), a.Y(nd.m)]); return; } w(nd.left, l, nd.t); if (nd.depth === s.dep - 1 || s.dep < 3) el("line", { x1: a.X(nd.t), x2: a.X(nd.t), y1: 26, y2: 340, stroke: PURPLE, "stroke-dasharray": "2 4", opacity: 0.5 }); w(nd.right, nd.t, r); })(T, 0, 5); line(P, PURPLE, 3.2); },
    deep: function (s) { height(520); var A = pl(svg, MR, 8, 264), q = DACC.map(function (q) { return q.d; }); regions(svg, A, FULL, { d: s.dep }); dots(svg, A, TR, { r: 3.4 }); accPlot(318, 158, q, [[BLUE, DACC.map(function (r) { return r.tr; })], [RED, DACC.map(function (r) { return r.te; })]], s.dep, "depth limit", 0.7); },
    weak: function (s) { height(470); var A = pl(svg, HR, 8, 220), g = gTable(HT, 12), cut = {}; if (s.i > 0) cut[g[s.i].id] = 1; if (s.i === 0) cut[HT.id] = 1; regions(svg, A, HT, { cut: s.cut ? cut : null }); dots(svg, A, HD, {}); drawTree(svg, HT, { y: 250, h: 216, hi: g[s.i].id, cut: s.cut ? cut : null }); },
    price: function (s) {
      height(400); var a = box(svg, 48, 26, 382, 318, 0, 0.45, 0, 1, [0, 0.1, 0.2, 0.3, 0.4], [0, 0.2, 0.4, 0.6, 0.8, 1], "price α per leaf", "total cost R(T) + α |T|"), E = []; TREES4.forEach(function (t, i) { line([[a.X(0), a.Y(t.R)], [a.X(Math.min(0.45, (1 - t.R) / t.L)), a.Y(Math.min(1, t.R + 0.45 * t.L))]], t.col, i === 1 ? 1.8 : 2.6, i === 1 ? "5 4" : ""); });
      for (var k = 0; k <= 90; k++) { var al = k / 200; E.push([a.X(al), a.Y(Math.min.apply(null, TREES4.map(function (t) { return t.R + al * t.L; })))]); } line(E, INK, 5); el("line", { x1: a.X(s.a), x2: a.X(s.a), y1: 26, y2: 344, stroke: PURPLE, "stroke-width": 2, "stroke-dasharray": "5 3" }); var m = bestAt(s.a); TREES4.forEach(function (t) { var v = t.R + s.a * t.L; if (v <= 1) el("circle", { cx: a.X(s.a), cy: a.Y(v), r: t === m ? 8 : 5, fill: t.col, stroke: "#fff", "stroke-width": 1.5 }); });
      [["4 leaves", 0.145, 0.9], ["3 leaves", 0.292, 0.94], ["2 leaves", 0.3, 0.62], ["1 leaf", 0.108, 0.66]].forEach(function (q, i) { txt(a.X(q[1]), a.Y(q[2]), q[0], { fill: TREES4[i].col, "font-weight": 700 }); });
    },
    path: function (s) { height(520); var k = shownCut = s.anim ? Math.min(PATH.length - 1, Math.floor(rev * PATH.length)) : s.k, A = pl(svg, MR, 8, 264), p = PATH[k], al = PATH.slice(0, -1).map(function (q) { return q.leaves; }).concat([1]), a = box(svg, 48, 318, 382, 158, 31, 0, 0.45, 1.005, [30, 25, 20, 15, 10, 5, 1], [0.5, 0.6, 0.7, 0.8, 0.9, 1].map(function (v) { return [v, pc(v, 0)]; }), "leaves left after pruning", "right answers"); regions(svg, A, FULL, { cut: p.cut }); dots(svg, A, TR, { r: 3.4 }); [[BLUE, "tr"], [RED, "te"]].forEach(function (q) { line(PATH.map(function (r) { return [a.X(r.leaves), a.Y(r[q[1]])]; }), q[0], 2.6); PATH.forEach(function (r, i) { el("circle", { cx: a.X(r.leaves), cy: a.Y(r[q[1]]), r: i === k ? 7 : 3, fill: q[0], stroke: "#fff" }); }); }); },
    cv: function (s) {
      height(400); var C = cv(), n = C.A.length, a = box(svg, 48, 26, 382, 300, 0, n - 1, 0.55, 1, range(n).filter(function (i) { return i % 2 === 0 || i === n - 1; }).map(function (i) { return [i, PATH[i].leaves]; }), [0.6, 0.7, 0.8, 0.9, 1].map(function (v) { return [v, pc(v, 0)]; }), "size of the tree for this price (leaves on all 150 points)", "right answers on the part kept aside"), k = Math.floor(rev * 6); if (rev === 1) k = 6;
      C.folds.forEach(function (r, q) { if (q < k) line(r.map(function (v, i) { return [a.X(i), a.Y(v)]; }), "#c4b5fd", 1.8); }); if (k > 5) { line(C.mean.map(function (v, i) { return [a.X(i), a.Y(v)]; }), PURPLE, 4); el("circle", { cx: a.X(C.best), cy: a.Y(C.mean[C.best]), r: 9, fill: PURPLE, stroke: "#fff", "stroke-width": 2 }); mid(a.X(C.best) - 14, a.Y(C.mean[C.best]) - 16, "best average " + pc(C.mean[C.best]), { "font-weight": 700, fill: PURPLE }); if (s.te) line(PATH.slice(0, -1).map(function (p, i) { return [a.X(i), a.Y(p.te)]; }), RED, 2.6); }
    },
    boot: function (s) {
      height(410); var A = pl(svg, MR, 8, 370), i, j, k; if (s.k === "all") { for (i = 0; i < 66; i++) for (j = 0; j < 62; j++) { var x = [A.R[0] + (i + 0.5) * (A.R[1] - A.R[0]) / 66, A.R[2] + (j + 0.5) * 4 / 62], v = 0; for (k = 1; k <= 5; k++) v += predict(boot(k).T, x); el("rect", { x: 34 + 6 * i, y: A.b - (j + 1) * 370 / 62, width: 6.1, height: 370 / 62 + 0.1, fill: v === 0 ? "#f5d5d1" : v === 5 ? "#d3def9" : v < 3 ? "#e9d5ff" : "#c084fc" }); } dots(svg, A, TR, { r: 3 }); return; } var B = boot(s.k); regions(svg, A, B.T, {}); dots(svg, A, B.D, { r: 3.6 });
    },
    dpath: function (s) { if (!DIG) return digWait(); height(420); digPath(svg, DIG.U, s.i, digTree(), 99, 0, 392, rev); },
    ddeep: function (s) { if (!DIG) return digWait(); height(390); var Q = digCurve(); accPlot(26, 306, Q.d, [[BLUE, Q.tr], [RED, Q.te]], s.dep, "depth limit", 0.1, [1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21]); },
    imp: function (s) {
      height(400); if (s.v === "pix") { if (!DIG) return digWait(); var v = importance(digTree(), ND), m = Math.max.apply(null, v), z = 24; v.forEach(function (q, j) { var a = Math.sqrt(q / m); el("rect", { x: 52 + z * (j % 14), y: 20 + z * Math.floor(j / 14), width: z - 1, height: z - 1, fill: q === 0 ? "#f5f7fa" : "rgb(" + [255 - 131 * a, 255 - 197 * a, 255 - 18 * a].map(Math.round).join(",") + ")" }); }); mid(220, 382, "dark: the questions about this pixel separate well. Pale grey: never asked.", { "font-size": 12 }); return; }
      var w = noiseImp(s.v === "full" ? 99 : 2), a = box(svg, 60, 30, 370, 300, 0, 3, 0, 0.7, [], [0, 0.2, 0.4, 0.6], "", "share of the summed gains"); w.forEach(function (q, i) { var h = q * Math.min(1, rev * 1.3); el("rect", { x: a.X(i + 0.2), y: a.Y(h), width: a.X(0.6) - a.X(0), height: Math.max(1, a.Y(0) - a.Y(h)), fill: i === 2 ? AMBER : PURPLE }); mid(a.X(i + 0.5), a.Y(q) - 8, f(q, 3), { "font-weight": 700 }); mid(a.X(i + 0.5), 350, ["x₁", "x₂", "random numbers"][i], { "font-weight": 700 }); });
    },
    cut: function () { height(410); var A = pl(svg, MR, 8, 370); regions(svg, A, FULL, { cut: PATH[11].cut }); dots(svg, A, TR, { r: 3.6 }); },
  };
  var NI = {}; function noiseImp(d) { if (!NI[d]) { var D = withNoise(TR, 1); NI[d] = importance(grow(D.X, D.Y, range(NTR), d), 3); } return NI[d]; }
  var shownCut = 0, TREES4 = [{ L: 4, R: 0, col: BLUE }, { L: 3, R: 1 / 12, col: GREY }, { L: 2, R: 1 / 7, col: GREEN }, { L: 1, R: 0.5, col: AMBER }];
  function bestAt(a) { return TREES4.reduce(function (p, t) { return t.R + a * t.L < p.R + a * p.L - 1e-12 ? t : p; }, TREES4[0]); }
  var DC = null; function digCurve() { if (!DC) { var T = digTree(), d = range(21).map(function (k) { return k + 1; }); DC = { d: d, tr: d.map(function (k) { return accDigits(T, DIG.V, DIG.y, k); }), te: d.map(function (k) { return accDigits(T, DIG.U, DIG.t, k); }), L: d.map(function (k) { return leavesAt(T, k); }) }; } return DC; }
  // the questions asked about image i: the image with the asked pixels, then for every question the shares of the ten digits
  function digPath(par, V, i, T, D, y0, h, t) {
    var P = pathDigits(T, V, i, D), n = Math.max(1, Math.min(P.length, Math.ceil(t * P.length))), s = 11, last = P[n - 1]; img(par, V, i, 10, y0 + 26, s); txt(10, y0 + 18, "places asked about", { "font-weight": 700 }, par);
    P.slice(0, n).forEach(function (nd, k) { if (nd.leaf || k === P.length - 1) return; var x = 10 + s * (nd.f % 14), y = y0 + 26 + s * Math.floor(nd.f / 14), yes = V[i * ND + nd.f] > nd.t; el("rect", { x: x, y: y, width: s, height: s, fill: yes ? GREEN : AMBER, "fill-opacity": 0.45, stroke: yes ? GREEN : AMBER, "stroke-width": 2 }, par); });
    txt(10, y0 + 200, "green: enough ink", { fill: GREEN, "font-weight": 700, "font-size": 12 }, par); txt(10, y0 + 216, "amber: too little", { fill: AMBER, "font-weight": 700, "font-size": 12 }, par); txt(10, y0 + 244, "answer: " + argmax(last.c), { "font-size": 20, "font-weight": 700, fill: PURPLE }, par); txt(10, y0 + 264, (last.leaf || n === P.length) ? "leaf with " + last.n + " image" + (last.n > 1 ? "s" : "") : "still " + last.n + " images", { fill: MUTED }, par);
    txt(184, y0 + 18, "digits left after each question", { "font-weight": 700 }, par); var rh = Math.min(22, (h - 30) / P.length); P.slice(0, n).forEach(function (nd, k) { var x = 214, y = y0 + 26 + rh * k; txt(208, y + rh / 2 + 4, k ? k : "0", { "text-anchor": "end", "font-size": 11, fill: MUTED }, par); nd.c.forEach(function (c, q) { if (!c) return; var w = 216 * c / nd.n; el("rect", { x: x, y: y, width: w, height: rh - 2, fill: TEN[q] }, par); if (w > 11) mid(x + w / 2, y + rh / 2 + 3, q, { "font-size": 10.5, fill: "#fff", "font-weight": 700, "class": "" }, par); x += w; }); });
    return P;
  }
  function draw() { wipe(svg); DRAW[show.d](show); legend(show.leg); }


  /* ---------- the steps ---------- */
  var PT = [[1, "(2, 3)"], [8, "(5, 3)"], [4, "(5, 6)"]], MX = [["6:6", "6 red, 6 blue"], ["9:3", "9 : 3"], ["12:0", "12 : 0"], ["3:9", "3 : 9"]], PLAN = { d: { p: [0.5, 0.25, 0.125, 0.125], code: ["1", "01", "001", "000"], lab: ["1/2", "1/4", "1/8", "1/8"] }, e: { p: [0.25, 0.25, 0.25, 0.25], code: ["11", "10", "01", "00"], lab: ["1/4", "1/4", "1/4", "1/4"] }, u: { p: [0.7, 0.1, 0.1, 0.1], code: ["1", "01", "001", "000"], lab: ["0.7", "0.1", "0.1", "0.1"] } };
  var thrPick = { 0: 1.5, 1: 4.5 };
  function thrTable(fe) { var R = table(HX, HY, range(12), fe); return tbl(["question", "left", "right", "G left", "G right", "weighted"], R.map(function (r) { return ['<button type="button" class="tr-row" data-thr="' + fe + ":" + r.t + '">' + FN[fe] + " ≤ " + r.t + "</button>", cc(r.L), cc(r.R), f(r.gL), f(r.gR), "<b>" + r.w.toFixed(4) + "</b>"]; }), [R.map(function (r) { return r.t; }).indexOf(thrPick[fe])]); }
  function thrTex(fe) { var s = table(HX, HY, range(12), fe).filter(function (r) { return r.t === thrPick[fe]; })[0], nl = s.L[0] + s.L[1], nr = 12 - nl; return ["\\begin{aligned} G_L &= 1 - \\left(\\tfrac{" + s.L[0] + "}{" + nl + "}\\right)^2 - \\left(\\tfrac{" + s.L[1] + "}{" + nl + "}\\right)^2 = " + f(s.gL, 5) + " \\\\ G_R &= 1 - \\left(\\tfrac{" + s.R[0] + "}{" + nr + "}\\right)^2 - \\left(\\tfrac{" + s.R[1] + "}{" + nr + "}\\right)^2 = " + f(s.gR, 5) + " \\end{aligned}", "\\tfrac{" + nl + "}{12} \\cdot " + f(s.gL, 5) + " + \\tfrac{" + nr + "}{12} \\cdot " + f(s.gR, 5) + " = " + f(s.w, 4)]; }
  function code(s) { return '<pre class="sv-code">' + s + "</pre>"; }
  var AG = function (s) { return { again: s || "▶ Play again" }; };
  function getSteps() {
    return [
      { phase: "i", title: "Ask, answer, ask again", ctl: [{ label: "Point", vals: PT, def: 1 }, AG("▶ Ask again")], show: function (i) { return { d: "drop", i: i, anim: 3200, leg: LEG.concat([[PURPLE, "the path of the point"]]) }; },
        text: "A decision tree classifies the way a doctor often reasons: one yes/no question at a time. Every question compares <b>one</b> feature with <b>one</b> number. “Yes” leads to the left, “no” to the right. The last box, a <b>leaf</b>, gives the answer. Choose a point and watch its way down. Each leaf belongs to one box in the plane.", read: function (i) { var x = HX[i], nd = HT, s = []; while (!nd.leaf) { var y = x[nd.f] <= nd.t; s.push(FN[nd.f] + " = " + x[nd.f] + (y ? " ≤ " : " > ") + nd.t + ": " + (y ? "yes" : "no")); nd = y ? nd.left : nd.right; } return s.join("; ") + ". Answer: <b>" + (cls(nd) ? "blue" : "red") + "</b>."; },
        after: "The next steps show where the questions come from." },
      { phase: "i", title: "How mixed is a group?", ctl: [{ label: "Mix", vals: MX, def: "6:6" }], show: function (m) { return { d: "mix", m: m, leg: [[PURPLE, "Gini impurity G"], [GREEN, "entropy H (bits)"], [AMBER, "error rate"]] }; },
        text: "A good question leaves each side as <b>pure</b> as possible. So we need a number for how mixed a group is. The two usual ones are the <b>Gini impurity</b> and the <b>entropy</b>. Both are 0 when all labels agree and largest for an even mix. Try the four mixes.",
        texf: function (m) { var c = MIX[m]; return ["\\begin{aligned} G &= 1 - \\left(\\tfrac{" + c[0] + "}{12}\\right)^2 - \\left(\\tfrac{" + c[1] + "}{12}\\right)^2 = " + f(gini(c), 4) + " \\\\ H &= -\\sum_k p_k \\log_2 p_k = " + f(entropy(c), 4) + " \\end{aligned}"]; } },
      { phase: "i", title: "Gini: draw two labels", ctl: [{ label: "Mix", vals: MX, def: "6:6" }, AG("▶ Draw again")], show: function (m) { return { d: "pairs", m: m, anim: 1800, leg: [[PURPLE, "the labels differ"], ["#d5dbe1", "the labels agree"]] }; },
        text: "What does the Gini number mean? Draw a label from the group, put it back and draw again. $G$ is the probability that the two labels <b>differ</b>. The picture shows all $12 \\cdot 12 = 144$ equally likely pairs.", texf: function (m) { var c = MIX[m], n = 2 * c[0] * c[1]; return ["G = \\frac{\\text{pairs that differ}}{\\text{all pairs}} = \\frac{2 \\cdot " + c[0] + " \\cdot " + c[1] + "}{144} = \\frac{" + n + "}{144} = " + f(n / 144, 4)]; }, after: "The two grey blocks are the pairs red–red and blue–blue; their shares are $p_{\\text{red}}^2$ and $p_{\\text{blue}}^2$. That is where the formula $1 - \\sum_k p_k^2$ comes from." },
      { phase: "i", title: "Entropy: count the questions", ctl: [{ label: "Shares", vals: [["d", "½, ¼, ⅛, ⅛"], ["e", "four times ¼"], ["u", "0.7 and three times 0.1"]], def: "d" }, AG()], show: function (k) { return Object.assign({ d: "bits", anim: 1600, leg: [[AMBER, "average number of questions"], [GREEN, "entropy"]] }, PLAN[k]); },
        text: "Somebody has drawn one of four letters. You may ask yes/no questions to find it. A letter with the share $p$ needs about $\\log_2(1/p)$ questions, so ask about frequent letters first. The average is the <b>entropy</b>: the number of bits that are still missing.", texf: function (k) { return [k === "d" ? "H = \\tfrac12 \\cdot 1 + \\tfrac14 \\cdot 2 + \\tfrac18 \\cdot 3 + \\tfrac18 \\cdot 3 = 1.75" : k === "e" ? "H = 4 \\cdot \\tfrac14 \\cdot 2 = 2" : "\\begin{aligned} H &= 0.7 \\cdot 0.515 + 0.3 \\cdot 3.322 = 1.357 \\\\ & 0.7 \\cdot 1 + 0.1 \\cdot (2 + 3 + 3) = 1.5 \\end{aligned}"]; },
        after: "When the shares are ½, ¼, ⅛, …, whole questions reach the entropy exactly. Otherwise the best plan needs a little more, but never a full question more. (Example from <i>Dive into Deep Learning</i>.)" },
      { phase: "i", title: "Why not simply count mistakes?", ctl: [{ label: "Measure", vals: [["e", "error rate"], ["g", "Gini"]], def: "e" }], show: function (m) { return { d: "chord", m: m, leg: [[PURPLE, "Gini"], [GREEN, "entropy"], [AMBER, "error rate"]] }; },
        text: "Take a group of 6 red and 2 blue. A question splits it into 4 red and a group of 2 red, 2 blue. One side is pure now: clear progress. But the <b>error rate</b> does not see it.", texf: function (m) { return m === "e" ? ["\\tfrac28 = 0.25 \\;\\to\\; \\tfrac48 \\cdot 0 + \\tfrac48 \\cdot \\tfrac12 = 0.25"] : ["0.375 \\;\\to\\; \\tfrac48 \\cdot 0 + \\tfrac48 \\cdot 0.5 = 0.25"]; },
        after: "The value after a split always lies on the dashed line between the two sides. The Gini curve bends, so the line lies below it and the split is rewarded. The error rate is straight there, and the line lies on it." },
      { phase: "s", title: "Try every threshold of x₁", ctl: [AG("▶ Try all again")], show: function () { return { d: "thr", f: 0, t: thrPick[0], anim: 2600, leg: LEG.concat([[AMBER, "x₁: weighted Gini"]]) }; }, texf: function () { return thrTex(0); },
        text: "Now find the first question for the twelve points. The algorithm <b>CART</b> simply tries everything: every threshold half-way between two neighbouring values of $x_1$. For each it counts both sides, computes their Gini impurities and weights them by size. Tap a row of the table.", html: thrTable(0), after: "Even the best threshold, $x_1 \\le 1.5$, only reaches 0.4545. Along $x_1$ the colours are mixed everywhere." },
      { phase: "s", title: "…and every threshold of x₂", ctl: [AG("▶ Try all again")], show: function () { return { d: "thr", f: 1, t: thrPick[1], anim: 2600, leg: LEG.concat([[AMBER, "x₁"], [PURPLE, "x₂: weighted Gini"]]) }; }, texf: function () { return thrTex(1); },
        text: "Along $x_2$ the picture is different. The threshold 4.5 leaves 6 red and 1 blue below, and 5 blue above. The upper side is pure. The weighted Gini 0.1429 is the smallest of all twelve candidates, so this is the first question of the tree.", html: thrTable(1) },
      { phase: "s", title: "What the question gains", ctl: [{ label: "Measure", vals: [["g", "Gini"], ["h", "entropy"]], def: "g" }, AG()], show: function (m) { return { d: "gain", m: m, anim: 1500, leg: [[m === "g" ? PURPLE : GREEN, "impurity"], [AMBER, "gain"]] }; },
        text: "The <b>gain</b> of a question is the impurity before minus the weighted impurity after. With entropy it is called the <b>information gain</b>: the number of bits that the answer tells us about the label. Both measures choose the same question here.", texf: function (m) { return m === "g" ? ["\\Delta G = 0.5 - \\tfrac{7}{12} \\cdot 0.2449 = 0.3571", "\\Delta G = 2 \\cdot \\tfrac{7}{12} \\cdot \\tfrac{5}{12} \\left(\\tfrac17 - 1\\right)^2 = 0.3571"] : ["\\Delta H = 1 - \\tfrac{7}{12} \\cdot 0.59167 = 0.6549 \\text{ bits}"]; },
        after: "For two classes there is a short form of the Gini gain: $2\\,\\frac{n_L}{n}\\frac{n_R}{n}(p_L - p_R)^2$, where $p$ is the share of blue on each side. It is a square, so no question can ever make things worse." },
      { phase: "s", title: "Sort once, then slide", ctl: [AG()], show: { d: "slide", anim: 6500, leg: LEG.concat([[PURPLE, "weighted Gini"], [GREEN, "best so far"]]) },
        text: "Counting both sides again for every threshold would be slow. The trick: sort the points <b>once</b> by the feature. Then move them one by one from the right side to the left. Each move changes two counts, and the new Gini follows at once.", tex: ["O(n \\log n) \\text{ to sort} \\; + \\; O(n) \\text{ to slide}"], after: "With $d$ features a node costs $O(d\\,n\\log n)$. That is why a tree on thousands of points grows in a moment." },
      { phase: "s", title: "The blind spot: XOR", ctl: [{ label: "Points", vals: [["4", "four corners"], ["150", "150 points"]], def: "4" }, { label: "Depth", vals: [1, 2, 3, 4, 5, 6].map(function (v) { return [v, v]; }), def: 1 }], show: function (k, d) { return { d: "blind", k: k, dep: d, leg: LEG }; },
        text: "CART looks only <b>one</b> question ahead. In the XOR pattern no first question helps: both sides stay half red, half blue, and the gain is 0. Yet two questions in a row solve it. So a gain of 0 must not stop the tree.", read: function (k, d) { if (k === "4") { var t = grow(XC, XCY, range(4), d); return "Gain of the first question: <b>0</b>. With depth " + Math.min(d, 2) + ": " + nLeaves(t) + " leaves, " + Math.round(4 * acc(t, { X: XC, Y: XCY })) + " of 4 right."; } var T = treeOf("xor", d), S = setOf("xor"), b = table(S.tr.X, S.tr.Y, range(150), T.f).filter(function (r) { return r.t === T.t; })[0]; return "First question " + FN[T.f] + " ≤ " + f(T.t, 2) + ", gain only " + f(T.g - b.w, 3) + ". Depth " + d + ": " + nLeaves(T) + " leaves, " + pc(acc(T, S.tr)) + " of the points and " + pc(acc(T, S.te)) + " of 1,000 new points right."; },
        after: "With 150 points the greedy search starts with a useless cut at the edge and grows 13 leaves in the end. Four well-chosen boxes would do." },
      { phase: "g", title: "The same search again", show: { d: "child", leg: LEG.concat([[PURPLE, "the next question"]]) }, text: "The upper side is pure: it becomes a leaf. The lower side still holds 6 red and 1 blue point. CART repeats exactly the same search with <b>these seven points only</b>. The best question is now $x_1 \\le 2.5$.", tex: ["\\tfrac27 \\cdot 0.5 + \\tfrac57 \\cdot 0 = 0.1429"],
        html: (function () { var L = HT.left, R = [0, 1].map(function (q) { return table(HX, HY, L.idx, q).map(function (r) { r.f = q; return r; }); }), A = R[0].concat(R[1]); return tbl(["question", "left", "right", "weighted"], A.map(function (r) { return [FN[r.f] + " ≤ " + r.t, cc(r.L), cc(r.R), r.w.toFixed(4)]; }), [A.map(function (r) { return r.f === L.f && r.t === L.t; }).indexOf(true)]); })() },
      { phase: "g", title: "The finished tree", ctl: [AG("▶ Grow again")], show: { d: "whole", anim: 3600, leg: LEG }, text: "One more question separates the last two points. Now every leaf is pure: three questions, four leaves. scikit-learn grows exactly the same tree. You can read it as rules, and every rule is a box with sides parallel to the axes.",
        html: code("if x2 &gt; 4.5:          blue\nelse if x1 &gt; 2.5:     red\nelse if x2 &gt; 2:       blue\nelse:                 red"), tex: ["P(\\text{class } k) = \\frac{\\text{points of class } k \\text{ in the leaf}}{\\text{points in the leaf}}"] },
      { phase: "g", title: "Stairs for a slanted border", ctl: [{ label: "Depth", vals: [1, 2, 3, 4, 5, 6].map(function (v) { return [v, v]; }), def: 2 }], show: function (d) { return { d: "stairs", dep: d, leg: LEG.concat([[GREEN, "true border"]]) }; },
        text: "Every question cuts parallel to an axis. A slanted border needs a <b>staircase</b>, and each step costs a question. A linear model would need one line here.", read: function (d) { var T = treeOf("diag", d), S = setOf("diag"); return nLeaves(T) + " leaves: <b>" + pc(acc(T, S.tr)) + "</b> of 200 points and <b>" + pc(acc(T, S.te)) + "</b> of 1,000 new points right."; }, after: "A new feature $x_1 + x_2$ would make this problem trivial: one question. Good features help trees, too." },
      { phase: "g", title: "Trees that predict numbers", ctl: [{ label: "Depth", vals: [0, 1, 2, 3, 4, 5, 6, 8].map(function (v) { return [v, v]; }), def: 2 }], show: function (d) { return { d: "reg", dep: d, leg: [[AMBER, "60 noisy points"], [GREY, "true curve"], [PURPLE, "tree"]] }; },
        text: "The R in CART stands for <b>regression</b>. A leaf now predicts the <b>mean</b> of its points, and the impurity is the squared distance to that mean. CART again tries all thresholds and keeps the one with the smallest sum. The result is a curve made of steps.", tex: ["\\min_t \\; \\sum_{x_i \\le t} (y_i - \\bar y_L)^2 + \\sum_{x_i > t} (y_i - \\bar y_R)^2"], read: function (d) { var T = growReg(RG, d), L = 0, S = 0; (function w(n) { if (n.leaf) { L++; S += n.sse; } else { w(n.left); w(n.right); } })(T); return L + (L > 1 ? " steps" : " step") + ". Average distance to the points: <b>" + f(Math.sqrt(S / 60), 2) + "</b>, to the true curve: <b>" + f(rmse(T), 2) + "</b> (root mean square)."; },
        after: "More depth always comes closer to the points. It does not always come closer to the true curve. (Curve $2\\sin x + x$ from <i>Dive into Deep Learning</i>.)" },
      { phase: "g", title: "Deeper is not better", ctl: [{ label: "Depth limit", vals: DACC.map(function (q) { return [q.d, q.d]; }), def: 3 }], show: function (d) { return { d: "deep", dep: d, leg: LEG.concat([[BLUE, "below: training points"], [RED, "1,000 new points"]]) }; },
        text: "Now 150 noisy points of two half-moons. Without a limit the tree reaches depth " + FULLD + " with " + nLeaves(FULL) + " leaves. It classifies every training point correctly and carves thin slivers around single points. New points show that it has learned the noise.", read: function (d) { var q = DACC[d - 1]; return "Depth " + d + ": " + q.L + " leaves, <b>" + pc(q.tr) + "</b> of the training points and <b>" + pc(q.te) + "</b> of the new points right."; }, after: "A small tree wins here. Other brakes work in the same way: a smallest leaf size, a smallest gain, a largest number of leaves." },
      { phase: "p", title: "The weakest link", ctl: [{ label: "Branch", vals: gTable(HT, 12).map(function (q, i) { return [i, FN[q.node.f] + " ≤ " + q.node.t]; }), def: 1 }, { label: "", vals: [[0, "keep it"], [1, "cut it off"]], def: 0 }], show: function (i, c) { return { d: "weak", i: i, cut: c, leg: LEG.concat([[PURPLE, "the branch"]]) }; },
        text: "Another way: grow the full tree, then cut back the branches that bring little. Cutting a branch at node $t$ raises the impurity and saves leaves. The rise <b>per saved leaf</b> is the number $g(t)$. The branch with the smallest $g$ is the <b>weakest link</b> and goes first.", texf: function (i) { var q = gTable(HT, 12)[i]; return ["g(t) = \\frac{R(t) - R(T_t)}{|T_t| - 1} = \\frac{" + f(q.Rt, 4) + " - " + f(q.RT, 4) + "}{" + q.L + " - 1} = " + f(q.g, 4)]; },
        html: tbl(["branch at", "points", "R(t)", "R(Tₜ)", "leaves", "g(t)"], gTable(HT, 12).map(function (q) { return [FN[q.node.f] + " ≤ " + q.node.t, q.node.n, f(q.Rt, 4), f(q.RT, 4), q.L, "<b>" + f(q.g, 4) + "</b>"]; }), [1]), after: "$R(t)$ is the impurity of the node as a leaf, times its share of the points. The branch at $x_1 \\le 2.5$ holds two questions, and both go at once." },
      { phase: "p", title: "A price for every leaf", ctl: [{ label: "Price α", vals: [[0, "0"], [0.03, "0.03"], [0.05, "0.05"], [1 / 14, "1/14 ≈ 0.0714"], [0.1, "0.1"], [0.2, "0.2"], [5 / 14, "5/14 ≈ 0.3571"], [0.4, "0.4"]], def: 0.05 }], show: function (a) { return { d: "price", a: a, leg: [[INK, "cheapest tree"], [PURPLE, "your price"]] }; },
        text: "The same idea with a price: every leaf costs $\\alpha$. Each tree is a straight line. It starts at its impurity $R(T)$ and rises by its number of leaves. The black line shows the cheapest tree for each price.", texf: function (a) { return ["\\begin{aligned}" + TREES4.map(function (t) { return t.L + (t.L > 1 ? "\\text{ leaves: } &" : "\\text{ leaf: } &") + (t.L === 3 ? "\\tfrac{1}{12}" : t.L === 2 ? "\\tfrac{1}{7}" : f(t.R, 4)) + " + " + (a === 1 / 14 ? "\\tfrac{1}{14}" : a === 5 / 14 ? "\\tfrac{5}{14}" : a) + " \\cdot " + t.L + (Math.abs(1e4 * (t.R + a * t.L) - Math.round(1e4 * (t.R + a * t.L))) < 1e-6 ? " = " : " \\approx ") + f(t.R + a * t.L, 4); }).join(" \\\\ ") + "\\end{aligned}"]; },
        read: function (a) { var m = bestAt(a); return a === 1 / 14 || a === 5 / 14 ? "Here two trees cost the same: this is a value of g." : "Cheapest at this price: the tree with <b>" + m.L + (m.L > 1 ? " leaves" : " leaf") + "</b>."; }, after: "The lines cross at $\\alpha = \\tfrac{1}{14} \\approx 0.0714$ and $\\tfrac{5}{14} \\approx 0.3571$, the values $g$ of the weakest links. The tree with 3 leaves is never the cheapest." },
      { phase: "p", title: "The pruning path", ctl: [{ label: "Leaves", vals: PATH.map(function (p, i) { return [i, p.leaves]; }), def: 11 }, AG("▶ Prune step by step")], show: function (k) { return { d: "path", k: k, anim: replay ? 7500 : 0, done: function () { sync(PATH.length - 1); }, leg: LEG.concat([[BLUE, "below: training points"], [RED, "1,000 new points"]]) }; },
        text: "Cut the weakest link, compute all $g$ again, cut the next one. This gives a sequence of ever smaller trees: the <b>pruning path</b>. For the moons it has " + PATH.length + " trees, from " + PATH[0].leaves + " leaves down to 1. Each tree is the best one for a range of prices.", read: function () { var p = PATH[shownCut]; return "Price α = " + f(p.alpha, 4) + ": <b>" + p.leaves + "</b> " + (p.leaves > 1 ? "leaves" : "leaf") + ", " + pc(p.tr) + " of the training points and <b>" + pc(p.te) + "</b> of the new points right."; } },
      { phase: "p", title: "Let the data choose the price", ctl: [{ label: "", vals: [[0, "only cross-validation"], [1, "compare with new points"]], def: 0 }, AG()], show: function (t) { return { d: "cv", te: t, anim: replay || !t ? 3000 : 0, leg: [["#c4b5fd", "five rounds"], [PURPLE, "their average"]].concat(t ? [[RED, "1,000 new points"]] : []) }; },
        text: "The new points must not choose the tree; in real life you do not have them. <b>Cross-validation</b> uses the training points alone. Cut them into five parts. Five times, grow and prune a tree on four parts and grade it on the fifth. Take the price with the best average.", read: function () { var C = cv(), p = PATH[C.best]; return "Chosen price: α = " + f(C.A[C.best], 4) + ". On all 150 points this gives <b>" + p.leaves + " leaves</b>, and " + pc(p.te) + " of the new points are right. The full tree reaches " + pc(PATH[0].te) + "."; }, after: "One round grades with only 30 points, so single curves jump. The average is steadier." },
      { phase: "w", title: "A nervous model", ctl: [{ label: "Sample", vals: [[0, "original"], [1, 1], [2, 2], [3, 3], [4, 4], [5, 5], ["all", "vote of 1–5"]], def: 1 }], show: function (k) { return { d: "boot", k: k, leg: LEG.concat(k === "all" ? [["#e9d5ff", "trees disagree, most say red"], ["#c084fc", "trees disagree, most say blue"]] : []) }; },
        text: "Draw 150 points from the 150 training points, <b>with</b> repetition. Some points appear twice, others are missing. Then grow a full tree again. Small changes in the data can change an early question, and with it everything below.", read: function (k) { if (k === "all") { var ok = 0; TE.X.forEach(function (x, i) { var v = 0; for (var q = 1; q <= 5; q++) v += predict(boot(q).T, x); if ((v > 2 ? 1 : 0) === TE.Y[i]) ok++; }); return "The vote of the five trees: <b>" + pc(ok / 1000) + "</b> of the new points right."; } var T = boot(k).T; return "First question: <b>" + FN[T.f] + " ≤ " + f(T.t, 2) + "</b>; " + nLeaves(T) + " leaves; " + pc(acc(T, TE)) + " of the new points right."; }, after: "Statisticians call this high variance. The cure is to let many trees vote: random forests (03-13)." },
      { phase: "w", title: "Read a digit in a dozen questions", ctl: [{ label: "Test image", vals: [[0, "a 7"], [2, "a 1"], [4, "a 4"], [3, "a 0"], [1, "a 2 (mistake)"], [8, "a 5 (mistake)"]], def: 0 }, AG("▶ Ask again")], show: function (i) { return { d: "dpath", i: i, anim: 3000 }; },
        text: "Now 4,000 handwritten digits with 14 × 14 pixels. Every question asks about <b>one pixel</b>: is there more ink than the threshold? The coloured bars show which digits are left among the training images after each answer.", read: function (i) { if (!DIG) return ""; var P = pathDigits(digTree(), DIG.U, i, 99), k = argmax(P[P.length - 1].c); return "After <b>" + (P.length - 1) + "</b> questions the answer is <b>" + k + "</b>" + (k === DIG.t[i] ? ", which is right." : ". It is a " + DIG.t[i] + "."); }, after: "The tree looks at about a dozen of the 196 pixels. One stroke in an unusual place can send the image down the wrong branch." },
      { phase: "w", title: "How deep for digits?", ctl: [{ label: "Depth", vals: [1, 2, 4, 6, 8, 10, 12, 16, 21].map(function (v) { return [v, v]; }), def: 8 }], show: function (d) { return { d: "ddeep", dep: d, leg: [[BLUE, "4,000 training images"], [RED, "1,000 test images"]] }; },
        text: "With ten classes the tree needs at least four questions in a row, and really many more. Here the test curve rises and then stays almost flat. It hardly falls, unlike the curve of the moons: the digits overlap much less. But the gap to the training images is wide.", read: function (d) { if (!DIG) return ""; var Q = digCurve(); return "Depth " + d + ": " + Q.L[d - 1] + " leaves, <b>" + pc(Q.tr[d - 1]) + "</b> of the training and <b>" + pc(Q.te[d - 1]) + "</b> of the test images right."; }, after: "About 75% is modest. The linear SVM of 03-10 is clearly better on the same images, and hundreds of trees together will be better still (03-13)." },
      { phase: "w", title: "Which questions matter?", ctl: [{ label: "Show", vals: [["pix", "pixels of the digits"], ["full", "moons + random numbers, full tree"], ["cut", "…, depth 2"]], def: "pix" }, AG()], show: function (v) { return { d: "imp", v: v, anim: v === "pix" ? 0 : 1000, leg: v === "pix" ? [[PURPLE, "important"]] : [[PURPLE, "real features"], [AMBER, "random numbers"]] }; },
        text: "Add up the gains of all questions about one feature, weighted by the points that reach them, and divide by the total. This is the <b>importance</b> of the feature. For digits, the middle of the image matters most, and most pixels near the edge are never asked.", texf: function (v) { return v === "pix" ? [] : ["\\text{importance}_j = \\frac{\\sum_{t \\text{ asks } j} n_t\\, \\Delta G_t}{\\sum_t n_t\\, \\Delta G_t}"]; }, read: function (v) { if (v === "pix") { if (!DIG) return ""; var z = importance(digTree(), ND).filter(function (q) { return q === 0; }).length; return "<b>" + z + "</b> of 196 pixels are never asked."; } var w = noiseImp(v === "full" ? 99 : 2); return "The random numbers get <b>" + pc(w[2]) + "</b> of the importance."; },
        after: "A warning: give the moons a third feature made of random numbers. A full tree uses it, too, because deep down it finds chance patterns. Importance describes the tree, not the world." },
      { phase: "w", title: "In practice", show: { d: "cut", leg: LEG.concat([[INK, "the pruned tree with 4 leaves"]]) }, text: "Trees need no scaling, because a threshold does not care about units. They mix numbers and categories, and a small tree can be read aloud. Their weak points are stairs, nervousness and only fair accuracy. Always limit or prune a single tree.",
        html: code("from sklearn.tree import DecisionTreeClassifier, export_text\nfrom sklearn.model_selection import GridSearchCV\n\npath = DecisionTreeClassifier(random_state=0) \\\n       .cost_complexity_pruning_path(X, y)\nsearch = GridSearchCV(DecisionTreeClassifier(random_state=0),\n                      {'ccp_alpha': path.ccp_alphas[:-1]}, cv=5)\nsearch.fit(X, y)\nprint(export_text(search.best_estimator_))") },
    ];
  }

  /* ---------- running a step ---------- */
  function sync(v) { pick[0] = v; $("#sv-ctl").querySelectorAll('[data-z="0"]').forEach(function (b) { b.classList.toggle("on", String(cur.ctl[0].vals[+b.getAttribute("data-k")][0]) === String(v)); }); }   // the buttons follow an animation that has ended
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
    if (!card.querySelector(".st-lbl")) { var l = document.createElement("div"); l.className = "st-lbl st-dyn"; l.textContent = "Formula, with the numbers filled in"; card.insertBefore(l, a); }
    T.forEach(function (t) { var d = U.tex(t); d.classList.add("st-dyn"); card.insertBefore(d, a); }); U.fitTex(card);
  }
  $("#sv-ctl").addEventListener("click", function (ev) { var b = ev.target.closest("button"), k; if (!b) return; stepper.stop(); k = b.getAttribute("data-k"); replay = k === "again"; if (!replay) { var z = +b.getAttribute("data-z"); pick[z] = cur.ctl[z].vals[+k][0]; if (cur.on) cur.on(pick[z]); } texCard(); apply(); replay = false; });
  var replay = false;
  stepper = Stepper({
    bar: $("#sv-bar"), card: $("#sv-card"), phases: [{ key: "i", label: "1 · Impurity" }, { key: "s", label: "2 · One split" }, { key: "g", label: "3 · Growing" }, { key: "p", label: "4 · Pruning" }, { key: "w", label: "5 · At work" }], getSteps: getSteps, playMs: 7000,
    onStep: function (i, s) { if (i !== idx || !cur) { pick = (s.ctl || []).map(function (c) { return c.vals ? c.def : null; }); } idx = i; cur = s; texCard(); apply(); },
  });

  $("#sv-card").addEventListener("click", function (ev) { var b = ev.target.closest("[data-thr]"); if (!b) return; var q = b.getAttribute("data-thr").split(":"); thrPick[+q[0]] = +q[1]; quiet = true; stepper.stop(); stepper.refresh(); quiet = false; });


  /* ---------- "Grow a tree, or ask the questions yourself" ---------- */
  var play = $("#sv-play"), T = { d: "moons", X: [], Y: [], cls: 1, nw: false, own: false, tree: null }, PA = null, grab = null, OWN = { root: null, sel: 0, f: 0, hist: [], n: 0 };
  var IMPS = { gini: gini, entropy: entropy, error: errRate };
  function rect0() { return T.d === "twelve" ? HR : T.d === "moons" ? MR : T.d === "blobs" ? [-3, 3, -3.1, 2.7] : BR; }
  function setData(d) { if (!NAMES[d]) d = "moons"; T.d = d; $("#sv-data").value = d; var D = d === "empty" ? { X: [], Y: [] } : d === "twelve" ? HD : setOf(d).tr; T.X = D.X.map(function (x) { return x.slice(); }); T.Y = D.Y.slice(); ownStart(); solveT(); }
  function newPts() { return T.d === "empty" || T.d === "twelve" ? null : setOf(T.d).te; }
  function finish(par, tr, cut) {
    if (T.nw && newPts()) { var N = newPts(); N.X.forEach(function (x, i) { if (i % 3 || x[0] < PA.R[0] || x[0] > PA.R[1] || x[1] < PA.R[2] || x[1] > PA.R[3]) return; el("circle", { cx: PA.X(x[0]), cy: PA.Y(x[1]), r: 2.2, fill: N.Y[i] ? BLUE : RED, opacity: 0.7 }, play); }); }
    dots(play, PA, T, { r: T.X.length > 40 ? 4 : 6 }); var P = $("#sv-ptree"), deep = 0; wipe(P); (function w(t) { if (t.leaf || (cut && cut[t.id])) { deep = Math.max(deep, t.depth); return; } w(t.left); w(t.right); })(tr); var h = 48 + Math.min(deep, 3) * 62 + Math.max(0, deep - 3) * 22; P.setAttribute("viewBox", "0 0 440 " + h); drawTree(P, tr, { h: h, cut: cut, hi: T.own ? OWN.sel : null }); P.style.display = "";
  }
  function solveT() {
    wipe(play); PA = pl(play, rect0(), 8, 356); $("#sv-cart").style.display = T.own ? "none" : ""; $("#sv-own").style.display = T.own ? "" : "none"; $("#sv-mc").classList.toggle("on", !T.own); $("#sv-mo").classList.toggle("on", T.own); $("#sv-roots").innerHTML = ""; if (!T.X.length) { $("#sv-stat").textContent = T.own ? "There are no points yet. Choose “CART grows” to add some." : "Add some points."; $("#sv-gain").textContent = $("#sv-tv").textContent = ""; $("#sv-ask").disabled = $("#sv-best").disabled = $("#sv-undo").disabled = true; $("#sv-ptree").style.display = "none"; axl(play, PA); return; } if (T.own) return solveOwn();
    var o = { imp: IMPS[$("#sv-imp").value], minLeaf: +$("#sv-ml").value }, n = T.X.length, tr = T.tree = grow(T.X, T.Y, range(n), +$("#sv-d").value, 0, null, o), P = ccpPath(tr, n), R = $("#sv-pr"); R.max = P.length - 1; if (+R.value > P.length - 1) R.value = P.length - 1; var p = P[+R.value], N = newPts();
    $("#sv-prv").textContent = +R.value ? R.value + " cut" + (+R.value > 1 ? "s" : "") + ", α = " + f(p.alpha, 4) : "no"; regions(play, PA, tr, { cut: p.cut, even: true }); finish(play, tr, p.cut);
    $("#sv-stat").innerHTML = n + (n > 1 ? " points (" : " point (") + cc(counts(T.Y, range(n))) + "), " + { gini: "Gini", entropy: "entropy", error: "error rate" }[$("#sv-imp").value] + " " + f(tr.g) + ". The tree has <b>" + p.leaves + "</b> " + (p.leaves > 1 ? "leaves" : "leaf") + ": <b>" + pc(acc(tr, T, p.cut)) + "</b> of the points right." + (N ? " New points from the original source: <b>" + pc(acc(tr, N, p.cut)) + "</b> right (1,000 points)." : "");
    if (!tr.g) { $("#sv-roots").innerHTML = '<div class="sv-out">All points have the same class: there is nothing to ask.</div>'; return; } var best = [0, 1].map(function (q) { var r = table(T.X, T.Y, range(n), q, o.imp).filter(function (r) { return Math.min(r.L[0] + r.L[1], r.R[0] + r.R[1]) >= o.minLeaf; }); return r.length ? r.reduce(function (a, b) { return b.w < a.w - 1e-12 ? b : a; }) : null; }); $("#sv-roots").innerHTML = '<div class="sv-out">The best first question of each feature:</div>' + tbl(["feature", "threshold", "left", "right", "weighted"], best.map(function (r, q) { return r ? [FN[q], f(r.t, 3), cc(r.L), cc(r.R), f(r.w, 4)] : [FN[q], "–", "–", "–", "–"]; }));
  }
  // your own questions
  function mkLeaf(idx, d) { var c = counts(T.Y, idx); return { id: OWN.n++, n: idx.length, c: c, g: gini(c), depth: d, idx: idx, leaf: true }; }
  function ownStart() { OWN = { root: null, sel: 0, f: OWN.f, hist: [], n: 0 }; if (T.X.length) OWN.root = mkLeaf(range(T.X.length), 0); mid0(); }
  function find(nd, id, B) { B = B || rect0(); if (nd.id === id) return { nd: nd, B: B }; if (nd.leaf) return null; var S = split(B, nd); return find(nd.left, id, S[0]) || find(nd.right, id, S[1]); }
  function curT() { var q = find(OWN.root, OWN.sel), a = q.B[2 * OWN.f], b = q.B[2 * OWN.f + 1]; return a + (b - a) * +$("#sv-t").value / 100; }
  function mid0() { $("#sv-t").value = 50; }
  function sides(nd, fe, t) { var L = nd.idx.filter(function (i) { return T.X[i][fe] <= t; }), R = nd.idx.filter(function (i) { return T.X[i][fe] > t; }), cl = counts(T.Y, L), cr = counts(T.Y, R); return { L: L, R: R, cl: cl, cr: cr, gain: L.length && R.length ? nd.g - L.length / nd.n * gini(cl) - R.length / nd.n * gini(cr) : 0 }; }
  function sameSize(root, k) {             // CART grown one question at a time, always where the gain is largest, up to k leaves
    var F = [root], cut = {}, g = function (t) { return t.leaf ? -1 : t.n * t.g - t.left.n * t.left.g - t.right.n * t.right.g; }; cut[root.id] = 1; while (F.length < k) { var b = F.reduce(function (a, t) { return g(t) > g(a) + 1e-12 ? t : a; }); if (b.leaf) break; delete cut[b.id]; F.splice(F.indexOf(b), 1, b.left, b.right); cut[b.left.id] = cut[b.right.id] = 1; } return { cut: cut, leaves: F.length };
  }
  function solveOwn() {
    var q = find(OWN.root, OWN.sel), t = curT(), s = sides(q.nd, OWN.f, t), b = q.nd.g > 0 ? bestSplit(T.X, T.Y, q.nd.idx) : null, n = T.X.length, N = newPts(), k = nLeaves(OWN.root), C = grow(T.X, T.Y, range(n), 99), c = sameSize(C, k);
    regions(play, PA, OWN.root, { hi: OWN.sel, even: true }); qline(play, PA, OWN.f, t, AMBER, 3, q.B, "7 4"); finish(play, OWN.root, null); $("#sv-tv").textContent = FN[OWN.f] + " ≤ " + f(t, 2); $("#sv-f0").classList.toggle("on", OWN.f === 0); $("#sv-f1").classList.toggle("on", OWN.f === 1);
    $("#sv-ask").disabled = !s.L.length || !s.R.length; $("#sv-best").disabled = !b; $("#sv-undo").disabled = !OWN.hist.length;
    $("#sv-gain").innerHTML = "This box holds " + cc(q.nd.c) + " points. Your question: left " + cc(s.cl) + ", right " + cc(s.cr) + ", gain <b>" + f(s.gain, 4) + "</b>." + (b ? " Largest possible gain here: " + f(q.nd.g - b.w, 4) + "." : q.nd.g > 0 ? " All points of this box lie at the same place: no question can separate them." : " It is pure: nothing to ask.");
    $("#sv-stat").innerHTML = "Your tree: <b>" + k + "</b> " + (k > 1 ? "leaves" : "leaf") + ", <b>" + pc(acc(OWN.root, T)) + "</b> of the points right" + (N ? ", <b>" + pc(acc(OWN.root, N)) + "</b> of 1,000 new points" : "") + ".<br>CART with " + c.leaves + (c.leaves > 1 ? " leaves" : " leaf") + ": " + pc(acc(C, T, c.cut)) + (N ? ", " + pc(acc(C, N, c.cut)) + " of the new points" : "") + ".";
  }
  $("#sv-f0").addEventListener("click", function () { OWN.f = 0; mid0(); solveT(); }); $("#sv-f1").addEventListener("click", function () { OWN.f = 1; mid0(); solveT(); }); $("#sv-t").addEventListener("input", function () { if (OWN.root) solveT(); });
  $("#sv-ask").addEventListener("click", function () { var nd = find(OWN.root, OWN.sel).nd, t = curT(), s = sides(nd, OWN.f, t); if (!s.L.length || !s.R.length) return; nd.leaf = false; nd.f = OWN.f; nd.t = t; nd.left = mkLeaf(s.L, nd.depth + 1); nd.right = mkLeaf(s.R, nd.depth + 1); OWN.hist.push(nd.id); OWN.sel = nd.left.g >= nd.right.g ? nd.left.id : nd.right.id; mid0(); solveT(); });
  $("#sv-best").addEventListener("click", function () { var q = find(OWN.root, OWN.sel), b = bestSplit(T.X, T.Y, q.nd.idx); OWN.f = b.f; var r = $("#sv-t"), a = q.B[2 * b.f], z = q.B[2 * b.f + 1]; r.step = "any"; r.value = 100 * (b.t - a) / (z - a); solveT(); });
  $("#sv-undo").addEventListener("click", function () { var id = OWN.hist.pop(); if (id == null) return; var nd = find(OWN.root, id).nd; nd.leaf = true; delete nd.left; delete nd.right; OWN.sel = id; mid0(); solveT(); });
  function setMode(o) { T.own = o; if (o) ownStart(); solveT(); } $("#sv-mc").addEventListener("click", function () { setMode(false); }); $("#sv-mo").addEventListener("click", function () { setMode(true); });

  function playPt(ev) { var r = play.getBoundingClientRect(), k = 440 / r.width; return [(ev.clientX - r.left) * k, (ev.clientY - r.top) * k]; }
  function near(q, P, d) { for (var i = 0; i < P.length; i++) if (Math.hypot(PA.X(P[i][0]) - q[0], PA.Y(P[i][1]) - q[1]) < d) return i; return -1; }
  function inv(q) { return [PA.R[0] + (Math.max(PA.l + 3, Math.min(PA.r - 3, q[0])) - PA.l) / (PA.r - PA.l) * (PA.R[1] - PA.R[0]), PA.R[2] + (PA.b - Math.max(PA.t + 3, Math.min(PA.b - 3, q[1]))) / (PA.b - PA.t) * (PA.R[3] - PA.R[2])]; }
  play.addEventListener("pointerdown", function (ev) {
    var q = playPt(ev), i; ev.preventDefault(); if (q[0] < PA.l || q[0] > PA.r || q[1] < PA.t || q[1] > PA.b) return;
    if (T.own) { if (!OWN.root) return; var x = inv(q), nd = OWN.root; while (!nd.leaf) nd = x[nd.f] <= nd.t ? nd.left : nd.right; OWN.sel = nd.id; mid0(); solveT(); return; }
    if ((i = near(q, T.X, 10)) >= 0) grab = { i: i, at: q, moved: false }; else { if (T.X.length >= 250) return; T.X.push(inv(q)); T.Y.push(T.cls); solveT(); return; } try { play.setPointerCapture(ev.pointerId); } catch (e) { /* synthetic event */ }
  });
  play.addEventListener("pointermove", function (ev) { if (!grab) return; var q = playPt(ev); if (!grab.moved && Math.hypot(q[0] - grab.at[0], q[1] - grab.at[1]) < 5) return; grab.moved = true; T.X[grab.i] = inv(q); solveT(); });
  play.addEventListener("pointerup", function () { if (grab) { if (!grab.moved) { T.X.splice(grab.i, 1); T.Y.splice(grab.i, 1); } solveT(); } grab = null; }); play.addEventListener("pointercancel", function () { grab = null; });
  function setCls(c) { T.cls = c; $("#sv-cp").classList.toggle("on", c === 1); $("#sv-cm").classList.toggle("on", c === 0); }
  $("#sv-cp").addEventListener("click", function () { setCls(1); }); $("#sv-cm").addEventListener("click", function () { setCls(0); }); $("#sv-data").addEventListener("change", function () { setData(this.value); }); $("#sv-again").addEventListener("click", function () { setData(T.d); });
  ["#sv-d", "#sv-ml", "#sv-imp"].forEach(function (s) { $(s).addEventListener("change", function () { $("#sv-pr").value = 0; solveT(); }); }); $("#sv-pr").addEventListener("input", solveT); $("#sv-new").addEventListener("click", function () { T.nw = !T.nw; this.classList.toggle("on", T.nw); solveT(); });
  if (H0.lab !== "2") { if (H0.depth) $("#sv-d").value = H0.depth; if (H0.leaf) $("#sv-ml").value = H0.leaf; if (H0.crit) $("#sv-imp").value = H0.crit; if (H0.prune) { $("#sv-pr").max = 99; $("#sv-pr").value = H0.prune; } if (H0.own) T.own = true; } setData(H0.lab !== "2" && H0.data || "moons");

  /* ---------- "A digit in a dozen questions" ---------- */
  function loadDigits() {
    var im = new Image(); im.onerror = function () { digErr = true; $("#sv-dstat").textContent = "The images could not be loaded."; };
    im.onload = function () {
      var c = document.createElement("canvas"); c.width = im.width; c.height = im.height; var x = c.getContext("2d", { willReadFrequently: true }); x.drawImage(im, 0, 0); var p = x.getImageData(0, 0, c.width, c.height).data, Y = window.SOFTMAX_DIGIT_LABELS.split("").map(Number), N = Y.length, X = new Uint8Array(N * ND);
      for (var i = 0; i < N; i++) for (var j = 0; j < ND; j++) X[i * ND + j] = Math.round(p[4 * ((Math.floor(i / 100) * 14 + Math.floor(j / 14)) * im.width + (i % 100) * 14 + j % 14)] / 17);
      DIG = { V: X.slice(0, 4000 * ND), y: Y.slice(0, 4000), U: X.slice(4000 * ND), t: Y.slice(4000) }; forget(); if (cur.phase === "w") { texCard(); apply(); }
    };
    im.src = "softmax-digits.png";
  }
  var LAB = { T: null, d: 0, D: 0, tr: [], te: [], L: [], done: false }, ltm = null, pad = $("#sv-draw"), pctx = pad.getContext("2d", { willReadFrequently: true }), padX = null, padY = -1, pen = null;
  function forget() { clearTimeout(ltm); LAB = { T: null, d: 0, D: 0, tr: [], te: [], L: [], done: false }; drawLab(); }
  function train() { if (!DIG) return; forget(); var n = +$("#sv-dn").value, V = DIG.V.subarray(0, n * ND), y = DIG.y.slice(0, n); LAB.T = growDigits(V, y, range(n), +$("#sv-dd").value, +$("#sv-dl").value); LAB.D = Math.max(1, depthOf(LAB.T)); (function tick() { LAB.d++; LAB.tr.push(accDigits(LAB.T, V, y, LAB.d)); LAB.te.push(accDigits(LAB.T, DIG.U, DIG.t, LAB.d)); LAB.L.push(leavesAt(LAB.T, LAB.d)); LAB.done = LAB.d >= LAB.D; drawLab(); if (!LAB.done) ltm = setTimeout(tick, 220); })(); }
  function drawLab() {
    if (!DIG) return; var s = $("#sv-dgrid"), k = LAB.d; wipe(s); s.style.display = k ? "" : "none"; $("#sv-dstat").innerHTML = !k ? "Nothing learned yet. Press <b>▶ Grow</b>." : "Level <b>" + k + "</b> of " + LAB.D + ": <b>" + LAB.L[k - 1] + "</b> leaves, <b>" + pc(LAB.tr[k - 1]) + "</b> of the training images and <b>" + pc(LAB.te[k - 1]) + "</b> of 1,000 test images right.";
    if (k) { var a = box(s, 44, 24, 386, 184, 0, Math.max(LAB.D, 4), 0, 1, range(Math.max(LAB.D, 4) + 1).filter(function (v) { return v % (LAB.D > 12 ? 4 : 2) === 0; }), [[0, "0%"], [0.5, "50%"], [1, "100%"]], "questions in a row", "right answers: training (blue), test (red)"); [[LAB.tr, BLUE], [LAB.te, RED]].forEach(function (q) { var P = q[0].map(function (v, i) { return [a.X(i + 1), a.Y(v)]; }); if (P.length > 1) line(P, q[1], 2.6, null, s); P.forEach(function (p) { el("circle", { cx: p[0], cy: p[1], r: 3, fill: q[1] }, s); }); }); } drawAnswer();
  }
  function drawAnswer() {
    var o = $("#sv-dout"), w = $("#sv-dwhy"), ok = padX && LAB.done; wipe(w); w.style.display = ok ? "" : "none"; if (!padX) { o.textContent = "Draw one large digit with the mouse or a finger."; return; } if (!ok) { o.innerHTML = LAB.T ? "Growing …" : "Nothing learned yet. Press <b>▶ Grow</b>."; return; }
    var h = 292, P; w.setAttribute("viewBox", "0 0 440 " + Math.max(h, 40 + 18 * pathDigits(LAB.T, padX, 0, 99).length)); P = digPath(w, padX, 0, LAB.T, 99, 0, Math.max(h, 40 + 18 * pathDigits(LAB.T, padX, 0, 99).length) - 6, 1); var c = P[P.length - 1].c, k = argmax(c); o.innerHTML = "The answer is <b>" + k + "</b>" + (padY >= 0 ? (padY === k ? " (right)" : " (wrong: it is a " + padY + ")") : "") + ", after <b>" + (P.length - 1) + "</b> questions.";
  }
  function clearPad() { pctx.fillStyle = "#000"; pctx.fillRect(0, 0, 224, 224); padX = null; padY = -1; drawAnswer(); }
  function fromPad() { var d = pctx.getImageData(0, 0, 224, 224).data, p = new Float64Array(224 * 224); for (var i = 0; i < p.length; i++) p[i] = d[4 * i] / 255; padX = Array.prototype.map.call(prep(p, 224), Math.round); }
  function showTest(i) { padY = DIG.t[i]; padX = DIG.U.slice(i * ND, (i + 1) * ND); for (var j = 0; j < ND; j++) { var g = Math.round(17 * padX[j]); pctx.fillStyle = "rgb(" + g + "," + g + "," + g + ")"; pctx.fillRect((j % 14) * 16, Math.floor(j / 14) * 16, 16, 16); } drawAnswer(); }
  function padPt(ev) { var r = pad.getBoundingClientRect(); return [(ev.clientX - r.left) / r.width * 224, (ev.clientY - r.top) / r.height * 224]; }
  function ink(p) { pctx.strokeStyle = "#fff"; pctx.lineWidth = 18; pctx.lineCap = pctx.lineJoin = "round"; pctx.beginPath(); pctx.moveTo(pen[0], pen[1]); pctx.lineTo(p[0], p[1] + 0.01); pctx.stroke(); pen = p; fromPad(); drawAnswer(); }
  pad.addEventListener("pointerdown", function (ev) { ev.preventDefault(); if (padY >= 0) clearPad(); try { pad.setPointerCapture(ev.pointerId); } catch (e) { /* synthetic event */ } pen = padPt(ev); ink(pen); });
  pad.addEventListener("pointermove", function (ev) { if (pen) ink(padPt(ev)); }); ["pointerup", "pointercancel"].forEach(function (n) { pad.addEventListener(n, function () { pen = null; }); });


  $("#sv-learn").addEventListener("click", train); $("#sv-forget").addEventListener("click", forget); ["#sv-dn", "#sv-dd", "#sv-dl"].forEach(function (s) { $(s).addEventListener("change", forget); }); $("#sv-clear").addEventListener("click", clearPad);
  $("#sv-rand").addEventListener("click", function () { if (DIG) showTest(Math.floor(Math.random() * 1000)); });
  $("#sv-wrong").addEventListener("click", function () { if (!DIG) return; if (!LAB.done) { $("#sv-dout").textContent = "Grow the tree first."; return; } for (var s = Math.floor(Math.random() * 1000), i = 0; i < 1000; i++) { var t = (s + i) % 1000, P = pathDigits(LAB.T, DIG.U, t, 99); if (argmax(P[P.length - 1].c) !== DIG.t[t]) { showTest(t); return; } } });
  if (H0.lab === "2") { if (H0.depth) $("#sv-dd").value = H0.depth; if (H0.leaf) $("#sv-dl").value = H0.leaf; }
  clearPad(); loadDigits();
  window.TreeStepApi = { grow: grow, table: table, gini: gini, entropy: entropy, ccpPath: ccpPath, gTable: gTable, predict: predict, acc: acc, moons: moons, HX: HX, HY: HY, HT: HT, TR: TR, TE: TE, FULL: FULL, PATH: PATH, DACC: DACC, steps: getSteps, stepper: function () { return stepper; }, lab: function () { return { LAB: LAB, DIG: DIG, T: T, OWN: OWN }; } };
}
