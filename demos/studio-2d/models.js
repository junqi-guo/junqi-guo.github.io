/* Classifiers for the studio's "click to add points" demos.
 * Self-written for the Hands-on AI & STEM Teaching Studio. Licence: MIT.
 * Runs in the browser (window.StudioModels) and in Node (module.exports), so the
 * results can be checked against scikit-learn.
 *
 * Every model: train(X, y, K, params) where X is [[x1, x2], ...], y holds class
 * indices 0..K-1; then predict(x) returns an array of K class probabilities.
 * The predicted class is the first index with the largest probability (as numpy argmax).
 */
(function (root) {
  "use strict";

  function argmax(a) { var b = 0; for (var i = 1; i < a.length; i++) if (a[i] > a[b]) b = i; return b; }

  // Small seeded random generator (mulberry32), so forests are reproducible.
  function rng(seed) {
    var s = seed >>> 0;
    return function () {
      s = (s + 0x6D2B79F5) >>> 0;
      var t = s;
      t = Math.imul(t ^ (t >>> 15), t | 1);
      t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  }

  /* ---------- k-nearest neighbours ---------- */
  function KNN() {}
  KNN.prototype.train = function (X, y, K, p) {
    this.X = X; this.y = y; this.K = K;
    this.k = Math.max(1, Math.min(p.k || 1, X.length));
    this.metric = p.metric === "l1" ? "l1" : "l2";
  };
  // indices of the k nearest training points (ties broken by index)
  KNN.prototype.neighbours = function (x) {
    var d = new Array(this.X.length);
    for (var i = 0; i < this.X.length; i++) {
      var dx = this.X[i][0] - x[0], dy = this.X[i][1] - x[1];
      d[i] = this.metric === "l1" ? Math.abs(dx) + Math.abs(dy) : dx * dx + dy * dy;
    }
    var idx = d.map(function (_, i) { return i; });
    idx.sort(function (a, b) { return d[a] - d[b] || a - b; });
    return idx.slice(0, this.k);
  };
  KNN.prototype.predict = function (x) {
    var p = new Array(this.K).fill(0);
    if (!this.X.length) return p;
    var nb = this.neighbours(x);
    for (var i = 0; i < nb.length; i++) p[this.y[nb[i]]] += 1 / nb.length;
    return p;
  };

  /* ---------- CART decision tree (Gini impurity), as in scikit-learn ---------- */
  function gini(counts, n) { var g = 1; for (var c = 0; c < counts.length; c++) { var q = counts[c] / n; g -= q * q; } return g; }

  function buildNode(X, y, K, idx, depth, p, rand) {
    var counts = new Array(K).fill(0);
    for (var i = 0; i < idx.length; i++) counts[y[idx[i]]]++;
    var n = idx.length, node = { n: n, value: counts.map(function (c) { return c / n; }), depth: depth };
    var impurity = gini(counts, n);
    node.impurity = impurity;
    if (depth >= p.maxDepth || n < p.minSplit || impurity <= 1e-12) return node;

    // features to try at this node: all of them, or a random subset (random forests)
    var feats = [0, 1];
    if (p.maxFeatures && p.maxFeatures < 2) feats = [rand() < 0.5 ? 0 : 1];

    var best = null;
    for (var fi = 0; fi < feats.length; fi++) {
      var f = feats[fi];
      var order = idx.slice().sort(function (a, b) { return X[a][f] - X[b][f]; });
      var left = new Array(K).fill(0), right = counts.slice();
      for (var j = 0; j < n - 1; j++) {
        var c = y[order[j]]; left[c]++; right[c]--;
        var v1 = X[order[j]][f], v2 = X[order[j + 1]][f];
        if (v2 <= v1) continue;                       // no threshold between equal values
        var nl = j + 1, nr = n - nl;
        var child = (nl * gini(left, nl) + nr * gini(right, nr)) / n;
        if (best === null || child < best.child - 1e-12) best = { f: f, thr: (v1 + v2) / 2, child: child };
      }
    }
    if (best === null) return node;
    node.feature = best.f; node.threshold = best.thr;
    var L = [], R = [];
    for (var k = 0; k < n; k++) (X[idx[k]][best.f] <= best.thr ? L : R).push(idx[k]);
    node.left = buildNode(X, y, K, L, depth + 1, p, rand);
    node.right = buildNode(X, y, K, R, depth + 1, p, rand);
    return node;
  }

  function Tree() {}
  Tree.prototype.train = function (X, y, K, p, idx, rand) {
    this.K = K;
    this.p = { maxDepth: p.maxDepth || 3, minSplit: p.minSplit || 2, maxFeatures: p.maxFeatures || 2 };
    if (!idx) idx = X.map(function (_, i) { return i; });
    this.root = idx.length ? buildNode(X, y, K, idx, 0, this.p, rand || rng(1)) : null;
  };
  Tree.prototype.leaf = function (x) {
    var nd = this.root;
    while (nd && nd.left) nd = x[nd.feature] <= nd.threshold ? nd.left : nd.right;
    return nd;
  };
  Tree.prototype.predict = function (x) {
    var nd = this.leaf(x);
    return nd ? nd.value.slice() : new Array(this.K).fill(0);
  };
  // human-readable rules, e.g. for the demo's side panel
  Tree.prototype.rules = function (names, classNames, maxLines) {
    var out = [];
    (function walk(nd, pad) {
      if (!nd || out.length >= maxLines) return;
      if (!nd.left) { out.push(pad + "→ " + classNames[argmax(nd.value)] + "  (" + nd.n + " points)"); return; }
      out.push(pad + "if " + names[nd.feature] + " ≤ " + nd.threshold.toFixed(2) + ":");
      walk(nd.left, pad + "    ");
      out.push(pad + "else:");
      walk(nd.right, pad + "    ");
    })(this.root, "");
    if (out.length >= maxLines) out.push("…");
    return out;
  };
  Tree.prototype.countLeaves = function () {
    return (function c(nd) { return !nd ? 0 : !nd.left ? 1 : c(nd.left) + c(nd.right); })(this.root);
  };

  /* ---------- random forest: bootstrap samples + one random feature per split ---------- */
  function Forest() {}
  Forest.prototype.train = function (X, y, K, p) {
    this.K = K; this.trees = [];
    var rand = rng(p.seed || 7), n = X.length, m = p.trees || 10;
    for (var t = 0; t < m; t++) {
      var idx = [];
      for (var i = 0; i < n; i++) idx.push(Math.floor(rand() * n));
      var tr = new Tree();
      tr.train(X, y, K, { maxDepth: p.maxDepth || 8, minSplit: 2, maxFeatures: 1 }, idx, rand);
      this.trees.push(tr);
    }
  };
  Forest.prototype.predict = function (x) {
    var s = new Array(this.K).fill(0);
    for (var t = 0; t < this.trees.length; t++) {
      var q = this.trees[t].predict(x);
      for (var c = 0; c < this.K; c++) s[c] += q[c] / this.trees.length;
    }
    return s;
  };

  /* ---------- support vector machine: wraps Karpathy's svm.js (MIT) ---------- */
  function SVM(svmjs) { this.svmjs = svmjs; }
  SVM.prototype.train = function (X, y, K, p) {
    this.K = 2;
    this.labels = y.map(function (c) { return c === 1 ? 1 : -1; });
    this.svm = new this.svmjs.SVM();
    this.kernel = p.kernel === "linear" ? "linear" : "rbf";
    var opts = { C: p.C || 1, kernel: this.kernel, rbfsigma: p.sigma || 1, numpasses: 20, alphatol: 0 };
    this.ready = X.length >= 2 && this.labels.indexOf(1) >= 0 && this.labels.indexOf(-1) >= 0;
    if (this.ready) this.stats = this.svm.train(X, this.labels, opts);
  };
  SVM.prototype.margin = function (x) { return this.ready ? this.svm.marginOne(x) : 0; };
  SVM.prototype.predict = function (x) {
    var f = this.margin(x);
    return f > 0 ? [0, 1] : [1, 0];
  };
  SVM.prototype.supportVectors = function () {
    if (!this.ready) return [];
    var out = [];
    for (var i = 0; i < this.svm.alpha.length; i++) if (this.svm.alpha[i] > 1e-6) out.push(i);
    return out;
  };

  var api = { KNN: KNN, Tree: Tree, Forest: Forest, SVM: SVM, argmax: argmax, rng: rng };
  if (typeof module !== "undefined" && module.exports) module.exports = api; else root.StudioModels = api;
})(this);
