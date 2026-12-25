/* Boosting, step by step: AdaBoost with decision stumps (2-D classification) and gradient boosting with small
 * regression trees (1-D regression). Self-written for the Hands-on AI & STEM Teaching Studio. Licence: MIT.
 * Interface idea (watching each new tree fit the remaining residuals) after Alex Rogozhnikov's
 * "Gradient Boosting explained" visualisation (reference, no code, text or graphics taken).
 * Works with mouse and touch, needs no keyboard, reads presets from the URL hash,
 * e.g. boost.html#mode=ada&data=circle&rounds=10   or   boost.html#mode=gb&data=sine&trees=20&lr=0.3&depth=2&show=3
 *
 * AdaBoost follows SAMME as in scikit-learn's AdaBoostClassifier: stumps chosen by weighted Gini impurity,
 * error ε = Σ wᵢ[miss] / Σ wᵢ, weight α = lr · ln((1 − ε)/ε), misclassified weights multiplied by e^α, then normalised.
 * Gradient boosting follows scikit-learn's GradientBoostingRegressor with squared error: F₀ = mean(y),
 * each tree is fitted to the residuals y − F (best split by the Friedman MSE improvement), F ← F + lr · tree.
 */
(function () {
  "use strict";
  var SIZE = 500;

  function rng(seed) {
    var s = seed >>> 0;
    return function () {
      s = (s + 0x6D2B79F5) >>> 0; var t = s;
      t = Math.imul(t ^ (t >>> 15), t | 1); t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  }
  function gauss(r) { var u = 1 - r(), v = r(); return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v); }
  function r2(v) { return Math.round(v * 100) / 100; }

  /* ---------- data ---------- */
  var ADA = {
    circle: { label: "Circle inside a ring", make: function (r, X, y) { for (var i = 0; i < 70; i++) { var t = 2 * Math.PI * r(), inner = i % 2 === 0, rad = inner ? 2.2 * Math.sqrt(r()) : 2.9 + 1.6 * r(); X.push([r2(rad * Math.cos(t)), r2(rad * Math.sin(t))]); y.push(inner ? 1 : 0); } } },
    diagonal: { label: "Diagonal boundary", make: function (r, X, y) { for (var i = 0; i < 70; i++) { var a = (r() * 2 - 1) * 4.5, b = (r() * 2 - 1) * 4.5; if (Math.abs(a + b) < 0.4) { i--; continue; } X.push([r2(a), r2(b)]); y.push(a + b > 0 ? 1 : 0); } } },
    xor: { label: "XOR (four corners)", make: function (r, X, y) { for (var i = 0; i < 64; i++) { var a = (r() * 2 - 1) * 4.5, b = (r() * 2 - 1) * 4.5; if (Math.abs(a) < 0.4 || Math.abs(b) < 0.4) { i--; continue; } X.push([r2(a), r2(b)]); y.push(a * b > 0 ? 1 : 0); } } },
    noisy: { label: "Two groups, a few wrong labels", make: function (r, X, y) { for (var i = 0; i < 60; i++) { var c = i % 2, a = (c ? 1.4 : -1.4) + 1.1 * gauss(r), b = (c ? 1.0 : -1.0) + 1.1 * gauss(r); X.push([r2(a), r2(b)]); y.push(i % 15 === 7 ? 1 - c : c); } } },
    empty: { label: "Empty — add your own", make: function () {} },
  };
  var GB = {
    sine: { label: "Wave", make: function (r, X) { for (var i = 0; i < 50; i++) { var x = 10 * r(); X.push([r2(x), r2(1.8 * Math.sin(0.9 * x) + 0.35 * gauss(r))]); } } },
    steps: { label: "Steps", make: function (r, X) { for (var i = 0; i < 50; i++) { var x = 10 * r(); X.push([r2(x), r2((x < 3 ? -1.5 : x < 6.5 ? 1.2 : -0.2) + 0.3 * gauss(r))]); } } },
    curve: { label: "Curve with noise", make: function (r, X) { for (var i = 0; i < 50; i++) { var x = 10 * r(); X.push([r2(x), r2(0.06 * (x - 5) * (x - 5) - 1.2 + 0.25 * x * 0.1 + 0.5 * gauss(r))]); } } },
    empty: { label: "Empty — add your own", make: function () {} },
  };

  /* ---------- AdaBoost (SAMME) with decision stumps ---------- */
  // best stump by weighted Gini impurity; returns {f, thr, left, right} (classes 0/1 predicted on each side)
  function stump(X, y, w) {
    var n = X.length, W = [0, 0];
    for (var i = 0; i < n; i++) W[y[i]] += w[i];
    var best = null, bestScore = -Infinity;
    for (var f = 0; f < 2; f++) {
      var idx = []; for (var k = 0; k < n; k++) idx.push(k);
      idx.sort(function (a, b) { return X[a][f] - X[b][f] || a - b; });
      var L = [0, 0];
      for (var p = 0; p < n - 1; p++) {
        var i0 = idx[p], i1 = idx[p + 1]; L[y[i0]] += w[i0];
        if (X[i1][f] <= X[i0][f] + 1e-7) continue;
        var R = [W[0] - L[0], W[1] - L[1]], wl = L[0] + L[1], wr = R[0] + R[1];
        if (wl <= 0 || wr <= 0) continue;
        var score = (L[0] * L[0] + L[1] * L[1]) / wl + (R[0] * R[0] + R[1] * R[1]) / wr;   // larger = lower weighted Gini
        if (score > bestScore + 1e-12) {
          var thr = (X[i0][f] + X[i1][f]) / 2; if (thr === X[i1][f]) thr = X[i0][f];
          bestScore = score; best = { f: f, thr: thr, left: L[1] > L[0] ? 1 : 0, right: R[1] > R[0] ? 1 : 0 };
        }
      }
    }
    if (!best) best = { f: 0, thr: Infinity, left: W[1] > W[0] ? 1 : 0, right: W[1] > W[0] ? 1 : 0 };
    return best;
  }
  function stumpPredict(s, x) { return x[s.f] <= s.thr ? s.left : s.right; }
  function adaboost(X, y, rounds, lr) {
    var n = X.length, w = [], out = { stumps: [], alphas: [], errors: [], weights: [] };
    for (var i = 0; i < n; i++) w.push(1 / n);
    out.weights.push(w.slice());
    for (var t = 0; t < rounds && n > 0; t++) {
      var s = stump(X, y, w), err = 0, tot = 0, miss = [];
      for (i = 0; i < n; i++) { miss.push(stumpPredict(s, X[i]) !== y[i]); tot += w[i]; if (miss[i]) err += w[i]; }
      err /= tot;
      if (err <= 0) { out.stumps.push(s); out.alphas.push(1); out.errors.push(0); out.perfect = true; break; }
      if (err >= 0.5) { out.stuck = true; break; }
      var a = lr * Math.log((1 - err) / err);
      out.stumps.push(s); out.alphas.push(a); out.errors.push(err);
      if (t < rounds - 1) {
        var sum = 0;
        for (i = 0; i < n; i++) { if (miss[i] && w[i] > 0) w[i] = Math.exp(Math.log(w[i]) + a); sum += w[i]; }
        for (i = 0; i < n; i++) w[i] /= sum;
      }
      out.weights.push(w.slice());
    }
    return out;
  }
  // score in [−1, 1]: (Σ α [h = 1] − Σ α [h = 0]) / Σ α, as scikit-learn's decision_function; predicted class 1 if > 0
  function adaScore(model, x, upto) {
    var T = upto === undefined ? model.stumps.length : Math.min(upto, model.stumps.length), s = 0, A = 0;
    for (var t = 0; t < T; t++) { var h = stumpPredict(model.stumps[t], x); s += model.alphas[t] * (h === 1 ? 1 : -1); A += model.alphas[t]; }
    return A > 0 ? s / A : 0;
  }

  /* ---------- gradient boosting (squared error) with regression trees on one feature ---------- */
  function regTree(xs, rs, idx, depth, maxDepth) {
    var n = idx.length, sum = 0, sq = 0;
    idx.forEach(function (i) { sum += rs[i]; sq += rs[i] * rs[i]; });
    var mean = sum / n, imp = sq / n - mean * mean;
    if (depth >= maxDepth || n < 2 || imp <= 2.220446049250313e-16) return { value: mean, n: n };
    var o = idx.slice().sort(function (a, b) { return xs[a] - xs[b] || a - b; });
    var best = -Infinity, bp = -1, sl = 0;
    for (var p = 0; p < n - 1; p++) {
      sl += rs[o[p]];
      if (xs[o[p + 1]] <= xs[o[p]] + 1e-7) continue;
      var nl = p + 1, nr = n - nl, diff = (sum - sl) * nl - sl * nr;   // Friedman improvement ∝ diff² / (nl · nr)
      var score = diff * diff / (nl * nr);
      if (score > best) { best = score; bp = p; }
    }
    if (bp < 0) return { value: mean, n: n };
    var thr = (xs[o[bp]] + xs[o[bp + 1]]) / 2; if (thr === xs[o[bp + 1]]) thr = xs[o[bp]];
    return { thr: thr, n: n, value: mean, left: regTree(xs, rs, o.slice(0, bp + 1), depth + 1, maxDepth), right: regTree(xs, rs, o.slice(bp + 1), depth + 1, maxDepth) };
  }
  function treePredict(t, x) { while (t.left) t = x <= t.thr ? t.left : t.right; return t.value; }
  function gbFit(X, trees, lr, depth) {
    var n = X.length, xs = X.map(function (p) { return p[0]; }), ys = X.map(function (p) { return p[1]; });
    var f0 = 0; ys.forEach(function (v) { f0 += v; }); f0 = n ? f0 / n : 0;
    var F = ys.map(function () { return f0; }), out = { f0: f0, lr: lr, trees: [], residuals: [], mse: [] }, idx = [];
    for (var i = 0; i < n; i++) idx.push(i);
    function mse() { var s = 0; for (var i = 0; i < n; i++) s += (ys[i] - F[i]) * (ys[i] - F[i]); return n ? s / n : 0; }
    out.mse.push(mse());
    for (var m = 0; m < trees && n > 0; m++) {
      var r = ys.map(function (v, i) { return v - F[i]; });
      var t = regTree(xs, r, idx, 0, depth);
      out.residuals.push(r); out.trees.push(t);
      for (i = 0; i < n; i++) F[i] += lr * treePredict(t, xs[i]);
      out.mse.push(mse());
    }
    return out;
  }
  function gbPredict(model, x, upto) {
    var T = upto === undefined ? model.trees.length : Math.min(upto, model.trees.length), v = model.f0;
    for (var t = 0; t < T; t++) v += model.lr * treePredict(model.trees[t], x);
    return v;
  }
  var API = { rng: rng, ADA: ADA, GB: GB, stump: stump, stumpPredict: stumpPredict, adaboost: adaboost, adaScore: adaScore, regTree: regTree, treePredict: treePredict, gbFit: gbFit, gbPredict: gbPredict };
  if (typeof module !== "undefined" && module.exports) { module.exports = API; return; }

  /* ---------- the page ---------- */
  function readHash() {
    var out = {}; (location.hash || "").replace(/^#/, "").split("&").forEach(function (kv) { if (!kv) return; var p = kv.split("="); out[decodeURIComponent(p[0])] = decodeURIComponent(p[1] || ""); });
    return out;
  }
  function el(tag, attrs, parent, text) {
    var e = document.createElement(tag); for (var k in attrs || {}) e.setAttribute(k, attrs[k]);
    if (text != null) e.textContent = text; if (parent) parent.appendChild(e); return e;
  }
  var RED = "#d8574a", BLUE = "#3a7fc1";

  window.BoostDemo = function () {
    var hash = readHash(), root = document.getElementById("app");
    var S = { mode: hash.mode === "gb" ? "gb" : "ada", X: [], y: [], history: [], cls: 1, rounds: Math.max(0, +hash.rounds || 0), lr: 1,
      trees: hash.trees !== undefined ? Math.max(0, Math.min(200, +hash.trees || 0)) : 10, gblr: 0.3, depth: Math.max(1, Math.min(4, +hash.depth || 1)), show: 0, timer: null };
    if (S.mode === "ada" && +hash.lr > 0) S.lr = Math.min(1, +hash.lr);
    if (S.mode === "gb" && +hash.lr > 0) S.gblr = Math.min(1, +hash.lr);
    S.show = hash.show !== undefined ? Math.max(1, +hash.show || 1) : S.trees;

    var wrap = el("div", { "class": "s2d" }, root), left = el("div", { "class": "s2d-left" }, wrap);
    var canvas = el("canvas", { width: SIZE, height: SIZE, "class": "s2d-canvas", "aria-label": "Data plane: tap to add a point" }, left);
    var hint = el("div", { "class": "s2d-hint" }, left);
    var side = el("div", { "class": "s2d-side" }, wrap), ctx = canvas.getContext("2d");

    var rm = el("div", { "class": "s2d-row" }, side); el("label", { "class": "s2d-label", "for": "b-mode" }, rm, "Method");
    var modeSel = el("select", { id: "b-mode" }, rm);
    el("option", { value: "ada" }, modeSel, "AdaBoost (classification)"); el("option", { value: "gb" }, modeSel, "Gradient boosting (regression)");
    modeSel.value = S.mode;
    modeSel.addEventListener("change", function () { S.mode = modeSel.value; showControls(); fillData(); loadPreset(dataSel.value); });
    var rd = el("div", { "class": "s2d-row" }, side); el("label", { "class": "s2d-label", "for": "b-data" }, rd, "Data");
    var dataSel = el("select", { id: "b-data" }, rd);
    dataSel.addEventListener("change", function () { loadPreset(dataSel.value); });
    function fillData() { dataSel.innerHTML = ""; var P = S.mode === "ada" ? ADA : GB; Object.keys(P).forEach(function (k) { el("option", { value: k }, dataSel, P[k].label); }); }

    function slider(parent, id, label, min, max, step, val, show, on) {
      var r = el("div", { "class": "s2d-row s2d-ctrl" }, parent); el("label", { "class": "s2d-label", "for": id }, r, label);
      var i = el("input", { id: id, type: "range", min: min, max: max, step: step }, r); i.value = val; var v = el("span", { "class": "s2d-val" }, r, show(+val));
      i.addEventListener("input", function () { v.textContent = show(+i.value); on(+i.value); }); return { input: i, val: v, row: r, set: function (x) { i.value = x; v.textContent = show(+x); } };
    }
    // AdaBoost controls
    var ada = el("div", {}, side);
    var rc = el("div", { "class": "s2d-row" }, ada); el("span", { "class": "s2d-label" }, rc, "Adds:");
    var bR = el("button", { type: "button", "class": "s2d-cls" }, rc); el("span", { "class": "s2d-dot", style: "background:" + RED }, bR); bR.appendChild(document.createTextNode(" class 0"));
    var bB = el("button", { type: "button", "class": "s2d-cls" }, rc); el("span", { "class": "s2d-dot", style: "background:" + BLUE }, bB); bB.appendChild(document.createTextNode(" class 1"));
    function clsUI() { bR.classList.toggle("on", S.cls === 0); bB.classList.toggle("on", S.cls === 1); }
    bR.addEventListener("click", function () { S.cls = 0; clsUI(); }); bB.addEventListener("click", function () { S.cls = 1; clsUI(); });
    var sLr = slider(ada, "b-lr", "Learning rate", 0.1, 1, 0.05, S.lr, function (v) { return v.toFixed(2); }, function (v) { S.lr = v; draw(); });
    var ra = el("div", { "class": "s2d-row" }, ada);
    var bAdd = el("button", { type: "button" }, ra, "Add a stump"), bBack = el("button", { type: "button" }, ra, "Remove last"), bRun = el("button", { type: "button" }, ra, "Run to 50"), bZero = el("button", { type: "button" }, ra, "Restart");
    bAdd.addEventListener("click", function () { stop(); S.rounds = Math.min(200, S.rounds + 1); draw(); });
    bBack.addEventListener("click", function () { stop(); S.rounds = Math.max(0, S.rounds - 1); draw(); });
    bRun.addEventListener("click", function () { if (S.timer) { stop(); return; } bRun.textContent = "Pause"; S.timer = setInterval(function () { if (S.rounds >= 50 || S.stuck) { stop(); return; } S.rounds++; draw(); }, 350); });
    bZero.addEventListener("click", function () { stop(); S.rounds = 0; draw(); });
    function stop() { if (S.timer) clearInterval(S.timer); S.timer = null; bRun.textContent = "Run to 50"; bPlay.textContent = "Play"; }
    // gradient-boosting controls
    var gb = el("div", {}, side);
    var sT = slider(gb, "g-trees", "Trees", 0, 200, 1, S.trees, function (v) { return String(v); }, function (v) { S.trees = v; S.show = v; sShow.input.max = Math.max(1, v); sShow.set(Math.max(1, v)); draw(); });
    var sG = slider(gb, "g-lr", "Learning rate", 0.01, 1, 0.01, S.gblr, function (v) { return v.toFixed(2); }, function (v) { S.gblr = v; draw(); });
    var sD = slider(gb, "g-depth", "Tree depth", 1, 4, 1, S.depth, function (v) { return String(v); }, function (v) { S.depth = v; draw(); });
    var sShow = slider(gb, "g-show", "Show tree no.", 1, Math.max(1, S.trees), 1, Math.max(1, S.show), function (v) { return String(v); }, function (v) { S.show = v; draw(); });
    var rp = el("div", { "class": "s2d-row" }, gb), bPlay = el("button", { type: "button" }, rp, "Play");
    bPlay.addEventListener("click", function () { if (S.timer) { stop(); return; } bPlay.textContent = "Pause"; if (S.show >= S.trees) S.show = 0;
      S.timer = setInterval(function () { if (S.show >= S.trees) { stop(); return; } S.show++; sShow.set(S.show); draw(); }, 450); });

    var arw = el("div", { "class": "s2d-row" }, side);
    var bU = el("button", { type: "button" }, arw, "Undo"), bC = el("button", { type: "button" }, arw, "Clear all"), bRs = el("button", { type: "button" }, arw, "Reset data");
    bU.addEventListener("click", function () { if (S.history.length) { var h = S.history.pop(); S.X = h.X; S.y = h.y; draw(); } });
    bC.addEventListener("click", function () { snapshot(); S.X = []; S.y = []; draw(); });
    bRs.addEventListener("click", function () { loadPreset(dataSel.value); });
    var stats = el("div", { "class": "s2d-stats", "aria-live": "polite" }, side);
    var panel = el("div", { "class": "s2d-panel" }, side);

    function showControls() { ada.style.display = S.mode === "ada" ? "" : "none"; gb.style.display = S.mode === "gb" ? "" : "none";
      hint.textContent = S.mode === "ada" ? "Tap to add a point of the selected class. Point size = its current weight. Background: the ensemble's vote (stronger colour = clearer majority). Dashed line: the newest stump." :
        "Tap to add a point. Top: data and the boosted prediction F (red); grey = the prediction one tree earlier. Bottom: the residuals y − F that the selected tree tries to fit, and that tree (green)."; }
    function snapshot() { S.history.push({ X: S.X.map(function (p) { return p.slice(); }), y: S.y.slice() }); if (S.history.length > 50) S.history.shift(); }
    function loadPreset(name) { stop(); var X = [], y = [], P = S.mode === "ada" ? ADA : GB; if (!P[name]) name = Object.keys(P)[0]; dataSel.value = name; P[name].make(rng(41 + name.length * 9), X, y); S.X = X; S.y = y; S.history = []; draw(); }

    // coordinates: AdaBoost plane −5..5 both axes; gradient boosting x 0..10, y −3..3 in the top 300 px, residuals −3..3 below
    var TOP = 300;
    function toPx(p) { return S.mode === "ada" ? [(p[0] + 5) / 10 * SIZE, (5 - p[1]) / 10 * SIZE] : [p[0] / 10 * SIZE, (3 - p[1]) / 6 * TOP]; }
    function resPx(x, r) { return [x / 10 * SIZE, TOP + 10 + (2.5 - r) / 5 * (SIZE - TOP - 20)]; }
    function fromEvent(e) { var r = canvas.getBoundingClientRect(), u = (e.clientX - r.left) / r.width, v = (e.clientY - r.top) / r.height;
      return S.mode === "ada" ? [u * 10 - 5, 5 - v * 10] : (v * SIZE <= TOP ? [u * 10, 3 - v * SIZE / TOP * 6] : null); }

    var img = document.createElement("canvas"); img.width = img.height = 100; var ictx = img.getContext("2d");
    function draw() { if (S.mode === "ada") drawAda(); else drawGB(); }

    function drawAda() {
      var M = adaboost(S.X, S.y, S.rounds, S.lr), T = M.stumps.length, w = M.weights[M.weights.length - 1] || [];
      S.stuck = !!M.stuck || !!M.perfect;
      ctx.fillStyle = "#fafafa"; ctx.fillRect(0, 0, SIZE, SIZE);
      if (T > 0) {
        var id = ictx.createImageData(100, 100);
        for (var i = 0; i < 100; i++) for (var j = 0; j < 100; j++) {
          var sc = adaScore(M, [-5 + (j + 0.5) / 10, 5 - (i + 0.5) / 10]), k = (i * 100 + j) * 4, a = 0.12 + 0.33 * Math.abs(sc);
          var c = sc > 0 ? [58, 127, 193] : [216, 87, 74];
          id.data[k] = Math.round(250 * (1 - a) + c[0] * a); id.data[k + 1] = Math.round(250 * (1 - a) + c[1] * a); id.data[k + 2] = Math.round(250 * (1 - a) + c[2] * a); id.data[k + 3] = 255;
        }
        ictx.putImageData(id, 0, 0); ctx.imageSmoothingEnabled = false; ctx.drawImage(img, 0, 0, SIZE, SIZE);
        var s = M.stumps[T - 1];
        if (isFinite(s.thr)) {
          ctx.strokeStyle = "#111"; ctx.lineWidth = 2.5; ctx.setLineDash([8, 5]); ctx.beginPath();
          if (s.f === 0) { var a1 = toPx([s.thr, -5]), a2 = toPx([s.thr, 5]); ctx.moveTo(a1[0], a1[1]); ctx.lineTo(a2[0], a2[1]); }
          else { var b1 = toPx([-5, s.thr]), b2 = toPx([5, s.thr]); ctx.moveTo(b1[0], b1[1]); ctx.lineTo(b2[0], b2[1]); }
          ctx.stroke(); ctx.setLineDash([]);
        }
      }
      var n = S.X.length, wrong = 0;
      S.X.forEach(function (p, i) {
        var q = toPx(p), rad = n ? Math.max(2.5, Math.min(18, 5 * Math.sqrt((w[i] || 1 / n) * n))) : 5;
        var pred = T > 0 ? (adaScore(M, p) > 0 ? 1 : 0) : -1; if (pred !== -1 && pred !== S.y[i]) wrong++;
        ctx.beginPath(); ctx.arc(q[0], q[1], rad, 0, 2 * Math.PI); ctx.fillStyle = S.y[i] ? BLUE : RED; ctx.fill();
        ctx.lineWidth = pred !== -1 && pred !== S.y[i] ? 3 : 1; ctx.strokeStyle = pred !== -1 && pred !== S.y[i] ? "#111" : "#222"; ctx.stroke();
      });
      var tx = "Rounds (stumps): <b>" + T + "</b>";
      if (M.perfect) tx += " — the last stump classifies every point correctly, so boosting stops.";
      if (M.stuck) tx += " — no stump does better than chance on the weighted points, so boosting stops.";
      if (T > 0) {
        var st = M.stumps[T - 1];
        tx += "<br>Newest stump: " + (isFinite(st.thr) ? (st.f === 0 ? "x₁" : "x₂") + " ≤ " + st.thr.toFixed(3) + " → class " + st.left + ", otherwise class " + st.right + (st.left === st.right ? " (the split makes each side purer, but both sides still have the same majority)" : "") : "one class everywhere") +
          "<br>Its weighted error ε = <b>" + M.errors[T - 1].toFixed(3) + "</b>, its vote α = <b>" + M.alphas[T - 1].toFixed(3) + "</b>" +
          "<br>Ensemble: <b>" + wrong + "</b> of " + n + " training points wrong (thick outline)";
        var mx = 0; w.forEach(function (v) { mx = Math.max(mx, v); });
        tx += "<br>Largest point weight: <b>" + (mx * n).toFixed(2) + "</b> × the average";
      } else tx += "<br>Press <b>Add a stump</b>. Every point starts with the same weight 1/n.";
      stats.innerHTML = tx;
      var lines = ["round  stump              error ε   vote α"];
      M.stumps.forEach(function (s2, t) { lines.push(String(t + 1).padStart(5) + "  " + (isFinite(s2.thr) ? ((s2.f === 0 ? "x₁" : "x₂") + " ≤ " + s2.thr.toFixed(2)).padEnd(17) : "constant".padEnd(17)) + "  " + M.errors[t].toFixed(3).padStart(7) + "  " + M.alphas[t].toFixed(3).padStart(7)); });
      panel.textContent = lines.join("\n");
    }

    function drawGB() {
      var M = gbFit(S.X, S.trees, S.gblr, S.depth), T = M.trees.length, m = Math.max(1, Math.min(S.show, T));
      ctx.fillStyle = "#fafafa"; ctx.fillRect(0, 0, SIZE, SIZE);
      ctx.fillStyle = "#f1f3f6"; ctx.fillRect(0, TOP, SIZE, SIZE - TOP);
      ctx.strokeStyle = "rgba(0,0,0,0.25)"; ctx.lineWidth = 1; ctx.beginPath(); var z = toPx([0, 0]); ctx.moveTo(0, z[1]); ctx.lineTo(SIZE, z[1]);
      var z2 = resPx(0, 0); ctx.moveTo(0, z2[1]); ctx.lineTo(SIZE, z2[1]); ctx.stroke();
      ctx.fillStyle = "rgba(0,0,0,0.55)"; ctx.font = "11px sans-serif"; ctx.fillText("data y and prediction F", 6, 13); ctx.fillText("residuals y − F before tree " + (T ? m : "—") + " (dots) and that tree (green)", 6, TOP + 13);
      function curve(f, color, wd, dash) { ctx.strokeStyle = color; ctx.lineWidth = wd; ctx.setLineDash(dash || []); ctx.beginPath(); for (var i = 0; i <= 250; i++) { var x = i / 25, q = toPx([x, f(x)]); q[1] = Math.max(-5, Math.min(TOP + 5, q[1])); if (i) ctx.lineTo(q[0], q[1]); else ctx.moveTo(q[0], q[1]); } ctx.stroke(); ctx.setLineDash([]); }
      if (S.X.length) {
        if (T) curve(function (x) { return gbPredict(M, x, m - 1); }, "rgba(80,80,80,0.55)", 1.5, [5, 4]);
        curve(function (x) { return gbPredict(M, x, T ? m : 0); }, "#c0392b", 2.5);
      }
      S.X.forEach(function (p) { var q = toPx(p); ctx.beginPath(); ctx.arc(q[0], q[1], 4.5, 0, 2 * Math.PI); ctx.fillStyle = BLUE; ctx.fill(); ctx.lineWidth = 1; ctx.strokeStyle = "#1f2933"; ctx.stroke(); });
      if (T) {
        var r = M.residuals[m - 1], tr = M.trees[m - 1];
        S.X.forEach(function (p, i) { var a = resPx(p[0], 0), b = resPx(p[0], r[i]); ctx.strokeStyle = "rgba(58,127,193,0.5)"; ctx.lineWidth = 1; ctx.beginPath(); ctx.moveTo(a[0], a[1]); ctx.lineTo(b[0], b[1]); ctx.stroke(); ctx.beginPath(); ctx.arc(b[0], b[1], 3, 0, 2 * Math.PI); ctx.fillStyle = BLUE; ctx.fill(); });
        ctx.strokeStyle = "#2f8f4e"; ctx.lineWidth = 2.5; ctx.beginPath();
        for (var i = 0; i <= 500; i++) { var x = i / 50, q = resPx(x, Math.max(-2.6, Math.min(2.6, treePredict(tr, x)))); if (i) ctx.lineTo(q[0], q[1]); else ctx.moveTo(q[0], q[1]); }
        ctx.stroke();
      }
      ctx.strokeStyle = "#9aa5b1"; ctx.lineWidth = 1; ctx.beginPath(); ctx.moveTo(0, TOP); ctx.lineTo(SIZE, TOP); ctx.stroke();
      var tx = "Trees: <b>" + T + "</b> &nbsp; learning rate <b>" + S.gblr.toFixed(2) + "</b> &nbsp; depth <b>" + S.depth + "</b><br>" +
        "Start F₀ = mean of y = <b>" + M.f0.toFixed(3) + "</b><br>" +
        "Mean squared error on the data: <b>" + M.mse[0].toFixed(3) + "</b> with F₀ → <b>" + M.mse[T].toFixed(3) + "</b> after " + T + " trees";
      if (T) tx += "<br>Showing tree <b>" + m + "</b>: before it the error was <b>" + M.mse[m - 1].toFixed(3) + "</b>, after it <b>" + M.mse[m].toFixed(3) + "</b>";
      stats.innerHTML = tx;
      var lines = []; if (T) { lines.push("Tree " + m + " (fitted to the residuals; each leaf = mean residual there):"); (function walk(t, pre) { if (!t.left) { lines.push(pre + "leaf: " + t.value.toFixed(3) + "  (" + t.n + " points) → F changes by " + (S.gblr * t.value).toFixed(3)); return; } lines.push(pre + "x ≤ " + t.thr.toFixed(3) + " ?"); walk(t.left, pre + "  yes: "); walk(t.right, pre + "  no:  "); })(M.trees[m - 1], ""); }
      panel.textContent = lines.join("\n");
    }

    canvas.addEventListener("pointerdown", function (e) {
      e.preventDefault(); var w = fromEvent(e); if (!w) return;
      if (S.mode === "ada" ? Math.abs(w[0]) > 4.95 || Math.abs(w[1]) > 4.95 : w[0] < 0.02 || w[0] > 9.98) return;
      snapshot(); stop(); S.X.push([r2(w[0]), r2(w[1])]); if (S.mode === "ada") S.y.push(S.cls); draw();
    });

    clsUI(); showControls(); fillData(); loadPreset((S.mode === "ada" ? ADA : GB)[hash.data] ? hash.data : Object.keys(S.mode === "ada" ? ADA : GB)[0]);
    sT.set(S.trees); sShow.input.max = Math.max(1, S.trees); sShow.set(Math.max(1, Math.min(S.show, S.trees))); sG.set(S.gblr); sD.set(S.depth); sLr.set(S.lr);
    draw();
    window.addEventListener("hashchange", function () { location.reload(); });
    window.boostDemo = { S: S, draw: draw, API: API };
  };
})();
