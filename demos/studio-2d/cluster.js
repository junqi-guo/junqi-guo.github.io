/* K-Means and DBSCAN on points you paint. Self-written for the Hands-on AI & STEM Teaching Studio. Licence: MIT.
 * Works with mouse and touch (tap = one point, drag = spray of points), needs no keyboard, and reads presets
 * from the URL hash, e.g. cluster.html#algo=kmeans&data=blobs4&k=4&init=random&seed=3&run=1
 * The algorithms follow scikit-learn: KMeans (Lloyd iterations; init "random" = k distinct data points,
 * "k-means++" = greedy k-means++ as in sklearn) and DBSCAN (eps neighbourhood includes the point itself,
 * min_samples counts it; border points join the first cluster that reaches them).
 * World coordinates run from -5 to 5 on both axes (y points up).
 */
(function () {
  "use strict";
  var SIZE = 500, GRID = 125;
  var COLORS = ["#d8574a", "#3a7fc1", "#e5a228", "#3f9e5a", "#8a5cc2", "#1aa3a3", "#d4699e", "#7a6a52"];
  function light(hex, f) {
    var n = parseInt(hex.slice(1), 16), c = [n >> 16, (n >> 8) & 255, n & 255];
    return c.map(function (v) { return Math.round(v + (255 - v) * f); });
  }
  var LIGHT = COLORS.map(function (c) { return light(c, 0.72); });

  /* ---------- seeded random numbers (mulberry32, as in models.js) ---------- */
  function rng(seed) {
    var s = seed >>> 0;
    return function () {
      s = (s + 0x6D2B79F5) >>> 0; var t = s;
      t = Math.imul(t ^ (t >>> 15), t | 1); t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  }
  function gauss(r) { var u = 1 - r(), v = r(); return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v); }
  function blob(r, X, n, cx, cy, sx, sy) { for (var i = 0; i < n; i++) X.push([cx + sx * gauss(r), cy + (sy == null ? sx : sy) * gauss(r)]); }

  var PRESETS = {
    blobs3: { label: "Three round groups", make: function (r, X) { blob(r, X, 40, -2.3, 1.8, 0.7); blob(r, X, 40, 2.2, 1.9, 0.7); blob(r, X, 40, 0, -2.2, 0.7); } },
    blobs4: { label: "Four round groups", make: function (r, X) { blob(r, X, 30, -2.6, 2.4, 0.55); blob(r, X, 30, -2.0, -2.5, 0.55); blob(r, X, 30, 2.4, 2.6, 0.55); blob(r, X, 30, 2.6, -2.2, 0.55); } },
    uneven: { label: "Big group + small group", make: function (r, X) { blob(r, X, 90, -1.4, 0, 1.25); blob(r, X, 20, 2.6, 0.4, 0.35); } },
    stretched: { label: "Stretched groups", make: function (r, X) {
      for (var c = 0; c < 3; c++) for (var i = 0; i < 40; i++) { var a = 2.2 * gauss(r), b = 0.28 * gauss(r); X.push([0.8 * a + b - 0.6, 0.55 * a - b + (c - 1) * 2.4]); } } },
    moons: { label: "Two moons", make: function (r, X) {
      for (var i = 0; i < 120; i++) { var t = Math.PI * r(), c = i % 2, x = c ? 1 - Math.cos(t) : Math.cos(t), z = c ? 0.5 - Math.sin(t) : Math.sin(t);
        X.push([2.6 * (x - 0.5) + 0.22 * gauss(r), 2.6 * (z - 0.25) + 0.22 * gauss(r)]); } } },
    rings: { label: "Ring around a centre", make: function (r, X) {
      for (var i = 0; i < 130; i++) { var t = 2 * Math.PI * r(), inner = i < 45, rad = (inner ? 1.0 : 3.4) + 0.2 * gauss(r); X.push([rad * Math.cos(t), rad * Math.sin(t)]); } } },
    noisy: { label: "Three groups + noise", make: function (r, X) {
      blob(r, X, 35, -2.3, 1.8, 0.55); blob(r, X, 35, 2.2, 1.9, 0.55); blob(r, X, 35, 0, -2.2, 0.55);
      for (var i = 0; i < 25; i++) X.push([(r() * 2 - 1) * 4.6, (r() * 2 - 1) * 4.6]); } },
    empty: { label: "Empty — paint your own", make: function () {} },
  };

  /* ---------- the algorithms (pure functions, also used by the tests) ---------- */
  function d2(a, b) { var dx = a[0] - b[0], dy = a[1] - b[1]; return dx * dx + dy * dy; }

  // k distinct data points chosen at random ("random" init) or k-means++ seeding
  function initCentres(X, k, method, seed) {
    var r = rng(seed * 7919 + 17), n = X.length, C = [];
    if (!n) return C;
    k = Math.min(k, n);
    if (method === "random") {
      var idx = []; for (var i = 0; i < n; i++) idx.push(i);
      for (var j = 0; j < k; j++) { var m = j + Math.floor(r() * (n - j)); var t = idx[j]; idx[j] = idx[m]; idx[m] = t; C.push(X[idx[j]].slice()); }
      return C;
    }
    // greedy k-means++ (as scikit-learn): 2 + floor(ln k) candidates per step, keep the one that lowers the potential most
    var trials = 2 + Math.floor(Math.log(k));
    C.push(X[Math.floor(r() * n)].slice());
    var closest = X.map(function (x) { return d2(x, C[0]); });
    for (var c = 1; c < k; c++) {
      var pot = closest.reduce(function (s, v) { return s + v; }, 0), best = null, bestPot = Infinity, bestD = null;
      for (var t2 = 0; t2 < trials; t2++) {
        var u = r() * pot, acc = 0, cand = n - 1;
        for (var q = 0; q < n; q++) { acc += closest[q]; if (acc >= u) { cand = q; break; } }
        var dnew = X.map(function (x, q2) { return Math.min(closest[q2], d2(x, X[cand])); });
        var pnew = dnew.reduce(function (s, v) { return s + v; }, 0);
        if (pnew < bestPot) { bestPot = pnew; best = cand; bestD = dnew; }
      }
      C.push(X[best].slice()); closest = bestD;
    }
    return C;
  }
  function assign(X, C) {
    return X.map(function (x) { var b = 0, bd = Infinity; for (var j = 0; j < C.length; j++) { var d = d2(x, C[j]); if (d < bd) { bd = d; b = j; } } return b; });
  }
  function updateCentres(X, labels, C) {
    var s = C.map(function () { return [0, 0, 0]; });
    X.forEach(function (x, i) { var a = s[labels[i]]; a[0] += x[0]; a[1] += x[1]; a[2]++; });
    return C.map(function (c, j) { return s[j][2] ? [s[j][0] / s[j][2], s[j][1] / s[j][2]] : c.slice(); });   // an empty cluster keeps its centre
  }
  function inertia(X, labels, C) { var s = 0; X.forEach(function (x, i) { s += d2(x, C[labels[i]]); }); return s; }

  // labels: -1 = noise; kind: 2 core, 1 border, 0 noise
  function dbscan(X, eps, minPts) {
    var n = X.length, e2 = eps * eps, nb = [], core = [], labels = [], kind = [];
    for (var i = 0; i < n; i++) { var l = []; for (var j = 0; j < n; j++) if (d2(X[i], X[j]) <= e2) l.push(j); nb.push(l); core.push(l.length >= minPts); labels.push(-1); }
    var cl = 0;
    for (var s = 0; s < n; s++) {
      if (labels[s] !== -1 || !core[s]) continue;
      var stack = [s]; labels[s] = cl;
      while (stack.length) {
        var p = stack.pop();
        if (!core[p]) continue;
        nb[p].forEach(function (q) { if (labels[q] === -1) { labels[q] = cl; if (core[q]) stack.push(q); } });
      }
      cl++;
    }
    for (var t = 0; t < n; t++) kind.push(core[t] ? 2 : labels[t] >= 0 ? 1 : 0);
    return { labels: labels, kind: kind, clusters: cl };
  }

  var ALG = { initCentres: initCentres, assign: assign, updateCentres: updateCentres, inertia: inertia, dbscan: dbscan, rng: rng, PRESETS: PRESETS };
  if (typeof module !== "undefined" && module.exports) { module.exports = ALG; return; }
  window.ClusterAlgorithms = ALG;

  /* ---------- the page ---------- */
  function readHash() {
    var out = {}; (location.hash || "").replace(/^#/, "").split("&").forEach(function (kv) { if (!kv) return; var p = kv.split("="); out[decodeURIComponent(p[0])] = decodeURIComponent(p[1] || ""); });
    return out;
  }
  function el(tag, attrs, parent, text) {
    var e = document.createElement(tag); for (var k in attrs || {}) e.setAttribute(k, attrs[k]);
    if (text != null) e.textContent = text; if (parent) parent.appendChild(e); return e;
  }

  window.ClusterDemo = function () {
    var hash = readHash();
    var root = document.getElementById("app");
    var S = { X: [], history: [], algo: hash.algo === "dbscan" ? "dbscan" : "kmeans",
      k: +(hash.k || 3), init: hash.init === "random" ? "random" : "k-means++", seed: +(hash.seed || 1),
      eps: +(hash.eps || 0.6), minPts: +(hash.minpts || 5), circles: hash.circles === "1",
      C: [], labels: null, trail: [], iter: 0, nextPhase: "assign", converged: false, db: null };

    var wrap = el("div", { "class": "s2d" }, root);
    var left = el("div", { "class": "s2d-left" }, wrap);
    var canvas = el("canvas", { width: SIZE, height: SIZE, "class": "s2d-canvas", "aria-label": "Data plane: tap to add a point, drag to paint points" }, left);
    el("div", { "class": "s2d-hint" }, left, "Tap to add one point; drag to paint a cloud of points.");
    var side = el("div", { "class": "s2d-side" }, wrap);
    var ctx = canvas.getContext("2d");

    function row(label, forId) { var r = el("div", { "class": "s2d-row s2d-ctrl" }, side); el("label", { "class": "s2d-label", "for": forId || "" }, r, label); return r; }
    function select(r, id, opts, val, onchange) {
      var s = el("select", { id: id }, r); opts.forEach(function (o) { el("option", { value: o[0] }, s, o[1]); }); s.value = val;
      s.addEventListener("change", function () { onchange(s.value); }); return s;
    }
    function slider(r, id, min, max, step, val, fmt, oninput) {
      var s = el("input", { id: id, type: "range", min: min, max: max, step: step }, r); s.value = val;
      var o = el("output", { "class": "s2d-val" }, r, fmt(val));
      s.addEventListener("input", function () { o.textContent = fmt(+s.value); oninput(+s.value); }); return s;
    }

    var rAlg = row("Method", "c-algo");
    select(rAlg, "c-algo", [["kmeans", "K-Means"], ["dbscan", "DBSCAN"]], S.algo, function (v) { S.algo = v; showControls(); restart(); });
    var rData = row("Data", "c-data");
    var dataSel = select(rData, "c-data", Object.keys(PRESETS).map(function (k) { return [k, PRESETS[k].label]; }), PRESETS[hash.data] ? hash.data : "blobs3", function (v) { loadPreset(v); });

    // K-Means controls
    var km = [];
    var rk = row("k (clusters)", "c-k"); km.push(rk);
    slider(rk, "c-k", 1, 8, 1, S.k, function (v) { return String(v); }, function (v) { S.k = v; restart(); });
    var ri = row("Start", "c-init"); km.push(ri);
    select(ri, "c-init", [["k-means++", "k-means++"], ["random", "Random data points"]], S.init, function (v) { S.init = v; restart(); });
    var rs = row("Random seed", "c-seed"); km.push(rs);
    slider(rs, "c-seed", 1, 30, 1, S.seed, function (v) { return String(v); }, function (v) { S.seed = v; restart(); });
    var rb = el("div", { "class": "s2d-row" }, side); km.push(rb);
    var bStep = el("button", { type: "button" }, rb, "Step");
    var bRun = el("button", { type: "button" }, rb, "Run");
    var bRestart = el("button", { type: "button" }, rb, "Restart");
    bStep.addEventListener("click", function () { stopRun(); step(); draw(); });
    bRun.addEventListener("click", function () { if (running) stopRun(); else startRun(); });
    bRestart.addEventListener("click", function () { stopRun(); restart(); });

    // DBSCAN controls
    var db = [];
    var re = row("ε (radius)", "c-eps"); db.push(re);
    slider(re, "c-eps", 0.1, 2, 0.05, S.eps, function (v) { return v.toFixed(2); }, function (v) { S.eps = v; restart(); });
    var rm = row("minPts", "c-min"); db.push(rm);
    slider(rm, "c-min", 1, 15, 1, S.minPts, function (v) { return String(v); }, function (v) { S.minPts = v; restart(); });
    var rc = row("ε-circles", "c-circ"); db.push(rc);
    var circ = el("input", { id: "c-circ", type: "checkbox" }, rc); circ.checked = S.circles;
    circ.addEventListener("change", function () { S.circles = circ.checked; draw(); });

    var ar = el("div", { "class": "s2d-row" }, side);
    var bUndo = el("button", { type: "button" }, ar, "Undo");
    var bClear = el("button", { type: "button" }, ar, "Clear all");
    var bReset = el("button", { type: "button" }, ar, "Reset data");
    bUndo.addEventListener("click", function () { if (!S.history.length) return; S.X = S.history.pop(); restart(); });
    bClear.addEventListener("click", function () { snapshot(); S.X = []; restart(); });
    bReset.addEventListener("click", function () { loadPreset(dataSel.value); });
    var stats = el("div", { "class": "s2d-stats", "aria-live": "polite" }, side);

    function showControls() {
      km.forEach(function (r) { r.style.display = S.algo === "kmeans" ? "" : "none"; });
      db.forEach(function (r) { r.style.display = S.algo === "dbscan" ? "" : "none"; });
    }
    function snapshot() { S.history.push(S.X.slice()); if (S.history.length > 50) S.history.shift(); }
    function loadPreset(name) {
      var X = []; PRESETS[name].make(rng(23 + name.length * 11), X);
      S.X = X.map(function (p) { return [Math.round(p[0] * 1000) / 1000, Math.round(p[1] * 1000) / 1000]; }).filter(function (p) { return Math.abs(p[0]) < 4.95 && Math.abs(p[1]) < 4.95; });
      S.history = []; stopRun(); restart();
    }

    /* K-Means state machine: assign, update, assign, ... until an assignment changes nothing */
    function restart() {
      S.iter = 0; S.converged = false; S.nextPhase = "assign"; S.labels = null;
      if (S.algo === "kmeans") { S.C = initCentres(S.X, S.k, S.init, S.seed); S.trail = S.C.map(function (c) { return [c.slice()]; }); }
      else S.db = dbscan(S.X, S.eps, S.minPts);
      paintRegions(); draw();
    }
    function step() {
      if (S.algo !== "kmeans" || S.converged || !S.C.length) return;
      if (S.nextPhase === "assign") {
        var lab = assign(S.X, S.C);
        if (S.labels && lab.every(function (v, i) { return v === S.labels[i]; })) S.converged = true;
        S.labels = lab; S.nextPhase = "update";
        if (S.converged) S.nextPhase = "done";
      } else if (S.nextPhase === "update") {
        S.C = updateCentres(S.X, S.labels, S.C); S.iter++;
        S.C.forEach(function (c, j) { S.trail[j].push(c.slice()); });
        S.nextPhase = "assign";
      }
      paintRegions();
    }
    function runToEnd() { var guard = 0; while (!S.converged && guard++ < 1000) step(); }
    var running = 0;
    function startRun() { running = setInterval(function () { step(); draw(); if (S.converged) stopRun(); }, 380); bRun.textContent = "Pause"; }
    function stopRun() { if (running) clearInterval(running); running = 0; bRun.textContent = "Run"; }

    var off = document.createElement("canvas"); off.width = off.height = GRID;
    var octx = off.getContext("2d"), img = octx.createImageData(GRID, GRID);
    function paintRegions() {
      var show = S.algo === "kmeans" && S.C.length && S.labels;
      for (var i = 0; i < GRID; i++) for (var j = 0; j < GRID; j++) {
        var k = i * GRID + j, rgb = [250, 250, 250];
        if (show) {
          var p = [-5 + 10 * (j + 0.5) / GRID, 5 - 10 * (i + 0.5) / GRID], b = 0, bd = Infinity;
          for (var c = 0; c < S.C.length; c++) { var d = d2(p, S.C[c]); if (d < bd) { bd = d; b = c; } }
          rgb = LIGHT[b % 8];
        }
        img.data[4 * k] = rgb[0]; img.data[4 * k + 1] = rgb[1]; img.data[4 * k + 2] = rgb[2]; img.data[4 * k + 3] = 255;
      }
      octx.putImageData(img, 0, 0);
    }
    function toPx(p) { return [(p[0] + 5) / 10 * SIZE, (5 - p[1]) / 10 * SIZE]; }

    function draw() {
      ctx.imageSmoothingEnabled = false;
      ctx.drawImage(off, 0, 0, SIZE, SIZE);
      ctx.strokeStyle = "rgba(0,0,0,0.2)"; ctx.lineWidth = 1;
      ctx.beginPath(); ctx.moveTo(0, SIZE / 2); ctx.lineTo(SIZE, SIZE / 2); ctx.moveTo(SIZE / 2, 0); ctx.lineTo(SIZE / 2, SIZE); ctx.stroke();
      var html = "";
      if (S.algo === "kmeans") {
        S.X.forEach(function (x, i) {
          var p = toPx(x); ctx.beginPath(); ctx.arc(p[0], p[1], 4.5, 0, 2 * Math.PI);
          ctx.fillStyle = S.labels ? COLORS[S.labels[i] % 8] : "#9aa5b1"; ctx.fill(); ctx.lineWidth = 1; ctx.strokeStyle = "#222"; ctx.stroke();
        });
        S.trail.forEach(function (tr, j) {     // path each centre has moved along
          ctx.strokeStyle = "#111"; ctx.lineWidth = 1.5; ctx.setLineDash([4, 3]); ctx.beginPath();
          tr.forEach(function (c, t) { var p = toPx(c); if (t) ctx.lineTo(p[0], p[1]); else ctx.moveTo(p[0], p[1]); }); ctx.stroke(); ctx.setLineDash([]);
        });
        S.C.forEach(function (c, j) {
          var p = toPx(c); ctx.save(); ctx.translate(p[0], p[1]);
          ctx.beginPath(); for (var a = 0; a < 10; a++) { var rr = a % 2 ? 5 : 12, ang = -Math.PI / 2 + a * Math.PI / 5; ctx.lineTo(rr * Math.cos(ang), rr * Math.sin(ang)); } ctx.closePath();
          ctx.fillStyle = COLORS[j % 8]; ctx.fill(); ctx.lineWidth = 2; ctx.strokeStyle = "#111"; ctx.stroke(); ctx.restore();
        });
        var next = { assign: "assign each point to its nearest centre", update: "move each centre to the mean of its points", done: "converged: nothing changes any more" }[S.nextPhase];
        var sizes = S.labels ? S.C.map(function (c, j) { return S.labels.filter(function (l) { return l === j; }).length; }) : null;
        html = "Points: <b>" + S.X.length + "</b> &nbsp; Centres: <b>" + S.C.length + "</b><br>" +
          "Iterations (centre updates): <b>" + S.iter + "</b><br>" +
          (S.labels ? "Within-cluster sum of squares: <b>" + inertia(S.X, S.labels, S.C).toFixed(2) + "</b><br>Points per cluster: <b>" + sizes.join(", ") + "</b><br>" : "") +
          (S.converged ? "<b>Converged.</b>" : "Next step: " + next + ".") +
          (sizes && sizes.indexOf(0) >= 0 ? "<br>A centre has no points; it stays where it is." : "") +
          (S.X.length && S.X.length < S.k ? "<br>Fewer points than k." : "");
      } else {
        var D = S.db;
        if (S.circles) {
          ctx.fillStyle = "rgba(58,127,193,0.07)"; ctx.strokeStyle = "rgba(58,127,193,0.35)"; ctx.lineWidth = 1;
          S.X.forEach(function (x, i) { if (D.kind[i] !== 2) return; var p = toPx(x); ctx.beginPath(); ctx.arc(p[0], p[1], S.eps / 10 * SIZE, 0, 2 * Math.PI); ctx.fill(); ctx.stroke(); });
        }
        S.X.forEach(function (x, i) {
          var p = toPx(x), kd = D.kind[i];
          if (kd === 0) {        // noise: grey cross
            ctx.strokeStyle = "#7b8794"; ctx.lineWidth = 1.8; ctx.beginPath();
            ctx.moveTo(p[0] - 4, p[1] - 4); ctx.lineTo(p[0] + 4, p[1] + 4); ctx.moveTo(p[0] + 4, p[1] - 4); ctx.lineTo(p[0] - 4, p[1] + 4); ctx.stroke(); return;
          }
          ctx.beginPath(); ctx.arc(p[0], p[1], kd === 2 ? 5 : 3.5, 0, 2 * Math.PI);
          ctx.fillStyle = kd === 2 ? COLORS[D.labels[i] % 8] : "#fff"; ctx.fill();
          ctx.lineWidth = kd === 2 ? 1 : 2; ctx.strokeStyle = kd === 2 ? "#222" : COLORS[D.labels[i] % 8]; ctx.stroke();
        });
        var nCore = D.kind.filter(function (v) { return v === 2; }).length, nBorder = D.kind.filter(function (v) { return v === 1; }).length;
        html = "Points: <b>" + S.X.length + "</b> &nbsp; Clusters found: <b>" + D.clusters + "</b><br>" +
          "Core points (filled): <b>" + nCore + "</b><br>Border points (ringed): <b>" + nBorder + "</b><br>Noise (grey ×): <b>" + (S.X.length - nCore - nBorder) + "</b>" +
          (D.clusters > 8 ? "<br>More than 8 clusters: colours repeat." : "");
      }
      stats.innerHTML = html;
    }

    // painting: tap adds a point, dragging sprays points along the path
    var painting = false, last = null, sprayRng = rng(99);
    function fromEvent(e) { var r = canvas.getBoundingClientRect(); return [((e.clientX - r.left) / r.width) * 10 - 5, 5 - ((e.clientY - r.top) / r.height) * 10]; }
    function addPoint(w) { if (Math.abs(w[0]) > 4.95 || Math.abs(w[1]) > 4.95) return; S.X.push([Math.round(w[0] * 1000) / 1000, Math.round(w[1] * 1000) / 1000]); }
    canvas.addEventListener("pointerdown", function (e) {
      e.preventDefault(); stopRun(); snapshot(); painting = true; last = fromEvent(e); addPoint(last);
      canvas.setPointerCapture(e.pointerId); restart();
    });
    canvas.addEventListener("pointermove", function (e) {
      if (!painting) return; var w = fromEvent(e);
      if (Math.hypot(w[0] - last[0], w[1] - last[1]) < 0.22) return;
      last = w; addPoint([w[0] + 0.25 * gauss(sprayRng), w[1] + 0.25 * gauss(sprayRng)]); restart();
    });
    function end() { painting = false; }
    canvas.addEventListener("pointerup", end); canvas.addEventListener("pointercancel", end);

    showControls();
    loadPreset(dataSel.value);
    if (hash.run === "1" && S.algo === "kmeans") { runToEnd(); draw(); }
    else if (hash.steps && S.algo === "kmeans") { for (var i = 0; i < +hash.steps; i++) step(); draw(); }
    window.addEventListener("hashchange", function () { location.reload(); });
    window.clusterDemo = { S: S, step: step, runToEnd: runToEnd, restart: restart, loadPreset: loadPreset, draw: draw };
  };
})();
