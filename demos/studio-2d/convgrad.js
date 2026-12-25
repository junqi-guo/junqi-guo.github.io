/* Backpropagation through a 2D convolution (cross-correlation, as in deep-learning libraries), cell by cell.
 * Self-written for the Hands-on AI & STEM Teaching Studio. Licence: MIT.
 * Works with mouse and touch, needs no keyboard, reads presets from the URL hash,
 * e.g. convgrad.html#n=5&k=3&s=1&p=0&g=ones&pick=1,1   or   convgrad.html#s=2&p=1&run=all
 * Forward:  Y[i,j] = Σ_{u,v} Xp[i·s+u, j·s+v] · K[u,v]   (Xp = X padded with p zeros on every side)
 * Backward: given G = ∂L/∂Y,  ∂L/∂K[u,v] = Σ_{i,j} G[i,j] · Xp[i·s+u, j·s+v],  ∂L/∂Xp[i·s+u, j·s+v] += G[i,j] · K[u,v]
 */
(function () {
  "use strict";
  function rng(seed) {
    var s = seed >>> 0;
    return function () {
      s = (s + 0x6D2B79F5) >>> 0; var t = s;
      t = Math.imul(t ^ (t >>> 15), t | 1); t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  }
  function zeros(h, w) { var a = []; for (var i = 0; i < h; i++) { a.push([]); for (var j = 0; j < w; j++) a[i].push(0); } return a; }
  function pad(X, p) { var h = X.length, w = X[0].length, P = zeros(h + 2 * p, w + 2 * p); for (var i = 0; i < h; i++) for (var j = 0; j < w; j++) P[i + p][j + p] = X[i][j]; return P; }
  function outSize(n, k, s, p) { return Math.floor((n + 2 * p - k) / s) + 1; }
  function forward(X, K, s, p) {
    var Xp = pad(X, p), k = K.length, kw = K[0].length, oh = outSize(X.length, k, s, p), ow = outSize(X[0].length, kw, s, p), Y = zeros(oh, ow);
    for (var i = 0; i < oh; i++) for (var j = 0; j < ow; j++) { var t = 0; for (var u = 0; u < k; u++) for (var v = 0; v < kw; v++) t += Xp[i * s + u][j * s + v] * K[u][v]; Y[i][j] = t; }
    return Y;
  }
  // contribution of one output cell (i, j) to the gradients
  function cellBackward(X, K, G, s, p, i, j, dXp, dK) {
    var Xp = pad(X, p);
    for (var u = 0; u < K.length; u++) for (var v = 0; v < K[0].length; v++) {
      dXp[i * s + u][j * s + v] += G[i][j] * K[u][v];
      dK[u][v] += G[i][j] * Xp[i * s + u][j * s + v];
    }
  }
  function backward(X, K, G, s, p) {
    var dXp = zeros(X.length + 2 * p, X[0].length + 2 * p), dK = zeros(K.length, K[0].length);
    for (var i = 0; i < G.length; i++) for (var j = 0; j < G[0].length; j++) cellBackward(X, K, G, s, p, i, j, dXp, dK);
    var dX = zeros(X.length, X[0].length);
    for (var a = 0; a < X.length; a++) for (var b = 0; b < X[0].length; b++) dX[a][b] = dXp[a + p][b + p];
    return { dX: dX, dK: dK, dXp: dXp };
  }
  // stride 1: dX equals a "full" correlation of G with the kernel rotated by 180°
  function fullConvCheck(K, G, n, p) {
    var k = K.length, R = zeros(k, k);
    for (var u = 0; u < k; u++) for (var v = 0; v < k; v++) R[u][v] = K[k - 1 - u][k - 1 - v];
    var Gp = pad(G, k - 1), np = n + 2 * p, out = zeros(np, np);
    for (var a = 0; a < np; a++) for (var b = 0; b < np; b++) { var t = 0; for (var u2 = 0; u2 < k; u2++) for (var v2 = 0; v2 < k; v2++) t += Gp[a + u2][b + v2] * R[u2][v2]; out[a][b] = t; }
    return out;
  }
  function makeX(n, seed) { var r = rng(seed), X = zeros(n, n); for (var i = 0; i < n; i++) for (var j = 0; j < n; j++) X[i][j] = Math.floor(r() * 7) - 2; return X; }
  var KERNELS = {
    edge: { label: "Vertical edge [1 0 −1]", K: [[1, 0, -1], [1, 0, -1], [1, 0, -1]] },
    blur: { label: "Box blur (all 1)", K: [[1, 1, 1], [1, 1, 1], [1, 1, 1]] },
    mixed: { label: "Mixed small integers", K: [[2, -1, 0], [1, 3, -2], [0, 1, 1]] },
    two: { label: "2 × 2 kernel", K: [[1, -1], [2, 0]] }
  };
  var API = { rng: rng, zeros: zeros, pad: pad, outSize: outSize, forward: forward, backward: backward, cellBackward: cellBackward, fullConvCheck: fullConvCheck, makeX: makeX, KERNELS: KERNELS };
  if (typeof module !== "undefined" && module.exports) { module.exports = API; return; }

  /* ---------- the page ---------- */
  var SVGNS = "http://www.w3.org/2000/svg";
  function readHash() {
    var out = {}; (location.hash || "").replace(/^#/, "").split("&").forEach(function (kv) { if (!kv) return; var p = kv.split("="); out[decodeURIComponent(p[0])] = decodeURIComponent(p[1] || ""); });
    return out;
  }
  function el(tag, attrs, parent, text) {
    var e = document.createElement(tag); for (var k in attrs || {}) e.setAttribute(k, attrs[k]);
    if (text != null) e.textContent = text; if (parent) parent.appendChild(e); return e;
  }
  function sv(tag, attrs, parent, text) {
    var e = document.createElementNS(SVGNS, tag); for (var k in attrs || {}) e.setAttribute(k, attrs[k]);
    if (text != null) e.textContent = text; if (parent) parent.appendChild(e); return e;
  }
  function f(v) { return Math.abs(v) < 1e-9 ? "0" : String(Math.round(v * 100) / 100); }
  function fp(v) { var t = f(v); return t.charAt(0) === "-" ? "(−" + t.slice(1) + ")" : t; }  // for products: 2·(−1)

  window.ConvGradDemo = function () {
    var hash = readHash(), root = document.getElementById("app");
    var S = {
      n: Math.max(3, Math.min(7, +hash.n || 5)), s: hash.s === "2" ? 2 : 1, p: hash.p === "1" ? 1 : 0, kern: KERNELS[hash.kern] ? hash.kern : "mixed",
      g: hash.g === "rand" ? "rand" : hash.g === "one" ? "one" : "ones", seed: 7, pick: null, pickIn: null, done: 0, timer: null
    };
    var ctl = el("div", { "class": "cg-ctl" }, root);
    function selectRow(label, id, opts, val, onchg) {
      var r = el("div", { "class": "s2d-row" }, ctl); el("label", { "class": "s2d-label", "for": id }, r, label);
      var s = el("select", { id: id }, r); opts.forEach(function (o) { el("option", { value: String(o[0]) }, s, o[1]); });
      s.value = String(val); s.addEventListener("change", function () { onchg(s.value); }); return s;
    }
    selectRow("Input size", "c-n", [[4, "4 × 4"], [5, "5 × 5"], [6, "6 × 6"], [7, "7 × 7"]], S.n, function (v) { S.n = +v; rebuild(); });
    selectRow("Kernel", "c-k", Object.keys(KERNELS).map(function (k) { return [k, KERNELS[k].label]; }), S.kern, function (v) { S.kern = v; rebuild(); });
    selectRow("Stride", "c-s", [[1, "1"], [2, "2"]], S.s, function (v) { S.s = +v; rebuild(); });
    selectRow("Padding", "c-p", [[0, "0"], [1, "1"]], S.p, function (v) { S.p = +v; rebuild(); });
    selectRow("∂L/∂Y", "c-g", [["ones", "all 1 (L = sum of Y)"], ["one", "1 at the picked cell only"], ["rand", "random integers"]], S.g, function (v) { S.g = v; rebuild(); });
    var rb = el("div", { "class": "s2d-row" }, ctl);
    var bStep = el("button", { type: "button", "class": "ad-b" }, rb, "Backward: next output cell");
    var bAll = el("button", { type: "button" }, rb, "Run all");
    var bRe = el("button", { type: "button" }, rb, "Reset");
    var bNew = el("button", { type: "button" }, rb, "New input");
    var status = el("div", { "class": "s2d-stats", "aria-live": "polite" }, root);
    var grids = el("div", { "class": "cg-grids" }, root);
    el("div", { "class": "s2d-hint" }, root, "Tap a cell of Y or ∂L/∂Y to see its window and where its gradient goes. Tap a cell of X or ∂L/∂X to see every output cell that used it. Grey cells are padding.");
    var panel = el("div", { "class": "s2d-panel" }, root);

    var X, K, Y, G, ord = [], acc;
    function rebuild() {
      stop(); K = KERNELS[S.kern].K; X = makeX(S.n, S.seed);
      var k = K.length;
      if (outSize(S.n, k, S.s, S.p) < 1) { status.textContent = "This kernel does not fit."; return; }
      Y = forward(X, K, S.s, S.p);
      var oh = Y.length, ow = Y[0].length;
      if (!S.pick || S.pick[0] >= oh || S.pick[1] >= ow) S.pick = [0, 0];
      var r = rng(S.seed + 99);
      G = zeros(oh, ow);
      for (var i = 0; i < oh; i++) for (var j = 0; j < ow; j++) G[i][j] = S.g === "ones" ? 1 : S.g === "rand" ? Math.floor(r() * 5) - 2 : (i === S.pick[0] && j === S.pick[1] ? 1 : 0);
      ord = []; for (var a = 0; a < oh; a++) for (var b = 0; b < ow; b++) ord.push([a, b]);
      S.done = 0; S.pickIn = null; accumulate(); draw();
    }
    function accumulate() {
      acc = { dXp: zeros(S.n + 2 * S.p, S.n + 2 * S.p), dK: zeros(K.length, K.length) };
      for (var t = 0; t < S.done; t++) cellBackward(X, K, G, S.s, S.p, ord[t][0], ord[t][1], acc.dXp, acc.dK);
    }
    function stop() { if (S.timer) { clearInterval(S.timer); S.timer = null; bAll.textContent = "Run all"; } }
    bStep.addEventListener("click", function () { stop(); if (S.done < ord.length) { S.done++; S.pick = ord[S.done - 1].slice(); if (S.g === "one") { /* G fixed */ } accumulate(); draw(); } });
    bAll.addEventListener("click", function () {
      if (S.timer) { stop(); return; }
      if (S.done >= ord.length) { S.done = 0; }
      bAll.textContent = "Pause";
      S.timer = setInterval(function () { S.done++; S.pick = ord[S.done - 1].slice(); accumulate(); draw(); if (S.done >= ord.length) stop(); }, 450);
    });
    bRe.addEventListener("click", function () { stop(); S.done = 0; accumulate(); draw(); });
    bNew.addEventListener("click", function () { S.seed = (S.seed * 31 + 7) % 1000; rebuild(); });

    // one grid: values, optional padding ring, highlights; returns cell size info
    function grid(title, M, opts) {
      var box = el("div", { "class": "cg-box" }, grids); el("div", { "class": "cg-title" }, box, title);
      var h = M.length, w = M[0].length, c = 34, svg = sv("svg", { viewBox: "0 0 " + (w * c + 2) + " " + (h * c + 2), "class": "cg-svg", style: "max-width:" + (w * c + 2) + "px" }, box);
      for (var i = 0; i < h; i++) for (var j = 0; j < w; j++) {
        var padCell = opts.padRing && (i < opts.padRing || j < opts.padRing || i >= h - opts.padRing || j >= w - opts.padRing);
        var hl = opts.hl ? opts.hl(i, j) : null;
        var fill = hl || (padCell ? "#eceff1" : "#fff");
        var rct = sv("rect", { x: 1 + j * c, y: 1 + i * c, width: c, height: c, fill: fill, stroke: "#9aa5b1", "stroke-width": 0.8 }, svg);
        sv("text", { x: 1 + j * c + c / 2, y: 1 + i * c + c / 2 + 4.5, "text-anchor": "middle", "font-size": 12.5, fill: padCell ? "#7b8794" : opts.color || "#1f2933" }, svg, opts.blank && opts.blank(i, j) ? "" : f(M[i][j]));
        if (opts.onTap) (function (a, b) { rct.style.cursor = "pointer"; rct.addEventListener("pointerdown", function (e) { e.preventDefault(); opts.onTap(a, b); }); })(i, j);
      }
      if (opts.frame) { var fr = opts.frame; sv("rect", { x: 1 + fr[1] * c, y: 1 + fr[0] * c, width: fr[3] * c, height: fr[2] * c, fill: "none", stroke: opts.frameColor || "#e67e22", "stroke-width": 3 }, svg); }
      return svg;
    }
    function pickOut(i, j) { stop(); S.pick = [i, j]; S.pickIn = null; if (S.g === "one") { for (var a = 0; a < G.length; a++) for (var b = 0; b < G[0].length; b++) G[a][b] = (a === i && b === j) ? 1 : 0; accumulate(); } draw(); }
    function pickIn(a, b) { stop(); S.pickIn = [a, b]; draw(); }  // a, b in padded coordinates

    function draw() {
      grids.textContent = "";
      var k = K.length, s = S.s, p = S.p, pk = S.pick, Xp = pad(X, p);
      var win = pk ? [pk[0] * s, pk[1] * s, k, k] : null;
      // output cells that read the picked input cell (padded coordinates)
      var users = [];
      if (S.pickIn) for (var i = 0; i < Y.length; i++) for (var j = 0; j < Y[0].length; j++) {
        var u = S.pickIn[0] - i * s, v = S.pickIn[1] - j * s; if (u >= 0 && v >= 0 && u < k && v < k) users.push([i, j, u, v]);
      }
      function isUser(i, j) { for (var t = 0; t < users.length; t++) if (users[t][0] === i && users[t][1] === j) return true; return false; }
      var inWin = function (i, j) { return win && !S.pickIn && i >= win[0] && j >= win[1] && i < win[0] + k && j < win[1] + k; };
      grid("X (input" + (p ? ", padded" : "") + ")", Xp, { padRing: p, hl: function (i, j) { return S.pickIn && i === S.pickIn[0] && j === S.pickIn[1] ? "#c7e3ff" : inWin(i, j) ? "#ffe0b2" : null; }, frame: S.pickIn ? null : win, onTap: pickIn });
      grid("K (kernel)", K, { hl: function (u, v) { if (S.pickIn) { for (var t = 0; t < users.length; t++) if (users[t][2] === u && users[t][3] === v) return "#c7e3ff"; return null; } return "#ffe0b2"; } });
      grid("Y = X ⋆ K (output " + Y.length + "×" + Y[0].length + ")", Y, { hl: function (i, j) { return S.pickIn ? (isUser(i, j) ? "#c7e3ff" : null) : (pk && i === pk[0] && j === pk[1] ? "#ffe0b2" : null); }, onTap: pickOut });
      grid("∂L/∂Y (given)", G, { color: "#c0392b", hl: function (i, j) { var t = i * Y[0].length + j; return S.pickIn ? (isUser(i, j) ? "#c7e3ff" : null) : (pk && i === pk[0] && j === pk[1] ? "#ffe0b2" : t < S.done ? "#f3f4f6" : null); }, onTap: pickOut });
      grid("∂L/∂X (" + S.done + " of " + ord.length + " output cells added)", acc.dXp, { padRing: p, color: "#c0392b", hl: function (i, j) { return S.pickIn && i === S.pickIn[0] && j === S.pickIn[1] ? "#c7e3ff" : (S.done && inWin(i, j) && pk[0] === ord[S.done - 1][0] && pk[1] === ord[S.done - 1][1]) ? "#fde2e1" : null; }, frame: S.pickIn ? null : win, frameColor: "#c0392b", onTap: pickIn });
      grid("∂L/∂K", acc.dK, { color: "#c0392b" });
      // explanation
      var L = [];
      if (S.pickIn) {
        var a = S.pickIn[0], b = S.pickIn[1], padCell = a < p || b < p || a >= S.n + p || b >= S.n + p;
        L.push("Input cell (" + (a - p) + ", " + (b - p) + ")" + (padCell ? " is padding" : "") + " is read by " + users.length + " output cell" + (users.length === 1 ? "" : "s") + ":");
        var tot = 0, terms = [];
        users.forEach(function (q) { terms.push("∂L/∂Y[" + q[0] + "," + q[1] + "]·K[" + q[2] + "," + q[3] + "] = " + fp(G[q[0]][q[1]]) + "·" + fp(K[q[2]][q[3]])); tot += G[q[0]][q[1]] * K[q[2]][q[3]]; });
        L.push(terms.length ? "∂L/∂X = " + terms.join("  +  ") : "no output cell uses it, so its gradient is 0");
        L.push("Total " + f(tot) + (S.done === ord.length ? " (matches the ∂L/∂X grid)" : " (the grid shows it once every output cell has been added)"));
      } else if (pk) {
        var i0 = pk[0], j0 = pk[1], g = G[i0][j0], prod = [];
        for (var u2 = 0; u2 < k; u2++) for (var v2 = 0; v2 < k; v2++) prod.push(fp(Xp[i0 * s + u2][j0 * s + v2]) + "·" + fp(K[u2][v2]));
        L.push("Forward:  Y[" + i0 + "," + j0 + "] = " + prod.join(" + ") + " = " + f(Y[i0][j0]));
        L.push("Backward for this cell, with ∂L/∂Y[" + i0 + "," + j0 + "] = " + f(g) + ":");
        L.push("  ∂L/∂X in the orange window  += " + f(g) + " × K      (each input cell gets g times the weight it was multiplied by)");
        L.push("  ∂L/∂K                       += " + f(g) + " × window of X   (each weight gets g times the input it saw)");
      }
      if (S.done === ord.length) {
        L.push("");
        L.push("All output cells added. ∂L/∂K = Σ over output cells of ∂L/∂Y[i,j] × (window of X) — a correlation of X with ∂L/∂Y" + (s === 1 ? "" : " (with stride " + s + ")") + ".");
        if (s === 1) L.push("With stride 1, ∂L/∂X is a 'full' correlation of ∂L/∂Y with K rotated by 180°.");
      }
      panel.textContent = L.join("\n");
      status.textContent = "Input " + S.n + "×" + S.n + ", kernel " + k + "×" + k + ", stride " + s + ", padding " + p + " → output " + Y.length + "×" + Y[0].length + ".  " +
        (S.done < ord.length ? "Backward: " + S.done + " of " + ord.length + " output cells added." : "Backward done.");
      bStep.disabled = S.done >= ord.length;
    }
    if (hash.pick) { var pp = hash.pick.split(",").map(Number); if (pp.length === 2) S.pick = pp; }
    rebuild();
    if (hash.run === "all") { S.done = ord.length; accumulate(); draw(); }
    window.convgradDemo = { state: S, API: API, get: function () { return { X: X, K: K, Y: Y, G: G, acc: acc }; } };
    window.addEventListener("hashchange", function () { location.reload(); });
  };
})();
