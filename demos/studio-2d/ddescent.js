/* Double descent with random ReLU features, trained live.
 * Self-written for the Hands-on AI & STEM Teaching Studio. Licence: MIT.
 * Same set-up as the E4.12 notebook: inputs in R^5 ~ N(0, I), target sin(x1) + 0.5 x2 x3 + cos(x4 + x5), noise sigma 0.3,
 * n = 100 training points, features max(0, a_j.x + c_j)/sqrt(p) with a_j ~ N(0, I/5), c_j ~ N(0, 0.25),
 * output weights by minimum-norm least squares (numpy.linalg.lstsq). The test set has 500 points (the notebook uses 2,000).
 * Hash presets, e.g. ddescent.html#p=100&n=100
 */
(function () {
  "use strict";
  var L = typeof window !== "undefined" ? window.StudioLsq : require("./lsq.js");
  var D = 5, SIGMA = 0.3, SIZES = [10, 25, 50, 75, 90, 100, 110, 125, 150, 200, 400, 1000];
  function target(x) { return Math.sin(x[0]) + 0.5 * x[1] * x[2] + Math.cos(x[3] + x[4]); }
  function sample(n, r, noise) { var X = [], y = []; for (var i = 0; i < n; i++) { var x = []; for (var k = 0; k < D; k++) x.push(L.gauss(r)); X.push(x); y.push(target(x) + (noise ? SIGMA * L.gauss(r) : 0)); } return { X: X, y: y }; }
  function randomFeatures(p, r) { var A = [], c = []; for (var j = 0; j < p; j++) { var a = []; for (var k = 0; k < D; k++) a.push(L.gauss(r) / Math.sqrt(D)); A.push(a); c.push(0.5 * L.gauss(r)); } return { A: A, c: c, p: p }; }
  function phi(F, x) { var o = new Float64Array(F.p), s = 1 / Math.sqrt(F.p); for (var j = 0; j < F.p; j++) { var z = F.c[j], a = F.A[j]; for (var k = 0; k < D; k++) z += a[k] * x[k]; o[j] = z > 0 ? z * s : 0; } return o; }
  function fit(F, data) { return L.lstsq(data.X.map(function (x) { return phi(F, x); }), data.y).w; }
  function predict(F, w, x) { var f = phi(F, x), s = 0; for (var j = 0; j < F.p; j++) s += f[j] * w[j]; return s; }
  function mse(F, w, data) { var s = 0; for (var i = 0; i < data.X.length; i++) { var e = predict(F, w, data.X[i]) - data.y[i]; s += e * e; } return s / data.X.length; }
  function norm(w) { var s = 0; for (var i = 0; i < w.length; i++) s += w[i] * w[i]; return Math.sqrt(s); }
  var API = { target: target, sample: sample, randomFeatures: randomFeatures, phi: phi, fit: fit, predict: predict, mse: mse, SIZES: SIZES };
  if (typeof module !== "undefined" && module.exports) { module.exports = API; return; }

  function el(tag, attrs, parent, text) { var e = document.createElement(tag); for (var k in attrs || {}) e.setAttribute(k, attrs[k]); if (text != null) e.textContent = text; if (parent) parent.appendChild(e); return e; }
  function readHash() { var o = {}; (location.hash || "").replace(/^#/, "").split("&").forEach(function (kv) { var i = kv.indexOf("="); if (i > 0) o[kv.slice(0, i)] = decodeURIComponent(kv.slice(i + 1)); }); return o; }
  function fmt(v) { return !isFinite(v) ? "∞" : Math.abs(v) >= 1000 ? v.toExponential(1) : Math.abs(v) >= 10 ? v.toFixed(1) : v.toFixed(3); }

  window.DDescentDemo = function () {
    var h = readHash(), app = document.getElementById("app"), N = [40, 100].indexOf(+h.n) >= 0 ? +h.n : 100;
    var dataR = L.rng(11), S = { n: N, tr: null, te: null, p: Math.max(5, Math.min(1000, +h.p || 50)), draw: 0, curve: [], job: null };
    function newData() { var r = L.rng(11 + S.n); S.tr = sample(S.n, r, true); S.te = sample(500, L.rng(77), false); }
    var row = el("div", { "class": "s2d-row" }, app);
    el("label", { "class": "s2d-label", "for": "dd-p" }, row, "Features p");
    var pIn = el("input", { id: "dd-p", type: "range", min: "0", max: "1000", step: "1" }, row);
    var pVal = el("span", { "class": "s2d-val" }, row);
    var row2 = el("div", { "class": "s2d-row" }, app);
    el("label", { "class": "s2d-label", "for": "dd-n" }, row2, "Training points n");
    var nSel = el("select", { id: "dd-n" }, row2); [40, 100].forEach(function (v) { el("option", { value: v }, nSel, String(v)); }); nSel.value = String(S.n);
    var bDraw = el("button", { type: "button" }, row2, "New random features");
    var bCurve = el("button", { type: "button" }, row2, "Train all sizes (curve)");
    var wrap = el("div", { "class": "s2d-row dd-wrap" }, app);
    var c1 = el("canvas", { "class": "s2d-canvas dd-c", width: "520", height: "360", "aria-label": "Test error against the number of features" }, wrap);
    var c2 = el("canvas", { "class": "s2d-canvas dd-c", width: "520", height: "360", "aria-label": "A slice through the fitted function" }, wrap);
    var stats = el("div", { "class": "s2d-stats", "aria-live": "polite" }, app);
    // slider position <-> p on a log-like scale from 5 to 1000 with extra room around p = n
    function toP(v) { return Math.round(5 * Math.pow(200, v / 1000)); }
    function toV(p) { return Math.round(1000 * Math.log(p / 5) / Math.log(200)); }

    function fitCurrent() {
      var F = randomFeatures(S.p, L.rng(500 + S.draw * 7919 + S.p)), w = fit(F, S.tr);
      S.F = F; S.w = w; S.trErr = mse(F, w, S.tr); S.teErr = mse(F, w, S.te); S.norm = norm(w);
    }
    function sizes() { var s = SIZES.slice(); if (S.n === 40) s = [5, 10, 20, 30, 36, 40, 44, 50, 60, 80, 160, 400, 1000]; return s; }
    function runCurve() {
      if (S.job) return; S.curve = []; var list = sizes(), i = 0; bCurve.disabled = true;
      S.job = function step() {
        var p = list[i], errs = [];
        for (var t = 0; t < 3; t++) { var F = randomFeatures(p, L.rng(900 + 31 * t + p)); errs.push(mse(F, fit(F, S.tr), S.te)); }
        errs.sort(function (a, b) { return a - b; }); S.curve.push([p, errs[1]]); i++; draw();
        stats.textContent = "Training models with " + p + " features… (" + i + " of " + list.length + ")";
        if (i < list.length) setTimeout(S.job, 0); else { S.job = null; bCurve.disabled = false; showStats(); }
      };
      setTimeout(S.job, 0);
    }
    function drawCurve() {
      var ctx = c1.getContext("2d"), W = c1.width, H = c1.height, Lm = 46, R = W - 10, T = 24, B = H - 34;
      ctx.clearRect(0, 0, W, H); ctx.font = "11px system-ui,sans-serif";
      var lx0 = Math.log10(5), lx1 = 3, ly0 = -2, ly1 = 3;
      function px(p) { return Lm + (R - Lm) * (Math.log10(p) - lx0) / (lx1 - lx0); }
      function py(v) { var l = Math.log10(Math.max(1e-2, Math.min(1e3, v))); return B - (B - T) * (l - ly0) / (ly1 - ly0); }
      ctx.strokeStyle = "#e4e7eb"; ctx.fillStyle = "#52606d";
      for (var e = ly0; e <= ly1; e++) { ctx.beginPath(); ctx.moveTo(Lm, py(Math.pow(10, e))); ctx.lineTo(R, py(Math.pow(10, e))); ctx.stroke(); ctx.fillText(String(+Math.pow(10, e).toPrecision(1)), 4, py(Math.pow(10, e)) + 4); }
      [5, 10, 50, 100, 500, 1000].forEach(function (p) { ctx.fillText(String(p), px(p) - 6, B + 14); });
      ctx.fillText("features p (log scale)", R - 118, B + 28); ctx.fillText("test error (log scale)", Lm + 4, 14);
      ctx.setLineDash([4, 4]); ctx.strokeStyle = "#1f2933"; ctx.beginPath(); ctx.moveTo(px(S.n), T); ctx.lineTo(px(S.n), B); ctx.stroke(); ctx.setLineDash([]);
      ctx.fillStyle = "#1f2933"; ctx.fillText("p = n = " + S.n, px(S.n) + 4, T + 12);
      if (S.curve.length) {
        ctx.strokeStyle = "#1f6fb2"; ctx.fillStyle = "#1f6fb2"; ctx.lineWidth = 2; ctx.beginPath();
        S.curve.forEach(function (q, i) { if (i) ctx.lineTo(px(q[0]), py(q[1])); else ctx.moveTo(px(q[0]), py(q[1])); }); ctx.stroke(); ctx.lineWidth = 1;
        S.curve.forEach(function (q) { ctx.beginPath(); ctx.arc(px(q[0]), py(q[1]), 3, 0, 7); ctx.fill(); });
      }
      ctx.fillStyle = "#c0392b"; ctx.beginPath(); ctx.arc(px(S.p), py(S.teErr), 6, 0, 7); ctx.fill();
      ctx.fillText("your model", Math.min(R - 60, px(S.p) + 8), py(S.teErr) - 6);
    }
    function drawSlice() {
      var ctx = c2.getContext("2d"), W = c2.width, H = c2.height, xr = [-3, 3], yr = [-4, 4];
      ctx.clearRect(0, 0, W, H); ctx.font = "11px system-ui,sans-serif";
      function px(x) { return (x - xr[0]) / (xr[1] - xr[0]) * W; } function py(y) { return (yr[1] - Math.max(-50, Math.min(50, y))) / (yr[1] - yr[0]) * H; }
      ctx.strokeStyle = "#e4e7eb"; ctx.beginPath(); ctx.moveTo(0, py(0)); ctx.lineTo(W, py(0)); ctx.moveTo(px(0), 0); ctx.lineTo(px(0), H); ctx.stroke();
      [[function (x) { return target([x, 0, 0, 0, 0]); }, "#1f2933", [6, 4], 1.5], [function (x) { return predict(S.F, S.w, [x, 0, 0, 0, 0]); }, "#c0392b", [], 2.4]].forEach(function (c) {
        ctx.strokeStyle = c[1]; ctx.setLineDash(c[2]); ctx.lineWidth = c[3]; ctx.beginPath();
        for (var i = 0; i <= 240; i++) { var x = xr[0] + (xr[1] - xr[0]) * i / 240, y = c[0](x); if (i) ctx.lineTo(px(x), py(y)); else ctx.moveTo(px(x), py(y)); }
        ctx.stroke();
      });
      ctx.setLineDash([]); ctx.lineWidth = 1; ctx.fillStyle = "#52606d";
      ctx.fillText("slice through the input space: x1 varies, x2 … x5 = 0", 8, 14);
      ctx.fillText("dashed: true function   red: your fitted model", 8, 28);
    }
    function showStats() {
      stats.textContent = "p = " + S.p + " features, n = " + S.n + " training points: training error " + fmt(S.trErr) + ", test error " + fmt(S.teErr) +
        ", weight norm ‖w‖ = " + fmt(S.norm) + (S.p >= S.n ? ".  With p ≥ n the model fits every training point (training error ≈ 0); least squares picks the exact fit with the smallest ‖w‖." : ".");
    }
    function draw() { pVal.textContent = String(S.p); drawCurve(); drawSlice(); }
    function update() { fitCurrent(); draw(); if (!S.job) showStats(); }
    pIn.addEventListener("input", function () { S.p = toP(+pIn.value); update(); });
    nSel.addEventListener("change", function () { S.n = +nSel.value; S.curve = []; newData(); update(); runCurve(); });
    bDraw.addEventListener("click", function () { S.draw++; update(); });
    bCurve.addEventListener("click", runCurve);
    function resize() { var w = Math.max(280, Math.min(520, Math.floor((wrap.clientWidth - 16) / (wrap.clientWidth > 700 ? 2 : 1)))); c1.width = c2.width = w; c1.height = c2.height = Math.round(w * 0.7); draw(); }
    newData(); pIn.value = String(toV(S.p)); S.p = toP(+pIn.value); fitCurrent();
    window.addEventListener("resize", resize); resize(); showStats();
    if (h.curve !== "0") runCurve();
    window.addEventListener("hashchange", function () { location.reload(); });
    window.ddDemo = { state: S, API: API };
  };
})();
