/* Linear regression y = w·x + b: data plane, loss contours in (w, b), gradient descent, the normal equation and
 * feature scaling. Self-written for the Hands-on AI & STEM Teaching Studio. Licence: MIT.
 * Works with mouse and touch, needs no keyboard, reads presets from the URL hash,
 * e.g. linreg.html#data=offset&scale=1&lr=0.5&steps=20
 * Loss: J(w, b) = (1/n) Σ (w·xᵢ + b − yᵢ)²  (mean squared error), gradient ∇J = (2/n) Xᵀ(Xθ − y).
 */
(function () {
  "use strict";
  var SIZE = 420, GRID = 110;

  function rng(seed) {
    var s = seed >>> 0;
    return function () {
      s = (s + 0x6D2B79F5) >>> 0; var t = s;
      t = Math.imul(t ^ (t >>> 15), t | 1); t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  }
  function gauss(r) { var u = 1 - r(), v = r(); return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v); }
  function line(r, X, n, lo, hi, w, b, s, dec) {
    var k = Math.pow(10, dec);
    for (var i = 0; i < n; i++) { var x = lo + (hi - lo) * r(); X.push([Math.round(x * k) / k, Math.round((w * x + b + s * gauss(r)) * 100) / 100]); }
  }
  var PRESETS = {
    centred: { label: "x around zero", xr: [-5, 5], yr: [-5, 5], make: function (r, X) { line(r, X, 24, -4, 4, 0.8, 1, 0.8, 2); } },
    offset: { label: "x far from zero (6 to 14)", xr: [5, 15], yr: [-4, 8], make: function (r, X) { line(r, X, 24, 6, 14, 0.8, -6, 0.8, 2); } },
    units: { label: "x in large units (100 to 300)", xr: [80, 320], yr: [0, 9], make: function (r, X) { line(r, X, 24, 100, 300, 0.02, 1, 0.6, 0); } },
    empty: { label: "Empty — add your own", xr: [-5, 5], yr: [-5, 5], make: function () {} },
  };

  /* ---------- the model ---------- */
  // moments of the data in the representation used for fitting (raw x, or standardised z = (x − μ)/σ)
  function moments(X, scale) {
    var n = X.length, mx = 0, sx = 1;
    if (scale && n) {
      X.forEach(function (p) { mx += p[0]; }); mx /= n;
      var v = 0; X.forEach(function (p) { v += (p[0] - mx) * (p[0] - mx); }); v /= n;   // population σ, as StandardScaler
      sx = v > 0 ? Math.sqrt(v) : 1;
    }
    var a = 0, c = 0, e = 0, f = 0, g = 0;
    X.forEach(function (p) { var x = (p[0] - mx) / sx, y = p[1]; a += x * x; c += x; e += x * y; f += y; g += y * y; });
    return { n: n, mx: mx, sx: sx, a: a / n, c: c / n, e: e / n, f: f / n, g: g / n,
      XtX: [[a, c], [c, n]], Xty: [e, f] };
  }
  function loss(M, w, b) { return M.a * w * w + 2 * M.c * w * b + b * b - 2 * M.e * w - 2 * M.f * b + M.g; }
  function grad(M, w, b) { return [2 * (M.a * w + M.c * b - M.e), 2 * (M.c * w + b - M.f)]; }
  // normal equation θ = (XᵀX)⁻¹ Xᵀy for the 2 × 2 system
  function solve(M) {
    var A = M.XtX, det = A[0][0] * A[1][1] - A[0][1] * A[1][0];
    if (!(Math.abs(det) > 1e-12 * Math.max(1, A[0][0] * A[1][1]))) return null;
    var w = (A[1][1] * M.Xty[0] - A[0][1] * M.Xty[1]) / det, b = (A[0][0] * M.Xty[1] - A[1][0] * M.Xty[0]) / det;
    return { w: w, b: b, det: det };
  }
  // eigenvalues of the Hessian H = 2 [[a, c], [c, 1]]
  function hessianEig(M) {
    var a = 2 * M.a, c = 2 * M.c, d = 2, tr = a + d, disc = Math.sqrt(Math.max(0, (a - d) * (a - d) / 4 + c * c));
    return [tr / 2 + disc, Math.max(tr / 2 - disc, 0)];
  }
  function gdStep(M, th, lr) { var g = grad(M, th[0], th[1]); return [th[0] - lr * g[0], th[1] - lr * g[1]]; }
  // number of steps until J − J* ≤ 0.001 (J(θ₀) − J*); -1 if it diverges, Infinity if more than `cap`
  function stepsNeeded(M, th0, lr, cap) {
    var opt = solve(M); if (!opt) return Infinity;
    var Js = loss(M, opt.w, opt.b), J0 = loss(M, th0[0], th0[1]), tol = 0.001 * Math.max(J0 - Js, 1e-15), th = th0.slice();
    for (var k = 0; k <= cap; k++) {
      var J = loss(M, th[0], th[1]);
      if (!isFinite(J) || J > 1e6 * (J0 + 1)) return -1;
      if (J - Js <= tol) return k;
      th = gdStep(M, th, lr);
    }
    return Infinity;
  }
  var API = { rng: rng, PRESETS: PRESETS, moments: moments, loss: loss, grad: grad, solve: solve, hessianEig: hessianEig, gdStep: gdStep, stepsNeeded: stepsNeeded };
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
  function contour(v, n, level) {
    var seg = [];
    function lerp(a, b) { return (level - a) / (b - a); }
    for (var i = 0; i < n - 1; i++) for (var j = 0; j < n - 1; j++) {
      var a = v[i * n + j], b = v[i * n + j + 1], c = v[(i + 1) * n + j + 1], d = v[(i + 1) * n + j], pts = [];
      if ((a > level) !== (b > level)) pts.push([j + lerp(a, b), i]);
      if ((b > level) !== (c > level)) pts.push([j + 1, i + lerp(b, c)]);
      if ((d > level) !== (c > level)) pts.push([j + lerp(d, c), i + 1]);
      if ((a > level) !== (d > level)) pts.push([j, i + lerp(a, d)]);
      if (pts.length === 2) seg.push(pts); else if (pts.length === 4) { seg.push([pts[0], pts[1]]); seg.push([pts[2], pts[3]]); }
    }
    return seg;
  }
  function fmt(v) {
    if (!isFinite(v)) return String(v);
    var a = Math.abs(v);
    if (a < 1e-12) return "0";
    if (a < 1e-3 || a >= 1e5) return v.toExponential(2);
    if (Math.abs(v - Math.round(v)) < 1e-9) return String(Math.round(v));
    return v.toFixed(a < 1 ? 4 : a < 100 ? 3 : 1);
  }

  window.LinRegDemo = function () {
    var hash = readHash(), root = document.getElementById("app");
    var S = { X: [], history: [], scale: hash.scale === "1", lr: 0.1, th0: [0, 0], path: [], solved: hash.solve === "1", drag: -1, timer: null, preset: "centred" };
    if (hash.w0 !== undefined) S.th0[0] = +hash.w0 || 0;
    if (hash.b0 !== undefined) S.th0[1] = +hash.b0 || 0;

    var wrap = el("div", { "class": "s2d lr-wrap" }, root);
    var colA = el("div", { "class": "lr-col" }, wrap), colB = el("div", { "class": "lr-col" }, wrap);
    el("div", { "class": "lr-title" }, colA, "Data: y against x");
    var cData = el("canvas", { width: SIZE, height: SIZE, "class": "s2d-canvas", "aria-label": "Data plane: tap to add a point, drag a point to move it" }, colA);
    el("div", { "class": "s2d-hint" }, colA, "Tap to add a point; drag a point to move it. Blue line: current gradient-descent fit. Red line: exact solution.");
    var ttl = el("div", { "class": "lr-title" }, colB, "Loss J(w, b): contour lines");
    var cPar = el("canvas", { width: SIZE, height: SIZE, "class": "s2d-canvas", "aria-label": "Parameter plane: tap to choose the starting point of gradient descent" }, colB);
    el("div", { "class": "s2d-hint" }, colB, "Tap to choose where gradient descent starts. ★ = minimum (normal equation).");
    var side = el("div", { "class": "s2d-side lr-side" }, wrap);
    var dctx = cData.getContext("2d"), pctx = cPar.getContext("2d");

    var rd = el("div", { "class": "s2d-row" }, side); el("label", { "class": "s2d-label", "for": "l-data" }, rd, "Data");
    var sel = el("select", { id: "l-data" }, rd);
    Object.keys(PRESETS).forEach(function (k) { el("option", { value: k }, sel, PRESETS[k].label); });
    sel.value = PRESETS[hash.data] ? hash.data : "centred";
    sel.addEventListener("change", function () { loadPreset(sel.value, true); });

    var rs = el("div", { "class": "s2d-row" }, side); var cb = el("input", { id: "l-scale", type: "checkbox" }, rs);
    el("label", { "for": "l-scale" }, rs, " Standardise x  (z = (x − mean) / std)"); cb.checked = S.scale;
    cb.addEventListener("change", function () { S.scale = cb.checked; S.th0 = [0, 0]; restart(true); });

    var rl = el("div", { "class": "s2d-row s2d-ctrl" }, side); el("label", { "class": "s2d-label", "for": "l-lr" }, rl, "Learning rate");
    var lrIn = el("input", { id: "l-lr", type: "range", min: "-6", max: "0.3", step: "0.025" }, rl);
    var lrVal = el("span", { "class": "s2d-val" }, rl);
    lrIn.addEventListener("input", function () { setLr(Math.pow(10, +lrIn.value), false); });
    var rb = el("div", { "class": "s2d-row" }, side);
    var bBest = el("button", { type: "button" }, rb, "Rate 2/(λmax + λmin)");
    bBest.addEventListener("click", function () { var M = model(), l = hessianEig(M); setLr(2 / (l[0] + l[1]), true); });

    var rg = el("div", { "class": "s2d-row" }, side);
    var bStep = el("button", { type: "button" }, rg, "Step"), bRun = el("button", { type: "button" }, rg, "Run"), bRe = el("button", { type: "button" }, rg, "Restart");
    var bSolve = el("button", { type: "button", "class": "lr-solve" }, rg, "Solve: normal equation");
    bStep.addEventListener("click", function () { stop(); step(1); draw(); });
    bRun.addEventListener("click", function () { if (S.timer) stop(); else start(); });
    bRe.addEventListener("click", function () { stop(); restart(false); });
    bSolve.addEventListener("click", function () { S.solved = true; draw(); });
    var ar = el("div", { "class": "s2d-row" }, side);
    var bU = el("button", { type: "button" }, ar, "Undo"), bC = el("button", { type: "button" }, ar, "Clear all"), bR = el("button", { type: "button" }, ar, "Reset data");
    bU.addEventListener("click", function () { if (S.history.length) { S.X = S.history.pop(); restart(false); } });
    bC.addEventListener("click", function () { snapshot(); S.X = []; restart(false); });
    bR.addEventListener("click", function () { loadPreset(sel.value, true); });
    var stats = el("div", { "class": "s2d-stats", "aria-live": "polite" }, side);
    var panel = el("div", { "class": "s2d-panel" }, side);

    function model() { return moments(S.X, S.scale); }
    function setLr(v, syncSlider) { S.lr = v; lrVal.textContent = fmt(v); if (syncSlider !== false) lrIn.value = String(Math.log10(v)); else lrIn.value = String(Math.log10(v)); stop(); restart(false); }
    function snapshot() { S.history.push(S.X.map(function (p) { return p.slice(); })); if (S.history.length > 50) S.history.shift(); }
    function loadPreset(name, resetStart) { S.preset = name; var X = []; PRESETS[name].make(rng(17 + name.length * 7), X); S.X = X; S.history = []; if (resetStart) S.th0 = [0, 0]; stop(); restart(false); }
    function restart(keepSolved) { S.path = [S.th0.slice()]; if (!keepSolved) S.solved = S.solved && S.X.length > 1; draw(); }
    function step(k) {
      if (S.X.length < 2) return;
      var M = model(), th = S.path[S.path.length - 1];
      for (var i = 0; i < k; i++) { th = gdStep(M, th, S.lr); if (!isFinite(th[0]) || !isFinite(th[1]) || Math.abs(th[0]) > 1e9 || Math.abs(th[1]) > 1e9) break; S.path.push(th); }
      if (S.path.length > 5000) S.path = S.path.slice(S.path.length - 5000);
    }
    // each Run animates up to 600 steps: one per frame at first, then five per frame
    function start() { var done = 0; S.timer = setInterval(function () { var k = done < 40 ? 1 : 5; step(k); done += k; draw(); var M = model(), o = solve(M), th = S.path[S.path.length - 1];
      if (done >= 600 || !o || Math.abs(loss(M, th[0], th[1]) - loss(M, o.w, o.b)) < 1e-9 * Math.max(1, loss(M, o.w, o.b))) stop(); }, 60); bRun.textContent = "Pause"; }
    function stop() { if (S.timer) clearInterval(S.timer); S.timer = null; bRun.textContent = "Run"; }

    // world <-> pixels
    function dView() { var P = PRESETS[S.preset]; return { xr: P.xr, yr: P.yr }; }
    function dPx(p) { var v = dView(); return [(p[0] - v.xr[0]) / (v.xr[1] - v.xr[0]) * SIZE, (v.yr[1] - p[1]) / (v.yr[1] - v.yr[0]) * SIZE]; }
    function dWorld(e) { var v = dView(), r = cData.getBoundingClientRect(); return [v.xr[0] + (e.clientX - r.left) / r.width * (v.xr[1] - v.xr[0]), v.yr[1] - (e.clientY - r.top) / r.height * (v.yr[1] - v.yr[0])]; }
    var pv = null;   // parameter-plane view
    function pView(M, opt) {
      var pts = [S.th0]; if (opt) pts.push([opt.w, opt.b]);
      var w0 = Math.min.apply(null, pts.map(function (p) { return p[0]; })), w1 = Math.max.apply(null, pts.map(function (p) { return p[0]; }));
      var b0 = Math.min.apply(null, pts.map(function (p) { return p[1]; })), b1 = Math.max.apply(null, pts.map(function (p) { return p[1]; }));
      var pw = Math.max(0.35 * (w1 - w0), 0.5 * Math.max(Math.abs(w0), Math.abs(w1), 1e-6), 0.5), pb = Math.max(0.35 * (b1 - b0), 0.5 * Math.max(Math.abs(b0), Math.abs(b1), 1e-6), 0.5);
      if (S.preset === "units" && !S.scale) pw = Math.max(0.35 * (w1 - w0), 0.04);
      return { wr: [w0 - pw, w1 + pw], br: [b0 - pb, b1 + pb] };
    }
    function pPx(th) { return [(th[0] - pv.wr[0]) / (pv.wr[1] - pv.wr[0]) * SIZE, (pv.br[1] - th[1]) / (pv.br[1] - pv.br[0]) * SIZE]; }
    function pWorld(e) { var r = cPar.getBoundingClientRect(); return [pv.wr[0] + (e.clientX - r.left) / r.width * (pv.wr[1] - pv.wr[0]), pv.br[1] - (e.clientY - r.top) / r.height * (pv.br[1] - pv.br[0])]; }

    function axes(ctx, xr, yr, toPx, xl, yl) {
      ctx.fillStyle = "#fafafa"; ctx.fillRect(0, 0, SIZE, SIZE);
      ctx.strokeStyle = "rgba(0,0,0,0.25)"; ctx.lineWidth = 1; ctx.beginPath();
      if (xr[0] < 0 && xr[1] > 0) { var a = toPx([0, yr[0]]), b = toPx([0, yr[1]]); ctx.moveTo(a[0], a[1]); ctx.lineTo(b[0], b[1]); }
      if (yr[0] < 0 && yr[1] > 0) { var c = toPx([xr[0], 0]), d = toPx([xr[1], 0]); ctx.moveTo(c[0], c[1]); ctx.lineTo(d[0], d[1]); }
      ctx.stroke();
      ctx.fillStyle = "rgba(0,0,0,0.55)"; ctx.font = "11px sans-serif";
      ctx.fillText(xl + " from " + fmt(xr[0]) + " to " + fmt(xr[1]), 6, SIZE - 6);
      ctx.save(); ctx.translate(12, SIZE - 8); ctx.rotate(-Math.PI / 2); ctx.fillText(yl + " from " + fmt(yr[0]) + " to " + fmt(yr[1]), 16, 0); ctx.restore();
    }
    function drawLine(M, th, color, w, dash) {
      var v = dView(), xs = [v.xr[0], v.xr[1]];
      var pts = xs.map(function (x) { return dPx([x, th[0] * (x - M.mx) / M.sx + th[1]]); });
      dctx.strokeStyle = color; dctx.lineWidth = w; dctx.setLineDash(dash || []); dctx.beginPath(); dctx.moveTo(pts[0][0], pts[0][1]); dctx.lineTo(pts[1][0], pts[1][1]); dctx.stroke(); dctx.setLineDash([]);
    }

    function draw() {
      var M = model(), opt = S.X.length > 1 ? solve(M) : null, v = dView(), cur = S.path[S.path.length - 1];
      ttl.textContent = S.scale ? "Loss J(w, b) for standardised x: contour lines" : "Loss J(w, b): contour lines";
      // data plane
      axes(dctx, v.xr, v.yr, dPx, "x", "y");
      if (S.X.length > 1) {
        if (S.solved && opt) drawLine(M, [opt.w, opt.b], "#c0392b", 2.5);
        drawLine(M, cur, "#1f6fb2", 2, [7, 4]);
      }
      S.X.forEach(function (p, i) { var a = dPx(p); dctx.beginPath(); dctx.arc(a[0], a[1], i === S.drag ? 7 : 5, 0, 2 * Math.PI); dctx.fillStyle = "#3a7fc1"; dctx.fill(); dctx.lineWidth = 1.2; dctx.strokeStyle = "#1f2933"; dctx.stroke(); });
      // parameter plane
      pv = pView(M, opt);
      axes(pctx, pv.wr, pv.br, pPx, "w", "b");
      if (opt) {
        var vals = new Float64Array(GRID * GRID), Js = loss(M, opt.w, opt.b);
        for (var i = 0; i < GRID; i++) for (var j = 0; j < GRID; j++) {
          var w = pv.wr[0] + j / (GRID - 1) * (pv.wr[1] - pv.wr[0]), b = pv.br[1] - i / (GRID - 1) * (pv.br[1] - pv.br[0]);
          vals[i * GRID + j] = loss(M, w, b) - Js;
        }
        var D = Math.max(loss(M, S.th0[0], S.th0[1]) - Js, 1e-9), sc = SIZE / (GRID - 1);
        [0.0003, 0.002, 0.01, 0.04, 0.15, 0.4, 1, 2.5].forEach(function (f, k) {
          pctx.strokeStyle = "rgba(122,78,163," + (0.35 + 0.07 * k) + ")"; pctx.lineWidth = 1.1;
          contour(vals, GRID, f * D).forEach(function (sgm) { pctx.beginPath(); pctx.moveTo(sgm[0][0] * sc, sgm[0][1] * sc); pctx.lineTo(sgm[1][0] * sc, sgm[1][1] * sc); pctx.stroke(); });
        });
        var o = pPx([opt.w, opt.b]); pctx.font = "20px sans-serif"; pctx.fillStyle = "#c0392b"; pctx.fillText("★", o[0] - 8, o[1] + 7);
      }
      // gradient-descent path
      pctx.strokeStyle = "#1f6fb2"; pctx.lineWidth = 1.6; pctx.beginPath();
      S.path.forEach(function (th, i) { var q = pPx(th); q = [Math.max(-50, Math.min(SIZE + 50, q[0])), Math.max(-50, Math.min(SIZE + 50, q[1]))]; if (i) pctx.lineTo(q[0], q[1]); else pctx.moveTo(q[0], q[1]); });
      pctx.stroke();
      var n0 = Math.max(0, S.path.length - 200);
      for (var k2 = n0; k2 < S.path.length; k2++) { var q2 = pPx(S.path[k2]); pctx.beginPath(); pctx.arc(q2[0], q2[1], k2 === S.path.length - 1 ? 5 : 2.5, 0, 2 * Math.PI); pctx.fillStyle = k2 === 0 ? "#111" : "#1f6fb2"; pctx.fill(); }
      writeStats(M, opt, cur);
    }

    function writeStats(M, opt, cur) {
      lrVal.textContent = fmt(S.lr);
      if (S.X.length < 2 || !opt) { stats.innerHTML = "Add at least two points with different x."; panel.textContent = ""; return; }
      var L = hessianEig(M), Js = loss(M, opt.w, opt.b), Jc = loss(M, cur[0], cur[1]);
      var need = stepsNeeded(M, S.th0, S.lr, 100000), best = stepsNeeded(M, S.th0, 2 / (L[0] + L[1]), 100000);
      function steps(k) { return k < 0 ? "diverges" : k === Infinity ? "more than 100,000" : k.toLocaleString("en"); }
      var limit = 2 / L[0];
      stats.innerHTML = "Steps taken: <b>" + (S.path.length - 1) + "</b> &nbsp; Loss now: <b>" + fmt(Jc) + "</b> &nbsp; Minimum: <b>" + fmt(Js) + "</b><br>" +
        "Learning rate <b>" + fmt(S.lr) + "</b> — stable below 2/λ<sub>max</sub> = <b>" + fmt(limit) + "</b>" + (S.lr >= limit ? " <span style='color:#c0392b'>(too large: diverges)</span>" : "") + "<br>" +
        "Steps to get within 0.1% of the minimum: <b>" + steps(need) + "</b> at this rate, <b>" + steps(best) + "</b> at the rate 2/(λ<sub>max</sub> + λ<sub>min</sub>)<br>" +
        "Curvature of the loss (eigenvalues of the Hessian): λ<sub>max</sub> = <b>" + fmt(L[0]) + "</b>, λ<sub>min</sub> = <b>" + fmt(L[1]) + "</b>, ratio (condition number) <b>" + fmt(L[1] > 0 ? L[0] / L[1] : Infinity) + "</b>";
      var xn = S.scale ? "z" : "x", A = M.XtX;
      var back = S.scale ? "\nIn the original units: w = " + fmt(opt.w / M.sx) + ", b = " + fmt(opt.b - opt.w * M.mx / M.sx) + "\n(z = (x − " + fmt(M.mx) + ") / " + fmt(M.sx) + ")" : "";
      panel.textContent = "Normal equation  θ = (XᵀX)⁻¹ Xᵀy,  X = [" + xn + "  1]\n\n" +
        "XᵀX = [ " + fmt(A[0][0]) + "   " + fmt(A[0][1]) + " ]\n      [ " + fmt(A[1][0]) + "   " + fmt(A[1][1]) + " ]\n" +
        "Xᵀy = [ " + fmt(M.Xty[0]) + "   " + fmt(M.Xty[1]) + " ]\n\n" +
        (S.solved ? "θ = (w, b) = (" + fmt(opt.w) + ", " + fmt(opt.b) + ")" + back : "Press “Solve” to compute θ in one step.") +
        "\nGradient descent now: (w, b) = (" + fmt(cur[0]) + ", " + fmt(cur[1]) + ")";
    }

    // pointer handling: data plane (add / drag points) and parameter plane (choose the start)
    cData.addEventListener("pointerdown", function (e) {
      e.preventDefault(); var w = dWorld(e), v = dView(), best = -1, bd = 0.04 * (v.xr[1] - v.xr[0]);
      S.X.forEach(function (p, i) { var a = dPx(p), b = dPx(w), d = Math.hypot(a[0] - b[0], a[1] - b[1]) / SIZE * (v.xr[1] - v.xr[0]); if (d < bd) { bd = d; best = i; } });
      snapshot(); stop();
      if (best >= 0) { S.drag = best; try { cData.setPointerCapture(e.pointerId); } catch (err) { /* synthetic events have no capture */ } }
      else S.X.push(round(w));
      restart(false);
    });
    function round(p) { var v = dView(), k = (v.xr[1] - v.xr[0]) > 50 ? 1 : 100; return [Math.round(p[0] * k) / k, Math.round(p[1] * 100) / 100]; }
    cData.addEventListener("pointermove", function (e) { if (S.drag < 0) return; S.X[S.drag] = round(dWorld(e)); restart(false); });
    function end() { if (S.drag >= 0) { S.drag = -1; draw(); } }
    cData.addEventListener("pointerup", end); cData.addEventListener("pointercancel", end);
    cPar.addEventListener("pointerdown", function (e) { e.preventDefault(); if (!pv) return; stop(); var t = pWorld(e); S.th0 = [t[0], t[1]]; restart(true); });

    loadPreset(sel.value, false);
    var M0 = model(), L0 = hessianEig(M0);
    setLr(hash.lr !== undefined && +hash.lr > 0 ? +hash.lr : 0.9 * 2 / (L0[0] + L0[1]), true);
    if (+hash.steps > 0) { step(Math.min(+hash.steps, 5000)); draw(); }
    if (hash.run === "1") start();
    window.addEventListener("hashchange", function () { location.reload(); });
    window.linregDemo = { S: S, model: model, draw: draw, step: step, API: API };
  };
})();
