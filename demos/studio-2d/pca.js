/* PCA on points you place and drag. Self-written for the Hands-on AI & STEM Teaching Studio. Licence: MIT.
 * Works with mouse and touch, needs no keyboard, reads presets from the URL hash, e.g. pca.html#data=outlier&proj=1
 * The principal components are the eigenvectors of the sample covariance matrix (divided by n - 1, as in
 * scikit-learn's PCA.explained_variance_). World coordinates run from -5 to 5 on both axes (y points up).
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
  function cloud(r, X, n, cx, cy, s1, s2, deg) {
    var a = deg * Math.PI / 180, c = Math.cos(a), s = Math.sin(a);
    for (var i = 0; i < n; i++) { var u = s1 * gauss(r), v = s2 * gauss(r); X.push([cx + c * u - s * v, cy + s * u + c * v]); }
  }
  var PRESETS = {
    correlated: { label: "Stretched cloud", make: function (r, X) { cloud(r, X, 40, 0.3, 0.2, 1.9, 0.55, 32); } },
    round: { label: "Round cloud", make: function (r, X) { cloud(r, X, 40, 0, 0, 1.2, 1.2, 0); } },
    line: { label: "Almost a line", make: function (r, X) { cloud(r, X, 30, 0, 0, 2.2, 0.12, -25); } },
    groups: { label: "Two groups", make: function (r, X) { cloud(r, X, 20, -2, -1.3, 0.6, 0.6, 0); cloud(r, X, 20, 2, 1.3, 0.6, 0.6, 0); } },
    outlier: { label: "Stretched cloud + outlier", make: function (r, X) { cloud(r, X, 30, -0.5, 0.2, 1.8, 0.4, 10); X.push([1.2, 4.3]); } },
    empty: { label: "Empty — add your own", make: function () {} },
  };

  // PCA of 2-D points: mean, covariance (n - 1), eigenvalues l1 >= l2 and unit eigenvectors
  function pca(X) {
    var n = X.length; if (n < 2) return null;
    var mx = 0, my = 0; X.forEach(function (p) { mx += p[0]; my += p[1]; }); mx /= n; my /= n;
    var a = 0, b = 0, c = 0; X.forEach(function (p) { var dx = p[0] - mx, dy = p[1] - my; a += dx * dx; b += dx * dy; c += dy * dy; });
    a /= n - 1; b /= n - 1; c /= n - 1;
    var tr = a + c, det = a * c - b * b, disc = Math.sqrt(Math.max(0, tr * tr / 4 - det));
    var l1 = tr / 2 + disc, l2 = tr / 2 - disc, v1;
    if (Math.abs(b) > 1e-12) v1 = [l1 - c, b]; else v1 = a >= c ? [1, 0] : [0, 1];
    var len = Math.hypot(v1[0], v1[1]); v1 = [v1[0] / len, v1[1] / len];
    if (v1[0] < 0 || (v1[0] === 0 && v1[1] < 0)) v1 = [-v1[0], -v1[1]];   // a fixed sign, so the arrow does not flip while dragging
    var v2 = [-v1[1], v1[0]];
    var scores = X.map(function (p) { return (p[0] - mx) * v1[0] + (p[1] - my) * v1[1]; });
    var recon = 0; X.forEach(function (p) { var dx = p[0] - mx, dy = p[1] - my, s = dx * v2[0] + dy * v2[1]; recon += s * s; });
    return { mean: [mx, my], cov: [[a, b], [b, c]], l1: Math.max(l1, 0), l2: Math.max(l2, 0), v1: v1, v2: v2, scores: scores, reconError: recon / n };
  }
  if (typeof module !== "undefined" && module.exports) { module.exports = { pca: pca, PRESETS: PRESETS, rng: rng }; return; }

  function readHash() {
    var out = {}; (location.hash || "").replace(/^#/, "").split("&").forEach(function (kv) { if (!kv) return; var p = kv.split("="); out[decodeURIComponent(p[0])] = decodeURIComponent(p[1] || ""); });
    return out;
  }
  function el(tag, attrs, parent, text) {
    var e = document.createElement(tag); for (var k in attrs || {}) e.setAttribute(k, attrs[k]);
    if (text != null) e.textContent = text; if (parent) parent.appendChild(e); return e;
  }

  window.PCADemo = function () {
    var hash = readHash(), root = document.getElementById("app");
    var S = { X: [], history: [], proj: hash.proj === "1", recon: hash.recon === "1", pc2: hash.pc2 !== "0", drag: -1 };
    var wrap = el("div", { "class": "s2d" }, root);
    var left = el("div", { "class": "s2d-left" }, wrap);
    var canvas = el("canvas", { width: SIZE, height: SIZE, "class": "s2d-canvas", "aria-label": "Data plane: tap to add a point, drag a point to move it" }, left);
    el("div", { "class": "s2d-hint" }, left, "Tap empty space to add a point; drag a point to move it. Below: the same points described by one number each (their PC1 score).");
    var strip = el("canvas", { width: SIZE, height: 64, "class": "s2d-canvas pca-strip", "aria-label": "One-dimensional PCA scores" }, left);
    var side = el("div", { "class": "s2d-side" }, wrap);
    var ctx = canvas.getContext("2d"), sctx = strip.getContext("2d");

    var rd = el("div", { "class": "s2d-row" }, side); el("label", { "class": "s2d-label", "for": "p-data" }, rd, "Data");
    var sel = el("select", { id: "p-data" }, rd);
    Object.keys(PRESETS).forEach(function (k) { el("option", { value: k }, sel, PRESETS[k].label); });
    sel.value = PRESETS[hash.data] ? hash.data : "correlated";
    sel.addEventListener("change", function () { loadPreset(sel.value); });
    function check(id, label, key) {
      var r = el("div", { "class": "s2d-row" }, side); var c = el("input", { id: id, type: "checkbox" }, r);
      el("label", { "for": id }, r, " " + label); c.checked = S[key]; c.addEventListener("change", function () { S[key] = c.checked; draw(); });
    }
    check("p-proj", "Show projections onto PC1", "proj");
    check("p-recon", "Show 1-D reconstruction", "recon");
    check("p-pc2", "Show PC2", "pc2");
    var rt = el("div", { "class": "s2d-row" }, side); el("span", { "class": "s2d-label" }, rt, "Transform");
    function transform(label, f) { var b = el("button", { type: "button" }, rt, label); b.addEventListener("click", function () { var P = pca(S.X); if (!P && S.X.length !== 1) return; snapshot(); var m = P ? P.mean : S.X[0]; S.X = S.X.map(function (p) { var q = f(p[0] - m[0], p[1] - m[1]); return clampPt([m[0] + q[0], m[1] + q[1]]); }); draw(); }); }
    transform("Rotate 15°", function (x, y) { var a = Math.PI / 12, c = Math.cos(a), s = Math.sin(a); return [c * x - s * y, s * x + c * y]; });
    transform("Stretch x", function (x, y) { return [1.25 * x, y]; });
    transform("Squeeze x", function (x, y) { return [0.8 * x, y]; });
    var ar = el("div", { "class": "s2d-row" }, side);
    var bU = el("button", { type: "button" }, ar, "Undo"), bC = el("button", { type: "button" }, ar, "Clear all"), bR = el("button", { type: "button" }, ar, "Reset data");
    bU.addEventListener("click", function () { if (S.history.length) { S.X = S.history.pop(); draw(); } });
    bC.addEventListener("click", function () { snapshot(); S.X = []; draw(); });
    bR.addEventListener("click", function () { loadPreset(sel.value); });
    var stats = el("div", { "class": "s2d-stats", "aria-live": "polite" }, side);

    function clampPt(p) { return [Math.round(Math.max(-4.9, Math.min(4.9, p[0])) * 1000) / 1000, Math.round(Math.max(-4.9, Math.min(4.9, p[1])) * 1000) / 1000]; }
    function snapshot() { S.history.push(S.X.map(function (p) { return p.slice(); })); if (S.history.length > 50) S.history.shift(); }
    function loadPreset(name) { var X = []; PRESETS[name].make(rng(31 + name.length * 13), X); S.X = X.map(clampPt); S.history = []; draw(); }
    function toPx(p) { return [(p[0] + 5) / 10 * SIZE, (5 - p[1]) / 10 * SIZE]; }
    function fromEvent(e) { var r = canvas.getBoundingClientRect(); return [((e.clientX - r.left) / r.width) * 10 - 5, 5 - ((e.clientY - r.top) / r.height) * 10]; }
    function arrow(from, to, color, w) {
      var a = toPx(from), b = toPx(to), ang = Math.atan2(b[1] - a[1], b[0] - a[0]);
      ctx.strokeStyle = color; ctx.fillStyle = color; ctx.lineWidth = w; ctx.beginPath(); ctx.moveTo(a[0], a[1]); ctx.lineTo(b[0], b[1]); ctx.stroke();
      ctx.beginPath(); ctx.moveTo(b[0], b[1]); ctx.lineTo(b[0] - 11 * Math.cos(ang - 0.4), b[1] - 11 * Math.sin(ang - 0.4)); ctx.lineTo(b[0] - 11 * Math.cos(ang + 0.4), b[1] - 11 * Math.sin(ang + 0.4)); ctx.closePath(); ctx.fill();
    }

    function draw() {
      ctx.fillStyle = "#fafafa"; ctx.fillRect(0, 0, SIZE, SIZE);
      ctx.strokeStyle = "rgba(0,0,0,0.2)"; ctx.lineWidth = 1;
      ctx.beginPath(); ctx.moveTo(0, SIZE / 2); ctx.lineTo(SIZE, SIZE / 2); ctx.moveTo(SIZE / 2, 0); ctx.lineTo(SIZE / 2, SIZE); ctx.stroke();
      ctx.fillStyle = "rgba(0,0,0,0.45)"; ctx.font = "12px sans-serif"; ctx.fillText("x₁", SIZE - 18, SIZE / 2 - 6); ctx.fillText("x₂", SIZE / 2 + 6, 14);
      var P = pca(S.X);
      if (P) {
        var m = P.mean, v1 = P.v1, v2 = P.v2;
        // the PC1 line across the whole plane
        var A = toPx([m[0] - 15 * v1[0], m[1] - 15 * v1[1]]), B = toPx([m[0] + 15 * v1[0], m[1] + 15 * v1[1]]);
        ctx.strokeStyle = "rgba(216,87,74,0.35)"; ctx.lineWidth = 1.5; ctx.setLineDash([6, 4]); ctx.beginPath(); ctx.moveTo(A[0], A[1]); ctx.lineTo(B[0], B[1]); ctx.stroke(); ctx.setLineDash([]);
        if (S.proj) {
          ctx.strokeStyle = "rgba(31,41,51,0.45)"; ctx.lineWidth = 1;
          S.X.forEach(function (p, i) { var q = toPx([m[0] + P.scores[i] * v1[0], m[1] + P.scores[i] * v1[1]]), a = toPx(p); ctx.beginPath(); ctx.moveTo(a[0], a[1]); ctx.lineTo(q[0], q[1]); ctx.stroke(); });
        }
        if (S.recon) {
          S.X.forEach(function (p, i) { var q = toPx([m[0] + P.scores[i] * v1[0], m[1] + P.scores[i] * v1[1]]); ctx.beginPath(); ctx.arc(q[0], q[1], 4, 0, 2 * Math.PI); ctx.fillStyle = "#fff"; ctx.fill(); ctx.lineWidth = 2; ctx.strokeStyle = "#d8574a"; ctx.stroke(); });
        }
      }
      S.X.forEach(function (p, i) { var a = toPx(p); ctx.beginPath(); ctx.arc(a[0], a[1], i === S.drag ? 7 : 5, 0, 2 * Math.PI); ctx.fillStyle = "#3a7fc1"; ctx.fill(); ctx.lineWidth = 1.2; ctx.strokeStyle = "#1f2933"; ctx.stroke(); });
      if (P) {
        var s1 = 2 * Math.sqrt(P.l1), s2 = 2 * Math.sqrt(P.l2), mm = P.mean;
        arrow(mm, [mm[0] + s1 * P.v1[0], mm[1] + s1 * P.v1[1]], "#c0392b", 3.5);
        if (S.pc2 && s2 > 0.05) arrow(mm, [mm[0] + s2 * P.v2[0], mm[1] + s2 * P.v2[1]], "#1f6fb2", 3);
        var c = toPx(mm); ctx.fillStyle = "#111"; ctx.fillRect(c[0] - 5, c[1] - 1, 10, 2); ctx.fillRect(c[0] - 1, c[1] - 5, 2, 10);
      }
      drawStrip(P);
      if (!P) { stats.innerHTML = "Add at least two points."; return; }
      var tot = P.l1 + P.l2, r1 = tot > 0 ? P.l1 / tot : 1, ang = Math.atan2(P.v1[1], P.v1[0]) * 180 / Math.PI;
      function f(v) { return (v >= 0 ? "&nbsp;" : "") + v.toFixed(3); }
      stats.innerHTML = "Points: <b>" + S.X.length + "</b><br>" +
        "Covariance matrix:<br><span class='mono'>[ " + f(P.cov[0][0]) + "  " + f(P.cov[0][1]) + " ]<br>[ " + f(P.cov[1][0]) + "  " + f(P.cov[1][1]) + " ]</span><br>" +
        "<span style='color:#c0392b'>PC1</span> = (" + P.v1[0].toFixed(3) + ", " + P.v1[1].toFixed(3) + "), angle " + ang.toFixed(1) + "°, variance λ₁ = <b>" + P.l1.toFixed(3) + "</b><br>" +
        "<span style='color:#1f6fb2'>PC2</span> = (" + P.v2[0].toFixed(3) + ", " + P.v2[1].toFixed(3) + "), variance λ₂ = <b>" + P.l2.toFixed(3) + "</b><br>" +
        "Explained by PC1: <b>" + (100 * r1).toFixed(1) + "%</b>" +
        "<div class='pca-bar'><span style='width:" + (100 * r1).toFixed(1) + "%'></span></div>" +
        "Mean squared distance from PC1 line (1-D reconstruction error): <b>" + P.reconError.toFixed(3) + "</b>";
    }
    function drawStrip(P) {
      var W = SIZE, H = 64; sctx.fillStyle = "#fafafa"; sctx.fillRect(0, 0, W, H);
      sctx.strokeStyle = "rgba(192,57,43,0.6)"; sctx.lineWidth = 1.5; sctx.beginPath(); sctx.moveTo(10, H / 2); sctx.lineTo(W - 10, H / 2); sctx.stroke();
      sctx.fillStyle = "rgba(0,0,0,0.5)"; sctx.font = "11px sans-serif"; sctx.fillText("PC1 score", 8, 13);
      if (!P) return;
      sctx.fillText("0 (mean)", W / 2 - 22, H - 5); sctx.fillRect(W / 2 - 0.5, H / 2 - 8, 1, 16);
      P.scores.forEach(function (s) { var x = W / 2 + s / 7 * (W / 2 - 14); x = Math.max(6, Math.min(W - 6, x)); sctx.beginPath(); sctx.arc(x, H / 2, 4, 0, 2 * Math.PI); sctx.fillStyle = "rgba(58,127,193,0.75)"; sctx.fill(); sctx.lineWidth = 1; sctx.strokeStyle = "#1f2933"; sctx.stroke(); });
    }

    canvas.addEventListener("pointerdown", function (e) {
      e.preventDefault(); var w = fromEvent(e), best = -1, bd = 0.35;
      S.X.forEach(function (p, i) { var d = Math.hypot(p[0] - w[0], p[1] - w[1]); if (d < bd) { bd = d; best = i; } });
      snapshot();
      if (best >= 0) { S.drag = best; canvas.setPointerCapture(e.pointerId); }
      else if (Math.abs(w[0]) < 4.95 && Math.abs(w[1]) < 4.95) S.X.push(clampPt(w));
      draw();
    });
    canvas.addEventListener("pointermove", function (e) { if (S.drag < 0) return; S.X[S.drag] = clampPt(fromEvent(e)); draw(); });
    function end() { if (S.drag >= 0) { S.drag = -1; draw(); } }
    canvas.addEventListener("pointerup", end); canvas.addEventListener("pointercancel", end);

    loadPreset(sel.value);
    window.addEventListener("hashchange", function () { location.reload(); });
    window.pcaDemo = { S: S, pca: pca, draw: draw, loadPreset: loadPreset };
  };
})();
