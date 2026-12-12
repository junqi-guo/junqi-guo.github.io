/* Threshold / confusion matrix / ROC demo.
 * Self-written for the Hands-on AI & STEM Teaching Studio. Licence: MIT.
 * A sample is predicted positive when score >= threshold (the convention of scikit-learn's roc_curve).
 * Presets come from the URL hash, e.g. roc.html#model=weak&t=0.3
 */
(function () {
  "use strict";
  var M = window.StudioModels;
  function gauss(r) { var u = 1 - r(), v = r(); return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v); }
  function sigmoid(z) { return 1 / (1 + Math.exp(-z)); }
  var SEP = { good: 2.4, weak: 0.9, random: 0, rare: 2.4 };

  function makeData(model, seed) {
    var r = M.rng(seed), s = [], y = [];
    var nPos = model === "rare" ? 10 : 30, nNeg = model === "rare" ? 90 : 30;
    for (var i = 0; i < nPos + nNeg; i++) {
      var pos = i < nPos, sc;
      if (model === "perfect") sc = pos ? 0.62 + 0.36 * r() : 0.02 + 0.36 * r();
      else sc = sigmoid(1.5 * ((pos ? 1 : -1) * SEP[model] / 2 + gauss(r)));
      s.push(Math.round(sc * 1000) / 1000); y.push(pos ? 1 : 0);
    }
    return { s: s, y: y };
  }

  function confusion(d, t) {
    var c = { tp: 0, fp: 0, tn: 0, fn: 0 };
    for (var i = 0; i < d.s.length; i++) {
      var p = d.s[i] >= t;
      if (d.y[i]) { if (p) c.tp++; else c.fn++; } else { if (p) c.fp++; else c.tn++; }
    }
    return c;
  }

  // ROC points at every distinct score (plus "nothing positive"), and the AUC by the trapezoid rule
  function rocCurve(d) {
    var th = Array.from(new Set(d.s)).sort(function (a, b) { return b - a; });
    var P = d.y.filter(function (v) { return v; }).length, N = d.y.length - P;
    var pts = [{ t: Infinity, fpr: 0, tpr: 0 }];
    th.forEach(function (t) { var c = confusion(d, t); pts.push({ t: t, fpr: c.fp / N, tpr: c.tp / P }); });
    var auc = 0;
    for (var i = 1; i < pts.length; i++) auc += (pts[i].fpr - pts[i - 1].fpr) * (pts[i].tpr + pts[i - 1].tpr) / 2;
    return { pts: pts, auc: auc };
  }

  function readHash() {
    var o = {}; (location.hash || "").replace(/^#/, "").split("&").forEach(function (kv) { if (kv) { var p = kv.split("="); o[p[0]] = decodeURIComponent(p[1] || ""); } }); return o;
  }

  var H = readHash();
  var modelSel = document.getElementById("model"), thr = document.getElementById("thr"), thrv = document.getElementById("thrv");
  var strip = document.getElementById("strip"), sctx = strip.getContext("2d");
  var curve = document.getElementById("curve"), cctx = curve.getContext("2d");
  var state = { model: SEP[H.model] != null || H.model === "perfect" ? H.model : "good", seed: 3, t: H.t != null ? parseFloat(H.t) : 0.5 };
  modelSel.value = state.model; thr.value = state.t;
  var data = makeData(state.model, state.seed), roc = rocCurve(data);

  function fmt(x) { return isFinite(x) ? (100 * x).toFixed(1) + "%" : "–"; }

  // positions of the dots: stack dots that would overlap
  function layout() {
    var W = strip.width, pad = 30, out = [];
    [1, 0].forEach(function (cls, row) {
      var placed = [];
      data.s.forEach(function (sc, i) {
        if (data.y[i] !== cls) return;
        var x = pad + sc * (W - 2 * pad), k = 0;
        while (placed.some(function (p) { return Math.abs(p.x - x) < 9 && p.k === k; })) k++;
        placed.push({ x: x, k: k });
        out.push({ i: i, x: x, y: (row === 0 ? 122 : 238) - k * 9.5 });
      });
    });
    return out;
  }
  var dots = layout();

  function drawStrip() {
    var W = strip.width, Hh = strip.height, pad = 30, tx = pad + state.t * (W - 2 * pad);
    sctx.clearRect(0, 0, W, Hh);
    sctx.fillStyle = "rgba(58,127,193,0.10)"; sctx.fillRect(tx, 0, W - tx, Hh);
    sctx.fillStyle = "#52606d"; sctx.font = "12px sans-serif";
    sctx.fillText("Actually positive", 6, 40); sctx.textAlign = "right"; sctx.fillText("Actually negative", W - 6, 156); sctx.textAlign = "left";
    sctx.fillStyle = "#1f2933";
    sctx.textAlign = "right"; sctx.fillText("predicted negative ←", tx - 10, 15); sctx.textAlign = "left"; sctx.fillText("→ predicted positive", tx + 10, 15);
    sctx.strokeStyle = "#cbd2d9"; sctx.beginPath(); sctx.moveTo(0, 134); sctx.lineTo(W, 134); sctx.moveTo(0, 248); sctx.lineTo(W, 248); sctx.stroke();
    sctx.fillStyle = "#7b8794"; sctx.textAlign = "center";
    for (var g = 0; g <= 10; g++) { var gx = pad + g / 10 * (W - 2 * pad); sctx.fillText((g / 10).toFixed(1), gx, 263); }
    sctx.fillText("score given by the classifier", W / 2, 278); sctx.textAlign = "left";
    dots.forEach(function (d) {
      var pos = data.y[d.i] === 1, predPos = data.s[d.i] >= state.t, wrong = pos !== predPos;
      sctx.beginPath(); sctx.arc(d.x, d.y, 4.3, 0, 2 * Math.PI);
      sctx.fillStyle = pos ? "#3a7fc1" : "#d8574a"; sctx.fill();
      sctx.lineWidth = wrong ? 2 : 0.8; sctx.strokeStyle = wrong ? "#111" : "rgba(0,0,0,0.5)"; sctx.stroke();
    });
    sctx.strokeStyle = "#111"; sctx.lineWidth = 2.5; sctx.beginPath(); sctx.moveTo(tx, 22); sctx.lineTo(tx, 248); sctx.stroke();
    sctx.fillStyle = "#111"; sctx.beginPath(); sctx.moveTo(tx - 7, 22); sctx.lineTo(tx + 7, 22); sctx.lineTo(tx, 32); sctx.fill();
  }

  function drawCurve() {
    var S = curve.width, m = 44, w = S - m - 12;
    function px(fpr, tpr) { return [m + fpr * w, 12 + (1 - tpr) * w]; }
    cctx.clearRect(0, 0, S, S);
    cctx.strokeStyle = "#e4e7eb"; cctx.lineWidth = 1;
    for (var g = 0; g <= 10; g++) { var a = px(g / 10, 0), b = px(g / 10, 1), c = px(0, g / 10), d = px(1, g / 10); cctx.beginPath(); cctx.moveTo(a[0], a[1]); cctx.lineTo(b[0], b[1]); cctx.moveTo(c[0], c[1]); cctx.lineTo(d[0], d[1]); cctx.stroke(); }
    cctx.strokeStyle = "#9aa5b1"; cctx.setLineDash([5, 4]); var o = px(0, 0), e = px(1, 1); cctx.beginPath(); cctx.moveTo(o[0], o[1]); cctx.lineTo(e[0], e[1]); cctx.stroke(); cctx.setLineDash([]);
    cctx.fillStyle = "rgba(58,127,193,0.12)"; cctx.beginPath(); cctx.moveTo(px(0, 0)[0], px(0, 0)[1]);
    roc.pts.forEach(function (p) { var q = px(p.fpr, p.tpr); cctx.lineTo(q[0], q[1]); });
    cctx.lineTo(px(1, 0)[0], px(1, 0)[1]); cctx.closePath(); cctx.fill();
    cctx.strokeStyle = "#1f2933"; cctx.lineWidth = 2; cctx.beginPath();
    roc.pts.forEach(function (p, i) { var q = px(p.fpr, p.tpr); if (i) cctx.lineTo(q[0], q[1]); else cctx.moveTo(q[0], q[1]); });
    cctx.stroke();
    var c0 = confusion(data, state.t), P = c0.tp + c0.fn, N = c0.fp + c0.tn, cur = px(c0.fp / N, c0.tp / P);
    cctx.beginPath(); cctx.arc(cur[0], cur[1], 7, 0, 2 * Math.PI); cctx.fillStyle = "#e5a228"; cctx.fill(); cctx.strokeStyle = "#111"; cctx.lineWidth = 1.5; cctx.stroke();
    cctx.fillStyle = "#1f2933"; cctx.font = "13px sans-serif";
    cctx.fillText("False positive rate (FPR)", m + w / 2 - 70, S - 4);
    cctx.save(); cctx.translate(13, 12 + w / 2 + 70); cctx.rotate(-Math.PI / 2); cctx.fillText("True positive rate (recall)", 0, 0); cctx.restore();
    cctx.fillText("AUC = " + roc.auc.toFixed(3), m + w - 104, 12 + w - 12);
    for (var k = 0; k <= 10; k += 5) { var t1 = px(k / 10, 0), t2 = px(0, k / 10); cctx.fillStyle = "#7b8794"; cctx.fillText((k / 10).toFixed(1), t1[0] - 8, t1[1] + 15); cctx.fillText((k / 10).toFixed(1), m - 28, t2[1] + 4); }
  }

  function render() {
    thrv.textContent = state.t.toFixed(2);
    var c = confusion(data, state.t), P = c.tp + c.fn, N = c.fp + c.tn;
    ["tp", "fn", "fp", "tn"].forEach(function (k) { document.getElementById(k).textContent = c[k]; });
    var prec = c.tp / (c.tp + c.fp), rec = c.tp / P, f1 = 2 * prec * rec / (prec + rec);
    document.getElementById("metrics").innerHTML =
      "<span>Accuracy</span><b>" + fmt((c.tp + c.tn) / (P + N)) + "</b>" +
      "<span>Precision</span><b>" + fmt(prec) + "</b>" +
      "<span>Recall = TPR</span><b>" + fmt(rec) + "</b>" +
      "<span>False positive rate</span><b>" + fmt(c.fp / N) + "</b>" +
      "<span>F1 score</span><b>" + (isFinite(f1) ? f1.toFixed(3) : "–") + "</b>" +
      "<span>Positives / negatives</span><b>" + P + " / " + N + "</b>";
    drawStrip(); drawCurve();
  }

  function setT(t) { state.t = Math.max(0, Math.min(1, Math.round(t * 100) / 100)); thr.value = state.t; render(); }
  thr.addEventListener("input", function () { setT(parseFloat(thr.value)); });
  var drag = false;
  function stripT(e) { var r = strip.getBoundingClientRect(), x = (e.clientX - r.left) / r.width * strip.width; return (x - 30) / (strip.width - 60); }
  strip.addEventListener("pointerdown", function (e) { e.preventDefault(); drag = true; strip.setPointerCapture(e.pointerId); setT(stripT(e)); });
  strip.addEventListener("pointermove", function (e) { if (drag) setT(stripT(e)); });
  strip.addEventListener("pointerup", function () { drag = false; });
  strip.addEventListener("pointercancel", function () { drag = false; });
  modelSel.addEventListener("change", function () { state.model = modelSel.value; reload(); });
  document.getElementById("newdata").addEventListener("click", function () { state.seed++; reload(); });
  document.getElementById("best").addEventListener("click", function () {
    var best = 0, bt = 0.5;
    for (var t = 0; t <= 1.0001; t += 0.01) { var c = confusion(data, t), a = c.tp + c.tn; if (a > best) { best = a; bt = t; } }
    setT(bt);
  });
  function reload() { data = makeData(state.model, state.seed); roc = rocCurve(data); dots = layout(); render(); }
  window.addEventListener("hashchange", function () { location.reload(); });
  render();
  window.rocDemo = { makeData: makeData, confusion: confusion, rocCurve: rocCurve, state: state, data: function () { return data; } };
})();
