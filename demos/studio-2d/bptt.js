/* Backpropagation through time: gradient size at every time step while an RNN / LSTM / GRU learns to
 * remember the first symbol of a sequence. Self-written for the Hands-on AI & STEM Teaching Studio. Licence: MIT.
 * Uses rnnlib.js (checked against PyTorch autograd). URL presets: #cell=lstm&T=20&scale=1&clip=1&opt=sgd&train=200
 */
(function (root) {
  "use strict";
  var R = typeof window !== "undefined" ? window.StudioRNN : require("./rnnlib.js");
  var V = 6, H = 16, BATCH = 16, NTEST = 200;   // symbols: 0 = A, 1 = B (the one to remember), 2..5 = distractors

  function makeSeq(T, r) {
    var y = r() < 0.5 ? 0 : 1, xs = [y];
    for (var t = 1; t < T; t++) xs.push(2 + Math.floor(r() * 4));
    return { xs: xs, y: y };
  }

  function Model(cellType, scale, seed) {
    this.cell = R.makeCell(cellType, V, H, seed);
    for (var i = 0; i < this.cell.p.Whh.length; i++) this.cell.p.Whh[i] *= scale;
    // LSTM: forget-gate bias 1 (Jozefowicz et al., 2015), so that at the start the cell keeps most of its memory
    if (cellType === "lstm") for (var j = 0; j < H; j++) { this.cell.p.bih[H + j] = 1; this.cell.p.bhh[H + j] = 0; }
    this.out = R.makeDense(H, 2, seed + 1);
  }
  /* loss and gradients of one sequence; returns {loss, correct, dhNorms} */
  Model.prototype.grad = function (seq, gc, gd) {
    var cache = R.cellForward(this.cell, seq.xs, null), T = seq.xs.length;
    var z = R.denseForward(this.out, cache.h), ce = R.crossEntropy(z, seq.y);
    var dhs = new Array(T); dhs[T - 1] = R.denseBackward(this.out, cache.h, ce.dz, gd);
    var bw = R.cellBackward(cache, dhs, gc);
    return { loss: ce.loss, correct: (ce.p[1] > 0.5 ? 1 : 0) === seq.y, dhNorms: bw.dhNorms };
  };
  Model.prototype.predict = function (seq) {
    var cache = R.cellForward(this.cell, seq.xs, null);
    return R.softmax(R.denseForward(this.out, cache.h));
  };

  /* one training step on a batch: mean loss, clipping, Adam. st.norms[t] = mean over the batch of |dL/dh_t| for each sequence's loss */
  function trainStep(st) {
    var gc = R.zeroGrads(st.model.cell.p), gd = R.zeroGrads(st.model.out.p), loss = 0, acc = 0, T = st.T;
    var norms = new Float64Array(T);
    for (var b = 0; b < BATCH; b++) {
      var res = st.model.grad(makeSeq(T, st.r), gc, gd);
      loss += res.loss / BATCH; acc += res.correct ? 1 / BATCH : 0;
      for (var t = 0; t < T; t++) norms[t] += res.dhNorms[t] / BATCH;
    }
    [gc, gd].forEach(function (g) { for (var k in g) for (var i = 0; i < g[k].length; i++) g[k][i] /= BATCH; });
    var groups = [{ p: st.model.cell.p, g: gc }, { p: st.model.out.p, g: gd }];
    var gn = R.clipGrads(groups, st.clip ? 1.0 : 0);
    st.opt.step(groups);
    st.step++;
    st.hist.push({ loss: loss, gnorm: gn });
    st.norms = norms;
    return { loss: loss, gnorm: gn };
  }
  function testAccuracy(st) {
    var r = R.rng(777 + st.T), c = 0;
    for (var i = 0; i < NTEST; i++) { var s = makeSeq(st.T, r), p = st.model.predict(s); if ((p[1] > 0.5 ? 1 : 0) === s.y) c++; }
    return c / NTEST;
  }
  /* gradient profile of the current (untrained or trained) model without changing it */
  function probeNorms(st) {
    var gc = R.zeroGrads(st.model.cell.p), gd = R.zeroGrads(st.model.out.p), r = R.rng(4242), T = st.T, norms = new Float64Array(T);
    for (var b = 0; b < BATCH; b++) { var res = st.model.grad(makeSeq(T, r), gc, gd); for (var t = 0; t < T; t++) norms[t] += res.dhNorms[t] / BATCH; }
    return norms;
  }

  function newState(o) {
    var st = { cellType: o.cell, T: o.T, scale: o.scale, clip: o.clip, step: 0, hist: [], accHist: [] };
    st.model = new Model(o.cell, o.scale, 7);
    st.optName = o.opt;
    st.opt = o.opt === "adam" ? new R.Adam([{ p: st.model.cell.p }, { p: st.model.out.p }], 0.01) : { step: function (g) { R.sgdStep(g, 0.5); } };
    st.r = R.rng(2024);
    st.norms = probeNorms(st);
    st.acc = testAccuracy(st);
    st.accHist.push({ step: 0, acc: st.acc });
    return st;
  }

  /* ------------------------------------------------------------------ UI */
  function el(tag, attrs, parent, text) {
    var e = document.createElement(tag);
    for (var k in attrs || {}) e.setAttribute(k, attrs[k]);
    if (text != null) e.textContent = text;
    if (parent) parent.appendChild(e);
    return e;
  }
  function fmt(x) { if (!isFinite(x)) return String(x); if (x === 0) return "0"; var a = Math.abs(x); return a >= 1e4 || a < 1e-3 ? x.toExponential(1) : a >= 100 ? x.toFixed(0) : x.toPrecision(3); }

  function drawNorms(cv, norms) {
    var ctx = cv.getContext("2d"), W = cv.width, Hh = cv.height, L = 56, Rt = 10, Tp = 16, B = 40, T = norms.length;
    ctx.clearRect(0, 0, W, Hh);
    var lo = Infinity, hi = -Infinity;
    for (var t = 0; t < T; t++) if (norms[t] > 0) { lo = Math.min(lo, norms[t]); hi = Math.max(hi, norms[t]); }
    if (!isFinite(lo)) { lo = 1e-6; hi = 1; }
    var e0 = Math.floor(Math.log10(lo)), e1 = Math.ceil(Math.log10(hi)); if (e1 - e0 < 2) { e0 -= 1; e1 += 1; }
    var y = function (v) { return Tp + (Hh - Tp - B) * (1 - (Math.log10(Math.max(v, Math.pow(10, e0))) - e0) / (e1 - e0)); };
    ctx.strokeStyle = "#e4e7eb"; ctx.fillStyle = "#52606d"; ctx.font = "11px system-ui, sans-serif"; ctx.textAlign = "right"; ctx.textBaseline = "middle";
    var stepE = Math.max(1, Math.ceil((e1 - e0) / 8));
    for (var e = e0; e <= e1; e += stepE) { var yy = y(Math.pow(10, e)); ctx.beginPath(); ctx.moveTo(L, yy); ctx.lineTo(W - Rt, yy); ctx.stroke(); ctx.fillText("1e" + e, L - 4, yy); }
    var bw = (W - L - Rt) / T;
    for (t = 0; t < T; t++) {
      var v = norms[t], top = y(v);
      ctx.fillStyle = t === 0 ? "#c0392b" : "#1f6fb2";
      ctx.fillRect(L + t * bw + bw * 0.12, top, bw * 0.76, Hh - B - top);
    }
    ctx.fillStyle = "#52606d"; ctx.textAlign = "center"; ctx.textBaseline = "top";
    var lab = Math.max(1, Math.ceil(T / 12));
    for (t = 0; t < T; t += lab) ctx.fillText(String(t + 1), L + (t + 0.5) * bw, Hh - B + 4);
    ctx.fillText("time step t (red: step 1, where the symbol to remember was read)", (L + W) / 2, Hh - 18);
    ctx.save(); ctx.translate(12, (Tp + Hh - B) / 2); ctx.rotate(-Math.PI / 2); ctx.fillText("|∂L/∂h_t| (log scale)", 0, 0); ctx.restore();
  }

  function drawTraining(cv, st) {
    var ctx = cv.getContext("2d"), W = cv.width, Hh = cv.height, L = 44, Rt = 44, Tp = 14, B = 34;
    ctx.clearRect(0, 0, W, Hh);
    var n = Math.max(st.step, 10), maxL = 0;
    st.hist.forEach(function (h) { if (isFinite(h.loss)) maxL = Math.max(maxL, h.loss); });
    maxL = Math.max(maxL, 0.8);
    var x = function (s) { return L + (W - L - Rt) * s / n; }, yl = function (v) { return Tp + (Hh - Tp - B) * (1 - Math.min(v, maxL) / maxL); };
    var ya = function (a) { return Tp + (Hh - Tp - B) * (1 - a); };
    ctx.strokeStyle = "#e4e7eb"; ctx.beginPath(); ctx.moveTo(L, ya(0.5)); ctx.lineTo(W - Rt, ya(0.5)); ctx.stroke();
    ctx.fillStyle = "#7b8794"; ctx.font = "11px system-ui, sans-serif"; ctx.textAlign = "left"; ctx.fillText("chance", W - Rt + 3, ya(0.5) + 4);
    ctx.strokeStyle = "#1f6fb2"; ctx.lineWidth = 1.5; ctx.beginPath();
    st.hist.forEach(function (h, i) { var yy = yl(isFinite(h.loss) ? h.loss : maxL); if (i === 0) ctx.moveTo(x(i + 1), yy); else ctx.lineTo(x(i + 1), yy); });
    ctx.stroke();
    ctx.strokeStyle = "#2e7d32"; ctx.lineWidth = 2; ctx.beginPath();
    st.accHist.forEach(function (h, i) { if (i === 0) ctx.moveTo(x(h.step), ya(h.acc)); else ctx.lineTo(x(h.step), ya(h.acc)); });
    ctx.stroke(); ctx.lineWidth = 1;
    ctx.fillStyle = "#52606d"; ctx.textAlign = "right";
    ctx.fillText(fmt(maxL), L - 4, Tp + 4); ctx.fillText("0", L - 4, Hh - B);
    ctx.textAlign = "left"; ctx.fillText("100%", W - Rt + 3, Tp + 4); ctx.fillText("0%", W - Rt + 3, Hh - B);
    ctx.textAlign = "center"; ctx.fillText("training steps (" + st.step + ")", (L + W - Rt) / 2, Hh - 14);
    ctx.fillStyle = "#1f6fb2"; ctx.textAlign = "left"; ctx.fillText("training loss", L + 6, Tp + 10);
    ctx.fillStyle = "#2e7d32"; ctx.fillText("test accuracy", L + 96, Tp + 10);
  }

  function BPTTDemo() {
    var app = document.getElementById("app");
    var h = {};
    location.hash.slice(1).split("&").forEach(function (kv) { var p = kv.split("="); if (p[0]) h[p[0]] = decodeURIComponent(p[1] || ""); });
    var opts = { cell: ["rnn", "lstm"].indexOf(h.cell) >= 0 ? h.cell : "rnn", T: Math.min(60, Math.max(2, +h.T || 10)),
      scale: Math.min(3, Math.max(0.25, +h.scale || 1)), clip: h.clip !== "0", opt: h.opt === "adam" ? "adam" : "sgd" };

    var row1 = el("div", { "class": "s2d-row" }, app);
    el("span", { "class": "s2d-label" }, row1, "Cell");
    var cellBtns = {};
    [["rnn", "Simple RNN"], ["lstm", "LSTM"]].forEach(function (c) {
      cellBtns[c[0]] = el("button", { type: "button", "class": "s2d-cls" }, row1, c[1]);
      cellBtns[c[0]].onclick = function () { opts.cell = c[0]; reset(); };
    });
    function slider(label, id, min, max, step, val, show) {
      var row = el("div", { "class": "s2d-row s2d-ctrl" }, app);
      el("label", { "class": "s2d-label", "for": id }, row, label);
      var inp = el("input", { type: "range", id: id, min: min, max: max, step: step, value: val }, row);
      var out = el("span", { "class": "s2d-val" }, row, show(val));
      return { inp: inp, out: out, show: show };
    }
    var sT = slider("Sequence length", "bp-T", 2, 60, 1, opts.T, function (v) { return v + " steps"; });
    var sS = slider("Recurrent weights ×", "bp-scale", 0.25, 3, 0.05, opts.scale, function (v) { return (+v).toFixed(2); });
    var row3 = el("div", { "class": "s2d-row" }, app);
    var clipLab = el("label", {}, row3); var clipBox = el("input", { type: "checkbox", id: "bp-clip" }, clipLab); clipLab.appendChild(document.createTextNode(" Clip the gradient norm at 1"));
    clipBox.checked = opts.clip;
    var optLab = el("label", { style: "margin-left:14px" }, row3, "Optimizer ");
    var optSel = el("select", { id: "bp-opt" }, optLab);
    el("option", { value: "sgd" }, optSel, "plain gradient descent (lr 0.5)"); el("option", { value: "adam" }, optSel, "Adam (lr 0.01)");
    optSel.value = opts.opt;
    optSel.onchange = function () { opts.opt = optSel.value; reset(); };
    var row4 = el("div", { "class": "s2d-row" }, app);
    var b1 = el("button", { type: "button" }, row4, "Train 1 step");
    var b50 = el("button", { type: "button" }, row4, "Train 100 steps");
    var bRun = el("button", { type: "button" }, row4, "Train until solved");
    var bReset = el("button", { type: "button" }, row4, "New untrained network");
    var wrap = el("div", { "class": "s2d-row", style: "gap:12px;align-items:flex-start" }, app);
    var cv1 = el("canvas", { "class": "s2d-canvas", width: "560", height: "320", style: "aspect-ratio:auto;max-width:560px;cursor:default", "aria-label": "Gradient size at every time step" }, wrap);
    var cv2 = el("canvas", { "class": "s2d-canvas", width: "420", height: "320", style: "aspect-ratio:auto;max-width:420px;cursor:default", "aria-label": "Training loss and test accuracy" }, wrap);
    var stats = el("div", { "class": "s2d-stats", "aria-live": "polite" }, app);

    var st, running = false;
    function reset() {
      running = false; bRun.textContent = "Train until solved";
      opts.T = +sT.inp.value; opts.scale = +sS.inp.value; opts.clip = clipBox.checked;
      st = newState(opts); render();
    }
    function render() {
      for (var k in cellBtns) cellBtns[k].classList.toggle("on", k === opts.cell);
      sT.out.textContent = sT.show(sT.inp.value); sS.out.textContent = sS.show(sS.inp.value);
      drawNorms(cv1, st.norms); drawTraining(cv2, st);
      var n = st.norms, ratio = n[0] / n[n.length - 1], last = st.hist[st.hist.length - 1];
      var name = { rnn: "simple RNN", lstm: "LSTM" }[opts.cell];
      stats.innerHTML = "<b>" + name + "</b>, sequences of <b>" + st.T + "</b> symbols. The loss is computed only at the last step; the gradient that reaches step 1 is <b>" +
        fmt(ratio) + "×</b> the gradient at the last step" + (ratio < 1e-3 ? " — it has <b>vanished</b>, so the network can hardly learn what it read at step 1." :
        ratio > 1e3 ? " — it has <b>exploded</b>; training steps become huge and erratic" + (opts.clip ? " (clipping keeps each step at norm 1)." : ". Try clipping.") : ".") +
        "<br>Training steps: <b>" + st.step + "</b>" + (last ? ", last loss <b>" + fmt(last.loss) + "</b>, gradient norm before clipping <b>" + fmt(last.gnorm) + "</b>" : "") +
        ". Test accuracy on 200 new sequences: <b>" + Math.round(st.acc * 100) + "%</b> (chance: 50%)." +
        (opts.opt === "adam" ? "<br>Adam divides every update by a running size of its gradient, so even a tiny gradient gives a normal-sized step: it can partly hide vanishing gradients." : "");
    }
    function train(n) {
      for (var i = 0; i < n; i++) trainStep(st);
      st.acc = testAccuracy(st); st.accHist.push({ step: st.step, acc: st.acc });
      render();
    }
    function loop() {
      if (!running) return;
      train(10);
      if (st.acc >= 0.99 || st.step >= 3000) { running = false; bRun.textContent = "Train until solved"; stats.innerHTML += st.acc >= 0.99 ? " <b>Solved.</b>" : " Stopped after 3,000 steps."; return; }
      setTimeout(loop, 0);
    }
    b1.onclick = function () { train(1); };
    b50.onclick = function () { train(100); };
    bRun.onclick = function () { running = !running; bRun.textContent = running ? "Stop" : "Train until solved"; if (running) loop(); };
    bReset.onclick = reset;
    sT.inp.oninput = function () { sT.out.textContent = sT.show(sT.inp.value); };
    sS.inp.oninput = function () { sS.out.textContent = sS.show(sS.inp.value); };
    sT.inp.onchange = reset; sS.inp.onchange = reset; clipBox.onchange = function () { opts.clip = clipBox.checked; st.clip = opts.clip; render(); };
    reset();
    if (+h.train > 0) train(Math.min(3000, +h.train));
    root.bpttDemo = { get state() { return st; } };
  }

  var API = { makeSeq: makeSeq, Model: Model, newState: newState, trainStep: trainStep, testAccuracy: testAccuracy, probeNorms: probeNorms };
  if (typeof module !== "undefined" && module.exports) module.exports = API;
  else { root.BPTTDemo = BPTTDemo; root.BPTTDemo.API = API; }
})(typeof window !== "undefined" ? window : this);
