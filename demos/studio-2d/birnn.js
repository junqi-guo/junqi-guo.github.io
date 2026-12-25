/* Fill in the missing letter: left-to-right, right-to-left and bidirectional GRUs trained side by side.
 * Self-written for the Hands-on AI & STEM Teaching Studio. Licence: MIT.
 * Uses rnnlib.js (checked against PyTorch); the bidirectional network matches torch.nn.GRU(bidirectional=True).
 * Text: The Time Machine, prepared as in Dive into Deep Learning (26 letters + space). URL preset: #train=60 (seconds)
 */
(function (root) {
  "use strict";
  var R = typeof window !== "undefined" ? window.StudioRNN : require("./rnnlib.js");
  var MASK_RATE = 0.15;

  /* vocabulary: the 27 text characters for outputs, plus "_" (the blank) as an extra input symbol */
  function vocabFor(text) {
    var seen = {}, chars = [];
    for (var i = 0; i < text.length; i++) if (!seen[text[i]]) { seen[text[i]] = 1; chars.push(text[i]); }
    chars.sort();
    var index = {}; chars.forEach(function (c, j) { index[c] = j; });
    return { chars: chars, index: index, size: chars.length, MASK: chars.length };
  }

  /* direction: "left" (reads left to right), "right" (reads right to left) or "both" */
  function BlankModel(direction, V, hidden, seed) {
    this.dir = direction; this.H = hidden;
    this.f = direction !== "right" ? R.makeCell("gru", V + 1, hidden, seed) : null;
    this.b = direction !== "left" ? R.makeCell("gru", V + 1, hidden, seed + 10) : null;
    this.out = R.makeDense(direction === "both" ? 2 * hidden : hidden, V, seed + 20);
    this.groups = [];
    if (this.f) this.groups.push({ p: this.f.p });
    if (this.b) this.groups.push({ p: this.b.p });
    this.groups.push({ p: this.out.p });
    this.opt = new R.Adam(this.groups, 0.005);
    this.steps = 0; this.hist = [];
  }
  BlankModel.prototype.nParams = function () {
    var n = 0; this.groups.forEach(function (g) { for (var k in g.p) n += g.p[k].length; }); return n;
  };
  /* features at every position: forward h_t, backward h_t, or both concatenated */
  BlankModel.prototype.run = function (xs) {
    var T = xs.length, fc = null, bc = null, feats = [];
    if (this.f) fc = R.cellForward(this.f, xs, null);
    if (this.b) bc = R.cellForward(this.b, xs.slice().reverse(), null);
    for (var t = 0; t < T; t++) {
      if (this.dir === "left") feats.push(fc.steps[t].h);
      else if (this.dir === "right") feats.push(bc.steps[T - 1 - t].h);
      else { var z = new Float64Array(2 * this.H); z.set(fc.steps[t].h, 0); z.set(bc.steps[T - 1 - t].h, this.H); feats.push(z); }
    }
    return { fc: fc, bc: bc, feats: feats };
  };
  /* loss summed over the positions listed in targets [{t, y}]; gradients are added into grads */
  BlankModel.prototype.lossAndGrad = function (xs, targets, grads) {
    var T = xs.length, run = this.run(xs), H = this.H, loss = 0, correct = 0;
    var dF = new Array(T), dB = new Array(T), gi = 0;
    var gf = this.f ? grads[gi++] : null, gb = this.b ? grads[gi++] : null, go = grads[gi];
    for (var k = 0; k < targets.length; k++) {
      var t = targets[k].t, ce = R.crossEntropy(R.denseForward(this.out, run.feats[t]), targets[k].y);
      loss += ce.loss;
      var best = 0; for (var j = 1; j < ce.p.length; j++) if (ce.p[j] > ce.p[best]) best = j;
      if (best === targets[k].y) correct++;
      var d = R.denseBackward(this.out, run.feats[t], ce.dz, go);
      if (this.dir === "left") dF[t] = d;
      else if (this.dir === "right") dB[T - 1 - t] = d;
      else { dF[t] = d.subarray(0, H); dB[T - 1 - t] = d.subarray(H); }
    }
    if (this.f) R.cellBackward(run.fc, dF, gf);
    if (this.b) R.cellBackward(run.bc, dB, gb);
    return { loss: loss, correct: correct };
  };
  BlankModel.prototype.trainStep = function (batch) {
    var grads = this.groups.map(function (g) { return R.zeroGrads(g.p); }), loss = 0, n = 0;
    for (var i = 0; i < batch.length; i++) { loss += this.lossAndGrad(batch[i].xs, batch[i].targets, grads).loss; n += batch[i].targets.length; }
    grads.forEach(function (g) { for (var k in g) for (var j = 0; j < g[k].length; j++) g[k][j] /= n; });
    var groups = this.groups.map(function (g, j) { return { p: g.p, g: grads[j] }; });
    R.clipGrads(groups, 1);
    this.opt.step(groups);
    this.steps++; this.hist.push(loss / n);
    return loss / n;
  };
  /* load float32 weights exported by make_birnn_models.py (torch.nn.GRU and nn.Linear order) */
  BlankModel.prototype.load = function (flat) {
    var o = 0, self = this;
    [this.f, this.b].forEach(function (cell) {
      if (!cell) return;
      ["Wih", "Whh", "bih", "bhh"].forEach(function (k) { var a = cell.p[k]; for (var i = 0; i < a.length; i++) a[i] = flat[o + i]; o += a.length; });
    });
    ["W", "b"].forEach(function (k) { var a = self.out.p[k]; for (var i = 0; i < a.length; i++) a[i] = flat[o + i]; o += a.length; });
    if (o !== flat.length) throw new Error("weight file has " + flat.length + " numbers, expected " + o);
    this.opt = new R.Adam(this.groups, 0.005);
  };
  BlankModel.prototype.probs = function (xs, t) { return R.softmax(R.denseForward(this.out, this.run(xs).feats[t])); };

  /* a window with ~15% of its characters replaced by the blank (at least one) */
  function makeExample(ids, start, L, V, r) {
    var xs = ids.slice(start, start + L), targets = [];
    for (var t = 0; t < L; t++) if (r() < MASK_RATE) { targets.push({ t: t, y: xs[t] }); }
    if (!targets.length) { var t0 = Math.floor(r() * L); targets.push({ t: t0, y: xs[t0] }); }
    targets.forEach(function (o) { xs[o.t] = V; });
    return { xs: xs, targets: targets };
  }

  function Trainer(text, hidden) {
    this.vocab = vocabFor(text);
    var ids = []; for (var i = 0; i < text.length; i++) ids.push(this.vocab.index[text[i]]);
    var nVal = Math.floor(ids.length * 0.1);
    this.train = ids.slice(0, ids.length - nVal); this.val = ids.slice(ids.length - nVal);
    var V = this.vocab.size;
    // "wide": left to right with 1.5x the hidden units, so that it has about as many weights as "both"
    this.models = { left: new BlankModel("left", V, hidden, 1), wide: new BlankModel("left", V, Math.round(hidden * 1.5), 1),
      right: new BlankModel("right", V, hidden, 1), both: new BlankModel("both", V, hidden, 1) };
    this.r = R.rng(99); this.L = 32; this.B = 16;
    // fixed held-out test: 150 windows, blanks chosen once
    var rv = R.rng(5);
    this.test = [];
    for (var k = 0; k < 150; k++) this.test.push(makeExample(this.val, Math.floor(rv() * (this.val.length - this.L)), this.L, V, rv));
  }
  /* one step for all three models on the same batch */
  Trainer.prototype.step = function () {
    var batch = [];
    for (var b = 0; b < this.B; b++) batch.push(makeExample(this.train, Math.floor(this.r() * (this.train.length - this.L)), this.L, this.vocab.size, this.r));
    for (var k in this.models) this.models[k].trainStep(batch);
  };
  Trainer.prototype.testAccuracy = function () {
    var res = {}, self = this;
    for (var k in this.models) {
      var m = this.models[k], c = 0, n = 0, g = m.groups.map(function (gr) { return R.zeroGrads(gr.p); });
      self.test.forEach(function (ex) { c += m.lossAndGrad(ex.xs, ex.targets, g).correct; n += ex.targets.length; });
      res[k] = c / n;
    }
    return res;
  };

  var API = { vocabFor: vocabFor, BlankModel: BlankModel, makeExample: makeExample, Trainer: Trainer };
  if (typeof module !== "undefined" && module.exports) module.exports = API;
  else root.StudioBiRNN = API;
})(typeof window !== "undefined" ? window : this);

/* ------------------------------------------------------------------ page */
(function (root) {
  "use strict";
  if (typeof window === "undefined") return;
  var B = root.StudioBiRNN, C = root.StudioCharRNN;
  var NAMES = { left: "reads left → right", wide: "left → right, wider (as many weights as both directions)", right: "reads right → left", both: "bidirectional (both directions)" };
  var COLS = { left: "#1f6fb2", wide: "#7b8794", right: "#e67e22", both: "#2e7d32" };
  var EXAMPLES = ["the time tr_veller", "he put his h_nd on the machine", "he put his h__d on the machine", "he put his ___d on the machine", "i _ent into the room", "it was a beauti_ul morning", "the sun was s_tting", "we _ere all silent"];
  function el(tag, attrs, parent, text) {
    var e = document.createElement(tag);
    for (var k in attrs || {}) e.setAttribute(k, attrs[k]);
    if (text != null) e.textContent = text;
    if (parent) parent.appendChild(e);
    return e;
  }
  function esc(s) { return s.replace(/[&<>"]/g, function (c) { return { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]; }); }

  function BiRNNDemo() {
    var app = document.getElementById("app"), h = {};
    location.hash.slice(1).split("&").forEach(function (kv) { var p = kv.split("="); if (p[0]) h[p[0]] = decodeURIComponent(p[1] || ""); });
    var r1 = el("div", { "class": "s2d-row" }, app);
    var bTrain = el("button", { type: "button", "class": "bi-main" }, r1, "Start training");
    var bReset = el("button", { type: "button" }, r1, "New untrained networks");
    var r1b = el("div", { "class": "s2d-row" }, app);
    el("span", { "class": "s2d-label", style: "min-width:0" }, r1b, "Or load networks trained longer in PyTorch:");
    var loadBtns = el("span", { "class": "bi-loads" }, r1b);
    var info = el("div", { "class": "s2d-stats", "aria-live": "polite" }, app, "Loading the text…");
    var cv = el("canvas", { "class": "s2d-canvas", width: "640", height: "230", style: "aspect-ratio:auto;max-width:640px;cursor:default;margin-top:8px", "aria-label": "Test accuracy of the four networks" }, app);
    var sec = el("div", { "class": "bi-sec" }, app);
    el("h2", {}, sec, "Your turn: write a sentence and put _ where a letter is missing");
    var r2 = el("div", { "class": "s2d-row" }, sec);
    var inp = el("input", { type: "text", "class": "bi-in", "aria-label": "Sentence with blanks", value: h.text || EXAMPLES[0] }, r2);
    var bAsk = el("button", { type: "button" }, r2, "Fill the blanks");
    var r3 = el("div", { "class": "s2d-row" }, sec);
    el("span", { "class": "s2d-hint" }, r3, "Examples:");
    EXAMPLES.forEach(function (ex) { var b = el("button", { type: "button", "class": "bi-ex" }, r3, ex); b.onclick = function () { inp.value = ex; ask(); }; });
    var answer = el("div", { "class": "bi-ans" }, sec);
    var sec2 = el("div", { "class": "bi-sec" }, app);
    el("h2", {}, sec2, "How much does longer training help?");
    var tbl = el("div", {}, sec2, "Loading the results of the long training runs…");

    var text = null, tr = null, running = false, accHist = [], trainMs = 0, meta = null, loaded = null;
    var LABELS = { 275: "same amount as ~2 min here", 2750: "10× more", 12000: "about 40× more" };
    function reset() {
      running = false; bTrain.textContent = "Start training"; loaded = null;
      tr = new B.Trainer(text, 64); accHist = [{ step: 0, acc: tr.testAccuracy() }]; trainMs = 0;
      render(); ask();
    }
    function loadCheckpoint(step) {
      running = false; bTrain.textContent = "Continue training";
      info.textContent = "Loading the trained networks…";
      Promise.all(Object.keys(NAMES).map(function (k) {
        return fetch("/lab01-assets-1/studio-2d/models/birnn/" + k + "-" + step + ".bin").then(function (r) { if (!r.ok) throw new Error(r.status); return r.arrayBuffer(); }).then(function (b) { return new Float32Array(b); });
      })).then(function (flats) {
        tr = new B.Trainer(text, 64); trainMs = 0;
        var windows = meta.checkpoints[step], pageSteps = Math.round(windows / 16);
        Object.keys(NAMES).forEach(function (k, i) { tr.models[k].load(flats[i]); tr.models[k].steps = pageSteps; });
        loaded = { step: step, windows: windows, startSteps: pageSteps };
        accHist = [{ step: pageSteps, acc: tr.testAccuracy() }];
        render(); ask();
      }).catch(function (e) { info.textContent = "Could not load the trained networks: " + e.message; });
    }
    function buildTable() {
      var steps = Object.keys(meta.checkpoints), html = "<table class=\"bi-res\"><tr><th>training</th><th>windows of 32 letters read</th>" +
        Object.keys(NAMES).map(function (k) { return "<th><span class=\"bi-key\" style=\"background:" + COLS[k] + "\"></span> " + NAMES[k].replace(/ \(.*\)/, "") + "</th>"; }).join("") + "</tr>";
      steps.forEach(function (st) {
        html += "<tr><td>" + LABELS[st] + "</td><td>" + meta.checkpoints[st].toLocaleString() + "</td>" +
          Object.keys(NAMES).map(function (k) { return "<td>" + (100 * meta.models[k].heldout_accuracy[st]).toFixed(1) + "%</td>"; }).join("") + "</tr>";
      });
      tbl.innerHTML = html + "</table><p class=\"s2d-hint\">Measured in PyTorch on " + "600 windows from the held-out part of the book (the same blanks for every network), with exactly the networks you can load above. The page itself tests on 150 other windows, so its numbers differ a little. " +
        "Training on the CPU of a laptop took " + Object.keys(NAMES).map(function (k) { return meta.models[k].seconds_cpu; }).reduce(function (a, b) { return a + b; }) + " seconds for all four; in this browser the same amount would take more than an hour.</p>";
      Object.keys(LABELS).forEach(function (st) {
        var b = el("button", { type: "button" }, loadBtns, LABELS[st]);
        b.onclick = function () { loadCheckpoint(+st); };
      });
    }
    function render() {
      var a = accHist[accHist.length - 1].acc, m = tr.models;
      info.innerHTML = (loaded ? "<b>Loaded:</b> networks trained in PyTorch on " + loaded.windows.toLocaleString() + " windows (" + LABELS[loaded.step] + ")" +
        (m.both.steps > loaded.startSteps ? ", then trained here for " + (m.both.steps - loaded.startSteps) + " more steps" : "") + ".<br>" : "") + "Every training step hides about 15% of the letters in 16 random 32-character windows of <i>The Time Machine</i> and trains all four networks on the same blanks. " +
        (loaded ? "Equivalent to <b>" + m.both.steps.toLocaleString() + "</b> training steps of this page (16 windows each)" + (trainMs > 0 ? " (" + (trainMs / 1000).toFixed(0) + " s on this page)" : "") + ".<br>" :
          "Training steps: <b>" + m.both.steps.toLocaleString() + "</b> (" + (trainMs / 1000).toFixed(0) + " s).<br>") + "Blanks filled correctly in held-out text (" + tr.test.reduce(function (s, e) { return s + e.targets.length; }, 0) + " blanks):" +
        Object.keys(NAMES).map(function (k) { return "<br><span class=\"bi-key\" style=\"background:" + COLS[k] + "\"></span> " + NAMES[k] + ": <b>" + (100 * a[k]).toFixed(1) + "%</b> <span class=\"s2d-hint\">(" + m[k].nParams().toLocaleString() + " weights)</span>"; }).join("");
      var ctx = cv.getContext("2d"), W = cv.width, H = cv.height, L = 40, Rt = 10, T = 10, Bm = 30, n = Math.max(m.both.steps, 100);
      ctx.clearRect(0, 0, W, H); ctx.font = "11px system-ui, sans-serif";
      var x = function (s) { return L + (W - L - Rt) * s / n; }, y = function (v) { return T + (H - T - Bm) * (1 - v / 0.8); };
      ctx.strokeStyle = "#e4e7eb"; ctx.fillStyle = "#52606d"; ctx.textAlign = "right";
      for (var v = 0; v <= 0.8001; v += 0.2) { ctx.beginPath(); ctx.moveTo(L, y(v)); ctx.lineTo(W - Rt, y(v)); ctx.stroke(); ctx.fillText(Math.round(v * 100) + "%", L - 4, y(v) + 4); }
      ctx.textAlign = "center"; ctx.fillText("training steps", (L + W) / 2, H - 8);
      Object.keys(NAMES).forEach(function (k) {
        ctx.strokeStyle = COLS[k]; ctx.lineWidth = 2; ctx.beginPath();
        accHist.forEach(function (p, i) { if (i) ctx.lineTo(x(p.step), y(p.acc[k])); else ctx.moveTo(x(p.step), y(p.acc[k])); });
        ctx.stroke();
      });
      ctx.lineWidth = 1;
    }
    function tick() {
      if (!running) return;
      var start = performance.now();
      while (performance.now() - start < 300) tr.step();
      trainMs += performance.now() - start;
      if (tr.models.both.steps - accHist[accHist.length - 1].step >= 60) { accHist.push({ step: tr.models.both.steps, acc: tr.testAccuracy() }); render(); }
      if (+h.train > 0 && trainMs / 1000 >= +h.train) { h.train = 0; running = false; bTrain.textContent = "Continue training"; accHist.push({ step: tr.models.both.steps, acc: tr.testAccuracy() }); render(); ask(); return; }
      setTimeout(tick, 0);
    }
    function ask() {
      var s, xs = [], blanks = [], i;
      s = inp.value.toLowerCase().replace(/[^a-z_]+/g, " ");
      for (i = 0; i < s.length; i++) { if (s[i] === "_") { blanks.push(i); xs.push(tr.vocab.MASK); } else xs.push(tr.vocab.index[s[i]]); }
      if (!blanks.length) { answer.innerHTML = "Put at least one <b>_</b> in the sentence."; return; }
      var html = "";
      blanks.forEach(function (t, bi) {
        html += "<div class=\"bi-blank\"><div class=\"bi-ctx\">" + esc(s.slice(0, t)) + "<b>_</b>" + esc(s.slice(t + 1)) + (blanks.length > 1 ? " (blank " + (bi + 1) + ")" : "") + "</div><table class=\"bi-tbl\">";
        Object.keys(NAMES).forEach(function (k) {
          var p = tr.models[k].probs(xs, t), idx = Array.from(p, function (v, j) { return j; }).sort(function (a, b) { return p[b] - p[a]; }).slice(0, 3);
          html += "<tr><th><span class=\"bi-key\" style=\"background:" + COLS[k] + "\"></span> " + NAMES[k] + "</th>" + idx.map(function (j) {
            var c = tr.vocab.chars[j]; return "<td><b>" + (c === " " ? "space" : c) + "</b> " + (100 * p[j]).toFixed(0) + "%</td>"; }).join("") + "</tr>";
        });
        html += "</table></div>";
      });
      answer.innerHTML = html + "<p class=\"s2d-hint\">The left → right network can only use the letters before the blank; the right → left network only those after it. Only the bidirectional network sees both sides.</p>";
    }
    bTrain.onclick = function () { running = !running; bTrain.textContent = running ? "Pause training" : "Continue training"; if (running) tick(); else { accHist.push({ step: tr.models.both.steps, acc: tr.testAccuracy() }); render(); ask(); } };
    bReset.onclick = reset;
    bAsk.onclick = ask;
    inp.onkeydown = function (e) { if (e.key === "Enter") ask(); };
    fetch("/lab01-assets-1/studio-2d/data/timemachine.txt").then(function (r) { return r.text(); }).then(function (t) {
      text = C.prepD2L(t); reset();
      fetch("/lab01-assets-1/studio-2d/models/birnn/birnn.json").then(function (r) { return r.json(); }).then(function (j) { meta = j; buildTable(); if (h.load) loadCheckpoint(+h.load); })
        .catch(function () { tbl.textContent = "The results of the long training runs could not be loaded."; });
      if (+h.train > 0) bTrain.onclick();
    });
    root.biDemo = { get trainer() { return tr; } };
  }
  root.BiRNNDemo = BiRNNDemo;
})(typeof window !== "undefined" ? window : this);
