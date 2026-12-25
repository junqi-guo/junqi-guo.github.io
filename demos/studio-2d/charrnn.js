/* Character-level language model trained in the browser, with a hidden-state heatmap.
 * Self-written for the Hands-on AI & STEM Teaching Studio. Licence: MIT.
 * Interface idea after Andrej Karpathy's RecurrentJS character demo and the LSTMVis hidden-state
 * views of Strobelt, Gehrmann, Pfister and Rush (reference only, no code taken).
 * Uses rnnlib.js (checked against PyTorch). Text preparation for The Time Machine is the same as in
 * Dive into Deep Learning (letters only, lower case, 26 letters + space), so the numbers can be compared
 * with the E7.3 notebook. URL presets: #corpus=timemachine&cell=lstm&hidden=128&train=60 (seconds)
 */
(function (root) {
  "use strict";
  var R = typeof window !== "undefined" ? window.StudioRNN : require("./rnnlib.js");

  function prepD2L(text) { return text.replace(/[^A-Za-z]+/g, " ").toLowerCase(); }
  function prepBasic(text) { return text.toLowerCase().replace(/[^a-z0-9 .,;:!?'\-]+/g, " ").replace(/ +/g, " "); }

  function Vocab(text) {
    var seen = {}, chars = [];
    for (var i = 0; i < text.length; i++) if (!seen[text[i]]) { seen[text[i]] = 1; chars.push(text[i]); }
    chars.sort();
    this.chars = chars; this.index = {};
    for (var j = 0; j < chars.length; j++) this.index[chars[j]] = j;
    this.size = chars.length;
  }
  Vocab.prototype.encode = function (s) { var out = [], self = this; for (var i = 0; i < s.length; i++) if (self.index[s[i]] !== undefined) out.push(self.index[s[i]]); return out; };

  /* opts: {text (prepared), cell, hidden, seqLen, batch, lr, clip, seed} */
  function CharModel(opts) {
    this.o = opts;
    this.vocab = new Vocab(opts.text);
    var ids = this.vocab.encode(opts.text), nVal = Math.max(200, Math.floor(ids.length * 0.1));
    this.train = ids.slice(0, ids.length - nVal); this.val = ids.slice(ids.length - nVal);
    var V = this.vocab.size;
    this.cell = R.makeCell(opts.cell, V, opts.hidden, opts.seed || 1);
    this.out = R.makeDense(opts.hidden, V, (opts.seed || 1) + 1);
    if (opts.cell === "lstm") for (var j = 0; j < opts.hidden; j++) { this.cell.p.bih[opts.hidden + j] = 1; this.cell.p.bhh[opts.hidden + j] = 0; }
    this.groups = [{ p: this.cell.p }, { p: this.out.p }];
    this.opt = new R.Adam(this.groups, opts.lr || 0.005);
    this.r = R.rng((opts.seed || 1) * 7919);
    this.steps = 0; this.charsSeen = 0; this.hist = [];
  }
  /* one update on a batch of random windows (D2L's random sampling); returns mean cross-entropy per character (nats) */
  CharModel.prototype.trainStep = function () {
    var o = this.o, L = o.seqLen, B = o.batch, data = this.train, gc = R.zeroGrads(this.cell.p), gd = R.zeroGrads(this.out.p), loss = 0;
    for (var b = 0; b < B; b++) {
      var s = Math.floor(this.r() * (data.length - L - 1)), xs = data.slice(s, s + L), ys = data.slice(s + 1, s + L + 1);
      var cache = R.cellForward(this.cell, xs, null), dhs = new Array(L);
      for (var t = 0; t < L; t++) {
        var ce = R.crossEntropy(R.denseForward(this.out, cache.steps[t].h), ys[t]);
        loss += ce.loss;
        dhs[t] = R.denseBackward(this.out, cache.steps[t].h, ce.dz, gd);
      }
      R.cellBackward(cache, dhs, gc);
    }
    var n = B * L;
    [gc, gd].forEach(function (g) { for (var k in g) for (var i = 0; i < g[k].length; i++) g[k][i] /= n; });
    var groups = [{ p: this.cell.p, g: gc }, { p: this.out.p, g: gd }];
    var gnorm = R.clipGrads(groups, o.clip || 1);
    this.opt.step(groups);
    this.steps++; this.charsSeen += n;
    loss /= n;
    this.hist.push(loss);
    return { loss: loss, gnorm: gnorm };
  };
  /* perplexity on the held-out last 10% of the text, read as one long sequence */
  CharModel.prototype.valPerplexity = function (maxLen) {
    var ids = this.val.slice(0, maxLen || 2000), cache = R.cellForward(this.cell, ids.slice(0, -1), null), loss = 0;
    for (var t = 0; t < ids.length - 1; t++) {
      var p = R.softmax(R.denseForward(this.out, cache.steps[t].h));
      loss -= Math.log(Math.max(p[ids[t + 1]], 1e-300));
    }
    return Math.exp(loss / (ids.length - 1));
  };
  /* continue a prompt; temperature 0 = always the most likely character */
  CharModel.prototype.generate = function (prompt, n, temperature, r) {
    var ids = this.vocab.encode(prompt);
    if (!ids.length) ids = [this.vocab.index[" "] !== undefined ? this.vocab.index[" "] : 0];
    var cache = R.cellForward(this.cell, ids, null), state = { h: cache.h, c: cache.c }, out = "";
    var z = R.denseForward(this.out, cache.h);
    for (var i = 0; i < n; i++) {
      var nxt;
      if (!(temperature > 0)) { nxt = 0; for (var k = 1; k < z.length; k++) if (z[k] > z[nxt]) nxt = k; }
      else nxt = R.sample(R.softmax(z, temperature), r || this.r);
      out += this.vocab.chars[nxt];
      var c2 = R.cellForward(this.cell, [nxt], state);
      state = { h: c2.h, c: c2.c };
      z = R.denseForward(this.out, c2.h);
    }
    return out;
  };
  /* hidden states (and LSTM cell states) and next-character predictions for every character of a text */
  CharModel.prototype.inspect = function (text) {
    var ids = this.vocab.encode(text), cache = R.cellForward(this.cell, ids, null), self = this;
    return { chars: ids.map(function (i) { return self.vocab.chars[i]; }), steps: cache.steps.map(function (s) {
      return { h: s.h, c: s.c || null, p: R.softmax(R.denseForward(self.out, s.h)) };
    }) };
  };

  var API = { prepD2L: prepD2L, prepBasic: prepBasic, Vocab: Vocab, CharModel: CharModel };
  if (typeof module !== "undefined" && module.exports) module.exports = API;
  else root.StudioCharRNN = API;
})(typeof window !== "undefined" ? window : this);

/* ------------------------------------------------------------------ page */
(function (root) {
  "use strict";
  if (typeof window === "undefined") return;
  var C = root.StudioCharRNN, R = root.StudioRNN;
  var CORPORA = {
    timemachine: { label: "The Time Machine (H. G. Wells), as in Dive into Deep Learning", file: "/lab01-assets-1/studio-2d/data/timemachine.txt", prep: "d2l" },
    verne: { label: "Jules Verne (excerpt)", file: "/lab01-assets-1/studio-2d/data/verne.txt", prep: "basic" },
    own: { label: "Your own text (paste below)", prep: "basic" },
  };
  function el(tag, attrs, parent, text) {
    var e = document.createElement(tag);
    for (var k in attrs || {}) e.setAttribute(k, attrs[k]);
    if (text != null) e.textContent = text;
    if (parent) parent.appendChild(e);
    return e;
  }
  function show(ch) { return ch === " " ? " " : ch; }

  function CharRNNDemo() {
    var app = document.getElementById("app"), h = {};
    location.hash.slice(1).split("&").forEach(function (kv) { var p = kv.split("="); if (p[0]) h[p[0]] = decodeURIComponent(p[1] || ""); });

    // ---- 1. text and model
    var sec1 = el("div", { "class": "cr-sec" }, app);
    el("h2", {}, sec1, "1. Choose a text and a network");
    var r1 = el("div", { "class": "s2d-row" }, sec1);
    el("label", { "class": "s2d-label", "for": "cr-corpus" }, r1, "Text");
    var selC = el("select", { id: "cr-corpus" }, r1);
    for (var k in CORPORA) el("option", { value: k }, selC, CORPORA[k].label);
    selC.value = CORPORA[h.corpus] ? h.corpus : "timemachine";
    var own = el("textarea", { id: "cr-own", rows: "5", "class": "cr-own", placeholder: "Paste at least 2,000 characters of English text: a story, song lyrics you wrote, code…" }, sec1);
    var r2 = el("div", { "class": "s2d-row" }, sec1);
    el("label", { "class": "s2d-label", "for": "cr-cell" }, r2, "Cell");
    var selCell = el("select", { id: "cr-cell" }, r2);
    [["lstm", "LSTM"], ["gru", "GRU"], ["rnn", "Simple RNN"]].forEach(function (c) { el("option", { value: c[0] }, selCell, c[1]); });
    selCell.value = ["lstm", "gru", "rnn"].indexOf(h.cell) >= 0 ? h.cell : "lstm";
    el("label", { "class": "s2d-label", "for": "cr-hidden", style: "min-width:0;margin-left:10px" }, r2, "Hidden units");
    var selH = el("select", { id: "cr-hidden" }, r2);
    ["32", "64", "128"].forEach(function (v) { el("option", { value: v }, selH, v); });
    selH.value = ["32", "64", "128"].indexOf(h.hidden) >= 0 ? h.hidden : "128";
    var r3 = el("div", { "class": "s2d-row" }, sec1);
    var bTrain = el("button", { type: "button", "class": "cr-main" }, r3, "Start training");
    var bReset = el("button", { type: "button" }, r3, "New untrained network");
    var info = el("div", { "class": "s2d-stats", "aria-live": "polite" }, sec1, "Loading the text…");
    var cv = el("canvas", { "class": "s2d-canvas", width: "640", height: "200", style: "aspect-ratio:auto;max-width:640px;cursor:default;margin-top:8px", "aria-label": "Training loss" }, sec1);
    var live = el("div", { "class": "cr-live" }, sec1);

    // ---- 2. generate
    var sec2 = el("div", { "class": "cr-sec" }, app);
    el("h2", {}, sec2, "2. Let it write");
    var g1 = el("div", { "class": "s2d-row" }, sec2);
    el("label", { "class": "s2d-label", "for": "cr-prompt" }, g1, "Start with");
    var inPrompt = el("input", { id: "cr-prompt", type: "text", value: "the time traveller", "class": "cr-in" }, g1);
    var g2 = el("div", { "class": "s2d-row s2d-ctrl" }, sec2);
    el("label", { "class": "s2d-label", "for": "cr-temp" }, g2, "Temperature");
    var inTemp = el("input", { id: "cr-temp", type: "range", min: "0", max: "1.5", step: "0.05", value: h.temp || "0.6" }, g2);
    var tVal = el("span", { "class": "s2d-val" }, g2);
    var g3 = el("div", { "class": "s2d-row" }, sec2);
    var bGen = el("button", { type: "button" }, g3, "Write 300 characters");
    var genOut = el("div", { "class": "cr-gen" }, sec2);

    // ---- 3. inside
    var sec3 = el("div", { "class": "cr-sec" }, app);
    el("h2", {}, sec3, "3. Look inside: what do the hidden units respond to?");
    el("p", { "class": "s2d-hint" }, sec3, "Each row is one hidden unit, each column one character of your text; red = positive, blue = negative. Click a row to colour the text by that unit. Point at (or tap) a character to see what the network expects next.");
    var i1 = el("div", { "class": "s2d-row" }, sec3);
    var inInspect = el("input", { type: "text", "class": "cr-in", "aria-label": "Text to inspect" }, i1);
    var bInspect = el("button", { type: "button" }, i1, "Show");
    var i2 = el("div", { "class": "s2d-row" }, sec3);
    el("label", { "class": "s2d-label", "for": "cr-state" }, i2, "Show");
    var selState = el("select", { id: "cr-state" }, i2);
    el("option", { value: "h" }, selState, "hidden state h (output of the cell)");
    el("option", { value: "c" }, selState, "memory cell c (LSTM only)");
    var heat = el("div", { "class": "cr-heat" }, sec3);
    var coloured = el("div", { "class": "cr-text" }, sec3);
    var pred = el("div", { "class": "s2d-stats", style: "margin-top:6px" }, sec3, "Next-character predictions appear here.");

    var texts = {}, model = null, running = false, lastDraw = 0, t0 = 0, trainMs = 0, chosenUnit = null;
    function prepared() {
      var c = CORPORA[selC.value];
      var raw = selC.value === "own" ? own.value : texts[selC.value] || "";
      return c.prep === "d2l" ? C.prepD2L(raw) : C.prepBasic(raw);
    }
    function load(key) {
      if (key === "own" || texts[key]) return Promise.resolve();
      return fetch(CORPORA[key].file).then(function (r) { return r.text(); }).then(function (t) { texts[key] = t; });
    }
    function reset() {
      running = false; bTrain.textContent = "Start training";
      own.style.display = selC.value === "own" ? "" : "none";
      load(selC.value).then(function () {
        var text = prepared();
        if (text.length < 2000) { model = null; info.innerHTML = "Paste at least <b>2,000</b> characters (now " + text.length + ")."; return; }
        model = new C.CharModel({ text: text, cell: selCell.value, hidden: +selH.value, seqLen: 32, batch: 16, lr: 0.005, clip: 1, seed: 1 });
        trainMs = 0; chosenUnit = null;
        if (!inInspect.value || inInspect.dataset.auto === "1") {
          var v = model.val.slice(0, 120).map(function (i) { return model.vocab.chars[i]; }).join("");
          inInspect.value = v.slice(v.indexOf(" ") + 1); inInspect.dataset.auto = "1";
        }
        render(); inspect();
      });
    }
    function drawLoss() {
      var ctx = cv.getContext("2d"), W = cv.width, H = cv.height, L = 44, Rt = 10, T = 12, B = 28, hs = model ? model.hist : [];
      ctx.clearRect(0, 0, W, H);
      var lnV = Math.log(model ? model.vocab.size : 27), maxL = Math.max(lnV, 0.5), n = Math.max(hs.length, 50);
      var x = function (i) { return L + (W - L - Rt) * i / n; }, y = function (v) { return T + (H - T - B) * (1 - Math.min(v, maxL) / maxL); };
      ctx.font = "11px system-ui, sans-serif"; ctx.fillStyle = "#52606d"; ctx.strokeStyle = "#e4e7eb";
      ctx.textAlign = "right"; for (var v = 0; v <= maxL; v += 1) { ctx.beginPath(); ctx.moveTo(L, y(v)); ctx.lineTo(W - Rt, y(v)); ctx.stroke(); ctx.fillText(v.toFixed(0), L - 4, y(v) + 4); }
      ctx.strokeStyle = "#c0392b"; ctx.setLineDash([4, 3]); ctx.beginPath(); ctx.moveTo(L, y(lnV)); ctx.lineTo(W - Rt, y(lnV)); ctx.stroke(); ctx.setLineDash([]);
      ctx.textAlign = "left"; ctx.fillStyle = "#c0392b"; ctx.fillText("random guessing", L + 4, y(lnV) - 4);
      ctx.strokeStyle = "#1f6fb2"; ctx.lineWidth = 1.5; ctx.beginPath();
      var sm = 0;
      hs.forEach(function (l, i) { sm = i ? 0.95 * sm + 0.05 * l : l; if (i) ctx.lineTo(x(i), y(sm)); else ctx.moveTo(x(i), y(sm)); });
      ctx.stroke(); ctx.lineWidth = 1;
      ctx.fillStyle = "#52606d"; ctx.textAlign = "center"; ctx.fillText("training steps (each: 16 windows × 32 characters)", (L + W) / 2, H - 8);
      ctx.save(); ctx.translate(11, (T + H - B) / 2); ctx.rotate(-Math.PI / 2); ctx.fillText("loss per character (nats)", 0, 0); ctx.restore();
    }
    function render() {
      tVal.textContent = (+inTemp.value).toFixed(2);
      selState.disabled = selCell.value !== "lstm"; if (selCell.value !== "lstm") selState.value = "h";
      if (!model) return;
      var last = model.hist.length ? model.hist.slice(-50).reduce(function (a, b) { return a + b; }) / Math.min(50, model.hist.length) : NaN;
      var nParams = model.cell.p.Wih.length + model.cell.p.Whh.length + model.cell.p.bih.length + model.cell.p.bhh.length + model.out.p.W.length + model.out.p.b.length;
      info.innerHTML = "Text: <b>" + model.train.length.toLocaleString() + "</b> training and <b>" + model.val.length.toLocaleString() + "</b> held-out characters, <b>" + model.vocab.size +
        "</b> different characters. Network: <b>" + nParams.toLocaleString() + "</b> weights.<br>Training steps: <b>" + model.steps + "</b> (" + (trainMs / 1000).toFixed(0) + " s, " +
        model.charsSeen.toLocaleString() + " characters read)" + (isFinite(last) ? ", recent loss <b>" + last.toFixed(3) + "</b> nats = perplexity <b>" + Math.exp(last).toFixed(2) + "</b>" : "") +
        ". Held-out perplexity: <b>" + model.valPerplexity(1500).toFixed(2) + "</b> (random guessing: " + model.vocab.size + ").";
      drawLoss();
    }
    function tick() {
      if (!running || !model) return;
      var start = performance.now();
      while (performance.now() - start < 45) model.trainStep();
      trainMs += performance.now() - start;
      if (performance.now() - lastDraw > 1500) {
        lastDraw = performance.now(); render();
        live.innerHTML = "<b>What it writes now</b> (temperature 0.6): " + escapeHtml(model.generate(inPrompt.value || "the ", 120, 0.6, R.rng(model.steps)));
      }
      if (+h.train > 0 && trainMs / 1000 >= +h.train) { h.train = 0; running = false; bTrain.textContent = "Continue training"; render(); inspect(); return; }
      setTimeout(tick, 0);
    }
    function escapeHtml(s) { return s.replace(/[&<>"]/g, function (c) { return { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]; }); }
    function inspect() {
      if (!model) return;
      var res = model.inspect(inInspect.value.toLowerCase()), useC = selState.value === "c" && selCell.value === "lstm";
      heat.innerHTML = ""; coloured.innerHTML = "";
      if (!res.chars.length) { heat.textContent = "None of these characters occur in the training text."; return; }
      var H = model.o.hidden, vals = function (u) { return res.steps.map(function (s) { var v = useC ? s.c[u] : s.h[u]; return useC ? Math.tanh(v) : v; }); };
      var units = [];
      for (var u = 0; u < H; u++) { var a = vals(u), m = a.reduce(function (x, y) { return x + y; }) / a.length, va = a.reduce(function (x, y) { return x + (y - m) * (y - m); }, 0); units.push({ u: u, va: va, a: a }); }
      units.sort(function (p, q) { return q.va - p.va; });
      units = units.slice(0, 16);
      if (chosenUnit === null || !units.some(function (x) { return x.u === chosenUnit; })) chosenUnit = units[0].u;
      var tbl = el("table", { "class": "cr-tbl" }, heat), hr = el("tr", {}, tbl);
      el("th", {}, hr, "unit");
      res.chars.forEach(function (ch) { el("th", {}, hr, show(ch)); });
      units.forEach(function (x) {
        var tr = el("tr", { "class": x.u === chosenUnit ? "on" : "", tabindex: "0", role: "button", "aria-label": "Colour the text by unit " + x.u }, tbl);
        el("th", {}, tr, String(x.u));
        x.a.forEach(function (v) { var td = el("td", {}, tr); td.style.background = colour(v); td.title = v.toFixed(2); });
        tr.onclick = tr.onkeydown = function (e) { if (e.type === "keydown" && e.key !== "Enter" && e.key !== " ") return; chosenUnit = x.u; inspect(); };
      });
      var cu = units.filter(function (x) { return x.u === chosenUnit; })[0];
      el("div", { "class": "s2d-hint" }, coloured, "Text coloured by unit " + chosenUnit + (useC ? " (memory cell, squashed by tanh)" : "") + ":");
      var line = el("div", { "class": "cr-line" }, coloured);
      res.chars.forEach(function (ch, t) {
        var sp = el("span", { tabindex: "0" }, line, show(ch));
        sp.style.background = colour(cu.a[t]);
        sp.onmouseenter = sp.onfocus = sp.onclick = function () {
          var p = res.steps[t].p, idx = Array.from(p, function (v, i) { return i; }).sort(function (a, b) { return p[b] - p[a]; }).slice(0, 5);
          var nx = t + 1 < res.chars.length ? res.chars[t + 1] : null;
          pred.innerHTML = "After <b>…" + escapeHtml(res.chars.slice(Math.max(0, t - 15), t + 1).join("")) + "</b> the network expects: " +
            idx.map(function (i) { return "<b>" + (model.vocab.chars[i] === " " ? "space" : escapeHtml(model.vocab.chars[i])) + "</b> " + (100 * p[i]).toFixed(1) + "%"; }).join(", ") +
            (nx !== null ? ". Actual next: <b>" + (nx === " " ? "space" : escapeHtml(nx)) + "</b> (" + (100 * p[model.vocab.index[nx]]).toFixed(1) + "%)." : ".");
        };
      });
    }
    function colour(v) {
      v = Math.max(-1, Math.min(1, v));
      var a = Math.abs(v);
      return v >= 0 ? "rgba(192,57,43," + (a * 0.85).toFixed(3) + ")" : "rgba(31,111,178," + (a * 0.85).toFixed(3) + ")";
    }

    bTrain.onclick = function () {
      if (!model) return;
      running = !running; bTrain.textContent = running ? "Pause training" : "Continue training";
      if (running) { lastDraw = 0; tick(); } else { render(); inspect(); }
    };
    bReset.onclick = reset;
    selC.onchange = selCell.onchange = selH.onchange = reset;
    own.onchange = reset;
    inTemp.oninput = render;
    bGen.onclick = function () {
      if (!model) return;
      var p = inPrompt.value.toLowerCase();
      genOut.innerHTML = "<b>" + escapeHtml(p) + "</b>" + escapeHtml(model.generate(p, 300, +inTemp.value, R.rng(Date.now() % 1e9)));
    };
    bInspect.onclick = function () { inInspect.dataset.auto = "0"; inspect(); };
    selState.onchange = inspect;
    reset();
    if (+h.train > 0) { var wait = setInterval(function () { if (model) { clearInterval(wait); bTrain.onclick(); } }, 100); }
    root.charDemo = { get model() { return model; } };
  }
  root.CharRNNDemo = CharRNNDemo;
})(typeof window !== "undefined" ? window : this);
