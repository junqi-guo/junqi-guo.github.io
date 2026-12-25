/* CNN arena: pick one of ten small CNNs, see its layers, train it on Fashion-MNIST in the browser (TensorFlow.js,
 * WebGL), compare the runs, and test a trained network on your own drawing.
 * Self-written for the Hands-on AI & STEM Teaching Studio. Licence: MIT. Uses TensorFlow.js (Apache-2.0).
 * Settings as in demo-builds/cnnarena_torch.py and the E6.x notebooks: Adam (eps 1e-8), batch 64, cross-entropy.
 * Address presets, e.g. cnnarena.html#arch=resnet&n=6000&epochs=3&lr=0.001 (add &train=1 to start at once).
 */
(function (root) {
  "use strict";
  var tf = root.tf, A = root.CnnArenaModels, DATA = "/lab01-assets-1/studio-2d/fashion/";
  var CLASSES = ["T-shirt/top", "Trouser", "Pullover", "Dress", "Coat", "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot"];
  var COLORS = { lenet: "#7b8794", alexnet: "#d62728", vgg: "#ff7f0e", nin: "#8c564b", googlenet: "#2ca02c", resnet: "#1f77b4", densenet: "#9467bd", mobilenet: "#e377c2", efficientnet: "#17becf", convnext: "#bcbd22" };
  var CHUNK = 6000, BATCH = 64;
  // yield to the page between batches without requestAnimationFrame (which stops in background tabs)
  var mc = new MessageChannel(), waiting = [];
  mc.port1.onmessage = function () { var f = waiting.shift(); if (f) f(); };
  function yieldNow() { return new Promise(function (res) { waiting.push(res); mc.port2.postMessage(0); }); }

  function el(tag, attrs, parent, text) {
    var e = document.createElement(tag);
    for (var k in attrs || {}) e.setAttribute(k, attrs[k]);
    if (text != null) e.textContent = text;
    if (parent) parent.appendChild(e);
    return e;
  }
  function u8(url) { return fetch(url).then(function (r) { if (!r.ok) throw new Error(url + " " + r.status); return r.arrayBuffer(); }).then(function (b) { return new Uint8Array(b); }); }
  function fmt(n) { return n.toLocaleString("en-US"); }
  function pct(a) { return (100 * a).toFixed(1) + "%"; }
  function select(parent, label, options, value) {
    var row = el("label", { "class": "s2d-row" }, parent);
    el("span", { "class": "s2d-label" }, row, label);
    var s = el("select", {}, row);
    options.forEach(function (o) { var op = el("option", { value: String(o[0]) }, s, o[1]); if (String(o[0]) === String(value)) op.selected = true; });
    return s;
  }
  function paint(cv, img, off) {   // 28x28 values (Uint8 0-255 or float 0-1) -> canvas
    var ctx = cv.getContext("2d"), id = ctx.createImageData(28, 28), isU8 = img instanceof Uint8Array;
    off = off || 0;
    for (var i = 0; i < 784; i++) {
      var v = isU8 ? img[off + i] : Math.round(255 * Math.max(0, Math.min(1, img[off + i])));
      id.data[4 * i] = id.data[4 * i + 1] = id.data[4 * i + 2] = v; id.data[4 * i + 3] = 255;
    }
    ctx.putImageData(id, 0, 0);
  }

  /* ---------- line chart on a canvas ---------- */
  function chart(cv, series, o) {
    var dpr = root.devicePixelRatio || 1, W = 520, H = 260;
    if (cv.width !== W * dpr) { cv.width = W * dpr; cv.height = H * dpr; }
    var ctx = cv.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, W, H);
    var L = 48, R = 12, T = 12, B = 34, pw = W - L - R, ph = H - T - B;
    var xmax = o.xmax || 1, ymin = o.ymin, ymax = o.ymax;
    function X(x) { return L + x / xmax * pw; }
    function Y(y) { return T + (1 - (y - ymin) / (ymax - ymin)) * ph; }
    ctx.font = "11px system-ui, sans-serif"; ctx.fillStyle = "#52606d"; ctx.strokeStyle = "#e4e7eb"; ctx.lineWidth = 1;
    for (var i = 0; i <= 4; i++) {
      var yv = ymin + (ymax - ymin) * i / 4, yy = Y(yv);
      ctx.beginPath(); ctx.moveTo(L, yy); ctx.lineTo(L + pw, yy); ctx.stroke();
      ctx.textAlign = "right"; ctx.fillText(o.yfmt(yv), L - 5, yy + 4);
    }
    var xt = o.xticks || 5;
    for (i = 0; i <= xt; i++) { var xv = xmax * i / xt; ctx.textAlign = "center"; ctx.fillText(o.xfmt ? o.xfmt(xv) : String(Math.round(xv * 10) / 10), X(xv), T + ph + 14); }
    ctx.fillText(o.xlabel, L + pw / 2, H - 4);
    ctx.strokeStyle = "#9aa5b1"; ctx.strokeRect(L, T, pw, ph);
    series.forEach(function (s) {
      if (!s.pts.length) return;
      ctx.strokeStyle = s.color; ctx.lineWidth = s.width || 2; ctx.globalAlpha = s.alpha || 1;
      ctx.beginPath();
      s.pts.forEach(function (p, k) { var px = X(p[0]), py = Y(Math.max(ymin, Math.min(ymax, p[1]))); if (k) ctx.lineTo(px, py); else ctx.moveTo(px, py); });
      ctx.stroke();
      if (s.dots) { ctx.fillStyle = s.color; s.pts.forEach(function (p) { ctx.beginPath(); ctx.arc(X(p[0]), Y(Math.max(ymin, Math.min(ymax, p[1]))), 2.5, 0, 7); ctx.fill(); }); }
      ctx.globalAlpha = 1;
    });
  }

  /* ---------- draw pad: crop, scale the longest side to 28 px and centre, as Fashion-MNIST was made ---------- */
  var PAD = 280;
  function preprocess(cv) {
    var d = cv.getContext("2d").getImageData(0, 0, PAD, PAD).data, x0 = PAD, x1 = -1, y0 = PAD, y1 = -1, x, y;
    for (y = 0; y < PAD; y++) for (x = 0; x < PAD; x++) if (d[(y * PAD + x) * 4] > 20) { if (x < x0) x0 = x; if (x > x1) x1 = x; if (y < y0) y0 = y; if (y > y1) y1 = y; }
    if (x1 < 0) return null;
    var w = x1 - x0 + 1, h = y1 - y0 + 1, s = 28 / Math.max(w, h), ox = (28 - w * s) / 2, oy = (28 - h * s) / 2, img = new Float32Array(784);
    for (y = y0; y <= y1; y++) for (x = x0; x <= x1; x++) {
      var v = d[(y * PAD + x) * 4] / 255; if (!v) continue;
      var tx = Math.floor(ox + (x - x0) * s), ty = Math.floor(oy + (y - y0) * s);
      if (tx >= 0 && tx < 28 && ty >= 0 && ty < 28) img[ty * 28 + tx] += v * s * s;
    }
    for (var i = 0; i < 784; i++) img[i] = Math.min(1, img[i]);
    return img;
  }
  function fillInside(cv, shade) {   // flood the background from the border; every dark pixel it cannot reach is inside a shape
    var ctx = cv.getContext("2d"), id = ctx.getImageData(0, 0, PAD, PAD), d = id.data, seen = new Uint8Array(PAD * PAD), stack = [], i, p;
    function dark(q) { return d[q * 4] < 60; }
    for (i = 0; i < PAD; i++) { stack.push(i, (PAD - 1) * PAD + i, i * PAD, i * PAD + PAD - 1); }
    while (stack.length) {
      p = stack.pop();
      if (seen[p] || !dark(p)) continue;
      seen[p] = 1;
      var x = p % PAD, y = (p - x) / PAD;
      if (x > 0) stack.push(p - 1); if (x < PAD - 1) stack.push(p + 1); if (y > 0) stack.push(p - PAD); if (y < PAD - 1) stack.push(p + PAD);
    }
    var n = 0;
    for (p = 0; p < PAD * PAD; p++) if (!seen[p] && dark(p)) { d[p * 4] = d[p * 4 + 1] = d[p * 4 + 2] = shade; n++; }
    ctx.putImageData(id, 0, 0);
    return n;
  }

  function CnnArena() {
    var app = document.getElementById("app"), h = {};
    location.hash.slice(1).split("&").forEach(function (kv) { var p = kv.split("="); if (p[0]) h[p[0]] = decodeURIComponent(p[1] || ""); });
    var cur = A.NAMES.indexOf(h.arch) >= 0 ? h.arch : "lenet";
    var chunks = [], test = null, testX = null, runs = [], busy = false, active = null;

    tf.ready().then(function () {
      document.getElementById("ca-status").remove();
      build();
    }).catch(function (e) { document.getElementById("ca-status").textContent = "TensorFlow.js could not start: " + e.message; });

    function getTrain(n) {
      var need = Math.ceil(n / CHUNK), jobs = [];
      for (var i = 0; i < need; i++) if (!chunks[i]) jobs.push((function (k) {
        return Promise.all([u8(DATA + "train-" + k + "-images.u8"), u8(DATA + "train-" + k + "-labels.u8")]).then(function (r) { chunks[k] = { x: r[0], y: r[1] }; });
      })(i));
      return Promise.all(jobs).then(function () {
        var x = new Uint8Array(n * 784), y = new Uint8Array(n);
        for (var i = 0; i < need; i++) { var m = Math.min(CHUNK, n - i * CHUNK); x.set(chunks[i].x.subarray(0, m * 784), i * CHUNK * 784); y.set(chunks[i].y.subarray(0, m), i * CHUNK); }
        return { x: x, y: y };
      });
    }
    function getTest() {
      if (test) return Promise.resolve(test);
      return Promise.all([u8(DATA + "test-images.u8"), u8(DATA + "test-labels.u8")]).then(function (r) {
        test = { x: r[0], y: r[1], n: r[1].length };
        testX = toX(test.x, test.n);
        return test;
      });
    }
    function toX(u, n) { var f = new Float32Array(n * 784); for (var i = 0; i < f.length; i++) f[i] = u[i] / 255; return tf.tensor4d(f, [n, 28, 28, 1]); }
    function evaluate(model) {   // accuracy on the 2,000 test pictures, in chunks of 500
      var preds = new Int32Array(test.n), ok = 0;
      for (var i = 0; i < test.n; i += 500) {
        var m = Math.min(500, test.n - i);
        var p = tf.tidy(function () { return model.predict(testX.slice([i, 0, 0, 0], [m, 28, 28, 1])).argMax(-1); });
        preds.set(p.dataSync(), i); p.dispose();
      }
      for (i = 0; i < test.n; i++) if (preds[i] === test.y[i]) ok++;
      return { acc: ok / test.n, preds: preds };
    }

    function build() {
      if (tf.getBackend() !== "webgl") el("div", { "class": "ca-warn" }, app, "Your browser is running TensorFlow.js without the graphics card (backend: " + tf.getBackend() + "), so training will be slow. Start with 2,000 pictures and 1 epoch.");
      /* 1 · architecture */
      var s1 = el("div", { "class": "ca-sec" }, app);
      el("h2", {}, s1, "1 · Pick an architecture");
      var archs = el("div", { "class": "ca-archs" }, s1), btns = {};
      A.NAMES.forEach(function (n) { btns[n] = el("button", { type: "button" }, archs, A.INFO[n].label); btns[n].onclick = function () { cur = n; showArch(); }; });
      var note = el("p", { "class": "ca-note" }, s1);
      var tw = el("div", { "class": "ca-tablewrap ca-layers" }, s1);
      function showArch() {
        A.NAMES.forEach(function (n) { btns[n].className = n === cur ? "on" : ""; });
        var m = A.build(cur), rows = A.summary(m), total = 0;
        var trainable = m.trainableWeights.reduce(function (s, w) { return s + w.shape.reduce(function (a, b) { return a * b; }, 1); }, 0);
        note.textContent = A.INFO[cur].note + " Trainable parameters: " + fmt(trainable) + ".";
        var html = "<table class=\"ca-t\"><thead><tr><th>Layer (notebook name)</th><th>Type</th><th>Output (H × W × C)</th><th>Parameters</th></tr></thead><tbody>";
        rows.forEach(function (r) {
          total += r.params;
          var auto = /[A-Z]/.test(r.name);   // layers TensorFlow.js named itself (pooling, add, concatenate)
          html += "<tr><td>" + (auto ? "" : r.name.replace(/_/g, ".")) + "</td><td>" + r.type + "</td><td>" + r.shape.join(" × ") + "</td><td class=\"n\">" + (r.params ? fmt(r.params) : "") + "</td></tr>";
        });
        html += "<tr class=\"tot\"><td colspan=\"3\">Total (batch-norm layers also store running mean and variance, which are not trained)</td><td class=\"n\">" + fmt(total) + "</td></tr></tbody></table>";
        tw.innerHTML = html;
        m.dispose();
        bTrain.textContent = "Train " + A.INFO[cur].short;
      }

      /* 2 · train */
      var s2 = el("div", { "class": "ca-sec" }, app);
      el("h2", {}, s2, "2 · Train it");
      var ctr = el("div", { "class": "ca-row" }, s2);
      var selN = select(ctr, "Pictures", [[2000, "2,000 (fast, phones)"], [6000, "6,000"], [12000, "12,000"]], h.n || 6000);
      var selE = select(ctr, "Epochs", [[1, "1"], [2, "2"], [3, "3"], [5, "5"], [8, "8"], [10, "10"]], h.epochs || 3);
      var selLR = select(ctr, "Learning rate", [[0.0003, "0.0003"], [0.001, "0.001 (Adam default)"], [0.003, "0.003"], [0.01, "0.01"]], h.lr || 0.001);
      var brow = el("div", { "class": "s2d-row" }, s2);
      var bTrain = el("button", { type: "button", "class": "ca-main" }, brow, "Train");
      var bStop = el("button", { type: "button" }, brow, "Stop");
      bStop.disabled = true;
      el("span", { "class": "s2d-hint" }, brow, "Adam optimiser, batches of 64 pictures, cross-entropy loss. Test accuracy is measured on 2,000 pictures the network never trains on, four times per epoch.");
      var prog = el("div", { "class": "ca-prog" }, s2), progBar = el("div", {}, prog);
      var stats = el("div", { "class": "ca-stats" }, s2), st = {};
      [["ep", "Epoch"], ["loss", "Training loss (last 20 batches)"], ["acc", "Test accuracy"], ["ips", "Pictures per second"], ["time", "Training time"]].forEach(function (k) {
        var b = el("div", { "class": "ca-stat" }, stats); el("span", {}, b, k[1]); st[k[0]] = el("b", {}, b, "–");
      });
      var crow = el("div", { "class": "ca-row" }, s2);
      var cb1 = el("div", { "class": "ca-chartbox" }, crow); var cvLoss = el("canvas", { "class": "ca-chart" }, cb1); el("div", { "class": "ca-cap" }, cb1, "Training loss of every batch (light) and its running average (dark).");
      var cb2 = el("div", { "class": "ca-chartbox" }, crow); var cvAcc = el("canvas", { "class": "ca-chart" }, cb2); el("div", { "class": "ca-cap" }, cb2, "Test accuracy of this run.");

      /* 3 · compare */
      var s3 = el("div", { "class": "ca-sec" }, app);
      el("h2", {}, s3, "3 · Compare your runs");
      el("p", { "class": "ca-note" }, s3, "Every run you train is kept here (until you reload the page). Same data and settings make the comparison fair; change one thing at a time.");
      var crow3 = el("div", { "class": "ca-row" }, s3);
      var cb3 = el("div", { "class": "ca-chartbox" }, crow3); var cvCmp = el("canvas", { "class": "ca-chart" }, cb3); var keyCmp = el("div", { "class": "ca-cap" }, cb3, "Test accuracy of all runs.");
      var tw3 = el("div", { "class": "ca-tablewrap" }, crow3);
      var bClear = el("button", { type: "button" }, s3, "Forget all runs");

      /* 4 · try */
      var s4 = el("div", { "class": "ca-sec" }, app);
      el("h2", {}, s4, "4 · Test a network you trained");
      var info4 = el("p", { "class": "ca-note" }, s4, "Train a network first (part 2).");
      var selRun = select(s4, "Network", [], "");
      var row4 = el("div", { "class": "ca-row" }, s4);
      var padCol = el("div", {}, row4);
      var pad = el("canvas", { width: String(PAD), height: String(PAD), "class": "ca-pad", "aria-label": "Drawing pad: draw a piece of clothing" }, padCol);
      var pr = el("div", { "class": "s2d-row" }, padCol);
      var bClr = el("button", { type: "button" }, pr, "Clear");
      var bFill = el("button", { type: "button" }, pr, "Fill inside");
      var bMir = el("button", { type: "button" }, pr, "Mirror");
      var bRnd = el("button", { type: "button" }, pr, "Random test picture");
      el("div", { "class": "s2d-hint", style: "max-width:300px" }, padCol, "Draw the outline of a shirt, trousers, a shoe or a bag, then press Fill inside: Fashion-MNIST pictures are filled shapes, light on dark. " +
        "Every shoe in Fashion-MNIST points to the left, and trousers have a clear gap between the legs. Draw a shoe pointing right, then press Mirror: the network has only ever seen one direction.");
      var seeCol = el("div", {}, row4);
      var see = el("canvas", { width: "28", height: "28", "class": "ca-img" }, seeCol);
      var seeCap = el("div", { "class": "s2d-hint", style: "max-width:120px" }, seeCol, "What the network sees (28 × 28).");
      var bars = el("div", { "class": "ca-bars" }, row4), barEls = [];
      CLASSES.forEach(function (c) {
        var r = el("div", { "class": "ca-bar" }, bars); el("span", {}, r, c);
        var tr = el("span", { "class": "tr" }, r), fill = el("div", {}, tr); var v = el("span", {}, r, "");
        barEls.push({ r: r, fill: fill, v: v });
      });
      el("h2", { style: "margin-top:12px" }, s4, "Test pictures this network gets wrong");
      var misInfo = el("p", { "class": "ca-note" }, s4, "");
      var misGrid = el("div", { "class": "ca-grid" }, s4);

      var ctx = pad.getContext("2d"), drawing = false, last = null, curImg = null;
      function clearPad() { ctx.fillStyle = "#000"; ctx.fillRect(0, 0, PAD, PAD); }
      clearPad();
      function pos(e) { var b = pad.getBoundingClientRect(); return { x: (e.clientX - b.left) * PAD / b.width, y: (e.clientY - b.top) * PAD / b.height }; }
      function move(e) {
        if (!drawing) return;
        var p = pos(e);
        ctx.strokeStyle = "#fff"; ctx.lineWidth = 14; ctx.lineCap = "round"; ctx.lineJoin = "round";
        ctx.beginPath(); ctx.moveTo(last.x, last.y); ctx.lineTo(p.x + 0.01, p.y); ctx.stroke(); last = p;
      }
      pad.addEventListener("pointerdown", function (e) { drawing = true; last = pos(e); pad.setPointerCapture(e.pointerId); move(e); e.preventDefault(); });
      pad.addEventListener("pointermove", move);
      function up() { if (drawing) { drawing = false; setInput(preprocess(pad), "Your drawing."); } }
      ["pointerup", "pointercancel", "pointerleave"].forEach(function (ev) { pad.addEventListener(ev, up); });
      bClr.onclick = function () { clearPad(); setInput(null); };
      bMir.onclick = function () {
        var tmp = document.createElement("canvas"); tmp.width = PAD; tmp.height = PAD;
        tmp.getContext("2d").drawImage(pad, 0, 0);
        ctx.save(); ctx.setTransform(-1, 0, 0, 1, PAD, 0); ctx.drawImage(tmp, 0, 0); ctx.restore();
        setInput(preprocess(pad), "Your drawing, mirrored.");
      };
      bFill.onclick = function () { fillInside(pad, 180); setInput(preprocess(pad), "Your drawing, filled."); };
      bRnd.onclick = function () {
        getTest().then(function () {
          var k = Math.floor(Math.random() * test.n), img = new Float32Array(784);
          for (var i = 0; i < 784; i++) img[i] = test.x[k * 784 + i] / 255;
          setInput(img, "Test picture #" + k + ": " + CLASSES[test.y[k]] + ".");
        });
      };
      function chosenRun() { var id = +selRun.value; return runs.filter(function (r) { return r.id === id; })[0]; }
      function setInput(img, label) {
        curImg = img;
        if (!img) { see.getContext("2d").clearRect(0, 0, 28, 28); seeCap.textContent = "What the network sees (28 × 28)."; barEls.forEach(function (b) { b.fill.style.width = "0"; b.v.textContent = ""; b.r.className = "ca-bar"; }); return; }
        paint(see, img);
        seeCap.textContent = (label || "") + " What the network sees (28 × 28).";
        predict();
      }
      function predict() {
        var run = chosenRun();
        if (!curImg || !run) return;
        var p = tf.tidy(function () { return tf.softmax(run.model.predict(tf.tensor4d(curImg, [1, 28, 28, 1]))).dataSync(); });
        var best = 0; for (var i = 1; i < 10; i++) if (p[i] > p[best]) best = i;
        barEls.forEach(function (b, i) { b.fill.style.width = (100 * p[i]).toFixed(1) + "%"; b.v.textContent = pct(p[i]); b.r.className = "ca-bar" + (i === best ? " top" : ""); });
      }
      selRun.onchange = function () { predict(); showMistakes(); };
      function refreshRuns() {
        var keep = selRun.value;
        selRun.innerHTML = "";
        runs.forEach(function (r) { el("option", { value: String(r.id) }, selRun, "#" + r.id + " " + A.INFO[r.arch].short + " — " + fmt(r.n) + " pictures, " + r.epochs + " epochs" + (r.done ? ", " + pct(r.final) : ", training…")); });
        if (runs.some(function (r) { return String(r.id) === keep; })) selRun.value = keep; else if (runs.length) selRun.value = String(runs[runs.length - 1].id);
        info4.textContent = runs.length ? "Draw a piece of clothing (or take a random test picture) and see the class probabilities of the network you choose." : "Train a network first (part 2).";
      }
      function showMistakes() {
        misGrid.innerHTML = "";
        var run = chosenRun();
        if (!run || !run.preds) { misInfo.textContent = "Appears when a run has been tested."; return; }
        var wrong = [];
        for (var i = 0; i < test.n; i++) if (run.preds[i] !== test.y[i]) wrong.push(i);
        misInfo.textContent = wrong.length + " of " + fmt(test.n) + " test pictures are classified wrongly (last test of run #" + run.id + "). The first 24 (true class → network's answer); tap one to test it above:";
        wrong.slice(0, 24).forEach(function (k) {
          var b = el("div", { "class": "ca-mis" }, misGrid), cv = el("canvas", { width: "28", height: "28" }, b);
          paint(cv, test.x, k * 784);
          el("span", {}, b, CLASSES[test.y[k]] + " → " + CLASSES[run.preds[k]]);
          b.onclick = function () { var img = new Float32Array(784); for (var i = 0; i < 784; i++) img[i] = test.x[k * 784 + i] / 255; setInput(img, "Test picture #" + k + ": " + CLASSES[test.y[k]] + "."); };
        });
      }

      function drawCurrent(run) {
        var L = run.losses, pts = L.map(function (v, i) { return [(i + 1) / run.steps, v]; }), sm = [], a = null;
        L.forEach(function (v, i) { a = a === null ? v : 0.95 * a + 0.05 * v; sm.push([(i + 1) / run.steps, a]); });
        var ymax = Math.max(0.5, Math.min(3, L.length ? Math.max.apply(null, L.slice(0, 50).concat([2.4])) : 2.5));
        chart(cvLoss, [{ pts: pts, color: COLORS[run.arch], width: 1, alpha: 0.3 }, { pts: sm, color: COLORS[run.arch], width: 2 }],
          { xmax: run.epochs, ymin: 0, ymax: ymax, xlabel: "epochs", yfmt: function (v) { return v.toFixed(1); }, xticks: Math.min(10, run.epochs * 2) });
        chart(cvAcc, [{ pts: run.curve.map(function (c) { return [c.ep, c.acc]; }), color: COLORS[run.arch], dots: true }],
          { xmax: run.epochs, ymin: 0, ymax: 1, xlabel: "epochs", yfmt: function (v) { return Math.round(100 * v) + "%"; }, xticks: Math.min(10, run.epochs * 2) });
      }
      function drawCompare() {
        var xmax = runs.reduce(function (m, r) { return Math.max(m, r.epochs); }, 1);
        chart(cvCmp, runs.map(function (r) { return { pts: r.curve.map(function (c) { return [c.ep, c.acc]; }), color: COLORS[r.arch], width: r === active ? 3 : 2 }; }),
          { xmax: xmax, ymin: 0, ymax: 1, xlabel: "epochs", yfmt: function (v) { return Math.round(100 * v) + "%"; }, xticks: Math.min(10, xmax * 2) });
        var seen = {};
        keyCmp.innerHTML = "Test accuracy of all runs. " + runs.filter(function (r) { if (seen[r.arch]) return false; seen[r.arch] = 1; return true; })
          .map(function (r) { return "<span class=\"ca-key\" style=\"background:" + COLORS[r.arch] + "\"></span>" + A.INFO[r.arch].short; }).join(" &nbsp;");
        var html = "<table class=\"ca-t\"><thead><tr><th>#</th><th>Network</th><th>Parameters</th><th>Pictures × epochs</th><th>Learning rate</th><th>Pictures / s</th><th>Time</th><th>Test accuracy</th></tr></thead><tbody>";
        runs.forEach(function (r) {
          html += "<tr><td>" + r.id + "</td><td><span class=\"ca-key\" style=\"background:" + COLORS[r.arch] + "\"></span>" + A.INFO[r.arch].short + "</td><td class=\"n\">" + fmt(r.params) +
            "</td><td>" + fmt(r.n) + " × " + r.epochs + "</td><td>" + r.lr + "</td><td class=\"n\">" + (r.ips ? fmt(Math.round(r.ips)) : "–") + "</td><td class=\"n\">" + (r.seconds ? r.seconds.toFixed(0) + " s" : "–") +
            "</td><td class=\"n\">" + (r.curve.length > 1 ? pct(r.curve[r.curve.length - 1].acc) : "–") + (r.stopped ? " (stopped)" : r.done ? "" : " …") + "</td></tr>";
        });
        tw3.innerHTML = html + "</tbody></table>";
      }
      bClear.onclick = function () {
        if (busy) return;
        runs.forEach(function (r) { r.model.dispose(); });
        runs = []; active = null; refreshRuns(); drawCompare(); showMistakes(); setInput(curImg);
      };

      bStop.onclick = function () { if (active && active.model) { active.model.stopTraining = true; active.stopped = true; } };
      bTrain.onclick = train;
      function train() {
        if (busy) return;
        busy = true; bTrain.disabled = true; bStop.disabled = false; bClear.disabled = true;
        var arch = cur, n = +selN.value, epochs = +selE.value, lr = +selLR.value;
        st.ep.textContent = "loading data…";
        Promise.all([getTrain(n), getTest()]).then(function (r) {
          var tr = r[0], model = A.build(arch);
          model.compile({ optimizer: tf.train.adam(lr, 0.9, 0.999, 1e-8), loss: function (yt, yp) { return tf.losses.softmaxCrossEntropy(yt, yp); } });
          var xs = toX(tr.x, n), ys = tf.tidy(function () { return tf.oneHot(tf.tensor1d(Int32Array.from(tr.y), "int32"), 10); });
          var steps = Math.ceil(n / BATCH), evalEvery = Math.max(1, Math.round(steps / 4));
          var run = { id: runs.length ? runs[runs.length - 1].id + 1 : 1, arch: arch, n: n, epochs: epochs, lr: lr, model: model, steps: steps, losses: [], curve: [],
            params: model.trainableWeights.reduce(function (s, w) { return s + w.shape.reduce(function (a, b) { return a * b; }, 1); }, 0) };
          var e0 = evaluate(model); run.curve.push({ ep: 0, acc: e0.acc });
          runs.push(run); active = run; refreshRuns();
          var epoch = 0, timed = 0, batches = 0, tStart = performance.now(), evalMs = 0;
          var lastDraw = 0;
          function show(force) {
            if (!force && performance.now() - lastDraw < 150) return;
            lastDraw = performance.now();
            var L = run.losses.slice(-20);
            st.ep.textContent = Math.min(epoch + 1, epochs) + " / " + epochs;
            st.loss.textContent = L.length ? (L.reduce(function (a, b) { return a + b; }, 0) / L.length).toFixed(3) : "–";
            st.acc.textContent = pct(run.curve[run.curve.length - 1].acc);
            st.ips.textContent = run.ips ? fmt(Math.round(run.ips)) : "…";
            st.time.textContent = ((performance.now() - tStart - evalMs) / 1000).toFixed(0) + " s";
            progBar.style.width = (100 * batches / (steps * epochs)).toFixed(1) + "%";
            drawCurrent(run); drawCompare();
          }
          show(true);
          return model.fit(xs, ys, { batchSize: BATCH, epochs: epochs, shuffle: true, callbacks: {
            onEpochBegin: function (e) { epoch = e; },
            onBatchEnd: function (b, logs) {
              var now = performance.now();
              batches++;
              timed += (b + 1 === steps && n % BATCH) ? n % BATCH : BATCH;
              run.ips = timed / ((now - tStart - evalMs) / 1000);   // pictures per second of training time (wall clock, without the test runs)
              run.losses.push(logs.loss);
              if ((b + 1) % evalEvery === 0 || b + 1 === steps) {
                var te = performance.now(), ev = evaluate(model);
                run.curve.push({ ep: epoch + (b + 1) / steps, acc: ev.acc }); run.preds = ev.preds;
                evalMs += performance.now() - te;
              }
              show();
              return yieldNow();
            } } }).then(function () {
            xs.dispose(); ys.dispose();
            run.seconds = (performance.now() - tStart - evalMs) / 1000;
            run.done = true; run.final = run.curve[run.curve.length - 1].acc;
            show(true); refreshRuns(); showMistakes(); predict();
          });
        }).catch(function (e) { st.ep.textContent = "error: " + e.message; }).then(function () {
          busy = false; bTrain.disabled = false; bStop.disabled = true; bClear.disabled = false; active = null; drawCompare();
        });
      }
      root.CnnArenaState = { runs: function () { return runs; }, test: function () { return test; } };  // for the studio's tests and the Grad-CAM page

      showArch(); refreshRuns(); drawCompare(); showMistakes();
      chart(cvLoss, [], { xmax: 1, ymin: 0, ymax: 2.5, xlabel: "epochs", yfmt: function (v) { return v.toFixed(1); } });
      chart(cvAcc, [], { xmax: 1, ymin: 0, ymax: 1, xlabel: "epochs", yfmt: function (v) { return Math.round(100 * v) + "%"; } });
      getTest();
      if (h.train === "1") train();
    }
  }
  root.CnnArena = CnnArena;
})(this);
