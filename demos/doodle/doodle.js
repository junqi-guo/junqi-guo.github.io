/* Doodle recognition page. Hands-on AI & STEM Teaching Studio, MIT licence, written new (idea of a live doodle guesser: doodleNet).
 * The studio model (make_doodle_model.py, PyTorch) is rebuilt here with the same layers and loaded from doodle-weights.bin
 * (Keras layout). Drawings are turned into 28 x 28 pictures the way the Quick, Draw! bitmaps look (measured on the data): drawing
 * centred, longest side 26 pixels, lines about 1.9 pixels wide, white on black, values 0...1.
 */
(function () {
  "use strict";
  var MODEL = "/lab01-assets-2/doodle/model/doodle-model.json", WEIGHTS = "/lab01-assets-2/doodle/model/doodle-weights.bin", DATA = "/lab01-assets-2/doodle/model/browser-data/";
  var $ = function (id) { return document.getElementById(id); };
  var pad = $("pad"), ctx = pad.getContext("2d");
  var strokes = [], cur = null, info = null, studio = null, mine = null, mineClasses = null, mode = "studio", stopFlag = false, timer = null;

  // ---------- drawing pad ----------
  function redraw() {
    ctx.fillStyle = "#fff"; ctx.fillRect(0, 0, pad.width, pad.height);
    ctx.strokeStyle = "#111"; ctx.lineWidth = 5; ctx.lineCap = "round"; ctx.lineJoin = "round";
    strokes.forEach(function (s) {
      ctx.beginPath(); ctx.moveTo(s[0][0], s[0][1]);
      if (s.length === 1) ctx.lineTo(s[0][0] + 0.1, s[0][1]);
      for (var i = 1; i < s.length; i++) ctx.lineTo(s[i][0], s[i][1]);
      ctx.stroke();
    });
  }
  function pos(e) { var r = pad.getBoundingClientRect(); return [(e.clientX - r.left) * pad.width / r.width, (e.clientY - r.top) * pad.height / r.height]; }
  pad.addEventListener("pointerdown", function (e) { e.preventDefault(); pad.setPointerCapture(e.pointerId); cur = [pos(e)]; strokes.push(cur); redraw(); });
  pad.addEventListener("pointermove", function (e) { if (!cur) return; var p = pos(e), q = cur[cur.length - 1];
    if (Math.hypot(p[0] - q[0], p[1] - q[1]) >= 2) { cur.push(p); redraw(); schedule(); } });
  function end() { if (cur) { cur = null; schedule(0); } }
  pad.addEventListener("pointerup", end); pad.addEventListener("pointercancel", end);
  $("clear").onclick = function () { strokes = []; redraw(); predict(); };
  $("undo").onclick = function () { strokes.pop(); redraw(); predict(); };
  function schedule(ms) { clearTimeout(timer); timer = setTimeout(predict, ms === undefined ? 150 : ms); }

  // ---------- drawing -> 28 x 28 ----------
  function toPixels() {
    var pts = [].concat.apply([], strokes);
    if (!pts.length) return null;
    var x0 = Infinity, y0 = Infinity, x1 = -Infinity, y1 = -Infinity;
    pts.forEach(function (p) { x0 = Math.min(x0, p[0]); y0 = Math.min(y0, p[1]); x1 = Math.max(x1, p[0]); y1 = Math.max(y1, p[1]); });
    var S = 4, N = 28 * S, span = Math.max(x1 - x0, y1 - y0, 1), k = 24 * S / span;      // centres span 24 px; with the line width the ink spans 26
    var cx = (x0 + x1) / 2, cy = (y0 + y1) / 2;
    var cv = document.createElement("canvas"); cv.width = cv.height = N;
    var g = cv.getContext("2d");
    g.fillStyle = "#000"; g.fillRect(0, 0, N, N);
    g.strokeStyle = "#fff"; g.fillStyle = "#fff"; g.lineWidth = 1.9 * S; g.lineCap = "round"; g.lineJoin = "round";
    strokes.forEach(function (s) {
      var f = function (p) { return [N / 2 + (p[0] - cx) * k, N / 2 + (p[1] - cy) * k]; };
      var a = f(s[0]);
      if (s.length === 1) { g.beginPath(); g.arc(a[0], a[1], 0.95 * S, 0, 7); g.fill(); return; }
      g.beginPath(); g.moveTo(a[0], a[1]);
      for (var i = 1; i < s.length; i++) { var b = f(s[i]); g.lineTo(b[0], b[1]); }
      g.stroke();
    });
    var d = g.getImageData(0, 0, N, N).data, out = new Float32Array(784);
    for (var y = 0; y < 28; y++) for (var x = 0; x < 28; x++) {
      var sum = 0;
      for (var dy = 0; dy < S; dy++) for (var dx = 0; dx < S; dx++) sum += d[4 * ((y * S + dy) * N + x * S + dx)];
      out[y * 28 + x] = sum / (S * S * 255);
    }
    return out;
  }
  function showSeen(px) {
    var s = $("seen").getContext("2d"), im = s.createImageData(28, 28);
    for (var i = 0; i < 784; i++) { var v = px ? Math.round(px[i] * 255) : 0; im.data[4 * i] = im.data[4 * i + 1] = im.data[4 * i + 2] = v; im.data[4 * i + 3] = 255; }
    s.putImageData(im, 0, 0);
  }

  // ---------- models ----------
  function studioModel(nClasses) {
    var L = tf.layers, m = tf.sequential();
    m.add(L.conv2d({ name: "c1", inputShape: [28, 28, 1], filters: 32, kernelSize: 3, padding: "same", activation: "relu" }));
    m.add(L.conv2d({ name: "c2", filters: 32, kernelSize: 3, padding: "same", activation: "relu" }));
    m.add(L.maxPooling2d({ poolSize: 2 }));
    m.add(L.conv2d({ name: "c3", filters: 64, kernelSize: 3, padding: "same", activation: "relu" }));
    m.add(L.conv2d({ name: "c4", filters: 64, kernelSize: 3, padding: "same", activation: "relu" }));
    m.add(L.maxPooling2d({ poolSize: 2 }));
    m.add(L.conv2d({ name: "c5", filters: 128, kernelSize: 3, padding: "same", activation: "relu" }));
    m.add(L.maxPooling2d({ poolSize: 2 }));
    m.add(L.flatten());
    m.add(L.dense({ name: "d1", units: 256, activation: "relu" }));
    m.add(L.dense({ name: "d2", units: nClasses }));
    return m;
  }
  function loadStudio() {
    return fetch(MODEL).then(function (r) { return r.json(); }).then(function (j) {
      info = j;
      return fetch(WEIGHTS).then(function (r) { return r.arrayBuffer(); });
    }).then(function (buf) {
      var f = new Float32Array(buf), off = 0, m = studioModel(info.classes.length);
      info.layers.forEach(function (l) {
        var nk = l.kernel.reduce(function (a, b) { return a * b; }, 1), nb = l.bias[0];
        // slice (a copy), not subarray: TensorFlow.js 3.21 read the wrong numbers from subarray views (measured on this page)
        m.getLayer(l.name).setWeights([tf.tensor(f.slice(off, off + nk), l.kernel), tf.tensor1d(f.slice(off + nk, off + nk + nb))]);
        off += nk + nb;
      });
      if (off !== f.length) throw new Error("weight file does not match the model");
      studio = m;
      $("trained").textContent = "A CNN with " + info.params.toLocaleString("en-US") + " parameters (5 convolution layers, 2 dense layers), trained " +
        "by the studio in PyTorch on " + info.data.replace(/ \(Google, CC BY 4.0\)/, "") + " (" + info.training + ") on one GPU (" + info.device +
        ") in " + Math.round(info.train_seconds / 60) + " minutes. On the test doodles it guesses right " + (100 * info.test_accuracy).toFixed(1) +
        "% of the time (the right answer is among its top three " + (100 * info.test_top3).toFixed(1) + "% of the time). Most often mixed up: " +
        info.most_confused.slice(0, 4).map(function (c) { return c.true + " → " + c.guessed; }).join(", ") + ".";
      $("classes").textContent = info.classes.join(", ");
      buildPick();
      $("status").textContent = "Ready: draw something.";
    });
  }

  function probs(m, px) {      // the studio model outputs scores (softmax here); "your model" already ends with a softmax layer
    return tf.tidy(function () { var y = m.predict(tf.tensor4d(px, [1, 28, 28, 1])); return (m === studio ? tf.softmax(y) : y).dataSync(); });
  }
  function predict() {
    var px = toPixels(); showSeen(px);
    var box = $("bars"); box.innerHTML = "";
    if (!px) { $("status").textContent = "Draw something."; return; }
    var m = mode === "mine" ? mine : studio, names = mode === "mine" ? mineClasses : info && info.classes;
    if (!m) return;
    var p = probs(m, px), idx = Array.prototype.map.call(p, function (v, i) { return i; }).sort(function (a, b) { return p[b] - p[a]; }).slice(0, Math.min(5, p.length));
    idx.forEach(function (i, r) {
      var row = document.createElement("div"); row.className = "bar" + (r === 0 ? " top" : "");
      row.innerHTML = "<span></span><span class=\"tr\"><span style=\"width:" + (100 * p[i]).toFixed(1) + "%\"></span></span><span class=\"v\">" + (100 * p[i]).toFixed(1) + "%</span>";
      row.firstChild.textContent = names[i]; box.appendChild(row);
    });
    $("status").textContent = (p[idx[0]] > 0.5 ? "I think it is " : "Maybe ") + names[idx[0]] + (p[idx[0]] > 0.5 ? "." : "? Keep drawing.");
  }
  $("suggest").onclick = function () {
    var names = mode === "mine" ? mineClasses : info.classes;
    $("prompt").textContent = "Draw: " + names[Math.floor(Math.random() * names.length)];
    strokes = []; redraw(); predict();
  };
  [].forEach.call($("tabs").children, function (b) {
    b.onclick = function () { mode = b.dataset.m; [].forEach.call($("tabs").children, function (x) { x.className = x === b ? "on" : ""; }); predict(); };
  });

  // ---------- train your own ----------
  var DEFAULT = ["cat", "house", "sun", "fish", "bicycle"];
  function buildPick() {
    info.classes.forEach(function (c) {
      var l = document.createElement("label"), cb = document.createElement("input");
      cb.type = "checkbox"; cb.value = c; cb.checked = DEFAULT.indexOf(c) >= 0;
      l.appendChild(cb); l.appendChild(document.createTextNode(" " + c)); $("pick").appendChild(l);
    });
  }
  function myModel(arch, n) {
    var L = tf.layers, m = tf.sequential();
    if (arch === "dense") {
      m.add(L.flatten({ inputShape: [28, 28, 1] }));
      m.add(L.dense({ units: 64, activation: "relu" }));
    } else if (arch === "tiny") {
      m.add(L.conv2d({ inputShape: [28, 28, 1], filters: 8, kernelSize: 3, padding: "same", activation: "relu" }));
      m.add(L.maxPooling2d({ poolSize: 2 }));
      m.add(L.conv2d({ filters: 16, kernelSize: 3, padding: "same", activation: "relu" }));
      m.add(L.maxPooling2d({ poolSize: 2 }));
      m.add(L.flatten());
    } else {
      m.add(L.conv2d({ inputShape: [28, 28, 1], filters: 16, kernelSize: 3, padding: "same", activation: "relu" }));
      m.add(L.conv2d({ filters: 16, kernelSize: 3, padding: "same", activation: "relu" }));
      m.add(L.maxPooling2d({ poolSize: 2 }));
      m.add(L.conv2d({ filters: 32, kernelSize: 3, padding: "same", activation: "relu" }));
      m.add(L.maxPooling2d({ poolSize: 2 }));
      m.add(L.flatten());
      m.add(L.dense({ units: 64, activation: "relu" }));
    }
    m.add(L.dense({ units: n, activation: "softmax" }));
    m.compile({ optimizer: tf.train.adam(0.001), loss: "categoricalCrossentropy", metrics: ["accuracy"] });
    return m;
  }
  function chart(acc, epochs) {
    var cv = $("chart"), g = cv.getContext("2d"), W = cv.width, H = cv.height, L = 40, B = 24, T = 10, R = 10;
    g.clearRect(0, 0, W, H); g.font = "11px system-ui, sans-serif"; g.fillStyle = "#52606d"; g.strokeStyle = "#e4e7eb";
    for (var a = 0; a <= 100; a += 25) { var y = T + (1 - a / 100) * (H - T - B); g.beginPath(); g.moveTo(L, y); g.lineTo(W - R, y); g.stroke(); g.fillText(a + "%", 6, y + 4); }
    g.fillText("epoch", W / 2 - 10, H - 6);
    var px = function (i) { return L + i / epochs * (W - L - R); };
    for (var e = 0; e <= epochs; e++) g.fillText(String(e), px(e) - 3, H - B + 13);
    g.strokeStyle = "#1d4ed8"; g.fillStyle = "#1d4ed8"; g.lineWidth = 2; g.beginPath();
    acc.forEach(function (v, i) { var x = px(i + 1), y = T + (1 - v) * (H - T - B); if (i) g.lineTo(x, y); else g.moveTo(x, y); });
    g.stroke(); g.lineWidth = 1;
    acc.forEach(function (v, i) { g.beginPath(); g.arc(px(i + 1), T + (1 - v) * (H - T - B), 3, 0, 7); g.fill(); });
  }
  $("stop").onclick = function () { stopFlag = true; };
  $("train").onclick = function () {
    var pick = [].filter.call($("pick").querySelectorAll("input"), function (c) { return c.checked; }).map(function (c) { return c.value; });
    if (pick.length < 3 || pick.length > 10) { $("tstatus").textContent = "Pick between 3 and 10 things (now " + pick.length + ")."; return; }
    var btn = $("train"); btn.disabled = true; stopFlag = false;
    $("tstatus").textContent = "Downloading " + pick.length + " × 1,000 doodles…";
    Promise.all(pick.map(function (c) { return fetch(DATA + encodeURIComponent(c) + ".u8").then(function (r) { if (!r.ok) throw new Error(c); return r.arrayBuffer(); }); }))
      .then(function (bufs) {
        var n = pick.length, NTR = 800, NTE = 200;
        var xtr = new Float32Array(n * NTR * 784), ytr = [], xte = new Float32Array(n * NTE * 784), yte = [];
        bufs.forEach(function (b, ci) {
          var u = new Uint8Array(b);
          for (var j = 0; j < 1000; j++) {
            var dst = j < NTR ? xtr : xte, k = j < NTR ? (ci * NTR + j) : (ci * NTE + j - NTR);
            for (var p = 0; p < 784; p++) dst[k * 784 + p] = u[j * 784 + p] / 255;
            (j < NTR ? ytr : yte).push(ci);
          }
        });
        var Xtr = tf.tensor4d(xtr, [n * NTR, 28, 28, 1]), Ytr = tf.oneHot(tf.tensor1d(ytr, "int32"), n);
        var Xte = tf.tensor4d(xte, [n * NTE, 28, 28, 1]), Yte = tf.oneHot(tf.tensor1d(yte, "int32"), n);
        var epochs = +$("epochs").value, m = myModel($("arch").value, n), acc = [], t0 = performance.now();
        chart(acc, epochs);
        $("tstatus").textContent = "Training on " + (n * NTR).toLocaleString("en-US") + " doodles (" + m.countParams().toLocaleString("en-US") + " parameters)…";
        return m.fit(Xtr, Ytr, {
          epochs: epochs, batchSize: 32, shuffle: true, validationData: [Xte, Yte],
          callbacks: {
            onEpochEnd: function (ep, logs) {
              acc.push(logs.val_acc !== undefined ? logs.val_acc : logs.val_accuracy); chart(acc, epochs);
              $("tstatus").textContent = "Epoch " + (ep + 1) + " of " + epochs + ": test accuracy " + (100 * acc[acc.length - 1]).toFixed(1) +
                "% (" + ((performance.now() - t0) / 1000).toFixed(0) + " s so far).";
              if (stopFlag) m.stopTraining = true;
            }
          }
        }).then(function () {
          tf.dispose([Xtr, Ytr, Xte, Yte]);
          if (mine) mine.dispose();
          mine = m; mineClasses = pick;
          $("tab-mine").disabled = false;
          $("tstatus").textContent += " Done in " + ((performance.now() - t0) / 1000).toFixed(0) + " s. Press \"Your model\" above and draw one of: " + pick.join(", ") + ".";
          btn.disabled = false;
        });
      }).catch(function (e) { $("tstatus").textContent = "Could not train: " + e.message; btn.disabled = false; });
  };

  redraw();
  loadStudio().catch(function (e) { $("status").textContent = "Could not load the model: " + e.message; });
})();
