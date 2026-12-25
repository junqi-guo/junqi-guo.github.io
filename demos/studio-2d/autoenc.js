/* Autoencoder draw-pad: draw a digit -> a point in a 2-D latent space -> reconstruction; drag in the latent
 * space to generate; interpolate; compare a plain and a denoising autoencoder on noisy or erased input;
 * train a small autoencoder live. Self-written for the Hands-on AI & STEM Teaching Studio. Licence: MIT.
 * Interface idea (drag in the latent space and watch the decoder draw) after Eric Zhang's vae-cnn-mnist demo
 * (reference only, no code taken). The draw-pad pre-processing is the same as the studio's E5.7 pad.
 * Weights: trained by make_autoenc_models.py (same code as the E7.5 notebooks); uses mlplib.js.
 */
(function (root) {
  "use strict";
  var M = root.StudioMLP, BASE = "/lab01-assets-1/studio-2d/models/autoenc/";
  var COLORS = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b", "#e377c2", "#7f7f7f", "#bcbd22", "#17becf"];
  function el(tag, attrs, parent, text) {
    var e = document.createElement(tag);
    for (var k in attrs || {}) e.setAttribute(k, attrs[k]);
    if (text != null) e.textContent = text;
    if (parent) parent.appendChild(e);
    return e;
  }
  function bin(url, type) { return fetch(url).then(function (r) { if (!r.ok) throw new Error(url + " " + r.status); return r.arrayBuffer(); }).then(function (b) { return new type(b); }); }
  function bce(y, t) { var s = 0; for (var i = 0; i < t.length; i++) { var p = Math.min(Math.max(y[i], 1e-7), 1 - 1e-7); s -= t[i] * Math.log(p) + (1 - t[i]) * Math.log(1 - p); } return s / t.length; }
  function paint(cv, img) {   // 28x28 values in [0,1] -> canvas (white digit on black, like MNIST)
    var ctx = cv.getContext("2d"), id = ctx.createImageData(28, 28);
    for (var i = 0; i < 784; i++) { var v = Math.round(255 * Math.max(0, Math.min(1, img[i]))); id.data[4 * i] = id.data[4 * i + 1] = id.data[4 * i + 2] = v; id.data[4 * i + 3] = 255; }
    ctx.putImageData(id, 0, 0);
  }
  function digitCanvas(parent, label, cls) {
    var box = el("figure", { "class": "ae-fig " + (cls || "") }, parent);
    var cv = el("canvas", { width: "28", height: "28", "class": "ae-img" }, box);
    var cap = el("figcaption", {}, box, label);
    return { cv: cv, cap: cap, box: box };
  }

  /* ---- draw pad: same pre-processing as the E5.7 pad (crop, area-average to 20 px, centre of mass in the middle) */
  var PAD = 280, PEN = 22;
  function preprocess(padCv) {
    var d = padCv.getContext("2d").getImageData(0, 0, PAD, PAD).data, x0 = PAD, x1 = -1, y0 = PAD, y1 = -1, x, y;
    for (y = 0; y < PAD; y++) for (x = 0; x < PAD; x++) if (d[(y * PAD + x) * 4] > 20) { if (x < x0) x0 = x; if (x > x1) x1 = x; if (y < y0) y0 = y; if (y > y1) y1 = y; }
    if (x1 < 0) return null;
    var w = x1 - x0 + 1, h = y1 - y0 + 1, s = 20 / Math.max(w, h), ox = (28 - w * s) / 2, oy = (28 - h * s) / 2, img = new Float32Array(784);
    for (y = y0; y <= y1; y++) for (x = x0; x <= x1; x++) {
      var v = d[(y * PAD + x) * 4] / 255; if (!v) continue;
      var tx = Math.floor(ox + (x - x0) * s), ty = Math.floor(oy + (y - y0) * s);
      if (tx >= 0 && tx < 28 && ty >= 0 && ty < 28) img[ty * 28 + tx] += v * s * s;
    }
    var m = 0, cx = 0, cy = 0, mx = 0, r, c;
    for (r = 0; r < 28; r++) for (c = 0; c < 28; c++) { var u = img[r * 28 + c]; m += u; cx += u * c; cy += u * r; if (u > mx) mx = u; }
    var dx = Math.round(13.5 - cx / m), dy = Math.round(13.5 - cy / m), out = new Float32Array(784);
    for (r = 0; r < 28; r++) for (c = 0; c < 28; c++) {
      var sr = r - dy, sc = c - dx;
      if (sr >= 0 && sr < 28 && sc >= 0 && sc < 28) out[r * 28 + c] = Math.min(1, img[sr * 28 + sc] / mx);
    }
    return out;
  }
  function makePad(parent, onChange) {
    var wrap = el("div", { "class": "ae-padwrap" }, parent);
    var cv = el("canvas", { width: String(PAD), height: String(PAD), "class": "ae-pad", "aria-label": "Drawing pad: draw a digit with the mouse or a finger" }, wrap);
    var ctx = cv.getContext("2d"), drawing = false, last = null;
    function clear() { ctx.fillStyle = "#000"; ctx.fillRect(0, 0, PAD, PAD); }
    clear();
    function pos(e) { var b = cv.getBoundingClientRect(); return { x: (e.clientX - b.left) * PAD / b.width, y: (e.clientY - b.top) * PAD / b.height }; }
    cv.addEventListener("pointerdown", function (e) { drawing = true; last = pos(e); cv.setPointerCapture(e.pointerId); move(e); e.preventDefault(); });
    function move(e) {
      if (!drawing) return;
      var p = pos(e);
      ctx.strokeStyle = "#fff"; ctx.lineWidth = PEN; ctx.lineCap = "round"; ctx.lineJoin = "round";
      ctx.beginPath(); ctx.moveTo(last.x, last.y); ctx.lineTo(p.x + 0.01, p.y); ctx.stroke(); last = p;
    }
    cv.addEventListener("pointermove", move);
    function up() { if (drawing) { drawing = false; onChange(preprocess(cv)); } }
    cv.addEventListener("pointerup", up); cv.addEventListener("pointercancel", up); cv.addEventListener("pointerleave", up);
    return { cv: cv, clear: function () { clear(); onChange(null); } };
  }

  function AutoencDemo() {
    var app = document.getElementById("app"), h = {};
    location.hash.slice(1).split("&").forEach(function (kv) { var p = kv.split("="); if (p[0]) h[p[0]] = decodeURIComponent(p[1] || ""); });
    var status = el("div", { "class": "s2d-stats" }, app, "Loading the trained autoencoders (about 7 MB)…");
    Promise.all([fetch(BASE + "autoenc.json").then(function (r) { return r.json(); }), bin(BASE + "ae2.bin", Float32Array), bin(BASE + "ae32.bin", Float32Array),
      bin(BASE + "dae32.bin", Float32Array), bin(BASE + "mnist-test2000.bin", Uint8Array), bin(BASE + "mnist-test2000-labels.bin", Uint8Array)])
      .then(function (r) { status.remove(); start(r[0], r[1], r[2], r[3], r[4], r[5]); })
      .catch(function (e) { status.textContent = "Could not load the models: " + e.message; });

    function start(meta, w2, w32, wd32, testX, testY) {
      function load(spec, flat) {
        var nE = spec.encoder.length - 1, nD = spec.decoder.length - 1;
        var enc = M.loadMLP(spec.encoder, Array.apply(null, Array(nE)).map(function (_, i) { return i < nE - 1 ? "relu" : "none"; }), flat, 0);
        var dec = M.loadMLP(spec.decoder, Array.apply(null, Array(nD)).map(function (_, i) { return i < nD - 1 ? "relu" : "sigmoid"; }), flat, enc.end);
        return { enc: enc, dec: dec, spec: spec, code: function (x) { return M.output(enc, x); }, decode: function (z) { return M.output(dec, z); } };
      }
      var ae2 = load(meta.models.ae2, w2), ae32 = load(meta.models.ae32, w32), dae32 = load(meta.models.dae32, wd32);
      var NT = testY.length, tests = [];
      for (var i = 0; i < NT; i++) { var x = new Float32Array(784); for (var j = 0; j < 784; j++) x[j] = testX[i * 784 + j] / 255; tests.push(x); }
      var pts = tests.map(function (x) { return ae2.code(x); });
      // map range: 2nd to 98th percentile of the test codes, widened by 25% (a few outliers would squeeze the rest)
      var lo = [0, 0], hi = [0, 0];
      for (var d0 = 0; d0 < 2; d0++) {
        var v = pts.map(function (p) { return p[d0]; }).sort(function (a, b) { return a - b; });
        lo[d0] = v[Math.floor(0.02 * v.length)]; hi[d0] = v[Math.floor(0.98 * v.length)];
        var pad = 0.25 * (hi[d0] - lo[d0]); lo[d0] -= pad; hi[d0] += pad;
      }

      /* ================= 1. draw -> point -> reconstruction (E7.5) */
      var s1 = el("div", { "class": "ae-sec" }, app);
      el("h2", {}, s1, "1. Draw a digit: the encoder turns it into a point, the decoder draws it back");
      var row1 = el("div", { "class": "ae-row" }, s1);
      var left = el("div", {}, row1);
      var padObj = makePad(left, onDraw);
      var pr = el("div", { "class": "s2d-row", style: "margin-top:6px" }, left);
      el("button", { type: "button" }, pr, "Clear").onclick = function () { padObj.clear(); };
      var bRand = el("button", { type: "button" }, pr, "Random test digit");
      var mid = el("div", { "class": "ae-col" }, row1);
      var fIn = digitCanvas(mid, "what the encoder sees (28 × 28)");
      var fOut2 = digitCanvas(mid, "decoded from the 2 numbers");
      var fOut32 = digitCanvas(mid, "decoded from 32 numbers (second autoencoder)");
      var mapBox = el("div", { "class": "ae-mapbox" }, row1);
      var map = el("canvas", { width: "440", height: "440", "class": "ae-map", "aria-label": "Latent space: every dot is a test digit; click or drag to decode any point" }, mapBox);
      var legend = el("div", { "class": "s2d-hint" }, mapBox);
      legend.innerHTML = COLORS.map(function (c, k) { return "<span class=\"ae-key\" style=\"background:" + c + "\"></span>" + k; }).join(" ") +
        "<br>Each dot is one of 2,000 test digits, placed at its 2 code numbers. Your digit is the black star. <b>Click or drag anywhere</b> on the map: the decoder draws what that point means.";
      var gen = digitCanvas(mapBox, "decoder output at the point you pick", "ae-big");
      var info1 = el("div", { "class": "s2d-stats" }, s1, "Draw a digit in the black box (or press Random test digit).");

      var cur = null, star = null, pick = null;
      function toMap(z) { return [(z[0] - lo[0]) / (hi[0] - lo[0]) * map.width, (1 - (z[1] - lo[1]) / (hi[1] - lo[1])) * map.height]; }
      function fromMap(px, py) { return Float32Array.from([lo[0] + px / map.width * (hi[0] - lo[0]), lo[1] + (1 - py / map.height) * (hi[1] - lo[1])]); }
      function drawMap() {
        var ctx = map.getContext("2d");
        ctx.fillStyle = "#fff"; ctx.fillRect(0, 0, map.width, map.height);
        pts.forEach(function (p, k) { var q = toMap(p); ctx.fillStyle = COLORS[testY[k]]; ctx.globalAlpha = 0.55; ctx.fillRect(q[0] - 1.5, q[1] - 1.5, 3, 3); });
        ctx.globalAlpha = 1;
        if (pick) { var q2 = toMap(pick); ctx.strokeStyle = "#1f2933"; ctx.lineWidth = 2; ctx.beginPath(); ctx.arc(q2[0], q2[1], 7, 0, 2 * Math.PI); ctx.stroke(); }
        if (star) { var q = toMap(star); drawStar(ctx, q[0], q[1]); }
        ctx.lineWidth = 1;
      }
      function drawStar(ctx, x, y) {
        ctx.fillStyle = "#000"; ctx.strokeStyle = "#fff"; ctx.beginPath();
        for (var k = 0; k < 10; k++) { var r = k % 2 ? 5 : 12, a = -Math.PI / 2 + k * Math.PI / 5; ctx.lineTo(x + r * Math.cos(a), y + r * Math.sin(a)); }
        ctx.closePath(); ctx.fill(); ctx.stroke();
      }
      function setInput(x, label) {
        cur = x;
        if (!x) { star = null; [fIn, fOut2, fOut32].forEach(function (f) { f.cv.getContext("2d").clearRect(0, 0, 28, 28); }); info1.textContent = "Draw a digit in the black box (or press Random test digit)."; drawMap(); updateNoise(); return; }
        var z = ae2.code(x), r2 = ae2.decode(z), r32 = ae32.decode(ae32.code(x));
        star = z; paint(fIn.cv, x); paint(fOut2.cv, r2); paint(fOut32.cv, r32);
        // nearest test digits in the 2-D code space
        var near = pts.map(function (p, k) { return { k: k, d: (p[0] - z[0]) * (p[0] - z[0]) + (p[1] - z[1]) * (p[1] - z[1]) }; }).sort(function (a, b) { return a.d - b.d; }).slice(0, 15);
        var votes = [0, 0, 0, 0, 0, 0, 0, 0, 0, 0]; near.forEach(function (n) { votes[testY[n.k]]++; });
        var best = votes.indexOf(Math.max.apply(null, votes));
        info1.innerHTML = (label ? label + " " : "") + "Code (2 numbers): <b>(" + z[0].toFixed(2) + ", " + z[1].toFixed(2) + ")</b>. Its 15 nearest test digits on the map: <b>" + votes[best] + "</b> are " + best +
          ". Reconstruction error (binary cross-entropy, lower is better): 2 numbers <b>" + bce(r2, x).toFixed(3) + "</b>, 32 numbers <b>" + bce(r32, x).toFixed(3) + "</b>." +
          " With only 2 numbers the decoder can keep the kind of digit but not every detail of your handwriting.";
        drawMap(); updateNoise();
      }
      function onDraw(x) { setInput(x, x ? "Your digit." : ""); }
      bRand.onclick = function () { var k = Math.floor(Math.random() * NT); setInput(tests[k], "Test digit #" + k + " (label " + testY[k] + ")."); };
      function pickAt(e) {
        var b = map.getBoundingClientRect(), px = (e.clientX - b.left) * map.width / b.width, py = (e.clientY - b.top) * map.height / b.height;
        pick = fromMap(px, py); paint(gen.cv, ae2.decode(pick));
        gen.cap.textContent = "decoder output at (" + pick[0].toFixed(2) + ", " + pick[1].toFixed(2) + ")";
        drawMap();
      }
      var dragging = false;
      map.addEventListener("pointerdown", function (e) { dragging = true; map.setPointerCapture(e.pointerId); pickAt(e); e.preventDefault(); });
      map.addEventListener("pointermove", function (e) { if (dragging) pickAt(e); });
      ["pointerup", "pointercancel"].forEach(function (ev) { map.addEventListener(ev, function () { dragging = false; }); });

      /* ================= 2. interpolation */
      var s2 = el("div", { "class": "ae-sec" }, app);
      el("h2", {}, s2, "2. Walk from one digit to another");
      el("p", { "class": "s2d-hint" }, s2, "Pick two digits. The strips decode points on the straight line between their codes, and, for comparison, simply blend the two pictures pixel by pixel.");
      var ir = el("div", { "class": "s2d-row" }, s2);
      var bA = el("button", { type: "button" }, ir, "Use current digit as A"), bB = el("button", { type: "button" }, ir, "Use current digit as B");
      var bAB = el("button", { type: "button" }, ir, "Random A and B");
      var strips = el("div", {}, s2);
      var A = null, B = null;
      function strip(label, imgs) {
        var row = el("div", { "class": "ae-strip" }, strips);
        el("div", { "class": "ae-striplab" }, row, label);
        imgs.forEach(function (im) { var cv = el("canvas", { width: "28", height: "28", "class": "ae-sm" }, row); paint(cv, im); });
      }
      function interp() {
        strips.innerHTML = "";
        if (!A || !B) { el("div", { "class": "s2d-hint" }, strips, "Choose A and B first."); return; }
        var n = 9, ts = []; for (var k = 0; k < n; k++) ts.push(k / (n - 1));
        [["2-number code", ae2], ["32-number code", ae32]].forEach(function (m) {
          var za = m[1].code(A), zb = m[1].code(B);
          strip(m[0], ts.map(function (t) { var z = new Float32Array(za.length); for (var i = 0; i < z.length; i++) z[i] = (1 - t) * za[i] + t * zb[i]; return m[1].decode(z); }));
        });
        strip("pixel blend", ts.map(function (t) { var z = new Float32Array(784); for (var i = 0; i < 784; i++) z[i] = (1 - t) * A[i] + t * B[i]; return z; }));
      }
      bA.onclick = function () { if (cur) { A = cur; interp(); } };
      bB.onclick = function () { if (cur) { B = cur; interp(); } };
      bAB.onclick = function () { A = tests[Math.floor(Math.random() * NT)]; B = tests[Math.floor(Math.random() * NT)]; interp(); };

      /* ================= 3. noise and eraser (E7.5) */
      var s3 = el("div", { "class": "ae-sec" }, app);
      el("h2", {}, s3, "3. Damage the digit: plain autoencoder vs denoising autoencoder");
      el("p", { "class": "s2d-hint" }, s3, "Both networks have the same shape (784 → 256 → 32 → 256 → 784). The plain one was trained to copy clean digits; the denoising one was trained to turn noisy and partly erased digits back into the clean ones. Add noise, then drag on the damaged image to rub parts out.");
      var nr = el("div", { "class": "s2d-row s2d-ctrl" }, s3);
      el("label", { "class": "s2d-label", "for": "ae-noise" }, nr, "Noise");
      var noise = el("input", { type: "range", id: "ae-noise", min: "0", max: "0.8", step: "0.05", value: h.noise || "0.4" }, nr);
      var nVal = el("span", { "class": "s2d-val" }, nr);
      var nb = el("div", { "class": "s2d-row" }, s3);
      var bNew = el("button", { type: "button" }, nb, "New noise"), bSq = el("button", { type: "button" }, nb, "Erase a random square"), bUn = el("button", { type: "button" }, nb, "Undo erasing");
      var nrow = el("div", { "class": "ae-row" }, s3);
      var fClean = digitCanvas(nrow, "clean input"), fNoisy = digitCanvas(nrow, "damaged input (drag to erase)", "ae-erase"), fAE = digitCanvas(nrow, "plain autoencoder"), fDAE = digitCanvas(nrow, "denoising autoencoder");
      var info3 = el("div", { "class": "s2d-stats" }, s3);
      var noiseSeed = 1, erased = new Uint8Array(784);
      function gauss(r) { var u = 1 - r(), v = r(); return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v); }
      function updateNoise() {
        nVal.textContent = (+noise.value).toFixed(2);
        var x = cur;
        if (!x) { info3.textContent = "Draw a digit in part 1 or press Random test digit there."; [fClean, fNoisy, fAE, fDAE].forEach(function (f) { f.cv.getContext("2d").clearRect(0, 0, 28, 28); }); return; }
        var r = M.rng(noiseSeed), s = +noise.value, xn = new Float32Array(784);
        for (var i = 0; i < 784; i++) xn[i] = erased[i] ? 0 : Math.max(0, Math.min(1, x[i] + s * gauss(r)));
        var ya = ae32.decode(ae32.code(xn)), yd = dae32.decode(dae32.code(xn));
        paint(fClean.cv, x); paint(fNoisy.cv, xn); paint(fAE.cv, ya); paint(fDAE.cv, yd);
        info3.innerHTML = "Difference from the clean digit (binary cross-entropy, lower is better): damaged input <b>" + bce(xn, x).toFixed(3) + "</b>, plain autoencoder <b>" + bce(ya, x).toFixed(3) +
          "</b>, denoising autoencoder <b>" + bce(yd, x).toFixed(3) + "</b>.";
      }
      noise.oninput = updateNoise;
      bNew.onclick = function () { noiseSeed++; updateNoise(); };
      bSq.onclick = function () { var sz = 6 + Math.floor(Math.random() * 7), r0 = Math.floor(Math.random() * (28 - sz)), c0 = Math.floor(Math.random() * (28 - sz)); for (var r = r0; r < r0 + sz; r++) for (var c = c0; c < c0 + sz; c++) erased[r * 28 + c] = 1; updateNoise(); };
      bUn.onclick = function () { erased.fill(0); updateNoise(); };
      var rubbing = false;
      function rub(e) {
        var b = fNoisy.cv.getBoundingClientRect(), c = Math.floor((e.clientX - b.left) / b.width * 28), r = Math.floor((e.clientY - b.top) / b.height * 28);
        for (var dr = -1; dr <= 1; dr++) for (var dc = -1; dc <= 1; dc++) { var rr = r + dr, cc = c + dc; if (rr >= 0 && rr < 28 && cc >= 0 && cc < 28) erased[rr * 28 + cc] = 1; }
        updateNoise();
      }
      fNoisy.cv.addEventListener("pointerdown", function (e) { rubbing = true; fNoisy.cv.setPointerCapture(e.pointerId); rub(e); e.preventDefault(); });
      fNoisy.cv.addEventListener("pointermove", function (e) { if (rubbing) rub(e); });
      ["pointerup", "pointercancel"].forEach(function (ev) { fNoisy.cv.addEventListener(ev, function () { rubbing = false; }); });

      /* ================= 4. train a small autoencoder here */
      var s4 = el("div", { "class": "ae-sec" }, app);
      el("h2", {}, s4, "4. Train a small autoencoder yourself");
      el("p", { "class": "s2d-hint" }, s4, "A smaller network (784 → 128 → 16 → 128 → 784) starts from random weights and learns on 6,000 training digits, right here in your browser. Watch the reconstructions of eight test digits sharpen. Tick the box to train it as a denoising autoencoder instead.");
      var tr = el("div", { "class": "s2d-row" }, s4);
      var bT = el("button", { type: "button", "class": "ae-main" }, tr, "Start training"), bTR = el("button", { type: "button" }, tr, "New random network");
      var dl = el("label", {}, tr); var dBox = el("input", { type: "checkbox" }, dl); dl.appendChild(document.createTextNode(" denoising (noise 0.4 on the input)"));
      var tInfo = el("div", { "class": "s2d-stats" }, s4, "");
      var tGrid = el("div", { "class": "ae-grid" }, s4);
      var tLoss = el("canvas", { width: "560", height: "160", "class": "s2d-canvas", style: "aspect-ratio:auto;max-width:560px;cursor:default;margin-top:8px", "aria-label": "Training loss" }, s4);
      var trainX = null, live = null, running = false, show8 = [3, 2, 1, 18, 4, 8, 11, 0].map(function (k) { return k % NT; }), cells = [];
      show8.forEach(function (k) { var c = el("div", { "class": "ae-pair" }, tGrid); var a = el("canvas", { width: "28", height: "28", "class": "ae-sm" }, c), b = el("canvas", { width: "28", height: "28", "class": "ae-sm" }, c); paint(a, tests[k]); cells.push(b); });
      function newLive() {
        running = false; bT.textContent = "Start training";
        live = { enc: M.makeMLP([784, 128, 16], ["relu", "none"], 3), dec: M.makeMLP([16, 128, 784], ["relu", "sigmoid"], 4), seen: 0, hist: [], r: M.rng(5), ms: 0 };
        live.opt = new M.Adam([live.enc, live.dec], 0.002);
        renderLive();
      }
      function renderLive() {
        show8.forEach(function (k, i) { paint(cells[i], M.output(live.dec, M.output(live.enc, tests[k]))); });
        var tl = 0; for (var i = 0; i < 200; i++) { var x = tests[i]; tl += bce(M.output(live.dec, M.output(live.enc, x)), x); }
        tInfo.innerHTML = "Training images seen: <b>" + live.seen.toLocaleString() + "</b> (" + (live.seen / 6000).toFixed(1) + " passes over the 6,000 digits, " + (live.ms / 1000).toFixed(0) + " s). Test reconstruction error (first 200 test digits): <b>" + (tl / 200).toFixed(3) +
          "</b>. For comparison, the 32-number autoencoder trained in PyTorch on all 60,000 digits for " + ae32.spec.epochs + " epochs reaches " + ae32.spec.test_bce_clean_input.toFixed(3) + ". Top row of each pair: the test digit; below: the reconstruction.";
        var ctx = tLoss.getContext("2d"), W = tLoss.width, H = tLoss.height, Hs = live.hist, mx = 0.75, n = Math.max(Hs.length, 50);
        ctx.clearRect(0, 0, W, H); ctx.font = "11px system-ui, sans-serif"; ctx.fillStyle = "#52606d";
        ctx.fillText("training loss (BCE) per batch of 32", 46, 12);
        ctx.strokeStyle = "#e4e7eb"; [0, 0.25, 0.5, 0.75].forEach(function (v) { var y = 16 + (H - 24) * (1 - v / mx); ctx.beginPath(); ctx.moveTo(40, y); ctx.lineTo(W - 4, y); ctx.stroke(); ctx.fillText(v.toFixed(2), 4, y + 4); });
        ctx.strokeStyle = "#1f6fb2"; ctx.beginPath();
        Hs.forEach(function (v, k) { var x = 40 + (W - 44) * k / n, y = 16 + (H - 24) * (1 - Math.min(v, mx) / mx); if (k) ctx.lineTo(x, y); else ctx.moveTo(x, y); });
        ctx.stroke();
      }
      function liveTick() {
        if (!running) return;
        var t0 = performance.now();
        while (performance.now() - t0 < 120) {
          var inputs = [], targets = [], gn = M.rng(live.seen + 17);
          for (var b = 0; b < 32; b++) {
            var k = Math.floor(live.r() * 6000), x = new Float32Array(784);
            for (var j = 0; j < 784; j++) x[j] = trainX[k * 784 + j] / 255;
            targets.push(x);
            if (dBox.checked) { var xn = new Float32Array(784); for (j = 0; j < 784; j++) xn[j] = Math.max(0, Math.min(1, x[j] + 0.4 * gauss(gn))); inputs.push(xn); } else inputs.push(x);
          }
          var ge = M.zeroGrads(live.enc), gd = M.zeroGrads(live.dec);
          live.hist.push(M.aeLossGrad(live.enc, live.dec, inputs, targets, ge, gd));
          live.opt.step([live.enc, live.dec], [ge, gd]);
          live.seen += 32;
        }
        live.ms += performance.now() - t0;
        renderLive();
        setTimeout(liveTick, 0);
      }
      bT.onclick = function () {
        if (!trainX) { bT.textContent = "Loading 6,000 digits…"; bin(BASE + "mnist-train6000.bin", Uint8Array).then(function (a) { trainX = a; running = true; bT.textContent = "Pause training"; liveTick(); }); return; }
        running = !running; bT.textContent = running ? "Pause training" : "Continue training"; if (running) liveTick();
      };
      bTR.onclick = newLive;
      newLive();

      if (h.test != null) { var k = +h.test % NT; setInput(tests[k], "Test digit #" + k + " (label " + testY[k] + ")."); }
      else setInput(null);
      root.aeDemo = { ae2: ae2, ae32: ae32, dae32: dae32, tests: tests, testY: testY, preprocess: preprocess, setInput: setInput, get live() { return live; } };
    }
  }
  root.AutoencDemo = AutoencDemo;
})(typeof window !== "undefined" ? window : this);
