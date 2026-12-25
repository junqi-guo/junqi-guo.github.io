/* Input panel for the studio's TensorSpace 3D pages: photos (ImageNet models) or a digit draw-pad (LeNet).
 * Self-written for the Hands-on AI & STEM Teaching Studio. Licence: MIT.
 * The 3D network itself is TensorSpace (Apache-2.0); this file only makes the input and shows the top classes.
 * Settings come from window.TSP_PAGE = { kind: "photo" | "digit", size, prep: "caffe" | "tf", softmax, classes, ... }.
 *
 * Photo pre-processing (checked in Node against the converted models, see demo-builds/.tspace/prep_check.mjs):
 *   centre square crop -> size x size (canvas, high-quality smoothing) -> RGB 0-255, then
 *   "caffe" (Keras ResNet50): BGR order, minus the ImageNet means 103.939, 116.779, 123.68
 *   "tf"    (Keras MobileNet, InceptionV3): x / 127.5 - 1
 * Digit pre-processing: the studio's verified MNIST pad (as E5.7 / E7.5): crop, area-average to 20 px, centre of mass at the centre.
 */
(function () {
  "use strict";
  var C = window.TSP_PAGE, model = window.tspModel;
  function el(tag, attrs, parent, text) {
    var e = document.createElement(tag);
    for (var k in attrs || {}) e.setAttribute(k, attrs[k]);
    if (text != null) e.textContent = text;
    if (parent) parent.appendChild(e);
    return e;
  }
  var panel = document.getElementById("panel"), status = document.getElementById("tsp-status");
  var out = null;

  function showTop(probs) {
    var p = Array.prototype.slice.call(probs);
    if (C.softmax) { var m = Math.max.apply(null, p), s = 0; p = p.map(function (v) { v = Math.exp(v - m); s += v; return v; }); p = p.map(function (v) { return v / s; }); }
    var idx = p.map(function (v, i) { return i; }).sort(function (a, b) { return p[b] - p[a]; }).slice(0, C.kind === "digit" ? 10 : 5);
    if (C.kind === "digit") idx.sort(function (a, b) { return a - b; });
    var best = idx.reduce(function (b, i) { return p[i] > p[b] ? i : b; }, idx[0]);
    out.innerHTML = "";
    el("div", { "class": "tsp-outhead" }, out, C.kind === "digit" ? "Probabilities" : "Top 5 classes (of 1,000)");
    idx.forEach(function (i) {
      var r = el("div", { "class": "tsp-bar" + (i === best ? " top" : "") }, out);
      el("span", { "class": "lab" }, r, C.classes[i]);
      var tr = el("span", { "class": "tr" }, r); el("span", { style: "width:" + (100 * p[i]).toFixed(1) + "%" }, tr);
      el("span", { "class": "v" }, r, (100 * p[i]).toFixed(1) + "%");
    });
  }

  /* ---------------- photos ---------------- */
  var MEAN = [103.939, 116.779, 123.68];
  function photoInput(img) {
    var S = C.size, cv = document.getElementById("tsp-seen"), ctx = cv.getContext("2d");
    var w = img.naturalWidth || img.width, h = img.naturalHeight || img.height, s = Math.min(w, h);
    ctx.imageSmoothingEnabled = true; ctx.imageSmoothingQuality = "high";
    ctx.drawImage(img, (w - s) / 2, (h - s) / 2, s, s, 0, 0, S, S);
    var d = ctx.getImageData(0, 0, S, S).data, x = new Array(S * S * 3);
    for (var i = 0; i < S * S; i++) {
      var r = d[4 * i], g = d[4 * i + 1], b = d[4 * i + 2];
      if (C.prep === "caffe") { x[3 * i] = b - MEAN[0]; x[3 * i + 1] = g - MEAN[1]; x[3 * i + 2] = r - MEAN[2]; }
      else { x[3 * i] = r / 127.5 - 1; x[3 * i + 1] = g / 127.5 - 1; x[3 * i + 2] = b / 127.5 - 1; }
    }
    return x;
  }
  function runPhoto(img, label) {
    status.textContent = "Running " + C.name + " on " + label + "…";
    setTimeout(function () {
      var t0 = performance.now();
      var x = photoInput(img);
      model.predict(C.wrap ? [x] : x, function (res) {   // TensorSpace's functional Model takes a list of inputs
        showTop(res);
        status.textContent = label + ": " + ((performance.now() - t0) / 1000).toFixed(1) + " s for the prediction and all layer pictures. Click a layer in the 3D view to open it.";
      });
    }, 30);
  }
  function buildPhoto() {
    var row = el("div", { "class": "tsp-row" }, panel);
    var left = el("div", { "class": "tsp-col" }, row);
    el("div", { "class": "tsp-outhead" }, left, "Choose a photo");
    var ex = el("div", { "class": "tsp-ex" }, left);
    C.examples.forEach(function (e) {
      var b = el("button", { type: "button", "class": "tsp-thumb", title: e.label }, ex);
      var im = el("img", { src: e.src, alt: e.label }, b);
      b.onclick = function () { runPhoto(im, e.label); };
    });
    var up = el("label", { "class": "tsp-upload" }, left, "Use your own photo (or the camera on a phone)");
    var fi = el("input", { type: "file", accept: "image/*" }, up);
    fi.onchange = function () {
      if (!fi.files[0]) return;
      var im = new Image();
      im.onload = function () { runPhoto(im, "your photo"); URL.revokeObjectURL(im.src); };
      im.src = URL.createObjectURL(fi.files[0]);
    };
    el("div", { "class": "tsp-hint" }, left, "Your photo stays on your device. The network sees the centre square, shrunk to " + C.size + " × " + C.size + " pixels:");
    el("canvas", { id: "tsp-seen", width: String(C.size), height: String(C.size), "class": "tsp-seen" }, left);
    out = el("div", { "class": "tsp-col tsp-out" }, row);
    var first = C.examples[0];
    var im0 = ex.querySelector("img");
    if (im0.complete) runPhoto(im0, first.label); else im0.onload = function () { runPhoto(im0, first.label); };
  }

  /* ---------------- digit pad (LeNet) ---------------- */
  var PAD = 280, PEN = 22;
  function preprocess(cv) {
    var d = cv.getContext("2d").getImageData(0, 0, PAD, PAD).data, x0 = PAD, x1 = -1, y0 = PAD, y1 = -1, x, y;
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
    var dx = Math.round(13.5 - cx / m), dy = Math.round(13.5 - cy / m), o = new Float32Array(784);
    for (r = 0; r < 28; r++) for (c = 0; c < 28; c++) {
      var sr = r - dy, sc = c - dx;
      if (sr >= 0 && sr < 28 && sc >= 0 && sc < 28) o[r * 28 + c] = Math.min(1, img[sr * 28 + sc] / mx);
    }
    return o;
  }
  function paint(img) {
    var cv = document.getElementById("tsp-seen"), ctx = cv.getContext("2d"), id = ctx.createImageData(28, 28);
    for (var i = 0; i < 784; i++) { var v = Math.round(255 * img[i]); id.data[4 * i] = id.data[4 * i + 1] = id.data[4 * i + 2] = v; id.data[4 * i + 3] = 255; }
    ctx.putImageData(id, 0, 0);
  }
  function runDigit(img, label) {
    paint(img);
    model.predict(Array.prototype.slice.call(img), function (res) { showTop(res); });
    status.textContent = label + " Watch the layers light up; click a layer in the 3D view to open it.";
  }
  function buildDigit() {
    var row = el("div", { "class": "tsp-row" }, panel);
    var left = el("div", { "class": "tsp-col" }, row);
    var pad = el("canvas", { width: String(PAD), height: String(PAD), "class": "tsp-pad", "aria-label": "Drawing pad: draw a digit" }, left);
    var ctx = pad.getContext("2d"), drawing = false, last = null;
    function clear() { ctx.fillStyle = "#000"; ctx.fillRect(0, 0, PAD, PAD); }
    clear();
    function pos(e) { var b = pad.getBoundingClientRect(); return { x: (e.clientX - b.left) * PAD / b.width, y: (e.clientY - b.top) * PAD / b.height }; }
    function move(e) {
      if (!drawing) return;
      var p = pos(e);
      ctx.strokeStyle = "#fff"; ctx.lineWidth = PEN; ctx.lineCap = "round"; ctx.lineJoin = "round";
      ctx.beginPath(); ctx.moveTo(last.x, last.y); ctx.lineTo(p.x + 0.01, p.y); ctx.stroke(); last = p;
    }
    pad.addEventListener("pointerdown", function (e) { drawing = true; last = pos(e); pad.setPointerCapture(e.pointerId); move(e); e.preventDefault(); });
    pad.addEventListener("pointermove", move);
    function up() { if (drawing) { drawing = false; var x = preprocess(pad); if (x) runDigit(x, "Your digit."); } }
    ["pointerup", "pointercancel", "pointerleave"].forEach(function (ev) { pad.addEventListener(ev, up); });
    var br = el("div", { "class": "tsp-btns" }, left);
    el("button", { type: "button" }, br, "Clear").onclick = function () { clear(); model.clear(); out.innerHTML = ""; status.textContent = "Draw a digit (0–9) in the black box."; };
    var bR = el("button", { type: "button" }, br, "Random test digit");
    var seenBox = el("div", { "class": "tsp-col" }, row);
    el("div", { "class": "tsp-hint" }, seenBox, "What the network sees (28 × 28):");
    el("canvas", { id: "tsp-seen", width: "28", height: "28", "class": "tsp-seen tsp-pix" }, seenBox);
    out = el("div", { "class": "tsp-col tsp-out" }, row);
    var tests = null;
    bR.onclick = function () {
      (tests ? Promise.resolve(tests) : Promise.all([fetch(C.testImages), fetch(C.testLabels)].map(function (p) { return p.then(function (r) { return r.arrayBuffer(); }); }))
        .then(function (b) { tests = { x: new Uint8Array(b[0]), y: new Uint8Array(b[1]) }; return tests; }))
        .then(function (t) {
          var k = Math.floor(Math.random() * t.y.length), img = new Float32Array(784);
          for (var i = 0; i < 784; i++) img[i] = t.x[k * 784 + i] / 255;
          runDigit(img, "MNIST test digit #" + k + " (label " + t.y[k] + ").");
        });
    };
    status.textContent = "Draw a digit (0–9) in the black box, or press Random test digit.";
  }

  model.init(function () {
    if (C.kind === "digit") buildDigit(); else buildPhoto();
  });
  window.TSPStudio = { showTop: showTop };   // for the studio's tests
})();
