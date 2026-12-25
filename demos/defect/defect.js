/* "Find the defect after seeing only good parts": PatchCore with MobileNet v1 in the browser.
 * Hands-on AI & STEM Teaching Studio, MIT licence. The maths is in defect-core.js (checked in Node against the studio's PyTorch version).
 */
(function () {
  "use strict";
  var MODEL_URL = "/lab01-assets-1/tensorspace/mobilenetv1/model/model.json";
  var SAMPLES = "/lab01-assets-2/defect/samples/";
  var CAL = 10;                       // the last 10 good training photos of a sample set only set the threshold
  var C = DefectCore, S = C.S, G = C.G, P = G * G, DIM = 768;
  var TURBO = [[48, 18, 59], [70, 133, 250], [26, 228, 182], [164, 252, 60], [250, 186, 57], [228, 69, 10], [122, 4, 3]];
  var $ = function (id) { return document.getElementById(id); };
  var feat = null, meta = null, busy = false;

  function turbo(v) {
    var x = Math.max(0, Math.min(1, v)) * 6, i = Math.min(5, Math.floor(x)), f = x - i, a = TURBO[i], b = TURBO[i + 1];
    return [a[0] + (b[0] - a[0]) * f, a[1] + (b[1] - a[1]) * f, a[2] + (b[2] - a[2]) * f];
  }
  function fmt(v) { return v.toFixed(2); }
  function sleep0() { return new Promise(function (r) { setTimeout(r, 0); }); }

  // ---------------------------------------------------------------- images
  function canvas224(src, sw, sh) {   // centre square of src, scaled to 224 x 224
    var cv = document.createElement("canvas"); cv.width = cv.height = S;
    var ctx = cv.getContext("2d"), s = Math.min(sw, sh);
    ctx.imageSmoothingEnabled = true; ctx.imageSmoothingQuality = "high";
    ctx.drawImage(src, (sw - s) / 2, (sh - s) / 2, s, s, 0, 0, S, S);
    return cv;
  }
  function loadImg(url) {
    return new Promise(function (res, rej) {
      var im = new Image(); im.onload = function () { res(im); }; im.onerror = function () { rej(new Error("cannot load " + url)); }; im.src = url;
    });
  }
  function fromFile(file) {
    var url = URL.createObjectURL(file);
    return loadImg(url).then(function (im) { var cv = canvas224(im, im.naturalWidth, im.naturalHeight); URL.revokeObjectURL(url); return cv; });
  }

  // features of one 224 x 224 canvas: Float32Array 784 x 768
  function features(cv) {
    var px = cv.getContext("2d").getImageData(0, 0, S, S).data, x = new Float32Array(S * S * 3);
    for (var i = 0, j = 0; i < px.length; i += 4) { x[j++] = px[i]; x[j++] = px[i + 1]; x[j++] = px[i + 2]; }
    var t = tf.tensor4d(x, [1, S, S, 3]), f = C.patchFeatures(tf, feat, t), out = f.dataSync().slice();
    t.dispose(); f.dispose();
    return out;
  }

  // a memory bank from the features of several photos; keeps, for each row, which photo and which piece it came from
  async function learn(featList, frac, onStatus) {
    var n = featList.length, N = n * P, X = new Float32Array(N * DIM);
    featList.forEach(function (f, k) { X.set(f, k * P * DIM); });
    var rows;
    if (frac < 1) {
      onStatus("Choosing the coreset…");
      rows = await C.coreset(tf, X, N, DIM, Math.max(1, Math.floor(N * frac)), 1, function (p) { onStatus("Choosing the coreset… " + Math.round(100 * p) + "%"); });
    } else rows = Array.from({ length: N }, function (_, i) { return i; });
    return C.makeBank(tf, X, DIM, rows);
  }
  function freeBank(b) { if (b) { b.t.dispose(); b.norm.dispose(); } }

  // threshold from set-aside good photos: 3 standard deviations above their average score, or their highest score if that is higher
  function threshold(scores) {
    var n = scores.length, m = scores.reduce(function (a, b) { return a + b; }, 0) / n;
    var sd = Math.sqrt(scores.reduce(function (a, b) { return a + (b - m) * (b - m); }, 0) / n);
    return Math.max(m + 3 * sd, Math.max.apply(null, scores));
  }

  function check(bank, f) {           // one photo's features -> {dist, idx, score}
    var t = tf.tensor4d(f, [1, G, G, DIM]), nn = C.nearest(tf, t, bank);
    t.dispose();
    nn.score = C.maxOf(nn.dist, 0, P);
    return nn;
  }

  // draw a photo with its anomaly map (colour scale from 0.7 x to 1.5 x the threshold)
  function drawOverlay(ctx, cv, map, thr, size, alpha) {
    ctx.drawImage(cv, 0, 0, size, size);
    if (!map) return;
    var img = ctx.getImageData(0, 0, size, size), d = img.data, sc = S / size, lo = 0.7 * thr, hi = 1.5 * thr;
    for (var y = 0; y < size; y++) for (var x = 0; x < size; x++) {
      var v = (map[Math.floor(y * sc) * S + Math.floor(x * sc)] - lo) / (hi - lo);
      if (v <= 0) continue;
      var c = turbo(v), a = (alpha || 0.6) * Math.min(1, v * 1.4), o = (y * size + x) * 4;
      d[o] = d[o] * (1 - a) + c[0] * a; d[o + 1] = d[o + 1] * (1 - a) + c[1] * a; d[o + 2] = d[o + 2] * (1 - a) + c[2] * a;
    }
    ctx.putImageData(img, 0, 0);
  }

  // ---------------------------------------------------------------- 1 · sample parts
  var W = { set: null, train: [], test: [], masks: [], feats: {}, bank: null, res: [], thrCal: 1, thr: 1, sel: -1, n: 0, calScores: [] };

  async function loadSet(name) {
    if (W.set === name) return;
    var s = meta.sets[name];
    $("lstatus").textContent = "Loading the " + (name === "fabric" ? "fabric" : "washer") + " photos…";
    var tr = await Promise.all(s.train.map(function (f) { return loadImg(SAMPLES + name + "/" + f); }));
    var te = await Promise.all(s.test.map(function (t) { return loadImg(SAMPLES + name + "/" + t.file); }));
    var mk = await Promise.all(s.test.map(function (t) { return t.mask ? loadImg(SAMPLES + name + "/" + t.mask) : null; }));
    W.set = name; W.feats = {}; freeBank(W.bank); W.bank = null; W.res = []; W.sel = -1;
    W.train = tr.map(function (im) { return canvas224(im, im.naturalWidth, im.naturalHeight); });
    W.test = te.map(function (im, i) { return { cv: canvas224(im, im.naturalWidth, im.naturalHeight), label: s.test[i].label }; });
    W.masks = mk.map(function (im) {
      if (!im) return null;
      var cv = canvas224(im, im.naturalWidth, im.naturalHeight), d = cv.getContext("2d").getImageData(0, 0, S, S).data, m = new Uint8Array(S * S);
      for (var i = 0; i < m.length; i++) m[i] = d[i * 4] > 127 ? 1 : 0;
      return m;
    });
    gallery($("goodgal"), W.train.map(function (cv, i) { return { cv: cv, text: i >= W.train.length - CAL ? "threshold" : "good" }; }));
    gallery($("testgal"), W.test.map(function (t) { return { cv: t.cv, text: t.label.replace("_", " ") }; }), selectTest);
    $("lstatus").textContent = "Press \"Learn what good looks like\".";
  }

  function featOfTrain(i) { if (!W.feats["tr" + i]) W.feats["tr" + i] = features(W.train[i]); return W.feats["tr" + i]; }
  function featOfTest(i) { if (!W.feats["te" + i]) W.feats["te" + i] = features(W.test[i].cv); return W.feats["te" + i]; }

  async function learnSet() {
    if (busy) return; busy = true; $("learn").disabled = true;
    try {
      await loadSet($("set").value);
      var n = +$("ngood").value, frac = +$("frac").value, t0 = performance.now(), fl = [];
      for (var i = 0; i < n; i++) { $("lstatus").textContent = "Reading good photo " + (i + 1) + " of " + n + "…"; fl.push(featOfTrain(i)); await sleep0(); }
      freeBank(W.bank);
      W.bank = await learn(fl, frac, function (t) { $("lstatus").textContent = t; });
      W.n = n;
      var tLearn = (performance.now() - t0) / 1000;
      W.calScores = [];
      for (i = W.train.length - CAL; i < W.train.length; i++) { W.calScores.push(check(W.bank, featOfTrain(i)).score); await sleep0(); }
      W.thrCal = W.thr = threshold(W.calScores);
      W.res = [];
      for (i = 0; i < W.test.length; i++) {
        $("lstatus").textContent = "Checking test photo " + (i + 1) + " of " + W.test.length + "…";
        var r = check(W.bank, featOfTest(i)); r.map = C.anomalyMap(r.dist, 0); W.res.push(r); await sleep0();
      }
      [].forEach.call($("goodgal").children, function (el, k) { el.classList.toggle("sel", k < n); });
      $("lstatus").textContent = "Learned from " + n + " good photos: " + (n * P).toLocaleString() + " pieces, memory keeps " +
        W.bank.size.toLocaleString() + " (" + tLearn.toFixed(1) + " s). The 10 set-aside good photos scored " + W.calScores.map(fmt).join(", ") + "; threshold = their average + 3 standard deviations = " + fmt(W.thrCal) + ".";
      setThrSlider(); updateSummary(); selectTest(W.sel >= 0 ? W.sel : firstDefect());
    } catch (e) { $("lstatus").textContent = "Error: " + e.message; console.error(e); }
    busy = false; $("learn").disabled = false;
  }
  function firstDefect() { for (var i = 0; i < W.test.length; i++) if (W.test[i].label !== "good") return i; return 0; }

  function gallery(el, items, onClick) {
    el.innerHTML = "";
    items.forEach(function (it, i) {
      var d = document.createElement("div"); d.className = "t";
      var cv = document.createElement("canvas"); cv.width = cv.height = 64;
      cv.getContext("2d").drawImage(it.cv, 0, 0, 64, 64);
      var lab = document.createElement("div"); lab.className = "lab"; lab.textContent = it.text;
      d.appendChild(cv); d.appendChild(lab);
      if (onClick) d.addEventListener("click", function () { onClick(i); });
      if (it.remove) {
        var x = document.createElement("button"); x.type = "button"; x.className = "x"; x.textContent = "×"; x.title = "remove";
        x.addEventListener("click", function (e) { e.stopPropagation(); it.remove(); }); d.appendChild(x);
      }
      el.appendChild(d);
    });
  }

  function refreshTestGallery() {
    [].forEach.call($("testgal").children, function (el, i) {
      var r = W.res[i], t = W.test[i], lab = el.querySelector(".lab");
      if (!r) return;
      var flagged = r.score > W.thr;
      lab.textContent = t.label.replace("_", " ") + " " + fmt(r.score);
      lab.classList.toggle("flag", flagged);
      var cv = el.querySelector("canvas"); drawOverlay(cv.getContext("2d"), t.cv, r.map, W.thr, 64, 0.5);
      el.classList.toggle("sel", i === W.sel);
    });
  }

  function selectTest(i) {
    W.sel = i;
    var v = $("view"), ctx = v.getContext("2d"), t = W.test[i], r = W.res[i];
    drawOverlay(ctx, t.cv, r && $("showmap").checked ? r.map : null, W.thr, v.width);
    if ($("showgt").checked && W.masks[i]) {
      var m = W.masks[i], k = v.width / S; ctx.fillStyle = "#ffffff";
      for (var y = 1; y < S - 1; y++) for (var x = 1; x < S - 1; x++) {
        var o = y * S + x;
        if (m[o] && (!m[o - 1] || !m[o + 1] || !m[o - S] || !m[o + S])) ctx.fillRect(x * k - 1, y * k - 1, k + 1, k + 1);
      }
    }
    var truth = t.label === "good" ? "a good part" : "a defect: " + t.label.replace("_", " ");
    if (r) {
      var flagged = r.score > W.thr;
      $("verdict").textContent = flagged ? "Defect suspected" : "Looks good";
      $("verdict").className = "verdict " + (flagged ? "bad" : "ok");
      $("vinfo").innerHTML = "<b>score (largest distance)</b>" + fmt(r.score) + "<br><b>threshold</b>" + fmt(W.thr) +
        "<br><b>the truth</b>" + truth + (flagged === (t.label !== "good") ? " ✔" : " ✘ (" + (flagged ? "false alarm" : "missed") + ")");
    } else { $("verdict").textContent = ""; $("vinfo").textContent = "Truth: " + truth + ". Press \"Learn\" first."; }
    $("pinfo").textContent = ""; clearPatch();
    refreshTestGallery();
  }

  function clearPatch() { ["qpatch", "mpatch"].forEach(function (id) { var c = $(id); c.getContext("2d").clearRect(0, 0, c.width, c.height); }); }

  // the 48 x 48 pixels around piece (gx, gy) of a 224 x 224 canvas, drawn 2x
  function drawPiece(target, cv, gx, gy) {
    var ctx = target.getContext("2d"), cx = gx * 8 + 4, cy = gy * 8 + 4, h = 24;
    ctx.imageSmoothingEnabled = false;
    ctx.fillStyle = "#e4e7eb"; ctx.fillRect(0, 0, 96, 96);
    var sx = Math.max(0, cx - h), sy = Math.max(0, cy - h), ex = Math.min(S, cx + h), ey = Math.min(S, cy + h);
    ctx.drawImage(cv, sx, sy, ex - sx, ey - sy, (sx - cx + h) * 2, (sy - cy + h) * 2, (ex - sx) * 2, (ey - sy) * 2);
    ctx.strokeStyle = "#facc15"; ctx.lineWidth = 2; ctx.strokeRect(40, 40, 16, 16);
  }

  $("view").addEventListener("click", function (e) {
    var r = W.res[W.sel]; if (!r) return;
    var b = this.getBoundingClientRect(), x = (e.clientX - b.left) / b.width * S, y = (e.clientY - b.top) / b.height * S;
    var gx = Math.min(G - 1, Math.floor(x / 8)), gy = Math.min(G - 1, Math.floor(y / 8)), cell = gy * G + gx;
    var row = W.bank.rows[r.idx[cell]], photo = Math.floor(row / P), piece = row % P;
    drawPiece($("qpatch"), W.test[W.sel].cv, gx, gy);
    drawPiece($("mpatch"), W.train[photo], piece % G, Math.floor(piece / G));
    var d = r.dist[cell];
    $("pinfo").innerHTML = "<b>distance of this piece</b>" + fmt(d) + (d > W.thr ? " (above the threshold)" : "") +
      "<br><b>nearest piece comes from</b>good photo " + (photo + 1) + ", row " + (Math.floor(piece / G) + 1) + ", column " + (piece % G + 1);
  });
  $("showmap").addEventListener("change", function () { if (W.sel >= 0) selectTest(W.sel); });
  $("showgt").addEventListener("change", function () { if (W.sel >= 0) selectTest(W.sel); });

  // threshold slider and the score strip
  function thrMax() { return Math.max(W.thrCal * 2, Math.max.apply(null, W.res.map(function (r) { return r.score; })) * 1.05); }
  function setThrSlider() { $("thr").value = Math.round(1000 * W.thr / thrMax()); $("thrv").textContent = fmt(W.thr); }
  $("thr").addEventListener("input", function () {
    if (!W.res.length) return;
    W.thr = +this.value / 1000 * thrMax(); $("thrv").textContent = fmt(W.thr); updateSummary(); if (W.sel >= 0) selectTest(W.sel);
  });
  $("thrreset").addEventListener("click", function () { if (!W.res.length) return; W.thr = W.thrCal; setThrSlider(); updateSummary(); if (W.sel >= 0) selectTest(W.sel); });

  function updateSummary() {
    var good = [], bad = [], byKind = {};
    W.res.forEach(function (r, i) {
      var k = W.test[i].label; (k === "good" ? good : bad).push(r.score);
      if (k !== "good") { byKind[k] = byKind[k] || [0, 0]; byKind[k][1]++; if (r.score > W.thr) byKind[k][0]++; }
    });
    var found = bad.filter(function (s) { return s > W.thr; }).length, alarms = good.filter(function (s) { return s > W.thr; }).length;
    var auc = C.auroc(W.res.map(function (r) { return r.score; }), W.test.map(function (t) { return t.label !== "good" ? 1 : 0; }));
    // pixel AUROC over every 7th pixel of all test photos
    var pv = [], pl = [];
    W.res.forEach(function (r, i) { var m = W.masks[i]; for (var p = 0; p < S * S; p += 7) { pv.push(r.map[p]); pl.push(m ? m[p] : 0); } });
    var pauc = C.auroc(pv, pl);
    $("testsum").textContent = "(" + good.length + " good, " + bad.length + " with defects)";
    $("summary").innerHTML = "<b>defects found</b>" + found + " of " + bad.length + " (" +
      Object.keys(byKind).map(function (k) { return k.replace("_", " ") + " " + byKind[k][0] + "/" + byKind[k][1]; }).join(", ") + ")" +
      "<br><b>false alarms</b>" + alarms + " of " + good.length + " good parts" +
      "<br><b>image AUROC</b>" + auc.toFixed(3) + " &nbsp;(1 = every defective photo scores above every good one, whatever the threshold)" +
      "<br><b>pixel AUROC</b>" + pauc.toFixed(3) + " &nbsp;(how well the map separates defect pixels from the rest)";
    drawStrip(good, bad);
    refreshTestGallery();
  }

  function drawStrip(good, bad) {
    var cv = $("hist"), ctx = cv.getContext("2d"), w = cv.width, h = cv.height, mx = thrMax(), L = 20, R = w - 10;
    var X = function (v) { return L + (R - L) * v / mx; };
    ctx.clearRect(0, 0, w, h); ctx.font = "12px system-ui, sans-serif"; ctx.textBaseline = "middle";
    ctx.strokeStyle = "#cbd2d9"; ctx.beginPath(); ctx.moveTo(L, h - 24); ctx.lineTo(R, h - 24); ctx.stroke();
    for (var t = 0; t <= mx; t += mx > 8 ? 2 : 1) { ctx.fillStyle = "#7b8794"; ctx.fillText(t.toFixed(0), X(t) - 3, h - 12); }
    var row = function (vals, y, col, lab) {
      ctx.fillStyle = "#1f2933"; ctx.fillText(lab, L, y - 22);
      vals.forEach(function (v, i) { ctx.fillStyle = col; ctx.beginPath(); ctx.arc(X(v), y + ((i % 3) - 1) * 6, 4, 0, 7); ctx.fill(); });
    };
    row(good, 50, "rgba(21,128,61,.75)", "good test parts");
    row(bad, 110, "rgba(220,38,38,.75)", "parts with defects");
    ctx.strokeStyle = "#1d4ed8"; ctx.lineWidth = 2; ctx.beginPath(); ctx.moveTo(X(W.thr), 8); ctx.lineTo(X(W.thr), h - 24); ctx.stroke(); ctx.lineWidth = 1;
    ctx.fillStyle = "#1d4ed8"; ctx.fillText("threshold", Math.min(X(W.thr) + 4, R - 60), 10);
  }

  // ---------------------------------------------------------------- 2 · your own parts
  var O = { good: [], test: [], bank: null, thrCal: 1, thr: 1, stream: null, live: false, liveBusy: false };
  var video = $("video"), cam = $("cam");

  function camFrame() {                // the centre square of the camera, 224 x 224
    return canvas224(video, video.videoWidth, video.videoHeight);
  }
  function drawCam() {
    if (!O.stream) return;
    if (video.videoWidth && !(O.live && O.bank)) {
      var ctx = cam.getContext("2d"), s = Math.min(video.videoWidth, video.videoHeight);
      ctx.drawImage(video, (video.videoWidth - s) / 2, (video.videoHeight - s) / 2, s, s, 0, 0, cam.width, cam.height);
    }
    requestAnimationFrame(drawCam);
  }
  $("camon").addEventListener("click", async function () {
    if (O.stream) return;
    try {
      O.stream = await navigator.mediaDevices.getUserMedia({ video: { facingMode: "environment", width: { ideal: 640 }, height: { ideal: 640 } }, audio: false });
      video.srcObject = O.stream; await video.play();
      $("snapgood").disabled = false; this.textContent = "Camera on"; this.disabled = true;
      if (O.bank) $("snaptest").disabled = false;
      drawCam();
    } catch (e) { $("ostatus").textContent = "The camera could not start (" + e.name + "). You can still choose photo files."; }
  });

  function ownGallery() {
    gallery($("owngood"), O.good.map(function (cv, i) {
      return { cv: cv, text: (i % 4 === 3 ? "threshold " : "good ") + (i + 1), remove: function () { O.good.splice(i, 1); ownGallery(); } };
    }));
    var n = O.good.length;
    $("ostatus").textContent = n ? n + " good photo" + (n > 1 ? "s" : "") + " (every 4th is set aside for the threshold)" + (n < 12 ? "; at least 12 are needed, 24 or more is better." : n < 20 ? "; more (24 or more) give a steadier threshold." : ".") : "No photos yet.";
    $("ownlearn").disabled = n < 12 || !feat;
    $("s1").classList.toggle("done", n >= 12);
    $("zipdl").disabled = !(O.good.length + O.test.length);
  }
  $("snapgood").addEventListener("click", function () { if (video.videoWidth) { O.good.push(camFrame()); ownGallery(); } });
  $("filegood").addEventListener("change", async function () {
    for (var i = 0; i < this.files.length; i++) O.good.push(await fromFile(this.files[i]));
    this.value = ""; ownGallery();
  });
  $("clearown").addEventListener("click", function () {
    O.good = []; O.test = []; freeBank(O.bank); O.bank = null; ownGallery(); ownTestGallery();
    ["live", "snaptest", "filetest", "othr"].forEach(function (id) { $(id).disabled = true; }); $("live").checked = false; O.live = false;
    $("s2").classList.remove("done"); $("overdict").textContent = "";
  });

  $("ownlearn").addEventListener("click", async function () {
    if (busy) return; busy = true; this.disabled = true;
    try {
      var learnF = [], calF = [];
      for (var i = 0; i < O.good.length; i++) {
        $("ostatus").textContent = "Reading photo " + (i + 1) + " of " + O.good.length + "…";
        (i % 4 === 3 ? calF : learnF).push(features(O.good[i])); await sleep0();
      }
      freeBank(O.bank);
      var frac = learnF.length * P > 6000 ? 0.1 : 1;
      O.bank = await learn(learnF, frac, function (t) { $("ostatus").textContent = t; });
      var cs = calF.map(function (f) { return check(O.bank, f).score; });
      O.thrCal = O.thr = threshold(cs);
      $("othr").value = 500; $("othrv").textContent = fmt(O.thr);
      $("ostatus").textContent = "Learned from " + learnF.length + " photos (memory: " + O.bank.size.toLocaleString() + " pieces); " + calF.length +
        " set-aside photos scored " + cs.map(fmt).join(", ") + "; threshold (average + 3 standard deviations, at least the highest) = " + fmt(O.thr) + "." +
        (calF.length < 5 ? " With so few set-aside photos the threshold is only a rough guess: move the slider, or add more good photos." : "");
      ["live", "filetest", "othr"].forEach(function (id) { $(id).disabled = false; });
      if (O.stream) $("snaptest").disabled = false;
      $("s2").classList.add("done");
      O.test.forEach(function (t) { t.r = null; }); ownTestGallery();
    } catch (e) { $("ostatus").textContent = "Error: " + e.message; console.error(e); }
    busy = false; this.disabled = false;
  });

  function scoreOwn(cv) { var r = check(O.bank, features(cv)); r.map = C.anomalyMap(r.dist, 0); return r; }
  function ownTestGallery() {
    O.test.forEach(function (t) { if (!t.r && O.bank) t.r = scoreOwn(t.cv); });
    gallery($("owntest"), O.test.map(function (t, i) {
      return { cv: t.cv, text: t.r ? fmt(t.r.score) : "test", remove: function () { O.test.splice(i, 1); ownTestGallery(); } };
    }));
    [].forEach.call($("owntest").children, function (el, i) {
      var t = O.test[i]; if (!t.r) return;
      var cv = el.querySelector("canvas"); drawOverlay(cv.getContext("2d"), t.cv, t.r.map, O.thr, 64, 0.55);
      el.querySelector(".lab").classList.toggle("flag", t.r.score > O.thr);
    });
    $("zipdl").disabled = !(O.good.length + O.test.length);
  }
  $("snaptest").addEventListener("click", function () { if (video.videoWidth && O.bank) { O.test.push({ cv: camFrame(), r: null }); ownTestGallery(); } });
  $("filetest").addEventListener("change", async function () {
    for (var i = 0; i < this.files.length; i++) O.test.push({ cv: await fromFile(this.files[i]), r: null });
    this.value = ""; ownTestGallery();
  });
  $("othr").addEventListener("input", function () {
    O.thr = O.thrCal * (0.5 + this.value / 1000); $("othrv").textContent = fmt(O.thr); ownTestGallery();
  });

  $("live").addEventListener("change", function () { O.live = this.checked; if (O.live) liveLoop(); else $("overdict").textContent = ""; });
  async function liveLoop() {
    if (!O.live || !O.bank) return;
    if (!video.videoWidth) { $("overdict").textContent = "Start the camera first."; setTimeout(liveLoop, 500); return; }
    var t0 = performance.now(), cv = camFrame(), r = scoreOwn(cv);
    drawOverlay(cam.getContext("2d"), cv, r.map, O.thr, cam.width, 0.55);
    var bad = r.score > O.thr;
    $("overdict").textContent = (bad ? "Defect suspected" : "Looks good") + " · score " + fmt(r.score) + " · " + Math.round(performance.now() - t0) + " ms";
    $("overdict").className = "verdict " + (bad ? "bad" : "ok");
    setTimeout(liveLoop, 30);
  }

  $("zipdl").addEventListener("click", async function () {
    var files = [], add = async function (cv, name) {
      var blob = await new Promise(function (r) { cv.toBlob(r, "image/jpeg", 0.92); });
      files.push({ name: name, bytes: new Uint8Array(await blob.arrayBuffer()) });
    };
    for (var i = 0; i < O.good.length; i++) await add(O.good[i], "good/good_" + String(i + 1).padStart(3, "0") + ".jpg");
    for (i = 0; i < O.test.length; i++) await add(O.test[i].cv, "test/test_" + String(i + 1).padStart(3, "0") + ".jpg");
    var url = URL.createObjectURL(new Blob([C.zip(files)], { type: "application/zip" })), a = document.createElement("a");
    a.href = url; a.download = "my-parts.zip"; document.body.appendChild(a); a.click(); a.remove();
    setTimeout(function () { URL.revokeObjectURL(url); }, 4000);
  });

  // ---------------------------------------------------------------- start
  $("learn").addEventListener("click", learnSet);
  $("set").addEventListener("change", function () { if (!busy) loadSet(this.value); });
  (async function () {
    try {
      var model = await tf.loadLayersModel(MODEL_URL);
      feat = C.extractor(tf, model);
      tf.tidy(function () { feat.predict(tf.zeros([1, S, S, 3])); feat.predict(tf.zeros([1, S, S, 3])); });   // warm up (first WebGL run can be wrong)
      meta = await (await fetch(SAMPLES + "samples.json")).json();
      $("model").textContent = "Network ready (" + tf.getBackend() + "). Everything runs on this device; no photo is uploaded.";
      await loadSet($("set").value);
      $("learn").disabled = false; ownGallery();
    } catch (e) { $("model").textContent = "Could not load the network or the sample parts: " + e.message; console.error(e); }
  })();
})();
