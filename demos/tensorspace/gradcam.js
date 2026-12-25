/* Grad-CAM page: MobileNet v1 and ResNet-50 (Keras ImageNet weights, TensorSpace conversion), heat map for one class at a time.
 * Hands-on AI & STEM Teaching Studio, MIT licence. The maths is in gradcam-core.js (checked in Node: at the last layer the map equals
 * CAM, correlation 1.000000; on "cat and coffee" the cat class puts 94% (MobileNet) / 87% (ResNet-50) of its heat on the cat's half).
 */
(function () {
  "use strict";
  var MEAN = [103.939, 116.779, 123.68];   // B, G, R ("caffe" input of ResNet-50)
  var NETS = {
    mobilenet: { name: "MobileNet v1", url: "/lab01-assets-1/tensorspace/mobilenetv1/model/model.json", prep: "tf", layers: ["conv_pw_13_relu", "conv_pw_11_relu"] },
    resnet: { name: "ResNet-50", url: "/lab01-assets-1/tensorspace/resnet50/model/model.json", prep: "caffe", layers: ["activation_49", "activation_40"] }
  };
  var EXAMPLES = [
    { src: "examples/catcoffee.jpg", label: "a cat and a cup of coffee" },
    { src: "examples/chelsea.jpg", label: "a cat" },
    { src: "examples/coffee.jpg", label: "a cup of coffee" },
    { src: "examples/rocket.jpg", label: "a rocket launch" },
    { src: "examples/astronaut.jpg", label: "an astronaut" }
  ];
  var TURBO = [[48, 18, 59], [70, 133, 250], [26, 228, 182], [164, 252, 60], [250, 186, 57], [228, 69, 10], [122, 4, 3]];
  var CLASSES = typeof result !== "undefined" ? result : window.result;
  var $ = function (id) { return document.getElementById(id); };
  var status = $("tsp-status");
  var S = 224, pixels = null, inputs = {}, preps = {}, models = {}, scores = null, cls = null, last = null, busy = false;

  function setStatus(t) { status.textContent = t; }

  function turbo(v) {
    var x = Math.max(0, Math.min(1, v)) * 6, i = Math.min(5, Math.floor(x)), f = x - i, a = TURBO[i], b = TURBO[i + 1];
    return [a[0] + (b[0] - a[0]) * f, a[1] + (b[1] - a[1]) * f, a[2] + (b[2] - a[2]) * f];
  }

  // fit the whole picture into S x S on grey, keep the RGB pixels for display and for both input scalings
  function setPicture(img) {
    var cv = $("gc-in"), ctx = cv.getContext("2d");
    var w = img.naturalWidth || img.width, h = img.naturalHeight || img.height, s = S / Math.max(w, h);
    ctx.fillStyle = "rgb(128,128,128)"; ctx.fillRect(0, 0, S, S);
    ctx.imageSmoothingEnabled = true; ctx.imageSmoothingQuality = "high";
    ctx.drawImage(img, (S - w * s) / 2, (S - h * s) / 2, w * s, h * s);
    pixels = ctx.getImageData(0, 0, S, S);
    inputs = {};
  }

  function input(prep) {
    if (inputs[prep]) return inputs[prep];
    var d = pixels.data, x = new Float32Array(S * S * 3);
    for (var i = 0; i < S * S; i++) {
      var r = d[4 * i], g = d[4 * i + 1], b = d[4 * i + 2];
      if (prep === "caffe") { x[3 * i] = b - MEAN[0]; x[3 * i + 1] = g - MEAN[1]; x[3 * i + 2] = r - MEAN[2]; }
      else { x[3 * i] = r / 127.5 - 1; x[3 * i + 1] = g / 127.5 - 1; x[3 * i + 2] = b / 127.5 - 1; }
    }
    inputs[prep] = tf.keep(tf.tensor4d(x, [1, S, S, 3]));
    return inputs[prep];
  }

  function netKey() { return $("gc-net").value; }
  function layerIdx() { return +$("gc-layer").value; }

  function getPrep() {
    var k = netKey(), net = NETS[k], li = layerIdx(), key = k + li;
    if (preps[key]) return Promise.resolve(preps[key]);
    var p = models[k] ? Promise.resolve(models[k]) : (setStatus("Downloading " + net.name + "…"), tf.loadLayersModel(net.url).then(function (m) { models[k] = m; return m; }));
    return p.then(function (m) {
      preps[key] = GradCAM.prepare(m, net.layers[li], tf);
      return preps[key];
    });
  }

  function softmax(s) {
    var m = -Infinity, i, out = new Float32Array(s.length), sum = 0;
    for (i = 0; i < s.length; i++) m = Math.max(m, s[i]);
    for (i = 0; i < s.length; i++) { out[i] = Math.exp(s[i] - m); sum += out[i]; }
    for (i = 0; i < s.length; i++) out[i] /= sum;
    return out;
  }

  function drawMap(r) {
    last = r;
    var max = 0, i, j;
    for (i = 0; i < r.map.length; i++) max = Math.max(max, r.map[i]);
    var norm = Array.prototype.map.call(r.map, function (v) { return max > 0 ? v / max : 0; });
    // raw map: one square per position
    var raw = $("gc-raw").getContext("2d"), cw = S / r.w, ch = S / r.h;
    for (i = 0; i < r.h; i++) for (j = 0; j < r.w; j++) {
      var c = turbo(norm[i * r.w + j]);
      raw.fillStyle = "rgb(" + c.map(Math.round).join(",") + ")";
      raw.fillRect(j * cw, i * ch, Math.ceil(cw), Math.ceil(ch));
    }
    // enlarged map (bilinear, as in the paper), blended over the picture
    var up = tf.tidy(function () {
      return tf.image.resizeBilinear(tf.tensor3d(norm, [r.h, r.w, 1]), [S, S], true).dataSync();
    });
    var a = +$("gc-alpha").value, out = new ImageData(S, S), d = pixels.data;
    for (i = 0; i < S * S; i++) {
      var col = turbo(up[i]);
      for (var k = 0; k < 3; k++) out.data[4 * i + k] = (1 - a) * d[4 * i + k] + a * col[k];
      out.data[4 * i + 3] = 255;
    }
    $("gc-over").getContext("2d").putImageData(out, 0, 0);
    $("gc-rawcap").textContent = "the map itself: " + r.h + " × " + r.w + " positions";
  }

  function showClass(c) {
    if (!pixels || busy) return;
    busy = true; cls = c;
    var net = NETS[netKey()];
    getPrep().then(function (p) {
      setStatus("Computing the Grad-CAM map for \"" + CLASSES[c] + "\"…");
      return new Promise(function (res) { setTimeout(res, 20); }).then(function () {
        var t0 = performance.now();
        var r = GradCAM.run(p, input(net.prep), c);
        var ms = performance.now() - t0;
        drawMap(r);
        var pr = softmax(r.scores);
        $("gc-cap").textContent = "Grad-CAM for \"" + CLASSES[c] + "\" (" + (100 * pr[c]).toFixed(1) + "%)";
        [].forEach.call($("gc-cls").children, function (b) { b.className = +b.dataset.c === c ? "on" : ""; });
        setStatus(net.name + ", layer " + p.layer + ": map for \"" + CLASSES[c] + "\" in " + ms.toFixed(0) + " ms on this device. Click another class to compare.");
        busy = false;
      });
    }).catch(function (e) { setStatus("Could not compute the map: " + e.message); busy = false; });
  }

  function classify() {
    if (!pixels || busy) return;
    busy = true;
    var net = NETS[netKey()];
    getPrep().then(function (p) {
      setStatus("Running " + net.name + "…");
      return new Promise(function (res) { setTimeout(res, 20); }).then(function () {
        var s = softmax(GradCAM.run(p, input(net.prep), 0).scores);
        scores = s;
        var idx = Array.prototype.map.call(s, function (v, i) { return i; }).sort(function (a, b) { return s[b] - s[a]; }).slice(0, 5);
        var box = $("gc-cls"); box.innerHTML = "";
        idx.forEach(function (i) {
          var b = document.createElement("button"); b.type = "button"; b.dataset.c = i;
          b.innerHTML = "<span></span><span class=\"tr\"><span style=\"width:" + (100 * s[i]).toFixed(1) + "%\"></span></span><span class=\"v\">" + (100 * s[i]).toFixed(1) + "%</span>";
          b.firstChild.textContent = CLASSES[i];
          b.onclick = function () { showClass(i); };
          box.appendChild(b);
        });
        busy = false;
        showClass(idx[0]);
      });
    }).catch(function (e) { setStatus("Could not run the network: " + e.message); busy = false; });
  }

  function fromSrc(src) {
    var img = new Image();
    img.onload = function () { setPicture(img); classify(); };
    img.src = src;
  }

  EXAMPLES.forEach(function (e) {
    var b = document.createElement("button"); b.type = "button"; b.className = "tsp-thumb"; b.title = e.label;
    var im = document.createElement("img"); im.src = e.src; im.alt = e.label; b.appendChild(im);
    b.onclick = function () { fromSrc(e.src); };
    $("gc-examples").appendChild(b);
  });
  $("gc-file").onchange = function (ev) {
    var f = ev.target.files && ev.target.files[0]; if (!f) return;
    var url = URL.createObjectURL(f), img = new Image();
    img.onload = function () { setPicture(img); URL.revokeObjectURL(url); classify(); };
    img.src = url;
  };
  $("gc-net").onchange = classify;
  $("gc-layer").onchange = function () { if (cls !== null) showClass(cls); };
  $("gc-alpha").oninput = function () { if (last) drawMap(last); };
  var dl = $("gc-names");
  CLASSES.map(function (n, i) { return [n, i]; }).sort(function (a, b) { return a[0] < b[0] ? -1 : 1; }).forEach(function (z) {
    var o = document.createElement("option"); o.value = z[0]; dl.appendChild(o);
  });
  $("gc-any").onchange = function () {
    var i = CLASSES.indexOf(this.value);
    if (i >= 0) showClass(i); else setStatus("No class called \"" + this.value + "\"; pick one from the list.");
  };
  fromSrc(EXAMPLES[0].src);
})();
