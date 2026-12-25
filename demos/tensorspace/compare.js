/* Same photo, three networks: ResNet-50, Inception v3 and MobileNet v1 (Keras ImageNet weights, TensorSpace conversion).
 * Hands-on AI & STEM Teaching Studio, MIT licence.
 * The TensorSpace models output every layer; we keep only the last output (the 1,000 class scores), so the other layers are
 * not kept in memory. Each model gets the input scaling it was trained with (checked against the models in Node):
 * ResNet-50 "caffe" (BGR, ImageNet means subtracted), Inception v3 and MobileNet "tf" (pixels scaled to -1...1).
 */
(function () {
  "use strict";
  var MEAN = [103.939, 116.779, 123.68];   // B, G, R
  var NETS = [
    { id: "mobilenet", name: "MobileNet v1", year: 2017, url: "/lab01-assets-1/tensorspace/mobilenetv1/model/model.json", size: 224, prep: "tf", softmax: true, page: "mobilenetv1/" },
    { id: "inception", name: "Inception v3", year: 2015, url: "/lab01-assets-1/tensorspace/inceptionv3/model/model.json", size: 299, prep: "tf", softmax: false, page: "inceptionv3/" },
    { id: "resnet", name: "ResNet-50", year: 2015, url: "/lab01-assets-1/tensorspace/resnet50/model/model.json", size: 224, prep: "caffe", softmax: false, page: "resnet50/" }
  ];
  var EXAMPLES = [
    { src: "examples/chelsea.jpg", label: "a cat" },
    { src: "examples/coffee.jpg", label: "a cup of coffee" },
    { src: "examples/rocket.jpg", label: "a rocket launch" }
  ];
  var CLASSES = typeof result !== "undefined" ? result : window.result;   // imagenet_result.js (TensorSpace) declares a global "result"
  var $ = function (id) { return document.getElementById(id); };
  var status = $("cmp-status"), current = null, busy = false;

  function el(tag, attrs, parent, text) {
    var e = document.createElement(tag);
    for (var k in attrs || {}) e.setAttribute(k, attrs[k]);
    if (text !== undefined) e.textContent = text;
    if (parent) parent.appendChild(e);
    return e;
  }

  function input(net, img) {
    var S = net.size, cv = document.createElement("canvas"); cv.width = cv.height = S;
    var ctx = cv.getContext("2d");
    var w = img.naturalWidth || img.width, h = img.naturalHeight || img.height, s = Math.min(w, h);
    ctx.imageSmoothingEnabled = true; ctx.imageSmoothingQuality = "high";
    ctx.drawImage(img, (w - s) / 2, (h - s) / 2, s, s, 0, 0, S, S);
    var d = ctx.getImageData(0, 0, S, S).data, x = new Float32Array(S * S * 3);
    for (var i = 0; i < S * S; i++) {
      var r = d[4 * i], g = d[4 * i + 1], b = d[4 * i + 2];
      if (net.prep === "caffe") { x[3 * i] = b - MEAN[0]; x[3 * i + 1] = g - MEAN[1]; x[3 * i + 2] = r - MEAN[2]; }
      else { x[3 * i] = r / 127.5 - 1; x[3 * i + 1] = g / 127.5 - 1; x[3 * i + 2] = b / 127.5 - 1; }
    }
    return tf.tensor4d(x, [1, S, S, 3]);
  }

  function probs(net, scores) {
    var p = Array.prototype.slice.call(scores);
    if (net.softmax) {
      var m = Math.max.apply(null, p), s = 0;
      p = p.map(function (v) { v = Math.exp(v - m); s += v; return v; });
      p = p.map(function (v) { return v / s; });
    }
    return p;
  }

  function load(net) {
    if (net.model) return Promise.resolve(net.model);
    net.card.querySelector(".cmp-state").textContent = "Downloading the weights…";
    return tf.loadLayersModel(net.url).then(function (full) {
      var m = tf.model({ inputs: full.inputs, outputs: full.outputs[full.outputs.length - 1] });
      net.params = m.countParams();
      net.card.querySelector(".cmp-params").textContent = net.params.toLocaleString("en-US") + " parameters";
      tf.tidy(function () { m.predict(tf.zeros([1, net.size, net.size, 3])).dataSync(); });   // warm-up: builds the GPU programs
      net.model = m;
      return m;
    });
  }

  function run(net, img) {
    return load(net).then(function (m) {
      var t0 = performance.now();
      var scores = tf.tidy(function () { return m.predict(input(net, img)).dataSync(); });
      var ms = performance.now() - t0;
      var p = probs(net, scores), idx = p.map(function (v, i) { return i; }).sort(function (a, b) { return p[b] - p[a]; }).slice(0, 5);
      var box = net.card.querySelector(".cmp-top"); box.innerHTML = "";
      idx.forEach(function (i, k) {
        var row = el("div", { "class": "cmp-bar" + (k === 0 ? " top" : "") }, box);
        el("span", { "class": "lab" }, row, CLASSES[i]);
        var track = el("span", { "class": "track" }, row);
        el("span", { "class": "fill", style: "width:" + (100 * p[i]).toFixed(1) + "%" }, track);
        el("span", { "class": "v" }, row, (100 * p[i]).toFixed(1) + "%");
      });
      net.card.querySelector(".cmp-state").textContent = ms.toFixed(0) + " ms for this photo (on this device)";
      net.last = { top: CLASSES[idx[0]], p: p[idx[0]], ms: ms };
    });
  }

  function runAll(img, label) {
    if (busy) return;
    busy = true; current = img;
    $("cmp-photo").src = img.src;
    status.textContent = "Running the three networks on " + label + "… (the first time, about 210 MB of weights are downloaded)";
    var chain = Promise.resolve();
    NETS.forEach(function (net) {
      chain = chain.then(function () { return new Promise(function (r) { setTimeout(r, 30); }); })
                   .then(function () { return run(net, img); });
    });
    chain.then(function () {
      var tops = NETS.map(function (n) { return n.last.top; });
      var agree = tops.every(function (t) { return t === tops[0]; });
      status.textContent = label + ": " + (agree ? "all three networks agree." :
        "the networks disagree — compare their top answers and how sure each one is.");
      busy = false;
    }).catch(function (e) { status.textContent = "Could not run the networks: " + e.message; busy = false; });
  }

  function fromSrc(src, label) {
    var img = new Image();
    img.onload = function () { runAll(img, label); };
    img.src = src;
  }

  function build() {
    var ex = $("cmp-examples");
    EXAMPLES.forEach(function (e) {
      var b = el("button", { type: "button", "class": "cmp-thumb", title: e.label }, ex);
      el("img", { src: e.src, alt: e.label }, b);
      b.addEventListener("click", function () { fromSrc(e.src, e.label); });
    });
    $("cmp-file").addEventListener("change", function (ev) {
      var f = ev.target.files && ev.target.files[0];
      if (!f) return;
      var url = URL.createObjectURL(f), img = new Image();
      img.onload = function () { runAll(img, "your photo"); };
      img.src = url;
    });
    var grid = $("cmp-grid");
    NETS.forEach(function (net) {
      var c = el("div", { "class": "cmp-card" }, grid);
      var h = el("div", { "class": "cmp-head" }, c);
      el("b", {}, h, net.name);
      el("span", {}, h, " (" + net.year + ")");
      el("div", { "class": "cmp-params" }, c, "parameters: loading…");
      el("div", { "class": "cmp-state" }, c, "");
      el("div", { "class": "cmp-top" }, c);
      var a = el("a", { href: net.page, target: "_blank" }, c, "Open " + net.name + " in 3D");
      a.className = "cmp-link";
      net.card = c;
    });
    fromSrc(EXAMPLES[0].src, EXAMPLES[0].label);
  }

  window.ComparePage = { nets: NETS, run: runAll };
  build();
})();
