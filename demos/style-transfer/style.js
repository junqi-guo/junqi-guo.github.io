/* Style transfer page (E6.11). Hands-on AI & STEM Teaching Studio, MIT licence, written new.
 * Runs Reiichiro Nakano's TensorFlow.js conversion of the Magenta arbitrary-stylization networks (Apache-2.0) the same way as his demo:
 *   style vector  s = styleNet(style picture / 255)                      shape [1, 1, 1, 100]
 *   strength a:   s' = a * s + (1 - a) * styleNet(photo / 255)
 *   two styles:   s  = (1 - m) * s1 + m * s2
 *   result        = transformerNet([photo / 255, s'])                    pixels 0...1
 */
(function () {
  "use strict";
  // Checked in the browser (TensorFlow.js 3.21 and 1.0, WebGL): the FIRST run of a network on a new picture size can give a wrong
  // result (once a noisy-stripes picture, maximum difference 0.997 against the CPU backend); from the second run on, the result is
  // stable and agrees with the CPU backend (difference about 1e-5). So each network runs once on every new size before we use its
  // output ("warm-up"), and photo sizes are rounded to multiples of 32 so that there are few different sizes.
  var warm = {};
  function predict(model, key, inputs) {
    var shape = (Array.isArray(inputs) ? inputs[0] : inputs).shape.join("x"), k = key + ":" + shape;
    if (!warm[k]) { tf.tidy(function () { var y = model.predict(inputs); y.dataSync(); }); warm[k] = true; }
    return model.predict(inputs);
  }
  var STYLE_NETS = { mobile: "/lab01-assets-2/style-transfer/models/saved_model_style_js/model.json", inception: "/lab01-assets-2/style-transfer/models/saved_model_style_inception_js/model.json" };
  var TRANSFORMERS = { separable: "/lab01-assets-2/style-transfer/models/saved_model_transformer_separable_js/model.json", original: "/lab01-assets-2/style-transfer/models/saved_model_transformer_js/model.json" };
  var CONTENTS = [["chelsea.jpg", "a cat"], ["coffee.jpg", "a cup of coffee"], ["rocket.jpg", "a rocket launch"], ["astronaut.jpg", "an astronaut"]];
  var STYLES = [["swirls.jpg", "swirls"], ["stained-glass.jpg", "stained glass"], ["circles.jpg", "circles"], ["stripes.jpg", "stripes"],
                ["hubble.jpg", "Hubble deep field"], ["ihc.jpg", "stained tissue"], ["retina.jpg", "retina"]];
  var $ = function (id) { return document.getElementById(id); };
  var models = {}, contentImg = null, styleImg = null, style2Img = null, pending = false, running = false;

  function status(t) { $("status").textContent = t; }

  function load(url) {
    if (!models[url]) models[url] = tf.loadGraphModel(url);
    return models[url];
  }

  // The original (ordinary-convolution) transformer gave stripes instead of a picture above about 100,000 pixels in our WebGL test
  // (384 x 256 fine, 384 x 384 and larger wrong, also on repeated runs), so with it the photo is made smaller.
  var ORIGINAL_MAX_PIXELS = 384 * 256;
  function draw(img, canvas, longest, square, maxPixels) {
    var w = img.naturalWidth || img.width, h = img.naturalHeight || img.height, s;
    if (square) { var m = Math.min(w, h); canvas.width = canvas.height = longest;
      canvas.getContext("2d").drawImage(img, (w - m) / 2, (h - m) / 2, m, m, 0, 0, longest, longest); return; }
    s = longest / Math.max(w, h);
    if (maxPixels && w * h * s * s > maxPixels) s = Math.sqrt(maxPixels / (w * h));
    canvas.width = Math.max(32, Math.round(w * s / 32) * 32); canvas.height = Math.max(32, Math.round(h * s / 32) * 32);
    if (maxPixels) while (canvas.width * canvas.height > maxPixels) { if (canvas.width >= canvas.height) canvas.width -= 32; else canvas.height -= 32; }
    var ctx = canvas.getContext("2d"); ctx.imageSmoothingQuality = "high";
    ctx.drawImage(img, 0, 0, canvas.width, canvas.height);
  }

  function pix(canvas) { return tf.browser.fromPixels(canvas).toFloat().div(255).expandDims(); }

  function drawVec(s, c) {
    var cv = $("vec"), g = cv.getContext("2d"), W = cv.width, H = cv.height, n = s.length, bw = W / n;
    var max = 1e-6, i;
    for (i = 0; i < n; i++) max = Math.max(max, Math.abs(s[i]), Math.abs(c[i]));
    g.clearRect(0, 0, W, H); g.fillStyle = "#e4e7eb"; g.fillRect(0, H / 2, W, 1);
    for (i = 0; i < n; i++) {
      var hs = s[i] / max * (H / 2 - 4), hc = c[i] / max * (H / 2 - 4);
      g.fillStyle = "#9aa5b1"; g.fillRect(i * bw + bw * 0.5, H / 2 - Math.max(hc, 0), bw * 0.45, Math.abs(hc));
      g.fillStyle = "#ea580c"; g.fillRect(i * bw + bw * 0.05, H / 2 - Math.max(hs, 0), bw * 0.45, Math.abs(hs));
    }
  }

  function stylize() {
    if (!contentImg || !styleImg) return;
    if (running) { pending = true; return; }
    running = true; pending = false;
    var sn = $("snet").value, tn = $("tnet").value;
    status("Loading the networks (the first time each is downloaded)…");
    Promise.all([load(STYLE_NETS[sn]), load(TRANSFORMERS[tn])]).then(function (ms) {
      status("Painting…");
      return new Promise(function (r) { setTimeout(r, 20); }).then(function () {
        var styleNet = ms[0], trans = ms[1], a = +$("strength").value, m = +$("mix").value;
        var t0 = performance.now();
        var res = tf.tidy(function () {
          var s = predict(styleNet, sn, pix($("spic")));
          if (style2Img) { var tmp = document.createElement("canvas"); draw(style2Img, tmp, +$("ssize").value, true);
            s = s.mul(1 - m).add(predict(styleNet, sn, pix(tmp)).mul(m)); }
          var c = predict(styleNet, sn, pix($("cpic")));
          var sv = s.dataSync(), cv = c.dataSync();
          var out = predict(trans, tn, [pix($("cpic")), s.mul(a).add(c.mul(1 - a))]).squeeze().clipByValue(0, 1);
          return { out: tf.keep(out), sv: Array.from(sv), cv: Array.from(cv) };
        });
        return tf.browser.toPixels(res.out, $("out")).then(function () {
          var ms_ = performance.now() - t0;
          res.out.dispose();
          drawVec(res.sv, res.cv);
          status("Done in " + ms_.toFixed(0) + " ms on this device (" + $("cpic").width + " × " + $("cpic").height + " pixels" +
            (tn === "original" ? "; with the original transformer at most about 100,000 pixels, because larger pictures came out as stripes in our tests" : "") +
            "). Try another style, the strength or the other networks.");
        });
      });
    }).catch(function (e) { status("Could not run the networks: " + e.message); })
      .then(function () { running = false; if (pending) stylize(); });
  }

  function imgFrom(src, cb) { var im = new Image(); im.onload = function () { cb(im); }; im.src = src; }
  function setContent(im) {
    contentImg = im;
    draw(im, $("cpic"), +$("csize").value, false, $("tnet").value === "original" ? ORIGINAL_MAX_PIXELS : 0);
    stylize();
  }
  function setStyle(im) { styleImg = im; draw(im, $("spic"), +$("ssize").value, true); stylize(); }

  function thumbs(box, list, dir, onpick) {
    list.forEach(function (e, i) {
      var b = document.createElement("button"); b.type = "button"; b.title = e[1];
      var im = document.createElement("img"); im.src = dir + e[0]; im.alt = e[1]; b.appendChild(im);
      b.onclick = function () { [].forEach.call(box.children, function (x) { x.className = ""; }); b.className = "on"; imgFrom(dir + e[0], onpick); };
      box.appendChild(b);
      if (i === 0) b.className = "on";
    });
  }
  thumbs($("contents"), CONTENTS, "examples/", setContent);
  thumbs($("styles"), STYLES, "styles/", setStyle);
  STYLES.forEach(function (e) { var o = document.createElement("option"); o.value = e[0]; o.textContent = e[1]; $("style2").appendChild(o); });

  function fileInput(el, cb) {
    el.onchange = function () { var f = el.files && el.files[0]; if (!f) return; var u = URL.createObjectURL(f); imgFrom(u, function (im) { cb(im); URL.revokeObjectURL(u); }); };
  }
  fileInput($("cfile"), setContent);
  fileInput($("sfile"), setStyle);
  function label() {
    $("v-ssize").textContent = $("ssize").value; $("v-strength").textContent = (+$("strength").value).toFixed(2);
    $("v-mix").textContent = $("style2").value ? (+$("mix").value).toFixed(2) : "";
  }
  $("csize").onchange = function () { if (contentImg) setContent(contentImg); };
  $("ssize").oninput = function () { label(); if (styleImg) setStyle(styleImg); };
  $("strength").oninput = function () { label(); stylize(); };
  $("mix").oninput = function () { label(); if (style2Img) stylize(); };
  $("style2").onchange = function () { label(); var v = this.value; if (!v) { style2Img = null; stylize(); } else imgFrom("styles/" + v, function (im) { style2Img = im; stylize(); }); };
  $("snet").onchange = stylize;
  $("tnet").onchange = function () { if (contentImg) setContent(contentImg); };
  label();
  imgFrom("examples/" + CONTENTS[0][0], function (c) { contentImg = c; draw(c, $("cpic"), +$("csize").value, false, 0);
    imgFrom("styles/" + STYLES[0][0], setStyle); });
})();
