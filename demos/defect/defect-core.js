/* PatchCore in the browser (Roth et al., "Towards Total Recall in Industrial Anomaly Detection", CVPR 2022), written by the
 * Hands-on AI & STEM Teaching Studio (MIT licence) for TensorFlow.js; no code taken from the paper's or anomalib's repositories.
 * Network: Keras MobileNet v1 (ImageNet), layers conv_pw_5_relu (28 x 28 x 256) and conv_pw_11_relu (14 x 14 x 512).
 * Checked against the studio's PyTorch version (demo-builds/.defect, local): same features to 4e-5, same AUROC on the sample sets.
 * Works in the page (window.DefectCore) and in Node (require), with the tf object passed in.
 */
(function (root, factory) {
  if (typeof module === "object" && module.exports) module.exports = factory();
  else root.DefectCore = factory();
})(typeof self !== "undefined" ? self : this, function () {
  "use strict";
  var S = 224, G = 28;                       // input size, patch grid (one patch per 8 x 8 pixels)

  function extractor(tf, model) {
    return tf.model({ inputs: model.inputs, outputs: [model.getLayer("conv_pw_5_relu").output, model.getLayer("conv_pw_11_relu").output] });
  }

  // x: tf tensor [N, 224, 224, 3], RGB 0..255. Returns [N, 28, 28, 768]: each layer averaged over its 3 x 3 neighbourhood
  // (zeros outside, divided by 9, as PyTorch's avg_pool2d), the deeper layer enlarged to 28 x 28 (bilinear, half-pixel), joined.
  function patchFeatures(tf, feat, x) {
    return tf.tidy(function () {
      var out = feat.predict(x.div(127.5).sub(1));
      var pool = function (t) { return tf.avgPool(tf.pad(t, [[0, 0], [1, 1], [1, 1], [0, 0]]), 3, 1, "valid"); };
      var a = pool(out[0]), b = pool(out[1]);
      b = tf.image.resizeBilinear(b, [G, G], false, true);
      return tf.concat([a, b], 3);
    });
  }

  function rng(seed) {                       // mulberry32
    var s = seed >>> 0;
    return function () {
      s = (s + 0x6D2B79F5) >>> 0; var t = s;
      t = Math.imul(t ^ (t >>> 15), t | 1); t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  }

  // Greedy coreset (k-centre) on a random projection to 128 numbers, as in PatchCore. X: Float32Array n x c.
  // Runs as TensorFlow.js operations (on the GPU in a page); the chosen row is never read back inside the loop.
  // Returns a Promise of the chosen row numbers; onProgress(fraction) every 64 rows.
  async function coreset(tf, X, n, c, k, seed, onProgress) {
    var P = 128, r = rng(seed || 1), proj = new Float32Array(c * P), i;
    for (i = 0; i < c * P; i += 2) {         // Gaussian numbers (Box-Muller), scaled by 1/sqrt(128)
      var u = Math.max(r(), 1e-12), v = r(), m = Math.sqrt(-2 * Math.log(u)) / Math.sqrt(P);
      proj[i] = m * Math.cos(2 * Math.PI * v); if (i + 1 < c * P) proj[i + 1] = m * Math.sin(2 * Math.PI * v);
    }
    var Z = tf.tidy(function () { return tf.matMul(tf.tensor2d(X, [n, c]), tf.tensor2d(proj, [c, P])); });
    var d = tf.fill([n], 3.4e38), cur = tf.tensor1d([0], "int32"), chosen = [];
    for (i = 0; i < k; i++) {
      chosen.push(cur);
      var nd = tf.tidy(function () { return tf.minimum(d, Z.sub(tf.gather(Z, cur)).square().sum(1)); });
      d.dispose(); d = nd;
      cur = tf.tidy(function () { return d.argMax().expandDims(0).toInt(); });
      if (i % 64 === 63) { await d.data(); if (onProgress) onProgress((i + 1) / k); }
    }
    cur.dispose();
    var all = tf.concat(chosen), rows = Array.from(await all.data());
    all.dispose(); chosen.forEach(function (t) { t.dispose(); }); d.dispose(); Z.dispose();
    if (onProgress) onProgress(1);
    return rows;
  }

  // Memory bank: rows of X (Float32Array n x c) chosen by `rows`, kept as a tf tensor with its squared lengths.
  function makeBank(tf, X, c, rows) {
    var B = new Float32Array(rows.length * c);
    for (var i = 0; i < rows.length; i++) B.set(X.slice(rows[i] * c, rows[i] * c + c), i * c);   // slice: a copy (see TF.js notes)
    var t = tf.tensor2d(B, [rows.length, c]);
    return { t: t, norm: tf.tidy(function () { return t.square().sum(1); }), rows: rows, size: rows.length, c: c };
  }

  // Distance from every patch of f ([N, 28, 28, c]) to its nearest bank row: {dist: Float32Array N*784, idx: Int32Array N*784}
  function nearest(tf, f, bank) {
    var r = tf.tidy(function () {
      var F = f.reshape([-1, bank.c]);
      var d2 = F.square().sum(1, true).add(bank.norm.expandDims(0)).sub(tf.matMul(F, bank.t, false, true).mul(2));
      return [d2.min(1).maximum(0).sqrt(), d2.argMin(1)];
    });
    var out = { dist: r[0].dataSync().slice(), idx: r[1].dataSync().slice() };
    r[0].dispose(); r[1].dispose();
    return out;
  }

  // 28 x 28 patch distances -> 224 x 224 anomaly map (bilinear, half-pixel, then Gaussian blur sigma 4, as in PatchCore)
  function anomalyMap(dist, offset) {
    var m = new Float32Array(S * S), sc = G / S, x, y;
    for (y = 0; y < S; y++) {
      var fy = Math.min(Math.max((y + 0.5) * sc - 0.5, 0), G - 1), y0 = Math.floor(fy), y1 = Math.min(y0 + 1, G - 1), wy = fy - y0;
      for (x = 0; x < S; x++) {
        var fx = Math.min(Math.max((x + 0.5) * sc - 0.5, 0), G - 1), x0 = Math.floor(fx), x1 = Math.min(x0 + 1, G - 1), wx = fx - x0;
        var o = offset || 0;
        m[y * S + x] = (1 - wy) * ((1 - wx) * dist[o + y0 * G + x0] + wx * dist[o + y0 * G + x1]) +
                       wy * ((1 - wx) * dist[o + y1 * G + x0] + wx * dist[o + y1 * G + x1]);
      }
    }
    return blur(m, S, 4);
  }

  function blur(m, n, sigma) {               // separable Gaussian, zero padding (as the PyTorch version)
    var r = 2 * sigma, k = [], s = 0, i, x, y, j;
    for (i = -r; i <= r; i++) { k.push(Math.exp(-i * i / (2 * sigma * sigma))); s += k[k.length - 1]; }
    for (i = 0; i < k.length; i++) k[i] /= s;
    var t = new Float32Array(n * n), o = new Float32Array(n * n);
    for (y = 0; y < n; y++) for (x = 0; x < n; x++) {
      var a = 0; for (j = -r; j <= r; j++) { var xx = x + j; if (xx >= 0 && xx < n) a += k[j + r] * m[y * n + xx]; } t[y * n + x] = a;
    }
    for (y = 0; y < n; y++) for (x = 0; x < n; x++) {
      var b = 0; for (j = -r; j <= r; j++) { var yy = y + j; if (yy >= 0 && yy < n) b += k[j + r] * t[yy * n + x]; } o[y * n + x] = b;
    }
    return o;
  }

  function maxOf(a, from, to) { var m = -Infinity; for (var i = from; i < to; i++) if (a[i] > m) m = a[i]; return m; }

  // Area under the ROC curve from scores and 0/1 labels (rank formula, ties count half)
  function auroc(scores, labels) {
    var idx = scores.map(function (s, i) { return i; }).sort(function (a, b) { return scores[a] - scores[b]; });
    var ranks = new Array(scores.length), i = 0;
    while (i < idx.length) {
      var j = i; while (j + 1 < idx.length && scores[idx[j + 1]] === scores[idx[i]]) j++;
      for (var q = i; q <= j; q++) ranks[idx[q]] = (i + j) / 2 + 1;
      i = j + 1;
    }
    var npos = 0, sum = 0;
    labels.forEach(function (l, k) { if (l) { npos++; sum += ranks[k]; } });
    var nneg = labels.length - npos;
    return npos && nneg ? (sum - npos * (npos + 1) / 2) / (npos * nneg) : NaN;
  }

  // Minimal .zip writer (stored, no compression): files = [{name, bytes: Uint8Array}] -> Uint8Array
  function zip(files) {
    var table = (function () { var t = [], c, n, k; for (n = 0; n < 256; n++) { c = n; for (k = 0; k < 8; k++) c = c & 1 ? 0xEDB88320 ^ (c >>> 1) : c >>> 1; t[n] = c >>> 0; } return t; })();
    function crc(b) { var c = 0xFFFFFFFF; for (var i = 0; i < b.length; i++) c = table[(c ^ b[i]) & 255] ^ (c >>> 8); return (c ^ 0xFFFFFFFF) >>> 0; }
    var parts = [], central = [], off = 0, enc = new TextEncoder();
    function u16(v) { return [v & 255, (v >>> 8) & 255]; }
    function u32(v) { return [v & 255, (v >>> 8) & 255, (v >>> 16) & 255, (v >>> 24) & 255]; }
    files.forEach(function (f) {
      var name = enc.encode(f.name), c = crc(f.bytes), n = f.bytes.length;
      var head = [].concat(u32(0x04034b50), u16(20), u16(0), u16(0), u16(0), u16(0x21), u32(c), u32(n), u32(n), u16(name.length), u16(0));
      parts.push(new Uint8Array(head), name, f.bytes);
      central.push(new Uint8Array([].concat(u32(0x02014b50), u16(20), u16(20), u16(0), u16(0), u16(0), u16(0x21), u32(c), u32(n), u32(n),
        u16(name.length), u16(0), u16(0), u16(0), u16(0), u32(0), u32(off))), name);
      off += head.length + name.length + n;
    });
    var csize = central.reduce(function (s, p) { return s + p.length; }, 0);
    var end = new Uint8Array([].concat(u32(0x06054b50), u16(0), u16(0), u16(files.length), u16(files.length), u32(csize), u32(off), u16(0)));
    var all = parts.concat(central, [end]), total = all.reduce(function (s, p) { return s + p.length; }, 0), out = new Uint8Array(total), o = 0;
    all.forEach(function (p) { out.set(p, o); o += p.length; });
    return out;
  }

  return { S: S, G: G, extractor: extractor, patchFeatures: patchFeatures, coreset: coreset, makeBank: makeBank, nearest: nearest,
           anomalyMap: anomalyMap, blur: blur, maxOf: maxOf, auroc: auroc, zip: zip, rng: rng };
});
