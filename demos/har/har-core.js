/* Phone activity recognition: the studio's small 1D CNN in plain JavaScript (Hands-on AI & STEM Teaching Studio, MIT).
   The network has 25,126 numbers, so plain loops are fast enough (about 1 million multiply-adds per 2.56 s window)
   and no library is needed. Also loaded by Node for the check against PyTorch (demo-builds/check_har.mjs). */
(function (root) {
  "use strict";

  // weights: Float32Array from har-weights.bin; info: har-model.json
  function makeNet(weights, info) {
    var off = 0, L = {};
    info.layers.forEach(function (l) {
      var nk = l.kernel.reduce(function (a, b) { return a * b; }, 1), nb = l.bias[0];
      L[l.name] = { k: weights.slice(off, off + nk), b: weights.slice(off + nk, off + nk + nb), shape: l.kernel };
      off += nk + nb;
    });
    if (off !== weights.length) throw new Error("weight file does not match the model");

    // x: array of C rows (Float32Array of length T); kernel [width, in, out]; "same" padding
    function conv(x, layer) {
      var W = layer.shape[0], Cin = layer.shape[1], Cout = layer.shape[2], T = x[0].length, pad = (W - 1) >> 1, out = [];
      for (var o = 0; o < Cout; o++) {
        var y = new Float32Array(T), bo = layer.b[o];
        for (var t = 0; t < T; t++) {
          var s = bo;
          for (var w = 0; w < W; w++) {
            var tt = t + w - pad;
            if (tt < 0 || tt >= T) continue;
            var base = (w * Cin) * Cout + o;
            for (var c = 0; c < Cin; c++) s += x[c][tt] * layer.k[base + c * Cout];
          }
          y[t] = s > 0 ? s : 0; // ReLU (BatchNorm is already folded into the weights)
        }
        out.push(y);
      }
      return out;
    }
    function pool(x) {
      return x.map(function (r) {
        var y = new Float32Array(r.length >> 1);
        for (var i = 0; i < y.length; i++) y[i] = Math.max(r[2 * i], r[2 * i + 1]);
        return y;
      });
    }
    // win: 6 rows x 128 readings in UCI units (g and rad/s); returns the 6 logits
    function logits(win) {
      var x = win.map(function (r, c) {
        var y = new Float32Array(r.length);
        for (var i = 0; i < r.length; i++) y[i] = (r[i] - info.mean[c]) / info.spread[c];
        return y;
      });
      x = pool(conv(x, L.c1)); x = pool(conv(x, L.c2)); x = conv(x, L.c3);
      var feat = x.map(function (r) { var s = 0; for (var i = 0; i < r.length; i++) s += r[i]; return s / r.length; });
      var fc = L.fc, n = fc.shape[1], z = [];
      for (var o = 0; o < n; o++) { var s = fc.b[o]; for (var i = 0; i < feat.length; i++) s += feat[i] * fc.k[i * n + o]; z.push(s); }
      return z;
    }
    function probs(win) {
      var z = logits(win), m = Math.max.apply(null, z), e = z.map(function (v) { return Math.exp(v - m); }), s = e.reduce(function (a, b) { return a + b; }, 0);
      return e.map(function (v) { return v / s; });
    }
    return { logits: logits, probs: probs };
  }

  // Rotation (3 x 3, rows) that turns the unit vector g onto +x (the UCI "up" axis while standing); Rodrigues' formula
  function rotationToX(g) {
    var n = Math.hypot(g[0], g[1], g[2]); if (!n) return [[1, 0, 0], [0, 1, 0], [0, 0, 1]];
    var a = [g[0] / n, g[1] / n, g[2] / n], c = a[0]; // cos of the angle to +x
    var v = [0, a[2], -a[1]];                           // a x (1, 0, 0)
    var s = Math.hypot(v[0], v[1], v[2]);
    if (s < 1e-8) return c > 0 ? [[1, 0, 0], [0, 1, 0], [0, 0, 1]] : [[-1, 0, 0], [0, -1, 0], [0, 0, 1]];
    var K = [[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]], f = (1 - c) / (s * s), R = [];
    for (var i = 0; i < 3; i++) {
      R.push([]);
      for (var j = 0; j < 3; j++) {
        var kk = 0; for (var m = 0; m < 3; m++) kk += K[i][m] * K[m][j];
        R[i].push((i === j ? 1 : 0) + K[i][j] + f * kk);
      }
    }
    return R;
  }
  function apply(R, v) { return [R[0][0] * v[0] + R[0][1] * v[1] + R[0][2] * v[2], R[1][0] * v[0] + R[1][1] * v[1] + R[1][2] * v[2], R[2][0] * v[0] + R[2][1] * v[1] + R[2][2] * v[2]]; }

  // Rotation that turns direction a onto direction b (through +x): the page turns the gravity it measures while you stand
  // onto the mean gravity of the UCI volunteers while standing (about 9 degrees off x), because sitting and standing differ only by such a tilt
  function rotationOnto(a, b) {
    var A = rotationToX(a), B = rotationToX(b), R = [];
    for (var i = 0; i < 3; i++) { R.push([]); for (var j = 0; j < 3; j++) { var s = 0; for (var k = 0; k < 3; k++) s += B[k][i] * A[k][j]; R[i].push(s); } }
    return R;
  }

  var api = { makeNet: makeNet, rotationToX: rotationToX, rotationOnto: rotationOnto, apply: apply };
  if (typeof module !== "undefined" && module.exports) module.exports = api; else root.HarCore = api;
})(this);
