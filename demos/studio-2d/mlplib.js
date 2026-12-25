/* Fully connected networks (Linear + ReLU / sigmoid / identity) with hand-written backpropagation,
 * binary cross-entropy and Adam, for the Studio's autoencoder page.
 * Self-written for the Hands-on AI & STEM Teaching Studio. Licence: MIT.
 * Layers match torch.nn.Linear (W is [out, in], row-major); the default initialisation is PyTorch's
 * (uniform bounds 1/sqrt(fan_in)). Gradients, BCELoss (mean) and Adam were checked against PyTorch.
 */
(function (root) {
  "use strict";
  function rng(seed) {
    var a = seed >>> 0;
    return function () { a = (a + 0x6D2B79F5) >>> 0; var t = a; t = Math.imul(t ^ (t >>> 15), t | 1); t ^= t + Math.imul(t ^ (t >>> 7), t | 61); return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
  }

  /* sizes: [784, 256, 2]; acts: one per layer: "relu", "sigmoid" or "none" */
  function makeMLP(sizes, acts, seed) {
    var r = rng(seed || 1), layers = [];
    for (var i = 0; i < sizes.length - 1; i++) {
      var nIn = sizes[i], nOut = sizes[i + 1], k = 1 / Math.sqrt(nIn), W = new Float32Array(nIn * nOut), b = new Float32Array(nOut);
      for (var j = 0; j < W.length; j++) W[j] = (2 * r() - 1) * k;
      for (j = 0; j < nOut; j++) b[j] = (2 * r() - 1) * k;
      layers.push({ nIn: nIn, nOut: nOut, W: W, b: b, act: acts[i] });
    }
    return { sizes: sizes, layers: layers };
  }
  /* load weights from a Float32Array laid out as W, b, W, b ... (torch order) */
  function loadMLP(sizes, acts, flat, offset) {
    var net = makeMLP(sizes, acts, 1), o = offset || 0;
    net.layers.forEach(function (L) { L.W = flat.subarray(o, o + L.W.length); o += L.W.length; L.b = flat.subarray(o, o + L.b.length); o += L.b.length; });
    net.end = o;
    return net;
  }

  /* forward one example; returns the list of activations [x, a1, a2, ...] */
  function forward(net, x) {
    var acts = [x];
    net.layers.forEach(function (L) {
      var a = acts[acts.length - 1], z = new Float32Array(L.nOut), W = L.W, n = L.nIn;
      for (var i = 0; i < L.nOut; i++) {
        var s = L.b[i], row = i * n;
        for (var j = 0; j < n; j++) s += W[row + j] * a[j];
        z[i] = L.act === "relu" ? (s > 0 ? s : 0) : L.act === "sigmoid" ? 1 / (1 + Math.exp(-s)) : s;
      }
      acts.push(z);
    });
    return acts;
  }
  function output(net, x) { var a = forward(net, x); return a[a.length - 1]; }

  function zeroGrads(net) { return net.layers.map(function (L) { return { W: new Float32Array(L.W.length), b: new Float32Array(L.b.length) }; }); }

  /* backward from dL/d(output activation) (or, if the last layer is sigmoid and `fromLogit` is set, dL/d(pre-activation)) */
  function backward(net, acts, dOut, grads, fromLogit) {
    var d = dOut;
    for (var l = net.layers.length - 1; l >= 0; l--) {
      var L = net.layers[l], a = acts[l + 1], ain = acts[l], dz = new Float32Array(L.nOut), i, j;
      for (i = 0; i < L.nOut; i++) {
        if (L.act === "relu") dz[i] = a[i] > 0 ? d[i] : 0;
        else if (L.act === "sigmoid") dz[i] = (l === net.layers.length - 1 && fromLogit) ? d[i] : d[i] * a[i] * (1 - a[i]);
        else dz[i] = d[i];
      }
      var g = grads[l], n = L.nIn, dIn = new Float32Array(n);
      for (i = 0; i < L.nOut; i++) {
        var di = dz[i]; if (di === 0) continue;
        g.b[i] += di;
        var row = i * n;
        for (j = 0; j < n; j++) { g.W[row + j] += di * ain[j]; dIn[j] += L.W[row + j] * di; }
      }
      d = dIn;
    }
    return d;
  }

  /* autoencoder step on a batch: BCE (mean over pixels and examples, as nn.BCELoss) of decoder(encoder(x)) vs target */
  function aeLossGrad(enc, dec, inputs, targets, gEnc, gDec) {
    var loss = 0, N = inputs.length, P = targets[0].length;
    for (var k = 0; k < N; k++) {
      var ae = forward(enc, inputs[k]), ad = forward(dec, ae[ae.length - 1]), y = ad[ad.length - 1], t = targets[k], dy = new Float32Array(P);
      for (var i = 0; i < P; i++) {
        var p = Math.min(Math.max(y[i], 1e-12), 1 - 1e-12);
        loss -= t[i] * Math.log(p) + (1 - t[i]) * Math.log(1 - p);
        dy[i] = (y[i] - t[i]) / (N * P);   // dL/dz for sigmoid output with BCE
      }
      var dz = backward(dec, ad, dy, gDec, true);
      backward(enc, ae, dz, gEnc, false);
    }
    return loss / (N * P);
  }

  function Adam(nets, lr) {
    this.lr = lr; this.t = 0;
    this.m = nets.map(zeroGrads); this.v = nets.map(zeroGrads);
  }
  Adam.prototype.step = function (nets, grads) {
    this.t++;
    var b1 = 0.9, b2 = 0.999, c1 = 1 - Math.pow(b1, this.t), c2 = 1 - Math.pow(b2, this.t), lr = this.lr, self = this;
    nets.forEach(function (net, ni) {
      net.layers.forEach(function (L, li) {
        ["W", "b"].forEach(function (key) {
          var p = L[key], g = grads[ni][li][key], m = self.m[ni][li][key], v = self.v[ni][li][key];
          for (var i = 0; i < p.length; i++) {
            m[i] = b1 * m[i] + (1 - b1) * g[i]; v[i] = b2 * v[i] + (1 - b2) * g[i] * g[i];
            p[i] -= lr * (m[i] / c1) / (Math.sqrt(v[i] / c2) + 1e-8);
          }
        });
      });
    });
  };

  var API = { rng: rng, makeMLP: makeMLP, loadMLP: loadMLP, forward: forward, output: output, zeroGrads: zeroGrads, backward: backward, aeLossGrad: aeLossGrad, Adam: Adam };
  if (typeof module !== "undefined" && module.exports) module.exports = API;
  else root.StudioMLP = API;
})(typeof window !== "undefined" ? window : this);
