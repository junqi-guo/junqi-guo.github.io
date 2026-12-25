/* Small recurrent-network library for the Studio's M7 demos: vanilla RNN, LSTM and GRU cells with
 * hand-written forward pass and backpropagation through time, a dense output layer, softmax
 * cross-entropy, Adam / SGD and global-norm gradient clipping.
 * Self-written for the Hands-on AI & STEM Teaching Studio. Licence: MIT.
 *
 * The equations, gate order and parameter shapes are exactly those of torch.nn.RNN (tanh), torch.nn.LSTM
 * (gates i, f, g, o) and torch.nn.GRU (gates r, z, n), so weights can be copied between the two and every
 * gradient can be checked against PyTorch autograd (see the build notes in NOTICE.txt).
 * Matrices are row-major Float64Arrays; an input x is either an integer (a one-hot index) or an array.
 */
(function (root) {
  "use strict";

  function rng(seed) {   // mulberry32
    var a = seed >>> 0;
    return function () {
      a = (a + 0x6D2B79F5) >>> 0;
      var t = a;
      t = Math.imul(t ^ (t >>> 15), t | 1);
      t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  }
  function gauss(r) { var u = 1 - r(), v = r(); return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v); }
  function sigmoid(z) { return z >= 0 ? 1 / (1 + Math.exp(-z)) : Math.exp(z) / (1 + Math.exp(z)); }
  function uniform(n, bound, r) { var a = new Float64Array(n); for (var i = 0; i < n; i++) a[i] = (2 * r() - 1) * bound; return a; }

  var GATES = { rnn: 1, lstm: 4, gru: 3 };

  /* A recurrent cell with PyTorch's initialisation U(-1/sqrt(H), 1/sqrt(H)). */
  function makeCell(type, nIn, nH, seed) {
    var G = GATES[type];
    if (!G) throw new Error("unknown cell type " + type);
    var r = rng(seed || 1), k = 1 / Math.sqrt(nH);
    return { type: type, nIn: nIn, nH: nH, G: G, p: {
      Wih: uniform(G * nH * nIn, k, r), Whh: uniform(G * nH * nH, k, r), bih: uniform(G * nH, k, r), bhh: uniform(G * nH, k, r) } };
  }

  /* A dense layer y = W h + b with PyTorch's default initialisation bound 1/sqrt(fan_in). */
  function makeDense(nIn, nOut, seed) {
    var r = rng(seed || 2), k = 1 / Math.sqrt(nIn);
    return { nIn: nIn, nOut: nOut, p: { W: uniform(nOut * nIn, k, r), b: uniform(nOut, k, r) } };
  }

  function zeros(n) { return new Float64Array(n); }

  // out[0..rows) = M x (+ out), x one-hot index or vector; M has `cols` columns
  function matvecIn(M, rows, cols, x, out) {
    var i, j, s;
    if (typeof x === "number") { for (i = 0; i < rows; i++) out[i] += M[i * cols + x]; return out; }
    for (i = 0; i < rows; i++) { s = 0; for (j = 0; j < cols; j++) s += M[i * cols + j] * x[j]; out[i] += s; }
    return out;
  }

  /* Run a cell over xs (array of inputs). state: {h, c} or null. Returns a cache for backward(). */
  function cellForward(cell, xs, state) {
    var H = cell.nH, G = cell.G, I = cell.nIn, P = cell.p, T = xs.length;
    var h = state && state.h ? Float64Array.from(state.h) : zeros(H);
    var c = state && state.c ? Float64Array.from(state.c) : zeros(H);
    var steps = [];
    for (var t = 0; t < T; t++) {
      var ax = Float64Array.from(P.bih), ah = Float64Array.from(P.bhh);
      matvecIn(P.Wih, G * H, I, xs[t], ax);
      matvecIn(P.Whh, G * H, H, h, ah);
      var s = { x: xs[t], hp: h, cp: c, ax: ax, ah: ah }, j, hn = zeros(H);
      if (cell.type === "rnn") {
        for (j = 0; j < H; j++) hn[j] = Math.tanh(ax[j] + ah[j]);
      } else if (cell.type === "lstm") {
        var gi = zeros(H), gf = zeros(H), gg = zeros(H), go = zeros(H), cn = zeros(H);
        for (j = 0; j < H; j++) {
          gi[j] = sigmoid(ax[j] + ah[j]);
          gf[j] = sigmoid(ax[H + j] + ah[H + j]);
          gg[j] = Math.tanh(ax[2 * H + j] + ah[2 * H + j]);
          go[j] = sigmoid(ax[3 * H + j] + ah[3 * H + j]);
          cn[j] = gf[j] * c[j] + gi[j] * gg[j];
          hn[j] = go[j] * Math.tanh(cn[j]);
        }
        s.i = gi; s.f = gf; s.g = gg; s.o = go; s.c = cn; c = cn;
      } else {   // gru
        var gr = zeros(H), gz = zeros(H), gn = zeros(H);
        for (j = 0; j < H; j++) {
          gr[j] = sigmoid(ax[j] + ah[j]);
          gz[j] = sigmoid(ax[H + j] + ah[H + j]);
          gn[j] = Math.tanh(ax[2 * H + j] + gr[j] * ah[2 * H + j]);
          hn[j] = (1 - gz[j]) * gn[j] + gz[j] * h[j];
        }
        s.r = gr; s.z = gz; s.n = gn;
      }
      s.h = hn; h = hn;
      steps.push(s);
    }
    return { cell: cell, steps: steps, h: h, c: c };
  }

  function zeroGrads(p) { var g = {}; for (var k in p) g[k] = zeros(p[k].length); return g; }

  /* Backpropagation through time. dhs[t]: dLoss/dh_t coming from the outputs at step t (array or null).
   * Returns parameter gradients, the gradient for the initial state, and |dL/dh_t| for every step
   * (the total gradient reaching h_t, i.e. what BPTT carries back). */
  function cellBackward(cache, dhs, grads) {
    var cell = cache.cell, H = cell.nH, G = cell.G, I = cell.nIn, P = cell.p, steps = cache.steps, T = steps.length;
    var g = grads || zeroGrads(P);
    var dhNext = zeros(H), dcNext = zeros(H), norms = new Array(T), j, k, t;
    for (t = T - 1; t >= 0; t--) {
      var s = steps[t], dh = zeros(H), n2 = 0;
      for (j = 0; j < H; j++) { dh[j] = dhNext[j] + (dhs && dhs[t] ? dhs[t][j] : 0); n2 += dh[j] * dh[j]; }
      norms[t] = Math.sqrt(n2);
      var dax = zeros(G * H), dah = zeros(G * H), dhpDirect = null;
      if (cell.type === "rnn") {
        for (j = 0; j < H; j++) { dax[j] = dh[j] * (1 - s.h[j] * s.h[j]); dah[j] = dax[j]; }
      } else if (cell.type === "lstm") {
        var dc = zeros(H);
        for (j = 0; j < H; j++) {
          var tc = Math.tanh(s.c[j]);
          var dO = dh[j] * tc;
          dc[j] = dh[j] * s.o[j] * (1 - tc * tc) + dcNext[j];
          var dI = dc[j] * s.g[j], dG = dc[j] * s.i[j], dF = dc[j] * s.cp[j];
          dcNext[j] = dc[j] * s.f[j];
          dax[j] = dI * s.i[j] * (1 - s.i[j]);
          dax[H + j] = dF * s.f[j] * (1 - s.f[j]);
          dax[2 * H + j] = dG * (1 - s.g[j] * s.g[j]);
          dax[3 * H + j] = dO * s.o[j] * (1 - s.o[j]);
        }
        for (k = 0; k < G * H; k++) dah[k] = dax[k];
      } else {   // gru
        dhpDirect = zeros(H);
        for (j = 0; j < H; j++) {
          var dn = dh[j] * (1 - s.z[j]), dz = dh[j] * (s.hp[j] - s.n[j]);
          dhpDirect[j] = dh[j] * s.z[j];
          var dan = dn * (1 - s.n[j] * s.n[j]);
          var dr = dan * s.ah[2 * H + j];
          var dzr = dr * s.r[j] * (1 - s.r[j]), dzz = dz * s.z[j] * (1 - s.z[j]);
          dax[j] = dzr; dax[H + j] = dzz; dax[2 * H + j] = dan;
          dah[j] = dzr; dah[H + j] = dzz; dah[2 * H + j] = dan * s.r[j];
        }
      }
      // parameter gradients
      for (k = 0; k < G * H; k++) {
        g.bih[k] += dax[k]; g.bhh[k] += dah[k];
        if (typeof s.x === "number") g.Wih[k * I + s.x] += dax[k];
        else for (j = 0; j < I; j++) g.Wih[k * I + j] += dax[k] * s.x[j];
        if (dah[k] !== 0) for (j = 0; j < H; j++) g.Whh[k * H + j] += dah[k] * s.hp[j];
      }
      // gradient flowing to h_{t-1}
      var nh = zeros(H);
      for (k = 0; k < G * H; k++) { var d = dah[k]; if (d !== 0) for (j = 0; j < H; j++) nh[j] += P.Whh[k * H + j] * d; }
      if (dhpDirect) for (j = 0; j < H; j++) nh[j] += dhpDirect[j];
      dhNext = nh;
    }
    return { grads: g, dh0: dhNext, dc0: dcNext, dhNorms: norms };
  }

  function denseForward(layer, h) {
    var y = Float64Array.from(layer.p.b);
    return matvecIn(layer.p.W, layer.nOut, layer.nIn, h, y);
  }
  /* accumulates parameter gradients into g and returns dL/dh */
  function denseBackward(layer, h, dy, g) {
    var nI = layer.nIn, nO = layer.nOut, W = layer.p.W, dh = zeros(nI), i, j;
    for (i = 0; i < nO; i++) {
      g.b[i] += dy[i];
      for (j = 0; j < nI; j++) { g.W[i * nI + j] += dy[i] * h[j]; dh[j] += W[i * nI + j] * dy[i]; }
    }
    return dh;
  }

  function softmax(z, temperature) {
    var T = temperature || 1, m = -Infinity, i, p = zeros(z.length), s = 0;
    for (i = 0; i < z.length; i++) m = Math.max(m, z[i] / T);
    for (i = 0; i < z.length; i++) { p[i] = Math.exp(z[i] / T - m); s += p[i]; }
    for (i = 0; i < z.length; i++) p[i] /= s;
    return p;
  }
  /* cross-entropy of logits z against class y; returns {loss, dz, p} */
  function crossEntropy(z, y) {
    var p = softmax(z), dz = Float64Array.from(p);
    dz[y] -= 1;
    return { loss: -Math.log(Math.max(p[y], 1e-300)), dz: dz, p: p };
  }
  function sample(p, r) { var u = r(), s = 0; for (var i = 0; i < p.length; i++) { s += p[i]; if (u < s) return i; } return p.length - 1; }

  /* gradients of several parameter groups: [{p, g}] */
  function gradNorm(groups) {
    var s = 0;
    groups.forEach(function (gr) { for (var k in gr.g) { var a = gr.g[k]; for (var i = 0; i < a.length; i++) s += a[i] * a[i]; } });
    return Math.sqrt(s);
  }
  /* like torch.nn.utils.clip_grad_norm_: returns the norm before clipping */
  function clipGrads(groups, maxNorm) {
    var n = gradNorm(groups);
    if (maxNorm > 0 && n > maxNorm) {
      var f = maxNorm / (n + 1e-6);
      groups.forEach(function (gr) { for (var k in gr.g) { var a = gr.g[k]; for (var i = 0; i < a.length; i++) a[i] *= f; } });
    }
    return n;
  }

  /* torch.optim.Adam (no weight decay) */
  function Adam(groups, lr, beta1, beta2, eps) {
    this.lr = lr; this.b1 = beta1 || 0.9; this.b2 = beta2 || 0.999; this.eps = eps || 1e-8; this.t = 0;
    this.m = groups.map(function (gr) { return zeroGrads(gr.p); });
    this.v = groups.map(function (gr) { return zeroGrads(gr.p); });
  }
  Adam.prototype.step = function (groups) {
    this.t++;
    var b1 = this.b1, b2 = this.b2, c1 = 1 - Math.pow(b1, this.t), c2 = 1 - Math.pow(b2, this.t), lr = this.lr, eps = this.eps, self = this;
    groups.forEach(function (gr, gi) {
      for (var k in gr.p) {
        var p = gr.p[k], g = gr.g[k], m = self.m[gi][k], v = self.v[gi][k];
        for (var i = 0; i < p.length; i++) {
          m[i] = b1 * m[i] + (1 - b1) * g[i];
          v[i] = b2 * v[i] + (1 - b2) * g[i] * g[i];
          p[i] -= lr * (m[i] / c1) / (Math.sqrt(v[i] / c2) + eps);
        }
      }
    });
  };
  function sgdStep(groups, lr) {
    groups.forEach(function (gr) { for (var k in gr.p) { var p = gr.p[k], g = gr.g[k]; for (var i = 0; i < p.length; i++) p[i] -= lr * g[i]; } });
  }

  var API = { rng: rng, gauss: gauss, sigmoid: sigmoid, makeCell: makeCell, makeDense: makeDense, cellForward: cellForward,
    cellBackward: cellBackward, zeroGrads: zeroGrads, denseForward: denseForward, denseBackward: denseBackward, softmax: softmax,
    crossEntropy: crossEntropy, sample: sample, gradNorm: gradNorm, clipGrads: clipGrads, Adam: Adam, sgdStep: sgdStep, GATES: GATES };
  if (typeof module !== "undefined" && module.exports) module.exports = API;
  else root.StudioRNN = API;
})(typeof window !== "undefined" ? window : this);
