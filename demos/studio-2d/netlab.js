/* A small neural-network training lab: a multilayer perceptron trained in the browser, with its forward and
 * backward passes written out by hand. Initialisation, BatchNorm / LayerNorm, residual connections, learning-rate
 * schedules, momentum SGD, input-noise augmentation and early stopping.
 * Self-written for the Hands-on AI & STEM Teaching Studio. Licence: MIT.
 * Works with mouse and touch, needs no keyboard, reads presets from the URL hash, e.g.
 *   netlab.html#exp=init&init=xavier&act=tanh&depth=10
 * Model: 2 inputs → D hidden blocks of width H → 1 logit.  Block l: z = W h + b → [BatchNorm | LayerNorm] → act
 *   → h' = act (or h + act with a residual connection, blocks 2..D).  Loss: binary cross-entropy on the logit.
 * Optimiser: SGD with momentum as in PyTorch (buf = μ·buf + g; p −= lr·buf).
 */
(function () {
  "use strict";
  var EPS = 1e-5, BN_MOM = 0.1;

  function rng(seed) {
    var s = seed >>> 0;
    return function () {
      s = (s + 0x6D2B79F5) >>> 0; var t = s;
      t = Math.imul(t ^ (t >>> 15), t | 1); t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  }
  function gauss(r) { var u = 1 - r(), v = r(); return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v); }

  /* ---------- data ---------- */
  var DATA = {
    circle: { label: "Disc inside a ring", make: function (r, n, noise) {
      var X = [], y = [];
      for (var i = 0; i < n; i++) {
        var c = i % 2, a = 2 * Math.PI * r(), rad = c ? 0.5 * Math.sqrt(r()) : 0.7 + 0.3 * r();
        X.push([rad * Math.cos(a) + noise * gauss(r), rad * Math.sin(a) + noise * gauss(r)]); y.push(c);
      }
      return { X: X, y: y };
    } },
    spiral: { label: "Two spirals", make: function (r, n, noise) {
      var X = [], y = [];
      for (var i = 0; i < n; i++) {
        var c = i % 2, t = 0.25 + 2.6 * r(), a = 2.0 * t + c * Math.PI, rad = t / 2.85;
        X.push([rad * Math.cos(a) + noise * gauss(r), rad * Math.sin(a) + noise * gauss(r)]); y.push(c);
      }
      return { X: X, y: y };
    } },
    xor: { label: "XOR (four corners)", make: function (r, n, noise) {
      var X = [], y = [];
      for (var i = 0; i < n; i++) {
        var a = 2 * r() - 1, b = 2 * r() - 1; if (Math.abs(a) < 0.08) a += a < 0 ? -0.08 : 0.08; if (Math.abs(b) < 0.08) b += b < 0 ? -0.08 : 0.08;
        X.push([a + noise * gauss(r), b + noise * gauss(r)]); y.push(a * b > 0 ? 1 : 0);
      }
      return { X: X, y: y };
    } }
  };
  function makeData(cfg) {
    var r = rng(1000 + cfg.dataSeed), D = DATA[cfg.data];
    var tr = D.make(r, cfg.ntrain, cfg.dataNoise), va = D.make(r, 400, cfg.dataNoise);
    // label noise on the training set only
    var rf = rng(77 + cfg.dataSeed);
    for (var i = 0; i < tr.y.length; i++) if (rf() < cfg.flip) tr.y[i] = 1 - tr.y[i];
    return { tr: tr, va: va };
  }

  /* ---------- the network ---------- */
  function initStd(scheme, fin, fout) {
    switch (scheme) {
      case "zeros": return 0;
      case "small": return 0.01;
      case "xavier": return Math.sqrt(2 / (fin + fout));
      case "he": return Math.sqrt(2 / fin);
      case "large": return 1;
    }
    return 0.1;
  }
  function makeNet(cfg) {
    var r = rng(5000 + cfg.initSeed), L = [], fin = 2;
    for (var l = 0; l < cfg.depth; l++) {
      var n = cfg.width, W = new Float64Array(n * fin), sd = initStd(cfg.init, fin, n);
      for (var k = 0; k < W.length; k++) W[k] = sd * gauss(r);
      var B = { inn: fin, out: n, W: W, b: new Float64Array(n) };
      if (cfg.norm !== "none") { B.g = new Float64Array(n).fill(1); B.be = new Float64Array(n); }
      if (cfg.norm === "bn") { B.rm = new Float64Array(n); B.rv = new Float64Array(n).fill(1); }
      L.push(B); fin = n;
    }
    var Wo = new Float64Array(fin), so = initStd(cfg.init, fin, 1);
    for (var j = 0; j < fin; j++) Wo[j] = so * gauss(r);
    var net = { cfg: cfg, L: L, Wo: Wo, bo: new Float64Array(1) };
    net.params = paramList(net); net.buf = net.params.map(function (p) { return new Float64Array(p.length); }); net.started = false;
    return net;
  }
  function paramList(net) {
    var P = [];
    net.L.forEach(function (B) { P.push(B.W, B.b); if (B.g) P.push(B.g, B.be); });
    P.push(net.Wo, net.bo); return P;
  }
  function act(name, z) { return name === "tanh" ? Math.tanh(z) : name === "relu" ? (z > 0 ? z : 0) : name === "sigmoid" ? 1 / (1 + Math.exp(-z)) : z; }
  function dact(name, z, a) { return name === "tanh" ? 1 - a * a : name === "relu" ? (z > 0 ? 1 : 0) : name === "sigmoid" ? a * (1 - a) : 1; }

  // mode: "train" (batch statistics, update running stats), "probe" (batch statistics, no update), "eval" (running stats)
  function forward(net, X, mode) {
    var cfg = net.cfg, Bn = X.length, h = new Float64Array(Bn * 2), caches = [];
    for (var i = 0; i < Bn; i++) { h[2 * i] = X[i][0]; h[2 * i + 1] = X[i][1]; }
    for (var l = 0; l < net.L.length; l++) {
      var B = net.L[l], n = B.out, m = B.inn, z = new Float64Array(Bn * n);
      for (i = 0; i < Bn; i++) for (var o = 0; o < n; o++) {
        var t = B.b[o], wo = o * m, ho = i * m; for (var k = 0; k < m; k++) t += B.W[wo + k] * h[ho + k]; z[i * n + o] = t;
      }
      var c = { hin: h, z: z }, u = z;
      if (cfg.norm === "bn") {
        var xh = new Float64Array(Bn * n), mu = new Float64Array(n), va = new Float64Array(n), inv = new Float64Array(n);
        for (o = 0; o < n; o++) {
          var mm, vv;
          if (mode === "eval") { mm = B.rm[o]; vv = B.rv[o]; }
          else {
            mm = 0; for (i = 0; i < Bn; i++) mm += z[i * n + o]; mm /= Bn;
            vv = 0; for (i = 0; i < Bn; i++) { var d = z[i * n + o] - mm; vv += d * d; } vv /= Bn;
            if (mode === "train") { B.rm[o] = (1 - BN_MOM) * B.rm[o] + BN_MOM * mm; B.rv[o] = (1 - BN_MOM) * B.rv[o] + BN_MOM * vv * Bn / (Bn - 1); }
          }
          mu[o] = mm; va[o] = vv; inv[o] = 1 / Math.sqrt(vv + EPS);
          for (i = 0; i < Bn; i++) xh[i * n + o] = (z[i * n + o] - mm) * inv[o];
        }
        u = new Float64Array(Bn * n); for (i = 0; i < Bn; i++) for (o = 0; o < n; o++) u[i * n + o] = B.g[o] * xh[i * n + o] + B.be[o];
        c.xh = xh; c.mu = mu; c.va = va; c.inv = inv;
      } else if (cfg.norm === "ln") {
        var xl = new Float64Array(Bn * n), invl = new Float64Array(Bn), mul = new Float64Array(Bn), val = new Float64Array(Bn);
        for (i = 0; i < Bn; i++) {
          var s1 = 0; for (o = 0; o < n; o++) s1 += z[i * n + o]; s1 /= n;
          var s2 = 0; for (o = 0; o < n; o++) { var e = z[i * n + o] - s1; s2 += e * e; } s2 /= n;
          mul[i] = s1; val[i] = s2; invl[i] = 1 / Math.sqrt(s2 + EPS);
          for (o = 0; o < n; o++) xl[i * n + o] = (z[i * n + o] - s1) * invl[i];
        }
        u = new Float64Array(Bn * n); for (i = 0; i < Bn; i++) for (o = 0; o < n; o++) u[i * n + o] = B.g[o] * xl[i * n + o] + B.be[o];
        c.xh = xl; c.invl = invl; c.mu = mul; c.va = val;
      }
      var a = new Float64Array(Bn * n); for (k = 0; k < a.length; k++) a[k] = act(cfg.act, u[k]);
      c.u = u; c.a = a;
      var res = cfg.residual && l > 0 && m === n, hn = a;
      if (res) { hn = new Float64Array(Bn * n); for (k = 0; k < hn.length; k++) hn[k] = h[k] + a[k]; }
      c.res = res; c.hout = hn; caches.push(c); h = hn;
    }
    var H = net.L.length ? net.L[net.L.length - 1].out : 2, logit = new Float64Array(Bn);
    for (i = 0; i < Bn; i++) { var tt = net.bo[0]; for (k = 0; k < H; k++) tt += net.Wo[k] * h[i * H + k]; logit[i] = tt; }
    return { caches: caches, h: h, logit: logit, Bn: Bn };
  }
  function bce(logit, y) { var s = 0; for (var i = 0; i < logit.length; i++) { var z = logit[i]; s += Math.max(z, 0) - z * y[i] + Math.log(1 + Math.exp(-Math.abs(z))); } return s / logit.length; }
  function accuracy(logit, y) { var c = 0; for (var i = 0; i < logit.length; i++) c += ((logit[i] > 0 ? 1 : 0) === y[i]) ? 1 : 0; return c / logit.length; }

  // gradients of the mean BCE loss, same order as net.params
  function backward(net, F, y) {
    var cfg = net.cfg, Bn = F.Bn, H = net.Wo.length, dl = new Float64Array(Bn);
    for (var i = 0; i < Bn; i++) dl[i] = (1 / (1 + Math.exp(-F.logit[i])) - y[i]) / Bn;
    var dWo = new Float64Array(H), dbo = new Float64Array(1), dh = new Float64Array(Bn * H);
    for (i = 0; i < Bn; i++) { dbo[0] += dl[i]; for (var k = 0; k < H; k++) { dWo[k] += dl[i] * F.h[i * H + k]; dh[i * H + k] = dl[i] * net.Wo[k]; } }
    var grads = [];
    for (var l = net.L.length - 1; l >= 0; l--) {
      var B = net.L[l], c = F.caches[l], n = B.out, m = B.inn, du = new Float64Array(Bn * n);
      for (k = 0; k < du.length; k++) du[k] = dh[k] * dact(cfg.act, c.u[k], c.a[k]);
      var dz = du, dg = null, dbe = null, o;
      if (cfg.norm === "bn") {
        dg = new Float64Array(n); dbe = new Float64Array(n); dz = new Float64Array(Bn * n);
        for (o = 0; o < n; o++) {
          var sdx = 0, sdxx = 0;
          for (i = 0; i < Bn; i++) { var g = du[i * n + o]; dg[o] += g * c.xh[i * n + o]; dbe[o] += g; var dx = g * B.g[o]; sdx += dx; sdxx += dx * c.xh[i * n + o]; }
          for (i = 0; i < Bn; i++) { var dxi = du[i * n + o] * B.g[o]; dz[i * n + o] = c.inv[o] / Bn * (Bn * dxi - sdx - c.xh[i * n + o] * sdxx); }
        }
      } else if (cfg.norm === "ln") {
        dg = new Float64Array(n); dbe = new Float64Array(n); dz = new Float64Array(Bn * n);
        for (i = 0; i < Bn; i++) {
          var sa = 0, sb = 0;
          for (o = 0; o < n; o++) { var gg = du[i * n + o]; dg[o] += gg * c.xh[i * n + o]; dbe[o] += gg; var dxx = gg * B.g[o]; sa += dxx; sb += dxx * c.xh[i * n + o]; }
          for (o = 0; o < n; o++) { var d2 = du[i * n + o] * B.g[o]; dz[i * n + o] = c.invl[i] / n * (n * d2 - sa - c.xh[i * n + o] * sb); }
        }
      }
      var dW = new Float64Array(n * m), db = new Float64Array(n), dhin = new Float64Array(Bn * m);
      for (i = 0; i < Bn; i++) for (o = 0; o < n; o++) {
        var q = dz[i * n + o]; if (q === 0) continue; db[o] += q;
        var wo = o * m, ho = i * m; for (k = 0; k < m; k++) { dW[wo + k] += q * c.hin[ho + k]; dhin[ho + k] += q * B.W[wo + k]; }
      }
      if (c.res) for (k = 0; k < dhin.length; k++) dhin[k] += dh[k];
      grads.unshift(dg ? [dW, db, dg, dbe] : [dW, db]);
      dh = dhin;
    }
    var flat = []; grads.forEach(function (g) { g.forEach(function (x) { flat.push(x); }); }); flat.push(dWo, dbo);
    return flat;
  }

  /* ---------- learning-rate schedules (per step t = 0 … T−1) ---------- */
  function lrAt(cfg, t, T) {
    var lr = cfg.lr, W = Math.round(cfg.warm * T);
    switch (cfg.sched) {
      case "step": return lr * Math.pow(0.1, (t >= Math.floor(T / 2) ? 1 : 0) + (t >= Math.floor(3 * T / 4) ? 1 : 0));
      case "cosine": return lr * (1 + Math.cos(Math.PI * t / T)) / 2;
      case "warmcos":
        if (t < W) return lr * (0.01 + 0.99 * t / W);
        return lr * (1 + Math.cos(Math.PI * (t - W) / (T - W))) / 2;
    }
    return lr;
  }

  /* ---------- a training run (deterministic given the configuration) ---------- */
  function Trainer(cfg) {
    this.cfg = cfg; this.data = makeData(cfg); this.net = makeNet(cfg);
    this.spe = Math.ceil(cfg.ntrain / cfg.batch); this.T = this.spe * cfg.epochs;
    this.t = 0; this.epoch = 0; this.order = []; this.r = rng(9000 + cfg.initSeed); this.rn = rng(12000 + cfg.initSeed);
    this.hist = []; this.lrs = []; this.batchLoss = []; this.best = { loss: Infinity, epoch: 0, params: null }; this.stopped = false; this.wait = 0;
    this.record();
  }
  Trainer.prototype.shuffle = function () {
    var n = this.cfg.ntrain, o = []; for (var i = 0; i < n; i++) o.push(i);
    for (i = n - 1; i > 0; i--) { var j = Math.floor(this.r() * (i + 1)), t = o[i]; o[i] = o[j]; o[j] = t; }
    this.order = o;
  };
  Trainer.prototype.step = function () {
    if (this.t >= this.T || this.stopped) return false;
    var cfg = this.cfg, k = this.t % this.spe;
    if (k === 0) this.shuffle();
    var idx = this.order.slice(k * cfg.batch, (k + 1) * cfg.batch), X = [], y = [];
    for (var i = 0; i < idx.length; i++) {
      var p = this.data.tr.X[idx[i]];
      X.push(cfg.aug > 0 ? [p[0] + cfg.aug * gauss(this.rn), p[1] + cfg.aug * gauss(this.rn)] : [p[0], p[1]]);
      y.push(this.data.tr.y[idx[i]]);
    }
    if (cfg.norm === "bn" && X.length < 2) { this.t++; return true; }  // a batch of one cannot be batch-normalised (PyTorch refuses it too)
    var F = forward(this.net, X, "train"), g = backward(this.net, F, y), lr = lrAt(cfg, this.t, this.T), mu = cfg.mom, net = this.net;
    this.lastBatch = { idx: idx, X: X, y: y };
    this.batchLoss.push(bce(F.logit, y)); this.lrs.push(lr);
    for (var q = 0; q < net.params.length; q++) {
      var P = net.params[q], G = g[q], Bf = net.buf[q];
      for (var j = 0; j < P.length; j++) { Bf[j] = net.started ? mu * Bf[j] + G[j] : G[j]; P[j] -= lr * Bf[j]; }
    }
    net.started = true; this.t++;
    if (this.t % this.spe === 0) { this.epoch++; this.record(); }
    return true;
  };
  Trainer.prototype.evalSet = function (S) { var F = forward(this.net, S.X, "eval"); return { loss: bce(F.logit, S.y), acc: accuracy(F.logit, S.y) }; };
  Trainer.prototype.record = function () {
    var tr = this.evalSet(this.data.tr), va = this.evalSet(this.data.va), cfg = this.cfg;
    this.hist.push({ epoch: this.epoch, tr: tr.loss, va: va.loss, tra: tr.acc, vaa: va.acc });
    if (va.loss < this.best.loss - 1e-12) { this.best = { loss: va.loss, epoch: this.epoch, params: this.net.params.map(function (p) { return Float64Array.from(p); }), stats: this.snapStats() }; this.wait = 0; }
    else if (this.epoch > 0) { this.wait++; if (cfg.early && this.wait >= cfg.patience) this.stopped = true; }
  };
  Trainer.prototype.snapStats = function () { return this.net.L.map(function (B) { return B.rm ? [Float64Array.from(B.rm), Float64Array.from(B.rv)] : null; }); };
  Trainer.prototype.restoreBest = function () {
    var b = this.best; if (!b.params) return;
    var net = this.net; b.params.forEach(function (p, i) { net.params[i].set(p); });
    net.L.forEach(function (B, i) { if (b.stats[i]) { B.rm.set(b.stats[i][0]); B.rv.set(b.stats[i][1]); } });
  };
  // per-layer diagnostics on a probe batch (the first 256 validation points), batch statistics, no updates
  Trainer.prototype.probe = function () {
    var S = this.data.va, X = S.X.slice(0, 256), y = S.y.slice(0, 256), F = forward(this.net, X, "probe"), g = backward(this.net, F, y), out = [], q = 0;
    for (var l = 0; l < this.net.L.length; l++) {
      var gw = g[q], s = 0; for (var k = 0; k < gw.length; k++) s += gw[k] * gw[k];
      q += this.net.L[l].g ? 4 : 2;
      var a = F.caches[l].hout, m = 0, v = 0; for (k = 0; k < a.length; k++) m += a[k]; m /= a.length; for (k = 0; k < a.length; k++) v += (a[k] - m) * (a[k] - m);
      out.push({ act: F.caches[l].a, h: a, std: Math.sqrt(v / a.length), gnorm: Math.sqrt(s) });
    }
    return out;
  };

  var DEFAULTS = { data: "circle", ntrain: 200, dataNoise: 0.05, flip: 0, dataSeed: 1, depth: 3, width: 16, act: "tanh", init: "xavier",
    norm: "none", residual: false, batch: 32, lr: 0.1, mom: 0.9, sched: "constant", warm: 0.1, epochs: 60, aug: 0, early: false, patience: 10, initSeed: 1 };
  var EXPERIMENTS = {
    sched: { label: "E4.6 Learning-rate schedules", cfg: { data: "spiral", depth: 4, width: 24, act: "tanh", init: "xavier", lr: 0.3, mom: 0.9, sched: "constant", epochs: 80, batch: 32 } },
    init: { label: "E4.7 Weight initialisation", cfg: { data: "circle", depth: 10, width: 32, act: "tanh", init: "xavier", lr: 0.05, mom: 0.9, epochs: 40 } },
    norm: { label: "E4.8 BatchNorm / LayerNorm", cfg: { data: "spiral", depth: 8, width: 24, act: "relu", init: "he", norm: "bn", lr: 0.3, mom: 0.9, epochs: 60 } },
    early: { label: "E4.9 Augmentation & early stopping", cfg: { data: "circle", ntrain: 40, flip: 0.15, depth: 3, width: 32, act: "relu", init: "he", lr: 0.1, mom: 0.9, epochs: 300, batch: 8, early: false, patience: 20 } },
    resid: { label: "E4.10 Residual connections", cfg: { data: "spiral", depth: 20, width: 16, act: "tanh", init: "xavier", residual: true, lr: 0.02, mom: 0.9, epochs: 60 } }
  };

  var API = { rng: rng, gauss: gauss, DATA: DATA, makeData: makeData, makeNet: makeNet, forward: forward, backward: backward, bce: bce, lrAt: lrAt, Trainer: Trainer, DEFAULTS: DEFAULTS, EXPERIMENTS: EXPERIMENTS, initStd: initStd };
  if (typeof module !== "undefined" && module.exports) { module.exports = API; return; }

  /* ---------- the page ---------- */
  function readHash() {
    var out = {}; (location.hash || "").replace(/^#/, "").split("&").forEach(function (kv) { if (!kv) return; var p = kv.split("="); out[decodeURIComponent(p[0])] = decodeURIComponent(p[1] || ""); });
    return out;
  }
  function el(tag, attrs, parent, text) {
    var e = document.createElement(tag); for (var k in attrs || {}) e.setAttribute(k, attrs[k]);
    if (text != null) e.textContent = text; if (parent) parent.appendChild(e); return e;
  }
  function fmt(v, d) { if (!isFinite(v)) return String(v); var a = Math.abs(v); if (a !== 0 && (a < 1e-3 || a >= 1e5)) return v.toExponential(1); return v.toFixed(d === undefined ? 3 : d); }
  var COL = { tr: "#2563eb", va: "#e67e22", c0: "#e67e22", c1: "#2563eb" };

  window.NetLabDemo = function () {
    var hash = readHash(), root = document.getElementById("app");
    var exp = EXPERIMENTS[hash.exp] ? hash.exp : "init";
    var cfg = Object.assign({}, DEFAULTS, EXPERIMENTS[exp].cfg);
    var NUM = ["ntrain", "flip", "depth", "width", "batch", "lr", "mom", "warm", "epochs", "aug", "patience", "initSeed", "dataSeed", "dataNoise"];
    Object.keys(DEFAULTS).forEach(function (k) {
      if (hash[k] === undefined) return;
      if (typeof DEFAULTS[k] === "boolean") cfg[k] = hash[k] === "1" || hash[k] === "true";
      else if (NUM.indexOf(k) >= 0) { if (isFinite(+hash[k])) cfg[k] = +hash[k]; }
      else cfg[k] = hash[k];
    });
    var S = { tr: null, timer: null, frame: 0 };

    var wrap = el("div", { "class": "nl-wrap" }, root);
    var ctl = el("div", { "class": "nl-ctl" }, wrap);
    var view = el("div", { "class": "nl-view" }, wrap);

    function group(title) { var g = el("fieldset", { "class": "nl-group" }, ctl); el("legend", {}, g, title); return g; }
    function sel(g, label, key, opts) {
      var r = el("div", { "class": "s2d-row" }, g), id = "n-" + key; el("label", { "class": "s2d-label", "for": id }, r, label);
      var s = el("select", { id: id }, r); opts.forEach(function (o) { el("option", { value: String(o[0]) }, s, o[1]); });
      s.value = String(cfg[key]); s.addEventListener("change", function () { var v = s.value; cfg[key] = NUM.indexOf(key) >= 0 ? +v : v; reset(); }); return s;
    }
    function chk(g, label, key) {
      var r = el("div", { "class": "s2d-row" }, g), id = "n-" + key, c = el("input", { id: id, type: "checkbox" }, r); el("label", { "for": id }, r, " " + label);
      c.checked = !!cfg[key]; c.addEventListener("change", function () { cfg[key] = c.checked; reset(); }); return c;
    }
    var g1 = group("Data");
    sel(g1, "Dataset", "data", Object.keys(DATA).map(function (k) { return [k, DATA[k].label]; }));
    sel(g1, "Training points", "ntrain", [[20, "20"], [40, "40"], [100, "100"], [200, "200"], [400, "400"]]);
    sel(g1, "Wrong labels", "flip", [[0, "none"], [0.1, "10%"], [0.15, "15%"], [0.25, "25%"]]);
    var g2 = group("Network");
    sel(g2, "Hidden layers", "depth", [1, 2, 3, 4, 6, 8, 10, 15, 20].map(function (d) { return [d, String(d)]; }));
    sel(g2, "Width", "width", [4, 8, 16, 24, 32].map(function (d) { return [d, String(d)]; }));
    sel(g2, "Activation", "act", [["tanh", "tanh"], ["relu", "ReLU"], ["sigmoid", "sigmoid"], ["linear", "linear (none)"]]);
    sel(g2, "Initialisation", "init", [["zeros", "all zeros"], ["small", "too small: N(0, 0.01²)"], ["xavier", "Xavier: N(0, 2/(in+out))"], ["he", "He: N(0, 2/in)"], ["large", "too large: N(0, 1)"]]);
    sel(g2, "Normalisation", "norm", [["none", "none"], ["bn", "BatchNorm"], ["ln", "LayerNorm"]]);
    chk(g2, "Residual connections (h + f(h))", "residual");
    var g3 = group("Training");
    sel(g3, "Learning rate", "lr", [0.003, 0.01, 0.02, 0.05, 0.1, 0.3, 1, 3].map(function (d) { return [d, String(d)]; }));
    sel(g3, "Schedule", "sched", [["constant", "constant"], ["step", "step (×0.1 at 50% and 75%)"], ["cosine", "cosine"], ["warmcos", "warm-up + cosine"]]);
    sel(g3, "Momentum", "mom", [[0, "0 (plain SGD)"], [0.9, "0.9"]]);
    sel(g3, "Batch size", "batch", [[4, "4"], [8, "8"], [32, "32"], [128, "128"]]);
    sel(g3, "Epochs", "epochs", [20, 40, 60, 80, 150, 300].map(function (d) { return [d, String(d)]; }));
    sel(g3, "Input noise", "aug", [[0, "none"], [0.05, "σ = 0.05"], [0.1, "σ = 0.1"], [0.2, "σ = 0.2"]]);
    chk(g3, "Early stopping", "early");
    sel(g3, "Patience", "patience", [5, 10, 20, 40].map(function (d) { return [d, d + " epochs"]; }));
    var rb = el("div", { "class": "s2d-row nl-btns" }, ctl);
    var bRun = el("button", { type: "button", "class": "nl-run" }, rb, "Train");
    var bStep = el("button", { type: "button" }, rb, "One step");
    var bEp = el("button", { type: "button" }, rb, "One epoch");
    var bRe = el("button", { type: "button" }, rb, "Reset");
    var bSeed = el("button", { type: "button" }, rb, "New random start");
    var bBest = el("button", { type: "button" }, rb, "Restore best epoch");

    var status = el("div", { "class": "s2d-stats nl-status", "aria-live": "polite" }, view);
    var row1 = el("div", { "class": "nl-row" }, view);
    var b1 = el("div", { "class": "nl-box" }, row1); el("div", { "class": "nl-title" }, b1, "Data and decision boundary");
    var cData = el("canvas", { width: 300, height: 300, "class": "nl-cv nl-sq" }, b1);
    el("div", { "class": "s2d-hint" }, b1, "Filled: training points. Rings: first 100 validation points.");
    var b2 = el("div", { "class": "nl-box nl-grow" }, row1); el("div", { "class": "nl-title" }, b2, "Loss per epoch (log scale): training (blue), validation (orange)");
    var cLoss = el("canvas", { width: 460, height: 210, "class": "nl-cv" }, b2);
    el("div", { "class": "nl-title" }, b2, "Learning rate per step");
    var cLr = el("canvas", { width: 460, height: 90, "class": "nl-cv" }, b2);
    var b3 = el("div", { "class": "nl-box nl-full" }, view);
    el("div", { "class": "nl-title" }, b3, "Inside the network (256 validation points, current weights): each layer's outputs and the size of its weight gradient");
    var cLay = el("canvas", { width: 760, height: 300, "class": "nl-cv" }, b3);
    el("div", { "class": "s2d-hint" }, b3, "Left: histogram of the layer's outputs (std written beside it; values beyond the range go in the end bins). Right: ‖∂L/∂W‖ of the layer on a log scale — bars that shrink toward layer 1 mean vanishing gradients.");
    var bnBox = el("div", { "class": "s2d-panel nl-bn" }, view);

    function reset() { stop(); S.tr = new Trainer(Object.assign({}, cfg)); draw(true); }
    function stop() { if (S.timer) { cancelAnimationFrame(S.timer); S.timer = null; } bRun.textContent = "Train"; }
    function loop() {
      var tr = S.tr, n = Math.max(1, Math.round(tr.spe * Math.max(1, cfg.epochs / 100)));  // about an epoch per frame
      for (var i = 0; i < n; i++) if (!tr.step()) break;
      S.frame++; draw(S.frame % 3 === 0);
      if (tr.t >= tr.T || tr.stopped) { stop(); draw(true); return; }
      S.timer = requestAnimationFrame(loop);
    }
    bRun.addEventListener("click", function () { if (S.timer) { stop(); draw(true); return; } if (S.tr.t >= S.tr.T || S.tr.stopped) reset(); bRun.textContent = "Pause"; S.timer = requestAnimationFrame(loop); });
    bStep.addEventListener("click", function () { stop(); S.tr.step(); draw(true); });
    bEp.addEventListener("click", function () { stop(); for (var i = 0; i < S.tr.spe; i++) if (!S.tr.step()) break; draw(true); });
    bRe.addEventListener("click", reset);
    bSeed.addEventListener("click", function () { cfg.initSeed = cfg.initSeed % 997 + 1; reset(); });
    bBest.addEventListener("click", function () { stop(); S.tr.restoreBest(); S.restored = true; draw(true); });

    function plotLoss() {
      var c = cLoss.getContext("2d"), W = cLoss.width, H = cLoss.height, hist = S.tr.hist, L = 38, R = 8, T = 8, Bm = 22;
      c.clearRect(0, 0, W, H); c.font = "11px system-ui, sans-serif";
      var vals = []; hist.forEach(function (h) { if (isFinite(h.tr)) vals.push(h.tr); if (isFinite(h.va)) vals.push(h.va); });
      var lo = Math.log10(Math.max(1e-3, Math.min.apply(null, vals.concat([1])))), hi = Math.log10(Math.max.apply(null, vals.concat([0.8])));
      lo = Math.floor(lo * 2) / 2; hi = Math.ceil(hi * 2) / 2 + 0.01;
      var E = cfg.epochs, X = function (e) { return L + (W - L - R) * e / E; }, Y = function (v) { return T + (H - T - Bm) * (hi - Math.max(lo, Math.log10(Math.max(v, 1e-12)))) / (hi - lo); };
      c.strokeStyle = "#e4e7eb"; c.fillStyle = "#7b8794";
      for (var p = Math.ceil(lo * 2) / 2; p <= hi; p += 0.5) { var yy = Y(Math.pow(10, p)); c.beginPath(); c.moveTo(L, yy); c.lineTo(W - R, yy); c.stroke(); c.fillText(String(+Math.pow(10, p).toPrecision(1)), 2, yy + 4); }
      c.fillText("0", L - 3, H - 6); c.fillText("epoch " + E, W - R - 50, H - 6);
      [["tr", COL.tr], ["va", COL.va]].forEach(function (s) {
        c.strokeStyle = s[1]; c.lineWidth = 1.8; c.beginPath();
        hist.forEach(function (h, i) { var v = Math.min(h[s[0]], Math.pow(10, hi)); if (!isFinite(v)) return; if (i) c.lineTo(X(h.epoch), Y(v)); else c.moveTo(X(h.epoch), Y(v)); }); c.stroke();
      });
      var b = S.tr.best;
      if (b.params) { c.strokeStyle = "#16a34a"; c.setLineDash([4, 3]); c.lineWidth = 1.2; c.beginPath(); c.moveTo(X(b.epoch), T); c.lineTo(X(b.epoch), H - Bm); c.stroke(); c.setLineDash([]); c.fillStyle = "#16a34a"; c.fillText("best val. epoch " + b.epoch, Math.min(X(b.epoch) + 3, W - 110), T + 10); }
      if (S.tr.stopped) { var xe = X(S.tr.epoch); c.fillStyle = "#b91c1c"; c.fillText("early stop", Math.min(xe + 3, W - 60), T + 24); c.fillRect(xe - 1, T, 2, H - T - Bm); }
    }
    function plotLr() {
      var c = cLr.getContext("2d"), W = cLr.width, H = cLr.height, L = 38, R = 8, T = 6, Bm = 14, tr = S.tr, max = cfg.lr;
      c.clearRect(0, 0, W, H); c.font = "11px system-ui, sans-serif"; c.fillStyle = "#7b8794"; c.fillText(String(max), 2, T + 8); c.fillText("0", 2, H - Bm);
      c.strokeStyle = "#e4e7eb"; c.beginPath(); c.moveTo(L, H - Bm); c.lineTo(W - R, H - Bm); c.stroke();
      c.strokeStyle = "#cbd2d9"; c.lineWidth = 1; c.beginPath();
      for (var t = 0; t <= tr.T; t += Math.max(1, Math.floor(tr.T / 300))) { var x = L + (W - L - R) * t / tr.T, y = T + (H - T - Bm) * (1 - lrAt(cfg, Math.min(t, tr.T - 1), tr.T) / max); if (t) c.lineTo(x, y); else c.moveTo(x, y); } c.stroke();
      c.strokeStyle = "#7c3aed"; c.lineWidth = 2; c.beginPath();
      tr.lrs.forEach(function (v, i) { var x = L + (W - L - R) * i / tr.T, y = T + (H - T - Bm) * (1 - v / max); if (i) c.lineTo(x, y); else c.moveTo(x, y); }); c.stroke();
    }
    function plotData(full) {
      var c = cData.getContext("2d"), W = cData.width, net = S.tr.net, G = 50, s = W / G, ext = 1.25;
      if (full || !S.img) {
        var X = []; for (var i = 0; i < G; i++) for (var j = 0; j < G; j++) X.push([-ext + 2 * ext * (j + 0.5) / G, ext - 2 * ext * (i + 0.5) / G]);
        var F = forward(net, X, "eval"); S.img = F.logit;
      }
      for (i = 0; i < G; i++) for (j = 0; j < G; j++) {
        var z = S.img[i * G + j], p = isFinite(z) ? 1 / (1 + Math.exp(-z)) : 0.5, a = Math.abs(p - 0.5) * 0.9;
        c.fillStyle = p > 0.5 ? "rgba(37,99,235," + a + ")" : "rgba(230,126,34," + a + ")"; c.clearRect(j * s, i * s, s + 0.5, s + 0.5); c.fillRect(j * s, i * s, s + 0.5, s + 0.5);
      }
      var P = function (q) { return [(q[0] + ext) / (2 * ext) * W, (ext - q[1]) / (2 * ext) * W]; }, D = S.tr.data;
      D.va.X.slice(0, 100).forEach(function (q, k) { var pp = P(q); c.strokeStyle = D.va.y[k] ? COL.c1 : COL.c0; c.lineWidth = 1.2; c.beginPath(); c.arc(pp[0], pp[1], 3.2, 0, 7); c.stroke(); });
      D.tr.X.forEach(function (q, k) { var pp = P(q); c.fillStyle = D.tr.y[k] ? COL.c1 : COL.c0; c.strokeStyle = "#111"; c.lineWidth = 0.7; c.beginPath(); c.arc(pp[0], pp[1], 3.6, 0, 7); c.fill(); c.stroke(); });
    }
    function plotLayers() {
      var cw = Math.round(cLay.clientWidth || 760); cLay.width = Math.max(320, Math.min(900, cw));
      var pr = S.tr.probe(), n = pr.length, c = cLay.getContext("2d"), W = cLay.width, rowH = Math.max(14, Math.min(28, Math.floor(560 / Math.max(n, 1))));
      cLay.height = rowH * n + 26; var H = cLay.height;
      c.clearRect(0, 0, W, H); c.font = "11px system-ui, sans-serif";
      var hx = 52, hw = Math.round((W - 52) * 0.42), gx = hx + hw + 64, gw = W - gx - 8, lo = cfg.act === "tanh" ? -1 : cfg.act === "sigmoid" ? 0 : null;
      var absv = []; pr.forEach(function (p) { for (var k = 0; k < p.h.length; k += 3) if (isFinite(p.h[k])) absv.push(Math.abs(p.h[k])); });
      absv.sort(function (x, y) { return x - y; });
      var q99 = absv.length ? absv[Math.floor(0.99 * (absv.length - 1))] : 1;
      var range = cfg.residual || cfg.act === "relu" || cfg.act === "linear" ? Math.max(q99, 1e-6) : 1;
      if (cfg.act === "relu" && !cfg.residual) lo = 0;
      var a0 = lo === 0 ? 0 : -range, a1 = range;
      var gl = pr.map(function (p) { return Math.log10(Math.max(p.gnorm, 1e-12)); }), gmax = Math.ceil(Math.max.apply(null, gl.concat([-6]))), gmin = Math.min(gmax - 2, Math.floor(Math.min.apply(null, gl)));
      c.fillStyle = "#52606d"; c.fillText("outputs " + fmt(a0, 2) + " … " + fmt(a1, 2), hx, 11); c.fillText("‖∂L/∂W‖ 10^" + gmin + "…10^" + gmax, gx, 11);
      pr.forEach(function (p, l) {
        var y0 = 18 + l * rowH, bins = new Array(30).fill(0), N = 0;
        for (var k = 0; k < p.h.length; k++) { var v = p.h[k]; if (!isFinite(v)) continue; var b = Math.floor((v - a0) / (a1 - a0) * 30); b = Math.max(0, Math.min(29, b)); bins[b]++; N++; }
        var m = Math.max.apply(null, bins) || 1;
        c.fillStyle = "#1f2933"; c.fillText("layer " + (l + 1), 4, y0 + rowH / 2 + 3);
        c.fillStyle = "#93c5fd"; bins.forEach(function (b, i) { var hh = (rowH - 4) * b / m; c.fillRect(hx + i * hw / 30, y0 + rowH - 2 - hh, hw / 30 - 1, hh); });
        c.strokeStyle = "#e4e7eb"; c.strokeRect(hx, y0, hw, rowH - 1);
        c.fillStyle = "#52606d"; c.fillText("std " + fmt(p.std, 3), hx + hw + 8, y0 + rowH / 2 + 3);
        var gv = gl[l], len = Math.max(0, (gv - gmin) / (gmax - gmin)) * gw;
        c.fillStyle = "#f87171"; c.fillRect(gx, y0 + 3, len, rowH - 7);
        c.fillStyle = "#7f1d1d"; c.fillText(p.gnorm.toExponential(1), gx + Math.max(0, Math.min(len + 4, gw - 44)), y0 + rowH / 2 + 3);
      });
    }
    function bnPanel() {
      var tr = S.tr, net = tr.net;
      if (cfg.norm !== "bn" || !tr.lastBatch) {
        bnBox.textContent = cfg.norm === "bn" ? "Press One step: this panel then shows BatchNorm of layer 1, unit 1, on that step's mini-batch." :
          cfg.norm === "ln" ? "LayerNorm normalises each example over its own " + cfg.width + " units (no batch statistics, same in training and evaluation)." : "";
        bnBox.style.display = bnBox.textContent ? "" : "none"; return;
      }
      bnBox.style.display = "";
      var B0 = net.L[0], X = tr.lastBatch.X, z = [];
      for (var i = 0; i < X.length; i++) z.push(B0.W[0] * X[i][0] + B0.W[1] * X[i][1] + B0.b[0]);
      var mu = z.reduce(function (a, b) { return a + b; }, 0) / z.length, va = z.reduce(function (a, b) { return a + (b - mu) * (b - mu); }, 0) / z.length;
      var lines = ["Inside BatchNorm — layer 1, unit 1, on the latest mini-batch (" + z.length + " examples; values with the weights after the step):",
        "  z (pre-activation)  = " + z.slice(0, 8).map(function (v) { return fmt(v, 3); }).join("  ") + (z.length > 8 ? "  …" : ""),
        "  batch mean μ = " + fmt(mu, 4) + "     batch variance σ² = " + fmt(va, 4),
        "  ẑ = (z − μ) / √(σ² + 0.00001) = " + z.slice(0, 8).map(function (v) { return fmt((v - mu) / Math.sqrt(va + EPS), 3); }).join("  ") + (z.length > 8 ? "  …" : ""),
        "  output = γ·ẑ + β  with learned γ = " + fmt(B0.g[0], 4) + ", β = " + fmt(B0.be[0], 4),
        "  running mean = " + fmt(B0.rm[0], 4) + ", running variance = " + fmt(B0.rv[0], 4) + "  (used instead of μ, σ² when evaluating)"];
      bnBox.textContent = lines.join("\n");
    }
    function draw(full) {
      var tr = S.tr, h = tr.hist[tr.hist.length - 1];
      plotLoss(); plotLr(); plotData(full); if (full || S.frame % 2 === 0) plotLayers(); bnPanel();
      var txt = "Epoch " + tr.epoch + " of " + cfg.epochs + " (step " + tr.t + " of " + tr.T + ")   ·   training loss " + fmt(h.tr) + ", accuracy " + fmt(100 * h.tra, 1) + "%   ·   validation loss " + fmt(h.va) + ", accuracy " + fmt(100 * h.vaa, 1) + "%";
      if (tr.stopped) txt += "   ·   stopped early at epoch " + tr.epoch + " (best epoch " + tr.best.epoch + ")";
      if (!isFinite(h.tr)) txt += "   ·   the loss became NaN: training diverged";
      status.textContent = txt;
    }
    reset();
    if (+hash.run > 0) { var n = Math.min(+hash.run, cfg.epochs); while (S.tr.epoch < n && S.tr.step()) { /* run */ } draw(true); }
    window.netlabDemo = { state: S, cfg: cfg, API: API };
    window.addEventListener("hashchange", function () { location.reload(); });
  };
})();
