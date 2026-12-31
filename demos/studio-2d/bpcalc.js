/* Backpropagation: the calculations of bpstep.html (04-05), without any drawing. Needs mlpcalc.js and actcalc.js.
 * The starting numbers are those of Matt Mazur's worked example (reference). Written for the Hands-on AI Teaching Studio. Licence: MIT. */
(function (root) {
  "use strict";
  var node = typeof module !== "undefined" && module.exports, M = node ? require("./mlpcalc.js") : root.MlpCalc, A = node ? require("./actcalc.js") : root.ActCalc, sig = M.sig;
  var KEYS = ["w1", "w2", "w3", "w4", "w5", "w6", "w7", "w8", "b1", "b2", "b3", "b4"];
  var P0 = { w1: 0.15, w2: 0.2, w3: 0.25, w4: 0.3, w5: 0.4, w6: 0.45, w7: 0.5, w8: 0.55, b1: 0.35, b2: 0.35, b3: 0.6, b4: 0.6 };
  var X0 = { i1: 0.05, i2: 0.1, t1: 0.01, t2: 0.99 }, X1 = { i1: 0.1, i2: 0.05, t1: 0.99, t2: 0.01 };
  // from: where a weight starts, to: the neuron it feeds
  var FROM = { w1: "i1", w2: "i2", w3: "i1", w4: "i2", w5: "h1", w6: "h2", w7: "h1", w8: "h2" }, TO = { w1: "h1", w2: "h1", w3: "h2", w4: "h2", w5: "o1", w6: "o1", w7: "o2", w8: "o2", b1: "h1", b2: "h2", b3: "o1", b4: "o2" };
  function forward(p, x) {
    var v = { i1: x.i1, i2: x.i2 }; v.nh1 = p.w1 * x.i1 + p.w2 * x.i2 + p.b1; v.nh2 = p.w3 * x.i1 + p.w4 * x.i2 + p.b2; v.h1 = sig(v.nh1); v.h2 = sig(v.nh2);
    v.no1 = p.w5 * v.h1 + p.w6 * v.h2 + p.b3; v.no2 = p.w7 * v.h1 + p.w8 * v.h2 + p.b4; v.o1 = sig(v.no1); v.o2 = sig(v.no2);
    v.E1 = 0.5 * (x.t1 - v.o1) * (x.t1 - v.o1); v.E2 = 0.5 * (x.t2 - v.o2) * (x.t2 - v.o2); v.E = v.E1 + v.E2; return v;
  }
  // e.. = dE/dout, s.. = slope of the sigmoid, d.. = error signal. how: "noslope" forgets the slopes, "onepath" follows only the path through o1
  function backward(p, x, how) {
    var v = forward(p, x), g = {}, no = how === "noslope"; ["h1", "h2", "o1", "o2"].forEach(function (n) { g["s" + n] = no ? 1 : sig(v["n" + n]) * sig(-v["n" + n]); });
    g.eo1 = v.o1 - x.t1; g.eo2 = v.o2 - x.t2; g.do1 = g.eo1 * g.so1; g.do2 = g.eo2 * g.so2; var two = how === "onepath" ? 0 : 1;
    g.eh1 = g.do1 * p.w5 + two * g.do2 * p.w7; g.eh2 = g.do1 * p.w6 + two * g.do2 * p.w8; g.dh1 = g.eh1 * g.sh1; g.dh2 = g.eh2 * g.sh2;
    KEYS.forEach(function (k) { g[k] = g["d" + TO[k]] * (FROM[k] ? v[FROM[k]] : 1); }); return g;
  }
  function step(p, x, eta, how) { var g = backward(p, x, how), q = {}; KEYS.forEach(function (k) { q[k] = p[k] - eta * g[k]; }); return q; }
  // wrong order: the output layer changes first, and the hidden signals use its new weights
  function early(p, x, eta) {
    var g = backward(p, x), q = step(p, x, eta), r = {}; r.eh1 = g.do1 * q.w5 + g.do2 * q.w7; r.eh2 = g.do1 * q.w6 + g.do2 * q.w8; r.dh1 = r.eh1 * g.sh1; r.dh2 = r.eh2 * g.sh2;
    ["w1", "w2", "w3", "w4", "b1", "b2"].forEach(function (k) { q[k] = p[k] - eta * r["d" + TO[k]] * (FROM[k] ? x[FROM[k]] : 1); }); r.q = q; return r;
  }
  function train(p, x, eta, n, how) { var H = [], v; for (var i = 0; i < n; i++) { v = forward(p, x); H.push(v.E); p = how === "early" ? early(p, x, eta).q : step(p, x, eta, how); } H.push(forward(p, x).E); return { p: p, H: H }; }
  function nudge(p, x, k, h) { var q = Object.assign({}, p); q[k] += h; return forward(q, x).E - forward(p, x).E; }
  function random(r) { var q = {}; KEYS.forEach(function (k) { q[k] = Math.round((2 * r() - 1) * 100) / 100; }); return q; }
  // ReLU example of Dive into Deep Learning: input row (x1, x2), W1 = [[1, 0], [-1, 1]], W2 = (2, -1), target 0
  function relu(x) { var z = [x[0] - x[1], x[1]], h = z.map(M.relu), o = 2 * h[0] - h[1], gh = [2 * o, -o], gz = gh.map(function (g, j) { return z[j] > 0 ? g : 0; }); return { z: z, h: h, o: o, E: o * o / 2, g2: [h[0] * o, h[1] * o], gh: gh, gz: gz, g1: [[x[0] * gz[0], x[0] * gz[1]], [x[1] * gz[0], x[1] * gz[1]]] }; }
  // average size of one signal in every layer of a deep network N (made by actcalc.js), over the rows of d; also the loss and its gradient sizes
  function signals(N, d) { var L = N.W.length, S = new Array(L).fill(0); d.forEach(function (q) { A.back(N, q, 0, q[2], 1); for (var l = 1; l <= L; l++) { var D = N.D[l], s = 0; for (var j = 0; j < D.length; j++) s += Math.abs(D[j]); S[l - 1] += s / D.length / d.length; } }); N.G.forEach(function (g) { g.fill(0); }); N.g.forEach(function (g) { g.fill(0); }); return S; }
  function deep(depth, act, seed, scale, width) { var s = [2]; for (var i = 0; i < depth; i++) s.push(width || 8); s.push(1); return A.net(s, act, seed, scale * (act === "relu" ? Math.SQRT2 : 1)); }   // spread 1/sqrt(n), for ReLU sqrt(2/n)
  function paths(m) { return { paths: Math.pow(2, m), arrows: 4 * m }; }
  var api = { KEYS: KEYS, P0: P0, X0: X0, X1: X1, FROM: FROM, TO: TO, forward: forward, backward: backward, step: step, early: early, train: train, nudge: nudge, random: random, relu: relu, signals: signals, deep: deep, paths: paths };
  if (node) module.exports = api; else root.BpCalc = api;
})(typeof window !== "undefined" ? window : this);
