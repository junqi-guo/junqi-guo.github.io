/* Automatic differentiation: the calculations of adstep.html (04-X1), without any drawing.
 * A scalar engine like the one of the notebook (design idea after micrograd, MIT, reference; own code).
 * Written for the Hands-on AI Teaching Studio. Licence: MIT. */
(function (root) {
  "use strict";
  /* ---------- the engine ---------- */
  function V(data, parents, rule) { this.data = data; this.grad = 0; this.parents = parents || []; this.rule = rule || null; this.mark = 0; }
  function add(a, b) { return new V(a.data + b.data, [a, b], function (g) { return [g, g]; }); }
  function mul(a, b) { return new V(a.data * b.data, [a, b], function (g) { return [b.data * g, a.data * g]; }); }
  function pow(a, k) { return new V(Math.pow(a.data, k), [a], function (g) { return [k * Math.pow(a.data, k - 1) * g]; }); }
  function tanh(a) { var t = Math.tanh(a.data); return new V(t, [a], function (g) { return [(1 - t * t) * g]; }); }
  function relu(a) { return new V(a.data > 0 ? a.data : 0, [a], function (g) { return [a.data > 0 ? g : 0]; }); }
  var stamp = 0;
  function order(out) { var L = [], st = [[out, false]], id = ++stamp; while (st.length) { var q = st.pop(), v = q[0]; if (q[1]) { L.push(v); continue; } if (v.mark === id) continue; v.mark = id; st.push([v, true]); for (var i = v.parents.length - 1; i >= 0; i--) if (v.parents[i].mark !== id) st.push([v.parents[i], false]); } return L; }
  // how: undefined = correct; "noreset": the gradients of the parameters are not set to 0; "assign": = instead of +=
  function backward(out, how) {
    var L = order(out), i, j; for (i = 0; i < L.length; i++) if (!(how === "noreset" && !L[i].rule)) L[i].grad = 0; out.grad = 1;
    for (i = L.length - 1; i >= 0; i--) { var v = L[i]; if (!v.rule) continue; var G = v.rule(v.grad); for (j = 0; j < G.length; j++) if (how === "assign") v.parents[j].grad = G[j]; else v.parents[j].grad += G[j]; }
    return L;
  }
  /* ---------- the diamond: m = a b, q = m c, d = m + q ---------- */
  function diamond(a, b, c) { var m = a * b, q = m * c, g = { d: 1, q: 1 }; g.m1 = 1; g.m2 = c * g.q; g.m = g.m1 + g.m2; g.c = m * g.q; g.a = b * g.m; g.b = a * g.m; return { a: a, b: b, c: c, m: m, q: q, d: m + q, g: g, early: { a: b * g.m1, b: a * g.m1 } }; }
  function tangents(v, k) { var t = { a: +(k === "a"), b: +(k === "b"), c: +(k === "c") }; t.m = t.a * v.b + v.a * t.b; t.q = t.m * v.c + v.m * t.c; t.d = t.m + t.q; return t; }
  // the diamond again after one node was changed by h
  function nudged(v, k, h) { var a = v.a + (k === "a" ? h : 0), b = v.b + (k === "b" ? h : 0), c = v.c + (k === "c" ? h : 0), m = a * b + (k === "m" ? h : 0); return m + m * c; }
  var PAR = { a: [], b: [], c: [], m: ["a", "b"], q: ["m", "c"], d: ["m", "q"] };
  function dfs() { var L = [], S = {}, H = []; (function visit(n) { if (S[n]) { H.push([n, "skip", L.slice()]); return; } S[n] = 1; H.push([n, "enter", L.slice()]); PAR[n].forEach(visit); L.push(n); H.push([n, "write", L.slice()]); })("d"); return H; }
  function firstBad(L) { for (var i = 0; i < L.length; i++) { var miss = PAR[L[i]].filter(function (p) { return L.slice(0, i).indexOf(p) < 0; }); if (miss.length) return [L[i], miss]; } return null; }
  /* ---------- sigmoid in small steps, one neuron ---------- */
  function sigmoid(z) { var n = -z, e = Math.exp(n), s = 1 + e, o = 1 / s, g = { o: 1 }; g.s = -1 / (s * s); g.e = g.s; g.n = e * g.e; g.z = -g.n; return { z: z, n: n, e: e, s: s, o: o, g: g }; }
  function neuron(w1, w2, b) { var x1 = 2, x2 = 1, p1 = w1 * x1, p2 = w2 * x2, z = p1 + p2 + b, t = Math.tanh(z), L = (t - 0.5) * (t - 0.5), g = { L: 1 }; g.t = 2 * (t - 0.5); g.z = (1 - t * t) * g.t; g.w1 = x1 * g.z; g.w2 = x2 * g.z; g.b = g.z; g.x1 = w1 * g.z; g.x2 = w2 * g.z; return { w1: w1, w2: w2, b: b, x1: x1, x2: x2, p1: p1, p2: p2, z: z, t: t, L: L, g: g }; }
  function trainNeuron(eta, n) { var p = { w1: 0.5, w2: -1, b: 0.3 }, H = [], old = { w1: 0, w2: 0, b: 0 }; for (var i = 0; i < n; i++) { var v = neuron(p.w1, p.w2, p.b), q = { w1: p.w1 - eta * v.g.w1, w2: p.w2 - eta * v.g.w2, b: p.b - eta * v.g.b }; H.push({ p: p, v: v, next: q, old: old }); old = { w1: v.g.w1, w2: v.g.w2, b: v.g.b }; p = q; } return H; }
  /* ---------- the doubling loop, matrices ---------- */
  function loop(a) { var y = 2 * a, n = 1; while (Math.abs(y) < 1000) { y *= 2; n++; } var neg = y < 0; return { n: n, neg: neg, y: neg ? 100 * y : y, slope: (neg ? 100 : 1) * Math.pow(2, n) }; }
  function mm(A, B) { return A.map(function (r) { return B[0].map(function (_, j) { return r.reduce(function (s, v, k) { return s + v * B[k][j]; }, 0); }); }); }
  function tr(A) { return A[0].map(function (_, j) { return A.map(function (r) { return r[j]; }); }); }
  /* ---------- a network made of Values ---------- */
  function lcg(seed) { var s = seed >>> 0; return function () { s = (s * 1664525 + 1013904223) >>> 0; return s / 4294967296; }; }
  function net(sizes, act, seed) { var r = lcg(seed * 7919), W = [], l, i, j; for (l = 1; l < sizes.length; l++) { var L = []; for (j = 0; j < sizes[l]; j++) { var u = []; for (i = 0; i < sizes[l - 1]; i++) u.push(new V((2 * r() - 1) * (act === "relu" ? 1.2 : 1))); u.push(new V(act === "relu" && l < sizes.length - 1 ? 0.1 : 0)); L.push(u); } W.push(L); } return { s: sizes, act: act, W: W, p: W.reduce(function (a, L) { return L.reduce(function (c, u) { return c.concat(u); }, a); }, []) }; }
  function forward(N, x) { var h = x.map(function (v) { return new V(v); }); N.W.forEach(function (L, l) { h = L.map(function (u) { var s = u[u.length - 1]; for (var i = 0; i < h.length; i++) s = add(s, mul(u[i], h[i])); return l < N.W.length - 1 ? (N.act === "relu" ? relu(s) : tanh(s)) : s; }); }); return h[0]; }
  function value(N, x) { var h = x; N.W.forEach(function (L, l) { h = L.map(function (u) { var s = u[u.length - 1].data; for (var i = 0; i < h.length; i++) s += u[i].data * h[i]; return l < N.W.length - 1 ? (N.act === "relu" ? Math.max(0, s) : Math.tanh(s)) : s; }); }); return h[0]; }
  // mean squared miss; the labels 0 and 1 of the data become -1 and 1
  function lossV(N, d) { var s = new V(0); d.forEach(function (p) { s = add(s, pow(add(forward(N, [p[0], p[1]]), new V(p[2] ? -1 : 1)), 2)); }); return mul(s, new V(1 / d.length)); }
  function loss(N, d) { return d.reduce(function (s, p) { var e = value(N, p.slice(0, 2)) - (p[2] ? 1 : -1); return s + e * e; }, 0) / d.length; }
  function right(N, d) { return d.filter(function (p) { return (value(N, p.slice(0, 2)) > 0) === (p[2] === 1); }).length; }
  function trainStep(N, d, eta, how) { var L = lossV(N, d); backward(L, how); N.p.forEach(function (w) { w.data -= eta * w.grad; }); return L.data; }
  // compare the gradients that are stored now with two-sided nudges
  function nudgeTest(N, d) { var h = 1e-5, worst = 0; N.p.forEach(function (w) { var o = w.data; w.data = o + h; var a = loss(N, d); w.data = o - h; var b = loss(N, d); w.data = o; worst = Math.max(worst, Math.abs((a - b) / (2 * h) - w.grad)); }); return worst; }
  var API = { V: V, add: add, mul: mul, pow: pow, tanh: tanh, relu: relu, order: order, backward: backward, diamond: diamond, tangents: tangents, nudged: nudged, PAR: PAR, dfs: dfs, firstBad: firstBad, sigmoid: sigmoid, neuron: neuron, trainNeuron: trainNeuron, loop: loop, mm: mm, tr: tr, net: net, value: value, lossV: lossV, loss: loss, right: right, trainStep: trainStep, nudgeTest: nudgeTest };
  if (typeof module !== "undefined" && module.exports) module.exports = API; else root.AdCalc = API;
})(this);
