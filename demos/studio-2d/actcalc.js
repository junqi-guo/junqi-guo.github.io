/* Activation functions: the calculations of actstep.html (04-04), without any drawing. Needs mlpcalc.js (random numbers, data sets). Also run in Node by demo-builds/check_actstep.py.
 * Written for the Hands-on AI Teaching Studio. Licence: MIT. */
(function (root) {
  "use strict";
  var M = typeof module !== "undefined" && module.exports ? require("./mlpcalc.js") : root.MlpCalc, range = M.range, sig = M.sig;
  function bell(z) { return Math.exp(-z * z / 2) / Math.sqrt(2 * Math.PI); }
  // area under the bell curve up to z: 1/2 + g(z) (z + z^3/3 + z^5/(3·5) + ...), Marsaglia (2004)
  function Phi(z) { if (z > 8) return 1; if (z < -8) return 0; var s = z, t = z, i = 1; while (Math.abs(t) > 1e-17 && i < 300) { i += 2; t *= z * z / i; s += t; } return 0.5 + s * bell(z); }
  function leaky(a) { return { f: function (z) { return z > 0 ? z : a * z; }, d: function (z) { return z > 0 ? 1 : a; } }; }
  function swish(b) { return { f: function (z) { return z * sig(b * z); }, d: function (z) { var s = sig(b * z); return s + b * z * s * (1 - s); } }; }
  var ACT = {
    none: { name: "none", f: function (z) { return z; }, d: function () { return 1; } },
    step: { name: "step", f: function (z) { return z > 0 ? 1 : 0; }, d: function () { return 0; } },
    sigmoid: { name: "sigmoid", f: sig, d: function (z) { return sig(z) * sig(-z); } },
    tanh: { name: "tanh", f: Math.tanh, d: function (z) { var c = Math.cosh(z); return 1 / (c * c); } },
    relu: { name: "ReLU", f: M.relu, d: function (z) { return z > 0 ? 1 : 0; } },
    leaky: Object.assign({ name: "Leaky ReLU" }, leaky(0.01)),
    elu: { name: "ELU", f: function (z) { return z > 0 ? z : Math.expm1(z); }, d: function (z) { return z > 0 ? 1 : Math.exp(z); } },
    softplus: { name: "softplus", f: function (z) { return z > 0 ? z + Math.log1p(Math.exp(-z)) : Math.log1p(Math.exp(z)); }, d: sig },
    gelu: { name: "GELU", f: function (z) { return z * Phi(z); }, d: function (z) { return Phi(z) + z * bell(z); } },
    swish: Object.assign({ name: "Swish" }, swish(1)),
  };
  /* ---------- a curve drawn by hand: values Y at -4, -3.75, ..., 4, straight lines between them, the last piece goes on outside ---------- */
  var KN = range(33).map(function (i) { return -4 + i / 4; });
  function piece(Y) { function k(z) { return Math.max(0, Math.min(31, Math.floor((z + 4) * 4))); } return { name: "your curve", f: function (z) { var i = k(z); return Y[i] + (Y[i + 1] - Y[i]) * (z - KN[i]) * 4; }, d: function (z) { var i = k(z); return (Y[i + 1] - Y[i]) * 4; } }; }
  /* ---------- a network of any depth with any activation in the hidden layers; W[l][i * out + j] = weight from input i to unit j; the start weights are those of mlpcalc.js, times scale ---------- */
  function net(sizes, act, seed, scale) { var N = M.net(sizes, "none", seed); N.fn = typeof act === "string" ? ACT[act] : act; N.Z = sizes.map(function (n) { return new Float64Array(n); }); if (scale && scale !== 1) N.W.forEach(function (w, l) { if (l < N.W.length - 1) for (var i = 0; i < w.length; i++) w[i] *= scale; }); return N; }
  function fwd(N, X, off) {
    var L = N.W.length, a = N.A[0], f = N.fn.f, l, i, j; for (i = 0; i < a.length; i++) a[i] = X[off + i];
    for (l = 0; l < L; l++) { var p = N.A[l], z = N.Z[l + 1], q = N.A[l + 1], w = N.W[l], n = z.length; z.set(N.b[l]); for (i = 0; i < p.length; i++) { var v = p[i]; if (v !== 0) { var k = i * n; for (j = 0; j < n; j++) z[j] += v * w[k + j]; } } for (j = 0; j < n; j++) q[j] = l < L - 1 ? f(z[j]) : z[j]; }
    return N.A[L];
  }
  function out(N, x) { return fwd(N, x, 0)[0]; }
  // adds the gradient of one example, scaled by c; returns the cross-entropy. One output: sigmoid, several: softmax
  function back(N, X, off, y, c) {
    var o = fwd(N, X, off), L = N.W.length, d = N.D[L], loss, i, j, l, df = N.fn.d;
    if (o.length === 1) { loss = (o[0] > 0 ? o[0] + Math.log1p(Math.exp(-o[0])) : Math.log1p(Math.exp(o[0]))) - y * o[0]; d[0] = c * (sig(o[0]) - y); }
    else { var p = M.softmax(o); loss = -Math.log(Math.max(1e-300, p[y])); for (j = 0; j < p.length; j++) d[j] = c * (p[j] - (j === y ? 1 : 0)); }
    for (l = L - 1; l >= 0; l--) {
      var a = N.A[l], z = N.Z[l], e = N.D[l], w = N.W[l], G = N.G[l], g = N.g[l], n = N.s[l + 1]; d = N.D[l + 1]; for (j = 0; j < n; j++) g[j] += d[j];
      for (i = 0; i < a.length; i++) { var k = i * n, v = a[i], s = 0, f = l > 0 ? df(z[i]) : 0; if (v !== 0) for (j = 0; j < n; j++) G[k + j] += v * d[j]; if (l > 0) { if (f) for (j = 0; j < n; j++) s += w[k + j] * d[j]; e[i] = s * f; } }
    }
    return loss;
  }
  function descend(N, d, eta, steps) { var P = []; for (var t = 0; t < steps; t++) { var L = 0; d.forEach(function (p) { L += back(N, p, 0, p[2], 1 / d.length); }); P.push(L / d.length); M.update(N, eta); } return P; }
  function loss(N, d) { var L = 0; d.forEach(function (p) { var o = out(N, p); L += (o > 0 ? o + Math.log1p(Math.exp(-o)) : Math.log1p(Math.exp(o))) - p[2] * o; }); return L / (d.length || 1); }
  function right(N, d) { return d.filter(function (p) { return (out(N, p) > 0 ? 1 : 0) === p[2]; }).length; }
  /* ---------- small runs with one unit ---------- */
  // one sigmoid unit with the input 1 and z = w + b, loss (h - 0.2)²/2, step size 1
  function slow(z0, steps) { var w = z0 / 2, b = w, H = []; for (var i = 0; i <= steps; i++) { var s = sig(w + b), g = (s - 0.2) * s * (1 - s); H.push(s); w -= g; b -= g; } return H; }
  var DX = [0.5, 1, 1.5, 2];                               // four examples, target 0.1 x
  function sums(w, b) { return DX.map(function (x) { return w * x + b; }); }
  function ustep(w, b, lr, a) { var F = leaky(a || 0), gw = 0, gb = 0; DX.forEach(function (x) { var z = w * x + b, e = (F.f(z) - 0.1 * x) * F.d(z); gw += e * x / 4; gb += e / 4; }); return { w: w - lr * gw, b: b - lr * gb, gw: gw, gb: gb }; }
  function comeback(a, n) { var s = ustep(1, 0, 1, a), P = [s]; for (var i = 0; i < n; i++) { s = ustep(s.w, s.b, 1, a); P.push(s); } return P; }
  function prelu(n) { var a = 0, P = [0]; for (var k = 0; k < n; k++) { var g = 0; for (var i = 0; i < 61; i++) { var z = -3 + i / 10; if (z < 0) g += (a * z - 0.3 * z) * z / 61; } a -= 0.2 * g; P.push(a); } return P; }
  // two weights learn (1, -1) from one example at a time; the inputs are act(random sums)
  function walk(act, n, seed) { var r = M.lcg(seed || 5), w = [0, 0], P = [[0, 0]], f = ACT[act].f; for (var i = 0; i < n; i++) { var h = [f(M.gauss(r)), f(M.gauss(r))], e = h[0] * (w[0] - 1) + h[1] * (w[1] + 1); w = [w[0] - e * h[0], w[1] - e * h[1]]; P.push(w); } return P; }
  function lots(z, n, seed) { var r = M.lcg(seed || 9), k = 0, L = []; for (var i = 0; i < n; i++) { var on = M.gauss(r) <= z; if (on) k++; if (i < 100) L.push(on); } return { k: k, L: L }; }
  // where the slope is larger than lim; e^z + e^-z = 1/lim - 2 for the sigmoid, tanh'(z) = 4 sigmoid'(2z)
  function reach(act, lim) { var q = act === "tanh" ? lim / 4 : lim; if (q >= 0.25) return 0; var c = 1 / q - 2, z = Math.log((c + Math.sqrt(c * c - 4)) / 2); return act === "tanh" ? z / 2 : z; }
  /* ---------- digits: 196 grey levels, 32 hidden units, 10 classes; batches of 20 ---------- */
  function dnet(act, seed, scale) { var N = net([196, 32, 10], act, seed, scale); N.r = M.lcg(seed + 1000); N.ep = 0; return N; }
  function epoch(N, X, Y, ntr, eta) { var O = M.shuffle(ntr, N.r), L = 0; for (var s = 0; s < ntr; s += 20) { for (var k = s; k < s + 20; k++) L += back(N, X, O[k] * 196, Y[O[k]], 0.05); M.update(N, eta || 0.2); } N.ep++; return L / ntr; }
  function score(N, X, Y, a, b) { var c = 0; for (var i = a; i < b; i++) if (M.best(fwd(N, X, i * 196)) === Y[i]) c++; return c / (b - a); }
  // share of hidden values with |slope| < 0.01, and all hidden values, for the pictures a .. b
  function flat(N, X, a, b) { var c = 0, H = []; for (var i = a; i < b; i++) { fwd(N, X, i * 196); for (var j = 0; j < N.s[1]; j++) { if (Math.abs(N.fn.d(N.Z[1][j])) < 0.01) c++; H.push(N.A[1][j]); } } return { share: c / H.length, H: H }; }
  var api = { ACT: ACT, bell: bell, Phi: Phi, leaky: leaky, swish: swish, KN: KN, piece: piece, net: net, fwd: fwd, out: out, back: back, descend: descend, loss: loss, right: right, slow: slow, DX: DX, sums: sums, ustep: ustep, comeback: comeback, prelu: prelu, walk: walk, lots: lots, reach: reach, dnet: dnet, epoch: epoch, score: score, flat: flat };
  if (typeof module !== "undefined" && module.exports) module.exports = api; else root.ActCalc = api;
})(typeof window !== "undefined" ? window : this);
