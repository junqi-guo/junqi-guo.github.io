/* Optimizers and learning-rate schedules: the calculations of optstep.html (04-06), without any drawing.
 * The surfaces and the four optimizers come from the studio's older demo optim.js, the schedules from netlab.js. Uses mlpcalc.js for the network.
 * Written for the Hands-on AI Teaching Studio. Licence: MIT. */
(function (root) {
  "use strict";
  var M = typeof module !== "undefined" && module.exports ? require("./mlpcalc.js") : root.MlpCalc;
  var START = [-5, -2], C45 = Math.SQRT1_2;
  function valley(p) { return 0.1 * p[0] * p[0] + 2 * p[1] * p[1]; }
  function valleyG(p) { return [0.2 * p[0], 4 * p[1]]; }
  // the valley turned by an angle (degrees), with the start turned along with it
  function turned(deg) { var c = deg === 45 ? C45 : Math.cos(deg * Math.PI / 180), s = deg === 45 ? C45 : Math.sin(deg * Math.PI / 180); return { start: [c * START[0] - s * START[1], s * START[0] + c * START[1]], f: function (p) { return valley([c * p[0] + s * p[1], c * p[1] - s * p[0]]); }, g: function (p) { var g = valleyG([c * p[0] + s * p[1], c * p[1] - s * p[0]]); return [c * g[0] - s * g[1], s * g[0] + c * g[1]]; } }; }
  function bowl(k) { return { start: START, f: function (p) { return (4 / k * p[0] * p[0] + 4 * p[1] * p[1]) / 2; }, g: function (p) { return [4 / k * p[0], 4 * p[1]]; } }; }     // curvatures 4 / k and 4
  function scaled(c) { return { start: START, f: function (p) { return c * valley(p); }, g: function (p) { return [c * 0.2 * p[0], c * 4 * p[1]]; } }; }
  var SURF = {
    valley: { label: "valley", start: START, f: valley, g: valleyG, box: [-6, 2, -2.6, 2.6], lev: [0.05, 0.3, 1, 2.5, 5, 10.5, 17, 25] },
    turned: Object.assign({ label: "turned valley (45°)", box: [-6, 2.5, -6, 2.5], lev: [0.05, 0.3, 1, 2.5, 5, 10.5, 17, 25, 40] }, turned(45)),
    plateau: { label: "plateau", start: START, f: function (p) { return 1 - Math.exp(-valley(p) / 3); }, g: function (p) { var e = Math.exp(-valley(p) / 3) / 3; return [e * 0.2 * p[0], e * 4 * p[1]]; }, box: [-6, 2, -2.6, 2.6], lev: [0.02, 0.1, 0.25, 0.45, 0.65, 0.8, 0.9, 0.96] },
    banana: { label: "banana", start: [-1.5, 2.5], f: function (p) { var a = 1 - p[0], b = p[1] - p[0] * p[0]; return a * a + 10 * b * b; }, g: function (p) { var b = p[1] - p[0] * p[0]; return [-2 * (1 - p[0]) - 40 * p[0] * b, 20 * b]; }, box: [-2.2, 2.2, -1, 3.4], lev: [0.1, 0.5, 1.5, 4, 9, 20, 40, 80], min: [1, 1] },
  };
  // n steps of one optimizer. kind: gd | mom | rms | adam; o: beta, gamma, raw (Adam without the correction), p0. Adam always uses 0.9 and 0.999
  function run(S, kind, lr, n, o) {
    o = o || {}; var p = (o.p0 || S.start).slice(), v = [0, 0], m = [0, 0], s = [0, 0], B = o.beta == null ? 0.5 : o.beta, G = o.gamma == null ? 0.9 : o.gamma, b1 = 0.9, b2 = 0.999, P = [p.slice()], F = [S.f(p)], log = [], t, k;
    for (t = 1; t <= n; t++) {
      var g = S.g(p), d = [0, 0], mh = [0, 0], sh = [0, 0], eta = typeof lr === "function" ? lr(t - 1, n) : lr;
      for (k = 0; k < 2; k++) {
        if (kind === "gd") d[k] = eta * g[k];
        else if (kind === "mom") { v[k] = B * v[k] + g[k]; d[k] = eta * v[k]; }
        else if (kind === "rms") { s[k] = G * s[k] + (1 - G) * g[k] * g[k]; d[k] = eta * g[k] / (Math.sqrt(s[k]) + 1e-6); }
        else { m[k] = b1 * m[k] + (1 - b1) * g[k]; s[k] = b2 * s[k] + (1 - b2) * g[k] * g[k]; mh[k] = o.raw ? m[k] : m[k] / (1 - Math.pow(b1, t)); sh[k] = o.raw ? s[k] : s[k] / (1 - Math.pow(b2, t)); d[k] = eta * mh[k] / (Math.sqrt(sh[k]) + 1e-8); }
      }
      log.push({ t: t, p: p.slice(), g: g, v: v.slice(), m: m.slice(), s: s.slice(), mh: mh, sh: sh, d: d }); p = [p[0] - d[0], p[1] - d[1]];
      if (!(Math.abs(p[0]) < 1e6 && Math.abs(p[1]) < 1e6)) { P.push(p); F.push(Infinity); break; }
      P.push(p.slice()); F.push(S.f(p));
    }
    return { P: P, F: F, log: log };
  }
  function below(F, tol) { for (var i = 0; i < F.length; i++) if (F[i] < tol) return i; return -1; }
  // momentum in one direction with a = eta * lambda: the two factors z; pair = true: complex numbers re +- im * i
  function roots(a, b) { var p = 1 + b - a, D = p * p - 4 * b; if (D < -1e-12) return { pair: true, re: p / 2, im: Math.sqrt(-D) / 2, size: Math.sqrt(b), p: p, D: D }; D = Math.max(0, D); var r = Math.sqrt(D), z1 = (p + r) / 2, z2 = (p - r) / 2; return { pair: false, z1: z1, z2: z2, size: Math.max(Math.abs(z1), Math.abs(z2)), p: p, D: D }; }
  function line1(a, b, x0, n) { var X = [x0], v = 0; for (var t = 0; t < n; t++) { v = b * v + a * X[t]; X.push(X[t] - v); } return X; }   // positions, step a * x with momentum b
  function best(k) { var q = Math.sqrt(k); return { gd: 2 / (4 / k + 4), gr: (k - 1) / (k + 1), eta: 4 / Math.pow(Math.sqrt(4 / k) + 2, 2), beta: Math.pow((q - 1) / (q + 1), 2), mr: (q - 1) / (q + 1) }; }
  function ratio(t) { return (1 - Math.pow(0.9, t)) / Math.sqrt(1 - Math.pow(0.999, t)); }
  function noise(seed, n) { var r = M.lcg(seed), a = []; for (var i = 0; i < 20; i++) r(); for (i = 0; i < n; i++) a.push(M.gauss(r)); return a; }
  // Adam's step in units of eta for a stream of gradients
  function adamStream(G) { var m = 0, s = 0; return G.map(function (g, i) { m = 0.9 * m + 0.1 * g; s = 0.999 * s + 0.001 * g * g; return m / (1 - Math.pow(0.9, i + 1)) / Math.sqrt(s / (1 - Math.pow(0.999, i + 1))); }); }
  function ema(G, c, s0) { var s = s0; return G.map(function (g) { s = c * s + (1 - c) * g; return s; }); }
  /* ---------- schedules: step t = 0 ... T-1, w = share of the warm-up ---------- */
  function rate(kind, t, T, lr, w) {
    var W = Math.round((w == null ? 0.1 : w) * T);
    if (kind === "step") return lr * (t < T / 2 ? 1 : t < 3 * T / 4 ? 0.1 : 0.01); if (kind === "linear") return lr * (1 - t / T); if (kind === "cosine") return lr / 2 * (1 + Math.cos(Math.PI * t / T));
    if (kind === "warmcos") return t < W ? lr * (0.01 + 0.99 * t / W) : lr / 2 * (1 + Math.cos(Math.PI * (t - W) / (T - W))); return lr;
  }
  function walk(rateOf, N, x0) { var X = [x0]; N.forEach(function (n, t) { X.push(X[t] - rateOf(t) * (X[t] + n)); }); return X; }          // curvature 1, noise 1
  function cloud(eta, beta) { beta = beta || 0; return eta * (1 + beta) / ((1 - beta) * (2 * (1 + beta) - eta)); }                                    // mean square of x, curvature 1, noise 1
  /* ---------- the best step for a noisy gradient: curvature 1, x = 1, loss x^2 / 2 ---------- */
  function after(eta, r) { return 0.5 * ((1 - eta) * (1 - eta) + eta * eta * r); }                                                                // r = b0 / b
  /* ---------- a network, trained with any optimizer ---------- */
  function spirals(seed, n) { var r = M.lcg(seed), d = []; for (var i = 0; i < n; i++) { var c = i % 2, t = 0.25 + 2.6 * r(), a = 2 * t + c * Math.PI, q = t / 2.85 * 2.1; d.push([q * Math.cos(a) + 0.06 * M.gauss(r), q * Math.sin(a) + 0.06 * M.gauss(r), c]); } return d; }
  var DATA = { spirals: { label: "two spirals", make: function () { return spirals(5, 200); } }, moons: { label: "two moons, noisy", make: function () { var r = M.lcg(12), d = []; for (var i = 0; i < 200; i++) { var up = i % 2 === 0, a = Math.PI * r(), x = up ? Math.cos(a) : 1 - Math.cos(a), y = up ? Math.sin(a) : 0.5 - Math.sin(a); d.push([1.4 * (x - 0.5) + 0.3 * M.gauss(r), 1.4 * (y - 0.25) + 0.3 * M.gauss(r), up ? 1 : 0]); } return d; } }, ring: { label: "a disc in a ring", make: M.PRESETS.ring.make } };
  // q: data, sizes, act, opt (gd | mom | rms | adam | adamw), lr, sched, batch, T, seed
  function trainer(q) { var N = M.net(q.sizes, q.act, q.seed), z = function () { return N.W.concat(N.b).map(function (w) { return new Float64Array(w.length); }); }; return { q: q, N: N, m: z(), s: z(), t: 0, r: M.lcg(q.seed + 500), O: [], k: 0, L: [M.loss(N, q.data)] }; }
  function step(R) {
    var q = R.q, D = q.data, b = Math.min(q.batch, D.length), I = []; if (R.k + b > R.O.length) { R.O = M.shuffle(D.length, R.r); R.k = 0; } for (var i = 0; i < b; i++) I.push(R.O[R.k++]);
    I.forEach(function (j) { M.back(R.N, D[j], 0, D[j][2], 1 / b); }); var eta = rate(q.sched, R.t, q.T, q.lr), t = ++R.t, n = R.N.W.length;
    R.N.W.concat(R.N.b).forEach(function (w, l) {
      var G = l < n ? R.N.G[l] : R.N.g[l - n], m = R.m[l], s = R.s[l], k, g;
      for (k = 0; k < w.length; k++) {
        g = G[k]; G[k] = 0;
        if (q.opt === "gd") w[k] -= eta * g; else if (q.opt === "mom") { m[k] = 0.9 * m[k] + g; w[k] -= eta * m[k]; } else if (q.opt === "rms") { s[k] = 0.9 * s[k] + 0.1 * g * g; w[k] -= eta * g / (Math.sqrt(s[k]) + 1e-8); }
        else { if (q.opt === "adamw" && l < n) w[k] -= eta * 0.01 * w[k]; m[k] = 0.9 * m[k] + 0.1 * g; s[k] = 0.999 * s[k] + 0.001 * g * g; w[k] -= eta * (m[k] / (1 - Math.pow(0.9, t))) / (Math.sqrt(s[k] / (1 - Math.pow(0.999, t))) + 1e-8); }
      }
    });
    return eta;
  }
  var api = { START: START, SURF: SURF, turned: turned, bowl: bowl, scaled: scaled, run: run, below: below, roots: roots, line1: line1, best: best, ratio: ratio, noise: noise, adamStream: adamStream, ema: ema, rate: rate, walk: walk, cloud: cloud, after: after, DATA: DATA, trainer: trainer, step: step };
  if (typeof module !== "undefined" && module.exports) module.exports = api; else root.OptCalc = api;
})(typeof window !== "undefined" ? window : this);
