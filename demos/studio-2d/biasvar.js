/* Polynomial regression, overfitting and bias-variance, step by step, trained live.
 * Self-written for the Hands-on AI Teaching Studio. Licence: MIT.
 * Truth f(x) = 5 + 1.2x - 3.4x^2/2! + 5.6x^3/3! (coefficients from Dive into Deep Learning), noise sigma = 2, x in [-2.5, 2.5].
 * Fits are least squares on Legendre polynomials of x / 2.5 (same curve as powers of x, numerically safe); needs lsq.js.
 * Checked against NumPy by demo-builds/check_biasvar.py. Hash: #step=9, and for the lab #deg=8&n=20&sets=10
 */
/* What the signs of each step mean, by step title; stepper.js shows the line below the formulas. */
if (typeof window !== "undefined") window.StepperSymbols = {
  "Six measurements and a straight line": "$x$ is the input, $\\hat y$ the prediction, and MSE the mean squared error.",
  "One more feature: $x^2$": "$\\mathbf F$ is the table of the features, with one row per measurement. $\\hat y$ is the prediction, and MSE the mean squared error.",
  "And $x^3$": "$\\hat y$ is the prediction, and MSE the mean squared error.",
  "Six points, six weights": "$\\hat y$ is the prediction, and MSE the mean squared error.",
  "Every degree catches one more pattern": "$d$ is the degree, $\\mathbf q$ is the new pattern, $\\mathbf y$ the list of the measured values, and $\\mathbf q^\\top\\mathbf y$ their dot product. “Left” is the sum of squared errors that remains.",
  "The real exam: new examples": "$\\sigma^2$ is the variance of the noise, $f$ the true curve and $\\hat y$ the fitted curve.",
  "Look at one input": "“std” is short for standard deviation.",
  "What a weight costs": "$\\sigma^2$ is the variance of the noise. $d$ is the degree, so $d + 1$ is the number of weights. $n$ is the number of training points.",
  "More data": "$\\sigma^2 = 4$ is the variance of the noise, $d + 1 = 14$ the number of weights, and $n$ the number of training points.",
  "What more data cannot do": "$n$ is the number of training points.",
};
(function () {
  "use strict";
  var node = typeof module !== "undefined" && module.exports, Q = node ? require("./lsq.js") : window.StudioLsq;
  var W0 = [5, 1.2, -3.4, 5.6], R = 2.5, MAXD = 15;
  var SIX = { x: [-2.5, -1.5, -0.5, 0.5, 1.5, 2.5], y: [-24, -1, 4, 9, 4, 14] };
  var PAT = [[1, 1, 1, 1, 1, 1], [-5, -3, -1, 1, 3, 5], [5, -1, -4, -4, -1, 5], [-5, 7, 4, -4, -7, 5], [1, -3, 2, 2, -3, 1], [-1, 5, -10, 10, -5, 1]];
  var Y20 = [-24.8, -19.3, -11.7, -5.9, -0.9, -0.1, 0.6, 1.6, 5.7, 8.1, 5.7, 2.8, 3.4, 8.6, 6, 2.5, 6.6, 5.6, 8.4, 11];
  function truth(x) { return W0[0] + W0[1] * x + W0[2] * x * x / 2 + W0[3] * x * x * x / 6; }
  function even(n) { var r = []; for (var i = 0; i < n; i++) r.push(-R + 2 * R * i / (n - 1)); return r; }
  function basis(x, d) { var t = x / R, p = new Float64Array(d + 1); p[0] = 1; if (d) p[1] = t; for (var k = 2; k <= d; k++) p[k] = ((2 * k - 1) * t * p[k - 1] - (k - 1) * p[k - 2]) / k; return p; }
  function dot(a, b) { var s = 0; for (var i = 0; i < a.length; i++) s += a[i] * b[i]; return s; }
  function fit(D, d) { return Q.lstsq(D.x.map(function (x) { return basis(x, d); }), D.y).w; }
  function pred(c, x) { return dot(basis(x, c.length - 1), c); }
  function mse(c, D) { var s = 0; D.x.forEach(function (x, i) { var e = pred(c, x) - D.y[i]; s += e * e; }); return s / D.x.length; }
  var G = even(201);
  // mean over [-2.5, 2.5] with 20 Gauss-Legendre nodes: exact for polynomials up to degree 39
  var GL = (function () {
    var N = 20, out = [], i, k, z, a, b, c, dp;
    for (i = 1; i <= N; i++) {
      z = Math.cos(Math.PI * (i - 0.25) / (N + 0.5));
      for (var it = 0; it < 50; it++) {
        for (a = 1, b = 0, k = 1; k <= N; k++) { c = b; b = a; a = ((2 * k - 1) * z * b - (k - 1) * c) / k; }
        dp = N * (z * a - b) / (z * z - 1); z -= a / dp;
      }
      out.push([2.5 * z, 1 / ((1 - z * z) * dp * dp)]);
    }
    return out;
  })();
  function avg(fn) { return GL.reduce(function (s, g) { return s + g[1] * fn(g[0]); }, 0); }
  function newErr(c, s2) { return (s2 == null ? 4 : s2) + avg(function (x) { var e = pred(c, x) - truth(x); return e * e; }); }
  // weights of 1, x, x^2, ... (Legendre -> powers)
  function powers(c) {
    var d = c.length - 1, L = [[1], [0, 1]], w = new Array(d + 1).fill(0);
    for (var k = 2; k <= d; k++) { var q = new Array(k + 1).fill(0); L[k - 1].forEach(function (v, i) { q[i + 1] += (2 * k - 1) / k * v; }); L[k - 2].forEach(function (v, i) { q[i] -= (k - 1) / k * v; }); L.push(q); }
    for (k = 0; k <= d; k++) L[k].forEach(function (v, i) { w[i] += c[k] * v / Math.pow(R, i); });
    return w;
  }
  // fixed inputs, fresh noise: exact bias and variance of the prediction at x0
  var memo = {};
  function design(n, d) { var key = n + "_" + d; return memo[key] || (memo[key] = designAt(even(n), d)); }
  function designAt(xs, d) {   // the same for any list of inputs
    var S = Q.svdTall(xs.map(function (x) { return basis(x, d); }));
    var c = fit({ x: xs, y: xs.map(truth) }, d);
    var V = S.V, s = S.s;
    return {
      bias: function (x) { return pred(c, x) - truth(x); },
      vr: function (x, s2) { var b = basis(x, d), t = 0; for (var k = 0; k <= d; k++) { var q = 0; for (var i = 0; i <= d; i++) q += b[i] * V[i][k]; t += q * q / (s[k] * s[k]); } return (s2 == null ? 4 : s2) * t; }
    };
  }
  function parts(D) { return { b2: avg(function (x) { var b = D.bias(x); return b * b; }), v: avg(function (x) { return D.vr(x); }) }; }
  function exact(n, d) { var key = "e" + n + "_" + d; return memo[key] || (memo[key] = parts(design(n, d))); }
  // the least certain place: variance is symmetric for even inputs, so look at x = 0 ... 2.5
  function widest(D) { var m = [0, 0]; for (var i = 0; i <= 250; i++) { var v = D.vr(i / 100); if (v > m[1] + 1e-9) m = [i / 100, v]; } return m; }
  function noisy(xs, sig, r) { return { x: xs, y: xs.map(function (x) { return truth(x) + sig * Q.gauss(r); }) }; }
  function randomX(n, r) { var a = []; for (var i = 0; i < n; i++) a.push(-R + 2 * R * r()); return a.sort(function (p, q) { return p - q; }); }
  var D20 = { x: even(20), y: Y20 };
  function shuffled(n, r) { var a = []; for (var i = 0; i < n; i++) a.push(i); for (i = n - 1; i > 0; i--) { var j = Math.floor(r() * (i + 1)), t = a[i]; a[i] = a[j]; a[j] = t; } return a; }
  function pickSet(D, idx) { return { x: idx.map(function (i) { return D.x[i]; }), y: idx.map(function (i) { return D.y[i]; }) }; }
  function seed32(a, b) { return (Math.imul(a, 2654435761) + b) >>> 0; }   // neighbouring seeds would give similar numbers
  function repeats(k) { var r = Q.rng(20261223), S = []; for (var q = 0; q < k; q++) S.push(noisy(even(20), 2, r)); return S; }
  function split(seed) {   // 14 points to train, 6 to validate; degrees 0..9
    var p = shuffled(20, Q.rng(seed32(seed, 300))), tr = p.slice(0, 14).sort(function (a, b) { return a - b; }), va = p.slice(14), T = pickSet(D20, tr), V = pickSet(D20, va), e = [], t = [];
    for (var d = 0; d <= 9; d++) { var c = fit(T, d); e.push(mse(c, V)); t.push(mse(c, T)); }
    return { tr: tr, va: va, val: e, train: t, best: e.indexOf(Math.min.apply(null, e)) };
  }
  var API = { SIX: SIX, D20: D20, PAT: PAT, truth: truth, fit: fit, pred: pred, mse: mse, newErr: newErr, powers: powers, exact: exact, design: design, designAt: designAt, parts: parts, widest: widest, even: even, split: split, repeats: repeats, noisy: noisy, rng: Q.rng };
  if (node) { module.exports = API; return; }

  var BLUE = "#1f6fb2", RED = "#c0392b", AMBER = "#d97706", GREEN = "#15803d", GREY = "#9aa5b1", INK = "#1f2933", MUTED = "#52606d", PURPLE = "#7c3aed";
  var DCOL = { 1: BLUE, 3: GREEN, 10: PURPLE, 13: RED };
  function el(t, a, p) { var e = document.createElementNS("http://www.w3.org/2000/svg", t); for (var k in a) e.setAttribute(k, a[k]); if (p) p.appendChild(e); return e; }
  function txt(p, x, y, s, a) { var e = el("text", a || {}, p); e.setAttribute("x", x); e.setAttribute("y", y); if (!e.getAttribute("font-size")) e.setAttribute("font-size", 11); if (!e.getAttribute("fill")) e.setAttribute("fill", MUTED); e.textContent = s; return e; }
  var HALO = "paint-order:stroke;stroke:#fff;stroke-width:4px;stroke-linejoin:round";
  function f(v, k) { if (!isFinite(v)) return "∞"; k = k == null ? 2 : k; var a = Math.abs(v); if (a >= 1e5) return v.toExponential(1).replace(/e\+(\d+)/, function (_, p) { return "·10" + p.replace(/\d/g, function (c) { return "⁰¹²³⁴⁵⁶⁷⁸⁹"[c]; }); }); v += (v < 0 ? -1e-9 : 1e-9); var s = v.toFixed(a >= 1000 ? 0 : k); if (s.indexOf(".") >= 0) s = s.replace(/\.?0+$/, ""); return s === "-0" ? "0" : s; }
  function isRound(v, k) { return Math.abs(v - Math.round(v * Math.pow(10, k == null ? 2 : k)) / Math.pow(10, k == null ? 2 : k)) < 1e-9; }
  function eq(v, k) { return isRound(v, k) ? " = " : " \\approx "; }   // "=" only if the printed number is exact
  function val(v, k) { return eq(v, k) + f(v, k); }
  function sgn(v, k) { return (v < 0 ? " - " : " + ") + f(Math.abs(v), k); }

  /* ---- pictures ---- */
  var PW = 460, PH = 320, ML = 36, MR = 10, MT = 26, MB = 34;
  function plot(svg, o) {
    svg.innerHTML = ""; svg.setAttribute("viewBox", "0 0 " + PW + " " + PH);
    var y1 = o.y1 || 30, X = function (x) { return ML + (x + 2.7) / 5.4 * (PW - ML - MR); }, Y = function (y) { return MT + (y1 - y) / (2 * y1) * (PH - MT - MB); };
    el("rect", { x: ML, y: MT, width: PW - ML - MR, height: PH - MT - MB, fill: "#fcfcfd", stroke: "#cbd2d9" }, svg);
    [-2, -1, 0, 1, 2].forEach(function (v) { el("line", { x1: X(v), x2: X(v), y1: MT, y2: PH - MB, stroke: "#eef0f2" }, svg); txt(svg, X(v), PH - MB + 14, v, { "text-anchor": "middle" }); });
    [-20, -10, 0, 10, 20].forEach(function (v) { el("line", { x1: ML, x2: PW - MR, y1: Y(v), y2: Y(v), stroke: "#eef0f2" }, svg); txt(svg, ML - 5, Y(v) + 4, v, { "text-anchor": "end" }); });
    txt(svg, (ML + PW - MR) / 2, PH - 5, "input x", { "text-anchor": "middle" });
    var id = "clip" + (svg.id || "p"), cp = el("clipPath", { id: id }, svg); el("rect", { x: ML, y: MT, width: PW - ML - MR, height: PH - MT - MB }, cp);
    var g = el("g", { "clip-path": "url(#" + id + ")" }, svg);
    function line(fn, a) { var d = "", N = 150; for (var i = 0; i <= N; i++) { var x = -R + 2 * R * i / N, y = Math.max(-900, Math.min(900, fn(x))); d += (i ? "L" : "M") + X(x).toFixed(1) + "," + Y(y).toFixed(1); } a.d = d; a.fill = a.fill || "none"; return el("path", a, g); }
    if (o.band) { var up = "", dn = ""; for (var i = 0; i <= 150; i++) { var x = -R + 2 * R * i / 150, m = truth(x) + o.band.bias(x), s = 2 * Math.sqrt(o.band.vr(x)); up += (i ? "L" : "M") + X(x).toFixed(1) + "," + Y(Math.min(900, m + s)).toFixed(1); dn = "L" + X(x).toFixed(1) + "," + Y(Math.max(-900, m - s)).toFixed(1) + dn; } el("path", { d: up + dn + "Z", fill: o.col || RED, opacity: 0.18 }, g); }
    (o.ghosts || []).forEach(function (c) { line(function (x) { return pred(c, x); }, { stroke: o.col || RED, "stroke-width": 1.2, opacity: 0.28 }); });
    if (o.truth !== false) line(truth, { stroke: INK, "stroke-width": 1.8, "stroke-dasharray": "6 4" });
    if (o.resid && o.fn) o.data.x.forEach(function (x, i) { el("line", { x1: X(x), x2: X(x), y1: Y(o.data.y[i]), y2: Y(o.fn(x)), stroke: AMBER, "stroke-width": 2 }, g); });
    if (o.fn) line(o.fn, { stroke: o.col || RED, "stroke-width": 2.8 });
    if (o.mean) line(o.mean, { stroke: INK, "stroke-width": 2.6 });
    if (o.x0 != null) { el("line", { x1: X(o.x0), x2: X(o.x0), y1: MT, y2: PH - MB, stroke: AMBER, "stroke-width": 2 }, g); (o.ghosts || []).forEach(function (c) { el("circle", { cx: X(o.x0), cy: Y(pred(c, o.x0)), r: 2.6, fill: o.col || RED, opacity: 0.6 }, g); }); el("circle", { cx: X(o.x0), cy: Y(truth(o.x0)), r: 5, fill: "#fff", stroke: INK, "stroke-width": 2 }, g); }
    var out = false; if (o.data) o.data.x.forEach(function (x, i) { var hol = o.val && o.val.indexOf(i) >= 0; if (Math.abs(o.data.y[i]) > y1) { var up = o.data.y[i] > 0; txt(g, X(x), up ? MT + 11 : PH - MB - 3, up ? "▲" : "▼", { "text-anchor": "middle", fill: BLUE, "font-size": 13 }); out = true; return; } el("circle", { cx: X(x), cy: Y(o.data.y[i]), r: o.data.x.length > 60 ? 2.2 : 4.6, fill: hol ? "#fff" : BLUE, stroke: hol ? AMBER : "#fff", "stroke-width": hol ? 2.4 : 1.1 }, g); });
    if (out) txt(svg, PW - MR - 6, PH - MB - 8, "▲▼ points outside the picture", { "text-anchor": "end", fill: BLUE, style: HALO });
    if (o.title) txt(svg, (ML + PW - MR) / 2, 17, o.title, { "text-anchor": "middle", "font-size": 13, "font-weight": 700, fill: INK });
    svg._inv = function (px, py) { return { x: (px - ML) / (PW - ML - MR) * 5.4 - 2.7, y: y1 - (py - MT) / (PH - MT - MB) * 2 * y1 }; };
    svg._X = X; svg._Y = Y;
  }
  var CH = 210;
  function axes(svg, o) {   // small chart frame; o: x ticks [[pos, label]], xr, log range or linear range
    svg.innerHTML = ""; svg.setAttribute("viewBox", "0 0 " + PW + " " + CH);
    var l = 42, r = 10, t = 24, b = 32, X = function (v) { return l + (v - o.xr[0]) / (o.xr[1] - o.xr[0]) * (PW - l - r); };
    var tr = o.log ? function (v) { return Math.log10(Math.max(1e-9, v)); } : function (v) { return v; }, lo = tr(o.yr[0]), hi = tr(o.yr[1]);
    var Y = function (v) { var q = Math.max(lo, Math.min(hi, tr(v))); return CH - b - (q - lo) / (hi - lo) * (CH - t - b); };
    el("rect", { x: l, y: t, width: PW - l - r, height: CH - t - b, fill: "#fcfcfd", stroke: "#cbd2d9" }, svg);
    o.yt.forEach(function (v) { el("line", { x1: l, x2: PW - r, y1: Y(v), y2: Y(v), stroke: "#eef0f2" }, svg); txt(svg, l - 5, Y(v) + 4, v, { "text-anchor": "end", "font-size": 10.5 }); });
    o.xt.forEach(function (q) { txt(svg, X(q[0]), CH - b + 14, q[1], { "text-anchor": "middle", "font-size": 10.5 }); });
    txt(svg, (l + PW - r) / 2, CH - 3, o.xl, { "text-anchor": "middle" });
    if (o.title) txt(svg, (l + PW - r) / 2, 15, o.title, { "text-anchor": "middle", "font-size": 12, "font-weight": 700, fill: INK });
    return { X: X, Y: Y, l: l, r: PW - r, t: t, b: CH - b, lo: o.yr[0], hi: o.yr[1] };
  }
  function series(svg, A, xs, ys, col, name, k, dash) {
    var d = ""; xs.forEach(function (x, i) { d += (i ? "L" : "M") + A.X(x).toFixed(1) + "," + A.Y(ys[i]).toFixed(1); });
    el("path", { d: d, fill: "none", stroke: col, "stroke-width": 2.2, "stroke-dasharray": dash || "" }, svg);
    xs.forEach(function (x, i) {
      var up = ys[i] > A.hi, dn = ys[i] < A.lo; if (!up && !dn) return el("circle", { cx: A.X(x), cy: A.Y(ys[i]), r: 3, fill: col }, svg);
      txt(svg, A.X(x), up ? A.t + 9 : A.b - 1, up ? "▲" : "▼", { "text-anchor": "middle", fill: col, "font-size": 12 }); A.off = true;
    });
    if (name) txt(svg, A.l + 8 + k * 128, A.t + 14, "● " + name, { fill: col, "font-weight": 700, style: HALO });
  }
  function offNote(svg, A) { if (A.off) txt(svg, A.r - 4, A.t + 28, "▲▼ outside the scale", { "text-anchor": "end", style: HALO }); }
  function errChart(svg, D, cur, s2, maxd, lab) {
    var tr = [], nw = [], xs = []; for (var d = 0; d <= maxd; d++) { var c = fit(D, d); xs.push(d); tr.push(mse(c, D)); nw.push(newErr(c, s2)); }
    var A = axes(svg, { log: true, xr: [-0.5, maxd + 0.5], yr: [0.03, 1000], yt: [0.1, 1, 10, 100, 1000], xt: xs.map(function (d) { return [d, d]; }), xl: "degree", title: "error against the degree (log scale)" });
    el("rect", { x: A.X(cur) - 10, y: A.t, width: 20, height: A.b - A.t, fill: AMBER, opacity: 0.16 }, svg);
    if (s2 > 0.03) { el("line", { x1: A.l, x2: A.r, y1: A.Y(s2), y2: A.Y(s2), stroke: MUTED, "stroke-dasharray": "3 3" }, svg); txt(svg, A.l + 5, A.Y(s2) + 13, "noise σ² = " + f(s2), { style: HALO }); }
    series(svg, A, xs, tr, BLUE, "training error", 0); series(svg, A, xs, nw, AMBER, "error on new data", 1); offNote(svg, A);
    svg._deg = function (px) { return Math.max(0, Math.min(maxd, Math.round((px - A.l) / (A.r - A.l) * (maxd + 1) - 0.5))); };
    return { tr: tr, nw: nw };
  }
  function bars(svg, cur, n) {
    var A = axes(svg, { log: false, xr: [-0.5, 14.5], yr: [0, 24], yt: [0, 4, 8, 12, 16, 20, 24], xt: even(15).map(function (_, d) { return [d, d]; }), xl: "degree", title: "expected error on new data = bias² + variance + noise  (n = " + n + ")" });
    for (var d = 0; d <= 14; d++) {
      var e = d + 1 <= n ? exact(n, d) : null; if (!e) continue; var y = 0;
      [[4, GREY], [e.v, RED], [e.b2, BLUE]].forEach(function (p) { var a = A.Y(y), b = A.Y(Math.min(24, y + p[0])); el("rect", { x: A.X(d) - 10, width: 20, y: b, height: Math.max(0, a - b), fill: p[1], opacity: d === cur ? 1 : 0.6 }, svg); y += p[0]; });
      if (y > 24) txt(svg, A.X(d), A.t + 11, f(y, 1), { "text-anchor": "middle", fill: "#fff", "font-size": 10, "font-weight": 700 });
      if (d === cur) el("rect", { x: A.X(d) - 11, y: A.Y(Math.min(24, y)) - 1, width: 22, height: A.b - A.Y(Math.min(24, y)) + 1, fill: "none", stroke: INK, "stroke-width": 1.6 }, svg);
    }
    [["bias²", BLUE], ["variance", RED], ["noise", GREY]].forEach(function (q, k) { txt(svg, A.X(4) + k * 74, A.t + 30, "■ " + q[0], { fill: q[1], "font-weight": 700, "font-size": 12, style: HALO }); });
    svg._deg = function (px) { return Math.max(0, Math.min(14, Math.round((px - A.l) / (A.r - A.l) * 15 - 0.5))); };
  }
  function strip(svg, vals, x0, d) {   // predictions at one input
    var t = truth(x0), D = design(20, d), m = t + D.bias(x0), s = Math.sqrt(D.vr(x0)), w = Math.max(4 * s, 1.6 * Math.abs(m - t), 5), lo = Math.floor(Math.min(t, m) - w * 0.7), hi = Math.ceil(Math.max(t, m) + w * 0.7);
    var step = hi - lo > 40 ? 10 : hi - lo > 18 ? 5 : 2, xt = []; for (var q = Math.ceil(lo / step) * step; q <= hi; q += step) xt.push([q, q]);
    var A = axes(svg, { log: false, xr: [lo, hi], yr: [0, 1], yt: [], xt: xt, xl: "prediction at x = " + f(x0), title: vals.length + " predictions at x = " + f(x0) + ", degree " + d });
    var full = {}, most = 1; vals.forEach(function (v) { var k = Math.round((A.X(v) - A.l) / 9); full[k] = (full[k] || 0) + 1; most = Math.max(most, full[k]); });
    var gap = Math.min(8, (A.b - A.t - 56) / Math.max(1, most - 1));   // the tallest heap stays below the labels
    var bins = {}; vals.forEach(function (v) { var k = Math.round((A.X(v) - A.l) / 9); bins[k] = (bins[k] || 0) + 1; if (A.X(v) > A.l && A.X(v) < A.r) el("circle", { cx: A.l + k * 9, cy: A.b - 6 - gap * (bins[k] - 1), r: 3.8, fill: DCOL[d] || RED, opacity: 0.75 }, svg); });
    el("line", { x1: A.X(t), x2: A.X(t), y1: A.t + 22, y2: A.b, stroke: INK, "stroke-width": 2, "stroke-dasharray": "5 3" }, svg); el("line", { x1: A.X(m), x2: A.X(m), y1: A.t + 40, y2: A.b, stroke: AMBER, "stroke-width": 2.6 }, svg);
    function lab(x, y, s, c) { var a = x > A.r - 90 ? "end" : x < A.l + 90 ? "start" : "middle"; txt(svg, x, y, s, { "text-anchor": a, fill: c, "font-weight": 700, style: HALO }); }
    lab(A.X(t), A.t + 16, "truth " + f(t), INK); lab(A.X(m), A.t + 34, "exact average " + f(m), "#b45309");
  }
  function learning(svg, cur) {
    var ns = [15, 20, 30, 50, 100, 200, 500], A = axes(svg, { log: true, xr: [Math.log(13), Math.log(700)], yr: [3, 60], yt: [4, 10, 20, 40], xt: ns.map(function (n) { return [Math.log(n), n]; }), xl: "training points n (log scale)", title: "expected error on new data against n" });
    el("line", { x1: A.l, x2: A.r, y1: A.Y(4), y2: A.Y(4), stroke: MUTED, "stroke-dasharray": "3 3" }, svg);
    [1, 3, 10, 13].forEach(function (d) { series(svg, A, ns.map(Math.log), ns.map(function (n) { var e = exact(n, d); return e.b2 + e.v + 4; }), DCOL[d]); });
    txt(svg, A.X(Math.log(300)), A.Y(19.5) - 6, "degree 1", { fill: BLUE, "font-weight": 700, style: HALO }); txt(svg, A.X(Math.log(24)), A.Y(12), "degree 13", { fill: RED, "font-weight": 700, style: HALO }); txt(svg, A.X(Math.log(42)), A.Y(5.9), "degree 10", { fill: PURPLE, "font-weight": 700, style: HALO }); txt(svg, A.X(Math.log(14)), A.Y(4) + 12, "degree 3", { fill: GREEN, "font-weight": 700, style: HALO }); txt(svg, A.r - 4, A.Y(4) + 12, "noise 4", { "text-anchor": "end" }); offNote(svg, A);
  }
  function valChart(svg, sp) {
    var xs = even(10).map(function (_, d) { return d; }), A = axes(svg, { log: true, xr: [-0.5, 9.5], yr: [0.3, 1000], yt: [1, 10, 100, 1000], xt: xs.map(function (d) { return [d, d]; }), xl: "degree", title: "14 points to train, 6 to validate" });
    el("rect", { x: A.X(sp.best) - 14, y: A.t, width: 28, height: A.b - A.t, fill: AMBER, opacity: 0.18 }, svg);
    series(svg, A, xs, sp.train, BLUE, "training error", 0); series(svg, A, xs, sp.val, AMBER, "validation error", 1); offNote(svg, A);
  }

  window.BiasVarDemo = function () {
    var app = document.getElementById("app"), h = StepperUtil.readHash();
    app.innerHTML = '<div id="bv-bar"></div><div class="bv-main"><div class="bv-pics"><svg id="bv-plot" role="img" aria-label="Data, true curve and fitted polynomial"></svg><div class="bv-key" id="bv-key"></div><div class="bv-ctl" id="bv-ctl"></div><svg id="bv-chart" role="img" aria-label="Chart for this step"></svg></div><div class="bv-exp" id="bv-card"></div></div>' +
      '<section class="st-sec bv-lab"><h2>Train it yourself</h2><p>Every change trains the polynomial again at once. <b>Drag a blue point</b> up or down to see how much one measurement can bend the curve. <b>New training set</b> keeps the old fits in pale red; changing a setting clears them.</p>' +
      '<div class="bv-labrow"><label for="l-deg">Degree</label><input id="l-deg" type="range" min="0" max="15" step="1"><b id="l-degv"></b></div><div class="bv-labrow"><label for="l-sig">Noise σ</label><input id="l-sig" type="range" min="0" max="6" step="0.5"><b id="l-sigv"></b></div>' +
      '<div class="bv-labrow"><label for="l-n">Points n</label><select id="l-n"></select><label for="l-x">Inputs</label><select id="l-x"><option value="even">evenly spaced</option><option value="random">at random</option></select></div>' +
      '<div class="bv-labrow"><button type="button" id="l-new">New training set</button><button type="button" id="l-30">30 training sets</button><button type="button" id="l-clr">Clear old fits</button><button type="button" id="l-reset">Reset</button></div>' +
      '<div class="bv-pair"><svg id="l-plot" role="img" aria-label="Your training set and fit"></svg><svg id="l-chart" role="img" aria-label="Errors against the degree for your training set"></svg></div><div id="l-out" class="bv-out" aria-live="polite"></div></section>';
    function $(i) { return document.getElementById(i); }
    var P = { d6: 5, d10: 3, d: 3, d2: 13, x0: 1.5, n: 20, split: 1 }, cur = null, rev = 1, raf = 0, stepper = null;

    /* training sets for the "many training sets" steps: same inputs, fresh noise */
    var SETS = repeats(60), q;
    var gcache = {}; function ghosts(d) { return gcache[d] || (gcache[d] = SETS.map(function (D) { return fit(D, d); })); }
    function poly(c, k) { var w = powers(c), s = f(w[0], k); for (var i = 1; i < w.length; i++) s += sgn(w[i], k) + (i === 1 ? "x" : "x^{" + i + "}"); return s; }
    function mean(a) { return a.reduce(function (s, v) { return s + v; }, 0) / a.length; }
    function table(head, rows) { return '<table class="bv-t"><tr>' + head.map(function (x) { return "<th>" + x + "</th>"; }).join("") + "</tr>" + rows.map(function (r) { return "<tr" + (r.on ? ' class="on"' : "") + ">" + r.map(function (c) { return "<td>" + c + "</td>"; }).join("") + "</tr>"; }).join("") + "</table>"; }
    var c6 = [0, 1, 2, 3, 4, 5].map(function (d) { return fit(SIX, d); }), c20 = []; for (q = 0; q <= 15; q++) c20.push(fit(D20, q));
    function six(d, from) { return { data: SIX, c: c6[d], from: from == null ? null : c6[from], resid: true, title: "degree " + d + ", six points", chart: function (s) { stairs(s, d); } }; }
    function stairs(svg, cur) {
      var A = axes(svg, { log: false, xr: [-0.5, 5.5], yr: [0, 170], yt: [0, 50, 100, 150], xt: [0, 1, 2, 3, 4, 5].map(function (d) { return [d, d]; }), xl: "degree", title: "training error of the six points" });
      c6.forEach(function (c, d) { var e = mse(c, SIX); el("rect", { x: A.X(d) - 20, y: A.Y(e), width: 40, height: A.b - A.Y(e), fill: BLUE, opacity: d === cur ? 1 : 0.4 }, svg); txt(svg, A.X(d), A.Y(e) - 5, f(e), { "text-anchor": "middle", "font-weight": 700, fill: INK }); });
      svg._deg = function (px) { return Math.max(0, Math.min(5, Math.round((px - A.l) / (A.r - A.l) * 6 - 0.5))); };
    }
    function getSteps() {
      var x0 = P.x0, L = [];
      function sixTex(d) { return "\\hat y" + (powers(c6[d]).every(function (v) { return isRound(v, d > 3 ? 2 : 4); }) ? " = " : " \\approx ") + poly(c6[d], d > 3 ? 2 : 4); }
      L.push({ phase: "fit", title: "Six measurements and a straight line", text: "Six noisy measurements of a curve that we pretend not to know (dashed). The best line from 03-01 has two weights. The orange lines are its errors. It misses the bend completely.", tex: [sixTex(1), "\\text{MSE} = \\frac{10^2 + 7^2 + 6^2 + 5^2 + 6^2 + 2^2}{6} = \\frac{250}{6} \\approx 41.67"], show: six(1) });
      L.push({ phase: "fit", title: "One more feature: $x^2$", text: "Give the model the squares of the inputs as an extra column. The curve is bent, but the prediction is still a <b>weighted sum</b> of columns, so least squares finds the weights in one step, exactly as before.", tex: ["\\mathbf F = \\begin{bmatrix} 1 & -2.5 & 6.25 \\\\ 1 & -1.5 & 2.25 \\\\ \\vdots & \\vdots & \\vdots \\\\ 1 & 2.5 & 6.25 \\end{bmatrix}", sixTex(2), "\\text{MSE} \\approx 19.79"], show: six(2, 1) });
      L.push({ phase: "fit", title: "And $x^3$", text: "With the cubic column the curve follows the points closely. The remaining error is about the size of the measurement noise, whose variance is $\\sigma^2 = 4$.", tex: [sixTex(3), "\\text{MSE} \\approx 2.92"], show: six(3, 2) });
      L.push({ phase: "fit", title: "Six points, six weights", text: "Degree 5 has as many weights as there are points. The curve passes through every point and the training error is exactly zero. Now look between the points, above all at the two ends: is this a better description of the dashed curve?", tex: [sixTex(5), "\\text{MSE} = 0"], show: six(5, 3) });
      var sse = 6 * mse(c6[0], SIX), rows = [];
      for (var d = 1; d <= 5; d++) { var cy = dot(PAT[d], SIX.y), cc = dot(PAT[d], PAT[d]), g = cy * cy / cc; sse -= g; var r = [d, "(" + PAT[d].join(", ") + ")", f(cy), f(g), f(Math.abs(sse) < 1e-9 ? 0 : sse)]; r.on = d === P.d6; rows.push(r); }
      L.push({ phase: "fit", title: "Every degree catches one more pattern", text: "Each new degree adds one pattern that is perpendicular to all earlier ones. Its gain is $(\\mathbf q^\\top \\mathbf y)^2 / \\mathbf q^\\top \\mathbf q$. A square is never negative, so the training error can only fall. Choose a degree with the buttons or in the chart.", html: table(["d", "pattern q", "qᵀy", "gain", "left"], rows), after: "The sum of squares starts at 880 for degree 0. Even pure noise brings a gain, so a gain alone proves nothing.", ctl: "d6", show: six(P.d6) });
      rows = c6.map(function (c, d) { var r = [d, f(mse(c, SIX)), f(newErr(c))]; r.on = d === P.d6; return r; });
      L.push({ phase: "fit", title: "The real exam: new examples", text: "A new example has a random $x$ and its own noise. The expected squared error of a fitted curve on it is the noise plus the average squared distance from the truth. The training error keeps falling to 0, but the error on new data turns round after degree 3.", tex: ["\\text{error on new data} = \\sigma^2 + \\text{average of } (\\hat y(x) - f(x))^2"], html: table(["degree", "training error", "error on new data"], rows), ctl: "d6", show: { data: SIX, c: c6[P.d6], title: "degree " + P.d6 + ", six points", chart: function (s) { errChart(s, SIX, P.d6, 4, 5); } } });
      function tw(d, s) { return ["\\text{training error}" + val(mse(c20[d], D20)), "\\text{error on new data}" + val(newErr(c20[d]))].concat(s || []); }
      function twenty(d, from, col) { return { data: D20, c: c20[d], from: from == null ? null : c20[from], col: col, title: "degree " + d + ", twenty points", chart: function (s) { errChart(s, D20, d, 4, 15); } }; }
      L.push({ phase: "uo", title: "Too stiff: underfitting", text: "Twenty measurements of the same curve. A straight line misses the points it was trained on by a large amount, and new points as well. That is <b>underfitting</b>: both errors are high.", tex: tw(1), show: twenty(1, null, BLUE) });
      L.push({ phase: "uo", title: "About right", text: "Degree 3 can take the shape of the truth and not much more. Its training error is a little below the noise variance 4 and its error on new data a little above. On average, nothing can do better than 4 on new data.", tex: tw(3), show: twenty(3, 1, GREEN) });
      var w15 = powers(c20[15]), w3 = powers(c20[3]);
      L.push({ phase: "uo", title: "Too flexible: overfitting", text: "Degree 15 has 16 weights for 20 points. It almost reaches every point, noise included, and swings near the ends. That is <b>overfitting</b>: a tiny training error and a large error on new data. The weights show how it is done: large numbers of both signs, whose terms cancel at the training points.", tex: tw(15), html: table(["weight", "degree 3", "degree 15"], [0, 1, 2, 3, 4, 5, 6, 7].map(function (i) { return ["x<sup>" + i + "</sup>", i < 4 ? f(w3[i]) : "–", f(w15[i], 1)]; })), show: twenty(15, 3, RED) });
      L.push({ phase: "uo", title: "The two curves", text: "The training error (blue) falls all the way. The error on new data (orange) falls, reaches its lowest value at degree 3 and then climbs again, with one small dip: a <b>U shape</b>. Choose any degree with the buttons or by tapping the chart. The gap between the curves is the price of flexibility.", tex: ["\\text{degree } " + P.d10 + ": \\quad \\text{training } " + f(mse(c20[P.d10], D20)) + ", \\quad \\text{new } " + f(newErr(c20[P.d10]))], ctl: "d10", show: twenty(P.d10, null, DCOL[P.d10]) });
      function many(d, o) { var s = { ghosts: ghosts(d), col: DCOL[d] || RED, anim: true, mean: true, title: "60 training sets, degree " + d, d: d }; for (var k in o || {}) s[k] = o[k]; return s; }
      L.push({ phase: "bv", title: "Same experiment, other noise: degree 1", text: "Repeat the whole experiment: same 20 inputs, fresh noise, new fit. Do it 60 times. The lines (blue) hardly differ, and their average (black) misses the dashed truth by a lot. A mistake that remains after averaging is called <b>bias</b>.", tex: ["\\text{bias}^2" + val(exact(20, 1).b2) + ", \\qquad \\text{variance}" + val(exact(20, 1).v)], after: "Both numbers are averages over all inputs from −2.5 to 2.5.", show: many(1) });
      L.push({ phase: "bv", title: "Same experiment, other noise: degree 13", text: "The average of the curves (black) now lies almost on the truth. But the single curves disagree, most of all at the ends. You will only ever have one of them. This scatter around the average is the <b>variance</b>.", tex: ["\\text{bias}^2" + val(exact(20, 13).b2) + ", \\qquad \\text{variance}" + val(exact(20, 13).v)], show: many(13) });
      var DS = design(20, P.d2), b0 = DS.bias(x0), v0 = DS.vr(x0), ps = ghosts(P.d2).map(function (c) { return pred(c, x0); }), pm = mean(ps), pv = mean(ps.map(function (p) { return (p - pm) * (p - pm); })), pe = mean(ps.map(function (p) { return (p - truth(x0)) * (p - truth(x0)); }));
      var sliceShow = { ghosts: ghosts(P.d2), col: DCOL[P.d2] || RED, x0: x0, title: "60 training sets, degree " + P.d2, pickx: true, chart: function (s) { strip(s, ps, x0, P.d2); } };
      L.push({ phase: "bv", title: "Look at one input", text: "Cut through all curves at one $x$ (orange line). Every dot below is the prediction of one training set. The distance from the average to the truth is the bias at this input. The width of the heap is the standard deviation, the square root of the variance. Tap the upper picture to move the cut, and compare degrees 1, 3 and 13.", after: "The numbers and the orange line are exact values for infinitely many sets. The 60 dots only come near them.", tex: ["\\text{bias}" + (isRound(truth(x0) + b0) && isRound(truth(x0)) ? " = " : " \\approx ") + f(truth(x0) + b0) + (truth(x0) < 0 ? " + " : " - ") + f(Math.abs(truth(x0))) + val(b0), "\\text{std}" + eq(v0) + "\\sqrt{" + f(v0) + "}" + val(Math.sqrt(v0))], ctl: "d2", show: sliceShow });
      L.push({ phase: "bv", title: "The two parts add up", text: "Take the 60 predictions at $x = " + f(x0) + "$. Their mean squared distance from the truth is exactly the squared distance of their average plus their scatter around it. The mixed term is zero, because deviations from an average cancel. A new measurement adds its own noise, 4.", tex: ["\\underbrace{(" + f(pm) + sgn(-truth(x0)) + ")^2}_{" + f((pm - truth(x0)) * (pm - truth(x0))) + "} + \\underbrace{" + f(pv) + "}_{\\text{scatter}} \\approx " + f(pe), "\\text{expected error}" + (isRound(b0 * b0) && isRound(v0) ? " = " : " \\approx ") + f(b0 * b0) + " + " + f(v0) + " + 4" + val(b0 * b0 + v0 + 4)], after: "First line: the 60 sets in the picture. Second line: exact values for infinitely many sets. Sums are formed before rounding, so the last digit can differ by one.", ctl: "d2", show: sliceShow });
      var at = mean(even(20).map(function (x) { return design(20, P.d2).vr(x); })), en = design(20, P.d2).vr(2.5), top = widest(DS), mid = design(20, P.d2).vr(0);
      L.push({ phase: "bv", title: "What a weight costs", text: "The band shows the average fit ± 2 standard deviations. At the training inputs the average variance is $\\sigma^2$ times the number of weights, divided by $n$, whatever the features are. Every weight costs the same. Between the points the variance can be larger. It is largest near the ends, where there are neighbours on one side only. For high degrees the weakest place is the gap next to the last point.", tex: ["\\frac{\\sigma^2 (d+1)}{n} = \\frac{4 \\cdot " + (P.d2 + 1) + "}{20} = " + f(at)], html: table(["place", "variance"], [["mean over the 20 inputs", f(at)], ["at x = 0", f(mid)], ["at x = 2.5, the last point", f(en)], ["largest value, at x = " + f(top[0]) + " and −" + f(top[0]), f(top[1])]]), ctl: "d2", show: { band: DS, col: DCOL[P.d2] || RED, title: "average fit ± 2 standard deviations, degree " + P.d2, chart: function (s) { bars(s, P.d2, 20); } } });
      var E = exact(20, P.d);
      L.push({ phase: "bv", title: "The U shape, taken apart", text: "Now add the three parts for every degree. Bias² (blue) disappears at degree 3, the first family that contains the truth. Variance (red) grows with every weight. The noise (grey) is always there. Their sum has its lowest point at degree 3.", tex: ["\\text{degree } " + P.d + ": \\; " + f(E.b2) + " + " + f(E.v) + " + 4 \\approx " + f(E.b2 + E.v + 4)], ctl: "d", show: { band: design(20, P.d), col: DCOL[P.d] || RED, title: "average fit ± 2 standard deviations, degree " + P.d, chart: function (s) { bars(s, P.d, 20); } } });
      var en1 = exact(P.n, 13);
      L.push({ phase: "help", title: "More data", text: "Keep degree 13 and change only the number of points. Each choice draws a new training set. With more points per weight, single noisy points lose their power and the band shrinks. The model is not too complex in itself. It was too complex for 20 points.", tex: ["n = " + P.n + ": \\quad \\text{variance}" + val(en1.v, 3), "\\frac{\\sigma^2 (d+1)}{n} = \\frac{56}{" + P.n + "}" + val(56 / P.n, 3)], ctl: "n", show: { band: design(P.n, 13), col: RED, data: noisy(even(P.n), 2, Q.rng(41)), title: "degree 13 with n = " + P.n + " points", chart: function (s) { learning(s); } } });
      L.push({ phase: "help", title: "What more data cannot do", text: "Expected error on new data for four degrees. Degrees 3, 10 and 13 all approach the noise level 4: their bias is zero, and the variance shrinks towards zero. The straight line stays near 19 however many points it gets. Data cure variance, not bias.", html: table(["n", "deg. 1", "deg. 3", "deg. 10", "deg. 13"], [15, 20, 50, 200, 500].map(function (n) { return [n].concat([1, 3, 10, 13].map(function (d) { var e = exact(n, d); return f(e.b2 + e.v + 4); })); })), show: { band: design(500, 1), col: BLUE, title: "degree 1 with n = 500: a narrow band in the wrong place", chart: function (s) { learning(s); } } });
      var sp = split(P.split), cnt = new Array(10).fill(0); if (!P.cnt) { for (var k = 1; k <= 200; k++) cnt[split(k).best]++; P.cnt = cnt; } cnt = P.cnt;
      L.push({ phase: "help", title: "Choose the degree without knowing the truth", text: "In real life there is no dashed curve. Hide some points from the training: 14 points fit the curves, the other 6 (orange rings) judge them. Take the degree with the lowest <b>validation error</b>. Press <b>New split</b> a few times: with so few points, the choice depends on who sits in the validation set.", tex: ["\\text{this split chooses degree } " + sp.best], html: table(["degree"].concat([1, 2, 3, 4, 5, 6, 7, 8, 9]), [["of 200 splits"].concat(cnt.slice(1))]), ctl: "split", show: { data: D20, val: sp.va, c: fit(pickSet(D20, sp.tr), sp.best), col: GREEN, title: "split " + P.split + ": trained on 14 points, degree " + sp.best, truth: false, chart: function (s) { valChart(s, sp); } } });
      L.push({ phase: "help", title: "Diagnose, then choose the medicine", text: "Compare the two errors you can measure. <b>Both high</b>: usually bias. Use a more flexible model or better features; more data will not help. <b>Training low, validation high</b>: variance. Use more data, a simpler model or regularisation (03-05). Then report the error on a <b>test set</b> that no decision has seen.", html: table(["degree", "bias²", "variance", "sum + noise", "diagnosis"], [1, 2, 3, 10, 13].map(function (d) { var e = exact(20, d); return [d, f(e.b2), f(e.v), f(e.b2 + e.v + 4), d < 3 ? "bias" : d === 3 ? "good" : "variance"]; })), show: { data: D20, extra: true, c: c20[3], col: GREEN, title: "degrees 1, 3 and 15 on the same points", lines: [[1, BLUE], [15, RED]], chart: function (s) { bars(s, 3, 20); } } });
      return L;
    }
    function draw() {
      var s = cur.show, t = rev, o = { data: s.data, val: s.val, truth: s.truth, resid: s.resid, col: s.col, title: s.title, band: s.band, x0: s.x0 };
      if (s.c) o.fn = s.from && t < 1 ? function (x) { return (1 - t) * pred(s.from, x) + t * pred(s.c, x); } : function (x) { return pred(s.c, x); };
      if (s.ghosts) { var k = s.anim ? Math.max(1, Math.round(t * s.ghosts.length)) : s.ghosts.length; o.ghosts = s.ghosts.slice(0, k); if (s.mean) { var len = s.ghosts[0].length, m = new Float64Array(len); o.ghosts.forEach(function (c) { for (var i = 0; i < len; i++) m[i] += c[i] / k; }); o.mean = function (x) { return pred(m, x); }; o.data = SETS[k - 1]; o.title = k + (k > 1 ? " training sets" : " training set") + ", degree " + s.d; } }
      plot($("bv-plot"), o);
      if (s.lines) s.lines.forEach(function (q) { var svg = $("bv-plot"), d = ""; for (var i = 0; i <= 150; i++) { var x = -R + 2 * R * i / 150; d += (i ? "L" : "M") + svg._X(x).toFixed(1) + "," + svg._Y(Math.max(-30, Math.min(30, pred(c20[q[0]], x)))).toFixed(1); } el("path", { d: d, fill: "none", stroke: q[1], "stroke-width": 2 }, svg); });
      $("bv-plot").style.cursor = s.pickx ? "crosshair" : "";
      var key = []; if (s.truth !== false) key.push(["#1f2933", "true curve (dashed)"]); if (o.data) key.push([BLUE, "training points"]); if (s.val) key.push([AMBER, "validation points"]); if (s.resid) key.push([AMBER, "errors"]);
      if (s.mean) key.push([INK, "average of the fits (solid)"]); if (s.c || s.ghosts) key.push([s.col || RED, s.ghosts ? "single fits" : s.lines ? "degree 3" : "fit"]); if (s.band) key.push([s.col || RED, "about 95 % of the fits at each x"]); if (s.lines) key.push([BLUE, "degree 1"], [RED, "degree 15"]);
      $("bv-key").innerHTML = key.map(function (q) { return '<span><i style="background:' + q[0] + '"></i>' + q[1] + "</span>"; }).join("");
    }
    function play() { clearTimeout(raf); var t0 = Date.now(), dur = cur.show.anim ? 5000 : 900; (function tick() { rev = Math.min(1, (Date.now() - t0) / dur); draw(); if (rev < 1) raf = setTimeout(tick, 30); })(); }
    function controls() {
      var c = $("bv-ctl"), H = ""; function btns(list, val, key) { return list.map(function (v) { return '<button type="button" data-k="' + key + '" data-v="' + v + '"' + (v === val ? ' class="on"' : "") + ">" + v + "</button>"; }).join(""); }
      if (cur.ctl === "d6") H = "Degree " + btns([0, 1, 2, 3, 4, 5], P.d6, "d6"); if (cur.ctl === "d10") H = "Degree " + btns([0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15], P.d10, "d10"); if (cur.ctl === "d") H = "Degree " + btns([0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14], P.d, "d"); if (cur.ctl === "d2") H = "Degree " + btns([1, 2, 3, 10, 13], P.d2, "d2");
      if (cur.ctl === "n") H = "Points " + btns([15, 20, 50, 200], P.n, "n"); if (cur.ctl === "split") H = '<button type="button" data-k="split">New split</button>'; if (cur.show.anim) H += '<button type="button" data-k="again">▶ Repeat the experiment</button>';
      c.innerHTML = H;
    }
    var last = -1;
    function onStep(i, s) {
      clearTimeout(raf); var moved = i !== last; last = i; cur = s; rev = 1; controls();
      var ch = $("bv-chart"); ch._deg = null; ch.style.display = s.show.chart ? "" : "none"; if (s.show.chart) s.show.chart(ch); ch.style.cursor = ch._deg && /^d(6|10)?$/.test(s.ctl || "") ? "pointer" : "";
      if (moved && (s.show.anim || s.show.from)) play(); else draw();
    }
    $("bv-ctl").addEventListener("click", function (e) { var b = e.target.closest("button"); if (!b) return; var k = b.getAttribute("data-k"); if (k === "again") return play(); if (k === "split") P.split++; else P[k] = +b.getAttribute("data-v"); stepper.refresh(); });
    function pt(svg, e, hgt) { var r = svg.getBoundingClientRect(); return [(e.clientX - r.left) / r.width * PW, (e.clientY - r.top) / r.height * hgt]; }
    $("bv-chart").addEventListener("click", function (e) { if (!this._deg || !/^d(6|10)?$/.test(cur.ctl || "")) return; P[cur.ctl] = Math.min({ d: 14, d10: 15, d6: 5 }[cur.ctl], this._deg(pt(this, e, CH)[0])); stepper.refresh(); });
    $("bv-plot").addEventListener("click", function (e) { if (!cur.show.pickx) return; var q = this._inv.apply(null, pt(this, e, PH)); P.x0 = Math.max(-2.5, Math.min(2.5, Math.round(q.x * 10) / 10)); stepper.refresh(); });

    /* the lab */
    var T; function start() { T = { d: 3, sig: 2, n: 20, x: "even", seed: 1, old: [], D: null }; }
    function useNoise() { T.D.y = T.D.x.map(function (x, i) { return truth(x) + T.sig * T.z[i] + T.off[i]; }); }   // the same noise pattern, scaled by sigma, plus what the student dragged
    function newSet() { T.seed++; var r = Q.rng(seed32(T.seed, 5000)); T.D = { x: T.x === "even" ? even(T.n) : randomX(T.n, r) }; T.z = T.D.x.map(function () { return Q.gauss(r); }); T.off = T.z.map(function () { return 0; }); useNoise(); }
    function lesson() { T.D = { x: D20.x.slice(), y: D20.y.slice() }; T.z = D20.x.map(function (x, i) { return (D20.y[i] - truth(x)) / 2; }); T.off = T.z.map(function () { return 0; }); }
    function lim() { return Math.min(MAXD, T.n - 1); }
    function mcNote() {   // exact for the inputs of the current training set
      var s2 = T.sig * T.sig, e = T.x === "even" ? exact(T.n, T.d) : parts(designAt(T.D.x, T.d));
      return { b2: e.b2, v: e.v * s2 / 4, how: "exact, for all possible training sets with these inputs." + (T.old.length === 40 ? " The picture keeps the last 40 old fits." : "") };
    }
    function lab(quick) {
      T.d = Math.min(T.d, lim()); $("l-deg").max = lim(); $("l-deg").value = T.d; $("l-degv").textContent = T.d; $("l-sig").value = T.sig; $("l-sigv").textContent = T.sig; $("l-n").value = T.n; $("l-x").value = T.x;
      var c = fit(T.D, T.d), s2 = T.sig * T.sig; plot($("l-plot"), { data: T.D, fn: function (x) { return pred(c, x); }, ghosts: T.old, title: "degree " + T.d + " on " + T.n + " points" });
      if (quick) return; var e = errChart($("l-chart"), T.D, T.d, s2, lim()), lowest = Math.min.apply(null, e.nw), best = e.nw.findIndex(function (v) { return v <= lowest + 1e-6; }), m = mcNote(), tot = m.b2 + m.v + s2, pc = function (v) { return tot > 1e-9 ? (100 * v / tot).toFixed(1) : 0; };
      $("l-out").innerHTML = "This training set: training error <b>" + f(e.tr[T.d]) + "</b>, error on new data <b>" + f(e.nw[T.d]) + "</b>. Lowest error on new data: degree " + best + " (" + f(e.nw[best]) + ").<br>Over many training sets: bias² <b>" + f(m.b2) + "</b> + variance <b>" + f(m.v) + "</b> + noise <b>" + f(s2) + "</b> = <b>" + f(tot) + '</b><div class="bv-bar"><span style="background:' + BLUE + ";width:" + pc(m.b2) + '%"></span><span style="background:' + RED + ";width:" + pc(m.v) + '%"></span><span style="background:' + GREY + ";width:" + pc(s2) + '%"></span></div><small>' + m.how + "</small>";
    }
    function keep() { T.old.push(fit(T.D, T.d)); if (T.old.length > 40) T.old.shift(); }
    [10, 20, 50, 200].forEach(function (n) { var o = document.createElement("option"); o.value = n; o.textContent = n; $("l-n").appendChild(o); });
    $("l-deg").addEventListener("input", function () { T.d = +this.value; T.old = []; lab(); });
    $("l-sig").addEventListener("input", function () { T.sig = +this.value; T.old = []; useNoise(); lab(); });
    $("l-n").addEventListener("change", function () { T.n = +this.value; T.old = []; newSet(); lab(); });
    $("l-x").addEventListener("change", function () { T.x = this.value; T.old = []; newSet(); lab(); });
    $("l-new").addEventListener("click", function () { keep(); newSet(); lab(); });
    $("l-30").addEventListener("click", function () { for (var i = 0; i < 30; i++) { keep(); newSet(); } lab(); });
    $("l-clr").addEventListener("click", function () { T.old = []; lab(); });
    $("l-reset").addEventListener("click", function () { start(); lesson(); lab(); });
    $("l-chart").addEventListener("click", function (e) { T.d = this._deg(pt(this, e, CH)[0]); T.old = []; lab(); }); $("l-chart").style.cursor = "pointer";
    var drag = -1, lp = $("l-plot");
    lp.addEventListener("pointerdown", function (e) { var p = pt(lp, e, PH), b = 16; drag = -1; T.D.x.forEach(function (x, i) { var q = Math.hypot(lp._X(x) - p[0], lp._Y(Math.max(-29, Math.min(29, T.D.y[i]))) - p[1]); if (q < b) { b = q; drag = i; } }); if (drag >= 0) { e.preventDefault(); lp.setPointerCapture(e.pointerId); } });
    lp.addEventListener("pointermove", function (e) { if (drag < 0) return; T.D.y[drag] = Math.max(-29, Math.min(29, lp._inv.apply(null, pt(lp, e, PH)).y)); T.off[drag] = T.D.y[drag] - truth(T.D.x[drag]) - T.sig * T.z[drag]; lab(true); });
    lp.addEventListener("pointerup", function () { if (drag >= 0) { drag = -1; lab(); } }); lp.addEventListener("pointercancel", function () { if (drag >= 0) { drag = -1; lab(); } });
    lp.addEventListener("touchstart", function (e) { if (drag >= 0) e.preventDefault(); }, { passive: false }); 

    start(); lesson();
    if (h.deg != null) T.d = Math.max(0, Math.min(15, +h.deg || 0)); if ([10, 20, 50, 200].indexOf(+h.n) >= 0 && +h.n !== 20) { T.n = +h.n; newSet(); } if (h.inputs === "random") { T.x = "random"; newSet(); }
    T.d = Math.min(T.d, lim()); for (q = 0; q < Math.min(30, +h.sets || 0); q++) { keep(); newSet(); }
    lab();
    stepper = Stepper({ bar: $("bv-bar"), card: $("bv-card"), phases: [{ key: "fit", label: "1 · Fit" }, { key: "uo", label: "2 · Under & over" }, { key: "bv", label: "3 · Bias & variance" }, { key: "help", label: "4 · What helps" }], getSteps: getSteps, cardLabel: "Formula", onStep: onStep, playMs: 5600 });
    if (h.deg != null) setTimeout(function () { document.querySelector(".bv-lab").scrollIntoView(); }, 50);
    window.BvApi = { state: function () { return T; }, P: P, stepper: function () { return stepper; }, steps: getSteps, api: API };
  };
})();
