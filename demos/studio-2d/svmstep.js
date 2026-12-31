/* Linear support vector machines, step by step. Part 1: the widest street (distance, scale, direction, shortest bridge between the
 * classes). Part 2: prices for constraints, the Lagrangian, the dual, a solution by hand, KKT, shadow prices, non-unique multipliers
 * (the eight points come from Dive into Deep Learning, CC BY-SA 4.0). Part 3: slack, hinge loss, the box, C. Part 4: SMO one pair at a
 * time and subgradient descent. Part 5: handwritten digits (MNIST, CC BY-SA 3.0), one against the rest and every pair, choosing C.
 * Labs: "Build your own street" and "Teach it to read digits". Written for the Hands-on AI Teaching Studio. Licence: MIT.
 * URL hash: #step=N, #lab=1 (&set=six, &own=1), #lab=2 (&mode=pairs).
 */
/* What the signs of each step mean, by step title; stepper.js shows the line below the formulas. */
if (typeof window !== "undefined") window.StepperSymbols = {
  "Many lines are perfect": "$\\mathbf x_i$ is point $i$ and $y_i$ its label, $+1$ or $-1$. $\\mathbf w$ is the list of the weights, $b$ the offset, $\\mathbf w^\\top\\mathbf x_i$ a dot product, and $\\lVert\\cdot\\rVert$ the length.",
  "How far is a point from the line?": "$y$ is the label of the point.",
  "A price for breaking the rule": "$w$ is the number we choose, and $\\mathcal L$ is the cost with the price included, the Lagrangian.",
  "The Lagrangian of the SVM": "“s.t.” means “subject to”.",
  "The dual: only dot products": "$\\boldsymbol\\alpha$ is the list of all prices, and $i$ and $j$ run over all points.",
  "What the price means": "$\\alpha_4$ is the multiplier of $\\mathbf x_4$, $y_4$ its label, and $v$ is the extra demand.",
  "When the classes touch": "$\\boldsymbol\\xi$ is the list of all slacks.",
  "Fix the scale": "$f(\\mathbf x)$ is the score of a point.",
  "The hinge loss": "$y$ is the label and $f(\\mathbf x)$ the score. The numbers in the formulas belong to the marked point. $\\ln$ is the natural logarithm, and $e \\approx 2.718$.",
  "Change two prices at a time": "$t$ is the length of the step, and $t^*$ is the length that reaches the top of the parabola.",
  "Or walk downhill": "$J$ is the cost, $\\nabla_{\\mathbf w} J$ the list of its derivatives for all weights, and $\\partial J/\\partial b$ the derivative for the offset.",
};
function SvmStepDemo() {
  "use strict";
  var U = window.StepperUtil, app = document.getElementById("app");

  /* ---------- random numbers ---------- */
  function lcg(seed) { var s = seed >>> 0; return function () { s = (s * 1664525 + 1013904223) >>> 0; return s / 4294967296; }; }
  function normal(r) { var u1 = r(), u2 = r(); return Math.sqrt(-2 * Math.log(1 - u1)) * Math.cos(2 * Math.PI * u2); }

  /* ---------- data ---------- */
  var HX = [[3, 2], [4, 3], [5, 1], [1, 1], [0, 2], [1, -1]], HY = [1, 1, 1, -1, -1, -1];
  var CANDS = [{ w: [1, 0], b: -2, name: "A: x₁ = 2" }, { w: [1, 1], b: -3.5, name: "B: x₁ + x₂ = 3.5" }, { w: [0.8, 0.4], b: -2.2, name: "C: 0.8x₁ + 0.4x₂ = 2.2" }];
  function softData() {
    var r = lcg(3), X = [], Y = [];
    for (var i = 0; i < 20; i++) { var y = i % 2 === 0 ? 1 : -1; X.push([(y > 0 ? 1 : -1) + 0.9 * normal(r), (y > 0 ? 0.6 : -0.6) + 0.9 * normal(r)]); Y.push(y); }
    return { X: X, Y: Y };
  }
  var SD = softData();

  /* ---------- the solver: SMO with the maximal violating pair (as in libsvm) ---------- */
  function dot(a, b) { return a[0] * b[0] + a[1] * b[1]; }
  function smo(X, y, C, eps, maxit, light) {     // light: keep only the last iteration and choose the second point by the largest gain, which needs far fewer steps (for the lab)
    var n = y.length, K = [], Q = [], a = [], G = [], hist = [], i, j, t;
    for (i = 0; i < n; i++) { K.push([]); Q.push([]); a.push(0); G.push(-1); for (j = 0; j < n; j++) { K[i].push(dot(X[i], X[j])); Q[i].push(y[i] * y[j] * K[i][j]); } }
    eps = eps || 1e-9; maxit = maxit || 100000;
    for (var it = 0; it < maxit; it++) {
      var bi = -1, bj = -1, vmax = -Infinity, vmin = Infinity;
      for (t = 0; t < n; t++) {
        var v = -y[t] * G[t];
        if (((a[t] < C && y[t] > 0) || (a[t] > 0 && y[t] < 0)) && v > vmax) { vmax = v; bi = t; }
        if (((a[t] < C && y[t] < 0) || (a[t] > 0 && y[t] > 0)) && v < vmin) { vmin = v; bj = t; }
      }
      var gap = vmax - vmin;
      if (light && gap >= eps) for (t = 0, vmin = 0; t < n; t++) {
        v = vmax + y[t] * G[t]; if (v > 0 && ((a[t] < C && y[t] < 0) || (a[t] > 0 && y[t] > 0))) { v = v * v / Math.max(K[bi][bi] + K[t][t] - 2 * K[bi][t], 1e-12); if (v > vmin) { vmin = v; bj = t; } }
      }
      if (light) hist.length = 0;
      hist.push({ i: bi, j: bj, gap: gap, a: a.slice(), it: it });
      if (gap < eps) break;
      i = bi; j = bj;
      var ai = a[i], aj = a[j], quad = Math.max(Q[i][i] + Q[j][j] - 2 * y[i] * y[j] * Q[i][j], 1e-12), delta, diff, s;
      if (y[i] !== y[j]) {
        delta = (-G[i] - G[j]) / quad; diff = ai - aj; a[i] += delta; a[j] += delta;
        if (diff > 0) { if (a[j] < 0) { a[j] = 0; a[i] = diff; } } else { if (a[i] < 0) { a[i] = 0; a[j] = -diff; } }
        if (diff > 0) { if (a[i] > C) { a[i] = C; a[j] = C - diff; } } else { if (a[j] > C) { a[j] = C; a[i] = C + diff; } }
      } else {
        delta = (G[i] - G[j]) / quad; s = ai + aj; a[i] -= delta; a[j] += delta;
        if (s > C) { if (a[i] > C) { a[i] = C; a[j] = s - C; } } else { if (a[j] < 0) { a[j] = 0; a[i] = s; } }
        if (s > C) { if (a[j] > C) { a[j] = C; a[i] = s - C; } } else { if (a[i] < 0) { a[i] = 0; a[j] = s; } }
      }
      var di = a[i] - ai, dj = a[j] - aj;
      for (t = 0; t < n; t++) G[t] += Q[t][i] * di + Q[t][j] * dj;
    }
    if (light && it >= maxit) hist = [{ i: bi, j: bj, gap: gap, a: a.slice(), it: it }];
    hist.forEach(function (h) { var m = model(X, y, C, h.a, K); h.w = m.w; h.b = m.b; h.P = m.P; h.D = m.D; });
    var fin = hist[hist.length - 1];
    return { a: fin.a, w: fin.w, b: fin.b, hist: hist, P: fin.P, D: fin.D };
  }
  function model(X, y, C, a, K) {          // w, b (as libsvm), primal and dual objective for multipliers a
    var n = y.length, w = [0, 0], G = [], t, s;
    for (t = 0; t < n; t++) { w[0] += a[t] * y[t] * X[t][0]; w[1] += a[t] * y[t] * X[t][1]; }
    for (t = 0; t < n; t++) { s = -1; for (var k = 0; k < n; k++) s += y[t] * y[k] * K[t][k] * a[k]; G.push(s); }
    var ub = Infinity, lb = -Infinity, fs = 0, nf = 0;
    for (t = 0; t < n; t++) {
      var yG = y[t] * G[t];
      if (a[t] >= C) { if (y[t] < 0) ub = Math.min(ub, yG); else lb = Math.max(lb, yG); }
      else if (a[t] <= 0) { if (y[t] > 0) ub = Math.min(ub, yG); else lb = Math.max(lb, yG); }
      else { fs += yG; nf++; }
    }
    var b = -(nf ? fs / nf : (ub + lb) / 2), hinge = 0, sa = 0;
    for (t = 0; t < n; t++) { hinge += Math.max(0, 1 - y[t] * (dot(w, X[t]) + b)); sa += a[t]; }
    var ww = dot(w, w);
    return { w: w, b: b, P: 0.5 * ww + C * hinge, D: sa - 0.5 * ww };
  }
  var HS = smo(HX, HY, 1e6), EX8 = [[1, 1.5], [2, 0.5], [2.5, 2], [1.5, 3], [-1, -0.5], [-2, 1], [-1.5, -2], [0.5, -1.5]], EY8 = [1, 1, 1, 1, -1, -1, -1, -1], E8 = smo(EX8, EY8, 1e6), CS = [0.01, 0.03, 0.1, 0.3, 1, 3, 10, 30, 100];
  var SWEEP = CS.map(function (C) { var R = smo(SD.X, SD.Y, C); return { C: C, R: R, st: stats(SD.X, SD.Y, C, R) }; });
  function stats(X, y, C, R, tol) {
    var nsv = 0, atC = 0, free = 0, err = 0, inside = 0, nw = Math.sqrt(dot(R.w, R.w));
    for (var t = 0; t < y.length; t++) {
      var m = y[t] * (dot(R.w, X[t]) + R.b);
      if (R.a[t] > 1e-9) { nsv++; if (R.a[t] >= C - 1e-9) atC++; else free++; }
      if (m < 0) err++; if (m < 1 - (tol || 1e-9)) inside++;
    }
    return { nsv: nsv, atC: atC, free: free, err: err, inside: inside, width: 2 / nw, nw: nw };
  }
  var SOFT_C = 1, SOFT = SWEEP[4].R, SST = SWEEP[4].st;

  /* ---------- the street for every direction ---------- */
  function streetAt(deg, X, Y) {            // widest empty street whose normal vector has this angle; negative = the classes overlap in this direction
    var u = [Math.cos(deg * Math.PI / 180), Math.sin(deg * Math.PI / 180)], lo = Infinity, hi = -Infinity;
    X.forEach(function (x, i) { var s = dot(u, x); if (Y[i] > 0) lo = Math.min(lo, s); else hi = Math.max(hi, s); });
    return { u: u, gap: lo - hi, w: [2 * u[0] / (lo - hi), 2 * u[1] / (lo - hi)], b: -(lo + hi) / (lo - hi) };
  }
  function lineStats(w, b, X, Y) {          // margin and mistakes of any line
    var n = Math.sqrt(dot(w, w)), m = Infinity, e = 0; X.forEach(function (x, i) { var d = Y[i] * (dot(w, x) + b) / n; m = Math.min(m, d); if (d <= 0) e++; }); return { margin: m, err: e };
  }
  function guess(i, j) {                    // solve the dual for a guessed pair of support vectors: i of class +1, j of class -1
    var d = [HX[i][0] - HX[j][0], HX[i][1] - HX[j][1]], a = 2 / dot(d, d), w = [a * d[0], a * d[1]], b = 1 - dot(w, HX[i]), ys = HX.map(function (x, k) { return HY[k] * (dot(w, x) + b); });
    return { a: a, w: w, b: b, ys: ys, bad: ys.map(function (v, k) { return v < 1 - 1e-9 ? k : -1; }).filter(function (k) { return k >= 0; }), d2: dot(d, d) };
  }
  function priceSix(v) { return (2 + v) * (2 + v) / 10; }   // best 1/2|w|^2 if x4 must keep a score of 1 + v (while x1 and x4 stay the only support vectors)

  /* ---------- one pair of multipliers: the parabola of SMO ---------- */
  function pairStep(k) {                    // t moves a_i by y_i t and a_j by -y_j t
    var h = SOFT.hist[k], i = h.i, j = h.j, X = SD.X, Y = SD.Y, q = dot(X[i], X[i]) + dot(X[j], X[j]) - 2 * dot(X[i], X[j]);
    var room = function (a, s) { return s > 0 ? SOFT_C - a : a; }, tm = Math.min(room(h.a[i], Y[i]), room(h.a[j], -Y[j])), t = h.gap / q;
    return { i: i, j: j, gap: h.gap, q: q, tbox: tm, tfree: t, t: Math.min(t, tm), clipped: t > tm, D0: h.D, D: function (s) { return h.D + h.gap * s - 0.5 * q * s * s; } };
  }

  /* ---------- the primal route: subgradient descent on the hinge loss ---------- */
  function subgrad(X, y, C, steps, lr) {
    var w = [0, 0], b = 0, best = Infinity, out = [], n = y.length, i, t;
    function obj() { var h = 0; for (i = 0; i < n; i++) h += Math.max(0, 1 - y[i] * (dot(w, X[i]) + b)); return 0.5 * dot(w, w) + C * h; }
    out.push({ w: [0, 0], b: 0, J: obj(), best: obj() }); best = out[0].J;
    for (t = 1; t <= steps; t++) {
      var g = [w[0], w[1]], gb = 0, eta = lr / Math.sqrt(t) / Math.max(1, C * n / 10);
      for (i = 0; i < n; i++) if (y[i] * (dot(w, X[i]) + b) < 1) { g[0] -= C * y[i] * X[i][0]; g[1] -= C * y[i] * X[i][1]; gb -= C * y[i]; }
      w = [w[0] - eta * g[0], w[1] - eta * g[1]]; b -= eta * gb; var J = obj(); best = Math.min(best, J); out.push({ w: w, b: b, J: J, best: best });
    }
    return out;
  }
  var SUB = subgrad(SD.X, SD.Y, 1, 400, 0.1);

  /* ---------- digits: dual coordinate descent, one multiplier at a time (the method of liblinear) ---------- */
  var ND = 196;
  // images: rows of X listed in idx, labels y (+1, -1); the offset b is folded into the weights as an extra input that is always 1
  function dcdStart(X, idx, y, C, seed) {
    var n = idx.length, Q = new Float64Array(n), k, j; for (k = 0; k < n; k++) { var s = 1, o = idx[k] * ND; for (j = 0; j < ND; j++) s += X[o + j] * X[o + j]; Q[k] = s; }
    return { X: X, idx: idx, y: y, C: C, Q: Q, a: new Float64Array(n), w: new Float64Array(ND + 1), r: lcg(seed || 1), ord: idx.map(function (_, k) { return k; }), ep: 0 };
  }
  function dcdEpoch(S) {
    var n = S.idx.length, X = S.X, w = S.w, k, j, z;
    for (k = n - 1; k > 0; k--) { j = Math.floor(S.r() * (k + 1)); z = S.ord[k]; S.ord[k] = S.ord[j]; S.ord[j] = z; }
    for (z = 0; z < n; z++) { k = S.ord[z]; var o = S.idx[k] * ND, f = w[ND], y = S.y[k]; for (j = 0; j < ND; j++) f += X[o + j] * w[j]; var a = S.a[k], na = Math.min(S.C, Math.max(0, a - (y * f - 1) / S.Q[k])), d = (na - a) * y; if (d === 0) continue; S.a[k] = na; for (j = 0; j < ND; j++) w[j] += d * X[o + j]; w[ND] += d; }
    S.ep++; return S;
  }
  function score(w, X, i) { var o = i * ND, f = w[ND]; for (var j = 0; j < ND; j++) f += X[o + j] * w[j]; return f; }
  function dcdObj(S) { var ww = 0, h = 0, s = 0, k; for (k = 0; k <= ND; k++) ww += S.w[k] * S.w[k]; for (k = 0; k < S.a.length; k++) { h += Math.max(0, 1 - S.y[k] * score(S.w, S.X, S.idx[k])); s += S.a[k]; } return { P: 0.5 * ww + S.C * h, D: s - 0.5 * ww }; }
  function pickIdx(y, p, q, from, to) { var o = []; for (var i = from; i < to; i++) if (y[i] === p || (q < 0 ? true : y[i] === q)) o.push(i); return o; }
  function pairSVM(D, p, q, C, epochs) {     // digit p (+1) against digit q (-1); q = -1: against all the others
    var idx = pickIdx(D.y, p, q, 0, D.y.length), S = dcdStart(D.X, idx, idx.map(function (i) { return D.y[i] === p ? 1 : -1; }), C, 1); for (var e = 0; e < epochs; e++) dcdEpoch(S); return S;
  }
  function pairTest(S, D, p, q) { var it = pickIdx(D.yt, p, q, 0, D.yt.length), ok = 0, sc = it.map(function (i) { return score(S.w, D.Xt, i); }); sc.forEach(function (v, k) { if ((v > 0) === (D.yt[it[k]] === p)) ok++; }); return { n: it.length, ok: ok, idx: it, s: sc }; }
  var PAIRS = []; (function () { for (var i = 0; i < 10; i++) for (var j = i + 1; j < 10; j++) PAIRS.push([i, j]); })();
  function machines(D, mode, C) { return mode === "rest" ? [0, 1, 2, 3, 4, 5, 6, 7, 8, 9].map(function (k) { return pairSVM(D, k, -1, C, 0); }) : PAIRS.map(function (p) { return pairSVM(D, p[0], p[1], C, 0); }); }
  function classScores(M, mode, X, i) {      // one against the rest: the ten scores; every pair: the votes (ties broken by the sum of the scores)
    if (mode === "rest") return M.map(function (S) { return score(S.w, X, i); });
    var v = new Array(10).fill(0), s = new Array(10).fill(0); M.forEach(function (S, k) { var f = score(S.w, X, i), p = PAIRS[k]; v[f > 0 ? p[0] : p[1]]++; s[p[0]] += f; s[p[1]] -= f; }); return v.map(function (n, k) { return n + 0.49 * Math.tanh(s[k] / 50); });
  }
  function argmax(v) { var b = 0; for (var i = 1; i < v.length; i++) if (v[i] > v[b]) b = i; return b; }
  function accuracy(M, mode, X, y) { var ok = 0; for (var i = 0; i < y.length; i++) if (argmax(classScores(M, mode, X, i)) === y[i]) ok++; return ok / y.length; }
  // a drawing (N x N numbers from 0 to 1) treated like the MNIST digits: longer side 20 of 28 pixels, centre of mass at 14.5, then 14 x 14
  function prep(px, N) {
    var x0 = N, x1 = -1, y0 = N, y1 = -1, m = 0, cx = 0, cy = 0, x, y;
    for (y = 0; y < N; y++) for (x = 0; x < N; x++) { var v = px[y * N + x]; if (v > 0.2) { x0 = Math.min(x0, x); x1 = Math.max(x1, x); y0 = Math.min(y0, y); y1 = Math.max(y1, y); } m += v; cx += v * (x + 0.5); cy += v * (y + 0.5); }
    var out = new Float64Array(ND); if (x1 < 0) return out;
    var s = Math.max(x1 - x0 + 1, y1 - y0 + 1) / 20, S = 8; cx /= m; cy /= m;
    for (y = 0; y < 14; y++) for (x = 0; x < 14; x++) {
      var sum = 0; for (var a = 0; a < S; a++) for (var b = 0; b < S; b++) { var u = Math.floor(cx + (2 * (x + (a + 0.5) / S) - 14.5) * s), w = Math.floor(cy + (2 * (y + (b + 0.5) / S) - 14.5) * s); if (u >= 0 && u < N && w >= 0 && w < N) sum += px[w * N + u]; }
      out[y * 14 + x] = 15 * sum / (S * S);
    }
    return out;
  }

  /* ---------- formatting ---------- */
  function f(v, k) { if (!isFinite(v)) return isNaN(v) ? "–" : v < 0 ? "−∞" : "∞"; var s = v.toFixed(k == null ? 3 : k); if (s.indexOf(".") >= 0) s = s.replace(/0+$/, "").replace(/\.$/, ""); return s === "-0" ? "0" : s; }
  function exact(v, k) { return Math.abs(v - +v.toFixed(k == null ? 3 : k)) < 1e-9; }
  function eqT(v, k) { return (exact(v, k) ? "= " : "\\approx ") + f(v, k); }                    // for formulas: = only if nothing was rounded
  function eqH(v, k) { return (exact(v, k) ? "= " : "≈ ") + f(v, k); }                          // the same for text
  function a_(d) { return (d === 8 ? "an " : "a ") + d; }
  function pc(v, k) { return isNaN(v) ? "–" : f(100 * v, k == null ? 1 : k) + "%"; }
  function sg(v, k) { return (v > 0 ? "+" : "") + f(v, k == null ? 3 : k); }
  var INK = "#1f2933", MUTED = "#7b8794", RED = "#c0392b", BLUE = "#1d4ed8", GREEN = "#16a34a", AMBER = "#d97706", PURPLE = "#7c3aed", GREY = "#9aa5b1";

  /* ---------- layout ---------- */
  app.innerHTML =
    '<div id="sv-steps"><div id="sv-bar"></div><div class="sv-main"><div class="sv-plotbox">' +
    '<svg id="sv-plot" viewBox="0 0 440 376" role="img" aria-label="Picture of the step"></svg><div class="st-legend" id="sv-legend"></div>' +
    '<div id="sv-ctl"></div><div class="sv-out" id="sv-out" aria-live="polite"></div></div>' +
    '<div class="sv-exp"><div id="sv-card"></div></div></div></div>' +
    '<div class="st-sec" id="sv-lab1"><h2>Build your own street</h2><p>Tap an empty place to add a point, tap a point to remove it, drag a point to move it. The SVM is solved again after every change. Or play against it: switch on <b>My own line</b>, drag the two purple handles, and try to make the empty street as wide as the SVM does.</p><div class="st-cols"><div>' +
    '<svg id="sv-play" viewBox="0 0 440 350" role="img" aria-label="Plane for your own points"></svg></div><div>' +
    '<div class="s2d-row"><span class="s2d-label">Tap adds</span><button type="button" id="sv-cp" class="on">+1 (blue)</button><button type="button" id="sv-cm">−1 (red)</button></div>' +
    '<div class="s2d-row"><label>C <select id="sv-C">' + CS.concat([1000]).map(function (c) { return '<option value="' + c + '"' + (c === 1 ? " selected" : "") + ">" + c + "</option>"; }).join("") + '</select></label> <span class="s2d-label">Points</span><button type="button" data-set="twenty">Twenty</button><button type="button" data-set="six">Six</button><button type="button" data-set="eight">Eight</button><button type="button" data-set="gap">Two groups</button><button type="button" data-set="none">Clear</button></div>' +
    '<div class="s2d-row"><button type="button" id="sv-own">My own line</button><button type="button" id="sv-hide">Hide the SVM</button></div>' +
    '<div class="s2d-stats" id="sv-stat" aria-live="polite"></div><div class="sv-out" id="sv-mine" aria-live="polite"></div></div></div></div>' +
    '<div class="st-sec" id="sv-lab2"><h2>Teach it to read digits</h2><p>An SVM only knows two classes. For ten digits we train several of them: one per digit against all the others, or one for every pair of digits. Press <b>Train</b>: 4,000 images pass through your browser 20 times. Then draw a digit.</p><div class="st-cols"><div>' +
    '<div class="s2d-row"><label>Machines <select id="sv-mode"><option value="rest">one digit against the rest (10)</option><option value="pairs">every pair of digits (45)</option></select></label> <label>C <select id="sv-dC"><option>0.001</option><option>0.01</option><option>0.03</option><option selected>0.1</option><option>0.3</option><option>1</option></select></label></div>' +
    '<div class="s2d-row"><button type="button" id="sv-learn">▶ Train</button><button type="button" id="sv-forget">Forget all</button></div>' +
    '<div class="s2d-stats" id="sv-dstat">Loading the images …</div><canvas id="sv-tpl" width="840" height="360" class="sv-tpl" aria-label="The learned weights"></canvas><div class="sv-out" id="sv-tcap"></div><svg id="sv-dcurve" viewBox="0 0 340 176" class="sv-small" role="img" aria-label="Correct answers after each pass"></svg></div><div>' +
    '<canvas id="sv-draw" width="224" height="224" class="sv-draw" aria-label="Draw a digit here"></canvas>' +
    '<div class="s2d-row" style="margin-top:8px"><button type="button" id="sv-clear">Clear</button><button type="button" id="sv-rand">Show a test image</button><button type="button" id="sv-wrong">Show a mistake</button></div>' +
    '<div class="sv-out" id="sv-dout" aria-live="polite"></div><svg id="sv-dbars" viewBox="0 0 440 210" class="sv-small" role="img" aria-label="Score of each digit"></svg></div></div></div>';
  var $ = function (s) { return app.querySelector(s); }, svg = $("#sv-plot"), SVGNS = "http://www.w3.org/2000/svg", H0 = U.readHash();
  if (H0.lab) app.insertBefore($("#sv-lab" + (H0.lab === "2" ? 2 : 1)), $("#sv-steps"));
  function el(t, at, par) { var e = document.createElementNS(SVGNS, t); for (var k in at) e.setAttribute(k, at[k]); (par || svg).appendChild(e); return e; }
  function txt(x, y, s, at, par) { var e = el("text", Object.assign({ x: x, y: y, "font-size": 12.5, fill: INK, "class": "sv-lab" }, at || {}), par); e.textContent = s; return e; }
  function mid(x, y, s, at, par) { return txt(x, y, s, Object.assign({ "text-anchor": "middle" }, at || {}), par); }
  function wipe(e) { while (e.firstChild) e.removeChild(e.firstChild); }
  function pathOf(P) { return P.map(function (p, i) { return (i ? "L" : "M") + p[0].toFixed(1) + "," + p[1].toFixed(1); }).join(""); }
  function line(P, col, w, dash, par) { return el("path", { d: pathOf(P), fill: "none", stroke: col, "stroke-width": w || 2.4, "stroke-dasharray": dash || "none", "stroke-linejoin": "round" }, par); }
  function box(par, x, y, w, h, x0, x1, y0, y1, xt, yt, xl, yl) {   // axes in a box; returns the two scales
    var X = function (v) { return x + (v - x0) / (x1 - x0) * w; }, Y = function (v) { return y + h - (v - y0) / (y1 - y0) * h; };
    el("rect", { x: x, y: y, width: w, height: h, fill: "#fff", stroke: "#cbd2d9" }, par);
    xt.forEach(function (t) { var v = t.length ? t[0] : t, s = t.length ? t[1] : f(t).replace("-", "−"); el("line", { x1: X(v), x2: X(v), y1: y, y2: y + h, stroke: "#eef0f2" }, par); mid(X(v), y + h + 15, s, { fill: MUTED, "font-size": 11.5 }, par); });
    yt.forEach(function (t) { var v = t.length ? t[0] : t, s = t.length ? t[1] : f(t).replace("-", "−"); el("line", { x1: x, x2: x + w, y1: Y(v), y2: Y(v), stroke: "#eef0f2" }, par); txt(x - 5, Y(v) + 4, s, { "text-anchor": "end", fill: MUTED, "font-size": 11.5 }, par); });
    if (xl) mid(x + w / 2, y + h + 31, xl, {}, par); if (yl) txt(x + 4, y - 5, yl, {}, par);
    return { X: X, Y: Y };
  }
  function tbl(cols, rows, hl) { return '<div class="st-wrap"><table class="st-tbl"><tr>' + cols.map(function (c) { return "<th>" + c + "</th>"; }).join("") + "</tr>" + rows.map(function (r, i) { return "<tr" + (hl && hl.indexOf(i) >= 0 ? ' class="hl"' : "") + ">" + r.map(function (c) { return "<td>" + c + "</td>"; }).join("") + "</tr>"; }).join("") + "</table></div>"; }
  function gridImg(par, V, x, y, s, col) { var c = document.createElement("canvas"); c.width = c.height = 14; var g = c.getContext("2d"), im = g.createImageData(14, 14); for (var j = 0; j < ND; j++) { var p = col(V[j]); im.data[4 * j] = p[0]; im.data[4 * j + 1] = p[1]; im.data[4 * j + 2] = p[2]; im.data[4 * j + 3] = 255; } g.putImageData(im, 0, 0); el("image", { x: x, y: y, width: 14 * s, height: 14 * s, href: c.toDataURL(), style: "image-rendering:pixelated" }, par); el("rect", { x: x, y: y, width: 14 * s, height: 14 * s, fill: "none", stroke: "#cbd2d9" }, par); }
  function grey(v) { var g = Math.round(255 - 235 * v); return [g, g, g]; }
  function redblue(v) { var a = Math.min(1, Math.abs(v)); return v > 0 ? [255 - 63 * a, 255 - 198 * a, 255 - 212 * a] : [255 - 226 * a, 255 - 177 * a, 255 - 39 * a]; }
  function legend(L) { $("#sv-legend").innerHTML = (L || []).map(function (q) { return '<span><i style="background:' + q[0] + '"></i>' + q[1] + "</span>"; }).join(""); }

  /* ---------- the plane ---------- */
  function plane(par, R, H) {                // R = [x0, x1, y0, y1]; equal units on both axes; returns the scales
    var l = 30, r = 10, t = 8, b = 26, W = 440, s = Math.min((W - l - r) / (R[1] - R[0]), (H - t - b) / (R[3] - R[2])), cx = (l + W - r) / 2, cy = (t + H - b) / 2, mx = (R[0] + R[1]) / 2, my = (R[2] + R[3]) / 2, g;
    var A = { X: function (v) { return cx + (v - mx) * s; }, Y: function (v) { return cy - (v - my) * s; }, iX: function (p) { return mx + (p - cx) / s; }, iY: function (p) { return my - (p - cy) / s; }, s: s, l: l, r: W - r, t: t, b: H - b };
    A.x0 = A.iX(l); A.x1 = A.iX(W - r); A.y1 = A.iY(t); A.y0 = A.iY(H - b);
    el("rect", { x: l, y: t, width: W - l - r, height: H - t - b, fill: "#fff", stroke: "#cbd2d9" }, par);
    for (g = Math.ceil(A.x0); g <= A.x1; g++) { el("line", { x1: A.X(g), x2: A.X(g), y1: t, y2: H - b, stroke: g === 0 ? "#cbd2d9" : "#eef0f2" }, par); mid(A.X(g), H - b + 14, String(g).replace("-", "−"), { "font-size": 11, fill: MUTED }, par); }
    for (g = Math.ceil(A.y0); g <= A.y1; g++) { el("line", { x1: l, x2: W - r, y1: A.Y(g), y2: A.Y(g), stroke: g === 0 ? "#cbd2d9" : "#eef0f2" }, par); txt(l - 4, A.Y(g) + 4, String(g).replace("-", "−"), { "text-anchor": "end", "font-size": 11, fill: MUTED }, par); }
    return A;
  }
  function clipLine(A, w, b, c) {            // the part of w·x + b = c inside the plane
    var P = []; if (Math.abs(w[1]) > 1e-12) [A.x0, A.x1].forEach(function (x) { var y = (c - b - w[0] * x) / w[1]; if (y >= A.y0 - 1e-9 && y <= A.y1 + 1e-9) P.push([x, y]); });
    if (Math.abs(w[0]) > 1e-12) [A.y0, A.y1].forEach(function (y) { var x = (c - b - w[1] * y) / w[0]; if (x >= A.x0 - 1e-9 && x <= A.x1 + 1e-9) P.push([x, y]); }); return P.length >= 2 ? [P[0], P[P.length - 1]] : null;
  }
  function half(A, w, b, c) {                // corners of the part of the plane with w·x + b >= c
    var Q = [[A.x0, A.y0], [A.x1, A.y0], [A.x1, A.y1], [A.x0, A.y1]], out = [], v = Q.map(function (q) { return dot(w, q) + b - c; });
    Q.forEach(function (q, k) { var m = (k + 1) % 4, p = Q[m]; if (v[k] >= 0) out.push(q); if (v[k] * v[m] < 0) { var t = v[k] / (v[k] - v[m]); out.push([q[0] + t * (p[0] - q[0]), q[1] + t * (p[1] - q[1])]); } }); return out;
  }
  function model2(par, A, w, b, o) {         // boundary, kerbs and street; the half planes in light colours
    o = o || {}; if (!(Math.abs(w[0]) + Math.abs(w[1]) > 1e-12)) return; var pts = function (P) { return P.map(function (p) { return A.X(p[0]).toFixed(1) + "," + A.Y(p[1]).toFixed(1); }).join(" "); };
    if (o.sides !== false) { el("polygon", { points: pts(half(A, w, b, 0)), fill: BLUE, opacity: 0.07 }, par); el("polygon", { points: pts(half(A, [-w[0], -w[1]], -b, 0)), fill: RED, opacity: 0.07 }, par); }
    var k = o.k || 1, L = [clipLine(A, w, b, k), clipLine(A, w, b, -k), clipLine(A, w, b, 0)], id = "svs" + (++uid);
    if (o.street !== false) { var c = el("clipPath", { id: id }, par); el("polygon", { points: pts(half(A, w, b, -k)) }, c); el("polygon", { points: pts(half(A, [-w[0], -w[1]], -b, -k)), fill: "#fef3c7", opacity: 0.9, "clip-path": "url(#" + id + ")" }, par); }
    L.forEach(function (q, i) { if (q && (i === 2 || o.kerbs !== false)) el("line", { x1: A.X(q[0][0]), y1: A.Y(q[0][1]), x2: A.X(q[1][0]), y2: A.Y(q[1][1]), stroke: i === 2 ? o.col || INK : o.kcol || MUTED, "stroke-width": i === 2 ? 2.8 : 1.7, "stroke-dasharray": i === 2 ? o.dash || "none" : "6 4", opacity: o.op || 1 }, par); });
  }
  var uid = 0;
  function points(par, A, X, Y, o) {
    o = o || {}; txt(A.r - 16, A.b - 6, "x₁", { "font-size": 12.5 }, par); txt(A.l + 5, A.t + 14, "x₂", { "font-size": 12.5 }, par); X.forEach(function (x, i) {
      var px = A.X(x[0]), py = A.Y(x[1]), c = Y[i] > 0 ? BLUE : RED;
      if (o.alpha && o.alpha[i] > 1e-9) el("circle", { cx: px, cy: py, r: 11, fill: o.alpha[i] >= o.C - 1e-9 ? AMBER : "none", "fill-opacity": 0.45, stroke: AMBER, "stroke-width": 2.6 }, par);
      if (o.hi && o.hi.indexOf(i) >= 0) el("circle", { cx: px, cy: py, r: 15, fill: "none", stroke: PURPLE, "stroke-width": 2.8 }, par);
      if (Y[i] > 0) el("circle", { cx: px, cy: py, r: 6, fill: c, stroke: "#fff", "stroke-width": 1.4 }, par); else el("rect", { x: px - 5.5, y: py - 5.5, width: 11, height: 11, fill: c, stroke: "#fff", "stroke-width": 1.4 }, par);
      if (o.labels) txt(px + 11, py - 8, o.labels[i], { "font-size": 13, "font-weight": 700 }, par);
    });
  }
  function arrow(par, x0, y0, x1, y1, col, w) { var a = Math.atan2(y1 - y0, x1 - x0), h = 9; el("line", { x1: x0, y1: y0, x2: x1 - 5 * Math.cos(a), y2: y1 - 5 * Math.sin(a), stroke: col, "stroke-width": w || 3 }, par); el("polygon", { points: [[x1, y1], [x1 - h * Math.cos(a - 0.45), y1 - h * Math.sin(a - 0.45)], [x1 - h * Math.cos(a + 0.45), y1 - h * Math.sin(a + 0.45)]].map(function (p) { return p[0].toFixed(1) + "," + p[1].toFixed(1); }).join(" "), fill: col }, par); }
  function height(h) { svg.setAttribute("viewBox", "0 0 440 " + h); }
  var HR = [-1.5, 6, -2, 4], SR = [-3.4, 3.4, -2.8, 2.8], ER = [-3, 3.6, -2.6, 3.4], HL = ["x₁", "x₂", "x₃", "x₄", "x₅", "x₆"], ONE = [[BLUE, "class +1 (dots)"], [RED, "class −1 (squares)"]], SVL = [AMBER, "support vector (α &gt; 0)"];
  function bars(vals, cols, names, y, ylab, one) {   // y·f(x) of every point, with the line at 1
    var mx = Math.max(2.5, 1.18 * Math.max.apply(null, vals)), mn = Math.min(0, Math.min.apply(null, vals) - 0.2), n = vals.length, T = [], g; for (g = Math.ceil(mn); g <= mx; g += mx - mn > 7 ? 2 : 1) T.push(g);
    var a = box(svg, 34, y + 18, 396, 116, 0, n, mn, mx, [], T, "", ylab), bw = 396 / n * 0.62;
    vals.forEach(function (v, i) { var u = v * rev, y0 = a.Y(Math.max(0, u)), y1 = a.Y(Math.min(0, u)); el("rect", { x: a.X(i + 0.5) - bw / 2, y: y0, width: bw, height: Math.max(1, y1 - y0), fill: cols[i], opacity: 0.88 }); if (names) { mid(a.X(i + 0.5), y + 150, names[i], { "font-size": 13 }); if (rev === 1) mid(a.X(i + 0.5), y0 - 4, f(v, 2), { "font-size": 11.5 }); } });
    el("line", { x1: 34, x2: 430, y1: a.Y(1), y2: a.Y(1), stroke: GREEN, "stroke-width": 2, "stroke-dasharray": "6 4" }); txt(430, y + 13, one || "green line: 1 = on the kerb", { "text-anchor": "end", "font-size": 11.5, fill: GREEN, "font-weight": 700 });
  }
  var ysOf = function (w, b, X, Y) { return X.map(function (x, i) { return Y[i] * (dot(w, x) + b); }); }, colOf = function (Y) { return Y.map(function (y) { return y > 0 ? BLUE : RED; }); };

  /* ---------- state of the steps ---------- */
  var ANG0 = 60, ang = ANG0, pick = [], rev = 1, cur = null, show = {}, idx = -1, tm = null, DIG = null, digErr = false, PC = {}, OC = {};
  function digWait() { mid(220, 180, digErr ? "The images could not be loaded." : "Loading the images …"); }
  function imgOf(X, i) { return Array.prototype.slice.call(X, i * ND, (i + 1) * ND); }
  function pairFit(C) { if (!PC[C]) { var S = pairSVM(DIG, 4, 9, C, C > 1 ? 4000 : C === 1 ? 1000 : 200); PC[C] = { S: S, te: pairTest(S, DIG, 4, 9), tr: pairTest(S, { Xt: DIG.X, yt: DIG.y }, 4, 9), o: dcdObj(S) }; } return PC[C]; }
  function widthOf(w) { var s = 0; for (var j = 0; j < ND; j++) s += w[j] * w[j]; return 2 / Math.sqrt(s); }
  function nsv(S) { var n = 0; for (var k = 0; k < S.a.length; k++) if (S.a[k] > 1e-9) n++; return n; }
  function tenFit(mode) { if (!OC[mode]) { var M = machines(DIG, mode, 0.1); for (var e = 0; e < 20; e++) M.forEach(dcdEpoch); OC[mode] = { M: M, acc: accuracy(M, mode, DIG.Xt, DIG.yt) }; } return OC[mode]; }
  var bad = {};
  function testIndex(v, mode) { if (!/^bad/.test(v)) return +v; if (!DIG) return 0; if (!bad[mode]) { bad[mode] = []; var M = tenFit(mode).M; for (var t = 0; t < 1000 && bad[mode].length < 2; t++) if (argmax(classScores(M, mode, DIG.Xt, t)) !== DIG.yt[t]) bad[mode].push(t); } return bad[mode][+v.slice(3)]; }
  // best weights when x4 has to keep the score 1 + v; small six-point problem solved by trying the possible pairs
  var DRAW = {
    lines: function (s) { height(352); var A = plane(svg, HR, 350), c = CANDS[s.k], st = streetAt(Math.atan2(c.w[1], c.w[0]) * 180 / Math.PI, HX, HY), m = lineStats(c.w, c.b, HX, HY).margin, n = Math.sqrt(dot(c.w, c.w)); model2(svg, A, c.w, c.b, { k: m * n * rev, kcol: MUTED }); CANDS.forEach(function (q, k) { if (k !== s.k) model2(svg, A, q.w, q.b, { sides: false, street: false, kerbs: false, col: GREY, dash: "3 4" }); }); points(svg, A, HX, HY, { labels: HL }); },
    dist: function (s) {
      height(516); var A = plane(svg, HR, 350), c = CANDS[2], x = HX[s.i], fx = dot(c.w, x) + c.b, ft = [x[0] - fx * c.w[0] / 0.8, x[1] - fx * c.w[1] / 0.8]; model2(svg, A, c.w, c.b, { street: false, kerbs: false });
      el("line", { x1: A.X(x[0]), y1: A.Y(x[1]), x2: A.X(x[0] + rev * (ft[0] - x[0])), y2: A.Y(x[1] + rev * (ft[1] - x[1])), stroke: PURPLE, "stroke-width": 3.4 }); if (rev === 1) txt(A.X((x[0] + ft[0]) / 2) + (s.i === 1 ? -44 : 6), A.Y((x[1] + ft[1]) / 2) + (s.i === 1 ? -8 : 16), f(Math.abs(fx) / Math.sqrt(0.8), 3), { fill: PURPLE, "font-weight": 700, "font-size": 14 });
      points(svg, A, HX, HY, { labels: HL, hi: [s.i] }); var k = rev; rev = 1; bars(ysOf(c.w, c.b, HX, HY).map(function (v) { return v / Math.sqrt(0.8); }), HX.map(function (_, i) { return i === s.i ? PURPLE : GREY; }), HL, 356, "distance to the line", " "); rev = k;
    },
    scale: function (s) {
      height(516); var A = plane(svg, HR, 350), w = [0.8 * s.c, 0.4 * s.c], b = -2.2 * s.c; model2(svg, A, w, b, {}); points(svg, A, HX, HY, { labels: HL });
      [[1, "f = +1", 10, "start"], [-1, "f = −1", -10, "end"]].forEach(function (q) { var y = -1.5, x = (q[0] - b - w[1] * y) / w[0]; var L = q[2] < 0 || A.X(x) > 372; txt(A.X(x) + (L ? -10 : 10), A.Y(y) + 4, q[1], { "font-size": 13.5, "font-weight": 700, fill: AMBER, "text-anchor": L ? "end" : "start" }); }); bars(ysOf(w, b, HX, HY), colOf(HY), HL, 356, "y·f(x)");
    },
    turn: function (s) {
      height(540); var d = s.anim ? ang + (26.565 - ang) * rev : ang, t = streetAt(d, HX, HY), A = plane(svg, HR, 350); if (t.gap > 0) model2(svg, A, t.w, t.b, {}); var c = [2.2, 1.2]; arrow(svg, A.X(c[0]), A.Y(c[1]), A.X(c[0] + 1.3 * t.u[0]), A.Y(c[1] + 1.3 * t.u[1]), PURPLE, 3); points(svg, A, HX, HY, { labels: HL });
      if (t.gap <= 0) mid(235, 40, "no line in this direction separates the points", { fill: RED, "font-weight": 700, "font-size": 13.5 });
      var a = box(svg, 34, 376, 396, 116, -60, 100, -2, 2.5, [-60, -30, 0, 30, 60, 90].map(function (v) { return [v, String(v).replace("-", "−") + "°"]; }), [-2, -1, 0, 1, 2], "direction of w", "width of the empty street"), P = []; for (var g = -60; g <= 100; g += 1) P.push(g); P.push(26.565); P.sort(function (u, v) { return u - v; }); line(P.map(function (g) { return [a.X(g), a.Y(streetAt(g, HX, HY).gap)]; }), GREEN, 2.6); el("line", { x1: 34, x2: 430, y1: a.Y(0), y2: a.Y(0), stroke: MUTED });
      el("circle", { cx: a.X(d), cy: a.Y(t.gap), r: 6, fill: PURPLE, stroke: "#fff", "stroke-width": 1.5 }); shown = d;
    },
    hull: function (s) {
      height(352); var A = plane(svg, HR, 350), H = [[0, 1, 2], [3, 4, 5]]; model2(svg, A, HS.w, HS.b, { sides: false, street: rev === 1, kerbs: rev === 1, op: rev === 1 ? 1 : 0.01 }); H.forEach(function (h, c) { el("polygon", { points: h.map(function (i) { return A.X(HX[i][0]) + "," + A.Y(HX[i][1]); }).join(" "), fill: c ? RED : BLUE, "fill-opacity": 0.18, stroke: c ? RED : BLUE, "stroke-width": 2 }); });
      var p = HX[0], q = HX[3]; el("line", { x1: A.X(q[0]), y1: A.Y(q[1]), x2: A.X(q[0] + (p[0] - q[0]) * Math.min(1, rev * 1.3)), y2: A.Y(q[1] + (p[1] - q[1]) * Math.min(1, rev * 1.3)), stroke: PURPLE, "stroke-width": 3.4 }); if (rev === 1) txt(A.X(2) - 50, A.Y(1.5) - 12, "2.236", { fill: PURPLE, "font-weight": 700, "font-size": 15 }); points(svg, A, HX, HY, { labels: HL });
    },
    bound: function (s) {                    // min 1/2 w^2 with w >= 1
      height(376); var a = box(svg, 40, 26, 388, 310, -0.6, 2.4, -1.2, 2.4, [0, 1, 2], [-1, 0, 1, 2], "w", "value"), L = function (al) { return function (w) { return 0.5 * w * w + al * (1 - w); }; }, cv = function (fn, lo, hi) { var P = []; for (var i = 0; i <= 80; i++) { var w = lo + (hi - lo) * i / 80, v = fn(w); if (v <= 2.4 && v >= -1.2) P.push([a.X(w), a.Y(v)]); } return P; };
      el("rect", { x: a.X(1), y: 26, width: 428 - a.X(1), height: 310, fill: GREEN, opacity: 0.08 }); txt(424, 326, "allowed: w ≥ 1", { "text-anchor": "end", fill: GREEN, "font-weight": 700 }); line(cv(L(0), -0.6, 2.4), GREY, 2, "5 4"); line(cv(L(0), 1, 2.18), INK, 3);
      el("line", { x1: 40, x2: 428, y1: a.Y(0.5), y2: a.Y(0.5), stroke: INK, "stroke-dasharray": "2 4" }); txt(424, a.Y(0.5) + 16, "best allowed value: ½", { "text-anchor": "end" }); el("circle", { cx: a.X(1), cy: a.Y(0.5), r: 6, fill: INK }); var al = s.a, q = al - al * al / 2; if (al) line(cv(L(al), -0.6, 2.4), PURPLE, 3); el("circle", { cx: a.X(al), cy: a.Y(q), r: 6.5, fill: PURPLE, stroke: "#fff", "stroke-width": 1.5 }); txt(Math.min(a.X(al) + (q > 0.45 ? -88 : 10), 330), a.Y(q) + (q > 0.45 ? -12 : 18), "lowest: " + f(q), { fill: PURPLE, "font-weight": 700 });
    },
    six: function (s) { height(s.bars ? 516 : 352); var A = plane(svg, HR, 350); model2(svg, A, HS.w, HS.b, {}); points(svg, A, HX, HY, { labels: HL, alpha: s.alpha ? HS.a : null, C: 1e6 }); if (s.bars) bars(ysOf(HS.w, HS.b, HX, HY), HS.a.map(function (a) { return a > 1e-9 ? AMBER : GREY; }), HL, 356, "y·f(x)"); },
    guess: function (s) { height(516); var g = guess(s.p[0], s.p[1]), A = plane(svg, HR, 350); model2(svg, A, g.w, g.b, {}); el("line", { x1: A.X(HX[s.p[0]][0]), y1: A.Y(HX[s.p[0]][1]), x2: A.X(HX[s.p[1]][0]), y2: A.Y(HX[s.p[1]][1]), stroke: PURPLE, "stroke-width": 2.6, "stroke-dasharray": "4 3" }); points(svg, A, HX, HY, { labels: HL, hi: s.p }); bars(g.ys, g.ys.map(function (v, i) { return s.p.indexOf(i) >= 0 ? PURPLE : v < 1 - 1e-9 ? RED : GREEN; }), HL, 356, "y·f(x)"); },
    force: function () {
      height(352); var A = plane(svg, HR, 350); model2(svg, A, HS.w, HS.b, {});
      [[0, -1], [3, 1]].forEach(function (z) { var x = HX[z[0]], k = 1.118 * rev, u = [0.8944, 0.4472], e = [x[0] + z[1] * k * u[0], x[1] + z[1] * k * u[1]]; if (rev > 0.05) arrow(svg, A.X(x[0]), A.Y(x[1]), A.X(e[0]), A.Y(e[1]), AMBER, 4); }); txt(A.X(2.9), A.Y(1.2), "push 0.4", { fill: AMBER, "font-weight": 700, "font-size": 14 }); txt(A.X(0.2), A.Y(0.55), "push 0.4", { fill: AMBER, "font-weight": 700, "font-size": 14 }); points(svg, A, HX, HY, { labels: HL, alpha: HS.a, C: 1e6 });
    },
    price: function (s) {
      height(560); var v = s.v, A = plane(svg, HR, 330), a = (2 + v) / 5, w = [2 * a, a], b = 1 - dot(w, HX[0]); model2(svg, A, w, b, {}); points(svg, A, HX, HY, { labels: HL, hi: [3] });
      var B = box(svg, 40, 362, 388, 156, -0.6, 0.6, 0.15, 0.75, [-0.5, 0, 0.5], [0.2, 0.4, 0.6], "extra score v demanded from x₄", "½‖w‖²"), P = [], T = [[B.X(-0.6), B.Y(0.16)], [B.X(0.6), B.Y(0.64)]]; for (var i = -16; i <= 30; i++) P.push([B.X(i / 50), B.Y(priceSix(i / 50))]); line(T, AMBER, 2.4, "6 4"); line(P, GREEN, 3); el("circle", { cx: B.X(v), cy: B.Y(priceSix(v)), r: 6.5, fill: PURPLE, stroke: "#fff", "stroke-width": 1.5 }); txt(B.X(0.2), B.Y(0.36), "slope α₄ = 0.4", { fill: AMBER, "font-weight": 700 });
    },
    eight: function (s) {
      height(516); var A = plane(svg, ER, 350), w = [4 / 7, 4 / 7], b = -3 / 7, al = EIGHT[s.k]; model2(svg, A, w, b, {}); points(svg, A, EX8, EY8, { alpha: al, C: 1e6, labels: ["1", "2", "3", "4", "5", "6", "7", "8"] });
      var a = box(svg, 34, 374, 396, 116, 0, 8, 0, 0.4, [], [0, 0.1, 0.2, 0.3], "", "multiplier α of every point"); al.forEach(function (v, i) { el("rect", { x: a.X(i + 0.2), y: a.Y(v), width: 30, height: Math.max(1, 490 - a.Y(v)), fill: v > 1e-9 ? AMBER : GREY }); mid(a.X(i + 0.5), 506, String(i + 1), { "font-size": 13 }); if (v > 1e-9) mid(a.X(i + 0.5), a.Y(v) - 4, f(v), { "font-size": 11.5 }); });
    },
    soft: function (s) {
      height(516); var q = s.R, A = plane(svg, SR, 350); model2(svg, A, q.w, q.b, {}); if (s.slack) SD.X.forEach(function (x, i) { var y = SD.Y[i], fx = dot(q.w, x) + q.b, xi = 1 - y * fx, n = dot(q.w, q.w); if (xi > 1e-6) el("line", { x1: A.X(x[0]), y1: A.Y(x[1]), x2: A.X(x[0] + rev * y * xi * q.w[0] / n), y2: A.Y(x[1] + rev * y * xi * q.w[1] / n), stroke: PURPLE, "stroke-width": 3 }); });
      points(svg, A, SD.X, SD.Y, { alpha: s.ring ? q.a : null, C: s.C, hi: s.hi });
      if (s.sweep) sweepPlot(s.C); else { var ys = ysOf(q.w, q.b, SD.X, SD.Y); bars(ys, s.ring ? q.a.map(function (a) { return a < 1e-9 ? GREY : a >= s.C - 1e-9 ? AMBER : GREEN; }) : colOf(SD.Y), null, 356, "y·f(x) of the twenty points", s.slack ? "below the green line: pays" : null); }
    },
    loss: function (s) {
      height(376); var a = box(svg, 40, 26, 388, 310, -2, 3, 0, 3.4, [-2, -1, 0, 1, 2, 3], [0, 1, 2, 3], "m = y·f(x)", "loss"), F = LOSS, P; F.forEach(function (q) { P = []; for (var i = 0; i <= 250; i++) { var m = -2 + i / 50, v = q.f(m); if (v <= 3.4) P.push([a.X(m), a.Y(v)]); else if (P.length) break; } if (q.k === "01") P = [[a.X(-2), a.Y(1)], [a.X(0), a.Y(1)], [a.X(0), a.Y(0)], [a.X(3), a.Y(0)]]; line(P, q.c, q.k === "hinge" ? 3.4 : 2.2, q.k === "hinge" ? "" : "6 4"); });
      el("line", { x1: a.X(s.m), x2: a.X(s.m), y1: 26, y2: 336, stroke: INK, "stroke-dasharray": "3 3" }); F.forEach(function (q) { var v = q.f(s.m); if (v <= 3.4) el("circle", { cx: a.X(s.m), cy: a.Y(v), r: 5.5, fill: q.c, stroke: "#fff", "stroke-width": 1.4 }); }); mid(a.X(-1), 20, "wrong side", { fill: RED, "font-weight": 700 }); mid(a.X(0.5), 20, "in the street", { fill: AMBER, "font-weight": 700 }); mid(a.X(2), 20, "safe", { fill: GREEN, "font-weight": 700 });
    },
    pair: function (s) {
      height(540); var p = pairStep(s.k), h = SOFT.hist[s.k], n = SOFT.hist[s.k + 1], A = plane(svg, SR, 330); model2(svg, A, rev < 1 ? h.w : n.w, rev < 1 ? h.b : n.b, {}); points(svg, A, SD.X, SD.Y, { alpha: rev < 1 ? h.a : n.a, C: 1, hi: [p.i, p.j] });
      var big = p.clipped ? Math.min(p.tfree * 1.3, p.tbox * 4) : Math.min(p.tbox * 1.2, p.tfree * 2.1), y0 = p.D0, y1 = p.D(Math.min(p.tfree, big)), pad = (y1 - y0) * 0.25 + 1e-6, a = box(svg, 48, 358, 380, 140, 0, big, y0 - pad, y1 + pad, [0, big / 2, big].map(function (v) { return [v, f(v, 2)]; }), [[y0, f(y0, 2)], [y1, f(y1, 2)]], "step t along the pair", "dual objective"), P = []; for (var i = 0; i <= 60; i++) P.push([a.X(big * i / 60), a.Y(Math.max(y0 - pad, p.D(big * i / 60)))]);
      if (p.tbox < big) { el("rect", { x: a.X(p.tbox), y: 358, width: 428 - a.X(p.tbox), height: 140, fill: RED, opacity: 0.12 }); txt(424, 374, "outside the box", { "text-anchor": "end", fill: RED, "font-weight": 700 }); } line(P, GREEN, 3); var t = p.t * rev; el("circle", { cx: a.X(t), cy: a.Y(p.D(t)), r: 7, fill: PURPLE, stroke: "#fff", "stroke-width": 1.6 });
    },
    smo: function (s) {
      var N = SOFT.hist.length - 1, k = s.anim ? Math.round(N * rev) : s.k, h = SOFT.hist[k]; height(560); var A = plane(svg, SR, 330); model2(svg, A, h.w, h.b, {}); points(svg, A, SD.X, SD.Y, { alpha: h.a, C: 1, hi: k < N ? [h.i, h.j] : [] });
      var a = box(svg, 40, 362, 388, 150, 0, N, 0, 20, [0, 20, 40, 60, N], [0, 5, 10, 15, 20], "SMO iteration", "objective"); line(SOFT.hist.slice(0, k + 1).map(function (q, i) { return [a.X(i), a.Y(Math.min(20, q.P))]; }), RED, 2.6); line(SOFT.hist.slice(0, k + 1).map(function (q, i) { return [a.X(i), a.Y(q.D)]; }), GREEN, 2.6); txt(424, 380, "primal " + f(h.P), { "text-anchor": "end", fill: RED, "font-weight": 700 }); txt(424, 398, "dual " + f(h.D), { "text-anchor": "end", fill: GREEN, "font-weight": 700 }); shown = k;
    },
    sub: function (s) {
      var k = Math.round(s.n * rev), q = SUB[k], N = 400; height(560); var A = plane(svg, SR, 330); model2(svg, A, SOFT.w, SOFT.b, { sides: false, street: false, kerbs: false, col: GREY, dash: "4 4" }); if (k) model2(svg, A, q.w, q.b, {}); points(svg, A, SD.X, SD.Y, { hi: k ? [] : null });
      var a = box(svg, 40, 362, 388, 150, 0, N, 2, 8, [0, 100, 200, 300, 400], [2, 4, 6, 8], "step of gradient descent", "primal objective"); el("line", { x1: 40, x2: 428, y1: a.Y(SOFT.D), y2: a.Y(SOFT.D), stroke: GREEN, "stroke-width": 2, "stroke-dasharray": "6 4" }); txt(424, a.Y(SOFT.D) - 6, "best value of the dual: 2.9986", { "text-anchor": "end", fill: GREEN, "font-weight": 700 }); line(SUB.slice(0, k + 1).map(function (z, i) { return [a.X(i), a.Y(Math.min(8, z.J))]; }), RED, 2.2); shown = k;
    },
    dig: function (s) {
      if (!DIG) return digWait(); height(420); var Q = pairFit(s.C), w = Q.S.w, m = 0, j; for (j = 0; j < ND; j++) m = Math.max(m, Math.abs(w[j])); txt(12, 18, "the 196 weights", { "font-weight": 700, "font-size": 14 }); gridImg(svg, Array.prototype.slice.call(w, 0, ND).map(function (v) { return -v / m; }), 12, 26, 11, redblue);
      txt(190, 44, "blue: ink here speaks for a 4", { fill: BLUE, "font-weight": 700 }); txt(190, 64, "red: ink here speaks for a 9", { fill: RED, "font-weight": 700 }); [[0, "a 4", 4], [1, "a 9", 9]].forEach(function (z) { var i = Q.te.idx.filter(function (t) { return DIG.yt[t] === z[2]; })[2]; gridImg(svg, imgOf(DIG.Xt, i), 190 + 120 * z[0], 82, 7, grey); });
      var sc = Q.te.s, hi = Math.max.apply(null, sc.map(Math.abs)), B = 36, st = 2 * hi / B, H = [[], []], a, mx = 0; for (j = 0; j < B; j++) { H[0].push(0); H[1].push(0); } sc.forEach(function (v, k) { var b = Math.min(B - 1, Math.floor((v + hi) / st)); H[DIG.yt[Q.te.idx[k]] === 4 ? 0 : 1][b]++; }); for (j = 0; j < B; j++) mx = Math.max(mx, H[0][j] + H[1][j]);
      var tk = [1, 2, 5, 10].filter(function (z) { return hi / z <= 4; })[0] || 20, T = []; for (j = -Math.floor(hi / tk) * tk; j <= hi; j += tk) T.push([j, String(j).replace("-", "−")]); a = box(svg, 34, 220, 396, 160, -hi, hi, 0, mx + 2, T, [0, 10, 20].filter(function (z) { return z <= mx + 2; }), "score f(x) of the test images", "images"); el("rect", { x: a.X(-Math.min(1, hi)), y: 220, width: a.X(Math.min(1, hi)) - a.X(-Math.min(1, hi)), height: 160, fill: "#fef3c7" });
      for (j = 0; j < B; j++) [[0, BLUE, 0], [1, RED, H[0][j]]].forEach(function (z) { var n = H[z[0]][j]; if (n) el("rect", { x: a.X(-hi + j * st) + 0.6, y: a.Y((z[2] + n) * rev), width: 396 / B - 1.2, height: a.Y(z[2] * rev) - a.Y((z[2] + n) * rev), fill: z[1], opacity: 0.88 }); }); el("line", { x1: a.X(0), x2: a.X(0), y1: 220, y2: 380, stroke: INK, "stroke-width": 2 });
    },
    svimg: function (s) {
      if (!DIG) return digWait(); height(390); var Q = pairFit(0.1), S = Q.S, all = S.idx.map(function (i, k) { return { i: i, y: S.y[k], a: S.a[k], m: S.y[k] * score(S.w, DIG.X, i) }; }), L = s.k === "sv" ? all.filter(function (z) { return z.a >= 0.1 - 1e-12; }).sort(function (u, v) { return u.m - v.m; }) : all.filter(function (z) { return z.a < 1e-12; }).sort(function (u, v) { return v.m - u.m; });
      [[1, "labelled 4", BLUE], [-1, "labelled 9", RED]].forEach(function (z, r) { txt(12, 20 + 190 * r, z[1], { fill: z[2], "font-weight": 700, "font-size": 14 }); L.filter(function (q) { return q.y === z[0]; }).slice(0, 10).forEach(function (q, k) { var x = 12 + 85 * (k % 5), y = 28 + 190 * r + 80 * Math.floor(k / 5); gridImg(svg, imgOf(DIG.X, q.i), x, y, 4.3, grey); mid(x + 30, y + 74, q.m.toFixed(2).replace("-", "−"), { "font-size": 11.5 }); }); });
    },
    ten: function (s) {
      if (!DIG) return digWait(); height(390); var T = tenFit(s.mode), i = testIndex(s.i, s.mode), v = classScores(T.M, s.mode, DIG.Xt, i), k = argmax(v), y = DIG.yt[i], S = s.mode === "rest" ? v : v.map(Math.round); txt(12, 20, "test image: " + a_(y), { "font-weight": 700, "font-size": 14 }); gridImg(svg, imgOf(DIG.Xt, i), 12, 28, 9, grey);
      if (s.mode === "rest") { var w = T.M[k].w, m = 0, j; for (j = 0; j < ND; j++) m = Math.max(m, Math.abs(w[j])); txt(190, 20, "weights of the machine for " + k, { "font-weight": 700, "font-size": 14 }); gridImg(svg, Array.prototype.slice.call(w, 0, ND).map(function (q) { return -q / m; }), 190, 28, 9, redblue); } else { txt(180, 50, "45 machines vote.", { "font-size": 15, "font-weight": 700 }); txt(180, 76, "Every digit takes part in 9 duels."); txt(180, 98, "The digit with most wins is the answer."); }
      scoreBars(svg, S, k, y, 186, 170, s.mode === "rest" ? "score of each machine" : "votes");
    },
    tune: function (s) {
      height(376); var a = box(svg, 48, 26, 380, 300, -3, 1, 0.6, 1, [-3, -2, -1, 0, 1].map(function (e) { return [e, String(Math.pow(10, e))]; }), [0.6, 0.7, 0.8, 0.9, 1].map(function (v) { return [v, pc(v, 0)]; }), "C", "right answers"), n = Math.max(2, Math.round(CURVE.C.length * rev)); [["tr", GREY], ["va", AMBER]].forEach(function (q) { var P = CURVE.C.slice(0, n).map(function (c, i) { return [a.X(Math.log10(c)), a.Y(CURVE[q[0]][i])]; }); line(P, q[1], 2.8); P.forEach(function (p) { el("circle", { cx: p[0], cy: p[1], r: 4.5, fill: q[1] }); }); });
      var i = CURVE.C.indexOf(s.C); el("line", { x1: a.X(Math.log10(s.C)), x2: a.X(Math.log10(s.C)), y1: 26, y2: 326, stroke: INK, "stroke-dasharray": "3 3" });
    },
  };
  var shown = 0, EIGHT = [];
  (function () { // the optimal multipliers of the eight points form a segment: both ends and the middle
    var a = E8.a.slice(), I = [0, 1, 5, 7], d = [0, 0, 0, 0, 0, 0, 0, 0];   // direction d with sum d_i y_i = 0 and sum d_i y_i x_i = 0: (1,1.5)-(2,.5) = (-1,1) and (-2,1)-(.5,-1.5) = 2.5(-1,1)
    d[0] = 1; d[1] = -1; d[5] = 0.4; d[7] = -0.4; var lo = -Infinity, hi = Infinity; I.forEach(function (i) { if (d[i] > 0) lo = Math.max(lo, -a[i] / d[i]); else hi = Math.min(hi, a[i] / -d[i]); }); [lo, (lo + hi) / 2, hi].forEach(function (t) { EIGHT.push(a.map(function (v, i) { v += t * d[i]; return Math.abs(v) < 1e-9 ? 0 : v; })); });
  })();
  var LOSS = [{ k: "01", n: "wrong or right", c: MUTED, f: function (m) { return m > 0 ? 0 : 1; } }, { k: "log", n: "logistic (03-06)", c: PURPLE, f: function (m) { return Math.log(1 + Math.exp(-m)); } }, { k: "sq", n: "squared hinge", c: GREEN, f: function (m) { return m < 1 ? (1 - m) * (1 - m) : 0; } }, { k: "hinge", n: "hinge", c: AMBER, f: function (m) { return Math.max(0, 1 - m); } }];
  function sweepPlot(C) {
    var a = box(svg, 34, 374, 396, 106, -2, 2, 0, 20, [[-2, "0.01"], [-1, "0.1"], [0, "1"], [1, "10"], [2, "100"]], [0, 10, 20], "C", "count or width"); [["nsv", AMBER, ""], ["inside", PURPLE, "4 3"], ["err", RED, ""], ["width", GREEN, ""]].forEach(function (q) { line(SWEEP.map(function (z) { return [a.X(Math.log10(z.C)), a.Y(z.st[q[0]])]; }), q[1], 2.4, q[2]); }); el("line", { x1: a.X(Math.log10(C)), x2: a.X(Math.log10(C)), y1: 374, y2: 480, stroke: INK, "stroke-dasharray": "3 3" });
  }
  function scoreBars(par, v, k, y, top, h, lab) {   // ten bars, also negative ones
    var lo = Math.min(0, Math.min.apply(null, v)), hi = Math.max(0.5, Math.max.apply(null, v)), Y = function (u) { return top + 26 + (h - 44) * (hi - u) / (hi - lo); }; txt(12, top + 4, lab, { "font-weight": 700 }, par); el("line", { x1: 12, x2: 430, y1: Y(0), y2: Y(0), stroke: MUTED }, par);
    v.forEach(function (u, d) { var x = 18 + 41 * d; el("rect", { x: x, y: Math.min(Y(0), Y(u)), width: 30, height: Math.max(1, Math.abs(Y(u) - Y(0))), fill: d === k ? AMBER : GREY }, par); mid(x + 15, u >= 0 ? Y(u) - 4 : Y(u) + 12, f(u, 1).replace("-", "−"), { "font-size": 11 }, par); mid(x + 15, top + h + 14, d, { "font-size": 14, "font-weight": d === k || d === y ? 700 : 400, fill: d === y ? GREEN : INK }, par); });
  }
  // right answers of ten one-against-the-rest machines trained on the first 3,000 images: on these images and on the next 1,000
  var CURVE = { C: [0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1, 3], tr: [0.7527, 0.7993, 0.8613, 0.8957, 0.9143, 0.927, 0.9377, 0.947], va: [0.729, 0.774, 0.859, 0.894, 0.903, 0.905, 0.9, 0.895] };
  function draw() { wipe(svg); height(376); DRAW[show.view](show); legend(show.legend); }

  /* ---------- the steps ---------- */
  function tup(v, k) { return "(" + v.map(function (q) { return f(q, k); }).join(",\\ ") + ")"; }
  function getSteps() {
    var S = [], Kt = "\\begin{pmatrix}" + HX.map(function (a) { return HX.map(function (b) { return dot(a, b); }).join(" & "); }).join(" \\\\ ") + "\\end{pmatrix}";
    /* 1 · the street */
    S.push({ phase: "m", title: "Many lines are perfect", text: "Three blue points of class $+1$ and three red points of class $-1$. All three lines separate them without a mistake. Which one would you trust with a <b>new</b> point? A line that passes close to a training point fails as soon as a new point lands slightly beside it. So we look at the empty street around each line: how far away is the closest point?",
      ctl: [{ label: "line", vals: [[0, "A"], [1, "B"], [2, "C"]], def: 0 }], texf: function (k) { return ["\\text{margin of " + "ABC"[k] + "} = \\min_i \\frac{y_i\\,(\\mathbf w^\\top \\mathbf x_i + b)}{\\lVert \\mathbf w \\rVert} " + eqT(lineStats(CANDS[k].w, CANDS[k].b, HX, HY).margin)]; }, show: function (k) { return { view: "lines", k: k, anim: 700, legend: ONE.concat([["#fde68a", "empty street"]]) }; }, read: function (k) { return "Line " + CANDS[k].name + ": the closest point is <b>" + f(lineStats(CANDS[k].w, CANDS[k].b, HX, HY).margin) + "</b> away."; } });
    S.push({ phase: "m", title: "How far is a point from the line?", text: "The vector $\\mathbf w$ is perpendicular to the line. If we walk a distance $r$ along $\\mathbf w$, the score $f(\\mathbf x) = \\mathbf w^\\top \\mathbf x + b$ grows by $r\\,\\lVert \\mathbf w \\rVert$. So the score divided by $\\lVert \\mathbf w \\rVert$ is the distance. The label $y_i$ makes it positive on the correct side.",
      ctl: [{ label: "point", vals: HL.map(function (l, i) { return [i, l]; }), def: 3 }], texf: function (i) { var x = HX[i], v = dot(CANDS[2].w, x) - 2.2; return ["f(\\mathbf x) = 0.8 \\cdot " + (x[0] < 0 ? "(" + x[0] + ")" : x[0]) + " + 0.4 \\cdot " + (x[1] < 0 ? "(" + x[1] + ")" : x[1]) + " - 2.2 = " + f(v), "\\text{distance} = \\frac{y f}{\\lVert \\mathbf w \\rVert} \\approx \\frac{" + f(HY[i] * v) + "}{" + f(Math.sqrt(0.8), StepperUtil.digits([Math.sqrt(0.8)], 4, 4, function (z) { return HY[i] * v / z[0]; })) + "} \\approx " + f(HY[i] * v / Math.sqrt(0.8), 4)]; }, show: function (i) { return { view: "dist", i: i, anim: 700, legend: ONE.concat([[PURPLE, "distance to line C"]]) }; } });
    S.push({ phase: "m", title: "Fix the scale", text: "Twice $\\mathbf w$ and twice $b$ give <b>the same line</b>, but every score doubles. We use this freedom: scale so that the closest points get exactly $y f(\\mathbf x) = 1$. Then the two <b>kerbs</b> $f = +1$ and $f = -1$ touch the closest points. Each is $1/\\lVert \\mathbf w \\rVert$ away from the middle, so the street is $2/\\lVert \\mathbf w \\rVert$ wide. A wide street means a <b>short</b> $\\mathbf w$.",
      ctl: [{ label: "multiply w and b by", vals: [[0.6, "0.6"], [1, "1"], [2, "2"]], def: 2 }], texf: function (c) { return ["\\mathbf w = " + tup([0.8 * c, 0.4 * c]) + ",\\quad b = " + f(-2.2 * c), "\\frac{2}{\\lVert \\mathbf w \\rVert} \\approx \\frac{2}{" + f(c * Math.sqrt(0.8), StepperUtil.digits([c * Math.sqrt(0.8)], 4, 3, function (z) { return 2 / z[0]; })) + "} \\approx " + f(2 / c / Math.sqrt(0.8))]; }, show: function (c) { return { view: "scale", c: c, legend: ONE.concat([["#fde68a", "between the kerbs"]]) }; }, read: function (c) { return c === 1 ? "The closest points have y·f(x) = 1. This is the right scale." : c > 1 ? "The kerbs are too close: every point has y·f(x) above 1. We can still shrink <b>w</b>." : "Three points (x₁, x₄ and x₅) have y·f(x) below 1. They stand between the kerbs: <b>w</b> is too short."; } });
    S.push({ phase: "m", title: "Turn the street", text: "Now search for the widest street by hand. <b>Drag</b> on the picture to turn $\\mathbf w$ (the purple arrow). For each direction we make the empty street as wide as possible; the curve below records the width. It has a single peak. At the peak the street gets stuck between two points: it touches one on each side.",
      ctl: [{ again: "▶ Turn to the best direction" }], show: function () { return { view: "turn", drag: true, anim: replay ? 2600 : 0, done: function () { ang = 26.565; show.anim = 0; }, legend: [[PURPLE, "direction of w"], [GREEN, "width for every direction"]] }; }, read: function () { var g = streetAt(shown, HX, HY).gap; return "Direction " + f(shown, 1) + "°: " + (g > 0 ? "the street is <b>" + f(g) + "</b> wide" + (g > 2.2355 ? ", the widest possible (best direction ≈ 26.6°)." : ".") : "the classes overlap, there is no street."); } });
    S.push({ phase: "m", title: "The shortest bridge", text: "Another way to see the same thing. Stretch a rubber band around each class. The widest street stands at right angles to the <b>shortest bridge</b> between the two bands, and the line cuts the bridge in the middle. Here the bridge joins $\\mathbf x_1$ and $\\mathbf x_4$. All other points could move a little and nothing would change.",
      tex: ["\\lVert \\mathbf x_1 - \\mathbf x_4 \\rVert = \\sqrt{2^2 + 1^2} \\approx 2.236"], ctl: [{ again: "▶ Build the bridge" }], show: function () { return { view: "hull", anim: 1600, legend: ONE.concat([[PURPLE, "shortest bridge"]]) }; } });
    /* 2 · the dual */
    S.push({ phase: "d", title: "A price for breaking the rule", text: "The best street is a problem with <b>constraints</b>. Practise on the smallest one: make $\\tfrac12 w^2$ small, but $w$ must be at least 1. Instead of forbidding $w < 1$ we charge a price $\\alpha \\ge 0$ for it. Whatever the price, the lowest point of the purple curve is never above the best allowed value: it is a <b>lower bound</b>. The best price gives the best bound, and here it touches: $\\alpha = 1$.",
      ctl: [{ label: "price α", vals: [[0, "0"], [0.5, "0.5"], [1, "1"], [1.5, "1.5"], [2, "2"]], def: 0.5 }], texf: function (a) { return ["\\mathcal L(w, \\alpha) = \\tfrac12 w^2 + \\alpha\\,(1 - w)", "\\min_w \\mathcal L = \\alpha - \\tfrac12 \\alpha^2 " + eqT(a - a * a / 2)]; }, show: function (a) { return { view: "bound", a: a, legend: [[INK, "½w², allowed part"], [PURPLE, "with the price α"]] }; } });
    S.push({ phase: "d", title: "The Lagrangian of the SVM", text: "The SVM has one rule per point: $y_i f(\\mathbf x_i) \\ge 1$. So every point gets its own price $\\alpha_i \\ge 0$. For fixed prices we look for the lowest point, by setting the derivatives to zero. Two facts fall out. $\\mathbf w$ is a <b>weighted sum of the training points</b>, and the weights of both classes balance.",
      tex: ["\\min_{\\mathbf w, b}\\ \\tfrac12 \\lVert \\mathbf w \\rVert^2 \\ \\ \\text{s.t.}\\ \\ y_i f(\\mathbf x_i) \\ge 1", "\\mathcal L = \\tfrac12 \\lVert \\mathbf w \\rVert^2 + \\sum_i \\alpha_i \\big[1 - y_i f(\\mathbf x_i)\\big]", "\\mathbf w = \\sum_i \\alpha_i y_i \\mathbf x_i, \\qquad \\sum_i \\alpha_i y_i = 0"], show: { view: "six", legend: ONE } });
    S.push({ phase: "d", title: "The dual: only dot products", text: "Put the two facts back into $\\mathcal L$, and $\\mathbf w$ and $b$ disappear. What remains is the <b>dual problem</b>: choose the prices that give the highest bound. The points enter only through their dot products, collected in the table $K$. Later we will replace this table and get curved borders (03-11).",
      tex: ["\\max_{\\boldsymbol\\alpha}\\ \\sum_i \\alpha_i - \\tfrac12 \\sum_{i,j} \\alpha_i \\alpha_j y_i y_j\\, \\mathbf x_i^\\top \\mathbf x_j", "\\alpha_i \\ge 0, \\quad \\textstyle\\sum_i \\alpha_i y_i = 0", "K = " + Kt], show: { view: "six", legend: ONE } });
    S.push({ phase: "d", title: "Solve it by hand", text: "Guess which two points hold the street. The balance forces equal prices $\\alpha$, so $\\mathbf w = \\alpha(\\mathbf x_i - \\mathbf x_j)$. Both must have $y f(\\mathbf x) = 1$: that gives $\\alpha$. Then <b>check the other points</b>. If one of them has a value below 1, it stands in the street and the guess was wrong.",
      ctl: [{ label: "guess", vals: [["0,3", "x₁ and x₄"], ["0,4", "x₁ and x₅"], ["1,3", "x₂ and x₄"], ["2,3", "x₃ and x₄"]], def: "0,4" }], texf: function (p) { p = p.split(",").map(Number); var g = guess(p[0], p[1]); return ["\\alpha = \\frac{2}{\\lVert \\mathbf x_" + (p[0] + 1) + " - \\mathbf x_" + (p[1] + 1) + " \\rVert^2} = \\frac{2}{" + g.d2 + "} " + eqT(g.a), "\\mathbf w " + (exact(g.w[0]) && exact(g.w[1]) ? "=" : "\\approx") + tup(g.w) + ",\\quad b " + eqT(g.b)]; }, show: function (p) { return { view: "guess", p: p.split(",").map(Number), legend: [[PURPLE, "guessed pair"], [GREEN, "y·f(x) at least 1"], [RED, "y·f(x) below 1"]] }; }, read: function (p) { p = p.split(",").map(Number); var g = guess(p[0], p[1]); return g.bad.length ? "Wrong guess: " + g.bad.map(function (i) { return HL[i]; }).join(", ") + (g.bad.length > 1 ? " stand" : " stands") + " in the street." : "Every y·f(x) is at least 1: <b>solved</b>. ½‖w‖² = 0.4, and the dual gives 0.8 − 0.4 = 0.4 as well."; } });
    S.push({ phase: "d", title: "Who holds the street?", text: "At the solution, every point obeys one of two rules. Either it stands exactly on its kerb, or its price is zero. The product of both is always 0; this is called <b>complementary slackness</b>. The points with $\\alpha_i > 0$ are the <b>support vectors</b>. Imagine them pushing against the street. The two pushes are equal and opposite, so the street stands still.",
      tex: ["\\alpha_i\\,\\big[y_i f(\\mathbf x_i) - 1\\big] = 0"], html: tbl(["point", "y", "y·f(x)", "α"], HX.map(function (x, i) { return [HL[i] + " (" + x.join(", ").replace("-", "−") + ")", HY[i] > 0 ? "+1" : "−1", f(HY[i] * (dot(HS.w, x) + HS.b)), f(HS.a[i])]; }), [0, 3]), ctl: [{ again: "▶ Push" }], show: function () { return { view: "force", anim: 1200, legend: ONE.concat([SVL]) }; } });
    S.push({ phase: "d", title: "What the price means", text: "The multiplier is a real price. Demand a bit more from $\\mathbf x_4$: $y_4 f(\\mathbf x_4) = 1 + v$ instead of 1. With a negative $v$ we demand less. For $v > 0$ the street gets narrower and $\\tfrac12 \\lVert \\mathbf w \\rVert^2$ rises, for small $v$ by about $\\alpha_4 v$: the slope of the curve at 0 is the multiplier 0.4. The points behind the kerbs have $\\alpha = 0$: a small extra demand on them costs nothing.",
      ctl: [{ label: "extra score v", vals: [[-0.3, "−0.3"], [-0.1, "−0.1"], [0, "0"], [0.2, "0.2"], [0.5, "0.5"]], def: 0.2 }], texf: function (v) { return ["\\tfrac12 \\lVert \\mathbf w \\rVert^2 = \\frac{(2 + v)^2}{10} " + eqT(priceSix(v)), "0.4 + \\alpha_4 v " + eqT(0.4 + 0.4 * v)]; }, show: function (v) { return { view: "price", v: v, legend: [[GREEN, "best ½‖w‖²"], [AMBER, "price line"]] }; } });
    S.push({ phase: "d", title: "One street, many price lists", text: "Eight points, and four of them stand on the kerbs. The best street is unique, but the prices are not: we can shift the load between the four points, just as a table with four legs can put more weight on one leg or another. The sum $\\sum \\alpha_i y_i \\mathbf x_i$ stays the same. So a point on the kerb <i>may</i> have $\\alpha = 0$. Only the reverse is certain: $\\alpha > 0$ means on the kerb.",
      tex: ["\\mathbf w = (\\tfrac47,\\ \\tfrac47), \\quad b = -\\tfrac37", "\\text{width} = \\frac{2}{\\lVert \\mathbf w \\rVert} \\approx 2.475"], ctl: [{ label: "prices", vals: [[0, "one end"], [1, "middle"], [2, "other end"]], def: 1 }], show: function (k) { return { view: "eight", k: k, legend: ONE.concat([SVL]) }; }, read: function (k) { var a = EIGHT[k], w = [0, 0], s = 0; a.forEach(function (v, i) { w[0] += v * EY8[i] * EX8[i][0]; w[1] += v * EY8[i] * EX8[i][1]; s += v; }); return "Σ α y x ≈ (" + f(w[0], 4) + ", " + f(w[1], 4) + "), dual value ≈ " + f(s - 0.5 * dot(w, w), 4) + ", " + a.filter(function (v) { return v > 1e-9; }).length + " support vectors."; } });
    /* 3 · soft margin */
    S.push({ phase: "s", title: "When the classes touch", text: "Real classes come close or overlap. Then a strict street is tiny or impossible. The <b>soft margin</b> lets a point break the rule, but it has to pay. The purple bars show the <b>slack</b> $\\xi_i$ of the points that are on the wrong side of their own kerb (a bar is $\\xi_i / \\lVert \\mathbf w \\rVert$ long). Each unit costs $C$. The machine now balances a wide street against the bill.",
      tex: ["\\min_{\\mathbf w, b, \\boldsymbol\\xi}\\ \\tfrac12 \\lVert \\mathbf w \\rVert^2 + C \\sum_i \\xi_i", "\\text{s.t. } y_i f(\\mathbf x_i) \\ge 1 - \\xi_i, \\ \\ \\xi_i \\ge 0"], ctl: [{ label: "price C", vals: [[0.1, "0.1"], [1, "1"]], def: 0.1 }, { again: "▶ Draw the slack" }], show: function (C) { return { view: "soft", R: SWEEP.filter(function (z) { return z.C === C; })[0].R, C: C, slack: true, anim: 1400, legend: ONE.concat([[PURPLE, "slack ξ"]]) }; }, read: function (C) { var s = SWEEP.filter(function (z) { return z.C === C; })[0].st; return "C = " + C + ": the street is " + f(s.width) + " wide, " + s.inside + " points pay, and " + s.err + " of them is even on the wrong side of the line. The slack adds up to " + f((SWEEP.filter(function (z) { return z.C === C; })[0].R.P - 2 / s.width / s.width) / C) + "."; } });
    S.push({ phase: "s", title: "The hinge loss", text: "The slack is nothing but a loss: $\\max(0, 1 - m)$ with $m = y f(\\mathbf x)$. It looks like a hinge. Compare it with the loss of logistic regression. The logistic loss is never quite zero, so <b>every</b> point keeps pulling a little. The hinge is exactly zero from $m = 1$ on. Safe points stop pulling. That is why the price of every safe point is zero.",
      ctl: [{ label: "m", vals: [[-1, "−1"], [0, "0"], [0.5, "0.5"], [1, "1"], [2, "2"]], def: 0.5 }], show: function (m) { return { view: "loss", m: m, legend: LOSS.map(function (q) { return [q.c, q.n]; }) }; }, texf: function (m) { return ["\\text{hinge} = \\max(0,\\ 1 - " + (m < 0 ? "(" + m + ")" : m) + ") " + eqT(LOSS[3].f(m)), "\\text{logistic} = \\ln(1 + e^{" + -m + "}) " + eqT(LOSS[1].f(m))]; } });
    S.push({ phase: "s", title: "A price limit: the box", text: "In the dual only one thing changes: no price may be higher than $C$. That gives <b>three kinds of points</b>. Price 0: on the kerb or safely behind it. A price in between: exactly on the kerb; these points fix $b$. Price $C$: inside the street or on the wrong side (filled rings).",
      tex: ["\\begin{aligned} \\alpha_i = 0 &\\Rightarrow y_i f \\ge 1 \\\\ 0 < \\alpha_i < C &\\Rightarrow y_i f = 1 \\\\ \\alpha_i = C &\\Rightarrow y_i f \\le 1 \\end{aligned}"], show: { view: "soft", R: SOFT, C: 1, ring: true, legend: [[GREY, "α = 0"], [GREEN, "0 &lt; α &lt; C (open ring)"], [AMBER, "α = C (filled ring)"]] }, read: function () { return "Of 20 points, <b>" + (20 - SST.nsv) + "</b> have the price 0, <b>" + SST.free + "</b> stand on the kerbs, <b>" + SST.atC + "</b> have the price C. These three have y·f(x) ≈ " + ysOf(SOFT.w, SOFT.b, SD.X, SD.Y).filter(function (v, i) { return SOFT.a[i] >= 1 - 1e-9; }).map(function (v) { return f(v).replace("-", "−"); }).join(", ") + "."; } });
    S.push({ phase: "s", title: "What C does", text: "With a small $C$ mistakes are cheap: the street is wide and many points stand in it. With a large $C$ mistakes are expensive: the street shrinks until almost nobody is inside. From $C = 30$ on nothing changes. These twenty points can just be separated, no price reaches its limit, and we are back at the hard margin.",
      ctl: [{ label: "C", vals: CS.map(function (c) { return [c, String(c)]; }), def: 0.1 }], show: function (C) { var q = SWEEP.filter(function (z) { return z.C === C; })[0]; return { view: "soft", R: q.R, C: C, ring: true, sweep: true, legend: [[AMBER, "support vectors"], [PURPLE, "inside or beyond"], [RED, "wrong side"], [GREEN, "width"]] }; }, read: function (C) { var s = SWEEP.filter(function (z) { return z.C === C; })[0].st; return "C = " + C + ": street <b>" + f(s.width) + "</b> wide, <b>" + s.nsv + "</b> support vectors (" + s.atC + " at the limit), " + s.inside + " inside or beyond, " + s.err + " on the wrong side."; } });
    /* 4 · training */
    S.push({ phase: "t", title: "Change two prices at a time", text: "How does a computer find the prices? One price alone cannot move, because the balance $\\sum \\alpha_i y_i = 0$ would break. So <b>SMO</b> moves two. Along this one direction the dual is a <b>parabola</b>, and its top is known by a formula. If the top lies outside the box, stop at the wall.",
      ctl: [{ label: "iteration", vals: [[0, "1"], [1, "2"], [2, "3"], [4, "5"], [5, "6"], [10, "11"]], def: 0 }, { again: "▶ Climb" }], texf: function (k) { var p = pairStep(k), n = StepperUtil.digits([p.gap, p.q], 3, 3, function (z) { return z[0] / z[1]; }); return ["t^* = \\frac{\\text{slope at } 0}{\\text{curvature}} \\approx \\frac{" + f(p.gap, n) + "}{" + f(p.q, n) + "} \\approx " + f(p.tfree), "t \\approx \\min(" + f(p.tfree) + ",\\ " + f(p.tbox) + ") = " + f(p.t)]; }, show: function (k) { return { view: "pair", k: k, anim: 1500, legend: [[PURPLE, "the chosen pair"], [GREEN, "dual objective"], SVL] }; }, read: function (k) { var p = pairStep(k); return p.clipped ? "The top is outside the box. The step stops at the wall." : "The top is inside the box. The step goes all the way."; } });
    S.push({ phase: "t", title: "SMO at work", text: "Repeat: take the pair that breaks the conditions most, climb its parabola, take the next pair. The dual value rises with every step. The primal value comes down, not always smoothly. They can never cross, so the gap tells us how far we are from the best value at most. After 79 iterations both are 2.9986.",
      ctl: [{ label: "iteration", vals: [[0, "0"], [1, "1"], [2, "2"], [3, "3"], [6, "6"], [10, "10"], [20, "20"], [79, "79"]], def: 79 }, { again: "▶ Run all 79" }], show: function (k) { return { view: "smo", k: k, anim: replay ? 9000 : 0, done: function () { sync(79); }, legend: [[RED, "primal"], [GREEN, "dual"], [PURPLE, "pair changed next"]] }; }, read: function () { var h = SOFT.hist[shown]; return "Iteration " + shown + ": primal " + f(h.P, 4) + ", dual " + f(h.D, 4) + ", gap " + (h.P - h.D < 5e-5 ? "below 0.0001" : f(h.P - h.D, 4)) + "."; } });
    S.push({ phase: "t", title: "Or walk downhill", text: "We can also train without any dual. The soft margin is a loss plus a penalty, so <b>gradient descent</b> works, as in 03-02. Only the points inside the street or beyond it push. The hinge has a corner, so the path jumps a little and we make the steps smaller and smaller. The dual value (green) tells us when to stop.",
      tex: ["\\nabla_{\\mathbf w} J = \\mathbf w - C \\sum_{y_i f(\\mathbf x_i) < 1} y_i \\mathbf x_i", "\\frac{\\partial J}{\\partial b} = -C \\sum_{y_i f(\\mathbf x_i) < 1} y_i"], ctl: [{ label: "steps", vals: [[5, "5"], [20, "20"], [50, "50"], [400, "400"]], def: 50 }, { again: "▶ Again" }], show: function (n) { return { view: "sub", n: n, anim: Math.min(6000, 1200 + 12 * n), legend: [[RED, "primal"], [GREEN, "best dual value"], [GREY, "the exact SVM line"]] }; }, read: function () { var q = SUB[shown]; return "Step " + shown + ": primal " + f(q.J, 4) + ", best so far " + f(q.best, 4) + "."; } });
    /* 5 · digits */
    S.push({ phase: "g", title: "A street in 196 dimensions", text: "Now real images: handwritten 4 (class $+1$) against 9 (class $-1$), 827 for training. Each image has 196 pixels, so the \"line\" is a flat wall in 196 dimensions. The formulas stay the same. We can even look at $\\mathbf w$: it is a picture. The gap at the top decides: a 9 is closed there.",
      ctl: [{ label: "C", vals: [[0.001, "0.001"], [0.01, "0.01"], [0.1, "0.1"], [1, "1"], [10, "10"]], def: 0.1 }], show: function (C) { return { view: "dig", C: C, anim: 600, legend: [[BLUE, "4"], [RED, "9"], ["#fde68a", "the street"]] }; }, texf: function (C) { if (!DIG) return []; var Q = pairFit(C); return ["\\frac{2}{\\lVert \\mathbf w \\rVert} " + eqT(widthOf(Q.S.w))]; }, read: function (C) { if (!DIG) return ""; var Q = pairFit(C); return "C = " + C + ": right on <b>" + pc(Q.te.ok / Q.te.n) + "</b> of " + Q.te.n + " test images and " + pc(Q.tr.ok / Q.tr.n) + " of the training images. Support vectors: <b>" + nsv(Q.S) + "</b> of 827."; } });
    S.push({ phase: "g", title: "Which images hold the wall?", text: "Look at the support vectors. The ones with the price $C$ are the difficult images: a 4 with a closed top, a 9 with an open one. The easy, typical images have the price 0. Under each image is its value $y f(\\mathbf x)$; a negative one is on the wrong side.",
      ctl: [{ label: "show", vals: [["sv", "hardest images (α = C)"], ["easy", "easiest images (α = 0)"]], def: "sv" }], show: function (k) { return { view: "svimg", k: k, legend: [] }; }, read: function (k) { if (!DIG) return ""; var S = pairFit(0.1).S, n = nsv(S); return "C = 0.1: " + n + " images are support vectors, " + (827 - n) + " are not."; } });
    S.push({ phase: "g", title: "Ten digits from yes-no machines", text: "One SVM only separates two classes. For ten digits there are two common ways. <b>One against the rest</b>: ten machines, and the highest score wins. <b>Every pair</b>: 45 small machines, and each one gives a vote. scikit-learn's <code>LinearSVC</code> uses the first way, <code>SVC</code> the second.",
      ctl: [{ label: "machines", vals: [["rest", "10 against the rest"], ["pairs", "45 pairs"]], def: "rest" }, { label: "test image", vals: [[0, "7"], [1, "2"], [2, "1"], [3, "0"], [4, "4"], ["bad0", "mistake 1"], ["bad1", "mistake 2"]], def: 0 }], show: function (m, i) { return { view: "ten", mode: m, i: i, legend: [[AMBER, "the answer"], [GREEN, "green number: the true digit"]] }; }, read: function (m, i) { if (!DIG) return ""; var T = tenFit(m), t = testIndex(i, m), k = argmax(classScores(T.M, m, DIG.Xt, t)); return "Answer <b>" + k + "</b>" + (k === DIG.yt[t] ? " (right)" : " (wrong, it is " + a_(DIG.yt[t]) + ")") + ". On all 1,000 test images: <b>" + pc(T.acc) + "</b> right."; } });
    S.push({ phase: "g", title: "Choosing C", text: "$C$ is not learned; we have to choose it. Train with several values and compare them on images that were <b>not</b> used for training. Here: ten machines, 3,000 images for training and 1,000 others for the choice. A tiny $C$ is too lazy. A large $C$ still improves the training images, but no longer the new ones. The test images must stay out of this choice (03-15).",
      ctl: [{ label: "C", vals: CURVE.C.map(function (c) { return [c, String(c)]; }), def: 0.1 }, { again: "▶ Draw" }], show: function (C) { return { view: "tune", C: C, anim: replay ? 1800 : 0, legend: [[GREY, "training images"], [AMBER, "new images"]] }; }, read: function (C) { var i = CURVE.C.indexOf(C); return "C = " + C + ": <b>" + pc(CURVE.tr[i]) + "</b> of the training images, <b>" + pc(CURVE.va[i]) + "</b> of the new images."; } });
    S.push({ phase: "g", title: "In practice", text: "In scikit-learn it takes only a few lines. <code>SVC(kernel=\"linear\")</code> solves the dual with SMO and keeps the support vectors. <code>LinearSVC</code> is faster for many samples; it changes one price at a time, because it treats $b$ as one more weight. Standardise measured features first, because the width of the street is measured in their units. An SVM gives scores, not probabilities.",
      html: '<pre class="sv-code">from sklearn.svm import SVC\nfrom sklearn.preprocessing import StandardScaler\nfrom sklearn.pipeline import make_pipeline\n\nsvm = make_pipeline(StandardScaler(),\n                    SVC(kernel="linear", C=1.0))\nsvm.fit(X, y)\nlin = svm[-1]\nprint(lin.coef_, lin.intercept_)      # w and b\nprint(lin.support_, lin.dual_coef_)   # which points, alpha_i * y_i</pre>', show: { view: "soft", R: SOFT, C: 1, ring: true, legend: ONE.concat([SVL]) } });
    return S;
  }

  /* ---------- running a step ---------- */
  function sync(v) { pick[0] = v; $("#sv-ctl").querySelectorAll('[data-z="0"]').forEach(function (b) { b.classList.toggle("on", String(cur.ctl[0].vals[+b.getAttribute("data-k")][0]) === String(v)); }); }   // the buttons follow an animation that has ended
  function apply() {
    show = typeof cur.show === "function" ? cur.show.apply(null, pick) : cur.show; var h = "";
    (cur.ctl || []).forEach(function (c, z) { h += '<div class="sv-btns">' + (c.vals ? "<span>" + c.label + ":</span>" + c.vals.map(function (v, k) { return '<button type="button" data-z="' + z + '" data-k="' + k + '"' + (String(v[0]) === String(pick[z]) ? ' class="on"' : "") + ">" + v[1] + "</button>"; }).join("") : "") + (c.again ? '<button type="button" data-k="again">' + c.again + "</button>" : "") + "</div>"; });
    $("#sv-ctl").innerHTML = h; svg.style.cursor = show.drag ? "grab" : ""; svg.style.touchAction = show.drag ? "none" : "";
    var read = function () { $("#sv-out").innerHTML = cur.read ? cur.read.apply(null, pick) : ""; };
    clearTimeout(tm); if (!show.anim || quiet) { rev = 1; draw(); read(); return; } var t0 = Date.now(); (function tick() { rev = Math.min(1, (Date.now() - t0) / show.anim); draw(); read(); if (rev < 1) tm = setTimeout(tick, 40); else if (show.done) show.done(); })();
  }
  var quiet = false, stepper = null;
  function texCard() {
    if (!cur.texf) return; var card = $("#sv-card"); card.querySelectorAll(".st-dyn").forEach(function (e) { e.remove(); }); var a = card.querySelector(".st-sym, .st-html, .st-after"), T = cur.texf.apply(null, pick);
    if (!card.querySelector(".st-lbl")) { var l = document.createElement("div"); l.className = "st-lbl st-dyn"; l.textContent = "Formula for the chosen setting"; card.insertBefore(l, a); }
    T.forEach(function (t) { var d = U.tex(t); d.classList.add("st-dyn"); card.insertBefore(d, a); }); U.fitTex(card);
  }
  $("#sv-ctl").addEventListener("click", function (ev) { var b = ev.target.closest("button"), k; if (!b) return; stepper.stop(); k = b.getAttribute("data-k"); replay = k === "again"; if (!replay) { var z = +b.getAttribute("data-z"); pick[z] = cur.ctl[z].vals[+k][0]; if (cur.on) cur.on(pick[z]); } texCard(); apply(); replay = false; });
  var replay = false, dragging = false;
  function dragTo(ev) { var r = svg.getBoundingClientRect(), k = 440 / r.width, x = (ev.clientX - r.left) * k - 235, y = 166 - (ev.clientY - r.top) * k; if (Math.hypot(x, y) < 12) return; var d = Math.atan2(y, x) * 180 / Math.PI; if (d > 135) d -= 180; if (d < -90) d += 180; ang = Math.round(Math.max(-60, Math.min(100, d))); quiet = true; apply(); quiet = false; }
  svg.addEventListener("pointerdown", function (ev) { if (!show.drag) return; ev.preventDefault(); stepper.stop(); dragging = true; try { svg.setPointerCapture(ev.pointerId); } catch (e) { /* synthetic event */ } dragTo(ev); });
  svg.addEventListener("pointermove", function (ev) { if (dragging) dragTo(ev); }); ["pointerup", "pointercancel"].forEach(function (n) { svg.addEventListener(n, function () { dragging = false; }); });
  stepper = Stepper({
    bar: $("#sv-bar"), card: $("#sv-card"), phases: [{ key: "m", label: "1 · The street" }, { key: "d", label: "2 · The dual" }, { key: "s", label: "3 · Soft margin" }, { key: "t", label: "4 · Training" }, { key: "g", label: "5 · Digits" }], getSteps: getSteps, playMs: 7000, cardLabel: "Formula",
    onStep: function (i, s) { if (i !== idx || !cur) { pick = (s.ctl || []).map(function (c) { return c.vals ? c.def : null; }); ang = ANG0; } idx = i; cur = s; texCard(); apply(); },
  });

  /* ---------- "Build your own street" ---------- */
  var play = $("#sv-play"), T = { X: [], Y: [], cls: 1, C: 1, own: false, hide: false, P: [[-1.5, 2], [1.5, -2]], R: SR }, PA = null, grab = null;
  function setData(k) {
    var c = function (X) { return X.map(function (x) { return x.slice(); }); }; T.R = k === "six" ? HR : k === "eight" ? ER : SR;
    if (k === "six") { T.X = c(HX); T.Y = HY.slice(); T.P = [[2, 3.5], [2, -1.5]]; } else if (k === "eight") { T.X = c(EX8); T.Y = EY8.slice(); T.P = [[-0.5, 3], [0.6, -2.3]]; } else if (k === "gap") { var r = lcg(11); T.X = []; T.Y = []; for (var i = 0; i < 24; i++) { var y = i % 2 ? -1 : 1; T.X.push([y * 1.5 + 0.45 * normal(r), y * 0.9 + 0.55 * normal(r)]); T.Y.push(y); } T.P = [[0.2, 2.4], [0, -2.4]]; } else { T.X = k === "none" ? [] : c(SD.X); T.Y = k === "none" ? [] : SD.Y.slice(); T.P = [[-1.5, 2], [1.5, -2]]; }
    solveT();
  }
  function solveT() {
    wipe(play); PA = plane(play, T.R, 350); var st = $("#sv-stat"), my = $("#sv-mine"), two = T.Y.indexOf(1) >= 0 && T.Y.indexOf(-1) >= 0, R = null, s = null; my.innerHTML = "";
    if (two) { R = smo(T.X, T.Y, T.C, 1e-6, 1000000, true); s = stats(T.X, T.Y, T.C, R, 1e-4); }
    if (R && !T.hide) model2(play, PA, R.w, R.b, {});
    if (T.own) { var a = T.P[0], b = T.P[1], w = [b[1] - a[1], a[0] - b[0]], c = -dot(w, a); if (two && lineStats(w, c, T.X, T.Y).err > T.Y.length / 2) { w = [-w[0], -w[1]]; c = -c; } var L = lineStats(w, c, T.X, T.Y), n = Math.sqrt(dot(w, w)); model2(play, PA, w, c, { sides: false, street: false, kerbs: L.err === 0 && two, k: L.margin * n, col: PURPLE, kcol: PURPLE }); }
    points(play, PA, T.X, T.Y, { alpha: R && !T.hide ? R.a : null, C: T.C });
    if (T.own) { T.P.forEach(function (p) { el("circle", { cx: PA.X(p[0]), cy: PA.Y(p[1]), r: 10, fill: PURPLE, stroke: "#fff", "stroke-width": 2 }, play); }); if (two) { if (n < 1e-9) my.innerHTML = "Pull the two handles apart to get a line."; else if (L.err) my.innerHTML = "Your line leaves <b>" + L.err + "</b> point" + (L.err === 1 ? "" : "s") + " on the line or on the wrong side."; else { var best = smo(T.X, T.Y, 1e6, 1e-6, 1000000, true), bw = 2 / Math.sqrt(dot(best.w, best.w)), pcg = Math.min(100, 100 * 2 * L.margin / bw); my.innerHTML = "Your street is <b>" + f(2 * L.margin) + "</b> wide: " + (pcg > 99.94 && pcg < 99.9999 ? "more than 99.9" : f(pcg, 1)) + "% of the widest one possible" + (pcg > 99 ? ". Excellent!" : "."); } } }
    st.innerHTML = !two ? "Add at least one point of each class." : Math.hypot(R.w[0], R.w[1]) < 1e-6 ? many(T.X.length, "point") + ": the two classes are mixed so much that no direction pays: <b>w</b> ≈ (0, 0). There is no line and no street, and every place gets the same answer." : T.hide ? many(T.X.length, "point") + ". The SVM is hidden." : many(T.X.length, "point") + ", C = " + T.C + ": street <b>" + f(s.width) + "</b> wide, <b>" + s.nsv + "</b> support vector" + (s.nsv === 1 ? "" : "s") + " (" + s.atC + " with α = C), " + s.inside + " inside the street or beyond, " + s.err + " on the wrong side. w ≈ (" + f(R.w[0]).replace("-", "−") + ", " + f(R.w[1]).replace("-", "−") + "), b ≈ " + f(R.b).replace("-", "−") + "." + (R.hist[0].gap > 1e-6 ? " The search stopped early, so these numbers are only approximate." : "");
  }
  function my_(t) { $("#sv-mine").textContent = t; }
  function many(n, s) { return n + " " + s + (n === 1 ? "" : "s"); }
  function playPt(ev) { var r = play.getBoundingClientRect(), k = 440 / r.width; return [(ev.clientX - r.left) * k, (ev.clientY - r.top) * k]; }
  function near(q, P, d) { for (var i = 0; i < P.length; i++) if (Math.hypot(PA.X(P[i][0]) - q[0], PA.Y(P[i][1]) - q[1]) < d) return i; return -1; }
  play.addEventListener("pointerdown", function (ev) { var q = playPt(ev), i; ev.preventDefault(); if (T.own && (i = near(q, T.P, 20)) >= 0) grab = { k: "h", i: i }; else if ((i = near(q, T.X, 13)) >= 0) grab = { k: "p", i: i, at: q, moved: false }; else { if (q[0] < PA.l || q[0] > PA.r || q[1] < PA.t || q[1] > PA.b || T.X.length >= 60) { if (T.X.length >= 60) my_("60 points are the limit. Tap a point to remove it."); return; } T.X.push([PA.iX(q[0]), PA.iY(q[1])]); T.Y.push(T.cls); solveT(); return; } try { play.setPointerCapture(ev.pointerId); } catch (e) { /* synthetic event */ } });
  play.addEventListener("pointermove", function (ev) { if (!grab) return; var q = playPt(ev), p = [PA.iX(Math.max(PA.l + 3, Math.min(PA.r - 3, q[0]))), PA.iY(Math.max(PA.t + 3, Math.min(PA.b - 3, q[1])))]; if (grab.k === "h") T.P[grab.i] = p; else { if (!grab.moved && Math.hypot(q[0] - grab.at[0], q[1] - grab.at[1]) < 5) return; grab.moved = true; T.X[grab.i] = p; } solveT(); });
  play.addEventListener("pointerup", function () { if (grab && grab.k === "p" && !grab.moved) { T.X.splice(grab.i, 1); T.Y.splice(grab.i, 1); solveT(); } grab = null; }); play.addEventListener("pointercancel", function () { grab = null; });
  function setCls(c) { T.cls = c; $("#sv-cp").classList.toggle("on", c > 0); $("#sv-cm").classList.toggle("on", c < 0); }
  $("#sv-cp").addEventListener("click", function () { setCls(1); }); $("#sv-cm").addEventListener("click", function () { setCls(-1); }); $("#sv-C").addEventListener("change", function () { T.C = +this.value; solveT(); });
  $("#sv-own").addEventListener("click", function () { T.own = !T.own; this.classList.toggle("on", T.own); solveT(); }); $("#sv-hide").addEventListener("click", function () { T.hide = !T.hide; this.textContent = T.hide ? "Show the SVM" : "Hide the SVM"; solveT(); });
  app.querySelectorAll("[data-set]").forEach(function (b) { b.addEventListener("click", function () { setData(b.getAttribute("data-set")); }); });
  if (H0.own) { T.own = T.hide = true; $("#sv-own").classList.add("on"); $("#sv-hide").textContent = "Show the SVM"; } setData(H0.set || "twenty");

  /* ---------- "Teach it to read digits" ---------- */
  function loadDigits() {
    var im = new Image(); im.onerror = function () { digErr = true; $("#sv-dstat").textContent = "The images could not be loaded."; };
    im.onload = function () {
      var c = document.createElement("canvas"); c.width = im.width; c.height = im.height; var x = c.getContext("2d", { willReadFrequently: true }); x.drawImage(im, 0, 0); var p = x.getImageData(0, 0, c.width, c.height).data, Y = window.SOFTMAX_DIGIT_LABELS.split("").map(Number), N = Y.length, X = new Float64Array(N * ND);
      for (var i = 0; i < N; i++) for (var j = 0; j < ND; j++) X[i * ND + j] = Math.round(p[4 * ((Math.floor(i / 100) * 14 + Math.floor(j / 14)) * im.width + (i % 100) * 14 + j % 14)] / 17) / 15;
      DIG = { X: X.slice(0, 4000 * ND), y: Y.slice(0, 4000), Xt: X.slice(4000 * ND), yt: Y.slice(4000) }; forget(); if (cur.phase === "g") { texCard(); apply(); }
    };
    im.src = "softmax-digits.png";
  }
  var LAB = { M: null, H: [], mode: "rest", C: 0.1 }, ltm = null, pad = $("#sv-draw"), pctx = pad.getContext("2d", { willReadFrequently: true }), padX = null, padY = -1, pen = null, SHOWP = [0, 9, 17, 24, 30, 35, 39, 42, 44, 8];
  function forget() { clearTimeout(ltm); LAB = { M: null, H: [], mode: $("#sv-mode").value, C: +$("#sv-dC").value }; drawLab(); }
  function train() { if (!DIG) return; forget(); LAB.M = machines(DIG, LAB.mode, LAB.C); var e = 0; (function tick() { LAB.M.forEach(dcdEpoch); LAB.H.push(accuracy(LAB.M, LAB.mode, DIG.Xt, DIG.yt)); drawLab(); if (++e < 20) ltm = setTimeout(tick, 90); })(); }
  function drawLab() {
    if (!DIG) return; var s = $("#sv-dcurve"), H = LAB.H, x = $("#sv-tpl").getContext("2d"), k, j;
    $("#sv-dstat").innerHTML = LAB.M ? "Pass <b>" + H.length + "</b> of 20. The machines read <b>" + pc(H[H.length - 1]) + "</b> of 1,000 test images correctly." : "Nothing learned yet. Press <b>▶ Train</b>."; x.fillStyle = "#fff"; x.fillRect(0, 0, 840, 360);
    for (k = 0; k < 10; k++) { var px = 6 + 167 * (k % 5), py = 6 + 178 * Math.floor(k / 5), S = LAB.M ? LAB.M[LAB.mode === "rest" ? k : SHOWP[k]] : null, m = 1e-9, nm = LAB.mode === "rest" ? String(k) : PAIRS[SHOWP[k]].join(" | "); if (S) for (j = 0; j < ND; j++) m = Math.max(m, Math.abs(S.w[j])); for (j = 0; j < ND; j++) { var g = S ? redblue(-S.w[j] / m) : [240, 242, 245]; x.fillStyle = "rgb(" + g.map(Math.round).join(",") + ")"; x.fillRect(px + (j % 14) * 11, py + Math.floor(j / 14) * 11, 11, 11); } x.strokeStyle = "#cbd2d9"; x.strokeRect(px, py, 154, 154); x.fillStyle = INK; x.font = "bold 24px system-ui, sans-serif"; x.fillText(nm, px + 6, py + 26); }
    $("#sv-tcap").textContent = LAB.mode === "rest" ? "Weights: ink on blue speaks for the digit, ink on red against it." : "Ten of the 45 machines: ink on blue speaks for the first digit, on red for the second.";
    wipe(s); var lo = 0.6, a = box(s, 40, 20, 278, 118, 0, 20, lo, 1, [0, 5, 10, 15, 20], [0.6, 0.8, 1].map(function (v) { return [v, pc(v)]; }), "passes over the images", "right answers on 1,000 test images"); if (H.length) line(H.map(function (v, i) { return [a.X(i + 1), a.Y(Math.max(lo, v))]; }), BLUE, 2.6, "", s); if (H.length === 1) el("circle", { cx: a.X(1), cy: a.Y(Math.max(lo, H[0])), r: 3, fill: BLUE }, s); drawAnswer();
  }
  function drawAnswer() {
    var o = $("#sv-dout"), s = $("#sv-dbars"); wipe(s); s.style.display = padX && LAB.M ? "" : "none"; if (!padX) { o.textContent = "Draw one large digit with the mouse or a finger."; return; } if (!LAB.M) { o.innerHTML = "Nothing learned yet. Press <b>▶ Train</b>."; return; }
    var v = classScores(LAB.M, LAB.mode, padX, 0), k = argmax(v); if (LAB.mode === "pairs") v = v.map(Math.round); o.innerHTML = "The answer is <b>" + k + "</b>" + (padY >= 0 ? (padY === k ? " (right)" : " (wrong: it is " + a_(padY) + ")") : "") + (LAB.mode === "rest" ? ", with the score " + f(v[k], 2).replace("-", "−") + "." + (v[k] < 0 ? " No machine says yes; this one says no least firmly." : "") : ", with " + v[k] + " of 9 possible votes." + (v.filter(function (n) { return n === v[k]; }).length > 1 ? " Another digit has as many votes; the sum of the scores decides." : "")); scoreBars(s, v, k, padY, 14, 170, LAB.mode === "rest" ? "score of each machine" : "votes");
  }
  function clearPad() { pctx.fillStyle = "#000"; pctx.fillRect(0, 0, 224, 224); padX = null; padY = -1; drawAnswer(); }
  function fromPad() { var d = pctx.getImageData(0, 0, 224, 224).data, p = new Float64Array(224 * 224); for (var i = 0; i < p.length; i++) p[i] = d[4 * i] / 255; padX = prep(p, 224).map(function (v) { return v / 15; }); }
  function showTest(i) { padY = DIG.yt[i]; padX = DIG.Xt.slice(i * ND, (i + 1) * ND); for (var j = 0; j < ND; j++) { var g = Math.round(255 * padX[j]); pctx.fillStyle = "rgb(" + g + "," + g + "," + g + ")"; pctx.fillRect((j % 14) * 16, Math.floor(j / 14) * 16, 16, 16); } drawAnswer(); }
  function padPt(ev) { var r = pad.getBoundingClientRect(); return [(ev.clientX - r.left) / r.width * 224, (ev.clientY - r.top) / r.height * 224]; }
  function ink(p) { pctx.strokeStyle = "#fff"; pctx.lineWidth = 18; pctx.lineCap = pctx.lineJoin = "round"; pctx.beginPath(); pctx.moveTo(pen[0], pen[1]); pctx.lineTo(p[0], p[1] + 0.01); pctx.stroke(); pen = p; fromPad(); drawAnswer(); }
  pad.addEventListener("pointerdown", function (ev) { ev.preventDefault(); if (padY >= 0) clearPad(); try { pad.setPointerCapture(ev.pointerId); } catch (e) { /* synthetic event */ } pen = padPt(ev); ink(pen); });
  pad.addEventListener("pointermove", function (ev) { if (pen) ink(padPt(ev)); }); ["pointerup", "pointercancel"].forEach(function (n) { pad.addEventListener(n, function () { pen = null; }); });
  $("#sv-learn").addEventListener("click", train); $("#sv-forget").addEventListener("click", forget); $("#sv-mode").addEventListener("change", forget); $("#sv-dC").addEventListener("change", forget); $("#sv-clear").addEventListener("click", clearPad);
  $("#sv-rand").addEventListener("click", function () { if (DIG) showTest(Math.floor(Math.random() * 1000)); });
  $("#sv-wrong").addEventListener("click", function () { if (!DIG) return; if (!LAB.M) { $("#sv-dout").textContent = "Train the machines first."; return; } for (var s = Math.floor(Math.random() * 1000), i = 0; i < 1000; i++) { var t = (s + i) % 1000; if (argmax(classScores(LAB.M, LAB.mode, DIG.Xt, t)) !== DIG.yt[t]) { showTest(t); return; } } });
  if (H0.mode === "pairs") $("#sv-mode").value = "pairs"; LAB.mode = $("#sv-mode").value;
  clearPad(); loadDigits();
  window.SvmStepApi = { steps: getSteps, stepper: function () { return stepper; }, lab: function () { return { LAB: LAB, DIG: DIG, T: T }; }, pairFit: pairFit, tenFit: tenFit, setAngle: function (d) { ang = d; quiet = true; apply(); quiet = false; } };
}
