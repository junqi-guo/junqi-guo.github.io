/* AdaBoost, step by step. Part 1: weak rules (stumps on ten points, their votes, what weights do). Part 2: the vote alpha from the
 * exponential loss, and the new weights. Part 3: rounds 2 and 3 by hand, the weighted vote, the bound prod Z_t. Part 4: the plane
 * (disc and ring, a sum of two profiles, who carries the weight, margins, probabilities, learning rate, drawing instead of weighing).
 * Part 5: at work on handwritten digits (one pixel, a hundred pixels, rectangles, ten detectors). Labs: "Boost your own points" and
 * "Ten detectors that read digits" (trained in the browser).
 * The ten points are the textbook example of Li Hang, Statistical Learning Methods, Example 8.1, recomputed exactly.
 * Digits: MNIST, CC BY-SA 3.0. Written for the Hands-on AI Teaching Studio. Licence: MIT.
 * demo-builds/check_adastep.py repeats the numbers in NumPy and compares the boosting loop with scikit-learn's AdaBoostClassifier.
 * URL hash: #step=N, #lab=1 (&data=ring&rounds=3&eta=1), #lab=2 (&rounds=100&rules=1).
 */
/* What the signs of each step mean, by step title; stepper.js shows the line below the formulas. */
if (typeof window !== "undefined") window.StepperSymbols = {
  "A weak rule: one cut": "$w_i$ is the weight of point $i$, $\\varepsilon$ the weighted error, and $\\sum$ means “add up”.",
  "A vote for every rule": "$\\alpha$ is the vote of the rule, $\\varepsilon$ its weighted error, and $\\ln$ is the natural logarithm.",
  "A price for every point": "$h_t(x)$ is the answer of rule $t$, $+1$ or $-1$, $\\alpha_t$ is its vote, $F(x)$ the score, and $y$ is the true class. $e \\approx 2.718$.",
  "Right part and wrong part": "$L(\\alpha)$ is the total price after the new rule is added (before it: 1), $\\alpha$ the vote of the new rule and $\\varepsilon$ its weighted error.",
  "Down to the minimum": "$\\varepsilon$ is the weighted error of the rule, $\\alpha$ its vote, and $Z$ the lowest loss.",
  "New weights": "$w_i$ is the weight of point $i$, $\\alpha$ the vote of the rule and $Z$ the sum that makes the total 1 again. $y_i h(x_i)$ is $+1$ if the rule is right on point $i$ and $-1$ if not. $\\leftarrow$ means “is replaced by”.",
  "Round 2": "$\\varepsilon_2$ and $\\alpha_2$ are the error and the vote of rule 2.",
  "Round 3": "$\\varepsilon_3$ and $\\alpha_3$ are the error and the vote of rule 3.",
  "The weighted vote": "$F$ is the score: the three votes, each with the sign of its rule.",
  "The price is never below the mistakes": "$Z_t$ is the number $Z$ of round $t$, and $\\prod$ means “multiply”.",
  "A small advantage is enough": "$T$ is the number of rounds, $\\gamma$ the advantage over a coin, $Z_t$ the factor of round $t$, and $\\prod$ means “multiply”.",
  "A sum of two profiles": "$x_1$ and $x_2$ are the two coordinates of $x$, and $F(x)$ is the score.",
  "Growing margins": "$y_i$ is the class of point $i$, $h_t(x_i)$ the answer of rule $t$ and $\\alpha_t$ its vote.",
  "From a score to a probability": "$p$ is the probability of blue at this place, $F(x)$ the score, $\\ln$ the natural logarithm and $e \\approx 2.718$.",
  "Smaller steps": "$\\alpha_t$ is the vote of round $t$, $\\varepsilon_t$ its weighted error, and $\\ln$ the natural logarithm.",
  "One pixel as a weak rule": "$w_i$ is the weight of image $i$.",
  "Ten detectors, one answer": "$F_k(x)$ is the score of the detector for digit $k$, $\\arg\\max_k$ gives the digit with the largest score, and $\\hat y$ is the answer.",
  "In practice": "$\\eta$ is the learning rate, $\\varepsilon$ the weighted error, and $K$ the number of classes.",
};
function AdaStepDemo() {
  "use strict";
  var U = window.StepperUtil, app = document.getElementById("app");

  /* ---------- random numbers ---------- */
  function LCG(seed) { var s = seed >>> 0; return function () { s = (Math.imul(s, 1664525) + 1013904223) >>> 0; return s / 4294967296; }; }
  function rng(k) { var r = LCG(Math.imul(k + 1, 2654435761)); r(); r(); return r; }          // neighbouring numbers k give unrelated streams
  function normal(r) { var u1 = r(), u2 = r(); return Math.sqrt(-2 * Math.log(1 - u1)) * Math.cos(2 * Math.PI * u2); }
  function range(n) { var a = []; for (var i = 0; i < n; i++) a.push(i); return a; }
  function argmax(v) { var k = 0; for (var i = 1; i < v.length; i++) if (v[i] > v[k]) k = i; return k; }
  function sum(v) { return v.reduce(function (a, b) { return a + b; }, 0); }

  /* ---------- points: label +1 = blue, −1 = red ---------- */
  function ring(n, seed) {                              // disc (y = +1) inside a ring (y = -1)
    var r = LCG(seed), X = [], Y = [];
    for (var i = 0; i < n; i++) {
      var inner = i % 2 === 0, th = 2 * Math.PI * r(), rad = inner ? 2.2 * Math.sqrt(r()) : 2.9 + 1.6 * r();
      X.push([rad * Math.cos(th), rad * Math.sin(th)]); Y.push(inner ? 1 : -1);
    }
    return { X: X, Y: Y };
  }
  function mk(n, seed, fn) { var r = LCG(seed), X = [], Y = []; for (var i = 0; i < n; i++) { var q = fn(r, i); X.push(q[0]); Y.push(q[1]); } return { X: X, Y: Y }; }
  var GEN = {                                            // the plane goes from -5 to 5
    ring: ring,
    diag: function (n, s) { return mk(n, s, function (r) { var x = [9 * r() - 4.5, 8 * r() - 4]; return [x, x[0] + x[1] > 0 ? 1 : -1]; }); },
    xor: function (n, s) { return mk(n, s, function (r) { var x = [9 * r() - 4.5, 8 * r() - 4]; return [x, x[0] * x[1] > 0 ? 1 : -1]; }); },
    moons: function (n, s) { return mk(n, s, function (r, i) { var c = i % 2, th = Math.PI * r(), x = c ? 1 - Math.cos(th) : Math.cos(th), y = c ? 0.5 - Math.sin(th) : Math.sin(th); return [[2.7 * (x - 0.5 + 0.12 * normal(r)), 2.7 * (y - 0.25 + 0.12 * normal(r))], c ? 1 : -1]; }); },
    blobs: function (n, s) { return mk(n, s, function (r, i) { var c = i % 2, m = c ? 1.3 : -1.3; return [[m + 1.4 * normal(r), m + 1.4 * normal(r)], c ? 1 : -1]; }); },
  };

  /* ---------- stumps and boosting ---------- */
  var X1 = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9], Y1 = [1, 1, 1, -1, -1, -1, 1, 1, 1, -1];
  function predict(st, x) { return x[st.f] <= st.t ? st.s : -st.s; }
  function cuts(X, f) { var v = X.map(function (x) { return x[f]; }).sort(function (a, b) { return a - b; }), ts = [v[0] - 0.5]; for (var k = 1; k < v.length; k++) if (v[k] > v[k - 1]) ts.push((v[k] + v[k - 1]) / 2); ts.push(v[v.length - 1] + 0.5); return ts; }
  function bestStump(X, Y, w, inOrder) {                         // smallest weighted error; ties: a cut between two points first (not with inOrder), then feature 0, smaller threshold, s = +1
    var best = null, n = X.length, W = 0, i, out = []; for (i = 0; i < n; i++) if (Y[i] < 0) W += w[i];          // W: error of "always −1 … left"
    function test(f, t, e, T) { if (!best || e < best.e - 1e-12) best = { f: f, t: t, s: 1, e: e }; if (T - e < best.e - 1e-12) best = { f: f, t: t, s: -1, e: T - e }; }
    for (var f = 0; f < X[0].length; f++) {
      var o = range(n).sort(function (a, b) { return X[a][f] - X[b][f]; }), T = 0, e = 0; for (i = 0; i < n; i++) { T += w[i]; if (Y[i] > 0) e += w[i]; }   // threshold left of all points, s = +1: everything is −1
      var k = 0, late = function (t) { if (inOrder) test(f, t, e, T); else out.push([f, t, e, T]); }; late(X[o[0]][f] - 0.5); while (k < n) {
        var v = X[o[k]][f]; while (k < n && X[o[k]][f] === v) { e += Y[o[k]] > 0 ? -w[o[k]] : w[o[k]]; k++; }
        if (k < n) test(f, (v + X[o[k]][f]) / 2, e, T); else late(v + 0.5);
      }
    }
    out.forEach(function (q) { test(q[0], q[1], q[2], q[3]); });                                                  // a rule that always gives the same answer wins only if it is really better
    best.e = Math.max(0, best.e); return best;
  }
  function boost(X, Y, T, eta) {                        // the rounds: stump, eps, alpha, Z, weights before the round
    var n = X.length, w = X.map(function () { return 1 / n; }), out = []; eta = eta || 1;
    for (var t = 0; t < T; t++) {
      var st = bestStump(X, Y, w); if (st.e > 0.5 - 1e-9) break; var e = Math.max(st.e, 1e-12), a = eta * 0.5 * Math.log((1 - e) / e), Z = 0, nw = [];
      for (var i = 0; i < n; i++) { nw.push(w[i] * Math.exp(-a * Y[i] * predict(st, X[i]))); Z += nw[i]; }
      w = nw.map(function (v) { return v / Z; }); out.push({ stump: st, eps: st.e, alpha: a, Z: Z, w: out.length ? out[out.length - 1].nw : X.map(function () { return 1 / n; }), nw: w });
      if (st.e < 1e-12) break;
    }
    return out;
  }
  function F(R, x, T) { var s = 0; for (var t = 0; t < Math.min(T, R.length); t++) s += R[t].alpha * predict(R[t].stump, x); return s; }
  function errRate(R, D, T) { var m = 0; for (var i = 0; i < D.X.length; i++) if ((F(R, D.X[i], T) > 0 ? 1 : -1) !== D.Y[i]) m++; return m / D.X.length; }
  function curveOf(R, D) { var S = D.X.map(function () { return 0; }); return R.map(function (q) { var m = 0; D.X.forEach(function (x, i) { S[i] += q.alpha * predict(q.stump, x); if ((S[i] > 0 ? 1 : -1) !== D.Y[i]) m++; }); return m / D.X.length; }); }
  function boundOf(R) { var b = 1; return R.map(function (q) { return b *= q.Z; }); }
  function margins(R, D, T) { var A = 0; R.slice(0, T).forEach(function (q) { A += Math.abs(q.alpha); }); return D.X.map(function (x, i) { return D.Y[i] * F(R, x, T) / A; }); }
  function resample(X, Y, T, seed) {                    // boosting by drawing: every stump sees n points drawn with the weights as probabilities
    var n = X.length, w = X.map(function () { return 1 / n; }), out = [], r = rng(seed); for (var t = 0; t < T; t++) { var c = drawBy(w, n, r), st = bestStump(X, Y, c, true), e = 0, i; for (i = 0; i < n; i++) if (predict(st, X[i]) !== Y[i]) e += w[i]; if (e >= 0.5) continue; e = Math.max(e, 1e-12); var a = 0.5 * Math.log((1 - e) / e), Z = 0, nw = w.map(function (v, i) { return v * Math.exp(-a * Y[i] * predict(st, X[i])); }); Z = sum(nw); out.push({ stump: st, eps: e, alpha: a, Z: Z, w: w, draw: c }); w = nw.map(function (v) { return v / Z; }); }
    return out;
  }
  function drawBy(w, n, r) { var c = w.map(function () { return 0; }), C = [], s = 0, i, k; for (i = 0; i < w.length; i++) C.push(s += w[i]); for (k = 0; k < n; k++) { var u = r() * s; for (i = 0; i < C.length - 1 && C[i] <= u; i++); c[i]++; } return c; }   // how often each point was drawn
  function stumpTable(w) {                              // 1-D: weighted error of every threshold and both orientations
    var rows = [];
    for (var t = 0.5; t < 9; t += 1) {
      var e1 = 0, e2 = 0; for (var i = 0; i < 10; i++) { var h = X1[i] < t ? 1 : -1; if (h !== Y1[i]) e1 += w[i]; if (-h !== Y1[i]) e2 += w[i]; }
      rows.push({ t: t, e1: e1, e2: e2 });
    }
    return rows;
  }
  var H1 = X1.map(function (v) { return [v]; });
  var R1 = boost(H1, Y1, 3);                            // the three hand rounds
  var W4 = R1[2].nw, TR = ring(100, 5), TE = ring(1000, 99), TMAX = 100;
  var RL = boost(TR.X, TR.Y, 500), R2 = RL.slice(0, TMAX);
  var CURVE = []; (function () { var c = curveOf(R2, TR), b = boundOf(R2); c.forEach(function (v, k) { CURVE.push({ t: k + 1, tr: v, bound: b[k] }); }); })();

  /* ---------- digits: 196 pixels with 16 grey levels, or rectangles; one detector per digit ---------- */
  var ND = 196;
  function rects() {                                    // rectangle differences (Viola and Jones): [kind, x, y, w, h]: white part minus dark part
    var L = [], x, y, w, h; for (h = 2; h <= 10; h += 2) for (w = 2; w <= 10; w += 2) for (y = 0; y + h <= 14; y += 2) for (x = 0; x + w <= 14; x += 2) { L.push([0, x, y, w, h]); L.push([1, x, y, w, h]); if (w >= 6 && w % 6 === 0) L.push([2, x, y, w, h]); if (h % 6 === 0) L.push([3, x, y, w, h]); } return L.filter(function (q, i) { return i % 3 === 1; });       // every third one: 500 rectangles
  }
  function integral(V, i, I) { for (var y = 0; y < 14; y++) { var s = 0; for (var x = 0; x < 14; x++) { s += V[i * ND + 14 * y + x]; I[15 * (y + 1) + x + 1] = I[15 * y + x + 1] + s; } } return I; }
  function rsum(I, x, y, w, h) { return I[15 * (y + h) + x + w] - I[15 * y + x + w] - I[15 * (y + h) + x] + I[15 * y + x]; }                 // four look-ups
  function rval(I, q) { var x = q[1], y = q[2], w = q[3], h = q[4], k = q[0]; return k === 0 ? rsum(I, x, y, w / 2, h) - rsum(I, x + w / 2, y, w / 2, h) : k === 1 ? rsum(I, x, y, w, h / 2) - rsum(I, x, y + h / 2, w, h / 2) : k === 2 ? rsum(I, x, y, w, h) - 3 * rsum(I, x + w / 3, y, w / 3, h) : rsum(I, x, y, w, h) - 3 * rsum(I, x, y + h / 3, w, h / 3); }
  function table(V, n, rect) {                          // C[f][i]: level 0 … 15 of feature f in image i
    var C = [], i, f; if (!rect) { for (f = 0; f < ND; f++) { var c = new Uint8Array(n); for (i = 0; i < n; i++) c[i] = V[i * ND + f]; C.push(c); } return { C: C, L: null }; }
    var L = rects(), Q = L.map(function () { return new Int16Array(n); }), I = new Int32Array(225); for (i = 0; i < n; i++) { integral(V, i, I); for (f = 0; f < L.length; f++) Q[f][i] = rval(I, L[f]); }
    var E = Q.map(function (q) { var s = Int16Array.from(q).sort(), e = []; for (var k = 1; k < 16; k++) { var v = s[Math.floor(k * n / 16)] - 0.5; if (!e.length || v > e[e.length - 1]) e.push(v); } return e; });
    return { C: Q.map(function (q, f) { var c = new Uint8Array(n), e = E[f]; for (i = 0; i < n; i++) c[i] = level(e, q[i]); return c; }), L: L, E: E };
  }
  function level(e, v) { var k = 0; while (k < e.length && v > e[k]) k++; return k; }
  function levels(T, x) { if (!T.L) return x; var I = integral(x, 0, new Int32Array(225)); return T.L.map(function (q, f) { return level(T.E[f], rval(I, q)); }); }
  function newDet(y, n, k) { var w = new Float64Array(n), Y = new Int8Array(n); for (var i = 0; i < n; i++) { w[i] = 1 / n; Y[i] = y[i] === k ? 1 : -1; } return { k: k, w: w, Y: Y, n: n, S: [], bound: 1 }; }
  function edges16(D, C, fn) {                          // for every feature and level t: r = sum of w·y·h for the stump "level > t says yes"
    var n = D.n, u = new Float64Array(n), T = 0, H = new Float64Array(16), i, f; for (i = 0; i < n; i++) { u[i] = D.w[i] * D.Y[i]; T += u[i]; }
    for (f = 0; f < C.length; f++) { var c = C[f], B = 0; H.fill(0); for (i = 0; i < n; i++) H[c[i]] += u[i]; for (var t = 0; t < 15; t++) { B += H[t]; fn(f, t, T - 2 * B); } }
  }
  function roundD(D, C) {                               // one round of AdaBoost for one detector
    var best = 0, bf = 0, bt = 0; edges16(D, C, function (f, t, r) { if (Math.abs(r) > Math.abs(best) + 1e-12) { best = r; bf = f; bt = t; } });
    var s = best > 0 ? 1 : -1, e = Math.max(1e-9, (1 - Math.abs(best)) / 2), a = 0.5 * Math.log((1 - e) / e), up = Math.exp(a), dn = Math.exp(-a), c = C[bf], Z = 0, i; for (i = 0; i < D.n; i++) { D.w[i] *= ((c[i] > bt ? s : -s) === D.Y[i]) ? dn : up; Z += D.w[i]; } for (i = 0; i < D.n; i++) D.w[i] /= Z; D.bound *= Z; var q = { f: bf, t: bt, s: s, e: e, a: a }; D.S.push(q); return q;
  }
  function score(D, x, T) { var s = 0; for (var k = 0; k < (T || D.S.length); k++) { var q = D.S[k]; s += q.a * (x[q.f] > q.t ? q.s : -q.s); } return s; }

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
  function an(k) { return (k === 8 ? "an " : "a ") + k; }
  function eq(v, k) { var q = Math.pow(10, k); return Math.abs(v * q - Math.round(v * q)) < 1e-6 ? "= " : "\\approx "; }
  function pc(v, k) { return isNaN(v) ? "–" : f(100 * v, k == null ? 1 : k) + "%"; }
  function sg(v, k) { return (v > 0 ? "+" : "") + f(v, k == null ? 3 : k); }
  var INK = "#1f2933", MUTED = "#7b8794", RED = "#c0392b", BLUE = "#1d4ed8", GREEN = "#16a34a", AMBER = "#d97706", PURPLE = "#7c3aed", GREY = "#9aa5b1";

  /* ---------- layout ---------- */
  var NAMES = { ring: "Disc and ring", diag: "Slanted border", moons: "Two moons", blobs: "Overlapping groups", xor: "Four fields (XOR)", four: "Four points (XOR)", lone: "Disc and ring + one misplaced point", empty: "Empty: add your own" };
  function opts(L, d) { return L.map(function (q) { q = q.length ? q : [q, q]; return '<option value="' + q[0] + '"' + (String(q[0]) === String(d) ? " selected" : "") + ">" + q[1] + "</option>"; }).join(""); }
  function pairs(o) { return Object.keys(o).map(function (k) { return [k, o[k]]; }); }
  app.innerHTML =
    '<div id="sv-steps"><div id="sv-bar"></div><div class="sv-main"><div class="sv-plotbox">' +
    '<svg id="sv-plot" viewBox="0 0 440 376" role="img" aria-label="Picture of the step"></svg><div class="st-legend" id="sv-legend"></div>' +
    '<div id="sv-ctl"></div><div class="sv-out" id="sv-out" aria-live="polite"></div></div>' +
    '<div class="sv-exp"><div id="sv-card"></div></div></div></div>' +
    '<div class="st-sec" id="sv-lab1"><h2>Boost your own points</h2><p>Tap an empty place to add a point, tap a point to remove it, drag a point to move it. AdaBoost starts again after every change. Large points are heavy: the next stump will care about them most. The dashed line is the newest stump.</p><div class="st-cols"><div>' +
    '<svg id="sv-play" viewBox="0 0 440 390" role="img" aria-label="Plane for your own points"></svg><div class="sv-out" id="sv-ask" aria-live="polite"></div></div><div>' +
    '<div class="s2d-row"><label>Points <select id="sv-data">' + opts(pairs(NAMES), "ring") + '</select></label> <button type="button" id="sv-again">Reset</button></div>' +
    '<div class="s2d-row"><span class="s2d-label">Tap adds</span><button type="button" id="sv-k0" class="on">blue (+1)</button><button type="button" id="sv-k1">red (−1)</button> <button type="button" id="sv-k2">nothing: read the score</button></div>' +
    '<div class="s2d-row"><label>Rounds <input type="range" id="sv-b" min="0" max="200" step="1" value="3"> <b id="sv-bv"></b></label></div>' +
    '<div class="s2d-row"><button type="button" id="sv-one">+1 round</button> <button type="button" id="sv-run">▶ Boost round by round</button></div>' +
    '<div class="s2d-row"><label>Learning rate <select id="sv-eta">' + opts([0.1, 0.2, 0.5, 1], 1) + '</select></label></div>' +
    '<div class="s2d-row"><button type="button" id="sv-eq">Equal point sizes</button> <button type="button" id="sv-miss">Ring the mistakes</button> <button type="button" id="sv-new">Show new points</button></div>' +
    '<div class="s2d-stats" id="sv-stat" aria-live="polite"></div></div></div><svg id="sv-pc" viewBox="0 0 440 190" class="sv-small sv-wide" role="img" aria-label="Errors and bound by round"></svg><div class="sv-out" id="sv-last"></div></div>' +
    '<div class="st-sec" id="sv-lab2"><h2>Ten detectors that read digits</h2><p>For every digit one detector asks: is it mine? Each round adds one weak rule to each of the ten. Press <b>Train</b>: AdaBoost runs in your browser. Then draw a digit and compare the ten scores.</p><div class="st-cols"><div>' +
    '<div class="s2d-row"><label>rules <select id="sv-dr">' + opts([[0, "196 single pixels"], [1, "500 rectangles"]], 1) + '</select></label></div><div class="s2d-row"><label>images <select id="sv-dn">' + opts([500, 1000, 2000, 4000], 4000) + '</select></label> <label>rounds <select id="sv-db">' + opts([1, 5, 20, 50, 100, 200], 100) + '</select></label></div>' +
    '<div class="s2d-row"><button type="button" id="sv-learn">▶ Train</button><button type="button" id="sv-forget">Forget all</button></div>' +
    '<div class="s2d-stats" id="sv-dstat" aria-live="polite">Loading the images …</div><svg id="sv-dgrid" viewBox="0 0 440 250" class="sv-small" role="img" aria-label="Right answers by round"></svg></div><div>' +
    '<canvas id="sv-draw" width="224" height="224" class="sv-draw" aria-label="Draw a digit here"></canvas>' +
    '<div class="s2d-row" style="margin-top:8px"><button type="button" id="sv-clear">Clear</button><button type="button" id="sv-rand">Show a test image</button><button type="button" id="sv-wrong">Show a mistake</button><button type="button" id="sv-close">Show a close race</button></div>' +
    '<div class="sv-out" id="sv-dout" aria-live="polite"></div></div></div><svg id="sv-dwhy" viewBox="0 0 440 330" class="sv-small sv-wide" role="img" aria-label="The scores for your digit"></svg></div>';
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
    xt.forEach(function (t) { var v = t.length ? t[0] : t, s = t.length ? t[1] : f(t); el("line", { x1: X(v), x2: X(v), y1: y, y2: y + h, stroke: "#eef0f2" }, par); mid(X(v), y + h + 15, s, { fill: MUTED, "font-size": 11.5 }, par); });
    yt.forEach(function (t) { var v = t.length ? t[0] : t, s = t.length ? t[1] : f(t); el("line", { x1: x, x2: x + w, y1: Y(v), y2: Y(v), stroke: "#eef0f2" }, par); txt(x - 5, Y(v) + 4, s, { "text-anchor": "end", fill: MUTED, "font-size": 11.5 }, par); });
    if (xl) mid(x + w / 2, y + h + 31, xl, {}, par); if (yl) txt(x + 4, y - 5, yl, {}, par);
    return { X: X, Y: Y };
  }
  function tbl(cols, rows, hl) { return '<div class="st-wrap"><table class="st-tbl"><tr>' + cols.map(function (c) { return "<th>" + c + "</th>"; }).join("") + "</tr>" + rows.map(function (r, i) { return "<tr" + (hl && hl.indexOf(i) >= 0 ? ' class="hl"' : "") + ">" + r.map(function (c) { return "<td>" + c + "</td>"; }).join("") + "</tr>"; }).join("") + "</table></div>"; }
  function gridImg(par, V, x, y, s, col) { var c = document.createElement("canvas"); c.width = c.height = 14; var g = c.getContext("2d"), im = g.createImageData(14, 14); for (var j = 0; j < ND; j++) { var p = col(V[j]); im.data[4 * j] = p[0]; im.data[4 * j + 1] = p[1]; im.data[4 * j + 2] = p[2]; im.data[4 * j + 3] = 255; } g.putImageData(im, 0, 0); el("image", { x: x, y: y, width: 14 * s, height: 14 * s, href: c.toDataURL(), style: "image-rendering:pixelated" }, par); el("rect", { x: x, y: y, width: 14 * s, height: 14 * s, fill: "none", stroke: "#cbd2d9" }, par); }
  function grey(v) { var g = Math.round(255 - 235 * v); return [g, g, g]; }
  function redblue(v) { var a = Math.min(1, Math.abs(v)); return v > 0 ? [255 - 63 * a, 255 - 198 * a, 255 - 212 * a] : [255 - 226 * a, 255 - 177 * a, 255 - 39 * a]; }
  function legend(L) { $("#sv-legend").innerHTML = (L || []).map(function (q) { return '<span><i style="background:' + q[0] + '"></i>' + q[1] + "</span>"; }).join(""); }

  function arrow(par, x0, y0, x1, y1, col, w) { var a = Math.atan2(y1 - y0, x1 - x0), h = 9; el("line", { x1: x0, y1: y0, x2: x1 - 5 * Math.cos(a), y2: y1 - 5 * Math.sin(a), stroke: col, "stroke-width": w || 3 }, par); el("polygon", { points: [[x1, y1], [x1 - h * Math.cos(a - 0.45), y1 - h * Math.sin(a - 0.45)], [x1 - h * Math.cos(a + 0.45), y1 - h * Math.sin(a + 0.45)]].map(function (p) { return p[0].toFixed(1) + "," + p[1].toFixed(1); }).join(" "), fill: col }, par); }

  function height(h) { svg.setAttribute("viewBox", "0 0 440 " + h); }
  function pl(par, R, y, h) { var a = [], b = [], st = R[1] - R[0] > 6 ? 2 : 1, g; for (g = Math.ceil(R[0]); g <= R[1]; g += st) a.push([g, String(g).replace("-", "−")]); for (g = Math.ceil(R[2]); g <= R[3]; g += st) b.push([g, String(g).replace("-", "−")]); var A = box(par, 34, y, 396, h, R[0], R[1], R[2], R[3], a, b, "", ""); A.R = R; A.l = 34; A.r = 430; A.t = y; A.b = y + h; return A; }
  function axl(par, A) { txt(A.r - 18, A.b - 7, "x₁", { "font-size": 13, "font-weight": 700 }, par); txt(A.l + 6, A.t + 16, "x₂", { "font-size": 13, "font-weight": 700 }, par); }
  function qline(par, A, fe, t, col, w, B, dash) { B = B || A.R; var at = fe === 0 ? { x1: A.X(t), x2: A.X(t), y1: A.Y(B[2]), y2: A.Y(B[3]) } : { x1: A.X(B[0]), x2: A.X(B[1]), y1: A.Y(t), y2: A.Y(t) }; el("line", Object.assign(at, { stroke: col, "stroke-width": w, "stroke-dasharray": dash || "none" }), par); }
  function sym(par, X, Y, c, r, op) { var o = op == null ? 1 : op; if (c > 0) return el("circle", { cx: X, cy: Y, r: r, fill: BLUE, stroke: "#fff", "stroke-width": 1.2, opacity: o }, par); return el("rect", { x: X - r * 0.89, y: Y - r * 0.89, width: r * 1.78, height: r * 1.78, fill: RED, stroke: "#fff", "stroke-width": 1.2, opacity: o }, par); }
  var LEG = [[BLUE, "y = +1"], [RED, "y = −1"]], WR = [AMBER, "ringed: wrong"], PR = [-5, 5, -4.6, 4.6], LB = "#dbeafe", LR = "#fde2e1";
  function pm(v) { return v > 0 ? "+1" : "−1"; }
  function m2(v, k) { return f(v, k).replace("-", "−"); }
  function wrongOf(st) { return range(10).filter(function (i) { return predict(st, H1[i]) !== Y1[i]; }); }
  function rad(w, n) { return Math.max(2.4, 4 + 32 * Math.sqrt(w * n / 10)); }             // marker area grows with the weight
  function lossOf(e, a) { return (1 - e) * Math.exp(-a) + e * Math.exp(a); }
  function alphaOf(e) { return 0.5 * Math.log((1 - e) / e); }

  /* ---------- the ten points on their line ---------- */
  function lineX(v) { return 24 + (v + 0.7) / 10.4 * 406; }
  function ten(o) {                                        // {y, stump, w, ring, wrong, nums}: shaded halves, points, weights; the picture is about 150 high
    var y = o.y || 90, st = o.stump, i; if (st) { var xs = lineX(st.t); el("rect", { x: 24, y: y - 58, width: xs - 24, height: 88, fill: st.s > 0 ? LB : LR }); el("rect", { x: xs, y: y - 58, width: 430 - xs, height: 88, fill: st.s > 0 ? LR : LB }); el("line", { x1: xs, x2: xs, y1: y - 64, y2: y + 34, stroke: INK, "stroke-width": 2.2, "stroke-dasharray": "6 4" }); mid(Math.max(46, Math.min(400, xs)), y - 70, "t = " + f(st.t, 1), { "font-weight": 700 });
      if (xs > 70) mid((24 + xs) / 2, y - 43, "h = " + pm(st.s), { fill: st.s > 0 ? BLUE : RED, "font-weight": 700 }); if (xs < 390) mid((xs + 430) / 2, y - 43, "h = " + pm(-st.s), { fill: st.s > 0 ? RED : BLUE, "font-weight": 700 }); }
    el("line", { x1: 24, x2: 430, y1: y, y2: y, stroke: "#cbd2d9" });
    for (i = 0; i < 10; i++) { var w = o.w ? o.w[i] : 0.1, r = Math.min(20, rad(w, 10)), X = lineX(i); if (o.wrong && o.wrong.indexOf(i) >= 0) el("circle", { cx: X, cy: y, r: r + 5, fill: "none", stroke: AMBER, "stroke-width": 3 }); sym(svg, X, y, Y1[i], r); mid(X, y + 46, i, { "font-weight": 700 }); if (o.w && !o.nums) mid(X, y + 61, f(w, 3), { fill: MUTED, "font-size": 11.5 }); }
    if (!o.nums) txt(24, y + 77, "upper row: x, lower row: weight", { fill: MUTED, "font-size": 11.5 });
  }
  function errPlot(w, y, hi, upto) {                       // both errors against the threshold
    var T = stumpTable(w), a = box(svg, 48, y, 382, 130, 0, 9, 0, 1, range(9).map(function (k) { return [k + 0.5, f(k + 0.5, 1)]; }), [[0, "0"], [0.5, "½"], [1, "1"]], "threshold t", "weighted error"); line([[a.X(0), a.Y(0.5)], [a.X(9), a.Y(0.5)]], MUTED, 1.4, "4 4");
    T.forEach(function (q, k) { if (upto != null && k > upto) return; el("circle", { cx: a.X(q.t), cy: a.Y(q.e1), r: 4.6, fill: BLUE }); el("rect", { x: a.X(q.t) - 4, y: a.Y(q.e2) - 4, width: 8, height: 8, fill: RED }); }); if (hi) el("circle", { cx: a.X(hi.t), cy: a.Y(hi.s > 0 ? stumpAt(T, hi.t).e1 : stumpAt(T, hi.t).e2), r: 9.5, fill: "none", stroke: GREEN, "stroke-width": 3 }); return a;
  }
  function stumpAt(T, t) { return T.filter(function (q) { return q.t === t; })[0]; }

  /* ---------- points in the plane: the score is a sum of one function of x₁ and one of x₂ ---------- */
  function parts(R, T, xs, ys) { var a = xs.map(function () { return 0; }), b = ys.map(function () { return 0; }), A = 0; R.slice(0, T).forEach(function (q) { A += Math.abs(q.alpha); (q.stump.f ? ys : xs).forEach(function (v, i) { (q.stump.f ? b : a)[i] += q.alpha * (v < q.stump.t ? q.stump.s : -q.stump.s); }); }); return { a: a, b: b, A: A || 1 }; }
  function field(par, A, R, T) {                           // blue and red by the sign of F, strong where the vote is clear
    var nx = 200, ny = 184, Q = A.R, xs = range(nx).map(function (i) { return Q[0] + (i + 0.5) * (Q[1] - Q[0]) / nx; }), ys = range(ny).map(function (j) { return Q[3] - (j + 0.5) * (Q[3] - Q[2]) / ny; }), P = parts(R, T, xs, ys), c = document.createElement("canvas"); c.width = nx; c.height = ny; var g = c.getContext("2d"), im = g.createImageData(nx, ny);
    for (var j = 0; j < ny; j++) for (var i = 0; i < nx; i++) { var v = (P.a[i] + P.b[j]) / P.A, s = T ? 0.25 + 0.75 * Math.min(1, 1.6 * Math.abs(v)) : 0, C = v > 0 ? [150, 178, 246] : [238, 160, 152], o = 4 * (j * nx + i); for (var k = 0; k < 3; k++) im.data[o + k] = 255 - s * (255 - C[k]); im.data[o + 3] = 255; }
    g.putImageData(im, 0, 0); el("image", { x: A.l, y: A.t, width: A.r - A.l, height: A.b - A.t, href: c.toDataURL(), preserveAspectRatio: "none", style: "image-rendering:pixelated" }, par);
  }
  function dotsW(par, A, D, w, o) { o = o || {}; D.X.forEach(function (x, i) { if (x[0] < A.R[0] || x[0] > A.R[1] || x[1] < A.R[2] || x[1] > A.R[3]) return; sym(par, A.X(x[0]), A.Y(x[1]), D.Y[i], w ? Math.max(1.8, Math.min(14, 4.2 * Math.sqrt(w[i] * D.X.length))) : (o.r || 4.2), o.op); if (o.wrong && o.wrong[i]) el("circle", { cx: A.X(x[0]), cy: A.Y(x[1]), r: 9, fill: "none", stroke: AMBER, "stroke-width": 2.6 }, par); }); }
  function plane(par, D, R, T, o) { o = o || {}; var A = pl(par, PR, o.y || 8, o.h || 310); if (T) field(par, A, R, T); if (T && o.cut !== false) qline(par, A, R[T - 1].stump.f, R[T - 1].stump.t, INK, 2.4, null, "7 4"); dotsW(par, A, D, o.eq ? null : T ? R[T - 1].nw : null, o); axl(par, A); return A; }
  function stText(q) { return (q.f ? "x₂" : "x₁") + " &lt; " + m2(q.t, 2) + " → " + pm(q.s); }

  /* ---------- results that take a moment, kept once done ---------- */
  var MEMO = {}; function memo(k, fn) { if (!MEMO[k]) MEMO[k] = fn(); return MEMO[k]; }
  var ETA = { 1: RL }; function rl(eta) { return ETA[eta] = ETA[eta] || boost(TR.X, TR.Y, 500, eta); }
  function DG() { return memo("dg", function () { var D = GEN.diag(150, 2), E = GEN.diag(1000, 99), R = boost(D.X, D.Y, 500); return { D: D, E: E, R: R, tr: curveOf(R, D), te: curveOf(R, E), b: boundOf(R) }; }); }
  function XO() { return memo("xo", function () { var D = GEN.xor(150, 2), R = boost(D.X, D.Y, 100); return { D: D, R: R, te: curveOf(R, GEN.xor(1000, 99)) }; }); }
  function BL() { return memo("bl", function () { var D = GEN.blobs(400, 2), E = GEN.blobs(4000, 99), R = boost(D.X, D.Y, 100); return { R: R, E: E }; }); }
  function RS(k) { return memo("rs" + k, function () { var R = resample(TR.X, TR.Y, 100, k); return { R: R, tr: curveOf(R, TR), te: curveOf(R, TE) }; }); }
  function logX(a, b) { return function (v) { return Math.log(v) / Math.LN10; }; }
  function curveBox(y, h, T, L, o) {                      // curves over a logarithmic axis of rounds; L: [values, colour, width]
    o = o || {}; var lg = function (t) { return Math.log(t) / Math.LN10; }, N = L[0][0].length, a = box(svg, 48, y, 382, h, 0, lg(N), 0, o.max || 0.5, [1, 2, 5, 10, 20, 50, 100, 200, 500].filter(function (t) { return t <= N; }).map(function (t) { return [lg(t), t]; }), o.yt || [[0, "0%"], [0.25, "25%"], [0.5, "50%"]], "rounds", o.lab || "wrong answers");
    L.forEach(function (q) { line(q[0].map(function (v, i) { return [a.X(lg(i + 1)), a.Y(Math.min(o.max || 0.5, v))]; }), q[1], q[2] || 2.6); }); if (T) { line([[a.X(lg(T)), y], [a.X(lg(T)), y + h]], INK, 1.6, "4 3"); L.forEach(function (q) { el("circle", { cx: a.X(lg(T)), cy: a.Y(Math.min(o.max || 0.5, q[0][T - 1])), r: 4.8, fill: q[1] }); }); } return a;
  }

  /* ---------- detectors on the digits, trained when a step needs them ---------- */
  var DIG = null, digErr = false, TB = {}, DD = {}, gtm = null;
  function tabOf(rect) { if (!TB[rect]) { var T = table(DIG.V, 4000, !!rect); T.U = range(1000).map(function (i) { return levels(T, DIG.U.subarray(i * ND, (i + 1) * ND)); }); TB[rect] = T; } return TB[rect]; }
  function newDD(rect, n, B) { return { rect: rect, n: n, B: B, T: tabOf(rect), D: range(10).map(function (k) { return newDet(DIG.y, n, k); }), S: range(1000).map(function () { return new Float64Array(10); }), cv: [], one: range(10).map(function () { return []; }), ms: 0 }; }
  function addRound(Q) {                                  // one more stump for each of the ten detectors
    var t0 = performance.now(), C = Q.n < 4000 ? Q.T.C.map(function (c) { return c.subarray(0, Q.n); }) : Q.T.C, ok = 0, i, k, U0 = Q.T.U, bad = new Int32Array(10); for (k = 0; k < 10; k++) roundD(Q.D[k], C); Q.ms += performance.now() - t0; var L = Q.D[0].S.length - 1;
    for (i = 0; i < 1000; i++) { for (k = 0; k < 10; k++) { var q = Q.D[k].S[L]; Q.S[i][k] += U0[i][q.f] > q.t ? q.s * q.a : -q.s * q.a; if ((Q.S[i][k] > 0) !== (DIG.t[i] === k)) bad[k]++; } if (argmax(Q.S[i]) === DIG.t[i]) ok++; } Q.cv.push(ok / 1000); for (k = 0; k < 10; k++) Q.one[k].push(bad[k] / 1000);
  }
  function wait(s) { height(300); mid(220, 130, s, { "font-size": 15 }); return null; }
  function need(rect) {                                   // the ten finished detectors, or null while they train
    if (!DIG) return wait(digErr ? "The images could not be loaded." : "Loading the images …"); var Q = DD[rect]; if (Q && Q.cv.length >= 100) return Q; var n = Q ? Q.cv.length : 0;
    wait(Q ? "Training ten detectors in your browser: round " + n : "Measuring the images …"); el("rect", { x: 90, y: 150, width: 260, height: 14, rx: 7, fill: "#e4e7eb" }); el("rect", { x: 90, y: 150, width: 2.6 * n, height: 14, rx: 7, fill: PURPLE });
    if (!gtm) gtm = setTimeout(function () { gtm = null; if (!DD[rect]) DD[rect] = newDD(rect, 4000, 100); else for (var t0 = performance.now(); DD[rect].cv.length < 100 && performance.now() - t0 < 110;) addRound(DD[rect]); if (cur.dig) apply(); }, 0); return null;
  }
  function ready(rect) { return DIG && DD[rect] && DD[rect].cv.length >= 100 ? DD[rect] : null; }
  function img(par, V, i, x, y, s) { gridImg(par, Array.prototype.slice.call(V, i * ND, (i + 1) * ND).map(function (v) { return v / 15; }), x, y, s, grey); }
  function meanImg(k) { return memo("mean" + k, function () { var m = range(ND).map(function () { return 0; }), n = 0; for (var i = 0; i < 4000; i++) if (DIG.y[i] === k) { n++; for (var j = 0; j < ND; j++) m[j] += DIG.V[i * ND + j]; } return m.map(function (v) { return v / n / 15; }); }); }
  function pixErr(k, bal) { return memo("pe" + k + bal, function () { var D = newDet(DIG.y, 4000, k), E = range(ND).map(function () { return { r: 0 }; }), n = 0, i; if (bal) { for (i = 0; i < 4000; i++) if (D.Y[i] > 0) n++; for (i = 0; i < 4000; i++) D.w[i] = 0.5 / (D.Y[i] > 0 ? n : 4000 - n); } edges16(D, tabOf(0).C, function (j, t, r) { if (Math.abs(r) > Math.abs(E[j].r)) E[j] = { r: r, t: t }; }); return E; }); }     // bal: the weights after the rule "always no"
  function pixMap(D, T) { var M = range(ND).map(function () { return 0; }); D.S.slice(0, T).forEach(function (q) { M[q.f] += q.s * q.a; }); return M; }
  function rectOn(par, q, s, x, y, c, dark) {              // a rectangle rule drawn over a picture with s units per pixel; s > 0: ink in the light part speaks for yes
    var X = x + q[1] * c, Y = y + q[2] * c, w = q[3] * c, h = q[4] * c, k = q[0], P = k === 0 ? [[X, Y, w / 2, h, 1], [X + w / 2, Y, w / 2, h, -1]] : k === 1 ? [[X, Y, w, h / 2, 1], [X, Y + h / 2, w, h / 2, -1]] : k === 2 ? [[X, Y, w / 3, h, 1], [X + w / 3, Y, w / 3, h, -1], [X + 2 * w / 3, Y, w / 3, h, 1]] : [[X, Y, w, h / 3, 1], [X, Y + h / 3, w, h / 3, -1], [X, Y + 2 * h / 3, w, h / 3, 1]];
    P.forEach(function (p) { el("rect", { x: p[0], y: p[1], width: p[2], height: p[3], fill: p[4] * s > 0 ? BLUE : RED, opacity: dark || 0.42 }, par); }); el("rect", { x: X, y: Y, width: w, height: h, fill: "none", stroke: INK, "stroke-width": 1.6 }, par);
  }
  function scoreBars(par, v, x, y, w, h, right, sel) {     // ten scores around zero
    var rh = h / 10, m = Math.max(1, Math.max.apply(null, Array.prototype.map.call(v, Math.abs))), k = argmax(v), c = x + w / 2; range(10).forEach(function (q) { var yy = y + rh * q, L = v[q] / m * (w / 2 - 46), g = el("g", { "data-q": q, style: sel != null ? "cursor:pointer" : "" }, par); if (sel === q) el("rect", { x: x - 20, y: yy, width: w + 20, height: rh, fill: "#ede9fe" }, g); else el("rect", { x: x - 20, y: yy, width: w + 20, height: rh, fill: "transparent" }, g); txt(x - 4, yy + rh / 2 + 5, q, { "text-anchor": "end", "font-weight": 700, "font-size": 14 }, g); el("rect", { x: Math.min(c, c + L), y: yy + 3, width: Math.max(1, Math.abs(L)), height: rh - 6, rx: 2, fill: q === k ? PURPLE : q === right ? GREEN : "#b8c2cc" }, g); txt(c + L + (L < 0 ? -5 : 5), yy + rh / 2 + 5, m2(v[q], 2), { "font-size": 12, "text-anchor": L < 0 ? "end" : "start" }, g); }); el("line", { x1: c, x2: c, y1: y, y2: y + h, stroke: INK }, par);
  }

  /* ---------- the picture of every step ---------- */
  var DR = {
    table: function (o) { height(392); var st = { f: 0, t: o.t, s: o.s }; ten({ y: 98, stump: st, w: R1[0].w, wrong: wrongOf(st) }); errPlot(R1[0].w, 214, st); },
    alpha: function (o) { height(330); var a = box(svg, 48, 24, 382, 260, 0, 1, -2.5, 2.5, [0, 0.25, 0.5, 0.75, 1], [[-2, "−2"], [-1, "−1"], 0, 1, 2], "weighted error ε", "vote α"), P = [], e, y; el("rect", { x: a.X(0.5), y: 24, width: a.X(1) - a.X(0.5), height: 260, fill: "#f5f7fa" }); mid(a.X(0.75), 48, "worse than chance", { fill: MUTED }); line([[a.X(0), a.Y(0)], [a.X(1), a.Y(0)]], INK, 1.3); for (e = 0.0067; e < 0.9934; e += 0.004) P.push([a.X(e), a.Y(alphaOf(e))]); line(P, PURPLE, 3);
      y = a.Y(Math.max(-2.5, Math.min(2.5, alphaOf(o.e)))); line([[a.X(o.e), a.Y(0)], [a.X(o.e), y]], AMBER, 3, "5 4"); el("circle", { cx: a.X(o.e), cy: y, r: 7, fill: PURPLE, stroke: "#fff", "stroke-width": 1.5 }); txt(a.X(o.e) + (o.e > 0.6 ? -12 : 12), y - (o.e > 0.6 ? 6 : 8), "α = " + m2(alphaOf(o.e), 3), { "font-weight": 700, fill: PURPLE, "text-anchor": o.e > 0.6 ? "end" : "start" }); },
    heavy: function (o) { height(392); var w = heavyW(o.g), st = bestStump(H1, Y1, w); ten({ y: 98, stump: rev >= 1 ? st : null, w: w, wrong: rev >= 1 ? wrongOf(st) : null }); errPlot(w, 214, rev >= 1 ? st : null, Math.floor(9 * rev)); },
    loss01: function (o) { height(330); var a = box(svg, 48, 24, 382, 260, -2, 2, 0, 7.6, [[-2, "−2"], [-1, "−1"], 0, 1, 2], [0, 1, 2, 4, 6], "margin y·F(x)", "price of one point"), P = [], m; el("rect", { x: a.X(-2), y: 24, width: a.X(0) - a.X(-2), height: 260, fill: "#fff7ed" }); mid(a.X(-0.62), 46, "wrong side", { fill: AMBER }); mid(a.X(1), 46, "right side", { fill: MUTED }); for (m = -2; m <= 2.001; m += 0.04) P.push([a.X(m), a.Y(Math.exp(-m))]); line(P, PURPLE, 3); line([[a.X(-2), a.Y(1)], [a.X(0), a.Y(1)], [a.X(0), a.Y(0)], [a.X(2), a.Y(0)]], AMBER, 3); el("circle", { cx: a.X(o.m), cy: a.Y(Math.exp(-o.m)), r: 7, fill: PURPLE, stroke: "#fff", "stroke-width": 1.5 }); el("circle", { cx: a.X(o.m), cy: a.Y(o.m <= 0 ? 1 : 0), r: 7, fill: AMBER, stroke: "#fff", "stroke-width": 1.5 }); },
    loss: function (o) { height(424); ten({ y: 84, stump: R1[0].stump, w: R1[0].w, wrong: wrongOf(R1[0].stump), nums: true }); lossPlot(150, 230, o.e, o.a, true); mid(325, 15, "one example: this cut has ε = 0.3", { fill: MUTED, "font-size": 12 }); },
    min: function (o) { height(330); var am = alphaOf(o.e), a0 = -0.3 + (am + 0.3) * (1 - Math.pow(1 - rev, 3)); lossPlot(24, 260, o.e, a0, false, rev >= 1); },
    rew: function (o) { height(400); var A = R1[0].w, B = R1[0].nw, u = Math.max(0, Math.min(1, 1.4 * rev - 0.2)), w = A.map(function (v, i) { return v + u * (B[i] - v); }), bad = wrongOf(R1[0].stump), s = sum(bad.map(function (i) { return w[i]; })); ten({ y: 98, stump: R1[0].stump, w: w, wrong: bad }); txt(24, 212, "total weight", { "font-weight": 700 }); el("rect", { x: 24, y: 224, width: 406 * s, height: 44, fill: AMBER }); el("rect", { x: 24 + 406 * s, y: 224, width: 406 * (1 - s), height: 44, fill: "#cbd2d9" }); mid(24 + 203 * s, 251, "wrong " + f(s, 3), { fill: INK, "font-weight": 700 }); mid(24 + 406 * s + 203 * (1 - s), 251, "right " + f(1 - s, 3), { "font-weight": 700 }); line([[227, 214], [227, 278]], INK, 2, "5 4"); mid(227, 294, "one half", { fill: MUTED });
      mid(120, 330, "× e^α ÷ Z", { fill: AMBER, "font-weight": 700 }); mid(120, 350, "0.1 → 0.1667", { fill: AMBER }); mid(330, 330, "× e^−α ÷ Z", { fill: MUTED, "font-weight": 700 }); mid(330, 350, "0.1 → 0.0714", { fill: MUTED }); },
    round: function (o) { height(392); var q = R1[o.r], k = Math.min(8, Math.floor(9 * rev)), t = k + 0.5, T = stumpAt(stumpTable(q.w), t), st = rev >= 1 ? q.stump : { f: 0, t: t, s: T.e1 <= T.e2 ? 1 : -1 }; ten({ y: 98, stump: st, w: q.w, wrong: wrongOf(st) }); errPlot(q.w, 214, st, rev >= 1 ? 8 : k); },
    vote: function (o) { height(420); var n = Math.max(1, Math.min(3, Math.ceil(3 * rev))); R1.forEach(function (q, k) { var y = 26 + 38 * k; if (k < n) txt(24, y - 5, "h" + "₁₂₃"[k] + "  with vote " + q.alpha.toFixed(4), { "font-size": 12, "font-weight": 700 }); range(10).forEach(function (i) { if (k >= n) return; var h = predict(q.stump, H1[i]); el("rect", { x: lineX(i) - 17, y: y, width: 34, height: 20, fill: h > 0 ? LB : LR, stroke: h === Y1[i] ? "#cbd2d9" : AMBER, "stroke-width": h === Y1[i] ? 1 : 3 }); mid(lineX(i), y + 15, h > 0 ? "+" : "−", { fill: h > 0 ? BLUE : RED, "font-weight": 700 }); }); });
      var a = box(svg, 24, 160, 406, 190, -0.7, 9.7, -2, 2, [], [], "", "F(x)"); range(10).forEach(function (i) { var v = F(R1, H1[i], n), y = a.Y(v); if (i === o.x) el("rect", { x: lineX(i) - 19, y: 14, width: 38, height: 376, fill: "none", stroke: PURPLE, "stroke-width": 2.4, rx: 5 }); el("rect", { x: lineX(i) - 13, y: Math.min(y, a.Y(0)), width: 26, height: Math.max(1, Math.abs(y - a.Y(0))), fill: v > 0 ? BLUE : RED, opacity: 0.85 }); mid(lineX(i), v > 0 ? y - 5 : y + 14, m2(v, 2), { "font-size": 11 }); sym(svg, lineX(i), 366, Y1[i], 7); mid(lineX(i), 388, i, { "font-weight": 700 }); }); line([[24, a.Y(0)], [430, a.Y(0)]], INK, 1.4); txt(24, 410, "bottom row: the labels", { fill: MUTED, "font-size": 11.5 }); },
    bound: function (o) { height(390); var a = box(svg, 44, 28, 386, 250, -0.7, 9.7, 0, 3.2, range(10), [0, 1, 2, 3], "", "price e^(−yF) of every point"), s = 0; range(10).forEach(function (i) { var v = Math.exp(-Y1[i] * F(R1, H1[i], o.T)), bad = v >= 1; s += v; var X = a.X(i), h = Math.min(3.2, v) * rev; el("rect", { x: X - 13, y: a.Y(h), width: 26, height: a.Y(0) - a.Y(h), fill: bad ? AMBER : "#c4b5fd" }); if (bad) el("rect", { x: X - 13, y: a.Y(1), width: 26, height: a.Y(0) - a.Y(1), fill: "none", stroke: INK, "stroke-width": 1.8 }); mid(X, a.Y(h) - 6, f(v, 2), { "font-size": 11.5 }); sym(svg, X, 308, Y1[i], 7); }); line([[44, a.Y(1)], [430, a.Y(1)]], INK, 1.3, "5 4"); line([[44, a.Y(s / 10)], [430, a.Y(s / 10)]], PURPLE, 2.6); txt(48, 340, "purple line: mean price " + f(s / 10, 4), { fill: PURPLE, "font-weight": 700 }); var k = range(10).filter(function (i) { return Y1[i] * F(R1, H1[i], o.T) <= 0; }).length; txt(48, 362, "black boxes: " + k + " wrong of 10, training error " + f(k / 10, 1), { "font-weight": 700 }); },
    fast: function (o) { height(330); var a = box(svg, 48, 24, 382, 260, 0, 300, 0, 1, [0, 100, 200, 300], [0, 0.25, 0.5, 0.75, 1], "rounds", "largest possible training error"); [0.05, 0.1, 0.2, 0.3].forEach(function (g) { var on = g === o.g, P = []; for (var t = 0; t <= 300; t += 1) P.push([a.X(t), a.Y(Math.pow(1 - 4 * g * g, t / 2))]); line(P, on ? PURPLE : "#d6bcfa", on ? 3.2 : 1.8); }); var T = safeT(o.g); if (T <= 300) { el("circle", { cx: a.X(T), cy: a.Y(0.01), r: 6, fill: GREEN }); line([[a.X(T), a.Y(0.01) - 7], [a.X(T), a.Y(0.3)]], GREEN, 1.4, "4 3"); txt(a.X(T) + (T > 170 ? 40 : 0), a.Y(0.33), "below 1/100: " + T + " rounds", { fill: GREEN, "font-weight": 700, "text-anchor": T > 170 ? "end" : "start" }); } },
    plane: function (o) { height(520); var T = rev >= 1 ? o.T : Math.max(1, Math.round(Math.exp(Math.log(o.T) * rev))); plane(svg, TR, RL, T); curveBox(368, 110, T, [[memo("b2", function () { return boundOf(R2); }), AMBER], [memo("t2", function () { return curveOf(R2, TR); }), BLUE]], { max: 1, yt: [[0, "0"], [0.5, "½"], [1, "1"]], lab: "training error (blue) and bound (amber)" }); },
    strips: function (o) { height(446); var D = o.k === "xor" ? XO().D : TR, R = o.k === "xor" ? XO().R : RL, A, nx = 240, xs = range(nx).map(function (i) { return -5 + 10 * (i + 0.5) / nx; }), ys = range(nx).map(function (i) { return -4.6 + 9.2 * (i + 0.5) / nx; }), P = parts(R, o.T, xs, ys), m = 0.01; var sx = function (v) { return 34 + (v + 5) / 10 * 306; };
      A = box(svg, 34, 96, 306, 310, -5, 5, -4.6, 4.6, [-4, -2, 0, 2, 4].map(function (g) { return [g, m2(g)]; }), [-4, -2, 0, 2, 4].map(function (g) { return [g, m2(g)]; }), "", ""); A.R = PR; A.l = 34; A.r = 340; A.t = 96; A.b = 406; field(svg, A, R, o.T); dotsW(svg, A, D, null, { r: 3.4 }); axl(svg, A); P.a.concat(P.b).forEach(function (v) { m = Math.max(m, Math.abs(v)); });
      line([[34, 52], [340, 52]], MUTED, 1); line(xs.map(function (v, i) { return [sx(v), 52 - 36 * P.a[i] / m]; }), PURPLE, 2.6); txt(36, 14, "g₁(x₁)", { fill: PURPLE, "font-weight": 700 }); line([[392, 96], [392, 406]], MUTED, 1); line(ys.map(function (v, i) { return [392 + 36 * P.b[i] / m, A.Y(v)]; }), GREEN, 2.6); mid(394, 88, "g₂(x₂)", { fill: GREEN, "font-weight": 700 }); },
    who: function (o) { height(520); var T = o.T; plane(svg, TR, RL, T, { cut: false }); var w = (T ? RL[T - 1].nw : RL[0].w).slice().sort(function (a, b) { return b - a; }), a = box(svg, 48, 368, 382, 110, 0, 100, 0, 0.035, [0, 10, 50, 100], [[0, "0%"], [0.01, "1%"], [0.02, "2%"], [0.03, "3%"]], "the 100 points, heaviest first", "weight"); w.forEach(function (v, i) { el("rect", { x: a.X(i) + 0.4, y: a.Y(Math.min(0.035, v)), width: 3, height: a.Y(0) - a.Y(Math.min(0.035, v)), fill: i < 10 ? AMBER : "#b8c2cc" }); }); line([[a.X(0), a.Y(0.01)], [a.X(100), a.Y(0.01)]], INK, 1.3, "5 4"); },
    after: function (o) { height(520); var G = DG(); plane(svg, G.D, G.R, o.T, { cut: false }); curveBox(368, 110, o.T, [[G.tr, BLUE], [G.te, RED]], { max: 0.3, yt: [[0, "0%"], [0.1, "10%"], [0.2, "20%"], [0.3, "30%"]], lab: "wrong: 150 training points (blue), 1,000 new points (red)" }); },
    margin: function (o) { height(350); var G = DG(), a = box(svg, 48, 24, 382, 270, -0.4, 1, 0, 1, [[-0.4, "−0.4"], [-0.2, "−0.2"], 0, 0.2, 0.4, 0.6, 0.8, 1], [[0, "0"], [0.5, "½"], [1, "all"]], "margin of a training point", "share of the points with a margin below this value"); el("rect", { x: a.X(-0.4), y: 24, width: a.X(0) - a.X(-0.4), height: 270, fill: "#fff7ed" }); mid(a.X(-0.2), 50, "wrong", { fill: AMBER });
      [5, 30, 100, 500].forEach(function (T) { var m = memo("mg" + T, function () { return margins(G.R, G.D, T).sort(function (x, y) { return x - y; }); }), P = [[a.X(-0.4), a.Y(0)]]; m.forEach(function (v, i) { v = Math.max(-0.4, v); P.push([a.X(v), a.Y(i / 150)]); P.push([a.X(v), a.Y((i + 1) / 150)]); }); P.push([a.X(1), a.Y(1)]); line(P, T === o.T ? PURPLE : "#d6bcfa", T === o.T ? 3.2 : 1.6); if (T === o.T) { el("circle", { cx: a.X(Math.max(-0.4, m[0])), cy: a.Y(0), r: 6.5, fill: GREEN }); } }); },
    prob: function (o) { height(350); var B = BL(), a = box(svg, 48, 24, 382, 270, -2, 2, 0, 1, [[-2, "−2"], [-1, "−1"], 0, 1, 2], [[0, "0%"], [0.5, "50%"], [1, "100%"]], "score F(x)", "share of blue points"), P = [], x, H = probH(o.T); H.forEach(function (q, k) { if (q[0] < 15) return; var v = q[1] / q[0], X = a.X(-2 + 0.5 * k); el("rect", { x: X + 3, y: a.Y(v), width: a.X(0.5) - a.X(0) - 6, height: a.Y(0) - a.Y(v), fill: "#93b4f5" }); mid(X + (a.X(0.5) - a.X(0)) / 2, a.Y(0) - 6, q[0], { "font-size": 11, "class": "", fill: INK }); }); for (x = -2; x <= 2.001; x += 0.04) P.push([a.X(x), a.Y(1 / (1 + Math.exp(-2 * x)))]); line(P, PURPLE, 3); },
    eta: function (o) { height(520); var R = rl(o.e); plane(svg, TR, R, o.T, { cut: false }); curveBox(368, 110, o.T, [[memo("ea", function () { return curveOf(rl(1), TE); }), o.e === 1 ? PURPLE : "#d6bcfa"], [memo("eb", function () { return curveOf(rl(0.5), TE); }), o.e === 0.5 ? PURPLE : "#d6bcfa"], [memo("ec", function () { return curveOf(rl(0.1), TE); }), o.e === 0.1 ? PURPLE : "#d6bcfa"]], { max: 0.4, yt: [[0, "0%"], [0.2, "20%"], [0.4, "40%"]], lab: "1,000 new points wrong (dark: the chosen η)" }); },
    lots: function (o) { height(520); var Q = RS(o.k), q = Q.R[5]; var A = pl(svg, PR, 8, 310); TR.X.forEach(function (x, i) { var n = q.draw[i], on = i / 100 < rev; sym(svg, A.X(x[0]), A.Y(x[1]), TR.Y[i], n && on ? 3.6 + 1.6 * n : 3, n && on ? 1 : 0.18); if (n > 1 && on) mid(A.X(x[0]), A.Y(x[1]) + 4, n, { fill: "#fff", "font-size": 11, "class": "", "font-weight": 700 }); }); if (rev >= 1) qline(svg, A, q.stump.f, q.stump.t, INK, 2.4, null, "7 4"); axl(svg, A); curveBox(368, 110, 0, [[memo("te100", function () { return curveOf(R2, TE); }), GREY], [Q.te, PURPLE]], { max: 0.45, yt: [[0, "0%"], [0.2, "20%"], [0.4, "40%"]], lab: "1,000 new points wrong: weights (grey), drawing (purple)" }); },
    pixel: function (o) { if (!DIG) return wait(digErr ? "The images could not be loaded." : "Loading the images …"); height(346); var E = pixErr(o.k, o.w), m = Math.max.apply(null, E.map(function (q) { return Math.abs(q.r); })), lo = Math.min.apply(null, E.map(function (q) { return Math.abs(q.r); })), b = argmax(E.map(function (q) { return Math.abs(q.r); })), S = 14; mid(106, 20, "mean image of the " + o.k, { "font-weight": 700 }); mid(326, 20, "error of every pixel", { "font-weight": 700 }); gridImg(svg, meanImg(o.k), 8, 32, S, grey); gridImg(svg, E.map(function (q) { return (Math.abs(q.r) - lo) / (m - lo + 1e-9); }), 228, 32, S, function (v) { return [255 - 131 * v, 255 - 197 * v, 255 - 18 * v]; });
      [8, 228].forEach(function (x) { el("rect", { x: x + (b % 14) * S - 1, y: 32 + Math.floor(b / 14) * S - 1, width: S + 2, height: S + 2, fill: "none", stroke: GREEN, "stroke-width": 3 }); }); mid(220, 262, "Best rule: ink level above " + E[b].t + " means " + (E[b].r > 0 ? "yes, " + an(o.k) : "no, not " + an(o.k)), { "font-weight": 700, fill: GREEN }); mid(220, 286, "weighted error " + f((1 - Math.abs(E[b].r)) / 2, 4), {}); mid(220, 310, "the rule “always no”: " + (o.w ? "0.5" : f(sum(Array.prototype.map.call(DIG.y, function (v) { return v === o.k ? 1 : 0; })) / 4000, 4)), { fill: MUTED }); },
    pmap: function (o) { var Q = need(0); if (!Q) return; height(470); var T = Math.max(1, Math.round(o.T * rev)), D = Q.D[o.k], M = pixMap(D, T), m = Math.max.apply(null, M.map(Math.abs)); mid(106, 20, "mean image", { "font-weight": 700 }); mid(326, 20, T + (T > 1 ? " stumps" : " stump"), { "font-weight": 700 }); gridImg(svg, meanImg(o.k), 8, 32, 14, grey); gridImg(svg, M.map(function (v) { return -v / m; }), 228, 32, 14, redblue); var q = D.S[T - 1]; el("rect", { x: 228 + (q.f % 14) * 14 - 1, y: 32 + Math.floor(q.f / 14) * 14 - 1, width: 16, height: 16, fill: "none", stroke: GREEN, "stroke-width": 3 }); curveBox(272, 156, T, [[Q.one[o.k], PURPLE]], { max: 0.14, yt: [[0, "0%"], [0.05, "5%"], [0.1, "10%"]], lab: "“is it " + an(o.k) + "?”: wrong on 1,000 test images" }); },
    haar: function (o) { var Q = need(1); if (!Q) return; height(470); var D = Q.D[o.k]; mid(106, 20, "rules 1 to 3 on the mean image", { "font-weight": 700, "font-size": 12 }); [0, 1, 2].forEach(function (k) { var x = 6 + 146 * k, q = D.S[k]; gridImg(svg, meanImg(o.k), x, 32, 9.7, grey); rectOn(svg, Q.T.L[q.f], q.s, x, 32, 9.7); mid(x + 68, 186, "vote " + f(q.a, 3), { "font-weight": 700 }); mid(x + 68, 203, "error " + f(q.e, 4), { fill: MUTED }); }); var P = ready(0); curveBox(250, 178, 0, (P ? [[P.cv.map(function (v) { return 1 - v; }), GREY]] : []).concat([[Q.cv.map(function (v) { return 1 - v; }), PURPLE]]), { max: 0.8, yt: [[0, "0%"], [0.2, "20%"], [0.4, "40%"], [0.6, "60%"], [0.8, "80%"]], lab: "all ten digits, wrong: " + (P ? "pixels (grey), " : "") + "rectangles (purple)" }); },
    ten: function (o) { var Q = need(o.r); if (!Q) return; height(372); var T = Math.max(1, Math.round(100 * rev)), v = range(10).map(function (k) { return score(Q.D[k], Q.T.U[o.i], T); }); mid(80, 20, "test image", { "font-weight": 700 }); img(svg, DIG.U, o.i, 8, 30, 10); mid(80, 192, "it is " + an(DIG.t[o.i]), { fill: MUTED }); mid(80, 240, String(argmax(v)), { "font-size": 44, "font-weight": 700, fill: PURPLE }); mid(80, 262, "the answer", { fill: MUTED }); mid(310, 20, "ten scores after " + T + (T > 1 ? " rounds" : " round"), { "font-weight": 700 }); scoreBars(svg, v, 196, 30, 236, 320, DIG.t[o.i]); },
    last: function () { height(342); plane(svg, TR, RL, 100, { cut: false }); },
  };
  function safeT(g) { return Math.ceil(2 * Math.log(0.01) / Math.log(1 - 4 * g * g)); }
  function heavyW(g) { var G = { none: [], a: [6, 7, 8], b: [3, 4, 5], c: [0, 1, 2], d: [9] }[g], w = range(10).map(function (i) { return G.indexOf(i) >= 0 ? 3 : 1; }), s = sum(w); return w.map(function (v) { return v / s; }); }
  function lossPlot(y, h, e, a0, two, lab) {
    var a = box(svg, 48, y + 10, 382, h - 10, -0.5, 2, 0, 2.4, [[-0.5, "−0.5"], 0, 0.5, 1, 1.5, 2], [0, 0.5, 1, 1.5, 2], "vote α of the new stump", "loss"), P = [], A = [], B = [], v; for (v = -0.5; v <= 2.001; v += 0.02) { P.push([a.X(v), a.Y(Math.min(2.4, lossOf(e, v)))]); A.push([a.X(v), a.Y(Math.min(2.4, (1 - e) * Math.exp(-v)))]); B.push([a.X(v), a.Y(Math.min(2.4, e * Math.exp(v)))]); } line(A, BLUE, 2.2, "5 4"); line(B, RED, 2.2, "5 4"); line(P, PURPLE, 3);
    var X = a.X(a0), Y = a.Y(lossOf(e, a0)); if (two) { line([[X, a.Y(0)], [X, Y]], MUTED, 1.4, "3 3"); el("circle", { cx: X, cy: a.Y((1 - e) * Math.exp(-a0)), r: 5, fill: BLUE }); el("circle", { cx: X, cy: a.Y(e * Math.exp(a0)), r: 5, fill: RED }); } var sl = -(1 - e) * Math.exp(-a0) + e * Math.exp(a0); if (!two) { var d = 0.38; line([[a.X(a0 - d), a.Y(lossOf(e, a0) - d * sl)], [a.X(a0 + d), a.Y(lossOf(e, a0) + d * sl)]], AMBER, 2.6); } el("circle", { cx: X, cy: Y, r: 7, fill: lab ? GREEN : PURPLE, stroke: "#fff", "stroke-width": 1.5 }); mid(Math.max(120, Math.min(360, X)), Y - 16, "loss " + f(lossOf(e, a0), 4) + (two ? "" : ", slope " + m2(sl, 2)), { "font-weight": 700, fill: lab ? GREEN : PURPLE });
  }
  function probH(T) { return memo("ph" + T, function () { var B = BL(), H = range(8).map(function () { return [0, 0]; }); B.E.X.forEach(function (x, i) { var k = Math.max(0, Math.min(7, Math.floor((F(B.R, x, T) + 2) / 0.5))); H[k][0]++; if (B.E.Y[i] > 0) H[k][1]++; }); return H; }); }

  /* ---------- the steps ---------- */
  var cur = null, show = {}, pick = [], idx = 0, rev = 1, tm = null;
  function draw() { wipe(svg); DR[show.d](show); legend(show.leg); }
  function V(L) { return L.map(function (v) { return [v, String(v).replace("-", "−")]; }); }
  function AG(s) { return { again: s || "▶ Play again" }; }
  function code(s) { return '<pre class="sv-code">' + s + "</pre>"; }
  var IMGS = [[0, "7"], [1, "“hard” 2"], [2, "1"], [3, "0"], [4, "4"], [8, "“hard” 5"], [18, "3"], [247, "“hard” 4"]], TEND = V([0, 1, 2, 3, 4, 5, 6, 7, 8, 9]);
  function tableHtml(w, st) { return tbl(["threshold t", "+1 on the left", "−1 on the left"], stumpTable(w).map(function (q) { return [f(q.t, 1), f(q.e1, 4), f(q.e2, 4)]; }), [Math.round(st.t - 0.5)]); }
  function where(st) { return "x = " + wrongOf(st).join(", "); }
  function getSteps() {
    return [
      { phase: "w", title: "A weak rule: one cut", ctl: [{ label: "Threshold t", vals: range(9).map(function (k) { return [k + 0.5, f(k + 0.5, 1)]; }), def: 2.5 }, { label: "Left side says", vals: [[1, "+1 (blue)"], [-1, "−1 (red)"]], def: 1 }], show: function (t, s) { return { d: "table", t: t, s: s, leg: LEG.concat([WR]) }; },
        text: "Ten points on a line. A <b>stump</b> is a tree with a single question: everything left of $t$ gets one class, everything right of it the other. No cut separates the colours. Every point carries a <b>weight</b>, at first $w_i = \\frac1{10}$. The <b>weighted error</b> is the total weight of the wrong points. Try all the cuts, or tap a row of the table.",
        texf: function (t, s) { var n = wrongOf({ f: 0, t: t, s: s }).length; return ["\\varepsilon = \\sum_{\\text{wrong}} w_i = " + n + " \\cdot 0.1 = " + f(0.1 * n, 1)]; }, read: function (t) { return tableHtml(R1[0].w, { t: t }); }, after: "The best cuts are wrong on three points. That is better than guessing, but weak. AdaBoost makes a strong classifier from many such rules." },
      { phase: "w", title: "A vote for every rule", ctl: [{ label: "Weighted error ε", vals: V([0.01, 0.1, 0.2, 0.3, 0.4, 0.5, 0.7]), def: 0.3 }], show: function (e) { return { d: "alpha", e: e, leg: [[PURPLE, "α(ε)"]] }; },
        text: "The rules will vote, but not with equal voices. The vote $\\alpha$ depends only on the weighted error. A nearly perfect rule speaks loudly. A rule at $\\varepsilon = \\frac12$ only guesses and has no voice.", texf: function (e) { return ["\\alpha = \\tfrac12 \\ln\\frac{1-\\varepsilon}{\\varepsilon} = \\tfrac12 \\ln\\frac{" + f(1 - e, 2) + "}{" + e + "} " + eq(alphaOf(e), 4) + f(alphaOf(e), 4)]; }, after: "At $\\varepsilon = 0.7$ the vote is negative: take the opposite of what the rule says, and it is right in 70%. Part 2 shows where the formula comes from." },
      { phase: "w", title: "Weights choose the next rule", ctl: [{ label: "Three times as heavy", vals: [["none", "nobody"], ["a", "x = 6, 7, 8"], ["b", "x = 3, 4, 5"], ["c", "x = 0, 1, 2"], ["d", "x = 9"]], def: "a" }, AG("▶ Search again")], show: function (g) { return { d: "heavy", g: g, anim: 1800, leg: LEG.concat([WR, [GREEN, "smallest error"]]) }; },
        text: "Here is the central trick. The data stay the same, only the weights change, and the search for the best cut may return another rule. Which group changes the rule? Blue dots: $+1$ on the left. Red squares: $-1$ on the left.", read: function (g) { var s = bestStump(H1, Y1, heavyW(g)); return "Best rule: t = " + f(s.t, 1) + ", " + pm(s.s) + " on the left, weighted error <b>" + f(s.e, 4) + "</b>. Wrong at " + where(s) + "."; }, after: "To make the next rule care about a point, make the point heavy." },
      { phase: "d", title: "A price for every point", ctl: [{ label: "Margin y·F", vals: V([-2, -1, -0.5, 0, 0.5, 1, 2]), def: -1 }], show: function (m) { return { d: "loss01", m: m, leg: [[AMBER, "0–1 loss: wrong costs 1"], [PURPLE, "exponential loss"]] }; },
        text: "The rules are added up to a <b>score</b> $F(x) = \\sum_t \\alpha_t h_t(x)$, and its sign is the answer. The product $y F(x)$ is positive when the answer is right. Counting mistakes gives a staircase without a useful slope. AdaBoost uses a smooth price instead.", texf: function (m) { return ["e^{-yF} = e^{" + f(-m, 1) + "} " + eq(Math.exp(-m), 3) + f(Math.exp(-m), 3)]; }, after: "The smooth curve is never below the staircase. So whoever makes the exponential loss small also keeps the number of mistakes small. Step 11 uses this." },
      { phase: "d", title: "Right part and wrong part", ctl: [{ label: "Vote α", vals: V([0, 0.2, 0.4236, 0.8, 1.2]), def: 0 }, { label: "ε", vals: V([0.1, 0.3, 0.45]), def: 0.3 }], show: function (a, e) { return { d: "loss", a: a, e: e, leg: [[BLUE, "right part"], [RED, "wrong part"], [PURPLE, "sum"]] }; },
        text: "Add a new rule $h$ with the vote $\\alpha$. The price of every point is multiplied by $e^{-\\alpha}$ if $h$ is right there and by $e^{\\alpha}$ if it is wrong. The weights are the old prices, divided by their sum. So only two sums matter: the weight of the right points, $1 - \\varepsilon$, and of the wrong ones, $\\varepsilon$.", texf: function (a, e) { var u = [(1 - e) * Math.exp(-a), e * Math.exp(a)], k = StepperUtil.digits(u, 4, 4, sum); return ["\\begin{aligned} L(\\alpha) &= (1-\\varepsilon)\\,e^{-\\alpha} + \\varepsilon\\,e^{\\alpha} \\\\ &" + (a ? "\\approx " : "= ") + f(u[0], k) + " + " + f(u[1], k) + " = " + f(lossOf(e, a), 4) + " \\end{aligned}"]; }, after: "A small vote wastes the right points. A large vote pays too much for the wrong ones. In between lies a minimum." },
      { phase: "d", title: "Down to the minimum", ctl: [{ label: "ε", vals: V([0.1, 0.2143, 0.3, 0.45]), def: 0.3 }, AG("▶ Roll again")], show: function (e) { return { d: "min", e: e, anim: 1800, leg: [[AMBER, "slope"], [GREEN, "minimum"]] }; },
        text: "At the lowest point the slope is zero. This gives the vote of step 2, and nothing had to be tuned.", texf: function (e) { return ["\\begin{aligned} -(1-\\varepsilon)e^{-\\alpha} + \\varepsilon e^{\\alpha} &= 0 \\\\ e^{2\\alpha} &= \\tfrac{1-\\varepsilon}{\\varepsilon} \\\\ \\alpha &" + eq(alphaOf(e), 4) + f(alphaOf(e), 4) + " \\end{aligned}", "Z = 2\\sqrt{\\varepsilon(1-\\varepsilon)} " + eq(2 * Math.sqrt(e * (1 - e)), 4) + f(2 * Math.sqrt(e * (1 - e)), 4)]; }, after: "$Z$ is the smallest value of $L$: this round multiplies the total price by $Z$. The smaller $\\varepsilon$, the smaller $Z$. That is why each round looks for the rule with the smallest weighted error." },
      { phase: "d", title: "New weights", ctl: [AG("▶ Weigh again")], show: { d: "rew", anim: 2600, leg: LEG.concat([WR]) },
        text: "The new prices become the new weights. Multiply right points by $e^{-\\alpha}$ and wrong points by $e^{\\alpha}$, then divide by $Z$, so that the sum is 1 again. The three wrong points swell.", tex: ["w_i \\leftarrow \\frac{w_i\\,e^{-\\alpha\\,y_i h(x_i)}}{Z}", "\\sum_{\\text{wrong}} w_i^{\\text{new}} = 3 \\cdot \\tfrac16 = \\tfrac12"], after: "The wrong points now own exactly <b>half</b> of the weight. For the new weights the old rule is as good as a coin. The next round must find something new." },
      { phase: "r", title: "Round 2", ctl: [AG("▶ Search again")], show: { d: "round", r: 1, anim: 2200, leg: LEG.concat([WR, [GREEN, "smallest error"]]) },
        text: "Search all cuts again, now with the new weights. The old rule, $t = 2.5$, has the error ½. The best rule is $t = 8.5$. It is wrong only on 3, 4, 5, which are light.", tex: ["\\begin{aligned} \\varepsilon_2 &= 3 \\cdot \\tfrac1{14} \\approx 0.2143 \\\\ \\alpha_2 &= \\tfrac12 \\ln\\tfrac{11}{3} \\approx 0.6496 \\end{aligned}"], read: function () { return tableHtml(R1[1].w, R1[1].stump); } },
      { phase: "r", title: "Round 3", ctl: [AG("▶ Search again")], show: { d: "round", r: 2, anim: 2200, leg: LEG.concat([WR, [GREEN, "smallest error"]]) },
        text: "The weights moved again: 3, 4, 5 are heavy now. The rule $t = 5.5$ with $-1$ on the left is wrong on 0, 1, 2 and 9. Four mistakes! But these are the four lightest points.", tex: ["\\begin{aligned} \\varepsilon_3 &= 4 \\cdot \\tfrac1{22} \\approx 0.1818 \\\\ \\alpha_3 &= \\tfrac12 \\ln\\tfrac92 \\approx 0.7520 \\end{aligned}"], read: function () { return tableHtml(R1[2].w, R1[2].stump); }, after: "With equal weights this rule would have had the error 0.4. On its own it is the worst of the three, but for the team it is the most useful one." },
      { phase: "r", title: "The weighted vote", ctl: [{ label: "Point x", vals: TEND, def: 3 }, AG()], show: function (x) { return { d: "vote", x: x, anim: 2600, leg: LEG.concat([[AMBER, "this rule is wrong here"]]) }; },
        text: "Add the three votes at every point. The bars show the score $F(x)$. After three rounds all ten signs are right, although every rule makes mistakes.", texf: function (x) { var a = R1.map(function (q) { return q.alpha * predict(q.stump, [x]); }), n = StepperUtil.digits(a, 4, 4, sum); return ["\\begin{aligned} F(" + x + ") &\\approx " + a.map(function (v, k) { return (v < 0 ? "-" : k ? "+" : "") + f(Math.abs(v), n); }).join("") + " \\\\ &= " + f(sum(a), 4) + " \\end{aligned}"]; }, after: "Every point is misjudged by exactly one rule, and any two votes outweigh the third." },
      { phase: "r", title: "The price is never below the mistakes", ctl: [{ label: "Rounds", vals: V([1, 2, 3]), def: 1 }], show: function (T) { return { d: "bound", T: T, leg: [[AMBER, "wrong point"], ["#c4b5fd", "right point"], [PURPLE, "mean price"]] }; },
        text: "A wrong point has $yF \\le 0$, so its price is at least 1. The black box marks this part. A right point still costs a little. So the share of mistakes cannot be larger than the mean price. And the mean price is the product of all the $Z$.", texf: function (T) { var z = R1.slice(0, T).map(function (q) { return q.Z; }), n = StepperUtil.digits(z, 4, 4, function (u) { return u.reduce(function (a, b) { return a * b; }, 1); }); return ["\\begin{aligned} \\text{training error} &\\le \\prod_t Z_t \\\\ &\\approx " + z.map(function (v) { return f(v, n); }).join(" \\cdot ") + (T > 1 ? " \\\\ &= " + f(boundOf(R1)[T - 1], 4) : "") + " \\end{aligned}"]; }, after: "Round 2 does not reduce the number of mistakes, but it reduces the price. In round 3 this pays off." },
      { phase: "r", title: "A small advantage is enough", ctl: [{ label: "Advantage γ", vals: V([0.05, 0.1, 0.2, 0.3]), def: 0.1 }], show: function (g) { return { d: "fast", g: g, leg: [[PURPLE, "the bound"], [GREEN, "fewer than one mistake in 100"]] }; },
        text: "Suppose that every rule beats guessing by at least $\\gamma$: its weighted error is at most $\\frac12 - \\gamma$. Then every $Z$ is at most $\\sqrt{1 - 4\\gamma^2}$, a number below 1, and the bound falls exponentially.", texf: function (g) { return ["\\prod_t Z_t \\le \\left(\\sqrt{1 - 4 \\cdot " + g + "^2}\\right)^T " + eq(Math.sqrt(1 - 4 * g * g), 4) + f(Math.sqrt(1 - 4 * g * g), 4) + "^{\\,T}"]; }, read: function (g) { return "With 100 training points a bound below 1/100 means: no mistake at all. That takes at most <b>" + safeT(g) + "</b> rounds."; }, after: "So many weak rules really add up to a strong one, at least on the training data. This was the open question that boosting answered." },
      { phase: "p", title: "In the plane", ctl: [{ label: "Rounds", vals: V([1, 2, 3, 5, 10, 15, 30, 100]), def: 15 }, AG("▶ Boost again")], show: function (T) { return { d: "plane", T: T, anim: 700 + 1500 * Math.log(T) / Math.LN10, leg: LEG.concat([[MUTED, "size: weight for the next round"]]) }; },
        text: "A blue disc inside a red ring, 100 points. Each stump cuts along $x_1$ or $x_2$; the dashed line is the newest one. No cut can enclose the disc, but the sum of many cuts builds a frame around it.", read: function (T) { var q = R2[T - 1]; return "Newest rule: " + stText(q.stump) + ", ε = " + f(q.eps, 4) + ", α = " + f(q.alpha, 4) + ".<br>Training error <b>" + f(CURVE[T - 1].tr, 2) + "</b>, bound " + f(CURVE[T - 1].bound, 4) + "."; }, after: "After 15 rounds no training point is wrong. The error may rise for a moment, the bound never does. From round 2 on there is a blue strip at the far left. It is a mistake: no training point lies there, so nothing corrects it. It comes from a rule with a cut left of all points, which simply says “red” to every training point." },
      { phase: "p", title: "A sum of two profiles", ctl: [{ label: "Points", vals: [["ring", "disc and ring"], ["xor", "four fields (XOR)"]], def: "ring" }, { label: "Rounds", vals: V([1, 5, 15, 100]), def: 100 }], show: function (k, T) { return { d: "strips", k: k, T: T, leg: [[PURPLE, "g₁: all cuts along x₁"], [GREEN, "g₂: all cuts along x₂"]] }; },
        text: "Every stump looks at one coordinate only. Collect the stumps for $x_1$ into one staircase $g_1$ and those for $x_2$ into another, $g_2$. The whole classifier is their sum.", tex: ["F(x) = g_1(x_1) + g_2(x_2)"], read: function (k, T) { var c = k === "xor" ? XO().te : memo("te100", function () { return curveOf(R2, TE); }); return "On 1,000 new points: <b>" + pc(1 - c[T - 1]) + "</b> right."; }, after: "Disc and ring: “not too far left or right” plus “not too far up or down” works. In the four fields the colour depends on both coordinates <b>together</b>. No sum of two profiles can say that, and the vote stays near 50%." },
      { phase: "p", title: "Who carries the weight?", ctl: [{ label: "Rounds", vals: V([0, 1, 5, 20, 100]), def: 20 }], show: function (T) { return { d: "who", T: T, leg: LEG.concat([[AMBER, "the ten heaviest"]]) }; },
        text: "Points with a clear vote are right again and again, and they become light. The weight gathers where the vote is close. The next rules work for these points.", read: function (T) { var w = (T ? RL[T - 1].nw : RL[0].w).slice().sort(function (a, b) { return b - a; }); return "The ten heaviest of the 100 points carry <b>" + pc(sum(w.slice(0, 10))) + "</b> of the weight."; }, after: "The dashed line is the equal share, 1%. After 20 rounds the heaviest points lie at the edge of the disc and above and below it, not in the far corners." },
      { phase: "p", title: "No mistakes left. Stop?", ctl: [{ label: "Rounds", vals: V([1, 5, 10, 30, 100, 500]), def: 30 }], show: function (T) { return { d: "after", T: T, leg: LEG }; },
        text: "A slanted border, 150 points. From round 30 on, no training point is wrong. A single tree would have nothing left to learn. But the exponential loss is still not zero, so AdaBoost goes on.", read: function (T) { var G = DG(); return T + (T > 1 ? " rounds" : " round") + ": training <b>" + pc(G.tr[T - 1]) + "</b> wrong, new points <b>" + pc(G.te[T - 1]) + "</b> wrong."; }, after: "In this example the error on new points still falls a little after round 30, and then it stays level. The next step shows what changes in this phase." },
      { phase: "p", title: "Growing margins", ctl: [{ label: "Rounds", vals: V([5, 30, 100, 500]), def: 30 }], show: function (T) { return { d: "margin", T: T, leg: [[PURPLE, "chosen rounds"], [GREEN, "smallest margin"]] }; },
        text: "The <b>margin</b> of a point is the balance of the vote, from $-1$ (all votes wrong) to $+1$ (all votes right). The curve shows how many points lie below each value. After the last mistake AdaBoost works on the points with the closest votes: the foot of the curve moves to the right.", tex: ["\\text{margin}_i = \\frac{y_i \\sum_t \\alpha_t h_t(x_i)}{\\sum_t \\alpha_t}"], read: function (T) { var m = MEMO["mg" + T]; return "Smallest margin: <b>" + m2(m[0], 3) + "</b>. Middle point: " + f((m[74] + m[75]) / 2, 3) + "."; }, after: "The price: points with a very clear vote give some of it away. A large smallest margin is what the support vector machine wants, too (03-10)." },
      { phase: "p", title: "From a score to a probability", ctl: [{ label: "Rounds", vals: V([5, 20, 100]), def: 20 }], show: function (T) { return { d: "prob", T: T, leg: [[PURPLE, "1 / (1 + e^(−2F))"], ["#93b4f5", "measured, with number of points"]] }; },
        text: "Two overlapping clouds: here even the best classifier must fail sometimes. Which score has the smallest mean price if a point is blue with probability $p$? Again set the slope to zero. The result is half of the log-odds of 03-06, and it can be turned around.", tex: ["\\begin{aligned} F(x) &= \\tfrac12 \\ln\\frac{p}{1-p} \\\\ p &= \\frac{1}{1 + e^{-2F(x)}} \\end{aligned}"], after: "The bars show 4,000 new points; the first and the last bar also hold all scores beyond −2 and 2. Groups with fewer than 15 points are left out. The formula fits roughly. At the ends the scores promise more than the points keep, and with many rounds this gets worse. For honest probabilities, calibrate the scores (03-15)." },
      { phase: "p", title: "Smaller steps", ctl: [{ label: "Learning rate η", vals: V([1, 0.5, 0.1]), def: 0.1 }, { label: "Rounds", vals: V([5, 15, 50, 150, 500]), def: 50 }], show: function (e, T) { return { d: "eta", e: e, T: T, leg: LEG }; },
        text: "The <b>learning rate</b> $\\eta$ makes every vote smaller. The weights then move more gently, and the same rule may be chosen several times. The price is time: with $\\eta = 0.1$ you need many more rounds.", tex: ["\\alpha_t = \\eta \\cdot \\tfrac12 \\ln\\frac{1-\\varepsilon_t}{\\varepsilon_t}"], read: function (e, T) { var R = rl(e); return "Training error <b>" + f(errRate(R, TR, T), 2) + "</b>, new points <b>" + pc(errRate(R, TE, T)) + "</b> wrong."; }, after: "Here all three end at the same place. On noisy data small steps are often the safer choice. Rounds and learning rate are chosen together, by cross-validation." },
      { phase: "p", title: "Weights or lots", ctl: [{ label: "Draw", vals: V([1, 2, 3]), def: 2 }, AG("▶ Play again")], show: function (k) { return { d: "lots", k: k, anim: 2600, leg: LEG.concat([[MUTED, "pale: not drawn"]]) }; },
        text: "What if a learner cannot handle weights? Then draw a new sample, like in bagging (03-13), but with the <b>weights as probabilities</b>. A heavy point enters several times, and a light one hardly ever. The picture shows the sample for round 6.", read: function (k) { var q = RS(k); return q.R[5].draw.filter(function (v) { return v; }).length + " different points in this sample. After " + q.R.length + " rounds: <b>" + pc(q.te[q.R.length - 1]) + "</b> of the new points wrong (with weights: " + pc(curveOf(R2, TE)[99]) + ")."; }, after: "Drawing adds chance: at the start it needs more rounds. (If a rule comes out worse than guessing on the true weights, the round is skipped.)" },
      { phase: "a", title: "One pixel as a weak rule", dig: true, ctl: [{ label: "Is it a", vals: TEND, def: 0 }, { label: "Weights", vals: [[1, "after “always no”"], [0, "all equal"]], def: 1 }], show: function (k, w) { return { d: "pixel", k: k, w: w, leg: [[PURPLE, "dark: small error"], [GREEN, "best pixel"]] }; },
        text: "4,000 handwritten digits, 14 × 14 pixels, one question: is it this digit or not? A stump looks at a single pixel and compares its ink with a threshold. With equal weights it is hard to beat the lazy rule “always no”, because about nine of ten images are other digits.", tex: ["\\text{after “always no”: } \\sum_{\\text{yes}} w_i = \\tfrac12"], after: "But step 7 cures laziness. Once “always no” has had its turn, the few yes images own half of the weight. Now the pixels show what they know, and the picture has a clear shape." },
      { phase: "a", title: "A hundred pixels vote", dig: true, ctl: [{ label: "Is it a", vals: TEND, def: 0 }, { label: "Stumps", vals: V([1, 5, 20, 100]), def: 100 }, AG()], show: function (k, T) { return { d: "pmap", k: k, T: T, anim: 2600, leg: [[BLUE, "ink here speaks for yes"], [RED, "ink here speaks against"], [GREEN, "newest pixel"]] }; },
        text: "Your browser trains the detector with 100 rounds. Add up the votes for every pixel, and a picture appears. For the 0: ink on the ring says yes, ink in the hole says no. Nobody drew this template, it comes from the weights alone.", read: function (k, T) { var Q = ready(0); return Q ? "Wrong on the test images: <b>" + pc(Q.one[k][T - 1]) + "</b>. Always “no”: " + pc(sum(DIG.t.map(function (v) { return v === k ? 1 : 0; })) / 1000) + "." : ""; }, after: "Boosting also <b>selects</b> features: 100 rounds use at most 100 of the 196 pixels." },
      { phase: "a", title: "Rectangles instead of pixels", dig: true, ctl: [{ label: "Is it a", vals: TEND, def: 0 }], show: function (k) { return { d: "haar", k: k, leg: [[BLUE, "ink here speaks for yes"], [RED, "ink here speaks against"]] }; },
        text: "In 2001 Viola and Jones built one of the first fast face detectors with AdaBoost. Their weak rules compare the brightness of neighbouring <b>rectangles</b>. We do the same with 500 rectangle pairs and triples. A stump asks: is there more ink here than next to it?", read: function () { var P = ready(0), Q = ready(1); return Q ? "100 rounds, all ten digits: rectangles <b>" + pc(Q.cv[99]) + "</b> right" + (P ? ", single pixels " + pc(P.cv[99]) : "") + "." : ""; }, after: "The algorithm is unchanged. Only the weak rules know a little more about images, and the result is much better. The random forest of 03-13 had 92.1%." },
      { phase: "a", title: "Ten detectors, one answer", dig: true, ctl: [{ label: "Test image", vals: IMGS, def: 1 }, { label: "Rules", vals: [[0, "pixels"], [1, "rectangles"]], def: 1 }, AG()], show: function (i, r) { return { d: "ten", i: i, r: r, anim: 2600, leg: [[PURPLE, "largest score"], [GREEN, "the right digit, if it lost"]] }; },
        text: "One detector for each digit. All ten give a score, and the <b>largest score wins</b>. This method is called one-versus-rest. A positive score means “yes, this is mine”.", tex: ["\\hat y = \\arg\\max_k F_k(x)"], after: "Sometimes every score is negative: no detector recognises its digit. The least negative one still wins, but you should not trust it much." },
      { phase: "a", title: "In practice", show: { d: "last", leg: LEG }, text: "scikit-learn's <code>AdaBoostClassifier</code> runs this loop with any model that accepts weights. It handles $K$ classes directly (the method is called SAMME). Guessing among $K$ classes is right in only $1/K$ of the cases, so a rule is useful as soon as its error is below $1 - 1/K$, and the vote gets an extra term.", tex: ["\\alpha = \\eta\\left(\\ln\\frac{1-\\varepsilon}{\\varepsilon} + \\ln(K-1)\\right)"], after: "For two classes this is exactly twice our $\\alpha$. All votes double, and no answer changes.",
        html: code("from sklearn.ensemble import AdaBoostClassifier\nfrom sklearn.tree import DecisionTreeClassifier\n\nada = AdaBoostClassifier(\n    DecisionTreeClassifier(max_depth=1),  # a stump\n    n_estimators=100, learning_rate=1.0)\nada.fit(X, y)\nada.estimator_errors_    # epsilon of every round\nada.estimator_weights_   # its vote\nada.staged_predict(X_new)  # answers after 1, 2, ... rounds") },
    ];
  }

  /* ---------- running a step ---------- */
  function apply() {
    show = typeof cur.show === "function" ? cur.show.apply(null, pick) : cur.show; var h = "";
    (cur.ctl || []).forEach(function (c, z) { h += '<div class="sv-btns">' + (c.vals ? "<span>" + c.label + ":</span>" + c.vals.map(function (v, k) { return '<button type="button" data-z="' + z + '" data-k="' + k + '"' + (String(v[0]) === String(pick[z]) ? ' class="on"' : "") + ">" + v[1] + "</button>"; }).join("") : "") + (c.again ? '<button type="button" data-k="again">' + c.again + "</button>" : "") + "</div>"; });
    $("#sv-ctl").innerHTML = h;
    var read = function () { $("#sv-out").innerHTML = cur.read ? cur.read.apply(null, pick) : ""; };
    clearTimeout(tm); if (!show.anim || quiet) { rev = 1; draw(); read(); return; } var t0 = Date.now(); (function tick() { rev = Math.min(1, (Date.now() - t0) / show.anim); draw(); read(); if (rev < 1) tm = setTimeout(tick, 40); else if (show.done) show.done(); })();
  }
  var quiet = false, stepper = null;
  function texCard() {
    if (!cur.texf) return; var card = $("#sv-card"); card.querySelectorAll(".st-dyn").forEach(function (e) { e.remove(); }); var a = card.querySelector(".st-sym, .st-html, .st-after"), T = cur.texf.apply(null, pick);
    if (!card.querySelector(".st-lbl")) { var l = document.createElement("div"); l.className = "st-lbl st-dyn"; l.textContent = "Formula"; card.insertBefore(l, a); }
    T.forEach(function (t) { var d = U.tex(t); d.classList.add("st-dyn"); card.insertBefore(d, a); }); U.fitTex(card);
  }
  $("#sv-ctl").addEventListener("click", function (ev) { var b = ev.target.closest("button"), k; if (!b) return; stepper.stop(); k = b.getAttribute("data-k"); replay = k === "again"; if (!replay) { var z = +b.getAttribute("data-z"); pick[z] = cur.ctl[z].vals[+k][0]; if (cur.on) cur.on(pick[z]); } texCard(); apply(); replay = false; });
  var replay = false;
  stepper = Stepper({ cardLabel: "Formula",
    bar: $("#sv-bar"), card: $("#sv-card"), phases: [{ key: "w", label: "1 · Weak rules" }, { key: "d", label: "2 · Where the vote comes from" }, { key: "r", label: "3 · Three rounds" }, { key: "p", label: "4 · In the plane" }, { key: "a", label: "5 · At work" }], getSteps: getSteps, playMs: 7000,
    onStep: function (i, s) { if (i !== idx || !cur) { pick = (s.ctl || []).map(function (c) { return c.vals ? c.def : null; }); } idx = i; cur = s; texCard(); apply(); },
  });
  $("#sv-out").addEventListener("click", function (ev) { var r = ev.target.closest("tr"); if (idx !== 0 || !r || !r.rowIndex) return; stepper.stop(); pick[0] = r.rowIndex - 0.5; texCard(); apply(); });

  /* ---------- "Boost your own points" ---------- */
  var play = $("#sv-play"), T = { d: "ring", X: [], Y: [], cls: 0, nw: false, eq: false, miss: false, T: 3, R: [] }, PA = null, grab = null, ltm1 = null;
  function setOf(d) { return memo("set" + d, function () { if (d === "empty") return { tr: { X: [], Y: [] }, te: null }; if (d === "four") return { tr: { X: [[2, 2], [-2, -2], [2, -2], [-2, 2]], Y: [1, 1, -1, -1] }, te: null }; if (d === "ring") return { tr: TR, te: TE }; if (d === "lone") return { tr: { X: TR.X.concat([[-3.6, 0.3]]), Y: TR.Y.concat([1]) }, te: TE }; return { tr: GEN[d](150, 2), te: GEN[d](1000, 99) }; }); }
  function setData(d) { if (!NAMES[d]) d = "ring"; T.d = d; $("#sv-data").value = d; var D = setOf(d).tr; T.X = D.X.map(function (x) { return x.slice(); }); T.Y = D.Y.slice(); solveT(); }
  function solveT(fast) {                                  // the 200 rounds; while a point is dragged only the visible ones
    clearTimeout(ltm1); T.T = +$("#sv-b").value; T.R = T.X.length > 1 && T.Y.indexOf(1) >= 0 && T.Y.indexOf(-1) >= 0 ? boost(T.X, T.Y, fast ? Math.max(1, T.T) : 200, +$("#sv-eta").value) : []; T.tr = curveOf(T.R, T); var N = fast ? null : setOf(T.d).te; T.te = N ? curveOf(T.R, N) : null; var te = !!setOf(T.d).te; $("#sv-new").disabled = !te; if (!te) T.nw = false; $("#sv-new").classList.toggle("on", T.nw); T.b = boundOf(T.R); drawT();
  }
  function drawT() {
    var t = Math.min(T.T, T.R.length), out = T.X.filter(function (x) { return Math.abs(x[0]) > PR[1] || Math.abs(x[1]) > PR[3]; }).length, q = t ? T.R[t - 1] : null, N = setOf(T.d).te, st = $("#sv-stat"), bad = T.miss && t ? T.X.map(function (x, i) { return (F(T.R, x, t) > 0 ? 1 : -1) !== T.Y[i]; }) : null; $("#sv-bv").textContent = T.T; wipe(play); PA = pl(play, PR, 8, 356); if (t) { field(play, PA, T.R, t); qline(play, PA, q.stump.f, q.stump.t, INK, 2.4, null, "7 4"); }
    if (T.nw && N) N.X.forEach(function (x, i) { if (i % 3 || Math.abs(x[0]) > 5 || Math.abs(x[1]) > 4.6) return; el("circle", { cx: PA.X(x[0]), cy: PA.Y(x[1]), r: 2.1, fill: N.Y[i] > 0 ? BLUE : RED, opacity: 0.75 }, play); }); dotsW(play, PA, T, t && !T.eq ? q.nw : null, { r: T.X.length > 40 ? 4.2 : 6, wrong: bad }); axl(play, PA); ask(null);
    var s = $("#sv-pc"), l = $("#sv-last"); wipe(s); s.style.display = T.R.length ? "" : "none"; l.innerHTML = "";
    if (!T.R.length) { st.innerHTML = T.X.length > 1 && T.Y.indexOf(1) >= 0 && T.Y.indexOf(-1) >= 0 ? "<b>No start.</b> Every single cut has the weighted error ½. A stump is no better than a coin here, so AdaBoost stops before the first round." : "Add points of both colours."; return; }
    if (!t) st.innerHTML = T.X.length + " points, equal weights. Press <b>+1 round</b>."; else st.innerHTML = "<b>" + t + (t > 1 ? " rounds" : " round") + "</b>" + (T.T > t || q.eps < 1e-9 ? " (it stopped: " + (q.eps < 1e-9 ? "a stump makes no mistake; its vote would be infinite, so the program uses the error 10⁻¹²" : "no stump beats a coin any more") + ")" : "") + ", " + T.X.length + " points" + (T.X.length >= 250 ? " (the most that fit)" : "") + ".<br>" + (out ? out + (out === 1 ? " point lies" : " points lie") + " outside the picture.<br>" : "") + "Wrong: <b>" + Math.round(T.tr[t - 1] * T.X.length) + "</b> of the points" + (T.te ? ", <b>" + pc(T.te[t - 1]) + "</b> of 1,000 new points" : "") + ". Bound " + (T.b[t - 1] < 0.0001 ? "below 0.0001" : f(T.b[t - 1], 4)) + ".<br>Smallest margin: " + m2(Math.min.apply(null, margins(T.R, T, t)), 3) + ".";
    var n = T.R.length, a = box(s, 48, 24, 382, 128, 0, n, 0, 1, [0, Math.round(n / 4), Math.round(n / 2), Math.round(3 * n / 4), n].filter(function (v, i, L) { return L.indexOf(v) === i; }), [[0, "0"], [0.5, "½"], [1, "1"]], "", "training error (blue), bound (amber)" + (T.te ? ", new points (red)" : "")); [[T.b, AMBER], [T.te, RED], [T.tr, BLUE]].forEach(function (c) { if (c[0]) line(c[0].map(function (v, i) { return [a.X(i + 1), a.Y(Math.min(1, v))]; }), c[1], 2.4, null, s); }); if (t) line([[a.X(t), 24], [a.X(t), 152]], INK, 1.6, "4 3", s); mid(239, 183, "rounds", {}, s);
    if (t) { var k0 = Math.max(0, t - 5); l.innerHTML = tbl(["round", "stump", "ε", "vote α"], T.R.slice(k0, t).map(function (r, i) { return [k0 + i + 1, stText(r.stump), f(r.eps, 4), f(r.alpha, 4)]; }), [t - k0 - 1]); }
  }
  function ask(q) { var o = $("#sv-ask"), t = Math.min(T.T, T.R.length); if (!t) { o.textContent = T.R.length ? "Without a rule there is no score yet." : ""; return; } if (!q) { o.textContent = "Move the mouse over the picture to read the score. On a phone, choose “nothing: read the score” first, then touch and drag."; return; } var x = inv(q), v = F(T.R, x, t), A = sum(T.R.slice(0, t).map(function (r) { return r.alpha; })); o.innerHTML = "At (" + m2(x[0], 2) + ", " + m2(x[1], 2) + "): score " + m2(v, 3) + ' → <b style="color:' + (v > 0 ? BLUE + '">blue' : RED + '">red') + "</b>, " + pc((1 + Math.abs(v) / A) / 2, 0) + " of the votes."; }
  function setT(v) { T.T = Math.max(0, Math.min(200, v)); $("#sv-b").value = T.T; drawT(); }
  $("#sv-one").addEventListener("click", function () { clearTimeout(ltm1); setT(T.T >= 200 ? 200 : T.T + 1); });
  $("#sv-run").addEventListener("click", function () { clearTimeout(ltm1); var n = Math.min(100, T.R.length), b = 0; if (!n) return; (function tick() { b = Math.min(n, b < 12 ? b + 1 : Math.ceil(b * 1.12)); setT(b); if (b < n) ltm1 = setTimeout(tick, b < 12 ? 550 : 160); })(); });
  function playPt(ev) { var r = play.getBoundingClientRect(), k = 440 / r.width; return [(ev.clientX - r.left) * k, (ev.clientY - r.top) * k]; }
  function near(q, P, d) { for (var i = 0; i < P.length; i++) if (Math.hypot(PA.X(P[i][0]) - q[0], PA.Y(P[i][1]) - q[1]) < d) return i; return -1; }
  function inside(q) { return q[0] >= PA.l && q[0] <= PA.r && q[1] >= PA.t && q[1] <= PA.b; }
  function inv(q) { return [PA.R[0] + (Math.max(PA.l + 3, Math.min(PA.r - 3, q[0])) - PA.l) / (PA.r - PA.l) * (PA.R[1] - PA.R[0]), PA.R[2] + (PA.b - Math.max(PA.t + 3, Math.min(PA.b - 3, q[1]))) / (PA.b - PA.t) * (PA.R[3] - PA.R[2])]; }
  play.addEventListener("pointerdown", function (ev) { var q = playPt(ev), i; ev.preventDefault(); clearTimeout(ltm1); if (!inside(q)) return; if (T.cls === 2) { ask(q); return; } if ((i = near(q, T.X, 10)) >= 0) grab = { i: i, at: q, moved: false }; else { if (T.X.length >= 250) return; T.X.push(inv(q)); T.Y.push(T.cls ? -1 : 1); solveT(); ask(q); return; } try { play.setPointerCapture(ev.pointerId); } catch (e) { /* synthetic event */ } });
  play.addEventListener("pointermove", function (ev) { var q = playPt(ev); if (!grab) { if (T.X.length && inside(q)) ask(q); return; } if (!grab.moved && Math.hypot(q[0] - grab.at[0], q[1] - grab.at[1]) < 5) return; grab.moved = true; T.X[grab.i] = inv(q); solveT(true); });
  play.addEventListener("pointerup", function () { if (grab) { if (!grab.moved) { T.X.splice(grab.i, 1); T.Y.splice(grab.i, 1); } grab = null; solveT(); } }); play.addEventListener("pointercancel", function () { if (grab) { grab = null; solveT(); } });
  range(3).forEach(function (k) { $("#sv-k" + k).addEventListener("click", function () { T.cls = k; range(3).forEach(function (j) { $("#sv-k" + j).classList.toggle("on", j === k); }); }); });
  $("#sv-data").addEventListener("change", function () { setData(this.value); }); $("#sv-again").addEventListener("click", function () { setData(T.d); }); $("#sv-eta").addEventListener("change", function () { solveT(); }); $("#sv-b").addEventListener("input", function () { clearTimeout(ltm1); setT(+this.value); });
  [["#sv-new", "nw"], ["#sv-eq", "eq"], ["#sv-miss", "miss"]].forEach(function (p) { $(p[0]).addEventListener("click", function () { T[p[1]] = !T[p[1]]; this.classList.toggle("on", T[p[1]]); drawT(); }); });
  if (H0.lab !== "2") { if (H0.rounds) $("#sv-b").value = H0.rounds; if (H0.eta) $("#sv-eta").value = H0.eta; } setData(H0.lab !== "2" && H0.data || "ring");

  /* ---------- "Ten detectors that read digits" ---------- */
  function loadDigits() {
    var im = new Image(); im.onerror = function () { digErr = true; $("#sv-dstat").textContent = "The images could not be loaded."; };
    im.onload = function () {
      var c = document.createElement("canvas"); c.width = im.width; c.height = im.height; var x = c.getContext("2d", { willReadFrequently: true }); x.drawImage(im, 0, 0); var p = x.getImageData(0, 0, c.width, c.height).data, Y = window.SOFTMAX_DIGIT_LABELS.split("").map(Number), N = Y.length, X = new Uint8Array(N * ND);
      for (var i = 0; i < N; i++) for (var j = 0; j < ND; j++) X[i * ND + j] = Math.round(p[4 * ((Math.floor(i / 100) * 14 + Math.floor(j / 14)) * im.width + (i % 100) * 14 + j % 14)] / 17);
      DIG = { V: X.slice(0, 4000 * ND), y: Y.slice(0, 4000), U: X.slice(4000 * ND), t: Y.slice(4000) }; forget(); if (cur.dig) apply();
    };
    im.src = "softmax-digits.png";
  }
  var LAB = null, ltm = null, pad = $("#sv-draw"), pctx = pad.getContext("2d", { willReadFrequently: true }), padX = null, padY = -1, pen = null, sel = null;
  function forget() { clearTimeout(ltm); LAB = null; drawLab(); }
  function done() { return LAB && LAB.cv.length >= LAB.B; }
  function train() { if (!DIG) return; forget(); var r = +$("#sv-dr").value, n = +$("#sv-dn").value, B = +$("#sv-db").value; $("#sv-dstat").textContent = "Measuring the images …"; ltm = setTimeout(function () { LAB = newDD(r, n, B); (function tick() { for (var t0 = performance.now(); !done() && performance.now() - t0 < 40;) { addRound(LAB); if (LAB.cv.length < 10) break; } drawLab(); if (!done()) ltm = setTimeout(tick, LAB.cv.length < 10 ? 160 : 20); })(); }, 30); }
  function drawLab() {
    if (!DIG) return; var s = $("#sv-dgrid"), Q = LAB, k = Q ? Q.cv.length : 0; wipe(s); s.style.display = k ? "" : "none"; $("#sv-dstat").innerHTML = !k ? "Nothing learned yet. Press <b>▶ Train</b>." : "<b>" + k + "</b> of " + Q.B + (Q.B === 1 ? " round: <b>" : " rounds: <b>") + pc(Q.cv[k - 1]) + "</b> of 1,000 test images right. " + 10 * k + " weak rules. Training time " + (Q.ms < 10 ? "less than 0.01" : f(Q.ms / 1000, 2)) + " s.";
    if (k) { var B = Math.max(2, Q.B), a = box(s, 48, 24, 382, 184, 1, B, 0, 1, [1, Math.round(B / 4), Math.round(B / 2), Math.round(3 * B / 4), B].filter(function (v, i, L) { return v > 0 && L.indexOf(v) === i; }), [[0, "0%"], [0.5, "50%"], [1, "100%"]], "rounds", "test images right"); line(Q.cv.map(function (v, i) { return [a.X(i + 1), a.Y(v)]; }), PURPLE, 3, null, s); el("circle", { cx: a.X(k), cy: a.Y(Q.cv[k - 1]), r: 5, fill: PURPLE }, s); } drawAnswer();
  }
  function drawAnswer() {
    var o = $("#sv-dout"), w = $("#sv-dwhy"), k = LAB ? LAB.cv.length : 0, ok = padX && k; wipe(w); w.style.display = ok ? "" : "none"; if (!padX) { o.textContent = "Draw one large digit with the mouse or a finger."; return; } if (!ok) { o.innerHTML = "Nothing learned yet. Press <b>▶ Train</b>."; return; }
    var x = levels(LAB.T, padX), v = LAB.D.map(function (D) { return score(D, x); }), a = argmax(v), q = sel == null ? a : sel; txt(8, 16, "scores after " + k + (k > 1 ? " rounds" : " round") + " (tap a row)", { "font-weight": 700 }, w); scoreBars(w, v, 26, 22, 194, 290, padY, q);
    o.innerHTML = "The answer is <b>" + a + "</b>" + (padY >= 0 ? (padY === a ? " (right)" : " (wrong: it is " + an(padY) + ")") : "") + (v[a] < 0 ? ". No detector says yes; this one says no most quietly." : ".");
    txt(236, 16, "why " + (v[q] > 0 ? "" : "not ") + "“" + q + "”?", { "font-weight": 700 }, w); var D = LAB.D[q], c = {}, i; D.S.forEach(function (r) { c[r.f] = (c[r.f] || 0) + r.a * (x[r.f] > r.t ? r.s : -r.s); }); var px = Array.prototype.map.call(padX, function (t) { return t / 15; });
    if (!LAB.rect) { var M = range(ND).map(function (j) { return c[j] || 0; }), m = Math.max.apply(null, M.map(Math.abs)); gridImg(w, M.map(function (t) { return -t / m; }), 236, 24, 13.5, redblue); for (i = 0; i < ND; i++) if (padX[i] > 7) el("rect", { x: 236 + 13.5 * (i % 14) + 4.5, y: 24 + 13.5 * Math.floor(i / 14) + 4.5, width: 4.5, height: 4.5, fill: INK }, w); txt(236, 234, "Votes of the pixels. Dots: your ink.", { "font-size": 12, fill: MUTED }, w); txt(236, 252, "Blue: for “" + q + "”, red: against.", { "font-size": 12, fill: MUTED }, w); }
    else { var L = Object.keys(c).sort(function (a, b) { return Math.abs(c[b]) - Math.abs(c[a]); }).slice(0, 4); L.forEach(function (j, n) { var X = 236 + 102 * (n % 2), Y = 24 + 122 * Math.floor(n / 2); gridImg(w, px, X, Y, 6.7, grey); rectOn(w, LAB.T.L[j], sgn(D, +j), X, Y, 6.7); mid(X + 47, Y + 110, (c[j] > 0 ? "+" : "") + m2(c[j], 2) + (c[j] > 0 ? " for" : " against"), { "font-size": 12, fill: c[j] > 0 ? BLUE : RED, "font-weight": 700 }, w); }); txt(236, 278, "The four loudest rectangles.", { "font-size": 12, fill: MUTED }, w); txt(236, 295, "Ink in blue: for “" + q + "”. In red: against.", { "font-size": 12, fill: MUTED }, w); }
  }
  function sgn(D, j) { var s = 0; D.S.forEach(function (r) { if (r.f === j) s += r.a * r.s; }); return s >= 0 ? 1 : -1; }
  $("#sv-dwhy").addEventListener("click", function (ev) { var g = ev.target.closest("[data-q]"); if (!g) return; var k = +g.getAttribute("data-q"); sel = sel === k ? null : k; drawAnswer(); });
  function clearPad() { pctx.fillStyle = "#000"; pctx.fillRect(0, 0, 224, 224); padX = null; padY = -1; sel = null; drawAnswer(); }
  function fromPad() { var d = pctx.getImageData(0, 0, 224, 224).data, p = new Float64Array(224 * 224); for (var i = 0; i < p.length; i++) p[i] = d[4 * i] / 255; padX = Array.prototype.map.call(prep(p, 224), Math.round); }
  function showTest(i) { sel = null; padY = DIG.t[i]; padX = DIG.U.slice(i * ND, (i + 1) * ND); for (var j = 0; j < ND; j++) { var g = Math.round(17 * padX[j]); pctx.fillStyle = "rgb(" + g + "," + g + "," + g + ")"; pctx.fillRect((j % 14) * 16, Math.floor(j / 14) * 16, 16, 16); } drawAnswer(); }
  function padPt(ev) { var r = pad.getBoundingClientRect(); return [(ev.clientX - r.left) / r.width * 224, (ev.clientY - r.top) / r.height * 224]; }
  function ink(p) { pctx.strokeStyle = "#fff"; pctx.lineWidth = 18; pctx.lineCap = pctx.lineJoin = "round"; pctx.beginPath(); pctx.moveTo(pen[0], pen[1]); pctx.lineTo(p[0], p[1] + 0.01); pctx.stroke(); pen = p; fromPad(); drawAnswer(); }
  pad.addEventListener("pointerdown", function (ev) { ev.preventDefault(); if (padY >= 0) clearPad(); try { pad.setPointerCapture(ev.pointerId); } catch (e) { /* synthetic event */ } pen = padPt(ev); ink(pen); });
  pad.addEventListener("pointermove", function (ev) { if (pen) ink(padPt(ev)); }); ["pointerup", "pointercancel"].forEach(function (n) { pad.addEventListener(n, function () { if (pen) { pen = null; drawAnswer(); } }); });
  $("#sv-learn").addEventListener("click", train); $("#sv-forget").addEventListener("click", forget); ["#sv-dr", "#sv-dn", "#sv-db"].forEach(function (s) { $(s).addEventListener("change", forget); }); $("#sv-clear").addEventListener("click", clearPad);
  function gap(i) { var v = Array.prototype.slice.call(LAB.S[i]).sort(function (a, b) { return b - a; }); return v[0] - v[1]; }
  function pickTest(ok) { if (!DIG) return; if (!done()) { $("#sv-dout").textContent = "Train the detectors first."; return; } for (var s = Math.floor(Math.random() * 1000), i = 0; i < 1000; i++) if (ok((s + i) % 1000)) { showTest((s + i) % 1000); return; } $("#sv-dout").textContent = "There is no such image among the 1,000."; }
  $("#sv-rand").addEventListener("click", function () { if (DIG) showTest(Math.floor(Math.random() * 1000)); });
  $("#sv-wrong").addEventListener("click", function () { pickTest(function (t) { return argmax(LAB.S[t]) !== DIG.t[t]; }); }); $("#sv-close").addEventListener("click", function () { pickTest(function (t) { return gap(t) <= 0.15; }); });
  if (H0.lab === "2") { if (H0.rounds) $("#sv-db").value = H0.rounds; if (H0.rules) $("#sv-dr").value = H0.rules; }
  clearPad(); loadDigits();
  window.AdaStepApi = { steps: getSteps, stepper: function () { return stepper; }, ready: ready, lab: function () { return { LAB: LAB, DIG: DIG, T: T, DD: DD }; } };
}
