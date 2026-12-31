/* k-nearest neighbours, step by step: distances, the vote, territories, the choice of k, units, weights, regression,
 * many dimensions, a k-d tree, and handwritten digits (softmax-digits.png: MNIST at 14 x 14, CC BY-SA 3.0).
 * Self-written for the Hands-on AI Teaching Studio. Licence: MIT.
 * URL hash: #step=N; #play=1 puts "Your own points" first (data=.., k=.., metric=l1|l2 as before).
 */
/* What the signs of each step mean, by step title; stepper.js shows the line below the formulas. */
if (typeof window !== "undefined") window.StepperSymbols = {
  "One distance": "$d$ is the distance.",
  "The k nearest vote": "$\\hat p(c \\mid \\mathbf x)$ is the estimated probability of class $c$ for the new piece $\\mathbf x$.",
  "Other ways to measure": "$d_2$, $d_1$ and $d_\\infty$ are the Euclidean, the Manhattan and the maximum distance.",
  "Why the borders are straight": "$\\mathbf x$ is a place with the coordinates $x_1$ and $x_2$, $\\lVert\\cdot\\rVert$ is the length, and $^\\top$ marks a dot product.",
  "How good can one neighbour be?": "$P(\\text{wrong})$ is the probability that one neighbour gives the wrong answer.",
  "Standardise first": "$x_1$ and $x_2$ are the width and the height in cm, and $z_1$ and $z_2$ are the standardised values.",
  "Closer neighbours may count more": "$N_k$ is the set of the $k$ nearest pieces, $y_i$ the class of piece $i$, and $d(\\mathbf x, \\mathbf x_i)$ its distance.",
  "Numbers instead of classes": "$\\hat y(x)$ is the prediction at $x$, $N_k(x)$ the set of the $k$ nearest points, and $y_i$ the value of point $i$.",
  "In many dimensions nobody is near": "$\\ell$ is the edge of the small box, $r$ the share of the points that it holds, and $m$ the number of dimensions.",
  "All distances become alike": "$m$ is the number of dimensions.",
};
function KnnDemo() {
  "use strict";
  var U = window.StepperUtil;
  var app = document.getElementById("app");

  /* ---------- the maths ---------- */
  function lcg(seed) { var s = seed >>> 0; return function () { s = (Math.imul(s, 1664525) + 1013904223) >>> 0; return s / 4294967296; }; }
  function gauss(r) { var u = 1 - r(), v = r(); return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v); }
  // ten pieces of fruit: width and height in cm, class 0 = lemon, 1 = apple; the first lemon is as round as an apple
  var FRUIT = [[8, 8, 0], [6, 10, 0], [4, 8, 0], [4, 10, 0], [6, 12, 0], [6, 7, 1], [7, 6, 1], [9, 10, 1], [10, 9, 1], [11, 10, 1]];
  // distance with exponent p (1, 2 or Infinity); s = factors that multiply the features (units, standardising)
  function dist(a, b, p, s) {
    var u = Math.abs(a[0] - b[0]) * (s ? s[0] : 1), v = Math.abs(a[1] - b[1]) * (s ? s[1] : 1);
    return p === 1 ? u + v : p === Infinity ? Math.max(u, v) : Math.sqrt(u * u + v * v);
  }
  // all points sorted by distance; equal distances keep the order of the list
  function order(D, q, p, s) { return D.map(function (a, i) { return { i: i, d: dist(a, q, p, s), c: a[2] }; }).sort(function (a, b) { return Math.round(1e9 * a.d) - Math.round(1e9 * b.d) || a.i - b.i; }); }   // rounded, so that equal distances really count as equal
  function vote(o, k, w) { var v = [0, 0], z = w && o[0].d === 0; for (var i = 0; i < k; i++) if (!z || o[i].d === 0) v[o[i].c] += w && !z ? 1 / o[i].d : 1; return v; }   // with weights only the exact matches vote, if there are any
  function answer(v) { return v[1] > v[0] ? 1 : 0; }                    // a tie goes to the first class, as in scikit-learn
  function classify(D, q, k, p, s) { return answer(vote(order(D, q, p, s), k)); }
  function loo(D, k, p, s) { return D.map(function (a, i) { var R = D.slice(0, i).concat(D.slice(i + 1)); return classify(R, a, k, p, s) === a[2]; }); }
  function meanSd(D) { return [0, 1].map(function (j) { var m = 0, v = 0; D.forEach(function (a) { m += a[j] / D.length; }); D.forEach(function (a) { v += (a[j] - m) * (a[j] - m) / D.length; }); return [m, Math.sqrt(v)]; }); }

  // a noisy problem with a known truth: the chance of class 1 rises across a wavy line
  function waveP(x, y) { return 1 / (1 + Math.exp(-(y - 5 - 2 * Math.sin(0.9 * x)))); }
  function waveData(n, seed) { var r = lcg(seed), D = []; for (var i = 0; i < n; i++) { var x = Math.round(1000 * r()) / 100, y = Math.round(1000 * r()) / 100; D.push([x, y, r() < waveP(x, y) ? 1 : 0]); } return D; }
  // share of wrong answers for k = 1 ... n on the points T (all k at once)
  function errorsByK(D, T) {
    var n = D.length, E = new Array(n).fill(0);
    T.forEach(function (t) { var o = order(D, t, 2), v = [0, 0]; for (var k = 0; k < n; k++) { v[o[k].c]++; if (answer(v) !== t[2]) E[k] += 1 / T.length; } });
    return E;
  }
  // error with very many examples, where all k neighbours have the same chance e of class 1
  function binom(n, k) { var b = 1; for (var i = 0; i < k; i++) b = b * (n - i) / (i + 1); return b; }
  function limitError(k, e) { var up = 0; for (var j = (k + 1) / 2; j <= k; j++) up += binom(k, j) * Math.pow(e, j) * Math.pow(1 - e, k - j); return e * (1 - up) + (1 - e) * up; }

  // regression: 41 measurements of a wave at x = 0, 0.25, ..., 10
  function curveF(x) { return 3 + 2 * Math.sin(0.8 * x); }
  var CURVE = (function () { var r = lcg(21), D = []; for (var i = 0; i <= 40; i++) D.push([i / 4, Math.round(100 * (curveF(i / 4) + 0.5 * gauss(r))) / 100]); return D; })();
  function knnMean(D, x, k) { var o = D.map(function (a, i) { return [Math.abs(a[0] - x), i]; }).sort(function (a, b) { return a[0] - b[0] || a[1] - b[1]; }), s = 0; for (var j = 0; j < k; j++) s += D[o[j][1]][1]; return s / k; }

  // distances from one random question to 500 random points in the unit cube with d dimensions
  function cubeDistances(d, seed) { var r = lcg(seed), q = [], out = [], i, j; for (j = 0; j < d; j++) q.push(r()); for (i = 0; i < 500; i++) { var s = 0; for (j = 0; j < d; j++) { var u = r() - q[j]; s += u * u; } out.push(Math.sqrt(s)); } return out; }

  // k-d tree: split at the median, x and y in turn; the search skips boxes that are too far away
  function kdBuild(P, idx, depth, box) {
    if (idx.length <= 4) return { leaf: idx, box: box };
    var a = depth % 2, s = idx.slice().sort(function (i, j) { return P[i][a] - P[j][a] || i - j; }), m = s.length >> 1, c = (P[s[m - 1]][a] + P[s[m]][a]) / 2, L = box.slice(), R = box.slice(); L[a + 2] = c; R[a] = c;
    return { a: a, c: c, box: box, l: kdBuild(P, s.slice(0, m), depth + 1, L), r: kdBuild(P, s.slice(m), depth + 1, R) };
  }
  function kdSearch(P, T, q, k) {
    var best = [], seen = [], skipped = [];
    (function go(t) {
      var dx = Math.max(t.box[0] - q[0], 0, q[0] - t.box[2]), dy = Math.max(t.box[1] - q[1], 0, q[1] - t.box[3]);
      if (best.length === k && dx * dx + dy * dy > best[k - 1][0]) { skipped.push(t.box); return; }
      if (t.leaf) { t.leaf.forEach(function (i) { var u = P[i][0] - q[0], v = P[i][1] - q[1]; seen.push(i); best.push([u * u + v * v, i]); best.sort(function (a, b) { return a[0] - b[0] || a[1] - b[1]; }); if (best.length > k) best.pop(); }); return; }
      if (q[t.a] < t.c) { go(t.l); go(t.r); } else { go(t.r); go(t.l); }
    })(T);
    return { best: best.map(function (b) { return b[1]; }), r: Math.sqrt(best[best.length - 1][0]), seen: seen, skipped: skipped };
  }
  function cloud(seed) { var r = lcg(seed), P = []; for (var i = 0; i < 200; i++) P.push([10 * r(), 10 * r()]); return P; }

  /* ---------- digits: 196 grey levels from 0 to 15 per image ---------- */
  var ND = 196, KMAX = 25;
  function sqd(X, i, Y, j) { var s = 0, a = i * ND, b = j * ND; for (var t = 0; t < ND; t++) { var u = X[a + t] - Y[b + t]; s += u * u; } return s; }
  function insert(list, d, i, K) { var n = list.length; if (n === K && d >= list[n - 1][0]) return; var j = n; list.push(null); while (j > 0 && list[j - 1][0] > d) { list[j] = list[j - 1]; j--; } list[j] = [d, i]; if (list.length > K) list.pop(); }
  function nearestDigits(X, n, Q, q, K) { var L = []; for (var i = 0; i < n; i++) insert(L, sqd(X, i, Q, q), i, K); return L; }   // [squared distance, index]
  function digitVotes(L, k, y) { var v = new Array(10).fill(0); for (var i = 0; i < k && i < L.length; i++) v[y[L[i][1]]]++; return v; }
  function top(v) { var a = 0; for (var i = 1; i < v.length; i++) if (v[i] > v[a]) a = i; return a; }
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
  function f(v, k) { if (!isFinite(v)) return "–"; var s = v.toFixed(k == null ? 3 : k); if (s.indexOf(".") >= 0) s = s.replace(/0+$/, "").replace(/\.$/, ""); return s === "-0" ? "0" : s; }
  function eq(v, k) { return (Math.abs(+v.toFixed(k) - v) < 1e-12 ? "= " : "≈ ") + f(v, k); }   // "=" only if the printed number is exact
  function pc(v, k) { return isNaN(v) ? "–" : f(100 * v, k == null ? 1 : k) + "%"; }
  var NAME = ["lemon", "apple"], COL = ["#a16207", "#c0392b"], FILL = ["#facc15", "#dc2626"], LIGHT = [[253, 243, 196], [250, 208, 203]];
  var INK = "#1f2933", MUTED = "#7b8794", BLUE = "#1d4ed8", GREEN = "#16a34a", AMBER = "#d97706", PURPLE = "#7c3aed";
  function tag(c) { return '<b style="color:' + COL[c] + '">' + NAME[c] + "</b>"; }

  /* ---------- layout ---------- */
  app.innerHTML =
    '<div id="kn-steps"><div id="kn-bar"></div><div class="kn-main"><div class="kn-plotbox">' +
    '<svg id="kn-plot" viewBox="0 0 440 376" role="img" aria-label="Picture of the step"></svg><div class="st-legend" id="kn-legend"></div>' +
    '<svg id="kn-side" viewBox="0 0 440 190" role="img" aria-label="Second picture of the step"></svg>' +
    '<div class="kn-btns" id="kn-ctl"></div><div class="kn-out" id="kn-out" aria-live="polite"></div></div>' +
    '<div class="kn-exp"><div id="kn-card"></div></div></div></div>' +
    '<div class="st-sec" id="kn-play"><h2>Your own points</h2><p>Tap to add points of the selected class. Drag the black ★: the lines show its k nearest neighbours, and it takes the class that most of them vote for. The background shows the answer at every location.</p><div id="kn-frame"></div></div>' +
    '<div class="st-sec" id="kn-digits"><h2>Read handwritten digits by comparing</h2><p>There is no training here, only storing: up to 4,000 small images of digits. Each new image is compared with every stored one, and the k most similar vote. Everything runs in your browser.</p><div class="st-cols"><div>' +
    '<div class="s2d-row"><button type="button" id="kn-learn">▶ Store the images and test</button><button type="button" id="kn-forget">Forget all</button></div>' +
    '<div class="s2d-row"><label>k <select id="kn-dk"><option>1</option><option>3</option><option selected>5</option><option>9</option><option>25</option></select></label> <label>stored images <select id="kn-dn"><option>0</option><option>10</option><option>100</option><option>300</option><option>1000</option><option>2000</option><option>4000</option></select></label></div>' +
    '<div class="s2d-stats" id="kn-dstat">Loading the images …</div><svg id="kn-dcurve" viewBox="0 0 340 176" class="kn-small" role="img" aria-label="Correct answers against the number of stored images"></svg></div><div>' +
    '<canvas id="kn-draw" width="224" height="224" class="kn-draw" aria-label="Draw a digit here"></canvas>' +
    '<div class="s2d-row" style="margin-top:8px"><button type="button" id="kn-clear">Clear</button><button type="button" id="kn-rand">Show a test image</button><button type="button" id="kn-wrong">Show a mistake</button></div>' +
    '<div class="kn-out" id="kn-dout" aria-live="polite"></div><canvas id="kn-near" width="680" height="300" class="kn-near" aria-label="The most similar stored images"></canvas></div></div></div>';
  var $ = function (s) { return app.querySelector(s); }, svg = $("#kn-plot"), side = $("#kn-side"), NS = "http://www.w3.org/2000/svg";
  if (U.readHash().play) app.insertBefore($("#kn-play"), $("#kn-steps"));
  function el(t, at, par) { var e = document.createElementNS(NS, t); for (var k in at) e.setAttribute(k, at[k]); (par || svg).appendChild(e); return e; }
  function txt(x, y, s, at, par) { var e = el("text", Object.assign({ x: x, y: y, "font-size": 12.5, fill: INK, "class": "kn-lab" }, at || {}), par); e.textContent = s; return e; }
  function mid(x, y, s, at, par) { return txt(x, y, s, Object.assign({ "text-anchor": "middle" }, at || {}), par); }
  function wipe(e) { while (e.firstChild) e.removeChild(e.firstChild); }
  function pathOf(P) { return P.map(function (p, i) { return (i ? "L" : "M") + p[0].toFixed(1) + "," + p[1].toFixed(1); }).join(""); }
  function box(par, x, y, w, h, x0, x1, y0, y1, xt, yt, xl, yl) {   // axes in a box; returns the two scales
    var X = function (v) { return x + (v - x0) / (x1 - x0) * w; }, Y = function (v) { return y + h - (v - y0) / (y1 - y0) * h; };
    el("rect", { x: x, y: y, width: w, height: h, fill: "#fff", stroke: "#cbd2d9" }, par);
    xt.forEach(function (t) { var v = t.length ? t[0] : t, s = t.length ? t[1] : f(t); el("line", { x1: X(v), x2: X(v), y1: y, y2: y + h, stroke: "#eef0f2" }, par); mid(X(v), y + h + 15, s, { fill: MUTED, "font-size": 11.5 }, par); });
    yt.forEach(function (t) { var v = t.length ? t[0] : t, s = t.length ? t[1] : f(t); el("line", { x1: x, x2: x + w, y1: Y(v), y2: Y(v), stroke: "#eef0f2" }, par); txt(x - 5, Y(v) + 4, s, { "text-anchor": "end", fill: MUTED, "font-size": 11.5 }, par); });
    if (xl) mid(x + w / 2, y + h + 31, xl, {}, par); if (yl) txt(x + 4, y - 5, yl, {}, par);
    return { X: X, Y: Y };
  }

  /* ---------- state of the steps ---------- */
  var Q0 = [7, 8], q = Q0.slice(), pick = null, rev = 1, cur = null, show = {}, idx = -1, tm = null;
  var MS = meanSd(FRUIT), SCALES = { cm: [1, 1], mm: [1, 10], std: [1 / MS[0][1], 1 / MS[1][1]] };
  var WAVE = waveData(120, 3), WTEST = null, WERR = null;
  function wave() { if (!WERR) { WTEST = waveData(2000, 77); WERR = { tr: errorsByK(WAVE, WAVE), te: errorsByK(WAVE, WTEST) }; var b = 0, m = 0, G = 100; for (var i = 0; i < G; i++) for (var j = 0; j < G; j++) { var e = waveP((i + 0.5) / G * 10, (j + 0.5) / G * 10); b += Math.min(e, 1 - e); m++; } WERR.best = b / m; } return WERR; }
  var CLOUD = cloud(4), KD = kdBuild(CLOUD, CLOUD.map(function (_, i) { return i; }), 0, [0, 0, 10, 10]), kq = [6.2, 4.1], kqr = lcg(9);

  // the plane of the fruit: 36 pixels per cm in both directions, so a circle looks like a circle
  var FX = function (v) { return 34 + (v - 2) * 36; }, FY = function (v) { return 336 - (v - 4) * 36; };
  var mapC = {};
  function mapURL(key, fn, x0, x1, y0, y1, nx, ny) {
    if (mapC[key]) return mapC[key]; var c = document.createElement("canvas"); c.width = nx; c.height = ny; var x = c.getContext("2d"), im = x.createImageData(nx, ny);
    for (var i = 0; i < ny; i++) for (var j = 0; j < nx; j++) { var g = LIGHT[fn([x0 + (x1 - x0) * (j + 0.5) / nx, y1 - (y1 - y0) * (i + 0.5) / ny])], t = 4 * (i * nx + j); im.data[t] = g[0]; im.data[t + 1] = g[1]; im.data[t + 2] = g[2]; im.data[t + 3] = 255; }
    x.putImageData(im, 0, 0); return mapC[key] = c.toDataURL();
  }
  function piece(x, y, c, r, at) { return el("ellipse", Object.assign({ cx: x, cy: y, rx: c ? r : r * 0.8, ry: c ? r : r * 1.15, fill: FILL[c], stroke: "#222", "stroke-width": 1.3 }, at || {})); }
  function star(x, y, par) { mid(x, y + 9, "★", { "font-size": 27, fill: "#111", stroke: "#fff", "stroke-width": 3 }, par); }
  function shape(x, y, r, p, at) {   // all points at distance r: circle, diamond or square
    var o = Object.assign({ fill: "rgba(29,78,216,0.07)", stroke: BLUE, "stroke-width": 1.6, "stroke-dasharray": "5 4" }, at || {});
    if (p === 1) el("path", Object.assign({ d: pathOf([[x, y - r], [x + r, y], [x, y + r], [x - r, y]]) + "Z" }, o)); else if (p === Infinity) el("rect", Object.assign({ x: x - r, y: y - r, width: 2 * r, height: 2 * r }, o)); else el("circle", Object.assign({ cx: x, cy: y, r: r }, o));
  }
  var DRAW = {
    fruit: function (s) {
      var p = s.p || 2, a = box(svg, 34, 12, 396, 324, 2, 13, 4, 13, [2, 4, 6, 8, 10, 12], [4, 6, 8, 10, 12], "width (cm)", "");
      if (s.map) { var sc = SCALES[s.scale || "cm"]; el("image", { x: 34, y: 12, width: 396, height: 324, href: mapURL(["f", s.map, p, s.scale].join(), function (z) { return classify(FRUIT, z, s.map, p, sc); }, 2, 13, 4, 13, 198, 162), style: "image-rendering:pixelated" }); }
      var o = order(FRUIT, q, p, SCALES[s.scale || "cm"]), K = s.k || 0, r = 0;
      if (K && !s.scale && !s.loo) { r = o[K - 1].d * (s.anim ? rev : 1); shape(a.X(q[0]), a.Y(q[1]), r * 36, p); }
      txt(40, 26, "height (cm)");
      if (s.loo) {
        var n = Math.min(10, Math.floor(rev * 10.999)), R = loo(FRUIT, s.loo, 2); FRUIT.forEach(function (u, i) { piece(a.X(u[0]), a.Y(u[1]), u[2], 9); if (i < n) mid(a.X(u[0]) + 15, a.Y(u[1]) - 7, R[i] ? "✓" : "✗", { "font-size": 17, "font-weight": 700, fill: R[i] ? GREEN : "#b42318" }); });
        if (n < 10) { var u0 = FRUIT[n], rest = FRUIT.filter(function (_, i) { return i !== n; }), oo = order(rest, u0, 2); for (var j = 0; j < s.loo; j++) el("line", { x1: a.X(u0[0]), y1: a.Y(u0[1]), x2: a.X(rest[oo[j].i][0]), y2: a.Y(rest[oo[j].i][1]), stroke: BLUE, "stroke-width": 1.6 }); el("circle", { cx: a.X(u0[0]), cy: a.Y(u0[1]), r: 14, fill: "none", stroke: BLUE, "stroke-width": 2.5 }); }
        return;
      }
      if (s.bis) {   // bisector of two pieces
        var A = FRUIT[s.bis[0]], B = FRUIT[s.bis[1]], nx = B[0] - A[0], ny = B[1] - A[1], mx = (A[0] + B[0]) / 2, my = (A[1] + B[1]) / 2, L = 30;
        el("clipPath", { id: "kn-clip" }).appendChild(document.createElementNS(NS, "rect")); var cr = svg.querySelector("#kn-clip rect"); [["x", 34], ["y", 12], ["width", 396], ["height", 324]].forEach(function (z) { cr.setAttribute(z[0], z[1]); });
        el("line", { x1: a.X(mx - ny * L), y1: a.Y(my + nx * L), x2: a.X(mx + ny * L), y2: a.Y(my - nx * L), stroke: PURPLE, "stroke-width": 2.5, "clip-path": "url(#kn-clip)" }); el("line", { x1: a.X(A[0]), y1: a.Y(A[1]), x2: a.X(B[0]), y2: a.Y(B[1]), stroke: INK, "stroke-dasharray": "4 3" });
      }
      if (s.leg != null) { var g = FRUIT[s.leg]; el("path", { d: pathOf([[a.X(q[0]), a.Y(q[1])], [a.X(g[0]), a.Y(q[1])], [a.X(g[0]), a.Y(g[1])]]), fill: "none", stroke: AMBER, "stroke-width": 2.5 }); el("line", { x1: a.X(q[0]), y1: a.Y(q[1]), x2: a.X(g[0]), y2: a.Y(g[1]), stroke: BLUE, "stroke-width": 2.5 }); }
      for (var i = 0; i < (s.lines ? K : 0); i++) if (s.scale || o[i].d <= r + 1e-9) el("line", { x1: a.X(q[0]), y1: a.Y(q[1]), x2: a.X(FRUIT[o[i].i][0]), y2: a.Y(FRUIT[o[i].i][1]), stroke: BLUE, "stroke-width": 2 });
      FRUIT.forEach(function (u, i) { piece(a.X(u[0]), a.Y(u[1]), u[2], 9); if (s.num) mid(a.X(u[0]), a.Y(u[1]) - 14, i + 1, { "font-size": 12, fill: MUTED }); });
      if (!s.noq) star(a.X(q[0]), a.Y(q[1]));
    },
    wave: function (s) {
      var a = box(svg, 60, 12, 324, 324, 0, 10, 0, 10, [0, 2, 4, 6, 8, 10], [0, 2, 4, 6, 8, 10], "", "");
      el("image", { x: 60, y: 12, width: 324, height: 324, href: mapURL("w" + s.k, function (z) { return classify(WAVE, z, s.k, 2); }, 0, 10, 0, 10, 108, 108), style: "image-rendering:pixelated" });
      WAVE.forEach(function (u) { piece(a.X(u[0]), a.Y(u[1]), u[2], 4.5); });
      var P = []; for (var x = 0; x <= 10; x += 0.1) P.push([a.X(x), a.Y(5 + 2 * Math.sin(0.9 * x))]); el("path", { d: pathOf(P), fill: "none", stroke: INK, "stroke-width": 2, "stroke-dasharray": "6 4" });
      mid(222, 368, "dashed: the true border; with this one you cannot do better");
    },
    limit: function (s) {
      var a = box(svg, 50, 24, 376, 300, 0, 1, 0, 0.55, [0, 0.25, 0.5, 0.75, 1], [0, 0.1, 0.2, 0.3, 0.4, 0.5], "true chance η of class 1 at this place", "share of wrong answers");
      function c(fn, col, d) { var P = []; for (var e = 0; e <= 1.0001; e += 0.01) P.push([a.X(e), a.Y(fn(e))]); P = P.filter(function (z) { return z[1] >= 24; }); if (d) [P.slice(0, P.length / 2), P.slice(P.length / 2)].forEach(function (H) { el("path", { d: pathOf(H), fill: "none", stroke: col, "stroke-width": 2.6, "stroke-dasharray": d }); }); else el("path", { d: pathOf(P), fill: "none", stroke: col, "stroke-width": 2.6, "stroke-dasharray": d || "none" }); }
      c(function (e) { return Math.min(e, 1 - e); }, INK); c(function (e) { return 2 * Math.min(e, 1 - e); }, "#9aa5b1", "5 4"); c(function (e) { return limitError(1, e); }, "#b42318"); if (s.k > 1) c(function (e) { return limitError(s.k, e); }, BLUE);
      var e0 = 0.2; [[Math.min(e0, 1 - e0), INK], [limitError(1, e0), "#b42318"]].concat(s.k > 1 ? [[limitError(s.k, e0), BLUE]] : []).forEach(function (z) { el("circle", { cx: a.X(e0), cy: a.Y(z[0]), r: 5, fill: z[1], stroke: "#fff" }); });
    },
    curve: function (s) {
      var a = box(svg, 40, 14, 388, 318, 0, 10, 0, 6.2, [0, 2, 4, 6, 8, 10], [0, 2, 4, 6], "x", ""), P = [], T = [], lim = 10 * (s.anim ? rev : 1);
      for (var x = 0; x <= 10.001; x += 0.05) { T.push([a.X(x), a.Y(curveF(x))]); if (x <= lim) { var v = knnMean(CURVE, x, s.k), l = P[P.length - 1]; if (l && Math.abs(l[1] - a.Y(v)) > 1e-6) P.push([a.X(x), l[1]]); P.push([a.X(x), a.Y(v)]); } }
      el("path", { d: pathOf(T), fill: "none", stroke: "#9aa5b1", "stroke-width": 2, "stroke-dasharray": "6 4" }); CURVE.forEach(function (u) { el("circle", { cx: a.X(u[0]), cy: a.Y(u[1]), r: 4, fill: AMBER, stroke: "#fff" }); }); if (P.length) el("path", { d: pathOf(P), fill: "none", stroke: BLUE, "stroke-width": 2.6 });
    },
    edge: function (s) {
      var a = box(svg, 50, 24, 376, 300, 1, 100, 0, 1, [1, 20, 40, 60, 80, 100], [0, 0.25, 0.5, 0.75, 1], "number of dimensions m", "edge of the box that holds the share r");
      [[0.1, BLUE], [0.01, PURPLE]].forEach(function (z) { var P = []; for (var d = 1; d <= 100; d++) P.push([a.X(d), a.Y(Math.pow(z[0], 1 / d))]); el("path", { d: pathOf(P), fill: "none", stroke: z[1], "stroke-width": 2.6 }); el("circle", { cx: a.X(s.d), cy: a.Y(Math.pow(z[0], 1 / s.d)), r: 6, fill: z[1], stroke: "#fff", "stroke-width": 2 }); });
      var e = Math.pow(0.1, 1 / s.d); el("rect", { x: 290, y: 190, width: 110, height: 110, fill: "#fff", stroke: INK }); el("rect", { x: 290, y: 190 + 110 * (1 - e), width: 110 * e, height: 110 * e, fill: "rgba(29,78,216,0.25)", stroke: BLUE }); mid(345, 316, "one side of the box, r = 10%", { "font-size": 11.5 });
    },
    cube: function (s) {
      var D = cubeDistances(s.d, 5), H = new Array(40).fill(0), m = Math.sqrt(s.d / 6), x1 = Math.max.apply(null, D) * 1.32, gap = [0.25, 0.5, 1, 2, 5].filter(function (z) { return x1 / z < 6; })[0], a = box(svg, 34, 24, 392, 300, 0, x1, 0, 1, [0, 1, 2, 3, 4, 5].map(function (i) { return i * gap; }).filter(function (v) { return v <= x1; }), [], "distance from the question", "how many of the 500 points"); D.forEach(function (v) { H[Math.min(39, Math.floor(v / x1 * 40))]++; });
      var M = Math.max.apply(null, H); H.forEach(function (h, i) { var t = h / M * 0.92 * rev; if (h) el("rect", { x: a.X(x1 * i / 40) + 0.5, y: a.Y(t), width: 392 / 40 - 1, height: 324 - a.Y(t), fill: BLUE, opacity: 0.75 }); });
      [[Math.min.apply(null, D), "nearest", GREEN], [Math.max.apply(null, D), "farthest", "#b42318"]].forEach(function (z, i) { el("line", { x1: a.X(z[0]), x2: a.X(z[0]), y1: 40, y2: 324, stroke: z[2], "stroke-width": 2.4 }); var l = !i && a.X(z[0]) > 130; txt(a.X(z[0]) + (l ? -5 : 5), 38, z[1] + " " + f(z[0], 2), { fill: z[2], "font-weight": 700, "text-anchor": l ? "end" : "start" }); });
    },
    tree: function (s) {
      var a = box(svg, 58, 12, 324, 324, 0, 10, 0, 10, [0, 5, 10], [0, 5, 10], "", ""), R = kdSearch(CLOUD, KD, kq, 3), n = Math.round(rev * R.seen.length), on = {}; R.seen.slice(0, n).forEach(function (i) { on[i] = 1; });
      if (rev === 1) R.skipped.forEach(function (b) { el("rect", { x: a.X(b[0]), y: a.Y(b[3]), width: (b[2] - b[0]) * 32.4, height: (b[3] - b[1]) * 32.4, fill: "#e5e7eb" }); });
      (function g(t) { if (t.leaf) return; var b = t.box; el("line", t.a ? { x1: a.X(b[0]), x2: a.X(b[2]), y1: a.Y(t.c), y2: a.Y(t.c), stroke: "#9aa5b1" } : { x1: a.X(t.c), x2: a.X(t.c), y1: a.Y(b[1]), y2: a.Y(b[3]), stroke: "#9aa5b1" }); g(t.l); g(t.r); })(KD);
      CLOUD.forEach(function (u, i) { el("circle", { cx: a.X(u[0]), cy: a.Y(u[1]), r: on[i] ? 5 : 3.2, fill: on[i] ? AMBER : "#94a3b8", stroke: "#fff" }); }); if (rev === 1) { R.best.forEach(function (i) { el("circle", { cx: a.X(CLOUD[i][0]), cy: a.Y(CLOUD[i][1]), r: 6, fill: GREEN, stroke: "#fff" }); }); shape(a.X(kq[0]), a.Y(kq[1]), R.r * 32.4, 2); } star(a.X(kq[0]), a.Y(kq[1]));
      mid(220, 368, "grey boxes are skipped without looking inside");
    },
    digits: function (s) {
      if (!DIG) { mid(220, 180, digErr ? "The images could not be loaded." : "Loading the images …"); return; }
      var w = lookUp(s.v), c = document.createElement("canvas"); c.width = 880; c.height = 700; var x = c.getContext("2d"); x.scale(2, 2); x.fillStyle = "#fff"; x.fillRect(0, 0, 440, 350);
      paint(x, w.x, 0, 16, 34, 9); w.L.slice(0, 5).forEach(function (l, i) { if (rev * 5.99 > i + 1 || rev === 1) paint(x, DIG.X, l[1], 12 + 85 * i, 206, 5.4); });
      el("image", { x: 0, y: 0, width: 440, height: 350, href: c.toDataURL() }); txt(16, 26, "the question" + (w.y >= 0 ? ": a " + w.y : "")); txt(12, 196, "the five most similar of 4,000 stored images"); w.L.slice(0, 5).forEach(function (l, i) { if (rev === 1) { mid(50 + 85 * i, 298, "a " + DIG.y[l[1]], { "font-weight": 700 }); mid(50 + 85 * i, 314, "d ≈ " + (Math.sqrt(l[0]) / 15).toFixed(2), { fill: MUTED }); } });
      var v = digitVotes(w.L, 5, DIG.y), t = top(v); if (rev === 1) { v.forEach(function (n, k) { el("rect", { x: 170 + 26 * k, y: 140 - 20 * n, width: 20, height: Math.max(1, 20 * n), fill: k === t ? AMBER : "#94a3b8" }); mid(180 + 26 * k, 156, k, k === w.y ? { "font-weight": 700, fill: GREEN } : {}); }); mid(298, 26, "votes of the five"); }
    },
  };
  var SIDE = {
    looBars: function (s) { var ks = [1, 3, 5, 7, 9], a = box(side, 40, 22, 386, 125, 0, 5, 0, 10.5, ks.map(function (k, i) { return [i + 0.5, "k = " + k]; }), [0, 5, 10], "", "fruits judged correctly by the other nine"); ks.forEach(function (k, i) { var n = loo(FRUIT, k, 2).filter(Boolean).length; el("rect", { x: a.X(i + 0.2), y: a.Y(n), width: 0.6 * 77.2, height: Math.max(1, 147 - a.Y(n)), fill: k === s.k ? BLUE : "#bcd0fa" }, side); mid(a.X(i + 0.5), a.Y(n) - 4, n, { "font-weight": 700 }, side); }); },
    errors: function (s) {
      var E = wave(), lg = function (k) { return Math.log10(k); }, a = box(side, 44, 22, 382, 125, 0, lg(120), 0, 0.55, [1, 3, 9, 25, 61, 119].map(function (k) { return [lg(k), k]; }), [0, 0.2, 0.4], "k", "share of wrong answers");
      function c(A, col) { var P = []; for (var k = 1; k <= 119; k += 2) P.push([a.X(lg(k)), a.Y(A[k - 1])]); el("path", { d: pathOf(P), fill: "none", stroke: col, "stroke-width": 2.4 }, side); el("circle", { cx: a.X(lg(s.k)), cy: a.Y(A[s.k - 1]), r: 5, fill: col, stroke: "#fff" }, side); }
      el("line", { x1: 44, x2: 426, y1: a.Y(E.best), y2: a.Y(E.best), stroke: INK, "stroke-dasharray": "5 4" }, side); c(E.tr, AMBER); c(E.te, BLUE);
    },
    parts: function (s) {   // squared distances split into the part of the width and the part of the height
      var o = order(FRUIT, q, 2, SCALES[s.scale]), sc = SCALES[s.scale], m = o[9].d * o[9].d; txt(8, 13, "squared distance = width part (blue) + height part (orange)", {}, side);
      o.forEach(function (z, i) { var u = Math.pow((FRUIT[z.i][0] - q[0]) * sc[0], 2) / m * 330, v = Math.pow((FRUIT[z.i][1] - q[1]) * sc[1], 2) / m * 330, y = 20 + 16.6 * i; if (i < 3) el("rect", { x: 2, y: y, width: 436, height: 16, fill: "#eff6ff" }, side); el("ellipse", { cx: 14, cy: y + 8, rx: z.c ? 5.5 : 4.5, ry: z.c ? 5.5 : 6.5, fill: FILL[z.c], stroke: "#222" }, side); txt(26, y + 12, FRUIT[z.i][0] + " × " + FRUIT[z.i][1], { "font-size": 11 }, side); el("rect", { x: 74, y: y + 3, width: u, height: 10, fill: BLUE }, side); el("rect", { x: 74 + u, y: y + 3, width: v, height: 10, fill: AMBER }, side); });
    },
    votes: function (s) { var v = vote(order(FRUIT, q, 2), s.k, s.w), m = Math.max(v[0], v[1], 0.01); txt(8, 16, s.w ? (order(FRUIT, q, 2)[0].d === 0 ? "distance 0: only the exact match votes" : "votes with weight 1/d") : "votes", {}, side); [0, 1].forEach(function (c) { var y = 34 + 62 * c; txt(8, y + 26, NAME[c], { "font-weight": 700, fill: COL[c] }, side); el("rect", { x: 66, y: y, width: 300 * v[c] / m, height: 42, fill: FILL[c], opacity: 0.8 }, side); txt(72 + 300 * v[c] / m, y + 26, f(v[c]), { "font-weight": 700 }, side); }); },
  };
  var LEG = { fruit: '<span><i class="sq" style="background:' + FILL[0] + '"></i>lemon</span><span><i class="sq" style="background:' + FILL[1] + '"></i>apple</span><span>★ the unknown fruit</span>', wave: '<span><i class="sq" style="background:' + FILL[0] + '"></i>class 0</span><span><i class="sq" style="background:' + FILL[1] + '"></i>class 1</span>', limit: '<span><i style="background:' + INK + '"></i>best possible</span><span><i style="background:#b42318"></i>k = 1</span><span><i style="background:#9aa5b1"></i>twice the best</span><span><i style="background:' + BLUE + '"></i>chosen k</span>', curve: '<span><i style="background:' + AMBER + '"></i>41 measurements</span><span><i style="background:#9aa5b1"></i>truth</span><span><i style="background:' + BLUE + '"></i>mean of the k nearest</span>', edge: '<span><i style="background:' + BLUE + '"></i>r = 10% of the data</span><span><i style="background:' + PURPLE + '"></i>r = 1%</span>', tree: '<span><i class="sq" style="background:' + AMBER + '"></i>compared</span><span><i class="sq" style="background:' + GREEN + '"></i>the 3 nearest</span><span><i class="sq" style="background:#94a3b8"></i>never looked at</span>' };
  function draw() { wipe(svg); svg.style.touchAction = show.drag ? "none" : "auto"; DRAW[show.view](show); wipe(side); side.style.display = show.side ? "" : "none"; if (show.side) SIDE[show.side](show); var g = LEG[show.view] || ""; if (show.noq || show.loo) g = g.replace("<span>★ the unknown fruit</span>", ""); if (show.view === "limit" && show.k === 1) g = g.replace(/<span>(?:(?!<span>).)*chosen k<\/span>/, "");
    $("#kn-legend").innerHTML = g + (show.side === "errors" ? '<span><i style="background:' + AMBER + '"></i>stored points</span><span><i style="background:' + BLUE + '"></i>2,000 new points</span><span>dashed line in the lower chart: best possible rule</span>' : ""); }

  /* ---------- the steps ---------- */
  function tbl(cols, rows, hl) { return '<div class="st-wrap"><table class="st-tbl"><tr>' + cols.map(function (c) { return "<th>" + c + "</th>"; }).join("") + "</tr>" + rows.map(function (r, i) { return "<tr" + (i < hl ? ' class="hl"' : "") + ">" + r.map(function (c) { return "<td>" + c + "</td>"; }).join("") + "</tr>"; }).join("") + "</table></div>"; }
  function votesText(k, p, s) { var v = vote(order(FRUIT, q, p, s), k); return v[0] + " lemon" + (v[0] === 1 ? "" : "s") + ", " + v[1] + " apple" + (v[1] === 1 ? "" : "s") + " → " + (v[0] === v[1] ? "<b>a tie</b>" : tag(answer(v))); }
  function weighted(k) { var v = vote(order(FRUIT, q, 2), k, 1); return "Weighted: lemon " + eq(v[0], 3) + ", apple " + eq(v[1], 3) + " → " + (Math.abs(v[0] - v[1]) < 1e-9 ? "<b>a tie</b>" : tag(answer(v))); }
  // two pieces exactly as far away, and only one place left among the k: say who counts
  function lastPlace(k, p, s) { var w = order(FRUIT, q, p, s); return k < 10 && Math.abs(w[k].d - w[k - 1].d) < 1e-9 ? " Some pieces are tied for the last place; the lowest number counts." : ""; }
  function getSteps() {
    var o = order(FRUIT, q, 2), near = o.filter(function (z) { return z.d - o[0].d < 1e-9; }), nos = near.map(function (z) { return z.i + 1; }), at = "(" + f(q[0], 2) + ",\\ " + f(q[1], 2) + ")", S = [], KS = [[1, "1"], [3, "3"], [5, "5"], [7, "7"], [9, "9"]], best = wave(), bk = 1; for (var k = 1; k < 120; k += 2) if (best.te[k - 1] < best.te[bk - 1]) bk = k;
    S.push({ phase: "d", title: "A box of fruit and one unknown piece", text: "Ten pieces of fruit, measured with a ruler: five lemons and five apples. One lemon (number 1) is as round as an apple. A new piece is " + f(q[0], 2) + " cm wide and " + f(q[1], 2) + " cm high: the star. What is it? There is no formula yet and nothing to train. The idea is to look at the most similar pieces we know. <b>You can drag the star</b> in most steps with fruit, and all numbers follow.",
      html: tbl(["no.", "width", "height", "is"], FRUIT.map(function (a, i) { return [i + 1, a[0], a[1], tag(a[2])]; })), show: { view: "fruit", num: 1, drag: 1 } });
    S.push({ phase: "d", title: "One distance", text: "How similar are two pieces? Go sideways by the difference in width, then up or down by the difference in height (orange). The straight way (blue) is the longest side of a right triangle, so Pythagoras gives its length: the <b>Euclidean distance</b>.",
      ctl: { label: "piece", vals: FRUIT.map(function (_, i) { return [i, String(i + 1)]; }), def: 5 }, show: function (i) { return { view: "fruit", num: 1, leg: i, drag: 1 }; }, texf: function (i) { var a = FRUIT[i], u = f(a[0] - q[0], 2), v = f(a[1] - q[1], 2); return ["\\begin{aligned} d &= \\sqrt{(" + a[0] + " - " + f(q[0], 2) + ")^2 + (" + a[1] + " - " + f(q[1], 2) + ")^2} \\\\ &= \\sqrt{(" + u + ")^2 + (" + v + ")^2} \\\\ &" + (Math.abs(+f(dist(a, q, 2)) - dist(a, q, 2)) < 1e-9 ? "= " : "\\approx ") + f(dist(a, q, 2)) + " \\end{aligned}"]; } });
    S.push({ phase: "d", title: "All distances, sorted", text: "Do this for every piece and sort. The table is the complete “thinking” of the method. " + (near.length > 1 ? "The nearest pieces are numbers " + nos.slice(0, -1).join(", ") + " and " + nos[nos.length - 1] + ", " + (near.length > 2 ? "all" : "both") + " at a distance of " + f(o[0].d) + " cm." : "The nearest piece is number " + nos[0] + ", " + (o[0].c ? "an " : "a ") + tag(o[0].c) + ", at a distance of " + f(o[0].d) + " cm."),
      html: tbl(["rank", "no.", "distance", "is"], o.map(function (z, i) { return [i + 1, z.i + 1, f(z.d), tag(z.c)]; }), near.length), show: { view: "fruit", num: 1, k: near.length, lines: 1, drag: 1 } });
    S.push({ phase: "d", title: "The k nearest vote", text: "The nearest neighbour alone may be an odd one. So let the <b>k nearest</b> vote. Blow up a circle around the star until it contains $k$ pieces. The class with most votes wins, and its share of the votes serves as a probability.",
      texLabel: "Formula", tex: ["\\hat p(c \\mid \\mathbf x) = \\frac{\\text{votes for } c}{k}"], ctl: { label: "k", vals: KS, def: 3, again: "▶ Blow up the circle" }, show: function (k) { return { view: "fruit", k: k, lines: 1, anim: 1600, drag: 1 }; }, read: function (k) { var v = vote(o, k); return "k = " + k + ": " + votesText(k, 2) + " with probability " + Math.max(v[0], v[1]) + "/" + k + (k > 1 ? " " + eq(Math.max(v[0], v[1]) / k, 2) : " = 1") + "." + lastPlace(k, 2); } });
    S.push({ phase: "d", title: "An even k can end in a tie", text: "With two classes and an even $k$, both can get the same number of votes. A program still has to answer. Some take the nearest neighbour's class, scikit-learn takes the class that comes first in its list. With two classes an <b>odd</b> $k$ avoids the problem. With three or more classes ties can happen for odd $k$ too, for example 1 : 1 : 1.",
      ctl: { label: "k", vals: [[2, "2"], [3, "3"], [4, "4"], [5, "5"], [6, "6"]], def: 2 }, show: function (k) { return { view: "fruit", k: k, lines: 1, side: "votes", drag: 1 }; }, read: function (k) { return "k = " + k + ": " + votesText(k, 2) + "." + lastPlace(k, 2); } });
    S.push({ phase: "d", title: "Other ways to measure", text: "The <b>Manhattan</b> distance adds the two differences, like walking around blocks of houses. The <b>maximum</b> distance only counts the larger one. In the formulas $\\Delta_1$ and $\\Delta_2$ are the differences in width and height, and $|\\cdot|$ is the size without the sign. The points at equal distance form a circle, a diamond or a square. For the original star and $k = 5$ the choice even changes the answer.",
      texLabel: "Formula", tex: ["\\begin{aligned} d_2 &= \\sqrt{\\Delta_1^2 + \\Delta_2^2} \\\\ d_1 &= |\\Delta_1| + |\\Delta_2| \\\\ d_\\infty &= \\max(|\\Delta_1|, |\\Delta_2|) \\end{aligned}"], ctl: { label: "distance", vals: [[2, "Euclidean"], [1, "Manhattan"], [Infinity, "maximum"]], def: 1 }, show: function (p) { return { view: "fruit", k: 5, p: p, lines: 1, drag: 1 }; }, read: function (p) { return "k = 5: " + votesText(5, p) + "." + lastPlace(5, p); } });
    S.push({ phase: "k", title: "k = 1: every piece rules a territory", text: "Ask the question at every place and colour it with the answer. With $k = 1$ each piece owns all places that are closer to it than to any other piece. The round lemon drives a wedge into the land of the apples.", show: { view: "fruit", map: 1, num: 1, drag: 1 } });
    S.push({ phase: "k", title: "Why the borders are straight", text: "On the border between two pieces $\\mathbf a$ and $\\mathbf b$ both are equally far. Write that down and the squares $x_1^2 + x_2^2$ cancel. What is left is the equation of a straight line: the perpendicular bisector (purple). The whole border is patched together from such pieces.",
      ctl: { label: "pieces", vals: [[[0, 5], "1 and 6"], [[0, 7], "1 and 8"], [[1, 5], "2 and 6"]], def: null }, show: function (b) { return { view: "fruit", map: 1, num: 1, bis: b, noq: 1 }; },
      texf: function (b) { var A = FRUIT[b[0]], B = FRUIT[b[1]], c1 = 2 * (B[0] - A[0]), c2 = 2 * (B[1] - A[1]), r = B[0] * B[0] + B[1] * B[1] - A[0] * A[0] - A[1] * A[1]; return ["\\begin{aligned} \\lVert \\mathbf x - \\mathbf a \\rVert^2 &= \\lVert \\mathbf x - \\mathbf b \\rVert^2 \\\\ 2(\\mathbf b - \\mathbf a)^\\top \\mathbf x &= \\lVert \\mathbf b \\rVert^2 - \\lVert \\mathbf a \\rVert^2 \\\\ " + (c1 ? c1 + "\\,x_1" : "") + (c2 < 0 ? " - " + -c2 : c2 ? (c1 ? " + " : "") + c2 : "") + (c2 ? "\\,x_2" : "") + " &= " + r + " \\end{aligned}"]; } });
    S.push({ phase: "k", title: "A larger k smooths the border", text: "With $k = 3$ the wedge of the round lemon disappears, because its neighbours outvote it. A larger $k$ means more votes and a calmer border. But look at $k = 9$: now almost everybody votes everywhere, and only the piece that is left out decides.", ctl: { label: "k", vals: KS, def: 3 }, show: function (k) { return { view: "fruit", map: k, drag: 1 }; }, read: function (k) { return "k = " + k + " at the star: " + votesText(k, 2) + "." + lastPlace(k, 2); } });
    S.push({ phase: "k", title: "Leave one out", text: "Which $k$ is best? Judging the stored pieces with themselves is unfair: with $k = 1$ each finds itself. So take one piece out, let the other nine judge it, put it back, and go on. This is <b>leave-one-out</b>. With $k = 9$ everything goes wrong: the nine others always contain five pieces of the other class. Ten pieces are far too few to choose $k$ well, but the method works for any number.",
      ctl: { label: "k", vals: KS, def: 3, again: "▶ Test all ten" }, show: function (k) { return { view: "fruit", loo: k, k: k, side: "looBars", anim: 5000 }; }, read: function (k) { return "k = " + k + ": " + loo(FRUIT, k, 2).filter(Boolean).length + " of 10 right"; } });
    S.push({ phase: "k", title: "The choice of k: a U-shaped curve", text: "A larger problem with noise: 120 points, and the chance of red rises across the dashed line. The errors on the stored points (orange) are zero for $k = 1$. The errors on 2,000 new points (blue) are lowest in the middle: a small $k$ copies the noise, a large $k$ blurs the wave. This is the U shape of 03-04.",
      ctl: { label: "k", vals: [1, 5, bk, 45, 99].map(function (k) { return [k, String(k)]; }), def: 1 }, show: function (k) { return { view: "wave", k: k, side: "errors" }; }, read: function (k) { return "k = " + k + ": stored points " + pc(best.tr[k - 1], 2) + " wrong, new points <b>" + pc(best.te[k - 1], 2) + "</b> wrong. The best possible rule: " + pc(best.best, 2) + "."; } });
    S.push({ phase: "k", title: "How good can one neighbour be?", text: "Suppose there are so many examples that the neighbour lies practically at the same place. There the true chance of class 1 is $\\eta$. The best rule always names the likelier class and is wrong with probability $\\min(\\eta, 1 - \\eta)$. One neighbour is wrong when its class and the true class differ. That is never more than <b>twice</b> the best possible error.",
      texLabel: "Formula", tex: ["\\begin{aligned} P(\\text{wrong}) &= \\eta(1 - \\eta) + (1 - \\eta)\\eta \\\\ &= 2\\eta(1 - \\eta) \\le 2\\min(\\eta, 1 - \\eta) \\end{aligned}"], ctl: { label: "compare with k", vals: [[1, "1"], [3, "3"], [9, "9"], [25, "25"]], def: 3 }, show: function (k) { return { view: "limit", k: k }; }, read: function (k) { return "At η = 0.2 the best rule errs in 20%, one neighbour in " + pc(limitError(1, 0.2)) + (k > 1 ? ", " + k + " neighbours in <b>" + pc(limitError(k, 0.2), 2) + "</b>" : "") + "."; } });
    S.push({ phase: "u", title: "Centimetres or millimetres?", text: "Someone writes down the heights in millimetres and the widths in centimetres. Nothing about the fruit has changed, but a difference of 1 cm in height now counts as 10. The distance now looks almost only at the height: near the star the border becomes horizontal, and for the original star the vote of three changes.",
      ctl: { label: "heights in", vals: [["cm", "cm"], ["mm", "mm"]], def: "mm" }, show: function (u) { return { view: "fruit", map: 3, scale: u, k: 3, lines: 1, side: "parts", drag: 1 }; }, read: function (u) { return "k = 3: " + votesText(3, 2, SCALES[u]) + "." + lastPlace(3, 2, SCALES[u]); } });
    S.push({ phase: "u", title: "Standardise first", text: "The cure is known from 03-02: subtract the mean of each feature and divide by its standard deviation. Then “one step” means the same in every direction, whatever the unit was. Mean and standard deviation come from the stored pieces only. The formula takes centimetres. With millimetres, the mean and the standard deviation grow ten times as well, and $z_2$ stays the same.",
      tex: ["\\begin{aligned} z_1 &\\approx \\frac{x_1 - " + f(MS[0][0], 2) + "}{" + f(MS[0][1]) + "} \\\\ z_2 &\\approx \\frac{x_2 - " + f(MS[1][0], 2) + "}{" + f(MS[1][1]) + "} \\end{aligned}"], ctl: { label: "features", vals: [["mm", "raw (mm)"], ["std", "standardised"]], def: "std" }, show: function (u) { return { view: "fruit", map: 3, scale: u, k: 3, lines: 1, side: "parts", drag: 1 }; }, read: function (u) { return "k = 3: " + votesText(3, 2, SCALES[u]) + "." + lastPlace(3, 2, SCALES[u]); } });
    S.push({ phase: "u", title: "Closer neighbours may count more", text: "In a plain vote the fifth neighbour counts as much as the first. With <b>weights</b> $1/d$ a neighbour at half the distance gets twice the say. Two classes with the same number of votes can now usually be told apart: the closer group wins.",
      texLabel: "Formula", tex: ["\\text{score}(c) = \\sum_{i \\in N_k,\\ y_i = c} \\frac{1}{d(\\mathbf x, \\mathbf x_i)}"], ctl: { label: "k", vals: [[3, "3"], [4, "4"], [5, "5"], [9, "9"]], def: 4 }, show: function (k) { return { view: "fruit", k: k, lines: 1, side: "votes", w: 1, drag: 1 }; }, read: function (k) { return "Plain vote: " + votesText(k, 2) + ". " + weighted(k) + "." + lastPlace(k, 2); } });
    S.push({ phase: "u", title: "Numbers instead of classes", text: "The same idea predicts numbers: take the <b>mean</b> of the $k$ nearest values. The curve is a staircase, because the mean changes only when a neighbour is exchanged. With $k = 1$ it jumps through every point, with $k = 25$ it flattens hills and valleys.",
      texLabel: "Formula", tex: ["\\hat y(x) = \\frac{1}{k} \\sum_{i \\in N_k(x)} y_i"], ctl: { label: "k", vals: [[1, "1"], [5, "5"], [11, "11"], [25, "25"], [41, "41"]], def: 5, again: "▶ Draw the curve" }, show: function (k) { return { view: "curve", k: k, anim: 2200 }; }, read: function (k) { var s = 0; for (var i = 0; i <= 1000; i++) { var x = i / 100; s += Math.pow(knnMean(CURVE, x, k) - curveF(x), 2) / 1001; } return "k = " + k + ": mean squared distance to the true curve <b>" + s.toFixed(3) + "</b>"; } });
    S.push({ phase: "h", title: "In many dimensions nobody is near", text: "Points are spread evenly in a cube with side 1. How large must a small box be to catch 10% of them? In one dimension its edge is 0.1. In $m$ dimensions a box with the edge $\\ell$ has the volume $\\ell^m$, so the edge must be $\\ell = r^{1/m}$. In ten dimensions the box already spans 79% of every axis. That is no neighbourhood any more.",
      ctl: { label: "m", vals: [1, 2, 3, 10, 50, 100].map(function (d) { return [d, String(d)]; }), def: 10 }, show: function (d) { return { view: "edge", d: d }; }, texf: function (d) { return ["\\ell = 0.1^{1/" + d + "} " + (d > 1 ? "\\approx " : "= ") + f(Math.pow(0.1, 1 / d))]; } });
    S.push({ phase: "h", title: "All distances become alike", text: "500 random points in a cube with $m$ dimensions and one random question. In two dimensions the nearest is much closer than the farthest. In 1,000 dimensions all distances crowd around $\\sqrt{m/6}$, so “nearest” means very little. This is the <b>curse of dimensionality</b>.",
      ctl: { label: "m", vals: [2, 10, 100, 1000].map(function (d) { return [d, String(d)]; }), def: 2 }, show: function (d) { return { view: "cube", d: d, anim: 700 }; }, texf: function (d) { return ["\\sqrt{m/6} = \\sqrt{" + d + "/6} \\approx " + f(Math.sqrt(d / 6), 2)]; }, read: function (d) { var D = cubeDistances(d, 5), a = Math.min.apply(null, D), b = Math.max.apply(null, D); return "The farthest is <b>" + f(b / a, 2) + " times</b> as far as the nearest."; } });
    S.push({ phase: "h", title: "Searching faster", text: "A plain search compares the question with all 200 points. A <b>k-d tree</b> cuts the plane at the median, left and right, then top and bottom, and so on. The search starts in the box of the star. A box that is farther away than the third-best point so far is skipped with everything inside. In few dimensions this saves most of the work. In many dimensions hardly any box can be skipped.",
      ctl: { again: "▶ Another question" }, show: function () { return { view: "tree", anim: 1500 }; }, read: function () { var R = kdSearch(CLOUD, KD, kq, 3); return "Compared with <b>" + R.seen.length + "</b> of 200 points."; } });
    S.push({ phase: "h", title: "Handwritten digits: just compare", text: "Each image has $14 \\times 14 = 196$ pixels, so it is one point in 196 dimensions. The distance adds up the squared differences of all pixels and takes the root. A grey level goes from 0 (paper) to 1 (ink). The five most similar of 4,000 stored digits vote. In spite of the many dimensions this works well: real digits fill only a tiny, curved part of the space, and there neighbours are truly similar.",
      ctl: { label: "test image", vals: [[0, "7"], [1, "2"], [2, "1"], [3, "0"], [4, "4"], [61, "8"]], def: 0, again: "▶ Search again" }, show: function (v) { return { view: "digits", v: v, anim: 1800 }; }, read: digitText });
    S.push({ phase: "h", title: "Where comparing fails", text: "Two images can look alike to a ruler and still show different digits, and the same digit shifted by two pixels is suddenly far away. Pixel distance knows nothing about shape. Here are test images that the five neighbours get wrong.",
      ctl: { label: "mistake", vals: [["bad0", "1st"], ["bad1", "2nd"], ["bad2", "3rd"], ["bad3", "4th"]], def: "bad0" }, show: function (v) { return { view: "digits", v: v }; }, read: digitText });
    S.push({ phase: "h", title: "A second signal: how far away?", text: "Show it a cross or a house. The five nearest still vote, so some digit wins. But the method also tells you <b>how far away</b> they are. For 95% of the 1,000 real test digits the nearest stored image is at most about 2.81 away. The cross and the face are farther away than that: a warning. The house is not. It passes for a 0, so the signal helps, but it is no guarantee.",
      ctl: { label: "input", vals: [["x", "a cross"], ["house", "a house"], ["smile", "a face"], [0, "a real 7"]], def: "x" }, show: function (v) { return { view: "digits", v: v }; }, read: digitText });
    S[7].ctl.def = S[7].ctl.vals[0][0];
    return S;
  }

  /* ---------- running a step ---------- */
  function sync() { if (cur.texf) { cur.tex = cur.texf(pick); } }
  function apply() {
    show = typeof cur.show === "function" ? cur.show(pick) : cur.show; var c = cur.ctl, h = "";
    if (c && c.vals) h += "<span>" + c.label + ":</span>" + c.vals.map(function (v, k) { return '<button type="button" data-k="' + k + '"' + (String(v[0]) === String(pick) ? ' class="on"' : "") + ">" + v[1] + "</button>"; }).join("");
    if (c && c.again) h += '<button type="button" data-k="again">' + c.again + "</button>"; if (show.drag && (q[0] !== Q0[0] || q[1] !== Q0[1])) h += '<button type="button" data-k="home">Star back to (7, 8)</button>';
    $("#kn-ctl").innerHTML = h; $("#kn-out").innerHTML = cur.read ? cur.read(pick) : "";
    clearTimeout(tm); if (!show.anim || quiet) { rev = 1; draw(); return; } var t0 = Date.now(); (function tick() { rev = Math.min(1, (Date.now() - t0) / show.anim); draw(); if (rev < 1) tm = setTimeout(tick, 40); })();
  }
  var quiet = false, stepper = null;
  function texCard() { if (!cur.texf) return; var card = $("#kn-card"); card.querySelectorAll(".st-tex, .st-lbl").forEach(function (e) { e.remove(); }); var a = card.querySelector(".st-sym, .st-html, .st-after"), l = document.createElement("div"); l.className = "st-lbl"; l.textContent = "Formula, with the numbers filled in"; card.insertBefore(l, a); cur.texf(pick).forEach(function (t) { card.insertBefore(U.tex(t), a); }); U.fitTex(card); }
  $("#kn-ctl").addEventListener("click", function (ev) { var b = ev.target.closest("button"), k; if (!b) return; stepper.stop(); k = b.getAttribute("data-k"); if (k === "home") { q = Q0.slice(); stepper.refresh(); return; } if (k === "again") { if (show.view === "tree") kq = [0.3 + 9.4 * kqr(), 0.3 + 9.4 * kqr()]; } else pick = cur.ctl.vals[+k][0]; texCard(); apply(); });
  var dragging = false;
  function pt(ev) { var r = svg.getBoundingClientRect(); return [2 + ((ev.clientX - r.left) / r.width * 440 - 34) / 36, 4 + (336 - (ev.clientY - r.top) / r.height * 376) / 36]; }
  function dragTo(p) { q = [Math.max(2.2, Math.min(12.8, Math.round(10 * p[0]) / 10)), Math.max(4.2, Math.min(12.8, Math.round(10 * p[1]) / 10))]; quiet = true; stepper.refresh(); quiet = false; }
  svg.addEventListener("pointerdown", function (ev) { if (!show.drag) return; ev.preventDefault(); stepper.stop(); dragging = true; try { svg.setPointerCapture(ev.pointerId); } catch (e) { /* synthetic event */ } dragTo(pt(ev)); });
  svg.addEventListener("pointermove", function (ev) { if (dragging) dragTo(pt(ev)); });
  ["pointerup", "pointercancel"].forEach(function (n) { svg.addEventListener(n, function () { dragging = false; }); });

  /* ---------- the digits ---------- */
  var DIG = null, digErr = false, bad = null;
  function paint(x, V, i, px, py, s) { for (var j = 0; j < ND; j++) { var g = Math.round(255 - 235 * Math.min(1, V[i * ND + j] / 15)); x.fillStyle = "rgb(" + g + "," + g + "," + g + ")"; x.fillRect(px + (j % 14) * s, py + Math.floor(j / 14) * s, s + 0.4, s + 0.4); } x.strokeStyle = "#cbd2d9"; x.lineWidth = 1; x.strokeRect(px - 0.5, py - 0.5, 14 * s + 1, 14 * s + 1); }
  var SHAPES = { x: [[[50, 50], [170, 170]], [[170, 50], [50, 170]]], house: [[[50, 180], [50, 100], [112, 45], [174, 100], [174, 180], [50, 180]]], smile: [[[80, 70], [80, 90]], [[145, 70], [145, 90]], [[60, 130], [85, 160], [112, 168], [140, 160], [165, 130]]] };
  function rasterize(lines) { var c = document.createElement("canvas"); c.width = c.height = 224; var x = c.getContext("2d"); x.fillStyle = "#000"; x.fillRect(0, 0, 224, 224); x.strokeStyle = "#fff"; x.lineWidth = 18; x.lineCap = x.lineJoin = "round"; lines.forEach(function (l) { x.beginPath(); l.forEach(function (p, i) { if (i) x.lineTo(p[0], p[1]); else x.moveTo(p[0], p[1]); }); x.stroke(); }); return fromRGBA(x.getImageData(0, 0, 224, 224).data); }
  function fromRGBA(d) { var p = new Float64Array(224 * 224); for (var i = 0; i < p.length; i++) p[i] = d[4 * i] / 255; return prep(p, 224); }
  var seen = {};
  function lookUp(v) {
    if (seen[v]) return seen[v]; var x, y = -1, i = v;
    if (/^bad/.test(v)) { if (!bad) { bad = []; for (var t = 0; t < 1000 && bad.length < 4; t++) if (top(digitVotes(nearestDigits(DIG.X, 4000, DIG.Xt, t, 5), 5, DIG.y)) !== DIG.yt[t]) bad.push(t); } i = bad[+v.slice(3)]; }
    if (SHAPES[v]) x = rasterize(SHAPES[v]); else { x = DIG.Xt.slice(i * ND, (i + 1) * ND); y = DIG.yt[i]; }
    return seen[v] = { x: x, y: y, L: nearestDigits(DIG.X, 4000, x, 0, 5) };
  }
  function digitText(v) { if (!DIG) return ""; var w = lookUp(v), n = digitVotes(w.L, 5, DIG.y), t = top(n); return "Answer <b>" + t + "</b> with " + n[t] + " of 5 votes" + (w.y >= 0 ? (w.y === t ? " (right)" : " (wrong, it is a " + w.y + ")") : "") + ". Nearest distance " + (Math.sqrt(w.L[0][0]) / 15).toFixed(2) + "."; }
  function loadDigits() {
    var im = new Image(); im.onerror = function () { digErr = true; $("#kn-dstat").textContent = "The images could not be loaded."; };
    im.onload = function () {
      var c = document.createElement("canvas"); c.width = im.width; c.height = im.height; var x = c.getContext("2d", { willReadFrequently: true }); x.drawImage(im, 0, 0); var p = x.getImageData(0, 0, c.width, c.height).data, y = window.SOFTMAX_DIGIT_LABELS, N = y.length, X = new Float64Array(N * ND);
      for (var i = 0; i < N; i++) for (var j = 0; j < ND; j++) X[i * ND + j] = Math.round(p[4 * ((Math.floor(i / 100) * 14 + Math.floor(j / 14)) * im.width + (i % 100) * 14 + j % 14)] / 17);
      var Y = y.split("").map(Number); DIG = { X: X.slice(0, 4000 * ND), y: Y.slice(0, 4000), Xt: X.slice(4000 * ND), yt: Y.slice(4000) }; forget(); if (show.view === "digits") apply();
    };
    im.src = "softmax-digits.png";
  }
  // the lab: every test image keeps the list of its 25 nearest stored images, so storing more only adds comparisons
  var MEM = null, ltm = null, KS5 = [1, 3, 5, 9, 25];
  function forget() { clearTimeout(ltm); MEM = { n: 0, L: DIG.yt.map(function () { return []; }), hist: [] }; drawLab(); }
  function store(n) { for (var t = 0; t < 1000; t++) for (var i = MEM.n; i < n; i++) insert(MEM.L[t], sqd(DIG.X, i, DIG.Xt, t), i, KMAX); MEM.n = n; var h = { n: n }; KS5.forEach(function (k) { var ok = 0; for (var t = 0; t < 1000; t++) if (top(digitVotes(MEM.L[t], k, DIG.y)) === DIG.yt[t]) ok++; h[k] = ok / 1000; }); MEM.hist.push(h); }
  function storeTo(goal) { clearTimeout(ltm); if (!DIG) return; if (goal < MEM.n) forget(); (function tick() { if (MEM.n < goal) { store(Math.min(goal, MEM.n + (MEM.n < 100 ? 10 : MEM.n < 1000 ? 50 : 200))); drawLab(); ltm = setTimeout(tick, 30); } })(); }
  function dk() { return +$("#kn-dk").value; }
  function drawLab() {
    if (!DIG) return; var s = $("#kn-dcurve"), H = MEM.hist, h = H[H.length - 1], k = dk(); wipe(s); $("#kn-dn").value = String(MEM.n); if ($("#kn-dn").selectedIndex < 0) $("#kn-dn").value = "";
    $("#kn-dstat").innerHTML = MEM.n ? "Stored: <b>" + MEM.n.toLocaleString("en-US") + "</b> images. With k = " + k + " it reads <b>" + pc(h[k]) + "</b> of 1,000 test images correctly.<br>One question costs " + (MEM.n * ND).toLocaleString("en-US") + " multiplications." : "Nothing stored yet, so there is nobody to ask. Press <b>▶ Store the images and test</b>.";
    var a = box(s, 40, 20, 278, 118, 1, Math.log10(4000), 0, 1, [10, 100, 1000, 4000].map(function (n) { return [Math.log10(n), n]; }), [0, 0.5, 1].map(function (v) { return [v, pc(v)]; }), "stored images", "right answers on 1,000 test images");
    KS5.forEach(function (j) { if (H.length) el("path", { d: pathOf(H.map(function (r) { return [a.X(Math.log10(r.n)), a.Y(r[j])]; })), fill: "none", stroke: j === k ? BLUE : "#cbd5e1", "stroke-width": j === k ? 2.6 : 1.4 }, s); }); if (h) el("circle", { cx: a.X(Math.log10(h.n)), cy: a.Y(h[k]), r: 4, fill: BLUE, stroke: "#fff" }, s); drawAnswer();
  }
  var pad = $("#kn-draw"), pctx = pad.getContext("2d", { willReadFrequently: true }), padX = null, padY = -1, pen = null;
  function drawAnswer() {
    var o = $("#kn-dout"), c = $("#kn-near"), x = c.getContext("2d"); c.style.display = padX && MEM && MEM.n ? "" : "none";
    if (!padX) { o.textContent = "Draw one large digit with the mouse or a finger."; return; } if (!MEM || !MEM.n) { o.innerHTML = "Nothing stored yet. Press <b>▶ Store the images and test</b>."; return; }
    var k = dk(), L = nearestDigits(DIG.X, MEM.n, padX, 0, Math.max(9, k)), v = digitVotes(L, k, DIG.y), t = top(v), m = Math.min(k, MEM.n);
    o.innerHTML = "The answer is <b>" + t + "</b> with " + v[t] + " of " + m + " vote" + (m === 1 ? "" : "s") + (padY >= 0 ? (padY === t ? " (right)" : " (wrong: it is a " + padY + ")") : "") + ". Nearest distance " + (Math.sqrt(L[0][0]) / 15).toFixed(2) + ".";
    x.setTransform(2, 0, 0, 2, 0, 0); x.fillStyle = "#fff"; x.fillRect(0, 0, 340, 150); x.fillStyle = INK; x.font = "12px system-ui, sans-serif"; x.textAlign = "left"; x.fillText("your image", 2, 12); x.fillText("most similar stored images (green: they vote)", 78, 12); paint(x, padX, 0, 2, 20, 4.4);
    L.slice(0, 9).forEach(function (l, i) { var px = 80 + (i % 5) * 52, py = 20 + Math.floor(i / 5) * 66; paint(x, DIG.X, l[1], px, py, 3); if (i < k) { x.strokeStyle = GREEN; x.lineWidth = 2; x.strokeRect(px - 1.5, py - 1.5, 45, 45); } x.fillStyle = INK; x.textAlign = "center"; x.fillText(DIG.y[l[1]] + " (" + (Math.sqrt(l[0]) / 15).toFixed(2) + ")", px + 21, py + 57); });
  }
  function clearPad() { pctx.fillStyle = "#000"; pctx.fillRect(0, 0, 224, 224); padX = null; padY = -1; drawAnswer(); }
  function showTest(i) { padY = DIG.yt[i]; padX = DIG.Xt.slice(i * ND, (i + 1) * ND); for (var j = 0; j < ND; j++) { var g = Math.round(17 * padX[j]); pctx.fillStyle = "rgb(" + g + "," + g + "," + g + ")"; pctx.fillRect((j % 14) * 16, Math.floor(j / 14) * 16, 16, 16); } drawAnswer(); }
  function padPt(ev) { var r = pad.getBoundingClientRect(); return [(ev.clientX - r.left) / r.width * 224, (ev.clientY - r.top) / r.height * 224]; }
  function ink(p) { pctx.strokeStyle = "#fff"; pctx.lineWidth = 18; pctx.lineCap = pctx.lineJoin = "round"; pctx.beginPath(); pctx.moveTo(pen[0], pen[1]); pctx.lineTo(p[0], p[1] + 0.01); pctx.stroke(); pen = p; padX = fromRGBA(pctx.getImageData(0, 0, 224, 224).data); if (DIG) drawAnswer(); }
  pad.addEventListener("pointerdown", function (ev) { ev.preventDefault(); if (padY >= 0) clearPad(); try { pad.setPointerCapture(ev.pointerId); } catch (e) { /* synthetic event */ } pen = padPt(ev); ink(pen); });
  pad.addEventListener("pointermove", function (ev) { if (pen) ink(padPt(ev)); });
  ["pointerup", "pointercancel"].forEach(function (n) { pad.addEventListener(n, function () { pen = null; }); });
  $("#kn-learn").addEventListener("click", function () { if (!DIG) return; forget(); storeTo(4000); }); $("#kn-forget").addEventListener("click", function () { if (DIG) forget(); });
  $("#kn-dk").addEventListener("change", drawLab); $("#kn-dn").addEventListener("change", function () { if (!DIG) return; var n = +this.value; if (n === 0) forget(); else storeTo(n); }); $("#kn-clear").addEventListener("click", clearPad);
  $("#kn-rand").addEventListener("click", function () { if (DIG) showTest(Math.floor(Math.random() * 1000)); });
  $("#kn-wrong").addEventListener("click", function () { if (!DIG) return; if (!MEM.n) { $("#kn-dout").textContent = "Store some images first."; return; } for (var s = Math.floor(Math.random() * 1000), i = 0; i < 1000; i++) { var t = (s + i) % 1000; if (top(digitVotes(MEM.L[t], dk(), DIG.y)) !== DIG.yt[t]) { showTest(t); return; } } });

  stepper = Stepper({
    bar: $("#kn-bar"), card: $("#kn-card"), phases: [{ key: "d", label: "1 · Distance and vote" }, { key: "k", label: "2 · Choosing k" }, { key: "u", label: "3 · Units, weights, numbers" }, { key: "h", label: "4 · Many dimensions" }], getSteps: getSteps, playMs: 7000,
    onStep: function (i, s) { var same = i === idx && cur; if (!same) pick = s.ctl && s.ctl.vals ? s.ctl.def : null; idx = i; cur = s; texCard(); apply(); },
  });
  window.KnnApi = { steps: getSteps, stepper: function () { return stepper; }, setQ: function (p) { q = p; stepper.refresh(); }, lab: function () { return { MEM: MEM, DIG: DIG }; }, storeTo: storeTo };

  /* ---------- "Your own points": the studio's click-to-add frame ---------- */
  var CLS = [{ name: "Red", color: "#d8574a", light: [248, 201, 196] }, { name: "Blue", color: "#3a7fc1", light: [196, 219, 242] }, { name: "Amber", color: "#e5a228", light: [249, 228, 180] }], SM = window.StudioModels;
  function looAcc(X, y, k, metric) { if (X.length < 2) return null; var ok = 0; for (var i = 0; i < X.length; i++) { var m = new SM.KNN(), A = X.slice(), b = y.slice(); A.splice(i, 1); b.splice(i, 1); m.train(A, b, 3, { k: k, metric: metric }); if (SM.argmax(m.predict(X[i])) === y[i]) ok++; } return ok / X.length; }
  StudioFrame({
    root: $("#kn-frame"), classes: CLS, presets: ["blobs3", "noisy3", "moons", "xor", "outlier", "empty"], query: [0.6, 0.4], hint: "Tap or click to add a point. Drag the ★ to move the query point.",
    controls: [{ id: "k", label: "k", type: "range", min: 1, max: 25, step: 1, value: 3, fmt: function (v) { return v.toFixed(0); } }, { id: "metric", label: "Distance", type: "select", value: "l2", options: [["l2", "Euclidean (L2)"], ["l1", "Manhattan (L1)"]] }, { id: "lines", label: "Neighbours", type: "check", value: true }],
    makeModel: function () { return new SM.KNN(); },
    overlay: function (ctx, model, st, h) {
      if (!st.query) return; var z = h.toPx(st.query);
      if (st.X.length && st.params.lines) {
        var nb = model.neighbours(st.query), far = st.X[nb[nb.length - 1]], r; ctx.strokeStyle = "rgba(0,0,0,0.7)"; ctx.lineWidth = 1.5; nb.forEach(function (i) { var p = h.toPx(st.X[i]); ctx.beginPath(); ctx.moveTo(z[0], z[1]); ctx.lineTo(p[0], p[1]); ctx.stroke(); }); ctx.beginPath();
        if (st.params.metric === "l1") { r = (Math.abs(far[0] - st.query[0]) + Math.abs(far[1] - st.query[1])) / 10 * h.SIZE; ctx.moveTo(z[0], z[1] - r); ctx.lineTo(z[0] + r, z[1]); ctx.lineTo(z[0], z[1] + r); ctx.lineTo(z[0] - r, z[1]); ctx.closePath(); } else { r = Math.hypot(far[0] - st.query[0], far[1] - st.query[1]) / 10 * h.SIZE; ctx.arc(z[0], z[1], r, 0, 2 * Math.PI); }
        ctx.setLineDash([5, 4]); ctx.strokeStyle = "rgba(0,0,0,0.5)"; ctx.stroke(); ctx.setLineDash([]);
      }
      ctx.font = "26px sans-serif"; ctx.textAlign = "center"; ctx.textBaseline = "middle"; ctx.lineWidth = 3; ctx.strokeStyle = "#fff"; ctx.strokeText("★", z[0], z[1]); ctx.fillStyle = "#111"; ctx.fillText("★", z[0], z[1]); ctx.textAlign = "start"; ctx.textBaseline = "alphabetic";
    },
    stats: function (model, st) {
      if (!st.X.length) return "Add some points to start."; var k = Math.min(Math.round(st.params.k), st.X.length), v = model.predict(st.query).map(function (a) { return Math.round(a * k); }), win = SM.argmax(v), l = looAcc(st.X, st.y, Math.round(st.params.k), st.params.metric);
      return "★ at (" + st.query[0].toFixed(2) + ", " + st.query[1].toFixed(2) + ") → <b>" + CLS[win].name + "</b><br>Votes of the " + k + " nearest: " + CLS.map(function (c, i) { return c.name + " " + v[i]; }).join(", ") + "<br>Points: " + st.X.length + " · leave-one-out accuracy: <b>" + (l == null ? "–" : (100 * l).toFixed(1) + "%") + "</b>";
    },
  });
  clearPad(); loadDigits();
}
