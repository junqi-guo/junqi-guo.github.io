/* Dropout, step by step. Part 1 (exact): one layer of four hidden units feeding one output, so every one of the 2^4 dropout
 * masks can be listed: inverted scaling, the expected value (exactly the full network's), the variance, what goes wrong without
 * the rescaling, and the ensemble view. Part 2 (training): a 2-32-32-1 ReLU network trained with Adam on 40 noisy points, with
 * and without dropout: decision boundaries, loss curves, training versus evaluation mode, and knocking out single units.
 * Self-written for the Hands-on AI & STEM Teaching Studio. Licence: MIT.
 * demo-builds/check_dropout.py checks the enumerations and every training run (step by step) against NumPy, and the
 * dropout layer against PyTorch's nn.Dropout statistics.
 * URL hash: #step=N, #p=0.5, #h=32, #steps=1000, #data=1 (for "Train it yourself").
 */
function DropoutDemo() {
  "use strict";
  var U = window.StepperUtil;
  var app = document.getElementById("app");

  /* ---------- data ---------- */
  var HV = [1.2, 0.5, 2.0, 0.8], WV = [0.5, -1.0, 0.25, 1.5], BV = 0.1;   // the hand example: activations, weights, bias
  var hash = U.readHash();

  /* ---------- the maths ---------- */
  function lcg(seed) { var s = seed >>> 0; return function () { s = (s * 1664525 + 1013904223) >>> 0; return s / 4294967296; }; }
  function sigmoid(z) { return 1 / (1 + Math.exp(-z)); }
  function zOf(mask, p) {               // output pre-activation for a keep-mask (1 = keep), inverted scaling 1/(1-p)
    var s = BV; for (var j = 0; j < 4; j++) if (mask[j]) s += WV[j] * HV[j] / (1 - p); return s;
  }
  var ZFULL = BV + HV.reduce(function (s, h, j) { return s + WV[j] * h; }, 0);
  function enumerate(p, scaled) {       // all 16 masks with probabilities and outputs
    var out = [];
    for (var k = 0; k < 16; k++) {
      var m = [0, 1, 2, 3].map(function (j) { return (k >> (3 - j)) & 1; }), pr = 1, z = BV;
      m.forEach(function (v, j) { pr *= v ? 1 - p : p; if (v) z += WV[j] * HV[j] / (scaled ? 1 - p : 1); });
      out.push({ m: m, pr: pr, z: z });
    }
    var mean = out.reduce(function (s, o) { return s + o.pr * o.z; }, 0), v = out.reduce(function (s, o) { return s + o.pr * (o.z - mean) * (o.z - mean); }, 0);
    var pmean = out.reduce(function (s, o) { return s + o.pr * sigmoid(o.z); }, 0);
    return { rows: out, mean: mean, v: v, pmean: pmean, formula: p / (1 - p) * HV.reduce(function (s, h, j) { return s + WV[j] * WV[j] * h * h; }, 0) };
  }
  function runningMean(h, p, n, seed) { var r = lcg(seed), s = 0, out = []; for (var i = 1; i <= n; i++) { s += r() >= p ? h / (1 - p) : 0; out.push(s / i); } return out; }

  // ---- training part: data, network, Adam ----
  function makeData(n, seed) {
    var r = lcg(seed), X = [], Y = [];
    for (var i = 0; i < n; i++) {
      var x1 = 2 * r() - 1, x2 = 2 * r() - 1, pr = 1 / (1 + Math.exp(-6 * (x2 - 0.6 * Math.sin(2.5 * x1))));
      X.push([x1, x2]); Y.push(r() < pr ? 1 : 0);
    }
    return { X: X, Y: Y };
  }
  function initNet(H, seed) {
    var r = lcg(seed), P = [];
    [[2, H], [H, H], [H, 1]].forEach(function (d) {
      var lim = Math.sqrt(6 / d[0]), W = [];
      for (var i = 0; i < d[0]; i++) { W.push([]); for (var j = 0; j < d[1]; j++) W[i].push((2 * r() - 1) * lim); }
      P.push(W, new Array(d[1]).fill(0));
    });
    return P;
  }
  function layer(Xin, W, b) {           // Xin: n x a, W: a x c
    var n = Xin.length, a = W.length, c = b.length, out = [];
    for (var i = 0; i < n; i++) { var row = b.slice(), x = Xin[i]; for (var k = 0; k < a; k++) { var xv = x[k]; if (xv === 0) continue; var wk = W[k]; for (var j = 0; j < c; j++) row[j] += xv * wk[j]; } out.push(row); }
    return out;
  }
  function relu(Z) { return Z.map(function (r) { return r.map(function (v) { return v > 0 ? v : 0; }); }); }
  function maskOf(n, H, p, r) { var M = []; for (var i = 0; i < n; i++) { var row = []; for (var j = 0; j < H; j++) row.push(r() >= p ? 1 / (1 - p) : 0); M.push(row); } return M; }
  function mul(A, M) { return A.map(function (r, i) { return r.map(function (v, j) { return v * M[i][j]; }); }); }
  function forward(P, X, p, r, kill) {  // kill: {layer: 1|2, unit: j} removes one unit (evaluation only)
    var z1 = layer(X, P[0], P[1]), h1 = relu(z1), m1 = null, m2 = null;
    if (kill && kill.layer === 1) h1 = h1.map(function (row) { row = row.slice(); row[kill.unit] = 0; return row; });
    var h1d = h1; if (p > 0 && r) { m1 = maskOf(X.length, h1[0].length, p, r); h1d = mul(h1, m1); }
    var z2 = layer(h1d, P[2], P[3]), h2 = relu(z2);
    if (kill && kill.layer === 2) h2 = h2.map(function (row) { row = row.slice(); row[kill.unit] = 0; return row; });
    var h2d = h2; if (p > 0 && r) { m2 = maskOf(X.length, h2[0].length, p, r); h2d = mul(h2, m2); }
    var z3 = layer(h2d, P[4], P[5]).map(function (row) { return row[0]; });
    return { z: z3, c: { z1: z1, h1: h1, m1: m1, h1d: h1d, z2: z2, h2: h2, m2: m2, h2d: h2d } };
  }
  function bce(z, Y) { var s = 0; for (var i = 0; i < z.length; i++) s += Math.max(z[i], 0) - z[i] * Y[i] + Math.log1p(Math.exp(-Math.abs(z[i]))); return s / z.length; }
  function acc(z, Y) { var s = 0; for (var i = 0; i < z.length; i++) s += ((z[i] > 0 ? 1 : 0) === Y[i]) ? 1 : 0; return s / z.length; }
  function matT(A, B) {                 // A^T B, A: n x a, B: n x c
    var a = A[0].length, c = B[0].length, out = []; for (var k = 0; k < a; k++) out.push(new Array(c).fill(0));
    for (var i = 0; i < A.length; i++) for (k = 0; k < a; k++) { var av = A[i][k]; if (av === 0) continue; var o = out[k], bi = B[i]; for (var j = 0; j < c; j++) o[j] += av * bi[j]; }
    return out;
  }
  function backT(D, W) {                // D W^T, D: n x c, W: a x c
    return D.map(function (d) { return W.map(function (wrow) { var s = 0; for (var j = 0; j < d.length; j++) s += d[j] * wrow[j]; return s; }); });
  }
  function colSum(D) { var s = new Array(D[0].length).fill(0); D.forEach(function (r) { r.forEach(function (v, j) { s[j] += v; }); }); return s; }
  function train(o) {                   // o: {H, p, steps, data, val, seed, lr, every}
    var P = initNet(o.H, o.seed), r = lcg(o.seed + 1000), lr = o.lr || 0.01, n = o.data.X.length, every = o.every || 20, hist = [];
    var Mo = P.map(zeroLike), Vo = P.map(zeroLike);
    function rec(t) { var zt = forward(P, o.data.X, 0).z, zv = forward(P, o.val.X, 0).z; hist.push({ t: t, tl: bce(zt, o.data.Y), vl: bce(zv, o.val.Y), ta: acc(zt, o.data.Y), va: acc(zv, o.val.Y) }); }
    rec(0);
    for (var t = 1; t <= o.steps; t++) {
      var F = forward(P, o.data.X, o.p, r), c = F.c;
      var dz3 = F.z.map(function (z, i) { return [(sigmoid(z) - o.data.Y[i]) / n]; });
      var gW3 = matT(c.h2d, dz3), gb3 = colSum(dz3);
      var dh2 = backT(dz3, P[4]); if (c.m2) dh2 = mul(dh2, c.m2);
      var dz2 = dh2.map(function (row, i) { return row.map(function (v, j) { return c.z2[i][j] > 0 ? v : 0; }); });
      var gW2 = matT(c.h1d, dz2), gb2 = colSum(dz2);
      var dh1 = backT(dz2, P[2]); if (c.m1) dh1 = mul(dh1, c.m1);
      var dz1 = dh1.map(function (row, i) { return row.map(function (v, j) { return c.z1[i][j] > 0 ? v : 0; }); });
      var gW1 = matT(o.data.X, dz1), gb1 = colSum(dz1);
      var G = [gW1, gb1, gW2, gb2, gW3, gb3], b1c = 1 - Math.pow(0.9, t), b2c = 1 - Math.pow(0.999, t);
      for (var k = 0; k < 6; k++) adam(P, Mo, Vo, G, k, lr, b1c, b2c);
      if (t % every === 0) rec(t);
    }
    return { P: P, hist: hist };
  }
  function zeroLike(q) { return Array.isArray(q[0]) ? q.map(function (r) { return r.map(function () { return 0; }); }) : q.map(function () { return 0; }); }
  function adam(P, M, V, G, k, lr, b1c, b2c) {
    function upd(p, m, v, g) { m = 0.9 * m + 0.1 * g; v = 0.999 * v + 0.001 * g * g; return [p - lr * (m / b1c) / (Math.sqrt(v / b2c) + 1e-8), m, v]; }
    if (Array.isArray(P[k][0])) { for (var i = 0; i < P[k].length; i++) for (var j = 0; j < P[k][i].length; j++) { var u = upd(P[k][i][j], M[k][i][j], V[k][i][j], G[k][i][j]); P[k][i][j] = u[0]; M[k][i][j] = u[1]; V[k][i][j] = u[2]; } }
    else for (var j2 = 0; j2 < P[k].length; j2++) { var u2 = upd(P[k][j2], M[k][j2], V[k][j2], G[k][j2]); P[k][j2] = u2[0]; M[k][j2] = u2[1]; V[k][j2] = u2[2]; }
  }
  function knockout(P, data) {          // increase of the training loss when one hidden unit is removed
    var base = bce(forward(P, data.X, 0).z, data.Y), res = { base: base, l1: [], l2: [] };
    for (var L = 1; L <= 2; L++) for (var j = 0; j < P[1].length; j++) res["l" + L].push(bce(forward(P, data.X, 0, null, { layer: L, unit: j }).z, data.Y) - base);
    return res;
  }
  var DATA = makeData(40, 1), VAL = makeData(400, 501);
  var RUNS = {};
  function run(p) { var k = "p" + p; return RUNS[k] || (RUNS[k] = train({ H: 32, p: p, steps: 1000, data: DATA, val: VAL, seed: 1 })); }

  /* ---------- formatting ---------- */
  function f(v, k) {
    if (!isFinite(v)) return "–";
    if (Math.abs(v) < 5e-13) return "0";
    var s = v.toFixed(k == null ? 4 : k);
    if (s.indexOf(".") >= 0) s = s.replace(/0+$/, "").replace(/\.$/, "");
    if (s === "-0") s = "0";
    return s;
  }
  function pct(v) { return f(100 * v, 2) + "%"; }
  function tbl(cols, rows) {
    return '<div class="st-wrap"><table class="st-tbl"><tr>' + cols.map(function (c) { return "<th>" + c + "</th>"; }).join("") + "</tr>" +
      rows.map(function (r) { return "<tr>" + r.map(function (c) { return "<td>" + c + "</td>"; }).join("") + "</tr>"; }).join("") + "</table></div>";
  }

  /* ---------- layout ---------- */
  var INK = "#1f2933", MUTED = "#7b8794", RED = "#b42318", BLUE = "#1d4ed8", GREEN = "#16a34a", AMBER = "#d97706", PURPLE = "#7c3aed", GREY = "#cbd2d9";
  app.innerHTML =
    '<div id="dp-bar"></div>' +
    '<div class="dp-main">' +
    '  <div class="dp-plotbox"><svg id="dp-top" viewBox="0 0 420 320" role="img" aria-label="The network with its dropout mask, or a decision boundary"></svg>' +
    '    <div class="st-legend" id="dp-legend"></div>' +
    '    <svg id="dp-bot" viewBox="0 0 420 240" class="dp-bot" role="img" aria-label="Second plot: running average, distribution over masks, loss curves or knock-out effects"></svg></div>' +
    '  <div class="dp-exp"><div id="dp-card"></div></div>' +
    '</div>' +
    '<div class="st-sec"><h2>Train it yourself</h2>' +
    '  <p>The same task: 40 noisy training points, 400 validation points, a ReLU network with two hidden layers, Adam with learning rate 0.01, full-batch. Choose the dropout rate and the network, then train. The boundary is the trained network in evaluation mode (no dropout).</p>' +
    '  <div class="s2d-row s2d-ctrl"><span class="s2d-label">Dropout p</span><input type="range" id="dp-p" min="0" max="80" step="5"><span class="s2d-val" id="dp-pv"></span></div>' +
    '  <div class="s2d-row"><span class="s2d-label">Hidden units</span><select id="dp-h"><option>8</option><option>16</option><option>32</option><option>64</option></select>' +
    '    <span class="s2d-label">Steps</span><select id="dp-steps"><option>250</option><option>500</option><option>1000</option><option>2000</option></select>' +
    '    <span class="s2d-label">Data</span><select id="dp-data"><option value="1">set 1</option><option value="2">set 2</option><option value="3">set 3</option><option value="4">set 4</option></select></div>' +
    '  <div class="s2d-row"><button type="button" id="dp-train">Train</button><span id="dp-busy" class="dp-busy"></span></div>' +
    '  <div class="s2d-stats" id="dp-stat">Press Train.</div></div>';
  var top = app.querySelector("#dp-top"), bot = app.querySelector("#dp-bot"), card = app.querySelector("#dp-card");
  var NS = "http://www.w3.org/2000/svg";
  function el(tag, at, parent) { var e = document.createElementNS(NS, tag); for (var k in at) e.setAttribute(k, at[k]); parent.appendChild(e); return e; }
  function txt(x, y, s, at, parent) { var t = el("text", Object.assign({ x: x, y: y }, at || {}), parent); t.textContent = s; return t; }
  function clear(s) { while (s.firstChild) s.removeChild(s.firstChild); }

  /* ---------- the network picture (part 1) ---------- */
  function drawNet(sh) {
    clear(top); top.setAttribute("viewBox", "0 0 420 320");
    var p = sh.p, mask = sh.mask, scaled = sh.scaled !== false, cx = 120, ox = 330, oy = 160;
    var ys = [55, 125, 195, 265];
    el("rect", { x: 0, y: 0, width: 420, height: 320, fill: "#fcfcfd" }, top);
    txt(cx, 22, "hidden layer", { "text-anchor": "middle", "font-size": 12, fill: MUTED }, top);
    txt(ox, 22, "next layer", { "text-anchor": "middle", "font-size": 12, fill: MUTED }, top);
    var z = BV;
    HV.forEach(function (h, j) {
      var on = !mask || mask[j], y = ys[j], hv = on ? (mask && scaled ? h / (1 - p) : h) : 0;
      if (on) z += WV[j] * hv;
      el("line", { x1: cx + 26, y1: y, x2: ox - 28, y2: oy, stroke: on ? (WV[j] > 0 ? BLUE : RED) : GREY, "stroke-width": on ? 1 + 1.6 * Math.abs(WV[j]) : 1, "stroke-dasharray": on ? "" : "4 4" }, top);
      var mx = (cx + 26 + ox - 28) / 2, my = (y + oy) / 2;
      txt(mx, my - 4, "w" + (j + 1) + " = " + f(WV[j]), { "text-anchor": "middle", "font-size": 10.5, fill: on ? INK : MUTED, class: "dp-lab" }, top);
      el("circle", { cx: cx, cy: y, r: 26, fill: on ? "#e8eefc" : "#f1f3f5", stroke: on ? BLUE : GREY, "stroke-width": 2 }, top);
      txt(cx, y - 3, "h" + (j + 1) + " = " + f(h), { "text-anchor": "middle", "font-size": 11, fill: on ? INK : MUTED }, top);
      if (mask && on && scaled) txt(cx, y + 12, "→ " + f(hv), { "text-anchor": "middle", "font-size": 10.5, "font-weight": 700, fill: GREEN }, top);
      if (mask && !on) txt(cx, y + 12, "→ 0", { "text-anchor": "middle", "font-size": 10.5, "font-weight": 700, fill: RED }, top);
      if (!on) el("path", { d: "M" + (cx - 18) + "," + (y - 18) + "L" + (cx + 18) + "," + (y + 18) + "M" + (cx + 18) + "," + (y - 18) + "L" + (cx - 18) + "," + (y + 18), stroke: RED, "stroke-width": 1.5, opacity: 0.3 }, top);
      if (mask) txt(cx - 34, y + 4, on ? "keep" : "drop", { "text-anchor": "end", "font-size": 10.5, fill: on ? GREEN : RED }, top);
    });
    el("circle", { cx: ox, cy: oy, r: 30, fill: "#fff7ed", stroke: AMBER, "stroke-width": 2 }, top);
    txt(ox, oy - 2, "z = " + f(z, 3), { "text-anchor": "middle", "font-size": 12, "font-weight": 700, fill: INK }, top);
    txt(ox, oy + 14, "b = " + f(BV), { "text-anchor": "middle", "font-size": 10, fill: MUTED }, top);
    txt(ox, oy + 52, "all kept: z = " + f(ZFULL), { "text-anchor": "middle", "font-size": 11, fill: MUTED }, top);
    if (mask) txt(210, 310, "p = " + f(p) + (scaled ? ", survivors × 1/(1 − p) = " + f(1 / (1 - p), 3) : ", no rescaling"), { "text-anchor": "middle", "font-size": 11.5, fill: INK }, top);
    return z;
  }
  /* ---------- the decision-boundary picture (part 2) ---------- */
  var bcache = {};
  function boundaryURL(P, key) {
    if (key && bcache[key]) return bcache[key];
    var G = 84, c = document.createElement("canvas"); c.width = G; c.height = G;
    var ctx = c.getContext("2d"), img = ctx.createImageData(G, G), pts = [];
    for (var py = 0; py < G; py++) for (var px = 0; px < G; px++) pts.push([-1.1 + 2.2 * (px + 0.5) / G, 1.1 - 2.2 * (py + 0.5) / G]);
    var z = forward(P, pts, 0).z;
    for (var k = 0; k < pts.length; k++) {
      var q = sigmoid(z[k]), a = 0.12 + 0.5 * Math.abs(q - 0.5);
      var col = q > 0.5 ? [29, 78, 216] : [217, 119, 6];
      img.data[4 * k] = Math.round(255 - (255 - col[0]) * a); img.data[4 * k + 1] = Math.round(255 - (255 - col[1]) * a); img.data[4 * k + 2] = Math.round(255 - (255 - col[2]) * a); img.data[4 * k + 3] = 255;
    }
    ctx.putImageData(img, 0, 0);
    var u = c.toDataURL(); if (key) bcache[key] = u; return u;
  }
  function contourPath(P, X, Y) {       // the 0.5 level by marching squares on a 60 x 60 grid
    var G = 60, pts = [];
    for (var iy = 0; iy <= G; iy++) for (var ix = 0; ix <= G; ix++) pts.push([-1.1 + 2.2 * ix / G, -1.1 + 2.2 * iy / G]);
    var z = forward(P, pts, 0).z, d = "";
    function v(ix, iy) { return z[iy * (G + 1) + ix]; }
    function pt(ix, iy, jx, jy) { var a = v(ix, iy), b = v(jx, jy), t = a / (a - b); return [X(-1.1 + 2.2 * (ix + t * (jx - ix)) / G), Y(-1.1 + 2.2 * (iy + t * (jy - iy)) / G)]; }
    for (var iy2 = 0; iy2 < G; iy2++) for (var ix2 = 0; ix2 < G; ix2++) {
      var e = [];
      if ((v(ix2, iy2) > 0) !== (v(ix2 + 1, iy2) > 0)) e.push(pt(ix2, iy2, ix2 + 1, iy2));
      if ((v(ix2 + 1, iy2) > 0) !== (v(ix2 + 1, iy2 + 1) > 0)) e.push(pt(ix2 + 1, iy2, ix2 + 1, iy2 + 1));
      if ((v(ix2, iy2 + 1) > 0) !== (v(ix2 + 1, iy2 + 1) > 0)) e.push(pt(ix2, iy2 + 1, ix2 + 1, iy2 + 1));
      if ((v(ix2, iy2) > 0) !== (v(ix2, iy2 + 1) > 0)) e.push(pt(ix2, iy2, ix2, iy2 + 1));
      if (e.length >= 2) d += "M" + e[0][0].toFixed(1) + "," + e[0][1].toFixed(1) + "L" + e[1][0].toFixed(1) + "," + e[1][1].toFixed(1);
      if (e.length === 4) d += "M" + e[2][0].toFixed(1) + "," + e[2][1].toFixed(1) + "L" + e[3][0].toFixed(1) + "," + e[3][1].toFixed(1);
    }
    return d;
  }
  function drawBoundary(sh) {
    clear(top); top.setAttribute("viewBox", "0 0 420 420");
    var L = 30, T = 10, S = 380, X = function (v) { return L + (v + 1.1) / 2.2 * S; }, Y = function (v) { return T + (1.1 - v) / 2.2 * S; };
    el("image", { href: boundaryURL(sh.P, sh.key), x: L, y: T, width: S, height: S, preserveAspectRatio: "none" }, top);
    el("rect", { x: L, y: T, width: S, height: S, fill: "none", stroke: "#9aa5b1" }, top);
    var truth = ""; for (var k = 0; k <= 80; k++) { var x = -1.1 + 2.2 * k / 80; truth += (k ? "L" : "M") + X(x).toFixed(1) + "," + Y(0.6 * Math.sin(2.5 * x)).toFixed(1); }
    el("path", { d: truth, fill: "none", stroke: INK, "stroke-width": 1.4, "stroke-dasharray": "5 4", opacity: 0.6 }, top);
    (sh.extra || []).forEach(function (q) { el("path", { d: contourPath(q, X, Y), fill: "none", stroke: PURPLE, "stroke-width": 1.3, opacity: 0.8 }, top); });
    el("path", { d: contourPath(sh.P, X, Y), fill: "none", stroke: INK, "stroke-width": 2.2 }, top);
    var D = sh.data || DATA;
    D.X.forEach(function (x, i) { el("circle", { cx: X(x[0]), cy: Y(x[1]), r: 4.5, fill: D.Y[i] ? BLUE : AMBER, stroke: "#fff", "stroke-width": 1.3 }, top); });
    [-1, 0, 1].forEach(function (v) { txt(X(v), T + S + 14, v, { "text-anchor": "middle", "font-size": 10.5, fill: MUTED }, top); txt(L - 5, Y(v) + 4, v, { "text-anchor": "end", "font-size": 10.5, fill: MUTED }, top); });
    if (sh.title) txt(L + S / 2, T + 18, sh.title, { "text-anchor": "middle", "font-size": 13, "font-weight": 700, fill: INK, class: "dp-lab" }, top);
  }
  /* ---------- second plot ---------- */
  function axes(x0, x1, y0, y1, xl, yl, H) {
    H = H || 240; bot.setAttribute("viewBox", "0 0 420 " + H);
    var l = 46, r = 12, t = 12, b = 34, W = 420;
    var A = { X: function (v) { return l + (v - x0) / (x1 - x0) * (W - l - r); }, Y: function (v) { return H - b - (v - y0) / (y1 - y0) * (H - t - b); }, l: l, r: W - r, t: t, b: H - b };
    el("rect", { x: l, y: t, width: W - l - r, height: H - t - b, fill: "#fcfcfd", stroke: "#cbd2d9" }, bot);
    txt((l + W - r) / 2, H - 4, xl, { "text-anchor": "middle", "font-size": 11.5, fill: INK }, bot);
    txt(11, (t + H - b) / 2, yl, { "text-anchor": "middle", "font-size": 11.5, fill: INK, transform: "rotate(-90 11 " + (t + H - b) / 2 + ")" }, bot);
    return A;
  }
  function ticks(A, xs, ys, fx) {
    xs.forEach(function (v) { txt(A.X(v), A.b + 13, fx ? fx(v) : f(v, 2), { "text-anchor": "middle", "font-size": 10, fill: MUTED }, bot); });
    ys.forEach(function (v) { el("line", { x1: A.l, x2: A.r, y1: A.Y(v), y2: A.Y(v), stroke: "#eef0f2" }, bot); txt(A.l - 4, A.Y(v) + 3.5, f(v, 2), { "text-anchor": "end", "font-size": 10, fill: MUTED }, bot); });
  }
  function drawBot(sh) {
    clear(bot); var s = sh.bot; if (!s) { bot.style.display = "none"; return; } bot.style.display = "";
    var A;
    if (s.type === "avg") {
      var rm = runningMean(s.h, s.p, s.n, 7);
      A = axes(0, s.n, 0, 2 * s.h / (1 - s.p) * 0.75, "number of training steps (dropout draws)", "average of h′"); ticks(A, [0, s.n / 4, s.n / 2, 3 * s.n / 4, s.n], [0, s.h, 2 * s.h]);
      el("line", { x1: A.l, x2: A.r, y1: A.Y(s.h), y2: A.Y(s.h), stroke: GREEN, "stroke-width": 1.6, "stroke-dasharray": "5 4" }, bot);
      el("path", { d: rm.map(function (v, i) { return (i ? "L" : "M") + A.X(i + 1).toFixed(1) + "," + A.Y(Math.min(v, 2 * s.h / (1 - s.p) * 0.75)).toFixed(1); }).join(""), fill: "none", stroke: AMBER, "stroke-width": 1.8 }, bot);
      txt(A.r - 4, A.Y(s.h) - 6, "h = " + f(s.h), { "text-anchor": "end", "font-size": 11, fill: GREEN, "font-weight": 700 }, bot);
      txt(A.r - 4, A.t + 14, "after " + s.n + " draws: " + f(rm[rm.length - 1], 3), { "text-anchor": "end", "font-size": 11, fill: AMBER, "font-weight": 700 }, bot);
    } else if (s.type === "hist") {
      var E = enumerate(s.p, s.scaled !== false), zs = E.rows.map(function (o) { return o.z; }), lo = Math.min.apply(null, zs.concat([ZFULL])) - 0.5, hi = Math.max.apply(null, zs.concat([ZFULL])) + 0.5;
      var pmax = Math.max.apply(null, E.rows.map(function (o) { return o.pr; }));
      A = axes(lo, hi, 0, pmax * 1.25, "output z of one mask", "probability of the mask"); ticks(A, [Math.ceil(lo), Math.round((lo + hi) / 2), Math.floor(hi)], [0, pmax]);
      E.rows.forEach(function (o) { el("line", { x1: A.X(o.z), x2: A.X(o.z), y1: A.Y(0), y2: A.Y(o.pr), stroke: BLUE, "stroke-width": 4, opacity: 0.75 }, bot); });
      el("line", { x1: A.X(E.mean), x2: A.X(E.mean), y1: A.t, y2: A.b, stroke: AMBER, "stroke-width": 2 }, bot);
      el("line", { x1: A.X(ZFULL), x2: A.X(ZFULL), y1: A.t, y2: A.b, stroke: GREEN, "stroke-width": 2, "stroke-dasharray": "5 4" }, bot);
      txt(A.X(E.mean) + 5, A.t + 14, "mean " + f(E.mean, 3), { "font-size": 11, fill: AMBER, "font-weight": 700, class: "dp-lab" }, bot);
      txt(A.X(ZFULL) + 5, A.t + 30, "full network " + f(ZFULL), { "font-size": 11, fill: GREEN, "font-weight": 700, class: "dp-lab" }, bot);
    } else if (s.type === "curves") {
      var hs = s.runs, ymax = 2.6;
      A = axes(0, hs[0].hist[hs[0].hist.length - 1].t, 0, ymax, "training step", "loss (cross-entropy)"); ticks(A, [0, 250, 500, 750, 1000], [0, 0.5, 1, 1.5, 2, 2.5]);
      hs.forEach(function (R) {
        ["tl", "vl"].forEach(function (k) {
          el("path", { d: R.hist.map(function (q, i) { return (i ? "L" : "M") + A.X(q.t).toFixed(1) + "," + A.Y(Math.min(ymax, q[k])).toFixed(1); }).join(""), fill: "none", stroke: R.col, "stroke-width": k === "vl" ? 2.2 : 1.5, "stroke-dasharray": k === "tl" ? "5 3" : "", opacity: R.op || 1 }, bot);
        });
      });
      txt(A.r - 4, A.t + 14, "solid: validation   dashed: training", { "text-anchor": "end", "font-size": 10.5, fill: MUTED, class: "dp-lab" }, bot);
    } else if (s.type === "knock") {
      var K0 = s.k0, K1 = s.k1, n = K0.l1.length, LY = function (v) { return Math.log10(Math.max(v, 1e-4)); };
      A = axes(0, 2 * n + 1, -4, 0.6, "hidden unit removed (layer 1 | layer 2)", "training-loss increase (log)");
      [-4, -3, -2, -1, 0].forEach(function (e) { el("line", { x1: A.l, x2: A.r, y1: A.Y(e), y2: A.Y(e), stroke: "#eef0f2" }, bot); txt(A.l - 4, A.Y(e) + 3.5, ["0.0001", "0.001", "0.01", "0.1", "1"][e + 4], { "text-anchor": "end", "font-size": 9.5, fill: MUTED }, bot); });
      var bw = (A.r - A.l) / (2 * n + 1) * 0.42;
      [K0, K1].forEach(function (K, q) {
        K.l1.concat([NaN], K.l2).forEach(function (v, j) { if (!isFinite(v)) return; var x = A.X(j + 0.5) + (q ? bw / 2 : -bw / 2); el("rect", { x: x - bw / 2, y: A.Y(LY(v)), width: bw, height: Math.max(0.5, A.Y(-4) - A.Y(LY(v))), fill: q ? GREEN : RED, opacity: 0.85 }, bot); });
      });
      el("line", { x1: A.X(n + 0.5), x2: A.X(n + 0.5), y1: A.t, y2: A.b, stroke: MUTED, "stroke-dasharray": "3 3" }, bot);
      txt(A.X(n / 2), A.b + 13, "layer 1 (32 units)", { "text-anchor": "middle", "font-size": 10, fill: MUTED }, bot);
      txt(A.X(n + 1 + n / 2), A.b + 13, "layer 2 (32 units)", { "text-anchor": "middle", "font-size": 10, fill: MUTED }, bot);
    }
  }
  function draw() {
    var sh = show;
    if (sh.net) drawNet(sh.net); else if (sh.boundary) drawBoundary(sh.boundary);
    drawBot(sh);
    app.querySelector("#dp-legend").innerHTML = (sh.legend || []).map(function (q) { return '<span><i style="background:' + q[0] + '"></i>' + q[1] + "</span>"; }).join("");
  }

  /* ---------- the steps ---------- */
  var maskSeed = 9, pEnum = 0.5, READY = false;
  function sampleMask(seed, p) { var r = lcg(seed * 7919 + 13); return [0, 1, 2, 3].map(function () { return r() >= p ? 1 : 0; }); }
  function getSteps() {
    var st = [], mask = sampleMask(maskSeed, 0.5), zM = zOf(mask, 0.5);
    var btn = '<div class="dp-btns"><button type="button" data-mask="1">New random mask</button></div>';
    var LEG_NET = [[BLUE, "positive weight"], [RED, "negative weight"], [GREY, "dropped unit: its edges carry nothing"]];
    // ---------------- 1 · one mask ----------------
    st.push({ phase: "m", title: "A coin for every neuron",
      text: "Four hidden units with activations $h = (1.2,\\ 0.5,\\ 2.0,\\ 0.8)$ feed one unit of the next layer with weights $w = (0.5,\\ -1,\\ 0.25,\\ 1.5)$ and bias 0.1; without dropout it computes $z = " + f(ZFULL) + "$. During training, <b>dropout</b> flips a coin for every hidden unit at every step: with probability $p$ (the <b>dropout rate</b>, here 0.5) the unit is switched off and passes on 0. Each step therefore trains a different, thinner network. Press the button to draw new masks.",
      tex: ["z = b + \\sum_j w_j h_j = 0.1 + 0.6 - 0.5 + 0.5 + 1.2 = " + f(ZFULL), "m_j \\sim \\operatorname{Bernoulli}(1 - p): \\quad m = (" + mask.join(",\\ ") + ")"],
      html: btn, show: { net: { p: 0.5, mask: mask, scaled: false }, legend: LEG_NET } });
    st.push({ phase: "m", title: "Inverted dropout: scale up the survivors",
      text: "With half the units gone, the next layer would receive only about half of its usual input. <b>Inverted dropout</b> compensates during training: every surviving activation is divided by $1 - p$, here multiplied by 2. With the mask shown the output is $z' = " + f(zM, 3) + "$ instead of " + f(ZFULL) + ": one random draw can be far off, but, as the next steps show, it is right on average. At test time nothing is dropped and nothing is scaled.",
      tex: ["h'_j = \\frac{m_j\\, h_j}{1 - p}, \\qquad z' = b + \\sum_j w_j h'_j = " + f(zM, 4)],
      html: tbl(["unit", "h", "m", "h′ = m h / (1 − p)", "w h′"], HV.map(function (h, j) { return [j + 1, f(h), mask[j], f(mask[j] * h / 0.5), f(WV[j] * mask[j] * h / 0.5)]; })) + btn,
      show: { net: { p: 0.5, mask: mask, scaled: true }, legend: LEG_NET } });
    var rm = runningMean(2.0, 0.5, 1000, 7);
    st.push({ phase: "m", title: "Right on average",
      text: "Follow one unit, $h_3 = 2$. Each step it passes on either 0 or $2/(1-p) = 4$, with equal chance. Its average over many steps is $p \\cdot 0 + (1 - p)\\cdot \\frac{h}{1-p} = h$: the scaling makes the expected value exactly the activation itself. The second plot averages 1,000 draws: " + f(rm[999], 3) + ". The price is noise: the variance of $h'$ is $h^2\\,p/(1-p)$, here 4.",
      tex: ["\\mathbb E[h'] = p \\cdot 0 + (1 - p)\\cdot\\frac{h}{1 - p} = h", "\\operatorname{Var}[h'] = \\mathbb E[h'^2] - h^2 = (1 - p)\\frac{h^2}{(1-p)^2} - h^2", "= h^2\\,\\frac{p}{1 - p} = 4 \\cdot 1 = 4"],
      show: { net: { p: 0.5, mask: [0, 0, 1, 0].map(function (v, j) { return j === 2 ? 1 : 0; }), scaled: true }, bot: { type: "avg", h: 2.0, p: 0.5, n: 1000 }, legend: [[AMBER, "running average of h′₃"], [GREEN, "h₃ = 2"]] } });
    // ---------------- 2 · all masks ----------------
    var E = enumerate(pEnum, true), Eh = enumerate(0.5, true);
    st.push({ phase: "e", title: "All 16 masks",
      text: "With four units there are only $2^4 = 16$ masks, so we can list them all with their probabilities $\\prod_j (1-p)^{m_j} p^{1 - m_j}$ and outputs. The probability-weighted average of the 16 outputs is " + f(E.mean, 6) + ", exactly the full network's " + f(ZFULL) + ", for any $p$: choose $p$ with the buttons. The bars in the second plot show where the 16 outputs lie.",
      tex: ["\\mathbb E[z'] = \\sum_{m} P(m)\\, z'(m) = b + \\sum_j w_j\\,\\mathbb E[h'_j] = b + \\sum_j w_j h_j = " + f(ZFULL)],
      html: tbl(["mask", "P(mask)", "z′"], E.rows.map(function (o) { return [o.m.join(""), f(o.pr, 4), f(o.z, 3)]; })) + '<div class="dp-btns">p: ' + [0.25, 0.5, 0.75].map(function (q) { return '<button type="button" data-p="' + q + '"' + (q === pEnum ? ' class="on"' : "") + ">" + q + "</button>"; }).join("") + "</div>",
      show: { net: { p: pEnum, mask: null }, bot: { type: "hist", p: pEnum }, legend: [[BLUE, "one mask (height = probability)"], [AMBER, "average over masks"], [GREEN, "full network"]] } });
    st.push({ phase: "e", title: "How noisy is the next layer?",
      text: "The units are dropped independently, so the variances add: $\\operatorname{Var}[z'] = \\frac{p}{1-p}\\sum_j w_j^2 h_j^2$. For $p = 0.5$ this is " + f(Eh.formula, 4) + ", and the enumeration of the 16 masks gives the same, " + f(Eh.v, 4) + ". The factor $p/(1-p)$ is $\\tfrac13$, 1 and 3 for $p$ = 0.25, 0.5 and 0.75: the rate sets how much noise the next layer has to cope with during training.",
      tex: ["\\operatorname{Var}[z'] = \\sum_j w_j^2 \\operatorname{Var}[h'_j] = \\frac{p}{1 - p}\\sum_j w_j^2 h_j^2", "p = 0.5:\\ \\ 1 \\times (0.36 + 0.25 + 0.25 + 1.44) = " + f(Eh.formula, 4)],
      show: { net: { p: 0.5, mask: null }, bot: { type: "hist", p: 0.5 }, legend: [[BLUE, "one mask"], [AMBER, "average"], [GREEN, "full network"]] } });
    var Eu = enumerate(0.5, false);
    st.push({ phase: "e", title: "Without the rescaling",
      text: "Drop units but do not divide by $1 - p$, and the average output during training becomes $b + (1-p)\\sum_j w_j h_j = " + f(Eu.mean, 4) + "$ instead of " + f(ZFULL) + ". The next layer would learn to expect inputs of this smaller size and then receive inputs twice as large at test time. The original dropout paper therefore multiplied the weights by $1 - p$ after training. Inverted dropout moves that factor into training, so the trained network is used as it is: this is what PyTorch's <code>nn.Dropout</code> does.",
      tex: ["\\mathbb E[m_j h_j] = (1 - p)\\,h_j \\ \\Rightarrow\\ \\mathbb E[z] = b + (1 - p)\\sum_j w_j h_j = 0.1 + 0.5 \\times 1.8 = " + f(Eu.mean, 4)],
      show: { net: { p: 0.5, mask: mask, scaled: false }, bot: { type: "hist", p: 0.5, scaled: false }, legend: [[BLUE, "one mask, unscaled"], [AMBER, "average"], [GREEN, "full network"]] } });
    st.push({ phase: "e", title: "An ensemble that shares its weights",
      text: "Every mask is a thinned network, all sharing the same weights: 16 here, $2^{64}$ for a network with two layers of 32 units. Training with dropout trains all of them at once, a few at each step. At test time the full network stands in for their average. For the pre-activation $z$ this is exact, as step 4 showed. After a nonlinearity it is only an approximation: the average of the 16 sigmoid outputs is " + f(Eh.pmean, 4) + ", while the full network gives $\\sigma(" + f(ZFULL) + ") = " + f(sigmoid(ZFULL), 4) + "$. In practice the approximation works well and costs one forward pass instead of thousands.",
      tex: ["\\textstyle\\sum_m P(m)\\, z'(m) = z_{\\text{full}} = " + f(ZFULL), "\\sum_m P(m)\\,\\sigma\\big(z'(m)\\big) = " + f(Eh.pmean, 4) + " \\ \\ne\\ \\sigma(z_{\\text{full}}) = " + f(sigmoid(ZFULL), 4)],
      show: { net: { p: 0.5, mask: null }, bot: { type: "hist", p: 0.5 }, legend: [[BLUE, "one thinned network"], [AMBER, "ensemble average of z"], [GREEN, "full network"]] } });
    // ---------------- 3 · training ----------------
    if (!READY) {
      ["A big network, a little data", "The same network with dropout", "Training mode and evaluation mode", "No unit is indispensable", "Dropout in practice"].forEach(function (t) {
        st.push({ phase: "t", title: t, text: "Training the two networks in your browser (about two seconds)…", show: { net: { p: 0.5, mask: null } } });
      });
      return st;
    }
    var R0 = run(0), R5 = run(0.5), h0 = R0.hist[R0.hist.length - 1], h5 = R5.hist[R5.hist.length - 1];
    var LEGB = [[BLUE, "class 1"], [AMBER, "class 0"], [INK, "learned boundary (p = 0.5 contour)"], ["#9aa5b1", "true boundary (dashed)"]];
    st.push({ phase: "t", title: "A big network, a little data",
      text: "Now a real training run: 40 points whose labels are noisy near the dashed true boundary, a network with two hidden layers of 32 ReLU units (1,185 weights and biases), Adam for 1,000 full-batch steps. Without dropout the network memorises the training set: training loss " + f(h0.tl, 4) + ", accuracy " + pct(h0.ta) + ". The boundary bends around individual points. On 400 new validation points the accuracy is " + pct(h0.va) + ", and the validation loss climbs to " + f(h0.vl, 3) + " (solid red): the network is confidently wrong about many of them.",
      tex: ["2 \\to 32 \\to 32 \\to 1:", "(2 \\cdot 32 + 32) + (32 \\cdot 32 + 32) + (32 + 1) = 1185 \\text{ parameters}", "\\text{after 1000 steps: train } " + f(h0.tl, 4) + ", \\ \\text{validation } " + f(h0.vl, 3)],
      show: { boundary: { P: R0.P, key: "r0", title: "no dropout" }, bot: { type: "curves", runs: [{ hist: R0.hist, col: RED }] }, legend: LEGB.concat([[RED, "losses without dropout"]]) } });
    st.push({ phase: "t", title: "The same network with dropout",
      text: "Repeat the run with dropout $p = 0.5$ after each hidden layer, everything else unchanged (same start, same steps). The training loss stays at " + f(h5.tl, 3) + " (accuracy " + pct(h5.ta) + "): the network can no longer fit every noisy point. The boundary is smoother, the validation loss is " + f(h5.vl, 3) + " instead of " + f(h0.vl, 3) + " and the validation accuracy " + pct(h5.va) + " instead of " + pct(h0.va) + ". Dropout reduces overfitting but does not stop it: the validation loss still creeps up late in training, which is why it is usually combined with early stopping (E4.9).",
      tex: ["p = 0.5:\\ \\ \\text{train } " + f(h5.tl, 3) + ", \\ \\text{validation } " + f(h5.vl, 3) + ", \\ \\text{accuracy } " + f(100 * h5.va, 2) + "\\%", "p = 0:\\ \\ \\text{train } " + f(h0.tl, 4) + ", \\ \\text{validation } " + f(h0.vl, 3) + ", \\ \\text{accuracy } " + f(100 * h0.va, 2) + "\\%"],
      show: { boundary: { P: R5.P, key: "r5", title: "dropout p = 0.5" }, bot: { type: "curves", runs: [{ hist: R0.hist, col: RED, op: 0.45 }, { hist: R5.hist, col: GREEN }] }, legend: LEGB.concat([[RED, "without dropout"], [GREEN, "with dropout"]]) } });
    var thin = [11, 12, 13].map(function (sd) {   // the trained dropout net with fixed random masks (training mode, one mask per unit)
      var r = lcg(sd), P = R5.P.map(function (q) { return Array.isArray(q[0]) ? q.map(function (row) { return row.slice(); }) : q.slice(); });
      var m1 = [], m2 = []; for (var j = 0; j < 32; j++) m1.push(r() >= 0.5 ? 2 : 0); for (j = 0; j < 32; j++) m2.push(r() >= 0.5 ? 2 : 0);
      P[2] = P[2].map(function (row, i) { return row.map(function (v) { return v * m1[i]; }); }); P[4] = P[4].map(function (row, i) { return row.map(function (v) { return v * m2[i]; }); });
      return P;
    });
    st.push({ phase: "t", title: "Training mode and evaluation mode",
      text: "Dropout belongs to training only. In training mode every forward pass draws new masks, so the same input gets a different prediction each time: the purple lines are the boundaries of three thinned networks drawn from the trained network. In evaluation mode nothing is dropped and the full network (black) gives one deterministic answer. In PyTorch, <code>model.train()</code> switches dropout on and <code>model.eval()</code> switches it off; call <code>model.eval()</code> before validating or testing.",
      tex: ["\\text{training: } h' = \\frac{m \\odot h}{1 - p}\\ \\ (\\text{new } m \\text{ each pass}), \\qquad \\text{evaluation: } h' = h"],
      show: { boundary: { P: R5.P, key: "r5", extra: thin, title: "three thinned networks and the full one" }, legend: [[PURPLE, "thinned networks (training mode)"], [INK, "full network (evaluation mode)"]] } });
    var K0 = knockout(R0.P, DATA), K5 = knockout(R5.P, DATA), mx = function (a) { return Math.max.apply(null, a); };
    st.push({ phase: "t", title: "No unit is indispensable",
      text: "Why does it help? Remove one hidden unit at a time from each trained network and measure how much the training loss rises. Without dropout (red) some units are essential: removing one unit of layer 1 raises the loss by up to " + f(mx(K0.l1), 3) + ", in layer 2 by up to " + f(mx(K0.l2), 3) + ". The units have <b>co-adapted</b>: they fit the data only in combination. After training with dropout (green), where any unit could vanish at any step, no single unit matters much: the largest increase is " + f(mx(K5.l1), 3) + " in layer 1 and " + f(mx(K5.l2), 3) + " in layer 2. What the network knows is spread over many units.",
      tex: ["\\max_j \\Delta L:\\ \\ \\text{layer 1: } " + f(mx(K0.l1), 3) + " \\to " + f(mx(K5.l1), 3) + ", \\qquad \\text{layer 2: } " + f(mx(K0.l2), 3) + " \\to " + f(mx(K5.l2), 3)],
      show: { boundary: { P: R5.P, key: "r5", title: "dropout p = 0.5" }, bot: { type: "knock", k0: K0, k1: K5 }, legend: [[RED, "removing one unit, trained without dropout"], [GREEN, "trained with dropout"]] } });
    st.push({ phase: "t", title: "Dropout in practice",
      text: "Dropout is placed after the activation of hidden layers, most often fully connected ones; rates between 0.1 and 0.5 are common, and the rate is tuned like any other hyperparameter on validation data. Transformers use small rates (around 0.1) on attention weights and residual branches; convolutional networks use it less and rely on other regularisers. It is often combined with weight decay and early stopping (E4.9). Under <i>Train it yourself</i> you can change the rate, the width and the training length.",
      html: '<pre class="dp-code">model = nn.Sequential(\n    nn.Linear(2, 32), nn.ReLU(), nn.Dropout(0.5),\n    nn.Linear(32, 32), nn.ReLU(), nn.Dropout(0.5),\n    nn.Linear(32, 1))\nmodel.train()   # dropout on: training steps\nmodel.eval()    # dropout off: validation, test, use</pre>',
      show: { boundary: { P: R5.P, key: "r5", title: "dropout p = 0.5" }, bot: { type: "curves", runs: [{ hist: R0.hist, col: RED, op: 0.45 }, { hist: R5.hist, col: GREEN }] }, legend: [[RED, "without dropout"], [GREEN, "with dropout"]] } });
    return st;
  }

  /* ---------- "Train it yourself" ---------- */
  var T = { p: 0.5, H: 32, steps: 1000, data: 1 };
  if (hash.p && isFinite(parseFloat(hash.p))) T.p = Math.min(0.8, Math.max(0, Math.round(parseFloat(hash.p) * 20) / 20));
  if ([8, 16, 32, 64].indexOf(parseInt(hash.h, 10)) >= 0) T.H = parseInt(hash.h, 10);
  if ([250, 500, 1000, 2000].indexOf(parseInt(hash.steps, 10)) >= 0) T.steps = parseInt(hash.steps, 10);
  if ([1, 2, 3, 4].indexOf(parseInt(hash.data, 10)) >= 0) T.data = parseInt(hash.data, 10);
  function syncT() { app.querySelector("#dp-p").value = Math.round(T.p * 100); app.querySelector("#dp-pv").textContent = f(T.p, 2); app.querySelector("#dp-h").value = T.H; app.querySelector("#dp-steps").value = T.steps; app.querySelector("#dp-data").value = T.data; }
  function doTrain() {
    app.querySelector("#dp-busy").textContent = "training…";
    setTimeout(function () {
      var D = makeData(40, T.data), V = makeData(400, T.data + 500), R = train({ H: T.H, p: T.p, steps: T.steps, data: D, val: V, seed: 1, every: Math.max(10, T.steps / 50) }), h = R.hist[R.hist.length - 1];
      var best = R.hist.reduce(function (b, q) { return q.vl < b.vl ? q : b; }, R.hist[0]);
      app.querySelector("#dp-busy").textContent = "";
      app.querySelector("#dp-stat").innerHTML = "p = " + f(T.p, 2) + ", " + T.H + " + " + T.H + " hidden units, " + T.steps + " steps, data set " + T.data + ".<br>Training: loss <b>" + f(h.tl, 4) + "</b>, accuracy " + pct(h.ta) + ". Validation: loss <b>" + f(h.vl, 3) + "</b>, accuracy <b>" + pct(h.va) + "</b> (lowest validation loss " + f(best.vl, 3) + " at step " + best.t + ").";
      show = { boundary: { P: R.P, data: D, title: "your run: p = " + f(T.p, 2) + ", " + T.H + " units" }, bot: { type: "curves", runs: [{ hist: R.hist, col: GREEN }] }, legend: [[BLUE, "class 1"], [AMBER, "class 0"], [GREEN, "your losses"]] };
      if (T.steps !== 1000) { show.bot.runs[0].hist = R.hist; }
      draw(); rescaleCurves(T.steps);
    }, 30);
  }
  function rescaleCurves(steps) {        // redraw the curves with the right step axis
    if (steps === 1000) return;
    var runs = show.bot.runs; clear(bot);
    var A = axes(0, steps, 0, 2.6, "training step", "loss (cross-entropy)"); ticks(A, [0, steps / 4, steps / 2, 3 * steps / 4, steps], [0, 0.5, 1, 1.5, 2, 2.5]);
    runs.forEach(function (R) { ["tl", "vl"].forEach(function (k) { el("path", { d: R.hist.map(function (q, i) { return (i ? "L" : "M") + A.X(q.t).toFixed(1) + "," + A.Y(Math.min(2.6, q[k])).toFixed(1); }).join(""), fill: "none", stroke: R.col, "stroke-width": k === "vl" ? 2.2 : 1.5, "stroke-dasharray": k === "tl" ? "5 3" : "" }, bot); }); });
    txt(A.r - 4, A.t + 14, "solid: validation   dashed: training", { "text-anchor": "end", "font-size": 10.5, fill: MUTED, class: "dp-lab" }, bot);
  }
  app.querySelector("#dp-p").addEventListener("input", function () { T.p = parseInt(this.value, 10) / 100; syncT(); });
  app.querySelector("#dp-h").addEventListener("change", function () { T.H = parseInt(this.value, 10); });
  app.querySelector("#dp-steps").addEventListener("change", function () { T.steps = parseInt(this.value, 10); });
  app.querySelector("#dp-data").addEventListener("change", function () { T.data = parseInt(this.value, 10); });
  app.querySelector("#dp-train").addEventListener("click", doTrain);
  card.addEventListener("click", function (ev) {
    var b = ev.target.closest("[data-mask]"); if (b) { maskSeed++; stepper.refresh(); return; }
    var q = ev.target.closest("[data-p]"); if (q) { pEnum = parseFloat(q.getAttribute("data-p")); stepper.refresh(); }
  });

  var show = {};
  var stepper = Stepper({
    bar: app.querySelector("#dp-bar"), card: card,
    phases: [{ key: "m", label: "1 · One mask" }, { key: "e", label: "2 · All masks" }, { key: "t", label: "3 · Training" }],
    getSteps: getSteps,
    onStep: function (i, s) { show = s.show || {}; draw(); },
    playMs: 6000,
  });
  syncT();
  setTimeout(function () { run(0); run(0.5); READY = true; stepper.refresh(); }, 120);
  window.DropoutApi = { enumerate: enumerate, runningMean: runningMean, makeData: makeData, initNet: initNet, train: train, forward: forward, knockout: knockout, run: run, ZFULL: ZFULL,
    steps: function () { return getSteps(); }, stepper: function () { return stepper; } };
}
