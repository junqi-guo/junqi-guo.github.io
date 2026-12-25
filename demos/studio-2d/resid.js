/* Residual connections, step by step. Part 1: one residual block by hand (forward and backward, width 2). Part 2: many
 * blocks: the product of the block Jacobians, plain a^L against residual (1 + a)^L, the expansion into 2^L paths, and the
 * real 20-layer network at initialisation. Part 3: the size of the signal: the residual sum adds variance in every block
 * (tanh: slowly; ReLU with He weights: a factor per block), and a scaled branch. Part 4: real training of 20-layer networks
 * on two spirals in the browser: plain against residual (tanh), and residual ReLU with and without a scaled branch.
 * Self-written for the Hands-on AI & STEM Teaching Studio. Licence: MIT.
 * demo-builds/check_resid.py repeats the hand examples in NumPy and checks the networks, gradients and training runs against PyTorch.
 * URL hash: #step=N; for "Train it yourself": #arch=plain|res, #act=tanh|relu, #scale=1|s (s = 1/sqrt(20)).
 */
function ResidDemo() {
  "use strict";
  var U = window.StepperUtil;
  var app = document.getElementById("app");
  var hash = U.readHash();

  /* ---------- random numbers ---------- */
  function lcg(seed) { var s = seed >>> 0; return function () { s = (s * 1664525 + 1013904223) >>> 0; return s / 4294967296; }; }
  function normal(r) { var u1 = r(), u2 = r(); return Math.sqrt(-2 * Math.log(1 - u1)) * Math.cos(2 * Math.PI * u2); }

  /* ---------- part 1: one block by hand ---------- */
  var H0 = [1, -0.5], WH = [[0.8, -0.6], [0.4, 0.9]], BH = [0.1, -0.2], GH = [0.5, 1];
  function blockHand() {
    var u = WH.map(function (row, i) { return row[0] * H0[0] + row[1] * H0[1] + BH[i]; }), f = u.map(Math.tanh), slope = f.map(function (v) { return 1 - v * v; });
    var J = WH.map(function (row, i) { return row.map(function (w) { return slope[i] * w; }); });          // J = diag(φ'(u)) W
    var JtG = [0, 1].map(function (k) { return J[0][k] * GH[0] + J[1][k] * GH[1]; });
    return { u: u, f: f, out: [H0[0] + f[0], H0[1] + f[1]], slope: slope, J: J, plain: JtG, resid: [GH[0] + JtG[0], GH[1] + JtG[1]] };
  }
  function binom(n, k) { var c = 1; for (var i = 1; i <= k; i++) c = c * (n - k + i) / i; return c; }

  /* ---------- data and networks ---------- */
  function makeSpirals(n, seed) {
    var r = lcg(seed), X = [], Y = [];
    for (var i = 0; i < n; i++) {
      var y = r() < 0.5 ? 1 : 0, t = Math.sqrt(r()) * 2 * Math.PI, rad = t / (2 * Math.PI), ang = t + Math.PI * y;
      X.push([rad * Math.cos(ang) + 0.05 * normal(r), rad * Math.sin(ang) + 0.05 * normal(r)]); Y.push(y);
    }
    return { X: X, Y: Y };
  }
  var TR = makeSpirals(400, 1), VA = makeSpirals(400, 2), DEPTH = 20, WIDTH = 16, SC = 1 / Math.sqrt(20);
  function flatX(X) { var A = new Float64Array(X.length * 2); X.forEach(function (x, i) { A[2 * i] = x[0]; A[2 * i + 1] = x[1]; }); return A; }
  var TRA = flatX(TR.X), VAA = flatX(VA.X), TRY = Float64Array.from(TR.Y), VAY = Float64Array.from(VA.Y);
  function initNet(o) {                  // o: {act, seed}; tanh: Xavier everywhere; ReLU: He for the hidden layers, Xavier for the output
    var r = lcg(o.seed), P = [], d = 2;
    for (var l = 0; l <= DEPTH; l++) {
      var no = l === DEPTH ? 1 : WIDTH, s = (o.act === "relu" && l < DEPTH) ? Math.sqrt(2 / d) : Math.sqrt(2 / (d + no)), W = new Float64Array(d * no);
      for (var i = 0; i < W.length; i++) W[i] = s * normal(r);
      P.push({ W: W, b: new Float64Array(no), nin: d, nout: no }); d = no;
    }
    return P;
  }
  function lin(h, L, n) { var no = L.nout, ni = L.nin, z = new Float64Array(n * no); for (var i = 0; i < n; i++) { var zo = i * no, ho = i * ni, j; for (j = 0; j < no; j++) z[zo + j] = L.b[j]; for (var k = 0; k < ni; k++) { var hv = h[ho + k]; if (hv === 0) continue; var wo = k * no; for (j = 0; j < no; j++) z[zo + j] += hv * L.W[wo + j]; } } return z; }
  function fwd(P, A, n, o) {             // o: {act, res, scale}; cache: input of every layer, its pre-activation u, its branch output f, its output h
    var h = A, cache = [];
    for (var l = 0; l < P.length; l++) {
      var u = lin(h, P[l], n);
      if (l === P.length - 1) { cache.push({ hin: h, u: u }); h = u; break; }
      var f = new Float64Array(u.length), i;
      if (o.act === "tanh") for (i = 0; i < u.length; i++) f[i] = Math.tanh(u[i]); else for (i = 0; i < u.length; i++) f[i] = u[i] > 0 ? u[i] : 0;
      var hn = f;
      if (o.res && l > 0) { hn = new Float64Array(u.length); for (i = 0; i < u.length; i++) hn[i] = h[i] + o.scale * f[i]; }
      cache.push({ hin: h, u: u, f: f, h: hn }); h = hn;
    }
    return { out: h, cache: cache };
  }
  function sigmoid(z) { return 1 / (1 + Math.exp(-z)); }
  function bce(z, Y) { var s = 0; for (var i = 0; i < z.length; i++) s += Math.max(z[i], 0) - z[i] * Y[i] + Math.log1p(Math.exp(-Math.abs(z[i]))); return s / z.length; }
  function acc(z, Y) { var s = 0; for (var i = 0; i < z.length; i++) s += ((z[i] > 0 ? 1 : 0) === Y[i]) ? 1 : 0; return s / z.length; }
  function grads(P, A, Y, n, o) {
    var F = fwd(P, A, n, o), G = [], d = new Float64Array(n), i, j, k;
    for (i = 0; i < n; i++) d[i] = (sigmoid(F.out[i]) - Y[i]) / n;
    for (var l = P.length - 1; l >= 0; l--) {
      var L = P[l], no = L.nout, ni = L.nin, C = F.cache[l], du = d;
      if (l < P.length - 1) {            // d is dL/dh of this layer's output: into the branch (times the scale) and through φ'
        var sc = (o.res && l > 0) ? o.scale : 1; du = new Float64Array(n * no);
        for (i = 0; i < du.length; i++) { var sl = o.act === "tanh" ? 1 - C.f[i] * C.f[i] : (C.u[i] > 0 ? 1 : 0); du[i] = sc * d[i] * sl; }
      }
      var gW = new Float64Array(L.W.length), gb = new Float64Array(no);
      for (i = 0; i < n; i++) { var ho = i * ni, dof = i * no; for (j = 0; j < no; j++) gb[j] += du[dof + j]; for (k = 0; k < ni; k++) { var hv = C.hin[ho + k]; if (hv === 0) continue; var wo = k * no; for (j = 0; j < no; j++) gW[wo + j] += hv * du[dof + j]; } }
      G[l] = { W: gW, b: gb };
      if (l > 0) {
        var dn = new Float64Array(n * ni);
        for (i = 0; i < n; i++) for (k = 0; k < ni; k++) { var s = 0, wo2 = k * no, do2 = i * no; for (j = 0; j < no; j++) s += du[do2 + j] * L.W[wo2 + j]; dn[i * ni + k] = s; }
        if (o.res && l > 0 && l < P.length - 1) for (i = 0; i < dn.length; i++) dn[i] += d[i];       // the identity path
        d = dn;
      }
    }
    return G;
  }
  function gnorm(W) { var s = 0; for (var i = 0; i < W.length; i++) s += W[i] * W[i]; return Math.sqrt(s); }
  function spreadOf(h, n) { var t = 0; for (var j = 0; j < WIDTH; j++) { var m = 0, v = 0, i; for (i = 0; i < n; i++) m += h[i * WIDTH + j]; m /= n; for (i = 0; i < n; i++) { var q = h[i * WIDTH + j] - m; v += q * q; } t += Math.sqrt(v / n); } return t / WIDTH; }
  function rmsOf(h) { var s = 0; for (var i = 0; i < h.length; i++) s += h[i] * h[i]; return Math.sqrt(s / h.length); }
  function startStats(P, o) {            // per hidden layer at initialisation (training set): size of the output, its spread across inputs, the weight-gradient norm
    var n = TR.X.length, F = fwd(P, TRA, n, o), G = grads(P, TRA, TRY, n, o);
    return F.cache.slice(0, DEPTH).map(function (C, l) { return { rms: rmsOf(C.h), spread: spreadOf(C.h, n), g: gnorm(G[l].W) }; });
  }
  function train(o) {                    // o: {act, res, scale, seed, lr, mom, epochs, batch}
    var P = initNet(o), V = P.map(function (q) { return { W: new Float64Array(q.W.length), b: new Float64Array(q.b.length) }; });
    var r = lcg(o.seed + 100), n = TR.X.length, hist = [], start = startStats(P, o), dead = false;
    function rec(ep) {
      var Fv = fwd(P, VAA, VA.X.length, o), zv = Fv.out, vl = bce(zv, VAY);
      hist.push({ ep: ep, vl: vl, va: acc(zv, VAY), spread: spreadOf(Fv.cache[DEPTH - 1].h, VA.X.length) });
      if (!isFinite(vl)) dead = true;
    }
    rec(0);
    for (var ep = 1; ep <= o.epochs; ep++) {
      var perm = []; for (var i = 0; i < n; i++) perm.push(i);
      for (i = n - 1; i > 0; i--) { var j = Math.floor(r() * (i + 1)), t = perm[i]; perm[i] = perm[j]; perm[j] = t; }
      if (!dead) for (var s0 = 0; s0 < n; s0 += o.batch) {
        var idx = perm.slice(s0, s0 + o.batch), m = idx.length, A = new Float64Array(2 * m), Y = new Float64Array(m);
        idx.forEach(function (k, q) { A[2 * q] = TRA[2 * k]; A[2 * q + 1] = TRA[2 * k + 1]; Y[q] = TRY[k]; });
        var G = grads(P, A, Y, m, o);
        for (var l = 0; l < P.length; l++) ["W", "b"].forEach(function (k) { var p = P[l][k], v = V[l][k], g = G[l][k]; for (var a = 0; a < p.length; a++) { v[a] = o.mom * v[a] + g[a]; p[a] -= o.lr * v[a]; } });
      }
      if (dead) hist.push({ ep: ep, vl: NaN, va: NaN, spread: NaN }); else rec(ep);
    }
    return { hist: hist, start: start, diverged: dead };
  }
  var BASE = { seed: 1, mom: 0.9, epochs: 60, batch: 32, lr: 0.02 };
  var RUNS = {};
  function cfg(arch, act, sc) { return { act: act, res: arch === "res", scale: sc === "s" ? SC : 1 }; }
  function run(arch, act, sc) { var k = arch + act + sc; return RUNS[k] || (RUNS[k] = train(Object.assign({}, BASE, cfg(arch, act, sc)))); }
  var STARTS = {};
  function start(arch, act, sc) { var k = arch + act + sc; if (!STARTS[k]) { var o = Object.assign({}, BASE, cfg(arch, act, sc)); STARTS[k] = startStats(initNet(o), o); } return STARTS[k]; }

  /* ---------- formatting ---------- */
  function f(v, k) {
    if (!isFinite(v)) return "–";
    if (Math.abs(v) < 5e-13) return "0";
    var s = v.toFixed(k == null ? 4 : k);
    if (s.indexOf(".") >= 0) s = s.replace(/0+$/, "").replace(/\.$/, "");
    if (s === "-0") s = "0";
    return s;
  }
  function sup(e) { var m = { "-": "⁻", 0: "⁰", 1: "¹", 2: "²", 3: "³", 4: "⁴", 5: "⁵", 6: "⁶", 7: "⁷", 8: "⁸", 9: "⁹" }; return String(e).split("").map(function (c) { return m[c]; }).join(""); }
  function g3(v) { if (!isFinite(v)) return "–"; if (v === 0) return "0"; var e = Math.floor(Math.log10(Math.abs(v))); if (e < -2 || e > 3) return f(v / Math.pow(10, e), 2) + "×10" + sup(e); return f(v, Math.max(0, 2 - e)); }
  function gt(v) { if (v === 0) return "0"; var e = Math.floor(Math.log10(Math.abs(v))); if (e < -2 || e > 3) return f(v / Math.pow(10, e), 2) + "\\times 10^{" + e + "}"; return f(v, Math.max(0, 2 - e)); }
  function pct(v) { return f(100 * v, 1) + "%"; }
  function tbl(cols, rows) {
    return '<div class="st-wrap"><table class="st-tbl"><tr>' + cols.map(function (c) { return "<th>" + c + "</th>"; }).join("") + "</tr>" +
      rows.map(function (r) { return "<tr>" + r.map(function (c) { return "<td>" + c + "</td>"; }).join("") + "</tr>"; }).join("") + "</table></div>";
  }
  function vec(a, k) { return "(" + a.map(function (v) { return f(v, k == null ? 4 : k); }).join(",\\ ") + ")"; }

  /* ---------- layout ---------- */
  var TEAL = "#0e7490", INK = "#1f2933", MUTED = "#7b8794", RED = "#b42318", BLUE = "#1d4ed8", GREEN = "#16a34a", AMBER = "#d97706", PURPLE = "#7c3aed";
  var RCOL = { plaintanh1: RED, restanh1: GREEN, resrelu1: AMBER, resrelus: BLUE, plainrelu1: PURPLE };
  var RNAME = { plaintanh1: "plain, tanh", restanh1: "residual, tanh", resrelu1: "residual, ReLU, scale 1", resrelus: "residual, ReLU, scale 1/√20", plainrelu1: "plain, ReLU" };
  app.innerHTML =
    '<div id="rs-bar"></div>' +
    '<div class="rs-main">' +
    '  <div class="rs-plotbox"><svg id="rs-top" viewBox="0 0 420 320" role="img" aria-label="The block, the products of factors, the layer statistics or the loss curves"></svg>' +
    '    <div class="st-legend" id="rs-legend"></div>' +
    '    <svg id="rs-bot" viewBox="0 0 420 240" class="rs-bot" role="img" aria-label="Second plot"></svg></div>' +
    '  <div class="rs-exp"><div id="rs-card"></div></div>' +
    '</div>' +
    '<div class="st-sec"><h2>Train it yourself</h2>' +
    '  <p>Two spirals: 400 training points, 400 validation points. 20 hidden layers of width 16, SGD with momentum 0.9 and learning rate 0.02, batches of 32, 60 epochs. tanh layers start with Xavier weights, ReLU layers with He weights; biases start at 0. The lower plot shows, per hidden layer, the size of its output (teal) and of its weight gradient (red) at the start.</p>' +
    '  <div class="s2d-row"><span class="s2d-label">Network</span><select id="rs-arch"><option value="plain">plain: h ← f(h)</option><option value="res">residual: h ← h + f(h)</option></select>' +
    '    <span class="s2d-label">Activation</span><select id="rs-act"><option value="tanh">tanh</option><option value="relu">ReLU</option></select>' +
    '    <span class="s2d-label">Branch scale</span><select id="rs-sc"><option value="1">1</option><option value="s">1/√20</option></select></div>' +
    '  <div class="s2d-row"><button type="button" id="rs-train">Train</button><span id="rs-busy" class="rs-busy"></span></div>' +
    '  <div class="s2d-stats" id="rs-stat">Press Train.</div></div>';
  var top = app.querySelector("#rs-top"), bot = app.querySelector("#rs-bot"), card = app.querySelector("#rs-card");
  var NS = "http://www.w3.org/2000/svg";
  function el(tag, at, parent) { var e = document.createElementNS(NS, tag); for (var k in at) e.setAttribute(k, at[k]); parent.appendChild(e); return e; }
  function txt(x, y, s, at, parent) { var t = el("text", Object.assign({ x: x, y: y }, at || {}), parent); t.textContent = s; return t; }
  function clear(s) { while (s.firstChild) s.removeChild(s.firstChild); }
  function axes(svg, x0, x1, y0, y1, xl, yl, H) {
    H = H || 240; svg.setAttribute("viewBox", "0 0 420 " + H);
    var l = 50, r = 12, t = 12, b = 34, W = 420;
    var A = { X: function (v) { return l + (v - x0) / (x1 - x0) * (W - l - r); }, Y: function (v) { return H - b - (v - y0) / (y1 - y0) * (H - t - b); }, l: l, r: W - r, t: t, b: H - b };
    el("rect", { x: l, y: t, width: W - l - r, height: H - t - b, fill: "#fcfcfd", stroke: "#cbd2d9" }, svg);
    txt((l + W - r) / 2, H - 4, xl, { "text-anchor": "middle", "font-size": 11.5, fill: INK }, svg);
    txt(12, (t + H - b) / 2, yl, { "text-anchor": "middle", "font-size": 11.5, fill: INK, transform: "rotate(-90 12 " + (t + H - b) / 2 + ")" }, svg);
    return A;
  }
  function logTicks(svg, A, e0, e1) { var st = Math.max(1, Math.ceil((e1 - e0) / 6)); for (var e = e0; e <= e1; e += st) { el("line", { x1: A.l, x2: A.r, y1: A.Y(e), y2: A.Y(e), stroke: "#eef0f2" }, svg); txt(A.l - 4, A.Y(e) + 3.5, e === 0 ? "1" : e === 1 ? "10" : "10" + sup(e), { "text-anchor": "end", "font-size": 10, fill: MUTED }, svg); } }
  function logRange(vals) { vals = vals.filter(function (v) { return v > 0 && isFinite(v); }); var e0 = Math.floor(Math.log10(Math.min.apply(null, vals))), e1 = Math.ceil(Math.log10(Math.max.apply(null, vals))); if (e1 - e0 < 2) { e0--; e1++; } return [e0, e1]; }
  function line(svg, A, pts, col, dash) { var d = "", pen = false; pts.forEach(function (p) { if (!isFinite(p[1])) { pen = false; return; } d += (pen ? "L" : "M") + A.X(p[0]).toFixed(1) + "," + A.Y(p[1]).toFixed(1); pen = true; }); el("path", { d: d, fill: "none", stroke: col, "stroke-width": 2, "stroke-dasharray": dash || "" }, svg); }

  /* ---------- top pictures ---------- */
  function drawBlock(sh) {               // the residual block with its numbers
    clear(top); top.setAttribute("viewBox", "0 0 420 320");
    el("rect", { x: 0, y: 0, width: 420, height: 320, fill: "#fcfcfd" }, top);
    var defs = el("defs", {}, top), mk = el("marker", { id: "rs-a", viewBox: "0 0 10 10", refX: 9, refY: 5, markerWidth: 6, markerHeight: 6, orient: "auto-start-reverse" }, defs); el("path", { d: "M0,0 L10,5 L0,10 z", fill: MUTED }, mk);
    var mk2 = el("marker", { id: "rs-g", viewBox: "0 0 10 10", refX: 9, refY: 5, markerWidth: 6, markerHeight: 6, orient: "auto-start-reverse" }, defs); el("path", { d: "M0,0 L10,5 L0,10 z", fill: GREEN }, mk2);
    var B = blockHand(), back = sh.back;
    function box(x, y, w, h, t1, t2, col) { el("rect", { x: x, y: y, width: w, height: h, rx: 8, fill: "#fff", stroke: col || INK, "stroke-width": 1.6 }, top); txt(x + w / 2, y + h / 2 - (t2 ? 3 : -4), t1, { "text-anchor": "middle", "font-size": 12, fill: col || INK, "font-weight": 700 }, top); if (t2) txt(x + w / 2, y + h / 2 + 13, t2, { "text-anchor": "middle", "font-size": 10.5, fill: MUTED }, top); }
    function arr(x1, y1, x2, y2, col, m) { el("line", { x1: x1, y1: y1, x2: x2, y2: y2, stroke: col || MUTED, "stroke-width": 2, "marker-end": "url(#" + (m || "rs-a") + ")" }, top); }
    box(10, 190, 90, 50, "h", "(" + f(H0[0]) + ", " + f(H0[1]) + ")");
    box(140, 190, 110, 50, "u = Wh + b", "(" + f(B.u[0], 3) + ", " + f(B.u[1], 3) + ")");
    box(140, 260, 110, 50, "f = tanh(u)", "(" + f(B.f[0], 3) + ", " + f(B.f[1], 3) + ")");
    el("circle", { cx: 300, cy: 215, r: 16, fill: "#fff", stroke: GREEN, "stroke-width": 2 }, top); txt(300, 221, "+", { "text-anchor": "middle", "font-size": 18, fill: GREEN, "font-weight": 700 }, top);
    box(335, 190, 80, 50, "h + f", "(" + f(B.out[0], 3) + ", " + f(B.out[1], 3) + ")", GREEN);
    arr(100, 215, 138, 215); arr(195, 240, 195, 258); arr(250, 285, 292, 228);
    el("path", { d: "M55,190 C55,110 300,110 300,197", fill: "none", stroke: GREEN, "stroke-width": 2.4, "marker-end": "url(#rs-g)" }, top);
    txt(178, 118, "identity shortcut: h is added unchanged", { "text-anchor": "middle", "font-size": 11, fill: GREEN, class: "rs-lab" }, top);
    arr(316, 215, 333, 215);
    txt(210, 30, back ? "backward: ∂L/∂h = g + Jᵀg" : "forward: h → h + tanh(Wh + b)", { "text-anchor": "middle", "font-size": 13, fill: INK, "font-weight": 700 }, top);
    if (back) {
      txt(210, 54, "g = ∂L/∂(h + f) = (" + f(GH[0]) + ", " + f(GH[1]) + ")", { "text-anchor": "middle", "font-size": 11.5, fill: MUTED }, top);
      txt(210, 74, "plain: Jᵀg = (" + f(B.plain[0], 3) + ", " + f(B.plain[1], 3) + ")   residual: (" + f(B.resid[0], 3) + ", " + f(B.resid[1], 3) + ")", { "text-anchor": "middle", "font-size": 11.5, fill: INK }, top);
    } else txt(210, 54, "a plain layer would output only f", { "text-anchor": "middle", "font-size": 11.5, fill: MUTED }, top);
  }
  function drawProduct(sh) {             // plain a^L and residual (1 + a)^L on a log scale
    clear(top);
    var a = sh.a, pts = []; for (var L = 0; L <= 19; L++) pts.push([L, Math.pow(Math.abs(a), L), Math.pow(Math.abs(1 + a), L)]);
    var rg = logRange(pts.map(function (p) { return p[1]; }).concat(pts.map(function (p) { return p[2]; })));
    var A = axes(top, 0, 19, rg[0], rg[1], "number of blocks L", "|factor| (log scale)", 320);
    logTicks(top, A, rg[0], rg[1]);
    [0, 5, 10, 15, 19].forEach(function (v) { txt(A.X(v), A.b + 13, v, { "text-anchor": "middle", "font-size": 10, fill: MUTED }, top); });
    line(top, A, pts.map(function (p) { return [p[0], Math.log10(p[1])]; }), RED);
    line(top, A, pts.map(function (p) { return [p[0], Math.log10(p[2])]; }), GREEN);
  }
  function drawLayers(sh) {              // per hidden layer at initialisation: size of the output, one line per network
    clear(top);
    var series = sh.keys.map(function (k) { var p = k.split("|"); return { k: p.join(""), v: start(p[0], p[1], p[2]).map(function (q) { return q[sh.key]; }) }; });
    var rg = logRange([].concat.apply([], series.map(function (q) { return q.v; })));
    var A = axes(top, 0.5, DEPTH + 0.5, rg[0], rg[1], "hidden layer (at the start)", sh.key === "rms" ? "size of the output (rms)" : "spread across inputs", 320);
    logTicks(top, A, rg[0], rg[1]);
    [1, 5, 10, 15, 20].forEach(function (v) { txt(A.X(v), A.b + 13, v, { "text-anchor": "middle", "font-size": 10, fill: MUTED }, top); });
    series.forEach(function (q) { line(top, A, q.v.map(function (v, i) { return [i + 1, Math.log10(v)]; }), RCOL[q.k]); q.v.forEach(function (v, i) { el("circle", { cx: A.X(i + 1), cy: A.Y(Math.log10(v)), r: 2.4, fill: RCOL[q.k] }, top); }); });
  }
  function drawCurves(sh) {
    clear(top);
    var E = 60, ym = sh.ymax || 1, A = axes(top, 0, E, 0, ym, "epoch", "validation loss", 320);
    [0, 15, 30, 45, 60].forEach(function (v) { txt(A.X(v), A.b + 13, v, { "text-anchor": "middle", "font-size": 10, fill: MUTED }, top); });
    for (var q = 0; q <= ym + 1e-9; q += 0.25) { el("line", { x1: A.l, x2: A.r, y1: A.Y(q), y2: A.Y(q), stroke: "#eef0f2" }, top); txt(A.l - 4, A.Y(q) + 3.5, f(q, 2), { "text-anchor": "end", "font-size": 10, fill: MUTED }, top); }
    el("line", { x1: A.l, x2: A.r, y1: A.Y(Math.LN2), y2: A.Y(Math.LN2), stroke: MUTED, "stroke-dasharray": "4 3" }, top);
    txt(A.r - 4, A.Y(Math.LN2) - 5, "ln 2 = 0.693: always 50%", { "text-anchor": "end", "font-size": 10, fill: MUTED, class: "rs-lab" }, top);
    sh.runs.forEach(function (R) {
      line(top, A, R.hist.map(function (h) { return [h.ep, Math.min(ym, h.vl)]; }), R.col);
      if (R.diverged) { var lastOk = R.hist.filter(function (h) { return isFinite(h.vl); }).length; txt(A.X(Math.max(lastOk, 2)) + 6, A.t + 24, "diverged (NaN) in epoch " + lastOk, { "font-size": 11, fill: R.col, "font-weight": 700, class: "rs-lab" }, top); }
    });
  }

  /* ---------- bottom pictures ---------- */
  function drawBot(sh) {
    clear(bot); var s = sh.bot; if (!s) { bot.style.display = "none"; return; } bot.style.display = "";
    var A;
    if (s.type === "paths") {            // contribution of the paths of length k: C(19, k) a^k
      var a = s.a, v = []; for (var k = 0; k <= 19; k++) v.push(binom(19, k) * Math.pow(Math.abs(a), k));
      var mx = Math.max.apply(null, v);
      A = axes(bot, -0.5, 19.5, 0, mx * 1.1, "path length k (number of branches passed)", "C(19, k)·|a|ᵏ");
      v.forEach(function (q, k) { var y = A.Y(q); el("rect", { x: A.X(k) - 6, y: y, width: 12, height: Math.max(0.6, A.b - y), fill: GREEN, opacity: 0.8 }, bot); });
      [0, 5, 10, 15, 19].forEach(function (q) { txt(A.X(q), A.b + 13, q, { "text-anchor": "middle", "font-size": 10, fill: MUTED }, bot); });
    } else if (s.type === "grad") {      // weight-gradient norm per layer at the start
      var series = s.keys.map(function (k) { var p = k.split("|"); return { k: p.join(""), v: start(p[0], p[1], p[2]).map(function (q) { return q.g; }) }; });
      var rg = logRange([].concat.apply([], series.map(function (q) { return q.v; })));
      A = axes(bot, 0.5, DEPTH + 0.5, rg[0], rg[1], "hidden layer (at the start)", "‖∂L/∂W‖");
      logTicks(bot, A, rg[0], rg[1]);
      [1, 5, 10, 15, 20].forEach(function (q) { txt(A.X(q), A.b + 13, q, { "text-anchor": "middle", "font-size": 10, fill: MUTED }, bot); });
      series.forEach(function (q) { line(bot, A, q.v.map(function (v, i) { return [i + 1, Math.log10(v)]; }), RCOL[q.k]); });
    } else if (s.type === "spread") {    // spread of layer 20 across the validation inputs, per epoch
      var vals = []; s.runs.forEach(function (R) { R.hist.forEach(function (h) { if (h.spread > 0 && isFinite(h.spread)) vals.push(h.spread); }); });
      var rg2 = logRange(vals);
      A = axes(bot, 0, 60, rg2[0], rg2[1], "epoch", "spread of layer 20");
      logTicks(bot, A, rg2[0], rg2[1]);
      [0, 15, 30, 45, 60].forEach(function (q) { txt(A.X(q), A.b + 13, q, { "text-anchor": "middle", "font-size": 10, fill: MUTED }, bot); });
      s.runs.forEach(function (R) { line(bot, A, R.hist.map(function (h) { return [h.ep, h.spread > 0 ? Math.log10(h.spread) : NaN]; }), R.col); });
    } else if (s.type === "bars") {      // start statistics of one network: output size (teal) and gradient norm (red) per layer
      var st = s.stats, vv = st.map(function (q) { return q.g; }).concat(st.map(function (q) { return q.rms; }));
      var rg3 = logRange(vv);
      A = axes(bot, 0.5, DEPTH + 0.5, rg3[0], rg3[1], "hidden layer (at the start)", "log scale");
      logTicks(bot, A, rg3[0], rg3[1]);
      var bw = (A.r - A.l) / DEPTH * 0.36;
      st.forEach(function (q, i) { [[q.rms, TEAL, -1], [q.g, RED, 1]].forEach(function (b) { if (!(b[0] > 0) || !isFinite(b[0])) return; var y = A.Y(Math.max(rg3[0], Math.log10(b[0]))); el("rect", { x: A.X(i + 1) + (b[2] < 0 ? -bw : 0), y: y, width: bw, height: Math.max(0.5, A.b - y), fill: b[1], opacity: 0.8 }, bot); }); if ((i + 1) % 5 === 0 || i === 0) txt(A.X(i + 1), A.b + 13, i + 1, { "text-anchor": "middle", "font-size": 10, fill: MUTED }, bot); });
    }
  }
  function draw() {
    var sh = show;
    if (sh.block) drawBlock(sh.block); else if (sh.product) drawProduct(sh.product); else if (sh.layers) drawLayers(sh.layers); else if (sh.curves) drawCurves(sh.curves);
    drawBot(sh);
    app.querySelector("#rs-legend").innerHTML = (sh.legend || []).map(function (q) { return '<span><i style="background:' + q[0] + '"></i>' + q[1] + "</span>"; }).join("");
  }

  /* ---------- the steps ---------- */
  var pA = 0.05, sKey = "relu", READY = false;
  function getSteps() {
    var st = [], B = blockHand();
    // ---------------- 1 · one block ----------------
    st.push({ phase: "o", title: "One residual block, by hand",
      text: "A plain layer replaces its input: $h \\leftarrow f(h)$. A <b>residual block</b> adds a correction to it: $h \\leftarrow h + f(h)$, where the branch $f$ is a small network, here one linear layer and tanh. Take a hidden vector of width 2, $h = (1, -0.5)$, the weights $W = \\begin{pmatrix} 0.8 & -0.6 \\\\ 0.4 & 0.9 \\end{pmatrix}$ and the bias $b = (0.1, -0.2)$. The branch computes $u = Wh + b$ and $f = \\tanh u$; the block outputs $h + f$. The input reaches the output twice: once through the branch and once unchanged along the <b>identity shortcut</b> (green). If the branch outputs 0, the block is exactly the identity, so adding a block can never force the network to lose what it already has.",
      tex: ["u = Wh + b = " + vec(B.u, 4), "f = \\tanh u = " + vec(B.f, 4), "h + f = " + vec(B.out, 4) + " \\quad (\\text{plain: } f)"],
      show: { block: { back: false } } });
    var Jt = "\\begin{pmatrix} " + f(B.J[0][0], 4) + " & " + f(B.J[0][1], 4) + " \\\\ " + f(B.J[1][0], 4) + " & " + f(B.J[1][1], 4) + " \\end{pmatrix}";
    st.push({ phase: "o", title: "The backward pass through one block",
      text: "Backpropagation needs the Jacobian of the block, the matrix of $\\partial(\\text{output}_i)/\\partial h_k$. For the branch it is $J = \\operatorname{diag}(1 - f^2)\\,W$: each row of $W$ multiplied by the slope of tanh at that unit. For the residual block it is $I + J$, because the shortcut contributes the identity matrix. Suppose the layers above send back $g = \\partial L/\\partial(h + f) = (0.5, 1)$. A plain layer passes back only $J^\\top g$, which depends on the slopes and can be small. The residual block passes back $g + J^\\top g$: the gradient from above arrives <b>unchanged</b>, plus the branch's correction.",
      tex: ["J = \\operatorname{diag}(1 - f^2)\\,W = " + Jt, "\\text{plain: } \\tfrac{\\partial L}{\\partial h} = J^\\top g = " + vec(B.plain, 4), "\\text{residual: } \\tfrac{\\partial L}{\\partial h} = (I + J)^\\top g = g + J^\\top g = " + vec(B.resid, 4)],
      show: { block: { back: true } } });
    // ---------------- 2 · many blocks ----------------
    var p19 = Math.pow(pA, 19), r19 = Math.pow(1 + pA, 19);
    st.push({ phase: "m", title: "Twenty layers multiply twenty factors",
      text: "Through many layers the chain rule multiplies the Jacobians. To see what that does, pretend each one is a single number $a$. A plain stack of 19 layers multiplies the gradient by $a^{19}$; a residual stack by $(1 + a)^{19}$. With a small branch, $a = 0.05$, the plain product is $" + gt(Math.pow(0.05, 19)) + "$: the gradient is gone. The residual product is $1.05^{19} = " + f(Math.pow(1.05, 19), 2) + "$, close to $e^{19 \\times 0.05} = e^{0.95}$: neither vanishing nor exploding. The identity does not guarantee everything: with $a = 0.5$ the residual product grows to $" + gt(Math.pow(1.5, 19)) + "$, and with $a = -0.5$ it shrinks like the plain one. Residual networks work best when every branch makes a <b>small</b> correction. Choose $a$ with the buttons.",
      tex: ["\\text{plain: } \\prod_{l=1}^{19} a = a^{19} = " + gt(p19), "\\text{residual: } \\prod_{l=1}^{19} (1 + a) = " + gt(r19) + " \\approx e^{19a} = " + gt(Math.exp(19 * pA))],
      html: '<div class="rs-btns">' + [0.05, 0.5, -0.5].map(function (q) { return '<button type="button" data-pa="' + q + '"' + (q === pA ? ' class="on"' : "") + ">a = " + q + "</button>"; }).join("") + "</div>" + tbl(["blocks L", "plain aᴸ", "residual (1 + a)ᴸ"], [1, 5, 10, 19].map(function (L) { return [L, g3(Math.pow(pA, L)), g3(Math.pow(1 + pA, L))]; })),
      show: { product: { a: pA }, legend: [[RED, "plain aᴸ"], [GREEN, "residual (1 + a)ᴸ"]] } });
    st.push({ phase: "m", title: "2¹⁹ paths through the network",
      text: "Multiplying out the residual product shows where the gradient goes. Every factor $(I + J_l)$ offers two choices: skip block $l$ (take $I$) or pass through its branch (take $J_l$). The product is the sum over all $2^{19} = 524{,}288$ ways to choose, and each term is a <b>path</b> through some of the branches. There are $\\binom{19}{k}$ paths through exactly $k$ branches. The shortest one, through no branch at all, is the identity: it carries the gradient from the loss straight to the first layer. Plain networks have only the single longest path. The bars show how much the paths of each length contribute in the scalar picture, $\\binom{19}{k}|a|^k$: with small branches the short paths carry most of the gradient, so a deep residual network behaves in part like an ensemble of shallower networks (Veit et al., 2016).",
      tex: ["\\prod_{l=1}^{19}(I + J_l) = I + \\sum_{l} J_l + \\sum_{l < m} J_m J_l + \\dots + J_{19}\\cdots J_1", "\\#\\text{paths through } k \\text{ branches} = \\binom{19}{k}, \\qquad \\sum_{k=0}^{19}\\binom{19}{k} = 2^{19}"],
      html: '<div class="rs-btns">' + [0.05, 0.5].map(function (q) { return '<button type="button" data-pa="' + q + '"' + (q === pA ? ' class="on"' : "") + ">a = " + q + "</button>"; }).join("") + "</div>",
      show: { product: { a: pA }, bot: { type: "paths", a: pA }, legend: [[GREEN, "contribution of the paths of length k"]] } });
    var Sp = start("plain", "tanh", "1"), Sr = start("res", "tanh", "1");
    st.push({ phase: "m", title: "The real 20-layer network at the start",
      text: "Now a real network: 20 hidden layers of width 16 with tanh and Xavier weights, 400 points of two spirals. In the plain network the size of the outputs shrinks from " + f(Sp[0].rms, 3) + " in layer 1 to " + f(Sp[DEPTH - 1].rms, 4) + " in layer 20: every tanh layer with Xavier weights passes on a little less, and twenty of them add up. In the residual network the shortcut keeps the input and every branch adds to it, so the size grows to " + f(Sr[DEPTH - 1].rms, 2) + ". The lower plot shows the gradient of every layer's weights. The plain network's gradients are small everywhere (" + g3(Sp[0].g) + " in layer 1); the residual network's are about " + Math.round(Sr[0].g / Sp[0].g / 10) * 10 + " times larger (" + g3(Sr[0].g) + " in layer 1) and larger in the early layers than in the late ones (" + g3(Sr[DEPTH - 1].g) + " in layer 20): the early layers receive the gradient along the most paths.",
      tex: ["\\text{size of layer 20: plain } " + f(Sp[DEPTH - 1].rms, 4) + ", \\ \\text{residual } " + f(Sr[DEPTH - 1].rms, 2), "\\|\\partial L/\\partial W_1\\|:\\ \\text{plain } " + gt(Sp[0].g) + ", \\ \\text{residual } " + gt(Sr[0].g)],
      show: { layers: { key: "rms", keys: ["plain|tanh|1", "res|tanh|1"] }, bot: { type: "grad", keys: ["plain|tanh|1", "res|tanh|1"] }, legend: [[RED, "plain, tanh"], [GREEN, "residual, tanh"]] } });
    // ---------------- 3 · signal size ----------------
    st.push({ phase: "s", title: "The residual sum adds up the variance",
      text: "The forward pass has a price. Unrolled, the residual network computes $h_{20} = h_1 + f_2 + f_3 + \\dots + f_{20}$: every branch adds to the trunk and nothing ever removes anything. The mean square grows by the branch's mean square plus twice the correlation with the trunk in every block. With tanh every $f_l$ is at most 1 in size, so the growth is gradual: in the plot the mean square of the residual tanh network rises from " + f(Sr[0].rms * Sr[0].rms, 3) + " to " + f(Sr[DEPTH - 1].rms * Sr[DEPTH - 1].rms, 2) + " over 19 blocks, about " + f((Sr[DEPTH - 1].rms * Sr[DEPTH - 1].rms - Sr[0].rms * Sr[0].rms) / 19, 2) + " per block. That is harmless here, but in a network with hundreds of blocks the trunk would become very large compared with each branch.",
      tex: ["h_{20} = h_1 + \\sum_{l=2}^{20} f_l(h_{l-1})", "\\mathbb E\\|h_{l+1}\\|^2 = \\mathbb E\\|h_l\\|^2 + 2\\,\\mathbb E[h_l^\\top f_l] + \\mathbb E\\|f_l\\|^2"],
      show: { layers: { key: "rms", keys: ["plain|tanh|1", "res|tanh|1"] }, bot: { type: "grad", keys: ["plain|tanh|1", "res|tanh|1"] }, legend: [[RED, "plain, tanh"], [GREEN, "residual, tanh"]] } });
    var R1 = start("res", "relu", "1"), Rs = start("res", "relu", "s"), fac1 = Math.pow(R1[DEPTH - 1].rms / R1[0].rms, 2 / 19), facs = Math.pow(Rs[DEPTH - 1].rms / Rs[0].rms, 2 / 19);
    st.push({ phase: "s", title: "ReLU branches: a factor per block",
      text: "With ReLU and He weights it is worse. He weights make each branch about as large as its input, $\\mathbb E\\|f_l\\|^2 \\approx \\mathbb E\\|h_l\\|^2$, and because ReLU outputs and the trunk are both non-negative, the cross term is positive too. Writing $\\rho = \\mathbb E[h^\\top f]/\\mathbb E\\|h\\|^2$ and $c = \\mathbb E\\|f\\|^2/\\mathbb E\\|h\\|^2$, the mean square is then multiplied by a factor $1 + 2\\rho + c$ in every block, not increased by a constant: measured, " + f(fac1, 2) + " per block on average, so the size of the outputs grows from " + f(R1[0].rms, 3) + " to " + g3(R1[DEPTH - 1].rms) + " in layer 20. The fix is to make each branch small: multiply it by $\\alpha = 1/\\sqrt{20} = 0.224$. The factor per block becomes " + f(facs, 2) + " and layer 20 has size " + f(Rs[DEPTH - 1].rms, 2) + ". Real networks do the same with a normalisation layer in every block or with branches whose last layer starts at zero, so that every block starts as the identity.",
      tex: ["\\mathbb E\\|h + \\alpha f\\|^2 = \\mathbb E\\|h\\|^2\\,\\big(1 + 2\\alpha\\rho + \\alpha^2 c\\big)", "\\alpha = 1:\\ \\text{factor } " + f(fac1, 2) + ", \\quad \\alpha = \\tfrac{1}{\\sqrt{20}}:\\ \\text{factor } " + f(facs, 2), "\\text{layer 20: } " + gt(R1[DEPTH - 1].rms) + " \\ \\text{vs.}\\ " + f(Rs[DEPTH - 1].rms, 2)],
      show: { layers: { key: "rms", keys: ["res|relu|1", "res|relu|s", "res|tanh|1"] }, bot: { type: "grad", keys: ["res|relu|1", "res|relu|s"] }, legend: [[AMBER, "residual, ReLU, scale 1"], [BLUE, "residual, ReLU, scale 1/√20"], [GREEN, "residual, tanh"]] } });
    // ---------------- 4 · training ----------------
    if (!READY) {
      ["Training: plain against residual", "Training: ReLU branches", "Residual connections in practice"].forEach(function (t) { st.push({ phase: "t", title: t, text: "Training four networks in your browser (a few seconds)…", show: { layers: { key: "rms", keys: ["plain|tanh|1", "res|tanh|1"] } } }); });
      return st;
    }
    var P = run("plain", "tanh", "1"), Rr = run("res", "tanh", "1");
    var peak = P.hist.slice(1, 15).reduce(function (b, q) { return q.vl < b.vl ? q : b; });
    var colEp = P.hist.filter(function (q) { return q.ep > peak.ep && q.spread < 0.01; })[0];
    st.push({ phase: "t", title: "Training: plain against residual",
      text: "Both 20-layer tanh networks are trained for 60 epochs with SGD (momentum 0.9, learning rate 0.02). The residual network learns the spirals: validation loss " + f(Rr.hist[10].vl, 3) + " after 10 epochs and " + f(Rr.hist[60].vl, 3) + " after 60 (accuracy " + pct(Rr.hist[60].va) + "). The plain network first learns a little (best " + f(peak.vl, 3) + " at epoch " + peak.ep + "), then " + (colEp ? "collapses around epoch " + colEp.ep : "collapses") + " and stays at $\\ln 2$. The lower plot shows why: the spread of layer 20 across the validation inputs, the mean over its units of the standard deviation over the inputs. In the plain network it drops to about " + g3(P.hist[60].spread) + ": all inputs arrive at nearly the same point, so the output no longer depends on the input. Twenty tanh layers can contract the whole input space, and once they have, the gradient to the early layers is a product of twenty small Jacobians and cannot bring them back. The residual network carries its input along the shortcuts, and its spread stays near " + f(Rr.hist[60].spread, 2) + ". Its loss curve has a few spikes: with momentum 0.9 a learning rate of 0.02 is on the edge, some updates overshoot, and each time the network recovers within a few epochs.",
      tex: ["L_{\\text{val}},\\ \\text{epoch 60: plain } " + f(P.hist[60].vl, 3) + ", \\ \\text{residual } " + f(Rr.hist[60].vl, 3), "\\text{spread of layer 20, epoch 60: } " + gt(P.hist[60].spread) + " \\ \\text{vs.}\\ " + f(Rr.hist[60].spread, 2)],
      show: { curves: { ymax: 1, runs: [{ hist: P.hist, col: RED }, { hist: Rr.hist, col: GREEN }] }, bot: { type: "spread", runs: [{ hist: P.hist, col: RED }, { hist: Rr.hist, col: GREEN }] }, legend: [[RED, "plain, tanh"], [GREEN, "residual, tanh"], [MUTED, "below: spread of layer 20"]] } });
    var Q1 = run("res", "relu", "1"), Qs = run("res", "relu", "s"), lastOk = Q1.hist.filter(function (h) { return isFinite(h.vl); }).length - 1;
    st.push({ phase: "t", title: "Training: ReLU branches",
      text: "The residual ReLU network with branches of full size starts with outputs of size " + g3(R1[DEPTH - 1].rms) + " in layer 20, huge logits and gradients of up to " + g3(Math.max.apply(null, R1.map(function (q) { return q.g; }))) + ". " + (Q1.diverged ? "The first updates throw the weights so far that the numbers overflow: the loss becomes NaN (not a number) during epoch " + (lastOk + 1) + "." : "Training does not recover: final validation loss " + f(Q1.hist[60].vl, 3) + ".") + " With the branches scaled by $1/\\sqrt{20}$ the same network trains to a validation loss of " + f(Qs.hist[60].vl, 3) + " (accuracy " + pct(Qs.hist[60].va) + "). The shortcuts make depth possible, but only if every block starts as a small correction.",
      tex: ["\\alpha = 1:\\ " + (Q1.diverged ? "\\text{diverged}" : f(Q1.hist[60].vl, 3)) + ", \\qquad \\alpha = \\tfrac{1}{\\sqrt{20}}:\\ L_{\\text{val}} = " + f(Qs.hist[60].vl, 3)],
      show: { curves: { ymax: 1, runs: [{ hist: Q1.hist, col: AMBER, diverged: Q1.diverged }, { hist: Qs.hist, col: BLUE }] }, bot: { type: "bars", stats: sKey === "relu" ? R1 : Rs }, legend: [[AMBER, "scale 1"], [BLUE, "scale 1/√20"], [TEAL, "bars: output size at the start"], [RED, "bars: gradient size"]] },
      html: '<div class="rs-btns">bars for: <button type="button" data-sk="relu"' + (sKey === "relu" ? ' class="on"' : "") + '>scale 1</button><button type="button" data-sk="s"' + (sKey === "s" ? ' class="on"' : "") + ">scale 1/√20</button></div>" });
    st.push({ phase: "t", title: "Residual connections in practice",
      text: "He et al. (2016) trained networks with 152 layers on ImageNet this way; plain networks of that depth had a <i>higher training error</i> than shallower ones, an optimisation failure, not overfitting. A ResNet block has two convolution layers with BatchNorm (E4.8) in its branch, and the shortcut is the identity wherever the shapes allow. Where the width or the resolution changes, the shortcut becomes a $1 \\times 1$ convolution that maps the input to the new shape. A common trick initialises the last BatchNorm's $\\gamma$ in every branch to 0, so that every block starts as the identity. Transformers are built the same way: every attention and every feed-forward layer sits in the branch of a residual connection, with a normalisation layer in every block. Under <i>Train it yourself</i> you can try every combination.",
      html: '<pre class="rs-code">class Block(nn.Module):\n    def __init__(self, c):\n        super().__init__()\n        self.f = nn.Sequential(\n            nn.Conv2d(c, c, 3, padding=1, bias=False), nn.BatchNorm2d(c), nn.ReLU(),\n            nn.Conv2d(c, c, 3, padding=1, bias=False), nn.BatchNorm2d(c))\n        nn.init.zeros_(self.f[-1].weight)    # gamma = 0: the block starts as the identity\n    def forward(self, x):\n        return torch.relu(x + self.f(x))</pre>',
      show: { curves: { ymax: 1, runs: [{ hist: P.hist, col: RED }, { hist: Rr.hist, col: GREEN }, { hist: Qs.hist, col: BLUE }] }, bot: { type: "spread", runs: [{ hist: P.hist, col: RED }, { hist: Rr.hist, col: GREEN }, { hist: Qs.hist, col: BLUE }] }, legend: [[RED, "plain, tanh"], [GREEN, "residual, tanh"], [BLUE, "residual, ReLU, 1/√20"]] } });
    return st;
  }

  /* ---------- "Train it yourself" ---------- */
  var T = { arch: "res", act: "tanh", sc: "1" };
  if (hash.arch === "plain" || hash.arch === "res") T.arch = hash.arch;
  if (hash.act === "tanh" || hash.act === "relu") T.act = hash.act;
  if (hash.scale === "1" || hash.scale === "s") T.sc = hash.scale;
  function syncT() { app.querySelector("#rs-arch").value = T.arch; app.querySelector("#rs-act").value = T.act; app.querySelector("#rs-sc").value = T.sc; }
  function doTrain() {
    app.querySelector("#rs-busy").textContent = "training…";
    setTimeout(function () {
      var sc = T.arch === "plain" ? "1" : T.sc, Rr = run(T.arch, T.act, sc), h = Rr.hist[Rr.hist.length - 1], S = start(T.arch, T.act, sc);
      app.querySelector("#rs-busy").textContent = "";
      app.querySelector("#rs-stat").innerHTML = (T.arch === "res" ? "Residual" : "Plain") + ", " + T.act + (T.arch === "res" ? ", branch scale " + (sc === "s" ? "1/√20" : "1") : "") + ".<br>At the start: size of layer 20 <b>" + g3(S[DEPTH - 1].rms) + "</b>, gradient of layer 1 " + g3(S[0].g) + ". " +
        (Rr.diverged ? "Training <b>diverged</b> (the loss became NaN)." : "After 10 epochs: validation loss " + f(Rr.hist[10].vl, 3) + ". After 60: <b>" + f(h.vl, 3) + "</b>, accuracy <b>" + pct(h.va) + "</b>; spread of layer 20 " + g3(h.spread) + ".");
      show = { curves: { ymax: 1, runs: [{ hist: Rr.hist, col: GREEN, diverged: Rr.diverged }] }, bot: { type: "bars", stats: S }, legend: [[GREEN, "your run"], [TEAL, "bars: output size at the start"], [RED, "bars: gradient size at the start"]] };
      draw();
    }, 30);
  }
  ["arch", "act", "sc"].forEach(function (k) { app.querySelector("#rs-" + k).addEventListener("change", function () { T[k] = this.value; }); });
  app.querySelector("#rs-train").addEventListener("click", doTrain);
  card.addEventListener("click", function (ev) {
    var b;
    if ((b = ev.target.closest("[data-pa]"))) { pA = parseFloat(b.getAttribute("data-pa")); stepper.refresh(); return; }
    if ((b = ev.target.closest("[data-sk]"))) { sKey = b.getAttribute("data-sk"); stepper.refresh(); }
  });

  var show = {};
  var stepper = Stepper({
    bar: app.querySelector("#rs-bar"), card: card,
    phases: [{ key: "o", label: "1 · One block" }, { key: "m", label: "2 · Many blocks" }, { key: "s", label: "3 · Signal size" }, { key: "t", label: "4 · Training" }],
    getSteps: getSteps,
    onStep: function (i, s) { show = s.show || {}; draw(); },
    playMs: 7000,
  });
  syncT();
  (function queue(k) {                  // train the four runs one by one, so the page stays responsive
    var L = [["plain", "tanh", "1"], ["res", "tanh", "1"], ["res", "relu", "1"], ["res", "relu", "s"]];
    if (k === L.length) { READY = true; stepper.refresh(); return; }
    setTimeout(function () { run(L[k][0], L[k][1], L[k][2]); queue(k + 1); }, k ? 20 : 150);
  })(0);
  window.ResidApi = { blockHand: blockHand, binom: binom, makeSpirals: makeSpirals, initNet: initNet, fwd: fwd, grads: grads, train: train, run: run, start: start, startStats: startStats, TR: TR, VA: VA, TRA: TRA, SC: SC,
    steps: function () { return getSteps(); }, stepper: function () { return stepper; } };
}
