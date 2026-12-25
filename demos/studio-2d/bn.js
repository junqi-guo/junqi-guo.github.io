/* Batch normalisation and layer normalisation, step by step. Part 1: BatchNorm of one feature by hand (z = 1, 3, 4, 8),
 * a batch of 4 examples × 3 features normalised per column (BatchNorm) and per row (LayerNorm). Part 2: why it helps:
 * scale invariance (BN(a·z) = BN(z), the gradient shrinks by 1/a). Part 3: the backward pass by hand, three paths through
 * μ and σ², and its properties. Part 4: running statistics and evaluation mode, and real training of an 8-layer ReLU
 * network on two spirals without normalisation, with BatchNorm and with LayerNorm at learning rates 0.3 and 0.01.
 * Self-written for the Hands-on AI & STEM Teaching Studio. Licence: MIT.
 * demo-builds/check_bn.py repeats the hand examples in NumPy and checks the layers, gradients and training runs against PyTorch.
 * URL hash: #step=N; for "Train it yourself": #norm=none|bn|ln, #lr=0.01|0.03|0.1|0.3.
 */
function BnDemo() {
  "use strict";
  var U = window.StepperUtil;
  var app = document.getElementById("app");
  var hash = U.readHash();

  /* ---------- random numbers ---------- */
  function lcg(seed) { var s = seed >>> 0; return function () { s = (s * 1664525 + 1013904223) >>> 0; return s / 4294967296; }; }
  function normal(r) { var u1 = r(), u2 = r(); return Math.sqrt(-2 * Math.log(1 - u1)) * Math.cos(2 * Math.PI * u2); }
  var EPS = 1e-5;

  /* ---------- part 1-3: hand examples ---------- */
  var ZH = [1, 3, 4, 8], GAM = 2, BET = 0.5, GH = [0.5, -1, 0.25, 0.75];
  function mean(a) { var s = 0; for (var i = 0; i < a.length; i++) s += a[i]; return s / a.length; }
  function bnHand(z, gam, bet, G) {      // forward and backward of one BatchNorm feature over a batch
    var B = z.length, mu = mean(z), v = mean(z.map(function (x) { return (x - mu) * (x - mu); })), s = 1 / Math.sqrt(v + EPS);
    var xh = z.map(function (x) { return (x - mu) * s; }), y = xh.map(function (q) { return gam * q + bet; });
    var out = { B: B, mu: mu, v: v, s: s, xh: xh, y: y };
    if (G) {
      var Gh = G.map(function (g) { return g * gam; }), mG = mean(Gh), mGx = mean(Gh.map(function (g, i) { return g * xh[i]; }));
      out.Gh = Gh; out.mG = mG; out.mGx = mGx;
      out.direct = Gh.map(function (g) { return g * s; });
      out.viaMu = Gh.map(function () { return -mG * s; });
      out.viaVar = xh.map(function (q) { return -q * mGx * s; });
      out.dz = Gh.map(function (g, i) { return s * (g - mG - xh[i] * mGx); });
      out.dgam = G.reduce(function (a, g, i) { return a + g * xh[i]; }, 0); out.dbet = G.reduce(function (a, g) { return a + g; }, 0);
      out.dvar = Gh.reduce(function (a, g, i) { return a + g * (z[i] - mu); }, 0) * -0.5 * Math.pow(v + EPS, -1.5);
      out.dmu = -s * Gh.reduce(function (a, g) { return a + g; }, 0);
    }
    return out;
  }
  var ZM = [[1, 10, -2], [3, 30, 0], [4, 20, 2], [8, 40, 4]];          // 4 examples × 3 features
  function colNorm(M) { var C = M[0].map(function (_, j) { return bnHand(M.map(function (r) { return r[j]; }), 1, 0); }); return { st: C, out: M.map(function (r, i) { return r.map(function (_, j) { return C[j].xh[i]; }); }) }; }
  function rowNorm(M) { var R = M.map(function (r) { return bnHand(r, 1, 0); }); return { st: R, out: R.map(function (q) { return q.xh; }) }; }
  var XS = [[1, 2], [-1, 0], [2, 1], [0, -2]], WS = [2, -1];       // scale invariance: one unit, four inputs
  function scaleCase(a) {
    var w = WS.map(function (v) { return a * v; }), z = XS.map(function (x) { return x[0] * w[0] + x[1] * w[1]; }), H = bnHand(z, GAM, BET, GH);
    var gw = [0, 1].map(function (k) { return XS.reduce(function (s, x, i) { return s + x[k] * H.dz[i]; }, 0); });
    return { a: a, w: w, z: z, H: H, gw: gw };
  }

  /* ---------- part 4: data and network ---------- */
  function makeSpirals(n, seed) {
    var r = lcg(seed), X = [], Y = [];
    for (var i = 0; i < n; i++) {
      var y = r() < 0.5 ? 1 : 0, t = Math.sqrt(r()) * 2 * Math.PI, rad = t / (2 * Math.PI), ang = t + Math.PI * y;
      X.push([rad * Math.cos(ang) + 0.05 * normal(r), rad * Math.sin(ang) + 0.05 * normal(r)]); Y.push(y);
    }
    return { X: X, Y: Y };
  }
  var TR = makeSpirals(200, 1), VA = makeSpirals(400, 2), DEPTH = 8, WIDTH = 24;
  function flatX(X) { var A = new Float64Array(X.length * 2); X.forEach(function (x, i) { A[2 * i] = x[0]; A[2 * i + 1] = x[1]; }); return A; }
  var TRA = flatX(TR.X), VAA = flatX(VA.X), TRY = Float64Array.from(TR.Y), VAY = Float64Array.from(VA.Y);
  function initNet(seed) {               // He weights N(0, 2/n_in) for hidden layers, N(0, 1/n_in) for the output; biases 0; γ = 1, β = 0
    var r = lcg(seed), P = [], d = 2;
    for (var l = 0; l <= DEPTH; l++) {
      var no = l === DEPTH ? 1 : WIDTH, s = Math.sqrt((l === DEPTH ? 1 : 2) / d), W = new Float64Array(d * no);
      for (var i = 0; i < W.length; i++) W[i] = s * normal(r);
      var L = { W: W, b: new Float64Array(no), nin: d, nout: no };
      if (l < DEPTH) { L.g = new Float64Array(no).fill(1); L.be = new Float64Array(no); L.rm = new Float64Array(no); L.rv = new Float64Array(no).fill(1); }
      P.push(L); d = no;
    }
    return P;
  }
  function fwd(P, A, n, norm, training) { // training: BatchNorm uses (and records) the batch statistics; else the running ones
    var h = A, cache = [];
    for (var l = 0; l < P.length; l++) {
      var L = P[l], W = L.W, no = L.nout, ni = L.nin, z = new Float64Array(n * no), i, j, k;
      for (i = 0; i < n; i++) {
        var zo = i * no, ho = i * ni;
        for (j = 0; j < no; j++) z[zo + j] = L.b[j];
        for (k = 0; k < ni; k++) { var hv = h[ho + k]; if (hv === 0) continue; var wo = k * no; for (j = 0; j < no; j++) z[zo + j] += hv * W[wo + j]; }
      }
      if (l === P.length - 1) { cache.push({ hin: h, z: z }); h = z; break; }
      var xh = z, inv = null, u = z, mu = null, vb = null;
      if (norm === "bn") {
        xh = new Float64Array(z.length); inv = new Float64Array(no); mu = new Float64Array(no); vb = new Float64Array(no);
        for (j = 0; j < no; j++) {
          var m = 0, v = 0;
          if (training) { for (i = 0; i < n; i++) m += z[i * no + j]; m /= n; for (i = 0; i < n; i++) { var dd = z[i * no + j] - m; v += dd * dd; } v /= n;
            L.rm[j] = 0.9 * L.rm[j] + 0.1 * m; L.rv[j] = 0.9 * L.rv[j] + 0.1 * v * n / (n - 1); }
          else { m = L.rm[j]; v = L.rv[j]; }
          mu[j] = m; vb[j] = v; inv[j] = 1 / Math.sqrt(v + EPS);
          for (i = 0; i < n; i++) xh[i * no + j] = (z[i * no + j] - m) * inv[j];
        }
      } else if (norm === "ln") {
        xh = new Float64Array(z.length); inv = new Float64Array(n);
        for (i = 0; i < n; i++) {
          var m2 = 0, v2 = 0; for (j = 0; j < no; j++) m2 += z[i * no + j]; m2 /= no;
          for (j = 0; j < no; j++) { var d2 = z[i * no + j] - m2; v2 += d2 * d2; } v2 /= no;
          inv[i] = 1 / Math.sqrt(v2 + EPS); for (j = 0; j < no; j++) xh[i * no + j] = (z[i * no + j] - m2) * inv[i];
        }
      }
      if (norm !== "none") { u = new Float64Array(z.length); for (i = 0; i < n; i++) for (j = 0; j < no; j++) u[i * no + j] = L.g[j] * xh[i * no + j] + L.be[j]; }
      var hn = new Float64Array(z.length); for (i = 0; i < z.length; i++) hn[i] = u[i] > 0 ? u[i] : 0;
      cache.push({ hin: h, z: z, xh: xh, inv: inv, u: u, h: hn, mu: mu, vb: vb }); h = hn;
    }
    return { out: h, cache: cache };
  }
  function sigmoid(z) { return 1 / (1 + Math.exp(-z)); }
  function bce(z, Y) { var s = 0; for (var i = 0; i < z.length; i++) s += Math.max(z[i], 0) - z[i] * Y[i] + Math.log1p(Math.exp(-Math.abs(z[i]))); return s / z.length; }
  function acc(z, Y) { var s = 0; for (var i = 0; i < z.length; i++) s += ((z[i] > 0 ? 1 : 0) === Y[i]) ? 1 : 0; return s / z.length; }
  function backward(P, F, Y, n, norm) {  // gradients of the mean cross-entropy, given a forward pass F in training mode
    var G = [], d = new Float64Array(n), i, j, k;
    for (i = 0; i < n; i++) d[i] = (sigmoid(F.out[i]) - Y[i]) / n;
    for (var l = P.length - 1; l >= 0; l--) {
      var L = P[l], W = L.W, no = L.nout, ni = L.nin, C = F.cache[l], dz = d, gr = {};
      if (l < P.length - 1) {            // d is dL/dh of this layer: through ReLU, then the normalisation
        var du = new Float64Array(n * no); for (i = 0; i < du.length; i++) du[i] = C.u[i] > 0 ? d[i] : 0;
        if (norm === "none") dz = du;
        else {
          gr.g = new Float64Array(no); gr.be = new Float64Array(no);
          for (i = 0; i < n; i++) for (j = 0; j < no; j++) { gr.g[j] += du[i * no + j] * C.xh[i * no + j]; gr.be[j] += du[i * no + j]; }
          dz = new Float64Array(n * no);
          if (norm === "bn") for (j = 0; j < no; j++) {
            var mG = 0, mGx = 0; for (i = 0; i < n; i++) { var gh = du[i * no + j] * L.g[j]; mG += gh; mGx += gh * C.xh[i * no + j]; } mG /= n; mGx /= n;
            for (i = 0; i < n; i++) dz[i * no + j] = C.inv[j] * (du[i * no + j] * L.g[j] - mG - C.xh[i * no + j] * mGx);
          } else for (i = 0; i < n; i++) {
            var mG2 = 0, mGx2 = 0; for (j = 0; j < no; j++) { var gh2 = du[i * no + j] * L.g[j]; mG2 += gh2; mGx2 += gh2 * C.xh[i * no + j]; } mG2 /= no; mGx2 /= no;
            for (j = 0; j < no; j++) dz[i * no + j] = C.inv[i] * (du[i * no + j] * L.g[j] - mG2 - C.xh[i * no + j] * mGx2);
          }
        }
      }
      var gW = new Float64Array(W.length), gb = new Float64Array(no);
      for (i = 0; i < n; i++) { var ho = i * ni, dof = i * no; for (j = 0; j < no; j++) gb[j] += dz[dof + j];
        for (k = 0; k < ni; k++) { var hv = C.hin[ho + k]; if (hv === 0) continue; var wo = k * no; for (j = 0; j < no; j++) gW[wo + j] += hv * dz[dof + j]; } }
      gr.W = gW; gr.b = gb; G[l] = gr;
      if (l > 0) { var dn = new Float64Array(n * ni); for (i = 0; i < n; i++) for (k = 0; k < ni; k++) { var s = 0, wo2 = k * no, do2 = i * no; for (j = 0; j < no; j++) s += dz[do2 + j] * W[wo2 + j]; dn[i * ni + k] = s; } d = dn; }
    }
    return G;
  }
  function wnorm(W) { var s = 0; for (var i = 0; i < W.length; i++) s += W[i] * W[i]; return Math.sqrt(s); }
  function deadFrac(P, norm) {           // per hidden layer: fraction of units that output 0 for every validation point (evaluation mode)
    var F = fwd(P, VAA, VA.X.length, norm, false), n = VA.X.length;
    return F.cache.slice(0, DEPTH).map(function (C) { var dead = 0; for (var j = 0; j < WIDTH; j++) { var mx = 0; for (var i = 0; i < n; i++) if (C.h[i * WIDTH + j] > mx) { mx = C.h[i * WIDTH + j]; break; } if (mx <= 0) dead++; } return dead / WIDTH; });
  }
  var TRACK = 2;                         // running statistics are recorded for unit 1 of hidden layer 3
  function train(o) {                    // o: {norm, lr, epochs, batch, seed, mom}
    var P = initNet(o.seed), keys = ["W", "b", "g", "be"], V = P.map(function (q) { var v = {}; keys.forEach(function (k) { if (q[k]) v[k] = new Float64Array(q[k].length); }); return v; });
    var r = lcg(o.seed + 100), n = TR.X.length, hist = [], track = [], w0 = P.slice(0, DEPTH).map(function (q) { return wnorm(q.W); });
    function rec(ep) { var zt = fwd(P, TRA, n, o.norm, false).out, zv = fwd(P, VAA, VA.X.length, o.norm, false).out; hist.push({ ep: ep, tl: bce(zt, TRY), vl: bce(zv, VAY), ta: acc(zt, TRY), va: acc(zv, VAY) }); }
    rec(0);
    for (var ep = 1; ep <= o.epochs; ep++) {
      var perm = []; for (var i = 0; i < n; i++) perm.push(i);
      for (i = n - 1; i > 0; i--) { var j = Math.floor(r() * (i + 1)), t = perm[i]; perm[i] = perm[j]; perm[j] = t; }
      for (var s0 = 0; s0 < n; s0 += o.batch) {
        var idx = perm.slice(s0, s0 + o.batch), m = idx.length, A = new Float64Array(2 * m), Y = new Float64Array(m);
        idx.forEach(function (k, q) { A[2 * q] = TRA[2 * k]; A[2 * q + 1] = TRA[2 * k + 1]; Y[q] = TRY[k]; });
        var F = fwd(P, A, m, o.norm, true), G = backward(P, F, Y, m, o.norm);
        if (o.norm === "bn") { var C = F.cache[TRACK]; track.push({ mu: C.mu[0], v: C.vb[0], rm: P[TRACK].rm[0], rv: P[TRACK].rv[0], B: m }); }
        for (var l = 0; l < P.length; l++) keys.forEach(function (k) {
          if (!P[l][k] || (k !== "W" && k !== "b" && o.norm === "none")) return;
          var p = P[l][k], v = V[l][k], g = G[l][k]; for (var a = 0; a < p.length; a++) { v[a] = o.mom * v[a] + g[a]; p[a] -= o.lr * v[a]; }
        });
      }
      rec(ep);
    }
    return { P: P, hist: hist, track: track, dead: deadFrac(P, o.norm), w0: w0, w1: P.slice(0, DEPTH).map(function (q) { return wnorm(q.W); }) };
  }
  var BASE = { seed: 1, mom: 0.9, epochs: 60, batch: 32 };
  var RUNS = {};
  function run(norm, lr) { var k = norm + lr; return RUNS[k] || (RUNS[k] = train(Object.assign({}, BASE, { norm: norm, lr: lr }))); }

  /* ---------- formatting ---------- */
  function f(v, k) {
    if (!isFinite(v)) return "–";
    if (Math.abs(v) < 5e-13) return "0";
    var s = v.toFixed(k == null ? 4 : k);
    if (s.indexOf(".") >= 0) s = s.replace(/0+$/, "").replace(/\.$/, "");
    if (s === "-0") s = "0";
    return s;
  }
  function pct(v) { return f(100 * v, 1) + "%"; }
  function tbl(cols, rows) {
    return '<div class="st-wrap"><table class="st-tbl"><tr>' + cols.map(function (c) { return "<th>" + c + "</th>"; }).join("") + "</tr>" +
      rows.map(function (r) { return "<tr>" + r.map(function (c) { return "<td>" + c + "</td>"; }).join("") + "</tr>"; }).join("") + "</table></div>";
  }
  function vec(a, k) { return "(" + a.map(function (v) { return f(v, k == null ? 3 : k); }).join(",\\ ") + ")"; }

  /* ---------- layout ---------- */
  var TEAL = "#0e7490", INK = "#1f2933", MUTED = "#7b8794", RED = "#b42318", BLUE = "#1d4ed8", GREEN = "#16a34a", AMBER = "#d97706", PURPLE = "#7c3aed", GREY = "#cbd2d9";
  var PCOL = [BLUE, RED, GREEN, AMBER];  // one colour per example of the hand batch
  var NCOL = { none: RED, bn: GREEN, ln: PURPLE }, NNAME = { none: "no normalisation", bn: "BatchNorm", ln: "LayerNorm" };
  app.innerHTML =
    '<div id="bn-bar"></div>' +
    '<div class="bn-main">' +
    '  <div class="bn-plotbox"><svg id="bn-top" viewBox="0 0 420 320" role="img" aria-label="Number lines, the batch as a grid, the computational graph or the loss curves"></svg>' +
    '    <div class="st-legend" id="bn-legend"></div>' +
    '    <svg id="bn-bot" viewBox="0 0 420 240" class="bn-bot" role="img" aria-label="Second plot: gradient parts, running statistics or dead units per layer"></svg></div>' +
    '  <div class="bn-exp"><div id="bn-card"></div></div>' +
    '</div>' +
    '<div class="st-sec"><h2>Train it yourself</h2>' +
    '  <p>Two spirals: 200 training points, 400 validation points. 8 hidden layers of width 24 (linear → normalisation → ReLU), He initialisation, SGD with momentum 0.9, batches of 32, 60 epochs. Losses are computed in evaluation mode. The lower plot shows, for every hidden layer, the fraction of units that are dead at the end (output 0 for every validation point).</p>' +
    '  <div class="s2d-row"><span class="s2d-label">Normalisation</span><select id="bn-norm"><option value="none">none</option><option value="bn">BatchNorm</option><option value="ln">LayerNorm</option></select>' +
    '    <span class="s2d-label">Learning rate</span><select id="bn-lr"><option>0.01</option><option>0.03</option><option>0.1</option><option>0.3</option></select></div>' +
    '  <div class="s2d-row"><button type="button" id="bn-train">Train</button><span id="bn-busy" class="bn-busy"></span></div>' +
    '  <div class="s2d-stats" id="bn-stat">Press Train.</div></div>';
  var top = app.querySelector("#bn-top"), bot = app.querySelector("#bn-bot"), card = app.querySelector("#bn-card");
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
  function yTicks(svg, A, vals) { vals.forEach(function (v) { el("line", { x1: A.l, x2: A.r, y1: A.Y(v), y2: A.Y(v), stroke: "#eef0f2" }, svg); txt(A.l - 4, A.Y(v) + 3.5, f(v, 2), { "text-anchor": "end", "font-size": 10, fill: MUTED }, svg); }); }

  /* ---------- top pictures ---------- */
  function drawLines(sh) {               // the batch on four number lines: z, z − μ, ẑ, y
    clear(top); top.setAttribute("viewBox", "0 0 420 320");
    el("rect", { x: 0, y: 0, width: 420, height: 320, fill: "#fcfcfd" }, top);
    var H = bnHand(ZH, GAM, BET), rows = [["z", ZH, 0, 10, H.mu], ["z − μ", ZH.map(function (z) { return z - H.mu; }), -5, 5, 0], ["ẑ = (z − μ)/σ", H.xh, -2.5, 2.5, 0], ["y = γẑ + β", H.y, -2.5, 4.5, BET]];
    rows.forEach(function (R, k) {
      var y0 = 50 + k * 72, X = function (v) { return 70 + (v - R[2]) / (R[3] - R[2]) * 330; };
      txt(8, y0 - 22, R[0], { "font-size": 12, fill: INK, "font-weight": 700 }, top);
      el("line", { x1: 70, x2: 400, y1: y0, y2: y0, stroke: MUTED }, top);
      for (var t = Math.ceil(R[2]); t <= R[3]; t++) { el("line", { x1: X(t), x2: X(t), y1: y0 - 3, y2: y0 + 3, stroke: MUTED }, top); if (t % (R[3] - R[2] > 8 ? 2 : 1) === 0) txt(X(t), y0 + 15, t, { "text-anchor": "middle", "font-size": 9.5, fill: MUTED }, top); }
      el("line", { x1: X(R[4]), x2: X(R[4]), y1: y0 - 14, y2: y0 + 4, stroke: AMBER, "stroke-width": 2 }, top);
      txt(X(R[4]), y0 - 17, k === 0 ? "μ = " + f(H.mu) : k === 3 ? "β" : "0", { "text-anchor": "middle", "font-size": 9.5, fill: AMBER }, top);
      R[1].forEach(function (v, i) { el("circle", { cx: X(v), cy: y0, r: 6, fill: PCOL[i], opacity: 0.85 }, top); txt(X(v), y0 - 9 - (i % 2) * 0, "", {}, top); });
      if (k === 2) { el("line", { x1: X(-1), x2: X(1), y1: y0 + 24, y2: y0 + 24, stroke: TEAL, "stroke-width": 2 }, top); txt(X(0), y0 + 36, "±1 standard deviation", { "text-anchor": "middle", "font-size": 9.5, fill: TEAL }, top); }
    });
  }
  function drawGrid(sh) {                // the 4 × 3 batch before and after, highlighting the axis that is normalised
    clear(top); top.setAttribute("viewBox", "0 0 420 320");
    el("rect", { x: 0, y: 0, width: 420, height: 320, fill: "#fcfcfd" }, top);
    var N = sh.axis === "col" ? colNorm(ZM) : rowNorm(ZM);
    function grid(M, x0, title, dec, hi) {
      txt(x0 + 87, 30, title, { "text-anchor": "middle", "font-size": 12, fill: INK, "font-weight": 700 }, top);
      txt(x0 - 6, 52, "", {}, top);
      ["f₁", "f₂", "f₃"].forEach(function (h, j) { txt(x0 + 29 + j * 58, 52, h, { "text-anchor": "middle", "font-size": 10.5, fill: MUTED }, top); });
      M.forEach(function (r, i) {
        r.forEach(function (v, j) {
          var on = sh.axis === "col" ? j === sh.k : i === sh.k;
          el("rect", { x: x0 + j * 58, y: 60 + i * 44, width: 56, height: 40, rx: 4, fill: on ? "#dbeafe" : "#f5f7fa", stroke: on ? BLUE : "#e4e7eb", "stroke-width": on ? 1.6 : 1 }, top);
          txt(x0 + 28 + j * 58, 85 + i * 44, f(v, dec), { "text-anchor": "middle", "font-size": 12, fill: INK }, top);
        });
        if (x0 < 100) txt(x0 - 6, 85 + i * 44, "x" + "₁₂₃₄"[i], { "text-anchor": "end", "font-size": 10.5, fill: MUTED }, top);
      });
    }
    grid(ZM, 26, "batch Z (4 examples × 3 features)", 0);
    grid(N.out, 236, sh.axis === "col" ? "BatchNorm: per column" : "LayerNorm: per row", 2);
    var q = N.st[sh.k];
    txt(210, 268, (sh.axis === "col" ? "column f" + "₁₂₃"[sh.k] : "row x" + "₁₂₃₄"[sh.k]) + ":  μ = " + f(q.mu, 3) + ",  σ² = " + f(q.v, 3), { "text-anchor": "middle", "font-size": 12, fill: BLUE }, top);
    txt(210, 290, sh.axis === "col" ? "every column of the result: mean 0, variance 1" : "every row of the result: mean 0, variance 1", { "text-anchor": "middle", "font-size": 11, fill: MUTED }, top);
  }
  function drawScale(sh) {               // upper panel: z for w and for a·w; lower panel: the identical normalised values
    clear(top); top.setAttribute("viewBox", "0 0 420 320");
    el("rect", { x: 0, y: 0, width: 420, height: 320, fill: "#fcfcfd" }, top);
    var c1 = scaleCase(1), cA = scaleCase(sh.a), X = function (i) { return 90 + i * 85; }, bw = 26;
    function panel(y0, y1, series, lim, title) {
      var Y = function (v) { return (y0 + y1) / 2 - v / lim * (y1 - y0) / 2; };
      txt(8, y0 - 4, title, { "font-size": 11.5, fill: INK, "font-weight": 700 }, top);
      el("line", { x1: 50, x2: 410, y1: Y(0), y2: Y(0), stroke: MUTED }, top);
      series.forEach(function (S, k) {
        S[0].forEach(function (v, i) { var y = Y(v), yz = Y(0), x = X(i) + (k - 0.5) * (bw + 4) - bw / 2;
          el("rect", { x: x, y: Math.min(y, yz), width: bw, height: Math.max(0.6, Math.abs(y - yz)), fill: S[1], opacity: 0.85 }, top);
          txt(x + bw / 2, v >= 0 ? y - 3 : y + 11, f(v, S[2]), { "text-anchor": "middle", "font-size": 8.5, fill: S[1], class: "bn-lab" }, top); });
      });
    }
    var zmax = Math.max.apply(null, cA.z.concat(c1.z).map(Math.abs)) * 1.25;
    panel(26, 150, [[c1.z, BLUE, 0], [cA.z, AMBER, 0]], zmax, "z = x·w  and  z = x·(" + sh.a + "w)");
    panel(186, 290, [[c1.H.xh, GREEN, 2], [cA.H.xh, TEAL, 2]], 2, "ẑ: the same for both");
    [0, 1, 2, 3].forEach(function (i) { txt(X(i), 312, "x" + "₁₂₃₄"[i], { "text-anchor": "middle", "font-size": 10, fill: MUTED }, top); });
  }
  function drawGraph(sh) {               // computational graph of one BatchNorm feature: three paths from z_i to the loss
    clear(top); top.setAttribute("viewBox", "0 0 420 320");
    el("rect", { x: 0, y: 0, width: 420, height: 320, fill: "#fcfcfd" }, top);
    var defs = el("defs", {}, top);
    [["a-b", BLUE], ["a-r", RED], ["a-p", PURPLE], ["a-g", MUTED]].forEach(function (m) { var mk = el("marker", { id: m[0], viewBox: "0 0 10 10", refX: 9, refY: 5, markerWidth: 6, markerHeight: 6, orient: "auto-start-reverse" }, defs); el("path", { d: "M0,0 L10,5 L0,10 z", fill: m[1] }, mk); });
    function node(x, y, label, sub, col) { el("circle", { cx: x, cy: y, r: 23, fill: "#fff", stroke: col || INK, "stroke-width": 1.8 }, top); txt(x, y + (sub ? -1 : 4), label, { "text-anchor": "middle", "font-size": 12.5, fill: col || INK, "font-weight": 700 }, top); if (sub) txt(x, y + 12, sub, { "text-anchor": "middle", "font-size": 9, fill: MUTED }, top); }
    function arrow(x1, y1, x2, y2, col, mk, w) { el("line", { x1: x1, y1: y1, x2: x2, y2: y2, stroke: col, "stroke-width": w || 2, "marker-end": "url(#" + mk + ")" }, top); }
    var H = bnHand(ZH, GAM, BET, GH), i = sh.i;
    arrow(70, 160, 172, 160, BLUE, "a-b", 2.6);
    arrow(62, 140, 170, 66, PURPLE, "a-p");
    arrow(62, 180, 170, 254, RED, "a-r");
    arrow(198, 70, 224, 140, PURPLE, "a-p");
    arrow(198, 250, 224, 180, RED, "a-r");
    arrow(266, 160, 306, 160, MUTED, "a-g");
    arrow(352, 160, 380, 160, MUTED, "a-g");
    node(46, 160, "z" + "₁₂₃₄"[i], f(ZH[i], 0), BLUE);
    node(190, 48, "μ", f(H.mu), PURPLE);
    node(190, 272, "σ²", f(H.v, 2), RED);
    node(244, 160, "ẑ", "all 4", TEAL);
    node(330, 160, "y", "γẑ+β", INK);
    txt(400, 164, "L", { "font-size": 14, fill: INK, "font-weight": 700 }, top);
    txt(118, 152, "direct", { "text-anchor": "middle", "font-size": 10.5, fill: BLUE, class: "bn-lab" }, top);
    txt(100, 88, "via the mean", { "text-anchor": "middle", "font-size": 10.5, fill: PURPLE, class: "bn-lab" }, top);
    txt(100, 238, "via the variance", { "text-anchor": "middle", "font-size": 10.5, fill: RED, class: "bn-lab" }, top);
    txt(210, 306, "z" + "₁₂₃₄"[i] + " changes ẑ" + "₁₂₃₄"[i] + " directly and every ẑ through μ and σ²", { "text-anchor": "middle", "font-size": 10.5, fill: MUTED }, top);
  }
  function drawCurves(sh) {
    clear(top);
    var E = sh.runs[0].hist.length - 1, ym = sh.ymax || 1;
    var A = axes(top, 0, E, 0, ym, "epoch", "validation loss", 320);
    [0, E / 4, E / 2, 3 * E / 4, E].forEach(function (v) { txt(A.X(v), A.b + 13, v, { "text-anchor": "middle", "font-size": 10, fill: MUTED }, top); });
    var yt = []; for (var q0 = 0; q0 <= ym + 1e-9; q0 += 0.25) yt.push(q0); yTicks(top, A, yt);
    el("line", { x1: A.l, x2: A.r, y1: A.Y(Math.LN2), y2: A.Y(Math.LN2), stroke: MUTED, "stroke-dasharray": "4 3" }, top);
    txt(A.r - 4, A.Y(Math.LN2) - 5, "ln 2 = 0.693: always 50%", { "text-anchor": "end", "font-size": 10, fill: MUTED, class: "bn-lab" }, top);
    sh.runs.forEach(function (R) { el("path", { d: R.hist.map(function (q, i) { return (i ? "L" : "M") + A.X(q.ep).toFixed(1) + "," + A.Y(Math.min(ym, q.vl)).toFixed(1); }).join(""), fill: "none", stroke: R.col, "stroke-width": 2.1, "stroke-dasharray": R.dash || "" }, top); });
  }

  /* ---------- bottom pictures ---------- */
  function drawBot(sh) {
    clear(bot); var s = sh.bot; if (!s) { bot.style.display = "none"; return; } bot.style.display = "";
    var A;
    if (s.type === "parts") {            // the three parts of dL/dz_i for every example
      var H = bnHand(ZH, GAM, BET, GH);
      A = axes(bot, -0.5, 3.5, -1, 1, "example in the batch", "part of ∂L/∂zᵢ");
      yTicks(bot, A, [-1, -0.5, 0, 0.5, 1]);
      var bw = 15;
      [[H.direct, BLUE], [H.viaMu, PURPLE], [H.viaVar, RED], [H.dz, INK]].forEach(function (S, k) {
        S[0].forEach(function (v, i) { var y = A.Y(Math.max(-1, Math.min(1, v))), y0 = A.Y(0); el("rect", { x: A.X(i) + (k - 1.5) * bw - bw / 2, y: Math.min(y, y0), width: bw - 2, height: Math.max(0.5, Math.abs(y - y0)), fill: S[1], opacity: k === 3 ? 1 : 0.75 }, bot); });
      });
      [0, 1, 2, 3].forEach(function (i) { txt(A.X(i), A.b + 13, "x" + "₁₂₃₄"[i], { "text-anchor": "middle", "font-size": 10, fill: MUTED }, bot); });
    } else if (s.type === "track") {     // batch statistics and running statistics of one unit through training
      var T = s.track, key = s.key, rk = key === "mu" ? "rm" : "rv", vals = T.map(function (q) { return q[key]; }).concat(T.map(function (q) { return q[rk]; }));
      var lo = Math.min.apply(null, vals), hi = Math.max.apply(null, vals), pad = (hi - lo) * 0.08; lo -= pad; hi += pad;
      A = axes(bot, 0, T.length, lo, hi, "training step (mini-batch)", key === "mu" ? "mean of z" : "variance of z");
      var tk = []; for (var q = 0; q <= 4; q++) tk.push(lo + (hi - lo) * q / 4); yTicks(bot, A, tk);
      [0, T.length / 2, T.length].forEach(function (v) { txt(A.X(v), A.b + 13, Math.round(v), { "text-anchor": "middle", "font-size": 10, fill: MUTED }, bot); });
      T.forEach(function (p, i) { el("circle", { cx: A.X(i + 1), cy: A.Y(p[key]), r: 1.6, fill: p.B < 32 ? AMBER : BLUE, opacity: 0.6 }, bot); });
      el("path", { d: T.map(function (p, i) { return (i ? "L" : "M") + A.X(i + 1).toFixed(1) + "," + A.Y(p[rk]).toFixed(1); }).join(""), fill: "none", stroke: GREEN, "stroke-width": 2 }, bot);
    } else if (s.type === "dead") {      // fraction of dead units per hidden layer, one bar per run
      A = axes(bot, 0.5, DEPTH + 0.5, 0, 1, "hidden layer (after training)", "fraction of dead units");
      yTicks(bot, A, [0, 0.25, 0.5, 0.75, 1]);
      var bw2 = (A.r - A.l) / DEPTH / (s.runs.length + 1);
      s.runs.forEach(function (R, k) { R.dead.forEach(function (v, l) { var y = A.Y(v); el("rect", { x: A.X(l + 1) + (k - (s.runs.length - 1) / 2) * bw2 - bw2 / 2, y: y, width: bw2 - 1, height: Math.max(0.8, A.b - y), fill: R.col, opacity: 0.85 }, bot); }); });
      for (var l = 1; l <= DEPTH; l++) txt(A.X(l), A.b + 13, l, { "text-anchor": "middle", "font-size": 10, fill: MUTED }, bot);
    }
  }
  function draw() {
    var sh = show;
    if (sh.lines) drawLines(sh.lines); else if (sh.grid) drawGrid(sh.grid); else if (sh.scale) drawScale(sh.scale); else if (sh.graph) drawGraph(sh.graph); else if (sh.curves) drawCurves(sh.curves);
    drawBot(sh);
    app.querySelector("#bn-legend").innerHTML = (sh.legend || []).map(function (q) { return '<span><i style="background:' + q[0] + '"></i>' + q[1] + "</span>"; }).join("");
  }

  /* ---------- the steps ---------- */
  var gK = 0, lK = 0, sA = 10, gI = 0, tKey = "mu", READY = false;
  function btns(cur, list, attr, names) { return '<div class="bn-btns">' + list.map(function (q, i) { return '<button type="button" data-' + attr + '="' + q + '"' + (q === cur ? ' class="on"' : "") + ">" + names[i] + "</button>"; }).join("") + "</div>"; }
  function getSteps() {
    var st = [], H = bnHand(ZH, GAM, BET, GH);
    // ---------------- 1 · normalise ----------------
    st.push({ phase: "n", title: "BatchNorm of one feature, by hand",
      text: "A layer computes $z$ for every example of the mini-batch. Take one unit and a batch of four examples with $z = (1, 3, 4, 8)$. <b>Batch normalisation</b> subtracts the batch mean, divides by the batch standard deviation and then applies a learned scale $\\gamma$ and shift $\\beta$. The mean is $\\mu = 16/4 = 4$, the deviations are $(-3, -1, 0, 4)$, and the variance is their mean square, $\\sigma^2 = 26/4 = 6.5$. Dividing by $\\sigma = 2.55$ gives $\\hat z$, which has mean 0 and variance 1 whatever the original scale was. With $\\gamma = 2$ and $\\beta = 0.5$ (learned values; at the start $\\gamma = 1$, $\\beta = 0$) the layer outputs $y$. The small $\\varepsilon = 10^{-5}$ only prevents division by zero.",
      tex: ["\\mu = \\tfrac14(1 + 3 + 4 + 8) = " + f(H.mu), "\\sigma^2 = \\tfrac14\\big((-3)^2 + (-1)^2 + 0^2 + 4^2\\big) = " + f(H.v, 3), "\\hat z_i = \\frac{z_i - \\mu}{\\sqrt{\\sigma^2 + \\varepsilon}} = " + vec(H.xh), "y_i = \\gamma\\,\\hat z_i + \\beta = " + vec(H.y)],
      html: tbl(["i", "zᵢ", "zᵢ − μ", "ẑᵢ", "yᵢ = 2ẑᵢ + 0.5"], ZH.map(function (z, i) { return [i + 1, f(z), f(z - H.mu), f(H.xh[i], 4), f(H.y[i], 4)]; })),
      show: { lines: true, legend: PCOL.map(function (c, i) { return [c, "example " + (i + 1)]; }).concat([[AMBER, "mean / β"]]) } });
    var CN = colNorm(ZM);
    st.push({ phase: "n", title: "A batch of examples × features: per column",
      text: "A real layer has many units (features). Here the batch has 4 examples (rows) and 3 features (columns) with very different scales: feature 2 is ten times larger than feature 1, feature 3 is centred near 0. BatchNorm treats every <b>column</b> separately, with its own $\\mu_j$, $\\sigma_j^2$, $\\gamma_j$ and $\\beta_j$. After normalisation all three columns have mean 0 and variance 1, so the next layer receives inputs of the same scale, however the weights before it are scaled. Column 1 is the example of step 1. Choose a column with the buttons.",
      tex: ["\\mu_j = \\frac1B\\sum_{i=1}^{B} z_{ij}, \\qquad \\sigma_j^2 = \\frac1B\\sum_{i=1}^{B} (z_{ij} - \\mu_j)^2", "\\text{column } " + (gK + 1) + ":\\ \\mu = " + f(CN.st[gK].mu, 3) + ",\\ \\sigma^2 = " + f(CN.st[gK].v, 3) + ",\\ \\hat z = " + vec(CN.st[gK].xh, 2)],
      html: btns(gK, [0, 1, 2], "gk", ["feature 1", "feature 2", "feature 3"]),
      show: { grid: { axis: "col", k: gK } } });
    var RN = rowNorm(ZM);
    st.push({ phase: "n", title: "LayerNorm: per row",
      text: "<b>Layer normalisation</b> uses the same formula along the other axis: every <b>row</b> (example) is normalised over its own features. Example 1 has the values $(1, 10, -2)$: mean " + f(RN.st[0].mu, 3) + ", variance " + f(RN.st[0].v, 3) + ". The learned $\\gamma_j$ and $\\beta_j$ are still one per feature. Because LayerNorm never looks at the other examples, it computes exactly the same in training and in evaluation and works with a batch of one; BatchNorm needs a batch to compute its statistics. Note what LayerNorm does to the columns: feature 2 is large in every example, so after LayerNorm it is about +1.4 in every example, and the differences between examples in a column are not kept on a common scale.",
      tex: ["\\mu_i = \\frac1F\\sum_{j=1}^{F} z_{ij}, \\qquad \\sigma_i^2 = \\frac1F\\sum_{j=1}^{F} (z_{ij} - \\mu_i)^2", "\\text{row } " + (lK + 1) + ":\\ \\mu = " + f(RN.st[lK].mu, 3) + ",\\ \\sigma^2 = " + f(RN.st[lK].v, 3) + ",\\ \\hat z = " + vec(RN.st[lK].xh, 2)],
      html: btns(lK, [0, 1, 2, 3], "lk", ["example 1", "example 2", "example 3", "example 4"]),
      show: { grid: { axis: "row", k: lK } } });
    // ---------------- 2 · why it helps ----------------
    var c1 = scaleCase(1), cA = scaleCase(sA);
    st.push({ phase: "w", title: "The scale of the weights no longer matters",
      text: "Take a unit with weights $\\mathbf w = (2, -1)$ and four inputs; it computes $z = (" + c1.z.map(function (v) { return f(v, 2); }).join(", ") + ")$. Multiply the weights by $a = " + sA + "$: every $z$ becomes " + sA + " times larger, but so do $z - \\mu$ and $\\sigma$, and the factor cancels. $\\hat z$, and therefore everything after this layer, is unchanged (upper panel: $z$; lower panel: $\\hat z$). A layer whose weights grow too large cannot blow up the layers after it. The gradient goes the other way: because $\\hat z$ depends on $z/\\sigma$, $\\partial L/\\partial z$ is $1/a$ times smaller, and so is $\\partial L/\\partial \\mathbf w$. Relative to the size of the weights a step is then $1/a^2$ as large: weights that have grown take smaller effective steps. This self-stabilisation is one reason why BatchNorm tolerates large learning rates.",
      tex: ["\\operatorname{BN}(a\\,z) = \\frac{a z - a\\mu}{\\sqrt{a^2\\sigma^2 + \\varepsilon}} \\approx \\frac{z - \\mu}{\\sigma} = \\operatorname{BN}(z)", "\\frac{\\partial L}{\\partial (a\\mathbf w)} = \\frac1a\\,\\frac{\\partial L}{\\partial \\mathbf w}:\\ \\ " + vec(cA.gw, 4) + " \\approx \\tfrac{1}{" + sA + "}" + vec(c1.gw, 4), "\\frac{\\|\\Delta \\mathbf w\\|}{\\|\\mathbf w\\|} = \\frac{\\eta\\,\\|\\partial L/\\partial \\mathbf w\\|}{\\|\\mathbf w\\|} \\ \\propto\\ \\frac{1}{a^2}"],
      html: btns(sA, [2, 10, 100], "sa", ["a = 2", "a = 10", "a = 100"]) + tbl(["", "weights w", "weights " + sA + "·w"], [["w", c1.w.map(function (v) { return f(v, 2); }).join(", "), cA.w.map(function (v) { return f(v, 2); }).join(", ")], ["z", c1.z.map(function (v) { return f(v, 2); }).join(", "), cA.z.map(function (v) { return f(v, 2); }).join(", ")], ["ẑ", c1.H.xh.map(function (v) { return f(v, 3); }).join(", "), cA.H.xh.map(function (v) { return f(v, 3); }).join(", ")], ["∂L/∂w", c1.gw.map(function (v) { return f(v, 4); }).join(", "), cA.gw.map(function (v) { return f(v, 4); }).join(", ")]]),
      show: { scale: { a: sA }, legend: [[BLUE, "z with w"], [AMBER, "z with " + sA + "·w"], [GREEN, "ẑ with w"], [TEAL, "ẑ with " + sA + "·w"]] } });
    // ---------------- 3 · backward ----------------
    st.push({ phase: "b", title: "The backward pass: three paths",
      text: "Backpropagation through BatchNorm is not element by element, because every output depends on every input of the batch through $\\mu$ and $\\sigma^2$. Suppose the layers above send back $G = \\partial L/\\partial y = (0.5, -1, 0.25, 0.75)$. Then $\\partial L/\\partial \\gamma = \\sum_i G_i \\hat z_i$, $\\partial L/\\partial \\beta = \\sum_i G_i$, and $\\partial L/\\partial \\hat z_i = \\gamma G_i =: \\hat G_i$. An input $z_i$ reaches the loss along three paths (graph): directly through its own $\\hat z_i$, through the mean $\\mu$ (which shifts all $\\hat z$), and through the variance $\\sigma^2$ (which rescales all $\\hat z$). The chain rule adds the three. With $s = 1/\\sqrt{\\sigma^2 + \\varepsilon} = " + f(H.s, 4) + "$:",
      tex: ["\\hat G = \\gamma G = " + vec(H.Gh, 2) + ", \\quad \\tfrac{\\partial L}{\\partial \\gamma} = " + f(H.dgam, 4) + ", \\ \\tfrac{\\partial L}{\\partial \\beta} = " + f(H.dbet, 2),
        "\\frac{\\partial L}{\\partial \\sigma^2} = -\\tfrac12 s^3 \\sum_k \\hat G_k (z_k - \\mu) = " + f(H.dvar, 4),
        "\\frac{\\partial L}{\\partial \\mu} = -s\\sum_k \\hat G_k = " + f(H.dmu, 4),
        "\\frac{\\partial L}{\\partial z_i} = \\hat G_i\\,s + \\frac{\\partial L}{\\partial \\sigma^2}\\,\\frac{2(z_i - \\mu)}{B} + \\frac{\\partial L}{\\partial \\mu}\\,\\frac1B"],
      html: btns(gI, [0, 1, 2, 3], "gi", ["z₁", "z₂", "z₃", "z₄"]) + tbl(["i", "direct Ĝᵢ s", "via μ", "via σ²", "∂L/∂zᵢ"], ZH.map(function (_, i) { return [i + 1, f(H.direct[i], 4), f(H.viaMu[i], 4), f(H.viaVar[i], 4), "<b>" + f(H.dz[i], 4) + "</b>"]; })),
      show: { graph: { i: gI }, bot: { type: "parts" }, legend: [[BLUE, "direct"], [PURPLE, "via the mean"], [RED, "via the variance"], [INK, "total ∂L/∂zᵢ"]] } });
    var sdz = H.dz.reduce(function (a, b) { return a + b; }, 0), sdx = H.dz.reduce(function (a, b, i) { return a + b * H.xh[i]; }, 0);
    st.push({ phase: "b", title: "The backward formula and what it says",
      text: "Substituting $\\partial L/\\partial \\sigma^2$ and $\\partial L/\\partial \\mu$ and using $\\hat z_i = (z_i - \\mu)s$ collapses the three paths into one formula (bars are means over the batch). The direct gradient $\\hat G_i s$ is corrected twice: its mean over the batch is removed (the mean path), and so is its component along $\\hat z$ (the variance path). Two consequences can be checked in the numbers. First, the gradients of a feature sum to zero over the batch: adding a constant to every $z_i$ changes nothing after normalisation, so the loss cannot change in that direction. A bias added right before BatchNorm therefore never receives a gradient, which is why such layers are written with <code>bias=False</code>. Second, they are uncorrelated with $\\hat z$: scaling all $z_i$ also changes nothing. The demo's implementation of this formula is checked against PyTorch's autograd.",
      tex: ["\\frac{\\partial L}{\\partial z_i} = s\\,\\Big(\\hat G_i - \\overline{\\hat G} - \\hat z_i\\;\\overline{\\hat G \\hat z}\\Big)", "\\overline{\\hat G} = " + f(H.mG, 4) + ", \\qquad \\overline{\\hat G\\hat z} = " + f(H.mGx, 4), "\\frac{\\partial L}{\\partial z} = " + vec(H.dz, 4), "\\textstyle\\sum_i \\frac{\\partial L}{\\partial z_i} = " + f(sdz, 5) + ", \\quad \\sum_i \\frac{\\partial L}{\\partial z_i}\\hat z_i = " + f(sdx, 5)],
      show: { graph: { i: gI }, bot: { type: "parts" }, legend: [[BLUE, "direct"], [PURPLE, "via the mean"], [RED, "via the variance"], [INK, "total ∂L/∂zᵢ"]] } });
    // ---------------- 4 · running statistics and training ----------------
    if (!READY) {
      ["Running statistics and evaluation mode", "Learning rate 0.3: only BatchNorm trains", "Learning rate 0.01: all three learn", "BatchNorm and LayerNorm in practice"].forEach(function (t) { st.push({ phase: "t", title: t, text: "Training six networks in your browser (a few seconds)…", show: { graph: { i: gI } } }); });
      return st;
    }
    var R = {}; ["none", "bn", "ln"].forEach(function (n) { R[n + "0.3"] = run(n, 0.3); R[n + "0.01"] = run(n, 0.01); });
    var Tb = R["bn0.01"].track, lastT = Tb[Tb.length - 1], Pb = R["bn0.01"].P;
    var Fv = fwd(Pb, VAA, VA.X.length, "bn", false), Ftr = (function () { var save = { m: Pb[TRACK].rm.slice(), v: Pb[TRACK].rv.slice() }, allM = Pb.map(function (q) { return q.rm ? [q.rm.slice(), q.rv.slice()] : null; }); var F = fwd(Pb, TRA, TR.X.length, "bn", true); Pb.forEach(function (q, l) { if (allM[l]) { q.rm.set(allM[l][0]); q.rv.set(allM[l][1]); } }); return F; })();
    var trMu = Ftr.cache[TRACK].mu[0], trV = Ftr.cache[TRACK].vb[0];
    st.push({ phase: "t", title: "Running statistics and evaluation mode",
      text: "After training, a prediction must not depend on which other examples happen to be in the batch. BatchNorm therefore keeps <b>running averages</b> of the batch statistics during training and uses them in evaluation mode (<code>model.eval()</code>). The plot follows unit 1 of hidden layer 3 through the 420 training steps of the BatchNorm network at learning rate 0.01: dots are the batch means (amber: the smaller last batch of 8 examples of each epoch), the green line the running mean. It averages out the noise of the batches and follows the slow drift of the weights; with momentum $m = 0.1$ it effectively averages the last ten or so batches. PyTorch stores the unbiased variance, multiplied by $B/(B-1)$. At the end the running mean is " + f(lastT.rm, 3) + " and the running variance " + f(lastT.rv, 3) + "; the statistics of the whole training set under the final weights are " + f(trMu, 3) + " and " + f(trV, 3) + ": close, but not equal, because the running values also contain older batches, computed with earlier weights. Switch between mean and variance with the buttons.",
      tex: ["\\bar\\mu \\leftarrow (1 - m)\\,\\bar\\mu + m\\,\\mu_{\\text{batch}}", "\\bar\\sigma^2 \\leftarrow (1 - m)\\,\\bar\\sigma^2 + m\\,\\tfrac{B}{B-1}\\,\\sigma^2_{\\text{batch}}", "\\text{evaluation: } \\hat z = \\frac{z - \\bar\\mu}{\\sqrt{\\bar\\sigma^2 + \\varepsilon}}, \\ \\ \\bar\\mu = " + f(lastT.rm, 3) + ",\\ \\bar\\sigma^2 = " + f(lastT.rv, 3)],
      html: btns(tKey, ["mu", "v"], "tk", ["mean", "variance"]),
      show: { curves: { ymax: 1, runs: [{ hist: R["bn0.01"].hist, col: GREEN }] }, bot: { type: "track", track: Tb, key: tKey }, legend: [[GREEN, "top: validation loss; bottom: running average"], [BLUE, "batch statistic (32 examples)"], [AMBER, "batch of 8"]] } });
    var last = function (k) { var h = R[k].hist; return h[h.length - 1]; };
    var w0 = R["bn0.3"].w0, w1 = R["bn0.3"].w1, avg = function (a) { return a.reduce(function (x, y) { return x + y; }, 0) / a.length; };
    st.push({ phase: "t", title: "Learning rate 0.3: only BatchNorm trains",
      text: "Now real training on two spirals: 8 hidden layers of width 24 (linear → normalisation → ReLU), He initialisation, SGD with momentum 0.9 and the large learning rate 0.3, 60 epochs. Without normalisation the large steps push many units into the region where ReLU outputs 0 for every input; such a <b>dead</b> unit gets no gradient and never recovers (E4.3). Layer by layer more units die (lower plot), until all 24 units of layer 8 are dead, the output no longer depends on the input, and the loss sits at $\\ln 2$ (final " + f(last("none0.3").vl, 3) + "). BatchNorm makes every unit's $\\hat z$ have mean 0 and variance 1 over the batch, so some of the batch is always on the positive side of $\\hat z = 0$; a unit is switched off only if its learned $\\beta$ becomes very negative compared with $\\gamma$. Large steps on the weights alone cannot kill it. Far fewer units die: at most " + pct(Math.max.apply(null, R["bn0.3"].dead.slice(0, DEPTH - 1))) + " in layers 1–7, and " + Math.round(R["bn0.3"].dead[DEPTH - 1] * WIDTH) + " of 24 in layer 8, which leaves enough live units. It trains to a validation loss of " + f(last("bn0.3").vl, 3) + " (accuracy " + pct(last("bn0.3").va) + "), after a rough first few epochs. Its weights grow during training (mean norm per layer " + f(avg(w0), 1) + " → " + f(avg(w1), 1) + "), which by step 4 shrinks the effective step. LayerNorm centres every <b>example</b> over its 24 features, not every unit over the batch: a unit can still be below the others for every input, and here the network dies like the plain one.",
      tex: ["L_{\\text{val}} \\text{ after 60 epochs:}", "\\text{none } " + f(last("none0.3").vl, 3) + ", \\ \\text{BN } " + f(last("bn0.3").vl, 3) + ", \\ \\text{LN } " + f(last("ln0.3").vl, 3)],
      html: tbl(["", "val. loss", "accuracy", "dead units, layer 8"], ["none", "bn", "ln"].map(function (n) { var q = last(n + "0.3"); return [NNAME[n], f(q.vl, 3), pct(q.va), Math.round(R[n + "0.3"].dead[DEPTH - 1] * WIDTH) + " of 24"]; })),
      show: { curves: { ymax: 1.5, runs: ["none", "bn", "ln"].map(function (n) { return { hist: R[n + "0.3"].hist, col: NCOL[n] }; }) }, bot: { type: "dead", runs: ["none", "bn", "ln"].map(function (n) { return { dead: R[n + "0.3"].dead, col: NCOL[n] }; }) }, legend: ["none", "bn", "ln"].map(function (n) { return [NCOL[n], NNAME[n]]; }) } });
    var at10 = function (k) { return R[k].hist[10]; };
    st.push({ phase: "t", title: "Learning rate 0.01: all three learn",
      text: "With a 30 times smaller learning rate the same three networks all learn: after 60 epochs the validation loss is " + f(last("none0.01").vl, 3) + " without normalisation, " + f(last("bn0.01").vl, 3) + " with BatchNorm and about " + f(last("ln0.01").vl, 2) + " with LayerNorm. BatchNorm is fastest at the start (" + f(at10("bn0.01").vl, 3) + " after 10 epochs, against " + f(at10("none0.01").vl, 3) + " without normalisation), and it has no dead units at all. So BatchNorm does two things here: it speeds up training at a given learning rate, and it makes a much wider range of learning rates usable. LayerNorm starts slowly in this small network (" + f(at10("ln0.01").vl, 3) + " after 10 epochs); why, is a question for the notebook. Why BatchNorm helps is still debated: the original paper spoke of reducing <i>internal covariate shift</i>, later work (Santurkar et al., 2018) points to a smoother loss surface; the scale invariance of step 4 is one concrete mechanism.",
      tex: ["L_{\\text{val}},\\ \\text{epoch 10:}\\ \\text{none } " + f(at10("none0.01").vl, 3) + ",\\ \\text{BN } " + f(at10("bn0.01").vl, 3) + ",\\ \\text{LN } " + f(at10("ln0.01").vl, 3), "L_{\\text{val}},\\ \\text{epoch 60:}\\ \\text{none } " + f(last("none0.01").vl, 3) + ",\\ \\text{BN } " + f(last("bn0.01").vl, 3) + ",\\ \\text{LN} \\approx " + f(last("ln0.01").vl, 2)],
      show: { curves: { ymax: 1, runs: ["none", "bn", "ln"].map(function (n) { return { hist: R[n + "0.01"].hist, col: NCOL[n] }; }) }, bot: { type: "dead", runs: ["none", "bn", "ln"].map(function (n) { return { dead: R[n + "0.01"].dead, col: NCOL[n] }; }) }, legend: ["none", "bn", "ln"].map(function (n) { return [NCOL[n], NNAME[n]]; }) } });
    st.push({ phase: "t", title: "BatchNorm and LayerNorm in practice",
      text: "BatchNorm is the standard in convolutional networks (there the statistics are taken per channel, over the batch and all positions of the image). It needs reasonably large batches, because its statistics are estimated from the batch, and it behaves differently in training and evaluation: forgetting <code>model.eval()</code> is a classic bug. The linear layer before it needs no bias. LayerNorm is the standard in Transformers and recurrent networks, where the batch statistics are awkward (sequences of different lengths, batches of one at inference); there it normalises the many features of each token. Under <i>Train it yourself</i> try the learning rates in between.",
      html: '<pre class="bn-code">nn.Sequential(\n    nn.Linear(24, 24, bias=False),  # the bias would be removed by BN anyway\n    nn.BatchNorm1d(24),             # γ, β learned; momentum 0.1; eps 1e-5\n    nn.ReLU(),\n)\nmodel.train()   # BN uses the batch statistics, updates the running ones\nmodel.eval()    # BN uses the running statistics\nnn.LayerNorm(512)                   # Transformers: per token, over its 512 features</pre>',
      show: { curves: { ymax: 1.5, runs: [{ hist: R["bn0.3"].hist, col: GREEN }, { hist: R["bn0.01"].hist, col: GREEN, dash: "5 4" }] }, bot: { type: "dead", runs: [{ dead: R["bn0.3"].dead, col: GREEN }] }, legend: [[GREEN, "BatchNorm, rate 0.3 (solid) and 0.01 (dashed)"]] } });
    return st;
  }

  /* ---------- "Train it yourself" ---------- */
  var T = { norm: "bn", lr: 0.3 };
  if (NCOL[hash.norm]) T.norm = hash.norm;
  if ([0.01, 0.03, 0.1, 0.3].indexOf(parseFloat(hash.lr)) >= 0) T.lr = parseFloat(hash.lr);
  function syncT() { app.querySelector("#bn-norm").value = T.norm; app.querySelector("#bn-lr").value = String(T.lr); }
  function doTrain() {
    app.querySelector("#bn-busy").textContent = "training…";
    setTimeout(function () {
      var Rr = run(T.norm, T.lr), h = Rr.hist[Rr.hist.length - 1], nd = Rr.dead.reduce(function (a, b) { return a + b; }, 0) * WIDTH;
      app.querySelector("#bn-busy").textContent = "";
      app.querySelector("#bn-stat").innerHTML = NNAME[T.norm] + ", learning rate " + T.lr + ".<br>After 10 epochs: validation loss " + f(Rr.hist[10].vl, 3) + ". After 60 epochs: validation loss <b>" + f(h.vl, 3) + "</b>, accuracy <b>" + pct(h.va) + "</b> (training loss " + f(h.tl, 3) + "). Dead units: " + Math.round(nd) + " of " + DEPTH * WIDTH + ".";
      show = { curves: { ymax: 1.5, runs: [{ hist: Rr.hist, col: NCOL[T.norm] }] }, bot: { type: "dead", runs: [{ dead: Rr.dead, col: NCOL[T.norm] }] }, legend: [[NCOL[T.norm], "your run"]] };
      draw();
    }, 30);
  }
  ["norm", "lr"].forEach(function (k) { app.querySelector("#bn-" + k).addEventListener("change", function () { T[k] = k === "lr" ? parseFloat(this.value) : this.value; }); });
  app.querySelector("#bn-train").addEventListener("click", doTrain);
  card.addEventListener("click", function (ev) {
    var b;
    if ((b = ev.target.closest("[data-gk]"))) { gK = parseInt(b.getAttribute("data-gk"), 10); stepper.refresh(); return; }
    if ((b = ev.target.closest("[data-lk]"))) { lK = parseInt(b.getAttribute("data-lk"), 10); stepper.refresh(); return; }
    if ((b = ev.target.closest("[data-sa]"))) { sA = parseInt(b.getAttribute("data-sa"), 10); stepper.refresh(); return; }
    if ((b = ev.target.closest("[data-gi]"))) { gI = parseInt(b.getAttribute("data-gi"), 10); stepper.refresh(); return; }
    if ((b = ev.target.closest("[data-tk]"))) { tKey = b.getAttribute("data-tk"); stepper.refresh(); }
  });

  var show = {};
  var stepper = Stepper({
    bar: app.querySelector("#bn-bar"), card: card,
    phases: [{ key: "n", label: "1 · Normalise" }, { key: "w", label: "2 · Why it helps" }, { key: "b", label: "3 · Backward" }, { key: "t", label: "4 · Training" }],
    getSteps: getSteps,
    onStep: function (i, s) { show = s.show || {}; draw(); },
    playMs: 7000,
  });
  syncT();
  (function queue(k) {                  // train the six runs one by one, so the page stays responsive
    var L = [["none", 0.3], ["bn", 0.3], ["ln", 0.3], ["none", 0.01], ["bn", 0.01], ["ln", 0.01]];
    if (k === L.length) { READY = true; stepper.refresh(); return; }
    setTimeout(function () { run(L[k][0], L[k][1]); queue(k + 1); }, k ? 20 : 150);
  })(0);
  window.BnApi = { bnHand: bnHand, colNorm: colNorm, rowNorm: rowNorm, scaleCase: scaleCase, makeSpirals: makeSpirals, initNet: initNet, fwd: fwd, backward: backward, train: train, run: run, deadFrac: deadFrac, TR: TR, VA: VA, TRA: TRA, VAA: VAA,
    steps: function () { return getSteps(); }, stepper: function () { return stepper; } };
}
