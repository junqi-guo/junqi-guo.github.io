/* Weight initialisation, step by step. Part 1: one unit with four inputs and random weights (one draw by hand, then 5,000
 * draws: the variance of a sum). Part 2: 500 random inputs through ten layers of width 128 (linear, tanh, ReLU) for four
 * weight scales; the factor n·σ² per layer, why ReLU halves the mean square, He. Part 3: the backward pass and Xavier's
 * compromise. Part 4: the symmetry problem by hand (2-2-1 network) and real training of a 10-layer tanh network from five
 * starts; "Train it yourself".
 * Self-written for the Hands-on AI & STEM Teaching Studio. Licence: MIT.
 * demo-builds/check_init.py repeats every computation in NumPy with the same random numbers and checks the gradients and
 * training runs against PyTorch.
 * URL hash: #step=N; for "Train it yourself": #act=tanh|relu, #init=zeros|small|xavier|he|large, #depth=5|10|20.
 */
function InitDemo() {
  "use strict";
  var U = window.StepperUtil;
  var app = document.getElementById("app");
  var hash = U.readHash();

  /* ---------- random numbers ---------- */
  function lcg(seed) { var s = seed >>> 0; return function () { s = (s * 1664525 + 1013904223) >>> 0; return s / 4294967296; }; }
  function normal(r) { var u1 = r(), u2 = r(); return Math.sqrt(-2 * Math.log(1 - u1)) * Math.cos(2 * Math.PI * u2); }

  /* ---------- part 1: one unit ---------- */
  var HV = [1.0, -0.5, 2.0, 0.5], SIG1 = 0.5;              // inputs of the hand example; weights ~ N(0, 0.5²)
  var SUMH2 = HV.reduce(function (s, h) { return s + h * h; }, 0);   // 5.5
  function drawWeights(seed) { var r = lcg(seed); return HV.map(function () { return SIG1 * normal(r); }); }
  function zOf(w) { return w.reduce(function (s, v, i) { return s + v * HV[i]; }, 0); }
  function manyZ(n, seed) { var r = lcg(seed), out = []; for (var k = 0; k < n; k++) { var z = 0; for (var i = 0; i < 4; i++) z += SIG1 * normal(r) * HV[i]; out.push(z); } return out; }
  function meanVar(a) { var m = 0, v = 0; a.forEach(function (x) { m += x; }); m /= a.length; a.forEach(function (x) { v += (x - m) * (x - m); }); return { m: m, v: v / a.length }; }

  /* ---------- part 2-3: deep stacks ---------- */
  var NB = 500, NW = 128, NL = 10;
  var SIGMA = { small: function () { return 0.01; }, xavier: function (nin, nout) { return Math.sqrt(2 / (nin + nout)); }, he: function (nin) { return Math.sqrt(2 / nin); }, large: function () { return 1; }, zeros: function () { return 0; } };
  var INAME = { zeros: "all zeros", small: "too small: N(0, 0.01²)", xavier: "Xavier: N(0, 2/(n_in + n_out))", he: "He: N(0, 2/n_in)", large: "too large: N(0, 1)" };
  function act(a, z) { return a === "tanh" ? Math.tanh(z) : a === "relu" ? (z > 0 ? z : 0) : z; }
  function dact(a, z) { if (a === "tanh") { var t = Math.tanh(z); return 1 - t * t; } return a === "relu" ? (z > 0 ? 1 : 0) : 1; }
  function matmul(A, B, n, k, m) { var C = new Float64Array(n * m); for (var i = 0; i < n; i++) for (var p = 0; p < k; p++) { var a = A[i * k + p]; if (a === 0) continue; for (var j = 0; j < m; j++) C[i * m + j] += a * B[p * m + j]; } return C; }
  function matmulT(D, W, n, m, k) { var C = new Float64Array(n * k); for (var i = 0; i < n; i++) for (var p = 0; p < k; p++) { var s = 0; for (var j = 0; j < m; j++) s += D[i * m + j] * W[p * m + j]; C[i * k + p] = s; } return C; }
  function rms(a) { var s = 0; for (var i = 0; i < a.length; i++) s += a[i] * a[i]; return Math.sqrt(s / a.length); }
  function std(a) { var m = 0, s = 0, i; for (i = 0; i < a.length; i++) m += a[i]; m /= a.length; for (i = 0; i < a.length; i++) s += (a[i] - m) * (a[i] - m); return Math.sqrt(s / a.length); }
  var PCACHE = {};
  function propagate(a, init) {          // forward 500 inputs through 10 layers of width 128, then a random signal backwards
    var key = a + "|" + init; if (PCACHE[key]) return PCACHE[key];
    var r = lcg(1), X = new Float64Array(NB * NW), i, l;
    for (i = 0; i < X.length; i++) X[i] = normal(r);
    var s = SIGMA[init](NW, NW), Ws = [];
    for (l = 0; l < NL; l++) { var W = new Float64Array(NW * NW); for (i = 0; i < W.length; i++) W[i] = s * normal(r); Ws.push(W); }
    var h = X, layers = [];
    for (l = 0; l < NL; l++) {
      var z = matmul(h, Ws[l], NB, NW, NW), hn = new Float64Array(z.length), d2 = 0;
      for (i = 0; i < z.length; i++) { hn[i] = act(a, z[i]); var dv = dact(a, z[i]); d2 += dv * dv; }
      layers.push({ z: z, h: hn, zrms: rms(z), hstd: std(hn), hms: rms(hn), d2: d2 / z.length });
      h = hn;
    }
    var d = new Float64Array(NB * NW); for (i = 0; i < d.length; i++) d[i] = normal(r);
    layers[NL - 1].dstd = rms(d);
    for (l = NL - 1; l >= 1; l--) {      // delta at layer l-1 = f'(z_{l-1}) * (delta_l W_l^T)
      var g = matmulT(d, Ws[l], NB, NW, NW), zp = layers[l - 1].z;
      for (i = 0; i < g.length; i++) g[i] *= dact(a, zp[i]);
      d = g; layers[l - 1].dstd = rms(d);
    }
    return (PCACHE[key] = { layers: layers, sigma: s, factor: NW * s * s });
  }
  function meanD(a, init) { var L = propagate(a, init).layers[NL - 1], s = 0; for (var i = 0; i < L.z.length; i++) s += dact(a, L.z[i]); return s / L.z.length; }
  function reluHalf() { var r = lcg(11), z2 = 0, h2 = 0, n = 20000; for (var k = 0; k < n; k++) { var z = normal(r); z2 += z * z; if (z > 0) h2 += z * z; } return { z2: z2 / n, h2: h2 / n }; }

  /* ---------- part 4: symmetry by hand (2-2-1, tanh hidden, sigmoid output, cross-entropy) ---------- */
  var XS = [1, 2], YS = 1;
  function sigmoid(z) { return 1 / (1 + Math.exp(-z)); }
  function symCalc(w) {
    var z1 = [w * XS[0] + w * XS[1], w * XS[0] + w * XS[1]], h = z1.map(Math.tanh), v = [w, w];
    var zo = v[0] * h[0] + v[1] * h[1], p = sigmoid(zo), dz = p - YS;
    var gv = h.map(function (hj) { return dz * hj; }), dh = v.map(function (vj, j) { return dz * vj * (1 - h[j] * h[j]); });
    var gW = dh.map(function (dj) { return [dj * XS[0], dj * XS[1]]; });
    return { z1: z1, h: h, zo: zo, p: p, dz: dz, gv: gv, dh: dh, gW: gW, gb: dz };
  }

  /* ---------- part 4: training ---------- */
  function makeCircle(n, seed) {
    var r = lcg(seed), X = [], Y = [];
    for (var i = 0; i < n; i++) {
      var y = r() < 0.5 ? 1 : 0, rad = y ? 0.5 * r() : 0.7 + 0.3 * r(), ang = 2 * Math.PI * r();
      X.push([rad * Math.cos(ang) + 0.05 * normal(r), rad * Math.sin(ang) + 0.05 * normal(r)]); Y.push(y);
    }
    return { X: X, Y: Y };
  }
  var TR = makeCircle(200, 1), VA = makeCircle(400, 2);
  function initNet(o) {                  // o: {depth, width, init, seed}; layer l: W (n_in x n_out, row-major), b = 0
    var r = lcg(o.seed), P = [], d = 2;
    for (var l = 0; l <= o.depth; l++) {
      var nout = l === o.depth ? 1 : o.width, s = SIGMA[o.init](d, nout), W = new Float64Array(d * nout);
      for (var i = 0; i < W.length; i++) W[i] = s * normal(r);
      P.push({ W: W, b: new Float64Array(nout), nin: d, nout: nout }); d = nout;
    }
    return P;
  }
  function flatX(X) { var A = new Float64Array(X.length * 2); X.forEach(function (x, i) { A[2 * i] = x[0]; A[2 * i + 1] = x[1]; }); return A; }
  function fwd(P, A, n, a) {             // A: n x 2 inputs (flat); returns logits and the cache of every layer
    var h = A, cache = [];
    for (var l = 0; l < P.length; l++) {
      var L = P[l], W = L.W, b = L.b, no = L.nout, ni = L.nin, z = new Float64Array(n * no), last = l === P.length - 1;
      for (var i = 0; i < n; i++) {
        var zo = i * no, ho = i * ni, j;
        for (j = 0; j < no; j++) z[zo + j] = b[j];
        for (var k = 0; k < ni; k++) { var hv = h[ho + k]; if (hv === 0) continue; var wo = k * no; for (j = 0; j < no; j++) z[zo + j] += hv * W[wo + j]; }
      }
      var hn = z; if (!last) { hn = new Float64Array(z.length); if (a === "tanh") for (i = 0; i < z.length; i++) hn[i] = Math.tanh(z[i]); else for (i = 0; i < z.length; i++) hn[i] = z[i] > 0 ? z[i] : 0; }
      cache.push({ hin: h, z: z, h: hn }); h = hn;
    }
    return { out: h, cache: cache };
  }
  function bce(z, Y) { var s = 0; for (var i = 0; i < z.length; i++) s += Math.max(z[i], 0) - z[i] * Y[i] + Math.log1p(Math.exp(-Math.abs(z[i]))); return s / z.length; }
  function acc(z, Y) { var s = 0; for (var i = 0; i < z.length; i++) s += ((z[i] > 0 ? 1 : 0) === Y[i]) ? 1 : 0; return s / z.length; }
  function grads(P, A, Y, n, a) {        // mean cross-entropy gradients for all layers
    var F = fwd(P, A, n, a), G = [], d = new Float64Array(n), i, j, k;
    for (i = 0; i < n; i++) d[i] = (sigmoid(F.out[i]) - Y[i]) / n;
    for (var l = P.length - 1; l >= 0; l--) {
      var L = P[l], W = L.W, no = L.nout, ni = L.nin, hin = F.cache[l].hin, gW = new Float64Array(W.length), gb = new Float64Array(no);
      for (i = 0; i < n; i++) {
        var ho = i * ni, dofs = i * no;
        for (j = 0; j < no; j++) gb[j] += d[dofs + j];
        for (k = 0; k < ni; k++) { var hv = hin[ho + k]; if (hv === 0) continue; var wo = k * no; for (j = 0; j < no; j++) gW[wo + j] += hv * d[dofs + j]; }
      }
      G[l] = { W: gW, b: gb };
      if (l > 0) {
        var hp = F.cache[l - 1].h, dn = new Float64Array(n * ni);
        for (i = 0; i < n; i++) for (k = 0; k < ni; k++) {
          var hk = hp[i * ni + k], slope = a === "tanh" ? 1 - hk * hk : (hk > 0 ? 1 : 0);
          if (slope === 0) continue;
          var s = 0, wo2 = k * no, do2 = i * no; for (j = 0; j < no; j++) s += d[do2 + j] * W[wo2 + j];
          dn[i * ni + k] = s * slope;
        }
        d = dn;
      }
    }
    return G;
  }
  function gnorm(g) { var s = 0; for (var i = 0; i < g.W.length; i++) s += g.W[i] * g.W[i]; return Math.sqrt(s); }
  var TRA = flatX(TR.X), VAA = flatX(VA.X), TRY = Float64Array.from(TR.Y), VAY = Float64Array.from(VA.Y);
  function layerStats(P, a) {            // std of every hidden layer's output and the norm of every hidden weight gradient, on the training set
    var n = TR.X.length, F = fwd(P, TRA, n, a), G = grads(P, TRA, TRY, n, a), out = [];
    for (var l = 0; l < P.length - 1; l++) out.push({ std: std(F.cache[l].h), g: gnorm(G[l]) });
    return out;
  }
  function train(o) {                    // o: {act, init, depth, width, seed, lr, mom, epochs, batch}
    var P = initNet(o), V = P.map(function (q) { return { W: new Float64Array(q.W.length), b: new Float64Array(q.b.length) }; });
    var r = lcg(o.seed + 100), n = TR.X.length, hist = [], start = layerStats(P, o.act);
    function rec(ep) { var zt = fwd(P, TRA, n, o.act).out, zv = fwd(P, VAA, VA.X.length, o.act).out; hist.push({ ep: ep, tl: bce(zt, TRY), vl: bce(zv, VAY), ta: acc(zt, TRY), va: acc(zv, VAY) }); }
    rec(0);
    for (var ep = 1; ep <= o.epochs; ep++) {
      var perm = []; for (var i = 0; i < n; i++) perm.push(i);
      for (i = n - 1; i > 0; i--) { var j = Math.floor(r() * (i + 1)), t = perm[i]; perm[i] = perm[j]; perm[j] = t; }
      for (var s0 = 0; s0 < n; s0 += o.batch) {
        var idx = perm.slice(s0, s0 + o.batch), m = idx.length, A = new Float64Array(2 * m), Y = new Float64Array(m);
        idx.forEach(function (k, q) { A[2 * q] = TRA[2 * k]; A[2 * q + 1] = TRA[2 * k + 1]; Y[q] = TRY[k]; });
        var G = grads(P, A, Y, m, o.act);
        for (var l = 0; l < P.length; l++) {
          var PW = P[l].W, VW = V[l].W, GW = G[l].W; for (var a = 0; a < PW.length; a++) { VW[a] = o.mom * VW[a] + GW[a]; PW[a] -= o.lr * VW[a]; }
          var Pb = P[l].b, Vb = V[l].b, Gb = G[l].b; for (a = 0; a < Pb.length; a++) { Vb[a] = o.mom * Vb[a] + Gb[a]; Pb[a] -= o.lr * Vb[a]; }
        }
      }
      rec(ep);
    }
    return { P: P, hist: hist, start: start, end: layerStats(P, o.act) };
  }
  var BASE = { act: "tanh", depth: 10, width: 32, seed: 1, lr: 0.01, mom: 0.9, epochs: 40, batch: 32 };
  var RUNS = {};
  function run(init, actn) { var k = (actn || "tanh") + init; return RUNS[k] || (RUNS[k] = train(Object.assign({}, BASE, { init: init, act: actn || "tanh" }))); }

  /* ---------- formatting ---------- */
  function f(v, k) {
    if (!isFinite(v)) return "–";
    if (Math.abs(v) < 5e-13) return "0";
    var s = v.toFixed(k == null ? 4 : k);
    if (s.indexOf(".") >= 0) s = s.replace(/0+$/, "").replace(/\.$/, "");
    if (s === "-0") s = "0";
    return s;
  }
  function g3(v) {                       // 3 significant digits, scientific for very small or large numbers
    if (!isFinite(v)) return "–"; if (v === 0) return "0";
    var e = Math.floor(Math.log10(Math.abs(v)));
    if (e < -2 || e > 3) { var m = v / Math.pow(10, e); return f(m, 2) + "×10" + sup(e); }
    return f(v, Math.max(0, 2 - e));
  }
  function gt(v) {                       // the same, for KaTeX
    if (v === 0) return "0"; var e = Math.floor(Math.log10(Math.abs(v)));
    if (e < -2 || e > 3) return f(v / Math.pow(10, e), 2) + "\\times 10^{" + e + "}";
    return f(v, Math.max(0, 2 - e));
  }
  function sup(e) { var m = { "-": "⁻", 0: "⁰", 1: "¹", 2: "²", 3: "³", 4: "⁴", 5: "⁵", 6: "⁶", 7: "⁷", 8: "⁸", 9: "⁹" }; return String(e).split("").map(function (c) { return m[c]; }).join(""); }
  function pct(v) { return f(100 * v, 1) + "%"; }
  function tbl(cols, rows) {
    return '<div class="st-wrap"><table class="st-tbl"><tr>' + cols.map(function (c) { return "<th>" + c + "</th>"; }).join("") + "</tr>" +
      rows.map(function (r) { return "<tr>" + r.map(function (c) { return "<td>" + c + "</td>"; }).join("") + "</tr>"; }).join("") + "</table></div>";
  }

  /* ---------- layout ---------- */
  var TEAL = "#0e7490", INK = "#1f2933", MUTED = "#7b8794", RED = "#b42318", BLUE = "#1d4ed8", GREEN = "#16a34a", AMBER = "#d97706", PURPLE = "#7c3aed", GREY = "#cbd2d9";
  var ICOL = { zeros: GREY, small: PURPLE, xavier: BLUE, he: GREEN, large: RED };
  app.innerHTML =
    '<div id="in-bar"></div>' +
    '<div class="in-main">' +
    '  <div class="in-plotbox"><svg id="in-top" viewBox="0 0 420 320" role="img" aria-label="The unit, the layer histograms, the ReLU picture, the small network or the loss curves"></svg>' +
    '    <div class="st-legend" id="in-legend"></div>' +
    '    <svg id="in-bot" viewBox="0 0 420 240" class="in-bot" role="img" aria-label="Second plot: the size of the signal in every layer"></svg></div>' +
    '  <div class="in-exp"><div id="in-card"></div></div>' +
    '</div>' +
    '<div class="st-sec"><h2>Train it yourself</h2>' +
    '  <p>A disc inside a ring: 200 training points, 400 validation points. A network with the chosen number of hidden layers of width 32, SGD with momentum 0.9 and learning rate 0.01, batches of 32, 40 epochs; only the starting weights change (biases start at 0). The plots show the loss curves and, for every hidden layer, the spread of its outputs and the size of its weight gradient at the start.</p>' +
    '  <div class="s2d-row"><span class="s2d-label">Activation</span><select id="in-act"><option value="tanh">tanh</option><option value="relu">ReLU</option></select>' +
    '    <span class="s2d-label">Initialisation</span><select id="in-init"><option value="zeros">all zeros</option><option value="small">too small: N(0, 0.01²)</option><option value="xavier">Xavier</option><option value="he">He</option><option value="large">too large: N(0, 1)</option></select>' +
    '    <span class="s2d-label">Hidden layers</span><select id="in-depth"><option>5</option><option>10</option><option>20</option></select></div>' +
    '  <div class="s2d-row"><button type="button" id="in-train">Train</button><span id="in-busy" class="in-busy"></span></div>' +
    '  <div class="s2d-stats" id="in-stat">Press Train.</div></div>';
  var top = app.querySelector("#in-top"), bot = app.querySelector("#in-bot"), card = app.querySelector("#in-card");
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
  function logAxis(svg, A, e0, e1) {
    for (var e = e0; e <= e1; e++) {
      el("line", { x1: A.l, x2: A.r, y1: A.Y(e), y2: A.Y(e), stroke: "#eef0f2" }, svg);
      var t = el("text", { x: A.l - 4, y: A.Y(e) + 3.5, "text-anchor": "end", "font-size": 10, fill: MUTED }, svg);
      t.textContent = e === 0 ? "1" : e === 1 ? "10" : "10" + sup(e);
    }
  }

  /* ---------- top pictures ---------- */
  function drawUnit(sh) {
    clear(top); top.setAttribute("viewBox", "0 0 420 320");
    el("rect", { x: 0, y: 0, width: 420, height: 320, fill: "#fcfcfd" }, top);
    var ys = [55, 125, 195, 265], cx = 90, ox = 320, oy = 160, w = sh.w;
    txt(cx, 22, "inputs h", { "text-anchor": "middle", "font-size": 12, fill: MUTED }, top);
    txt(ox, 22, "one unit", { "text-anchor": "middle", "font-size": 12, fill: MUTED }, top);
    HV.forEach(function (h, i) {
      var y = ys[i];
      el("line", { x1: cx + 26, y1: y, x2: ox - 42, y2: oy, stroke: w ? (w[i] > 0 ? BLUE : RED) : GREY, "stroke-width": w ? 1 + 3 * Math.abs(w[i]) : 1.5 }, top);
      var tx = cx + 26 + 0.33 * (ox - 30 - cx - 26), ty = y + 0.33 * (oy - y);
      txt(tx, ty - 6, w ? "w" + (i + 1) + " = " + f(w[i], 3) : "w" + (i + 1) + " ~ N(0, 0.5²)", { "text-anchor": "middle", "font-size": 10.5, fill: INK, class: "in-lab" }, top);
      el("circle", { cx: cx, cy: y, r: 24, fill: "#e8eefc", stroke: BLUE, "stroke-width": 1.6 }, top);
      txt(cx, y - 2, "h" + (i + 1), { "text-anchor": "middle", "font-size": 10, fill: MUTED }, top);
      txt(cx, y + 11, f(h), { "text-anchor": "middle", "font-size": 11.5, "font-weight": 700, fill: INK }, top);
    });
    el("circle", { cx: ox, cy: oy, r: 42, fill: "#fff7ed", stroke: AMBER, "stroke-width": 2 }, top);
    txt(ox, oy - 4, "z", { "text-anchor": "middle", "font-size": 11, fill: MUTED }, top);
    txt(ox, oy + 12, w ? f(zOf(w), 4) : "Σ wᵢhᵢ", { "text-anchor": "middle", "font-size": 12.5, "font-weight": 700, fill: INK }, top);
  }
  function drawZHist(sh) {
    clear(top);
    var zs = manyZ(5000, 5), mv = meanVar(zs), lo = -4.5, hi = 4.5, nb = 36, cnt = new Array(nb).fill(0);
    zs.forEach(function (z) { var k = Math.floor((z - lo) / (hi - lo) * nb); if (k >= 0 && k < nb) cnt[k]++; });
    var dens = cnt.map(function (c) { return c / zs.length / ((hi - lo) / nb); }), ymax = 0.42;
    var A = axes(top, lo, hi, 0, ymax, "z = w₁h₁ + w₂h₂ + w₃h₃ + w₄h₄ for 5,000 random weight draws", "density", 320);
    [-4, -2, 0, 2, 4].forEach(function (v) { txt(A.X(v), A.b + 13, v, { "text-anchor": "middle", "font-size": 10, fill: MUTED }, top); });
    [0, 0.1, 0.2, 0.3, 0.4].forEach(function (v) { txt(A.l - 4, A.Y(v) + 3.5, v, { "text-anchor": "end", "font-size": 10, fill: MUTED }, top); });
    dens.forEach(function (d, k) { var x0 = A.X(lo + k * (hi - lo) / nb), x1 = A.X(lo + (k + 1) * (hi - lo) / nb); el("rect", { x: x0, y: A.Y(d), width: x1 - x0 - 0.6, height: A.Y(0) - A.Y(d), fill: BLUE, opacity: 0.55 }, top); });
    var v = SIG1 * SIG1 * SUMH2, pth = "";
    for (var k = 0; k <= 120; k++) { var x = lo + (hi - lo) * k / 120; pth += (k ? "L" : "M") + A.X(x).toFixed(1) + "," + A.Y(Math.exp(-x * x / (2 * v)) / Math.sqrt(2 * Math.PI * v)).toFixed(1); }
    el("path", { d: pth, fill: "none", stroke: AMBER, "stroke-width": 2.2 }, top);
    txt(A.r - 6, A.t + 16, "sample variance " + f(mv.v, 3), { "text-anchor": "end", "font-size": 11.5, fill: BLUE, "font-weight": 700, class: "in-lab" }, top);
    txt(A.r - 6, A.t + 32, "formula 0.25 × 5.5 = " + f(v, 3), { "text-anchor": "end", "font-size": 11.5, fill: AMBER, "font-weight": 700, class: "in-lab" }, top);
  }
  function drawRidge(sh) {               // histograms of the outputs of all ten layers, stacked
    clear(top); top.setAttribute("viewBox", "0 0 420 340");
    var R = propagate(sh.act, sh.init), Ls = R.layers, lo, hi, nb = 40;
    if (sh.act === "tanh") { lo = -1; hi = 1; } else { var s1 = Ls[0].hms; hi = 3 * s1; lo = sh.act === "relu" ? 0 : -hi; }
    var l0 = 92, r0 = 404, rowH = 30, t0 = 22;
    el("rect", { x: 0, y: 0, width: 420, height: 340, fill: "#fcfcfd" }, top);
    txt(8, 14, "layer", { "font-size": 10.5, fill: MUTED }, top);
    txt(l0 - 4, 14, "std", { "text-anchor": "end", "font-size": 10.5, fill: MUTED }, top);
    txt((l0 + r0) / 2, 14, sh.act + " outputs, " + INAME[sh.init].split(":")[0] + " (same x-range in every row)", { "text-anchor": "middle", "font-size": 10.5, fill: MUTED }, top);
    Ls.forEach(function (L, l) {
      var cnt = new Array(nb).fill(0), clip = 0, base = t0 + (l + 1) * rowH;
      for (var i = 0; i < L.h.length; i++) { var k = Math.floor((L.h[i] - lo) / (hi - lo) * nb); if (k < 0 || k >= nb) { clip++; k = k < 0 ? 0 : nb - 1; } cnt[k]++; }
      var mx = Math.max.apply(null, cnt), pth = "M" + l0 + "," + base;
      cnt.forEach(function (c, k) { var x0 = l0 + (r0 - l0) * k / nb, x1 = l0 + (r0 - l0) * (k + 1) / nb, y = base - (rowH * 1.25) * Math.sqrt(c / mx); pth += "L" + x0.toFixed(1) + "," + y.toFixed(1) + "L" + x1.toFixed(1) + "," + y.toFixed(1); });
      pth += "L" + r0 + "," + base + "Z";
      el("path", { d: pth, fill: ICOL[sh.init], opacity: 0.35, stroke: ICOL[sh.init], "stroke-width": 1 }, top);
      el("line", { x1: l0, x2: r0, y1: base, y2: base, stroke: "#9aa5b1", "stroke-width": 0.6 }, top);
      txt(8, base - 4, l + 1, { "font-size": 10.5, "font-weight": 700, fill: INK }, top);
      txt(l0 - 4, base - 4, g3(L.hstd), { "text-anchor": "end", "font-size": 9, fill: MUTED }, top);
      if (clip > 0.2 * L.h.length) txt(r0 - 2, base - 4, Math.round(100 * clip / L.h.length) + "% off scale", { "text-anchor": "end", "font-size": 9.5, fill: RED, class: "in-lab" }, top);
    });
    var yb = t0 + (NL + 1) * rowH - 12;
    [lo, (lo + hi) / 2, hi].forEach(function (v, k) { txt(l0 + (r0 - l0) * k / 2, yb + 14, f(v, 2), { "text-anchor": "middle", "font-size": 10, fill: MUTED }, top); });
  }
  function drawRelu() {
    clear(top);
    var A = axes(top, -3.2, 3.2, 0, 4.2, "z ~ N(0, 1)", "", 320), q = reluHalf(), pz = "", pq = "", pn = "";
    [-3, -2, -1, 0, 1, 2, 3].forEach(function (v) { txt(A.X(v), A.b + 13, v, { "text-anchor": "middle", "font-size": 10, fill: MUTED }, top); });
    function dens(x) { return Math.exp(-x * x / 2) / Math.sqrt(2 * Math.PI); }
    var sc = 4 / 0.6;
    for (var k = 0; k <= 160; k++) {
      var x = -3.2 + 6.4 * k / 160, y = x * x * dens(x) * sc;
      pz += (k ? "L" : "M") + A.X(x).toFixed(1) + "," + A.Y(dens(x) * sc).toFixed(1);
      if (x >= 0) pq += (pq ? "L" : "M" + A.X(0).toFixed(1) + "," + A.Y(0).toFixed(1) + "L") + A.X(x).toFixed(1) + "," + A.Y(y).toFixed(1);
      else pn += (pn ? "L" : "M" + A.X(-3.2).toFixed(1) + "," + A.Y(0).toFixed(1) + "L") + A.X(x).toFixed(1) + "," + A.Y(y).toFixed(1);
    }
    el("path", { d: pn + "L" + A.X(0).toFixed(1) + "," + A.Y(0).toFixed(1) + "Z", fill: GREY, opacity: 0.6, stroke: MUTED, "stroke-dasharray": "4 3" }, top);
    el("path", { d: pq + "L" + A.X(3.2).toFixed(1) + "," + A.Y(0).toFixed(1) + "Z", fill: GREEN, opacity: 0.35, stroke: GREEN }, top);
    el("path", { d: pz, fill: "none", stroke: BLUE, "stroke-width": 2 }, top);
    el("line", { x1: A.X(0), x2: A.X(0), y1: A.t, y2: A.b, stroke: INK, "stroke-width": 1, "stroke-dasharray": "3 3" }, top);
    txt(A.X(-1.9), A.Y(1.1), "z < 0: ReLU gives 0", { "text-anchor": "middle", "font-size": 11, fill: MUTED, class: "in-lab" }, top);
    txt(A.X(1.9), A.Y(1.1), "z > 0: ReLU keeps z²", { "text-anchor": "middle", "font-size": 11, fill: GREEN, "font-weight": 700, class: "in-lab" }, top);
    txt(A.r - 6, A.t + 16, "20,000 samples: E[z²] = " + f(q.z2, 3) + ", E[ReLU(z)²] = " + f(q.h2, 3), { "text-anchor": "end", "font-size": 11, fill: INK, "font-weight": 700, class: "in-lab" }, top);
  }
  function drawSym(sh) {
    clear(top); top.setAttribute("viewBox", "0 0 420 320");
    el("rect", { x: 0, y: 0, width: 420, height: 320, fill: "#fcfcfd" }, top);
    var c = symCalc(sh.w), xs = [[60, 100], [60, 220]], hs = [[210, 100], [210, 220]], o = [355, 160];
    xs.forEach(function (p, i) { hs.forEach(function (q, j) { el("line", { x1: p[0] + 22, y1: p[1], x2: q[0] - 32, y2: q[1], stroke: sh.w === 0 ? GREY : BLUE, "stroke-width": 1.6, "stroke-dasharray": sh.w === 0 ? "4 4" : "" }, top); }); });
    hs.forEach(function (q) { el("line", { x1: q[0] + 32, y1: q[1], x2: o[0] - 36, y2: o[1], stroke: sh.w === 0 ? GREY : BLUE, "stroke-width": 1.6, "stroke-dasharray": sh.w === 0 ? "4 4" : "" }, top); });
    txt(135, 60, "every weight = " + f(sh.w), { "text-anchor": "middle", "font-size": 11.5, fill: INK, "font-weight": 700, class: "in-lab" }, top);
    xs.forEach(function (p, i) { el("circle", { cx: p[0], cy: p[1], r: 22, fill: "#f1f5f9", stroke: MUTED, "stroke-width": 1.5 }, top); txt(p[0], p[1] + 4, "x" + (i + 1) + " = " + XS[i], { "text-anchor": "middle", "font-size": 11, fill: INK }, top); });
    hs.forEach(function (q, j) {
      el("circle", { cx: q[0], cy: q[1], r: 32, fill: "#e8eefc", stroke: BLUE, "stroke-width": 1.8 }, top);
      txt(q[0], q[1] - 4, "h" + (j + 1), { "text-anchor": "middle", "font-size": 10, fill: MUTED }, top);
      txt(q[0], q[1] + 11, f(c.h[j], 4), { "text-anchor": "middle", "font-size": 11.5, "font-weight": 700, fill: INK }, top);
      txt(q[0], q[1] + 48, "∂L/∂w = (" + f(c.gW[j][0], 4) + ", " + f(c.gW[j][1], 4) + ")", { "text-anchor": "middle", "font-size": 10, fill: RED, class: "in-lab" }, top);
    });
    el("circle", { cx: o[0], cy: o[1], r: 36, fill: "#fff7ed", stroke: AMBER, "stroke-width": 2 }, top);
    txt(o[0], o[1] - 2, "p = " + f(c.p, 4), { "text-anchor": "middle", "font-size": 11, "font-weight": 700, fill: INK }, top);
    txt(o[0], o[1] + 12, "y = 1", { "text-anchor": "middle", "font-size": 10, fill: MUTED }, top);
    txt(210, 300, sh.w === 0 ? "both hidden units output 0, and their weights get no gradient" : "two hidden units, identical values, identical gradients", { "text-anchor": "middle", "font-size": 11.5, fill: INK, class: "in-lab" }, top);
  }
  function drawCurves(sh) {
    clear(top);
    var A = axes(top, 0, sh.runs[0].hist.length - 1, 0, sh.ymax || 1, "epoch", "validation loss", 320);
    var E = sh.runs[0].hist.length - 1;
    [0, E / 4, E / 2, 3 * E / 4, E].forEach(function (v) { txt(A.X(v), A.b + 13, v, { "text-anchor": "middle", "font-size": 10, fill: MUTED }, top); });
    var ym = sh.ymax || 1, yt = []; for (var q0 = 0; q0 <= ym + 1e-9; q0 += 0.25) yt.push(q0);
    yt.forEach(function (v) { el("line", { x1: A.l, x2: A.r, y1: A.Y(v), y2: A.Y(v), stroke: "#eef0f2" }, top); txt(A.l - 4, A.Y(v) + 3.5, v, { "text-anchor": "end", "font-size": 10, fill: MUTED }, top); });
    el("line", { x1: A.l, x2: A.r, y1: A.Y(Math.LN2), y2: A.Y(Math.LN2), stroke: MUTED, "stroke-dasharray": "4 3" }, top);
    txt(A.r - 4, A.Y(Math.LN2) + 14, "ln 2 = 0.693: always 50%", { "text-anchor": "end", "font-size": 10, fill: MUTED, class: "in-lab" }, top);
    sh.runs.forEach(function (R) { el("path", { d: R.hist.map(function (q, i) { return (i ? "L" : "M") + A.X(q.ep).toFixed(1) + "," + A.Y(Math.min(ym, q.vl)).toFixed(1); }).join(""), fill: "none", stroke: R.col, "stroke-width": 2.1, "stroke-dasharray": R.dash || "" }, top); });
  }

  /* ---------- bottom pictures ---------- */
  function drawBot(sh) {
    clear(bot); var s = sh.bot; if (!s) { bot.style.display = "none"; return; } bot.style.display = "";
    var A, key = s.key || "zrms";
    if (s.type === "layers") {           // size of the signal per layer, log scale, one line per configuration
      var series = s.series.map(function (q) { var R = propagate(q.act, q.init); return { col: q.col || ICOL[q.init], dash: q.dash, v: R.layers.map(function (L) { return L[key]; }), pred: q.pred ? predict(q.act, q.init, key) : null }; });
      var all = []; series.forEach(function (q) { all = all.concat(q.v); if (q.pred) all = all.concat(q.pred); });
      var e0 = Math.floor(Math.log10(Math.min.apply(null, all))), e1 = Math.ceil(Math.log10(Math.max.apply(null, all)));
      if (e1 - e0 < 2) { e0 -= 1; e1 += 1; }
      A = axes(bot, 0.5, 10.5, e0, e1, "layer", key === "dstd" ? "size of the gradient signal" : key === "hstd" ? "std of the outputs" : "size of z (root mean square)");
      for (var l = 1; l <= 10; l++) txt(A.X(l), A.b + 13, l, { "text-anchor": "middle", "font-size": 10, fill: MUTED }, bot);
      var step = Math.max(1, Math.ceil((e1 - e0) / 7)); for (var e = e0; e <= e1; e += step) { el("line", { x1: A.l, x2: A.r, y1: A.Y(e), y2: A.Y(e), stroke: "#eef0f2" }, bot); txt(A.l - 4, A.Y(e) + 3.5, e === 0 ? "1" : e === 1 ? "10" : "10" + sup(e), { "text-anchor": "end", "font-size": 10, fill: MUTED }, bot); }
      series.forEach(function (q) {
        if (q.pred) el("path", { d: q.pred.map(function (v, i) { return (i ? "L" : "M") + A.X(i + 1).toFixed(1) + "," + A.Y(Math.log10(v)).toFixed(1); }).join(""), fill: "none", stroke: q.col, "stroke-width": 1.4, "stroke-dasharray": "5 4", opacity: 0.9 }, bot);
        el("path", { d: q.v.map(function (v, i) { return (i ? "L" : "M") + A.X(i + 1).toFixed(1) + "," + A.Y(Math.log10(v)).toFixed(1); }).join(""), fill: "none", stroke: q.col, "stroke-width": 1.8 }, bot);
        q.v.forEach(function (v, i) { el("circle", { cx: A.X(i + 1), cy: A.Y(Math.log10(v)), r: 3, fill: q.col }, bot); });
      });
    } else if (s.type === "bars") {      // start statistics of a training run: std of outputs and gradient norm per layer
      var st = s.stats, vals = st.map(function (q) { return q.g; }).concat(st.map(function (q) { return q.std; })).filter(function (v) { return v > 0; });
      var lo2 = vals.length ? Math.floor(Math.log10(Math.min.apply(null, vals))) : -3, hi2 = vals.length ? Math.ceil(Math.log10(Math.max.apply(null, vals))) : 1;
      if (hi2 - lo2 < 2) lo2 = hi2 - 2;
      A = axes(bot, 0.5, st.length + 0.5, lo2, hi2, "hidden layer (at the start of training)", "log scale");
      var stp = Math.max(1, Math.ceil((hi2 - lo2) / 6)); for (var e2 = lo2; e2 <= hi2; e2 += stp) { el("line", { x1: A.l, x2: A.r, y1: A.Y(e2), y2: A.Y(e2), stroke: "#eef0f2" }, bot); txt(A.l - 4, A.Y(e2) + 3.5, e2 === 0 ? "1" : e2 === 1 ? "10" : "10" + sup(e2), { "text-anchor": "end", "font-size": 10, fill: MUTED }, bot); }
      var bw = (A.r - A.l) / st.length * 0.36;
      st.forEach(function (q, i) {
        [[q.std, TEAL, -1], [q.g, RED, 1]].forEach(function (b) { if (!(b[0] > 0)) return; var y = A.Y(Math.max(lo2, Math.log10(b[0]))); el("rect", { x: A.X(i + 1) + (b[2] < 0 ? -bw : 0), y: y, width: bw, height: Math.max(0.5, A.b - y), fill: b[1], opacity: 0.8 }, bot); });
        if (st.length <= 10 || (i + 1) % 2 === 0) txt(A.X(i + 1), A.b + 13, i + 1, { "text-anchor": "middle", "font-size": 10, fill: MUTED }, bot);
      });
      if (!(vals.length)) txt((A.l + A.r) / 2, (A.t + A.b) / 2, "all outputs and gradients are exactly 0", { "text-anchor": "middle", "font-size": 12, fill: RED, "font-weight": 700 }, bot);
    }
  }
  function predict(a, init, key) {       // the variance recursion: Var(z_{l+1}) = n σ² c Var(z_l), c = 1 (linear) or 1/2 (ReLU)
    var R = propagate(a, init), k = R.factor, out = [], v = k;                  // Var(z_1) = n σ² E[x²] = n σ²
    for (var l = 0; l < NL; l++) { out.push(Math.sqrt(v)); v *= k * (a === "relu" ? 0.5 : 1); }
    if (key === "dstd") { out = []; var d = 1; for (l = NL - 1; l >= 0; l--) { out.unshift(Math.sqrt(d)); d *= k * (a === "relu" ? 0.5 : 1); } }
    return out;
  }
  function draw() {
    var sh = show;
    if (sh.unit) drawUnit(sh.unit); else if (sh.zhist) drawZHist(sh); else if (sh.ridge) drawRidge(sh.ridge); else if (sh.relu) drawRelu(); else if (sh.sym) drawSym(sh.sym); else if (sh.curves) drawCurves(sh.curves);
    drawBot(sh);
    app.querySelector("#in-legend").innerHTML = (sh.legend || []).map(function (q) { return '<span><i style="background:' + q[0] + '"></i>' + q[1] + "</span>"; }).join("");
  }

  /* ---------- the steps ---------- */
  var wSeed = 3, rInit = "xavier", lInit = "small", rAct = "relu", symW = 0.3, READY = false;
  function initBtns(cur, list, attr) { return '<div class="in-btns">' + list.map(function (q) { return '<button type="button" data-' + attr + '="' + q + '"' + (q === cur ? ' class="on"' : "") + ">" + INAME[q].split(":")[0] + "</button>"; }).join("") + "</div>"; }
  function at(a, init, l, key) { return propagate(a, init).layers[l - 1][key || "zrms"]; }
  function getSteps() {
    var st = [], w = drawWeights(wSeed), zs = manyZ(5000, 5), mv = meanVar(zs);
    // ---------------- 1 · one unit ----------------
    st.push({ phase: "u", title: "One unit, random weights",
      text: "A unit adds up its inputs, each multiplied by a weight: $z = \\sum_i w_i h_i$. Before training the weights are random numbers, here drawn from a normal distribution with mean 0 and standard deviation 0.5. Take the four inputs $h = (1,\\ -0.5,\\ 2,\\ 0.5)$. One draw of the weights gives $z = " + f(zOf(w), 4) + "$; press the button for another draw. The question of this experiment: how large is $z$ <i>typically</i>, and what does that depend on? Because the weights are random, $z$ is a random number too, and its size is measured by its variance.",
      tex: ["z = " + w.map(function (v, i) { return "(" + f(v, 3) + ")(" + f(HV[i]) + ")"; }).join(" + ") + " = " + f(zOf(w), 4)],
      html: tbl(["i", "hᵢ", "wᵢ", "wᵢ hᵢ"], HV.map(function (h, i) { return [i + 1, f(h), f(w[i], 4), f(w[i] * h, 4)]; })) + '<div class="in-btns"><button type="button" data-w="1">Draw new weights</button></div>',
      show: { unit: { w: w }, legend: [[BLUE, "positive weight"], [RED, "negative weight"]] } });
    st.push({ phase: "u", title: "The variance of a sum",
      text: "Each term $w_i h_i$ has mean 0, because $\\mathbb E[w_i] = 0$, and variance $\\mathbb E[w_i^2]\\,h_i^2 = \\sigma_w^2 h_i^2$. The weights are drawn independently, so the variances of the terms add up. With $n$ inputs the result is $n\\,\\sigma_w^2$ times the <b>mean square</b> of the inputs, $\\overline{h^2} = \\tfrac1n\\sum_i h_i^2$. Here $\\overline{h^2} = 5.5/4 = 1.375$ and $n\\sigma_w^2 = 4 \\times 0.25 = 1$, so $\\operatorname{Var}(z) = 1.375$. The histogram of 5,000 draws agrees: sample variance " + f(mv.v, 3) + ". This one formula is the whole story of initialisation: the factor $n\\,\\sigma_w^2$ decides whether a layer makes its signal larger or smaller.",
      tex: ["\\operatorname{Var}(w_i h_i) = \\mathbb E[w_i^2]\\,h_i^2 - \\big(\\mathbb E[w_i]\\,h_i\\big)^2 = \\sigma_w^2\\, h_i^2", "\\operatorname{Var}(z) = \\sum_{i=1}^{n} \\sigma_w^2 h_i^2 = n\\,\\sigma_w^2\\;\\overline{h^2}", "= 4 \\times 0.25 \\times \\frac{1 + 0.25 + 4 + 0.25}{4} = 1.375"],
      show: { zhist: true, legend: [[BLUE, "5,000 draws of z"], [AMBER, "normal curve with variance 1.375"]] } });
    // ---------------- 2 · deep stacks ----------------
    var k = { small: NW * 1e-4, xavier: 1, he: 2, large: NW };
    st.push({ phase: "d", title: "Ten layers multiply the factor",
      text: "Now 500 random inputs of dimension 128 (each entry $\\sim N(0,1)$, so $\\overline{x^2} \\approx 1$) pass through ten layers of width $n = 128$ <b>without</b> an activation function, each with fresh random weights. By the formula every layer multiplies the variance by $n\\sigma_w^2$, so after $L$ layers it is $(n\\sigma_w^2)^L$. With $\\sigma_w = 0.01$ the factor is $128 \\times 10^{-4} = 0.0128$ and the signal has shrunk to " + g3(at("linear", "small", 10)) + " by layer 10; with $\\sigma_w = 1$ it is 128 and the signal reaches " + g3(at("linear", "large", 10)) + ". With $\\sigma_w^2 = 1/n$ the factor is exactly 1 and the size stays near 1 (" + g3(at("linear", "xavier", 10)) + " in layer 10). In the lower plot the dashed lines are the formula, the dots the measurement. Choose the scale with the buttons.",
      tex: ["\\operatorname{Var}(z_L) = (n\\,\\sigma_w^2)^L\\,\\overline{x^2}", "n\\sigma_w^2 = 128 \\times " + (lInit === "small" ? "0.01^2" : lInit === "large" ? "1^2" : lInit === "he" ? "\\tfrac{2}{128}" : "\\tfrac{1}{128}") + " = " + f(k[lInit], 4), "\\sqrt{(n\\sigma_w^2)^{10}} = " + gt(Math.pow(k[lInit], 5)) + ", \\ \\ \\text{measured } " + gt(at("linear", lInit, 10))],
      html: initBtns(lInit, ["small", "xavier", "he", "large"], "linit") + tbl(["layer", "formula √(nσ²)ᴸ", "measured size of z"], [1, 2, 5, 10].map(function (l) { return [l, g3(Math.pow(k[lInit], l / 2)), g3(at("linear", lInit, l))]; })),
      show: { ridge: { act: "linear", init: lInit }, bot: { type: "layers", series: [{ act: "linear", init: lInit, pred: true }] }, legend: [[ICOL[lInit], "linear network, " + INAME[lInit].split(":")[0]], [MUTED, "dashed: formula"]] } });
    st.push({ phase: "d", title: "tanh with σ² = 1/n (Xavier)",
      text: "A real network has an activation function between the layers. Near 0, tanh behaves like the identity ($\\tanh z \\approx z$), so the variance argument still holds and $\\sigma_w^2 = 1/n$ is the right scale; this is <b>Xavier</b> (Glorot) initialisation for a square layer. The histograms stay well spread. The signal still shrinks slowly, from " + f(at("tanh", "xavier", 1, "hstd"), 3) + " in layer 1 to " + f(at("tanh", "xavier", 10, "hstd"), 3) + " in layer 10, because $|\\tanh z| < |z|$: the larger inputs are squeezed, so $\\mathbb E[\\tanh(z)^2]$ is a bit smaller than $\\operatorname{Var}(z)$. A slow shrink like this is harmless over ten layers.",
      tex: ["\\tanh z = z - \\tfrac{z^3}{3} + \\dots \\approx z \\ \\text{ for small } z \\ \\Rightarrow\\ \\sigma_w^2 = \\frac1n = \\frac{1}{128}", "\\text{std of the outputs: layer 1: } " + f(at("tanh", "xavier", 1, "hstd"), 3) + ", \\ \\text{layer 10: } " + f(at("tanh", "xavier", 10, "hstd"), 3)],
      show: { ridge: { act: "tanh", init: "xavier" }, bot: { type: "layers", key: "hstd", series: [{ act: "tanh", init: "xavier" }, { act: "tanh", init: "small" }, { act: "tanh", init: "large" }] }, legend: [[BLUE, "tanh, Xavier"], [PURPLE, "tanh, too small"], [RED, "tanh, too large"]] } });
    var Lg = propagate("tanh", "large").layers;
    st.push({ phase: "d", title: "Too large: tanh saturates",
      text: "With $\\sigma_w = 1$ each unit adds 128 terms of size about 1, so $z$ has a standard deviation of about $\\sqrt{128} \\approx 11$. tanh squeezes almost all of these values to −1 or +1: the histograms pile up at both ends in every layer, and the std of the outputs is " + f(Lg[9].hstd, 3) + " everywhere. A large std is therefore no proof of a healthy network. The slope $1 - \\tanh^2 z$ is close to 0 for most units: on average only " + f(Lg[9].hstd > 0 ? meanD("tanh", "large") : 0, 3) + " in layer 10, against " + f(meanD("tanh", "xavier"), 3) + " with Xavier. Every unit behaves like a hard switch, and the network computes a jumpy function of its input.",
      tex: ["\\operatorname{std}(z) \\approx \\sqrt{n\\,\\sigma_w^2\\,\\overline{h^2}} \\approx \\sqrt{128 \\times 0.93} \\approx " + f(at("tanh", "large", 10), 1), "\\text{mean slope } \\overline{1 - \\tanh^2 z}:\\ \\ " + f(meanD("tanh", "large"), 3) + "\\ (\\sigma_w = 1), \\quad " + f(meanD("tanh", "xavier"), 3) + "\\ (\\text{Xavier})"],
      show: { ridge: { act: "tanh", init: "large" }, bot: { type: "layers", key: "hstd", series: [{ act: "tanh", init: "xavier" }, { act: "tanh", init: "large" }] }, legend: [[RED, "tanh, too large"], [BLUE, "tanh, Xavier"]] } });
    var q = reluHalf();
    st.push({ phase: "d", title: "Why ReLU halves the mean square",
      text: "ReLU sets every negative input to 0 and keeps the positive ones. If $z$ is symmetric around 0, which it is when the weights have mean 0, then exactly half of the area under $z^2\\,p(z)$ lies on each side of 0 (blue curve: $p(z)$; shaded: $z^2 p(z)$). ReLU keeps the green half and removes the grey half, so $\\mathbb E[\\operatorname{ReLU}(z)^2] = \\tfrac12 \\operatorname{Var}(z)$. 20,000 samples give " + f(q.h2, 3) + " against " + f(q.z2, 3) + ". In the variance formula of step 2 the mean square $\\overline{h^2}$ of the next layer's inputs is therefore only half of $\\operatorname{Var}(z)$: with $\\sigma_w^2 = 1/n$ a ReLU network loses half of its variance in every layer.",
      tex: ["\\mathbb E[\\operatorname{ReLU}(z)^2] = \\int_0^\\infty z^2\\,p(z)\\,dz = \\tfrac12\\int_{-\\infty}^{\\infty} z^2\\,p(z)\\,dz = \\tfrac12\\operatorname{Var}(z)", "\\text{samples: } " + f(q.h2, 3) + " \\approx \\tfrac12 \\times " + f(q.z2, 3)],
      show: { relu: true, legend: [[BLUE, "density p(z)"], [GREEN, "z² p(z), kept by ReLU"], [GREY, "z² p(z), set to 0"]] } });
    st.push({ phase: "d", title: "He initialisation",
      text: "To make up for the factor ½, <b>He</b> (Kaiming) initialisation doubles the variance: $\\sigma_w^2 = 2/n$. Then the factor per layer is $n \\cdot \\tfrac2n \\cdot \\tfrac12 = 1$ and the size of $z$ should stay at $\\sqrt 2 \\approx 1.41$ through all ten layers. Measured: " + f(at("relu", "he", 1), 3) + " in layer 1 and " + f(at("relu", "he", 10), 3) + " in layer 10. The formula describes the average over all possible weights; with only 128 units per layer each actual factor is a little above or below 1, and ten of them multiply to a drift of this size, up or down depending on the draw. With Xavier the factor is ½: after ten layers the size has shrunk by $\\sqrt{0.5^{10}} \\approx 0.031$, from " + f(at("relu", "xavier", 1), 3) + " to " + f(at("relu", "xavier", 10), 3) + ". Compare the histograms with the buttons.",
      tex: ["\\operatorname{Var}(z_{l+1}) = n\\,\\sigma_w^2 \\cdot \\tfrac12 \\operatorname{Var}(z_l)", "\\sigma_w^2 = \\frac2n:\\ \\ \\text{factor } 128 \\cdot \\tfrac{2}{128} \\cdot \\tfrac12 = 1, \\qquad \\sigma_w^2 = \\frac1n:\\ \\ \\text{factor } \\tfrac12"],
      html: initBtns(rInit, ["xavier", "he"], "rinit"),
      show: { ridge: { act: "relu", init: rInit }, bot: { type: "layers", series: [{ act: "relu", init: "he", pred: true }, { act: "relu", init: "xavier", pred: true }] }, legend: [[GREEN, "ReLU, He"], [BLUE, "ReLU, Xavier"], [MUTED, "dashed: formula"]] } });
    // ---------------- 3 · backward ----------------
    st.push({ phase: "b", title: "Gradients travel through the same layers",
      text: "Backpropagation (E4.4) sends the error signal $\\boldsymbol\\delta$ back through the layers: multiply by $W^\\top$, then by the slope $f'(z)$. The same variance argument applies, with two changes: the sum now runs over the $n_{\\text{out}}$ units of the next layer, and the slope contributes $\\mathbb E[f'(z)^2]$ (½ for ReLU, about 1 for tanh near 0). Here a random error signal of size 1 enters at layer 10 and is sent back to layer 1. With He and ReLU it arrives with size " + f(at("relu", "he", 1, "dstd"), 3) + ", with Xavier and ReLU only " + f(at("relu", "xavier", 1, "dstd"), 3) + ". With $\\sigma_w = 1$ and tanh it <b>explodes</b> to " + g3(at("tanh", "large", 1, "dstd")) + ": the slopes are small, but $n\\sigma_w^2 \\cdot \\mathbb E[f'^2] = 128 \\times " + f(propagate("tanh", "large").layers[4].d2, 3) + " \\approx " + f(128 * propagate("tanh", "large").layers[4].d2, 1) + "$ is still larger than 1. Saturated tanh units do not make the gradients vanish here; they make them huge and erratic.",
      tex: ["\\delta^{(l-1)}_i = f'(z^{(l-1)}_i)\\sum_{j=1}^{n_{\\text{out}}} w_{ij}\\,\\delta^{(l)}_j", "\\operatorname{Var}(\\delta^{(l-1)}) = n_{\\text{out}}\\,\\sigma_w^2\\;\\mathbb E[f'(z)^2]\\;\\operatorname{Var}(\\delta^{(l)})", "\\text{ReLU, He: } 128 \\cdot \\tfrac{2}{128} \\cdot \\tfrac12 = 1"],
      show: { ridge: { act: "relu", init: "he" }, bot: { type: "layers", key: "dstd", series: [{ act: "relu", init: "he", pred: true }, { act: "relu", init: "xavier", pred: true }, { act: "tanh", init: "large", col: AMBER }] }, legend: [[GREEN, "ReLU, He"], [BLUE, "ReLU, Xavier"], [AMBER, "tanh, too large"], [MUTED, "dashed: formula"]] } });
    st.push({ phase: "b", title: "Xavier: forward and backward at once",
      text: "In a square layer forward and backward want the same variance. Most layers are not square: a first layer from 784 pixels to 256 units would need $\\sigma_w^2 = 1/784$ to keep the forward signal and $1/256$ to keep the backward one. Glorot and Bengio (2010) took the compromise $\\sigma_w^2 = 2/(n_{\\text{in}} + n_{\\text{out}}) = 2/1040$, for which neither factor is exactly 1 but neither is far from it: forward $784 \\times 2/1040 = 1.51$, backward $256 \\times 2/1040 = 0.49$. He et al. (2015) showed that keeping one direction exact is enough in practice. PyTorch lets you choose: <code>kaiming_normal_(W, mode=\"fan_in\")</code> keeps the forward pass, <code>mode=\"fan_out\"</code> the backward pass.",
      tex: ["\\text{forward: } n_{\\text{in}}\\sigma_w^2 = 1, \\qquad \\text{backward: } n_{\\text{out}}\\sigma_w^2 = 1", "\\text{Xavier: } \\sigma_w^2 = \\frac{2}{n_{\\text{in}} + n_{\\text{out}}} = \\frac{2}{784 + 256} = 0.00192", "784 \\times 0.00192 = 1.51, \\qquad 256 \\times 0.00192 = 0.49"],
      html: tbl(["rule", "σ²", "forward n_in σ²", "backward n_out σ²"], [["forward only", "1/784", "1", "0.33"], ["backward only", "1/256", "3.06", "1"], ["Xavier", "2/1040", "1.51", "0.49"], ["He, fan_in", "2/784", "2 (× ½ ReLU)", "0.65 (× ½)"]]),
      show: { ridge: { act: "tanh", init: "xavier" }, bot: { type: "layers", key: "dstd", series: [{ act: "tanh", init: "xavier" }, { act: "relu", init: "he", pred: true }] }, legend: [[BLUE, "tanh, Xavier: gradient signal"], [GREEN, "ReLU, He: gradient signal"]] } });
    // ---------------- 4 · symmetry and training ----------------
    var c = symCalc(symW);
    st.push({ phase: "t", title: "Why not start from zero? The symmetry problem",
      text: (symW === 0 ? "With <b>all weights 0</b> it is worse still. Every hidden output is $\\tanh 0 = 0$, so the output weights get the gradient $\\delta\\,h_j = 0$, and the hidden weights get $\\delta\\,v_j\\,(1 - h_j^2)\\,x_i = 0$ because $v_j = 0$. Only the output bias moves. After the step everything is as before: the network never leaves zero." : "If all weights start with the <b>same</b> value, here 0.3, both hidden units compute the same value $h_1 = h_2 = \\tanh(0.9) = " + f(c.h[0], 4) + "$ and backpropagation gives them exactly the same gradient. After the update they are still identical, and after the next one, forever: the layer behaves like a single unit, however many units it has. Random initial weights break this <b>symmetry</b>.") + " Biases may start at 0, because the random weights already make the units different. Switch between the two cases with the buttons.",
      tex: ["z_j = " + f(symW) + " \\cdot 1 + " + f(symW) + " \\cdot 2 = " + f(c.z1[0], 4) + ", \\quad h_j = \\tanh " + f(c.z1[0], 4) + " = " + f(c.h[0], 4) + "\\ \\ (j = 1, 2)", "\\delta = p - y = " + f(c.p, 4) + " - 1 = " + f(c.dz, 4), "\\frac{\\partial L}{\\partial w_{j\\,\\cdot}} = \\delta\\, v_j (1 - h_j^2)\\, \\mathbf x = (" + f(c.gW[0][0], 4) + ",\\ " + f(c.gW[0][1], 4) + ")\\ \\text{ for both } j"],
      html: '<div class="in-btns">all weights: <button type="button" data-sym="0.3"' + (symW === 0.3 ? ' class="on"' : "") + '>0.3</button><button type="button" data-sym="0"' + (symW === 0 ? ' class="on"' : "") + ">0</button></div>" +
        tbl(["", "unit 1", "unit 2"], [["z", f(c.z1[0], 4), f(c.z1[1], 4)], ["h", f(c.h[0], 4), f(c.h[1], 4)], ["∂L/∂v (output weight)", f(c.gv[0], 4), f(c.gv[1], 4)], ["∂L/∂w (from x₁, x₂)", f(c.gW[0][0], 4) + ", " + f(c.gW[0][1], 4), f(c.gW[1][0], 4) + ", " + f(c.gW[1][1], 4)]]),
      show: { sym: { w: symW } } });
    if (!READY) {
      ["Training from five starts", "Initialisation in practice"].forEach(function (t) { st.push({ phase: "t", title: t, text: "Training five networks in your browser (a few seconds)…", show: { sym: { w: symW } } }); });
      return st;
    }
    var names = ["zeros", "small", "xavier", "he", "large"], R = {}; names.forEach(function (n) { R[n] = run(n); });
    var last = function (n) { return R[n].hist[R[n].hist.length - 1]; };
    var at10 = function (n) { return R[n].hist[10]; };
    var spk = R.xavier.hist.slice(20).reduce(function (b, q) { return q.vl > b.vl ? q : b; });
    st.push({ phase: "t", title: "Training from five starts",
      text: "Now real training: a disc inside a ring, a tanh network with 10 hidden layers of width 32, 40 epochs of SGD with momentum 0.9 and learning rate 0.01; only the initial weights differ. All zeros and too small do not learn at all: the gradient of layer 1 at the start is " + g3(R.zeros.start[0].g) + " and " + g3(R.small.start[0].g) + ", and the validation loss stays at $\\ln 2$ (the network always says 50%). Too large starts with a gradient of " + g3(R.large.start[0].g) + " in layer 1, about " + Math.round(R.large.start[0].g / R.he.start[0].g) + " times that of He (" + g3(R.he.start[0].g) + "): every step throws the weights somewhere else, the loss jumps around and never gets below $\\ln 2$. Xavier and He both learn, at different speeds: after 10 epochs the validation loss is " + f(at10("xavier").vl, 3) + " with Xavier and " + f(at10("he").vl, 3) + " with He; after 40 epochs " + f(last("xavier").vl, 3) + " and " + f(last("he").vl, 3) + ". Xavier's curve also jumps up to " + f(spk.vl, 2) + " at epoch " + spk.ep + " and recovers within a few epochs: a few updates overshot, which happens with momentum on steep parts of the loss surface. The lower plot shows, for the start chosen with the buttons, the std of each layer's outputs (teal) and the size of its weight gradient (red).",
      tex: ["\\|\\partial L/\\partial W_1\\|_{\\text{start}}:\\ \\text{Xavier } " + gt(R.xavier.start[0].g) + ", \\ \\text{He } " + gt(R.he.start[0].g) + ", \\ \\text{large } " + gt(R.large.start[0].g),
        "L_{\\text{val}},\\ \\text{epoch 10}:\\ \\text{Xavier } " + f(at10("xavier").vl, 3) + ", \\ \\text{He } " + f(at10("he").vl, 3),
        "L_{\\text{val}},\\ \\text{epoch 40}:\\ \\text{Xavier } " + f(last("xavier").vl, 3) + ", \\ \\text{He } " + f(last("he").vl, 3)],
      html: tbl(["start", "‖∂L/∂W₁‖ at start", "loss, epoch 10", "loss, epoch 40"], names.map(function (n) { return [INAME[n].split(":")[0], g3(R[n].start[0].g), n === "large" ? "≥ ln 2" : f(at10(n).vl, 3), n === "large" ? "≥ ln 2" : f(last(n).vl, 3)]; })) + initBtns(tInit, names, "tinit"),
      show: { curves: { ymax: 1.5, runs: names.map(function (n) { return { hist: R[n].hist, col: ICOL[n], dash: n === "zeros" ? "6 4" : "" }; }) }, bot: { type: "bars", stats: R[tInit].start }, legend: names.map(function (n) { return [ICOL[n], INAME[n].split(":")[0]]; }).concat([[TEAL, "bars: output std"], [RED, "bars: gradient size"]]) } });
    st.push({ phase: "t", title: "Initialisation in practice",
      text: "Rules of thumb: He for ReLU and its relatives, Xavier for tanh and sigmoid, biases 0. PyTorch's <code>calculate_gain</code> gives the factor by which the plain $1/n$ rule is scaled for each activation: $\\sqrt2$ for ReLU (that is He), 5/3 for tanh, 1 for a linear layer. Note that <code>nn.Linear</code> uses neither rule by default: it draws the weights uniformly with variance $1/(3\\,n_{\\text{in}})$ and also gives the biases small random values. Normalisation layers (E4.8) and residual connections (E4.10) make deep networks much less sensitive to the initial scale, but a sensible start still matters. Under <i>Train it yourself</i> you can try ReLU and deeper networks.",
      html: '<pre class="in-code">for m in model.modules():\n    if isinstance(m, nn.Linear):\n        nn.init.kaiming_normal_(m.weight, nonlinearity="relu")  # He: std = sqrt(2 / n_in)\n        nn.init.zeros_(m.bias)\n# tanh layers: nn.init.xavier_normal_(m.weight)          # std = sqrt(2 / (n_in + n_out))\nnn.init.calculate_gain("relu"), nn.init.calculate_gain("tanh")   # 1.414, 1.667</pre>',
      show: { curves: { runs: ["xavier", "he"].map(function (n) { return { hist: R[n].hist, col: ICOL[n] }; }) }, bot: { type: "bars", stats: R.he.start }, legend: [[BLUE, "Xavier"], [GREEN, "He"]] } });
    return st;
  }
  var tInit = "large";

  /* ---------- "Train it yourself" ---------- */
  var T = { act: "tanh", init: "he", depth: 10 };
  if (hash.act === "relu" || hash.act === "tanh") T.act = hash.act;
  if (SIGMA[hash.init]) T.init = hash.init;
  if ([5, 10, 20].indexOf(parseInt(hash.depth, 10)) >= 0) T.depth = parseInt(hash.depth, 10);
  function syncT() { app.querySelector("#in-act").value = T.act; app.querySelector("#in-init").value = T.init; app.querySelector("#in-depth").value = T.depth; }
  function doTrain() {
    app.querySelector("#in-busy").textContent = "training…";
    setTimeout(function () {
      var Rr = train(Object.assign({}, BASE, { act: T.act, init: T.init, depth: T.depth })), h = Rr.hist[Rr.hist.length - 1];
      app.querySelector("#in-busy").textContent = "";
      app.querySelector("#in-stat").innerHTML = T.act + ", " + INAME[T.init] + ", " + T.depth + " hidden layers of width 32.<br>Gradient of layer 1 at the start: <b>" + g3(Rr.start[0].g) + "</b>; of layer " + T.depth + ": " + g3(Rr.start[T.depth - 1].g) + ". After 40 epochs: validation loss <b>" + f(h.vl, 3) + "</b>, accuracy <b>" + pct(h.va) + "</b> (training loss " + f(h.tl, 3) + ").";
      show = { curves: { ymax: 1.5, runs: [{ hist: Rr.hist, col: ICOL[T.init] }] }, bot: { type: "bars", stats: Rr.start }, legend: [[ICOL[T.init], "your run"], [TEAL, "bars: output std at the start"], [RED, "bars: gradient size at the start"]] };
      draw();
    }, 30);
  }
  ["act", "init", "depth"].forEach(function (k) { app.querySelector("#in-" + k).addEventListener("change", function () { T[k] = k === "depth" ? parseInt(this.value, 10) : this.value; }); });
  app.querySelector("#in-train").addEventListener("click", doTrain);
  card.addEventListener("click", function (ev) {
    var b;
    if ((b = ev.target.closest("[data-w]"))) { wSeed++; stepper.refresh(); return; }
    if ((b = ev.target.closest("[data-linit]"))) { lInit = b.getAttribute("data-linit"); stepper.refresh(); return; }
    if ((b = ev.target.closest("[data-rinit]"))) { rInit = b.getAttribute("data-rinit"); stepper.refresh(); return; }
    if ((b = ev.target.closest("[data-tinit]"))) { tInit = b.getAttribute("data-tinit"); stepper.refresh(); return; }
    if ((b = ev.target.closest("[data-sym]"))) { symW = parseFloat(b.getAttribute("data-sym")); stepper.refresh(); }
  });

  var show = {};
  var stepper = Stepper({
    bar: app.querySelector("#in-bar"), card: card,
    phases: [{ key: "u", label: "1 · One unit" }, { key: "d", label: "2 · Ten layers" }, { key: "b", label: "3 · Backward" }, { key: "t", label: "4 · Symmetry & training" }],
    getSteps: getSteps,
    onStep: function (i, s) { show = s.show || {}; draw(); },
    playMs: 7000,
  });
  syncT();
  (function queue(k) {                  // train the five runs one by one, so the page stays responsive
    var names = ["zeros", "small", "xavier", "he", "large"];
    if (k === names.length) { READY = true; stepper.refresh(); return; }
    setTimeout(function () { run(names[k]); queue(k + 1); }, k ? 20 : 150);
  })(0);
  window.InitApi = { TRA: TRA, VAA: VAA, drawWeights: drawWeights, manyZ: manyZ, propagate: propagate, reluHalf: reluHalf, symCalc: symCalc, makeCircle: makeCircle, initNet: initNet, train: train, run: run, grads: grads, fwd: fwd, meanD: meanD, TR: TR, VA: VA,
    steps: function () { return getSteps(); }, stepper: function () { return stepper; } };
}
