/* Multi-channel and 1x1 convolution, step by step. Part 1: a colour picture is three grids; a kernel has one slice per input
 * channel. Part 2: one output by hand (three partial sums plus a bias), the partial maps and their sum, a cross-channel detector.
 * Part 3: several output channels, the weight tensor, parameters and multiply-adds. Part 4: the 1x1 convolution as a matrix
 * product at every pixel, as one matrix product for the whole picture, and the bottleneck. Part 5: learning a 1x1 layer from a
 * 16x16 colour picture: every pixel is one training example, the curvature is the colour second-moment matrix.
 * "Try it yourself": a 32x32 colour picture, an editable 3x3 channel-mixing matrix (a 1x1 convolution with 3 outputs) and bias.
 * Self-written for the Hands-on AI & STEM Teaching Studio. Licence: MIT.
 * demo-builds/check_chstep.py repeats every number with NumPy and PyTorch (conv2d with several channels, 1x1 layers, autograd,
 * an SGD loop, eigvalsh, parameter counts of nn.Conv2d). URL hash: #step=N.
 */
function ChStepDemo() {
  "use strict";
  var app = document.getElementById("app");

  /* ---------- random numbers ---------- */
  function LCG(seed) { var s = seed >>> 0; return function () { s = (Math.imul(s, 1664525) + 1013904223) >>> 0; return s / 4294967296; }; }

  /* ---------- channels, kernels and the examples ---------- */
  // 4x4 colour picture, values 0..3 per channel: a red band on the left, a green square in the middle, a weak blue everywhere
  var XR = [[3, 3, 0, 0], [3, 3, 0, 0], [3, 3, 0, 0], [3, 3, 0, 0]];
  var XG = [[0, 0, 0, 0], [0, 0, 2, 2], [0, 0, 2, 2], [0, 0, 0, 0]];
  var XB = [[1, 1, 1, 1], [1, 1, 1, 1], [1, 1, 1, 1], [1, 1, 1, 1]];
  var X = [XR, XG, XB];
  var EDGE = [[1, -1], [1, -1]];
  // two output channels: K1 = the same left-minus-right edge in every channel, K2 = red minus green (a colour detector), bias -2
  var K1 = [EDGE, EDGE, EDGE], K2 = [[[1, 1], [1, 1]], [[-1, -1], [-1, -1]], [[0, 0], [0, 0]]];
  var KS = [K1, K2], BIAS = [0, -2];
  function corr(A, K) {
    var k = K.length, o1 = A.length - k + 1, o2 = A[0].length - k + 1, Y = [];
    for (var i = 0; i < o1; i++) { var row = []; for (var j = 0; j < o2; j++) { var v = 0; for (var a = 0; a < k; a++) for (var b = 0; b < k; b++) v += A[i + a][j + b] * K[a][b]; row.push(v); } Y.push(row); }
    return Y;
  }
  function addM(A, B) { return A.map(function (r, i) { return r.map(function (v, j) { return v + B[i][j]; }); }); }
  function convMulti(Xc, Kc, b) {                       // one output channel: b + sum over input channels of X_c * K_c
    var parts = Xc.map(function (A, c) { return corr(A, Kc[c]); });
    var Y = parts.reduce(addM).map(function (r) { return r.map(function (v) { return v + (b || 0); }); });
    return { parts: parts, Y: Y };
  }
  function conv1x1(Xc, W, b) {                          // y[o](i,j) = b[o] + sum_c W[o][c] x[c](i,j)
    var h = Xc[0].length, w = Xc[0][0].length;
    return W.map(function (row, o) {
      var Y = []; for (var i = 0; i < h; i++) { var r = []; for (var j = 0; j < w; j++) { var v = b ? b[o] : 0; for (var c = 0; c < row.length; c++) v += row[c] * Xc[c][i][j]; r.push(v); } Y.push(r); }
      return Y;
    });
  }
  function params(ci, co, k, bias) { return co * (ci * k * k + (bias === false ? 0 : 1)); }
  function macs(hout, wout, ci, co, k) { return hout * wout * ci * co * k * k; }
  var OUT = KS.map(function (K, q) { return convMulti(X, K, BIAS[q]); });
  var W1 = [[1, 1, 1], [1, -1, 0]];                     // a 1x1 layer: brightness, red minus green
  var Y1 = conv1x1(X, W1);
  // the bottleneck at 56 x 56 with 256 channels
  var BOT = (function () {
    var hw = 56 * 56, plain = { p: params(256, 256, 3, false), m: hw * 256 * 256 * 9 };
    var layers = [["1×1, 256 → 64", 256, 64, 1], ["3×3, 64 → 64", 64, 64, 3], ["1×1, 64 → 256", 64, 256, 1]].map(function (L) { return { name: L[0], p: params(L[1], L[2], L[3], false), m: hw * L[1] * L[2] * L[3] * L[3] }; });
    var tot = { p: layers.reduce(function (s, L) { return s + L.p; }, 0), m: layers.reduce(function (s, L) { return s + L.m; }, 0) };
    return { plain: plain, layers: layers, tot: tot };
  })();
  var PTABLE = [["our layer: 3 → 2, 2×2", 3, 2, 2, 4], ["RGB → 64, 3×3", 3, 64, 3, 224], ["64 → 128, 3×3", 64, 128, 3, 112], ["256 → 256, 3×3", 256, 256, 3, 56], ["256 → 64, 1×1", 256, 64, 1, 56]].map(function (r) {
    var o = r[0].indexOf("our") === 0 ? 3 : r[4];
    return { name: r[0], ci: r[1], co: r[2], k: r[3], hw: o, p: params(r[1], r[2], r[3]), m: macs(o, o, r[1], r[2], r[3]) };
  });

  // learning a 1x1 layer: a 16x16 colour picture (values 0..3, seed 7), target = a secret 2x3 mixing matrix
  var XL = (function () { var r = LCG(7), P = []; for (var c = 0; c < 3; c++) { var ch = []; for (var i = 0; i < 16; i++) { var row = []; for (var j = 0; j < 16; j++) row.push(Math.floor(r() * 4)); ch.push(row); } P.push(ch); } return P; })();
  var WSECRET = [[0.3, 0.6, 0.1], [1, -1, 0]];
  var TL = conv1x1(XL, WSECRET), ML = 256;
  function lossGrad(W) {                                 // L = (1/2m) sum_p |W x_p - t_p|^2, dL/dW = (1/m) sum_p e_p x_p^T
    var L = 0, G = W.map(function (r) { return r.map(function () { return 0; }); });
    for (var i = 0; i < 16; i++) for (var j = 0; j < 16; j++) {
      for (var o = 0; o < W.length; o++) {
        var y = 0; for (var c = 0; c < 3; c++) y += W[o][c] * XL[c][i][j];
        var e = y - TL[o][i][j]; L += e * e;
        for (c = 0; c < 3; c++) G[o][c] += e * XL[c][i][j] / ML;
      }
    }
    return { L: L / (2 * ML), G: G };
  }
  function train(lr, T) {
    var W = [[0, 0, 0], [0, 0, 0]], hist = [];
    for (var t = 0; t <= T; t++) {
      var lg = lossGrad(W); hist.push({ t: t, L: lg.L, W: W });
      if (t < T) W = W.map(function (r, o) { return r.map(function (v, c) { return v - lr * lg.G[o][c]; }); });
    }
    return hist;
  }
  var CMOM = (function () {                              // colour second-moment matrix (1/m) sum_p x_p x_p^T
    var C = [[0, 0, 0], [0, 0, 0], [0, 0, 0]];
    for (var i = 0; i < 16; i++) for (var j = 0; j < 16; j++) for (var a = 0; a < 3; a++) for (var b = 0; b < 3; b++) C[a][b] += XL[a][i][j] * XL[b][i][j] / ML;
    return C;
  })();
  var MEAN = [0, 1, 2].map(function (c) { var s = 0; XL[c].forEach(function (r) { r.forEach(function (v) { s += v; }); }); return s / ML; });
  function eigSym(H) {                                   // Jacobi eigenvalues and eigenvectors of a symmetric matrix
    var n = H.length, A = H.map(function (r) { return r.slice(); }), V = [];
    for (var i = 0; i < n; i++) { V.push([]); for (var j = 0; j < n; j++) V[i].push(i === j ? 1 : 0); }
    for (var sweep = 0; sweep < 100; sweep++) {
      var off = 0; for (var p = 0; p < n; p++) for (var q = p + 1; q < n; q++) off += A[p][q] * A[p][q];
      if (off < 1e-26) break;
      for (p = 0; p < n; p++) for (q = p + 1; q < n; q++) {
        if (Math.abs(A[p][q]) < 1e-300) continue;
        var th = (A[q][q] - A[p][p]) / (2 * A[p][q]), t = (th >= 0 ? 1 : -1) / (Math.abs(th) + Math.sqrt(th * th + 1)), c = 1 / Math.sqrt(t * t + 1), s = t * c;
        for (var k = 0; k < n; k++) { var akp = A[k][p], akq = A[k][q]; A[k][p] = c * akp - s * akq; A[k][q] = s * akp + c * akq; }
        for (k = 0; k < n; k++) { var apk = A[p][k], aqk = A[q][k]; A[p][k] = c * apk - s * aqk; A[q][k] = s * apk + c * aqk; }
        for (k = 0; k < n; k++) { var vkp = V[k][p], vkq = V[k][q]; V[k][p] = c * vkp - s * vkq; V[k][q] = s * vkp + c * vkq; }
      }
    }
    var idx = [0, 1, 2].slice(0, n).sort(function (a, b) { return A[a][a] - A[b][b]; });
    return { vals: idx.map(function (i) { return A[i][i]; }), vecs: idx.map(function (i) { var v = V.map(function (r) { return r[i]; }); var sg = v.reduce(function (s, x) { return s + x; }, 0) < 0 ? -1 : 1; return v.map(function (x) { return sg * x; }); }) };
  }
  var EIG = eigSym(CMOM), LAMBDA_MAX = EIG.vals[2];
  var LR0 = 0.2, TT = 100, LRS = [0.05, 0.1, 0.2, 0.26, 0.28];
  var HIST = {}; LRS.forEach(function (lr) { HIST[lr] = train(lr, TT); });

  // pictures for "Try it yourself": 32 x 32, 3 channels, values 0..1
  function picture(kind) {
    var N = 32, P = [[], [], []];
    var r = LCG(11);
    for (var i = 0; i < N; i++) {
      for (var c = 0; c < 3; c++) P[c].push([]);
      for (var j = 0; j < N; j++) {
        var px = [0.45, 0.45, 0.45];
        if (kind === "shapes") {
          if ((i - 10) * (i - 10) + (j - 9) * (j - 9) <= 36) px = [0.95, 0.1, 0.1];
          else if (i >= 4 && i <= 13 && j >= 18 && j <= 27) px = [0.1, 0.85, 0.15];
          else if (i >= 18 && i <= 28 && j >= 4 && j <= 4 + (i - 18)) px = [0.15, 0.2, 0.95];
          else if (i >= 20 && i <= 26 && j >= 19 && j <= 29) px = [0.95, 0.9, 0.1];
        } else if (kind === "rainbow") {
          var hgt = j / N * 6, f = hgt - Math.floor(hgt), q = 1 - f, seg = Math.floor(hgt) % 6, light = 1 - i / (N * 1.4);
          var rgb = [[1, f, 0], [q, 1, 0], [0, 1, f], [0, q, 1], [f, 0, 1], [1, 0, q]][seg];
          px = rgb.map(function (v) { return v * light; });
        } else if (kind === "flag") {
          px = j < 11 ? [0.1, 0.25, 0.8] : j < 21 ? [0.95, 0.95, 0.95] : [0.85, 0.1, 0.15];
          if (i >= 13 && i <= 18) px = [0.1, 0.7, 0.25];
        } else if (kind === "noise") {
          px = [r(), r(), r()];
        }
        for (c = 0; c < 3; c++) P[c][i].push(px[c]);
      }
    }
    return P;
  }

  /* ---------- formatting ---------- */
  function f(v, k) {
    if (!isFinite(v)) return "–";
    if (Math.abs(v) < 5e-13) return "0";
    var s = v.toFixed(k == null ? 4 : k);
    if (s.indexOf(".") >= 0) s = s.replace(/0+$/, "").replace(/\.$/, "");
    if (s === "-0") s = "0";
    return s;
  }
  function fe(v, tex) {
    if (!isFinite(v) || Math.abs(v) > 1e15) return tex ? "\\infty" : "∞";
    if (v !== 0 && (Math.abs(v) < 1e-4 || Math.abs(v) >= 1e5)) { var e = Math.floor(Math.log10(Math.abs(v))), m = v / Math.pow(10, e); return tex ? f(m, 1) + " \\times 10^{" + e + "}" : f(m, 1) + "e" + e; }
    return f(v, 5);
  }
  function big(v) { return v.toLocaleString("en-US"); }
  function texBig(v) { return big(v).replace(/,/g, "{,}"); }
  function tn(v) { return v < 0 ? "(" + f(v, 4) + ")" : f(v, 4); }
  function texM(M, fmt) { return "\\begin{bmatrix}" + M.map(function (r) { return r.map(fmt || function (v) { return f(v, 4); }).join(" & "); }).join(" \\\\ ") + "\\end{bmatrix}"; }
  function tbl(cols, rows) {
    return '<div class="st-wrap"><table class="st-tbl"><tr>' + cols.map(function (c) { return "<th>" + c + "</th>"; }).join("") + "</tr>" +
      rows.map(function (r) { return "<tr>" + r.map(function (c) { return "<td>" + c + "</td>"; }).join("") + "</tr>"; }).join("") + "</table></div>";
  }

  /* ---------- layout ---------- */
  var INK = "#1f2933", MUTED = "#7b8794", RED = "#b42318", BLUE = "#1d4ed8", GREEN = "#16a34a", AMBER = "#d97706", PURPLE = "#7c3aed";
  var CH = ["R", "G", "B"], CHN = ["red", "green", "blue"], CHC = ["#c0392b", "#15803d", "#1d4ed8"];
  app.innerHTML =
    '<div id="ch-bar"></div>' +
    '<div class="ch-main">' +
    '  <div class="ch-plotbox"><svg id="ch-top" viewBox="0 0 460 460" role="img" aria-label="Channels, kernel slices and outputs"></svg>' +
    '    <div class="st-legend" id="ch-legend"></div>' +
    '    <svg id="ch-bot" viewBox="0 0 460 210" class="ch-bot" role="img" aria-label="Second picture"></svg></div>' +
    '  <div class="ch-exp"><div id="ch-card"></div></div>' +
    '</div>' +
    '<div class="st-sec"><h2>Try it yourself</h2>' +
    '  <p>A 1 × 1 convolution with 3 input and 3 output channels is a 3 × 3 matrix W (one row per output channel) plus a bias, applied to the colour vector of every pixel. Choose a picture and a preset or type your own weights; the output channels are shown as a colour picture (values clipped to 0–1) and one by one (blue +, red −). Point at (or tap) the input to see the matrix product for that pixel.</p>' +
    '  <div class="s2d-row"><span class="s2d-label">picture</span>' + ["shapes", "rainbow", "flag", "noise"].map(function (p) { return '<button type="button" data-pic="' + p + '">' + p + "</button>"; }).join("") + "</div>" +
    '  <div class="s2d-row"><span class="s2d-label">preset W</span>' + [["identity", "identity"], ["grey", "greyscale"], ["swap", "swap R ↔ B"], ["rg", "brightness, R − G, B"], ["sepia", "sepia"], ["invert", "invert"]].map(function (p) { return '<button type="button" data-pre="' + p[0] + '">' + p[1] + "</button>"; }).join("") + "</div>" +
    '  <div class="ch-try">' +
    '    <div><div class="ch-cap">input (3 channels)</div><canvas id="ch-in" width="32" height="32"></canvas></div>' +
    '    <div><div class="ch-cap">W (rows = outputs R′, G′, B′) and bias</div><div class="ch-win" id="ch-win"></div></div>' +
    '    <div><div class="ch-cap">output as colour</div><canvas id="ch-out" width="32" height="32"></canvas></div>' +
    '    <div class="ch-chans">' + [0, 1, 2].map(function (o) { return '<div><div class="ch-cap">channel ' + ["R′", "G′", "B′"][o] + '</div><canvas id="ch-o' + o + '" width="32" height="32"></canvas></div>'; }).join("") + "</div>" +
    "  </div>" +
    '  <div class="s2d-stats" id="ch-stat"></div></div>';
  var top = app.querySelector("#ch-top"), bot = app.querySelector("#ch-bot"), card = app.querySelector("#ch-card");
  var NS = "http://www.w3.org/2000/svg";
  function el(tag, at, parent) { var e = document.createElementNS(NS, tag); for (var k in at) e.setAttribute(k, at[k]); parent.appendChild(e); return e; }
  function txt(x, y, s, at, parent) { var t = el("text", Object.assign({ x: x, y: y }, at || {}), parent); t.textContent = s; return t; }
  function clear(s) { while (s.firstChild) s.removeChild(s.firstChild); }
  function chan(c, v, vmax) {                            // a channel value as a shade of its own colour
    var t = Math.max(0, Math.min(1, v / (vmax || 3))), lo = 28, hi = Math.round(lo + 215 * t), rgb = [lo, lo, lo]; rgb[c] = hi;
    if (c === 1) rgb[1] = Math.round(lo + 190 * t);
    return "rgb(" + rgb.join(",") + ")";
  }
  function colour(r, g, b, vmax) { var s = function (v) { return Math.round(255 * Math.max(0, Math.min(1, v / (vmax || 3)))); }; return "rgb(" + s(r) + "," + s(g) + "," + s(b) + ")"; }
  function div(v, vmax) {
    var t = Math.max(-1, Math.min(1, v / (vmax || 1)));
    if (t >= 0) return "rgb(" + Math.round(255 - 196 * t) + "," + Math.round(255 - 140 * t) + "," + Math.round(255 - 20 * t) + ")";
    return "rgb(" + Math.round(255 - 35 * -t) + "," + Math.round(255 - 190 * -t) + "," + Math.round(255 - 190 * -t) + ")";
  }
  function inkOn(fill) { var m = fill.match(/\d+/g); return m && (0.3 * m[0] + 0.55 * m[1] + 0.15 * m[2]) < 140 ? "#fff" : INK; }
  function cells(svg, M, x0, y0, c, o) {
    o = o || {};
    for (var i = 0; i < M.length; i++) for (var j = 0; j < M[0].length; j++) {
      var v = M[i][j], fill = o.fill ? o.fill(i, j, v) : "#fff", hl = o.hl && o.hl(i, j);
      el("rect", { x: x0 + j * c, y: y0 + i * c, width: c, height: c, fill: fill, stroke: hl ? AMBER : "#9aa5b1", "stroke-width": hl ? 2.6 : 0.8 }, svg);
      if (o.fmt !== null) txt(x0 + j * c + c / 2, y0 + i * c + c / 2 + (o.size || 12) * 0.36, o.fmt ? o.fmt(v) : f(v, 0), { "text-anchor": "middle", "font-size": o.size || 12, fill: inkOn(fill), "font-weight": o.bold ? 700 : 400 }, svg);
    }
    if (o.win) el("rect", { x: x0 + o.win[1] * c, y: y0 + o.win[0] * c, width: o.win[2] * c, height: o.win[2] * c, fill: "none", stroke: AMBER, "stroke-width": 3, rx: 2 }, svg);
  }
  function vmaxOf(Ms) { var m = 0; Ms.forEach(function (M) { M.forEach(function (r) { r.forEach(function (v) { m = Math.max(m, Math.abs(v)); }); }); }); return m || 1; }

  /* ---------- the main picture ---------- */
  function drawTop(t) {
    clear(top);
    var mode = t.mode || "pic";
    if (mode === "pic") {                                // the colour picture and its three channels
      top.setAttribute("viewBox", "0 0 460 262");
      txt(10, 20, "colour picture = 3 channels, each 4 × 4", { "font-size": 12.5, fill: INK, "font-weight": 700 }, top);
      cells(top, XR, 10, 36, 36, { fill: function (i, j) { return colour(XR[i][j], XG[i][j], XB[i][j]); }, fmt: function () { return ""; }, hl: t.px ? function (i, j) { return i === t.px[0] && j === t.px[1]; } : null });
      txt(82, 198, "what you see", { "text-anchor": "middle", "font-size": 11.5, fill: MUTED }, top);
      txt(160, 110, "=", { "text-anchor": "middle", "font-size": 20, fill: INK }, top);
      [0, 1, 2].forEach(function (c) {
        var x0 = 176 + c * 96, y0 = 66;
        cells(top, X[c], x0, y0, 20, { fill: function (i, j, v) { return chan(c, v); }, size: 10.5, hl: t.px ? function (i, j) { return i === t.px[0] && j === t.px[1]; } : null });
        txt(x0, y0 - 8, CHN[c] + " X" + (c + 1), { "font-size": 11.5, fill: CHC[c], "font-weight": 700 }, top);
      });
      txt(10, 230, "pixel (0, 0) = (R, G, B) = (3, 0, 1); shape 3 × 4 × 4", { "font-size": 11.5, fill: INK }, top);
      txt(10, 250, "(channels × height × width, as in PyTorch)", { "font-size": 11, fill: MUTED }, top);
      return;
    }
    if (mode === "slices") {                             // one input row per channel: X_c * K_c = partial map, then the sum
      var K = KS[t.q || 0], res = OUT[t.q || 0], pos = t.pos, c4 = 26, c2 = 26, c3 = 28;
      var vm = vmaxOf(res.parts.concat([res.Y]));
      top.setAttribute("viewBox", "0 0 460 " + (t.sum === false ? 400 : 500));
      txt(10, 18, "output channel " + ((t.q || 0) + 1) + ": one kernel slice per input channel", { "font-size": 12.5, fill: INK, "font-weight": 700 }, top);
      [0, 1, 2].forEach(function (c) {
        var y0 = 34 + c * 122;
        txt(10, y0 + 4, CHN[c], { "font-size": 11, fill: CHC[c], "font-weight": 700 }, top);
        cells(top, X[c], 10, y0 + 10, c4, { fill: function (i, j, v) { return chan(c, v); }, size: 11, win: pos ? [pos[0], pos[1], 2] : null });
        txt(132, y0 + 10 + 2 * c4 + 6, "⋆", { "text-anchor": "middle", "font-size": 22, fill: INK }, top);
        cells(top, K[c], 150, y0 + 10 + c4, c2, { fill: function () { return "#fff1d6"; }, size: 12 });
        txt(150, y0 + 10 + c4 - 6, "K" + ((t.q || 0) + 1) + "," + CH[c], { "font-size": 10.5, fill: AMBER, "font-weight": 700 }, top);
        txt(222, y0 + 10 + 2 * c4 + 6, "=", { "text-anchor": "middle", "font-size": 20, fill: INK }, top);
        cells(top, res.parts[c], 240, y0 + 10 + (4 * c4 - 3 * c3) / 2, c3, { fill: function (i, j, v) { return div(v, vm); }, size: 12, hl: pos ? function (i, j) { return i === pos[0] && j === pos[1]; } : null });
        if (c < 2) txt(240 + 1.5 * c3, y0 + 118, "+", { "text-anchor": "middle", "font-size": 18, fill: INK }, top);
      });
      if (t.sum !== false) {
        var ys = 34 + 3 * 122 + 6;
        txt(10, ys + 10, "sum of the three partial maps" + (BIAS[t.q || 0] ? " + bias " + f(BIAS[t.q || 0], 0) : " (bias 0)"), { "font-size": 11.5, fill: INK, "font-weight": 700 }, top);
        cells(top, res.Y, 240, ys + 18, 34, { fill: function (i, j, v) { return div(v, vm); }, size: 13, bold: true, hl: pos ? function (i, j) { return i === pos[0] && j === pos[1]; } : null });
        txt(10, ys + 46, "output Y" + ((t.q || 0) + 1) + ": 3 × 3", { "font-size": 11.5, fill: MUTED }, top);
        top.setAttribute("viewBox", "0 0 460 " + (ys + 18 + 3 * 34 + 8));
      }
      return;
    }
    if (mode === "multi") {                              // input -> two kernels -> two output channels
      top.setAttribute("viewBox", "0 0 460 330");
      txt(10, 18, "3 input channels → 2 kernels (3 slices each) → 2 output channels", { "font-size": 12, fill: INK, "font-weight": 700 }, top);
      [2, 1, 0].forEach(function (c) { cells(top, X[c], 10 + c * 14, 70 + c * 14, 16, { fill: function (i, j, v) { return chan(c, v); }, fmt: null }); txt(10 + c * 14 + 68, 70 + c * 14 + 10, CH[c], { "font-size": 10.5, fill: CHC[c], "font-weight": 700 }, top); });
      txt(10, 176, "X: 3 × 4 × 4", { "font-size": 11, fill: MUTED }, top);
      [0, 1].forEach(function (q) {
        var y0 = 54 + q * 140;
        [0, 1, 2].forEach(function (c) { cells(top, KS[q][c], 140 + c * 40, y0 + 10, 16, { fill: function () { return ["#fde2e1", "#dcfce7", "#dbeafe"][c]; }, size: 9.5 }); txt(140 + c * 40 + 16, y0 + 56, CH[c], { "text-anchor": "middle", "font-size": 10, fill: CHC[c], "font-weight": 700 }, top); });
        txt(140, y0 - 2, "kernel " + (q + 1) + ": 3 × 2 × 2, b = " + f(BIAS[q], 0), { "font-size": 11, fill: AMBER, "font-weight": 700 }, top);
        el("line", { x1: 108, y1: 120, x2: 134, y2: y0 + 26, stroke: MUTED, "marker-end": "url(#ch-arr)" }, top);
        el("line", { x1: 256, y1: y0 + 26, x2: 284, y2: y0 + 26, stroke: MUTED, "marker-end": "url(#ch-arr)" }, top);
        var Y = OUT[q].Y, vm = vmaxOf([Y]);
        cells(top, Y, 292, y0 - 8, 30, { fill: function (i, j, v) { return div(v, vm); }, size: 12, bold: true });
        txt(390, y0 + 30, "Y" + (q + 1), { "font-size": 12, fill: INK, "font-weight": 700 }, top);
      });
      txt(10, 318, "weights: 2 × 3 × 2 × 2 = 24, biases: 2 → 26 parameters", { "font-size": 11.5, fill: INK }, top);
      var defs = el("defs", {}, top), mk = el("marker", { id: "ch-arr", viewBox: "0 0 10 10", refX: 9, refY: 5, markerWidth: 7, markerHeight: 7, orient: "auto" }, defs);
      el("path", { d: "M0,0L10,5L0,10z", fill: MUTED }, mk);
      return;
    }
    if (mode === "px") {                                 // 1x1: one pixel's channel vector times W
      var p = t.px || [0, 0], x = [XR[p[0]][p[1]], XG[p[0]][p[1]], XB[p[0]][p[1]]];
      top.setAttribute("viewBox", "0 0 460 " + (t.maps ? 390 : 300));
      txt(10, 18, "1 × 1 convolution: the same 2 × 3 matrix W at every pixel", { "font-size": 12.5, fill: INK, "font-weight": 700 }, top);
      [0, 1, 2].forEach(function (c) {
        cells(top, X[c], 10 + c * 92, 40, 20, { fill: function (i, j, v) { return chan(c, v); }, size: 10, hl: function (i, j) { return i === p[0] && j === p[1]; } });
        txt(10 + c * 92, 34, CHN[c], { "font-size": 11, fill: CHC[c], "font-weight": 700 }, top);
      });
      var yv = [0, 1].map(function (o) { return W1[o][0] * x[0] + W1[o][1] * x[1] + W1[o][2] * x[2]; });
      var y0 = 150;
      txt(10, y0 - 10, "pixel (" + p[0] + ", " + p[1] + ")", { "font-size": 11.5, fill: AMBER, "font-weight": 700 }, top);
      cells(top, W1, 10, y0, 32, { fill: function () { return "#fff1d6"; }, size: 13 });
      txt(58, y0 + 86, "W (2 × 3)", { "text-anchor": "middle", "font-size": 11, fill: MUTED }, top);
      txt(118, y0 + 38, "·", { "text-anchor": "middle", "font-size": 26, fill: INK }, top);
      cells(top, x.map(function (v) { return [v]; }), 136, y0 - 16, 32, { fill: function (i, j, v) { return chan(i, v); }, size: 13 });
      txt(152, y0 + 98, "x", { "text-anchor": "middle", "font-size": 11, fill: MUTED }, top);
      txt(196, y0 + 38, "=", { "text-anchor": "middle", "font-size": 22, fill: INK }, top);
      cells(top, yv.map(function (v) { return [v]; }), 216, y0, 32, { fill: function (i, j, v) { return div(v, 4); }, size: 13, bold: true });
      txt(232, y0 + 86, "y", { "text-anchor": "middle", "font-size": 11, fill: MUTED }, top);
      txt(270, y0 + 22, "brightness R + G + B = " + f(yv[0], 0), { "font-size": 11.5, fill: INK }, top);
      txt(270, y0 + 54, "red − green R − G = " + f(yv[1], 0), { "font-size": 11.5, fill: INK }, top);
      if (t.maps) {
        [0, 1].forEach(function (o) {
          var vm = vmaxOf([Y1[o]]);
          cells(top, Y1[o], 10 + o * 130, 290, 22, { fill: function (i, j, v) { return div(v, vm); }, size: 10.5, bold: true, hl: function (i, j) { return i === p[0] && j === p[1]; } });
          txt(10 + o * 130, 284, o ? "y₂ = R − G" : "y₁ = R + G + B", { "font-size": 11, fill: INK, "font-weight": 700 }, top);
        });
        txt(280, 320, "16 pixels × 6 weights", { "font-size": 11, fill: MUTED }, top);
        txt(280, 338, "= 96 multiplications", { "font-size": 11, fill: MUTED }, top);
      }
      return;
    }
    if (mode === "learn") {                              // the 16x16 training picture, the target and the learned output
      var H = t.hist, last = H[H.length - 1], Yl = conv1x1(XL, last.W);
      top.setAttribute("viewBox", "0 0 460 306");
      var c8 = 7, cm = 6.2;
      function pic(M3, x0, y0, title) {
        for (var i = 0; i < 16; i++) for (var j = 0; j < 16; j++) el("rect", { x: x0 + j * c8, y: y0 + i * c8, width: c8, height: c8, fill: colour(M3[0][i][j], M3[1][i][j], M3[2][i][j]) }, top);
        txt(x0, y0 - 7, title, { "font-size": 11.5, fill: INK, "font-weight": 700 }, top);
      }
      function map(M, x0, y0, title, vm) {
        for (var i = 0; i < 16; i++) for (var j = 0; j < 16; j++) el("rect", { x: x0 + j * cm, y: y0 + i * cm, width: cm, height: cm, fill: div(M[i][j], vm) }, top);
        txt(x0, y0 - 6, title, { "font-size": 11, fill: INK }, top);
      }
      pic(XL, 10, 34, "input 16 × 16 × 3");
      var vmt = vmaxOf(TL);
      map(TL[0], 150, 34, "target t₁", vmt); map(TL[1], 150, 154, "target t₂", vmt);
      map(Yl[0], 300, 34, "learned y₁ (step " + last.t + ")", vmt); map(Yl[1], 300, 154, "learned y₂", vmt);
      txt(10, 168, "256 pixels =", { "font-size": 11, fill: MUTED }, top);
      txt(10, 184, "256 training", { "font-size": 11, fill: MUTED }, top);
      txt(10, 200, "examples", { "font-size": 11, fill: MUTED }, top);
      txt(10, 278, "secret W* = [0.3, 0.6, 0.1; 1, −1, 0]; each pixel: 3 inputs (R, G, B) → 2 targets", { "font-size": 11, fill: MUTED }, top);
      txt(10, 296, "loss after " + last.t + " steps: " + fe(last.L), { "font-size": 11.5, fill: last.L < 1e-6 ? GREEN : last.L > 10 ? RED : INK, "font-weight": 700 }, top);
      return;
    }
  }

  /* ---------- the second picture ---------- */
  function drawBot(b) {
    clear(bot);
    if (!b) { bot.style.display = "none"; return; }
    bot.style.display = "";
    bot.setAttribute("viewBox", "0 0 460 210");
    if (b.type === "tensor") {                           // the 4D weight tensor as c_o stacks of c_i slices
      txt(10, 18, "weight tensor c_out × c_in × k × k = 2 × 3 × 2 × 2", { "font-size": 11.5, fill: INK, "font-weight": 700 }, bot);
      [0, 1].forEach(function (q) {
        [0, 1, 2].forEach(function (c) {
          var x0 = 20 + q * 210 + c * 56, y0 = 50;
          cells(bot, KS[q][c], x0, y0, 22, { fill: function () { return ["#fde2e1", "#dcfce7", "#dbeafe"][c]; }, size: 11 });
          txt(x0 + 22, y0 + 60, CH[c], { "text-anchor": "middle", "font-size": 10.5, fill: CHC[c], "font-weight": 700 }, bot);
        });
        el("rect", { x: 12 + q * 210, y: 38, width: 176, height: 80, fill: "none", stroke: AMBER, "stroke-dasharray": "4 3", rx: 4 }, bot);
        txt(100 + q * 210, 136, "kernel " + (q + 1) + " → output channel " + (q + 1), { "text-anchor": "middle", "font-size": 11, fill: INK }, bot);
      });
      txt(10, 170, "one kernel per output channel, one slice per input channel", { "font-size": 11, fill: MUTED }, bot);
      txt(10, 190, "PyTorch: conv.weight.shape = (2, 3, 2, 2), conv.bias.shape = (2,)", { "font-size": 11, fill: MUTED }, bot);
    } else if (b.type === "bottleneck") {
      txt(10, 18, "56 × 56 feature map, 256 channels", { "font-size": 11.5, fill: INK, "font-weight": 700 }, bot);
      function block(x, w, label, sub, col) { el("rect", { x: x, y: 110 - w / 2, width: 22, height: w, fill: col, stroke: INK, "stroke-width": 0.6 }, bot); txt(x + 11, 110 + w / 2 + 14, label, { "text-anchor": "middle", "font-size": 10, fill: INK }, bot); if (sub) txt(x + 11, 110 + w / 2 + 26, sub, { "text-anchor": "middle", "font-size": 9.5, fill: MUTED }, bot); }
      txt(20, 44, "plain", { "font-size": 11, fill: INK, "font-weight": 700 }, bot);
      block(20, 100, "256", "", "#e4e7eb"); txt(62, 114, "3×3 →", { "font-size": 10.5, fill: INK }, bot); block(100, 100, "256", "", "#bfdbfe");
      txt(240, 44, "bottleneck", { "font-size": 11, fill: INK, "font-weight": 700 }, bot);
      block(240, 100, "256", "", "#e4e7eb"); txt(266, 114, "1×1", { "font-size": 10, fill: INK }, bot); block(292, 25, "64", "", "#fde68a");
      txt(316, 114, "3×3", { "font-size": 10, fill: INK }, bot); block(342, 25, "64", "", "#fde68a"); txt(366, 114, "1×1", { "font-size": 10, fill: INK }, bot); block(392, 100, "256", "", "#bfdbfe");
      txt(20, 196, big(BOT.plain.p) + " weights, " + (BOT.plain.m / 1e9).toFixed(2) + " G MACs", { "font-size": 10.5, fill: INK }, bot);
      txt(240, 196, big(BOT.tot.p) + " weights, " + (BOT.tot.m / 1e9).toFixed(2) + " G MACs", { "font-size": 10.5, fill: GREEN, "font-weight": 700 }, bot);
    } else if (b.type === "matmul") {                    // 1x1 as one matrix product: W (2x3) times X (3x16)
      txt(10, 18, "the whole 1 × 1 layer is one matrix product", { "font-size": 11.5, fill: INK, "font-weight": 700 }, bot);
      var Xf = [XR, XG, XB].map(function (A) { return [].concat.apply([], A); });
      var cw = 15;
      cells(bot, W1, 10, 60, 18, { fill: function () { return "#fff1d6"; }, size: 10 });
      txt(37, 112, "W: 2 × 3", { "text-anchor": "middle", "font-size": 10, fill: MUTED }, bot);
      txt(74, 80, "·", { "font-size": 22, fill: INK }, bot);
      cells(bot, Xf, 86, 50, cw, { fill: function (i, j, v) { return chan(i, v); }, size: 8.5 });
      txt(86 + 8 * cw, 112, "X: 3 × 16 (one column per pixel)", { "text-anchor": "middle", "font-size": 10, fill: MUTED }, bot);
      var Yf = Y1.map(function (A) { return [].concat.apply([], A); });
      txt(10, 140, "=", { "font-size": 18, fill: INK }, bot);
      cells(bot, Yf, 86, 128, cw, { fill: function (i, j, v) { return div(v, 4); }, size: 8.5, bold: true });
      txt(86 + 8 * cw, 176, "Y: 2 × 16, reshaped back to 2 × 4 × 4", { "text-anchor": "middle", "font-size": 10, fill: MUTED }, bot);
      bot.setAttribute("viewBox", "0 0 460 186");
    } else if (b.type === "curve") {
      var A = { l: 54, r: 444, t: 14, b: 172 }, y0 = 1e-12, y1 = 1e4;
      A.X = function (v) { return A.l + v / TT * (A.r - A.l); };
      A.Y = function (v) { return A.b - (Math.log10(Math.max(y0, Math.min(y1, v))) - Math.log10(y0)) / (Math.log10(y1) - Math.log10(y0)) * (A.b - A.t); };
      el("line", { x1: A.l, x2: A.r, y1: A.b, y2: A.b, stroke: MUTED }, bot); el("line", { x1: A.l, x2: A.l, y1: A.t, y2: A.b, stroke: MUTED }, bot);
      [0, 25, 50, 75, 100].forEach(function (v) { txt(A.X(v), A.b + 16, String(v), { "text-anchor": "middle", "font-size": 10.5, fill: MUTED }, bot); });
      [1e-12, 1e-8, 1e-4, 1, 1e4].forEach(function (v) { el("line", { x1: A.l, x2: A.r, y1: A.Y(v), y2: A.Y(v), stroke: "#eef0f2" }, bot); txt(A.l - 6, A.Y(v) + 4, v === 1 ? "1" : "1e" + Math.round(Math.log10(v)), { "text-anchor": "end", "font-size": 10.5, fill: MUTED }, bot); });
      txt((A.l + A.r) / 2, 204, "gradient-descent step", { "text-anchor": "middle", "font-size": 11.5, fill: INK }, bot);
      var yy = txt(14, 93, "loss (log scale)", { "text-anchor": "middle", "font-size": 11.5, fill: INK }, bot); yy.setAttribute("transform", "rotate(-90 14 93)");
      LRS.forEach(function (lr) {
        var on = lr === b.lr, d = HIST[lr].map(function (q, i) { return (i ? "L" : "M") + A.X(q.t).toFixed(1) + "," + A.Y(q.L).toFixed(1); }).join(" ");
        el("path", { d: d, fill: "none", stroke: on ? BLUE : "#cbd2d9", "stroke-width": on ? 2.8 : 1.3 }, bot);
      });
      txt(A.r - 4, A.t + 12, "η = " + b.lr + (b.lr > 2 / LAMBDA_MAX ? " diverges" : ""), { "text-anchor": "end", "font-size": 11.5, fill: b.lr > 2 / LAMBDA_MAX ? RED : BLUE, "font-weight": 700, class: "ch-lab" }, bot);
    } else if (b.type === "eig") {                       // the colour cloud's main direction
      txt(10, 18, "curvature = colour second-moment matrix C (3 × 3)", { "font-size": 11.5, fill: INK, "font-weight": 700 }, bot);
      EIG.vals.slice().reverse().forEach(function (v, q) {
        var vec = EIG.vecs[2 - q], x0 = 20, y0 = 46 + q * 50, w = 260 * v / LAMBDA_MAX;
        el("rect", { x: x0 + 110, y: y0 - 12, width: w, height: 18, fill: q ? "#cbd2d9" : BLUE }, bot);
        txt(x0, y0 + 2, "λ" + (3 - q) + " = " + f(v, 3), { "font-size": 11.5, fill: INK, "font-weight": 700 }, bot);
        txt(x0 + 116 + w, y0 + 2, "(" + vec.map(function (u) { return f(u, 2); }).join(", ") + ")", { "font-size": 10.5, fill: MUTED }, bot);
      });
      txt(10, 196, "largest: R, G, B together (brightness) → it limits the step size", { "font-size": 11, fill: MUTED }, bot);
    }
  }

  /* ---------- the steps ---------- */
  var pick = [0, 1], lrSel = LR0;
  function prodLine(q, r0, c0) {
    var K = KS[q], terms = [], s = BIAS[q], partial = [];
    [0, 1, 2].forEach(function (c) {
      var t = [], ps = 0;
      for (var a = 0; a < 2; a++) for (var b = 0; b < 2; b++) { t.push(f(X[c][r0 + a][c0 + b], 0) + " \\cdot " + tn(K[c][a][b])); ps += X[c][r0 + a][c0 + b] * K[c][a][b]; }
      terms.push("\\underbrace{" + t.join(" + ") + "}_{" + CH[c] + ":\\ " + f(ps, 0) + "}"); s += ps; partial.push(ps);
    });
    return { lines: terms, sum: s, partial: partial };
  }
  function getSteps() {
    var st = [];
    // ---------------- 1 · channels ----------------
    st.push({ phase: "a", title: "A colour picture is three grids",
      text: "A colour picture stores three numbers per pixel: how much red, green and blue. So it is not one grid but three, the <b>channels</b>, stacked into a tensor of shape channels × height × width. Our 4 × 4 picture (values 0–3) has a red band on the left, a green square in the middle and a little blue everywhere: pixel (0, 0) is $(R, G, B) = (3, 0, 1)$. Deeper in a CNN the channels are no longer colours but feature maps, 64, 256 or more of them, each the output of one detector of the layer below; everything on this page works the same way for them.",
      tex: ["\\mathbf X \\in \\mathbb R^{c_{\\text{in}} \\times h \\times w} = \\mathbb R^{3 \\times 4 \\times 4}, \\qquad \\mathbf x_{:,0,0} = (3, 0, 1)"],
      show: { top: { mode: "pic", px: [0, 0] }, legend: [[CHC[0], "red"], [CHC[1], "green"], [CHC[2], "blue"]] } });
    st.push({ phase: "a", title: "One kernel, one slice per input channel",
      text: "A kernel for a 3-channel input has 3 slices, one per channel: its shape is $c_{\\text{in}} \\times k \\times k = 3 \\times 2 \\times 2$, so 12 weights. Our first kernel uses the same left-minus-right edge slice $\\left[\\begin{smallmatrix}1 & -1\\\\ 1 & -1\\end{smallmatrix}\\right]$ in every channel. Each slice is slid over <b>its own</b> channel exactly as in E5.1, giving three <b>partial maps</b> of size 3 × 3.",
      tex: ["\\mathbf K \\in \\mathbb R^{c_{\\text{in}} \\times k \\times k} = \\mathbb R^{3 \\times 2 \\times 2}: \\ 12 \\text{ weights}"],
      show: { top: { mode: "slices", q: 0, sum: false }, legend: [[AMBER, "kernel slices"], [BLUE, "partial maps: blue +, red −"]] } });
    // ---------------- 2 · many in, one out ----------------
    var pl = prodLine(0, 0, 1);
    st.push({ phase: "b", title: "One output: add the three partial sums",
      text: "The output at (0, 1) takes the 2 × 2 window at rows 0–1, columns 1–2 in <b>all three channels</b>: four products per channel, twelve in all. The red window straddles the red band's edge (3, 3 on the left, 0, 0 on the right): $6$. The green window has the green square on its right: $-2$. Blue is flat: $0$. One output value adds them up, plus a bias (0 here): $Y_{0,1} = 6 - 2 + 0 = " + f(pl.sum, 0) + "$. A multi-channel convolution is just this: one ordinary convolution per channel, then a sum.",
      tex: ["Y_{0,1} = 0 + " + pl.lines[0], "\\quad + " + pl.lines[1], "\\quad + " + pl.lines[2], "Y_{0,1} = 0 + " + pl.partial.map(tn).join(" + ") + " = " + f(pl.sum, 0)],
      show: { top: { mode: "slices", q: 0, pos: [0, 1] }, legend: [[AMBER, "window (0, 1) in every channel"]] } });
    var pq = pick, plq = prodLine(0, pq[0], pq[1]);
    st.push({ phase: "b", title: "The whole output map",
      text: "Doing this at all nine positions gives the three partial maps (one per channel) and their sum. <b>Tap any cell of the output</b> to see its twelve products. The red channel reports its edge (6) down the whole column 1; the green channel reports the left edge of the green square ($-2$, $-4$, $-2$) in the same column, with the opposite sign because the square is bright on its right. Added up they partly cancel: 4, 2, 4. The output is one grid, no matter how many input channels there were. Cost: $9 \\times 12 = 108$ multiplications.",
      tex: ["Y = b + \\sum_{c=1}^{3} X_c \\star K_c", "Y_{" + pq[0] + "," + pq[1] + "} = 0 + " + plq.lines[0], "\\quad + " + plq.lines[1], "\\quad + " + plq.lines[2], "Y_{" + pq[0] + "," + pq[1] + "} = " + plq.partial.map(function (v) { return tn(v); }).join(" + ") + " = " + f(plq.sum, 0)],
      show: { top: { mode: "slices", q: 0, pos: pq, tap: true }, legend: [[AMBER, "tap an output cell"]] } });
    var p2 = prodLine(1, 1, 1);
    st.push({ phase: "b", title: "Why add? A detector that sees colour",
      text: "Adding the channels lets one kernel combine them, with different weights per channel. Kernel 2 has an all-ones slice for red, all minus-ones for green, zeros for blue, and bias $-2$: it computes \"amount of red minus amount of green\" in each window. It is $12 - 0 - 2 = " + f(OUT[1].Y[0][0], 0) + "$ in the red band, $0 - 8 - 2 = " + f(OUT[1].Y[1][2], 0) + "$ on the green square, and at (1, 1), where the window holds half red and half green, $6 - 4 - 2 = " + f(p2.sum, 0) + "$. Blue does not matter at all. No single-channel kernel can do this: whether a pixel is red, green or grey depends on all three numbers together. In a trained network the first layer is full of such colour-and-edge detectors, and deeper layers combine their maps the same way.",
      tex: p2.lines.map(function (l, i) { return (i ? "\\quad + " : "Y^{(2)}_{1,1} = -2 + ") + l; }).concat(["Y^{(2)}_{1,1} = -2 + " + p2.partial.map(tn).join(" + ") + " = " + f(p2.sum, 0)]),
      show: { top: { mode: "slices", q: 1, pos: [1, 1] }, legend: [[RED, "red: more green than red"], [BLUE, "blue: more red"]] } });
    // ---------------- 3 · many out ----------------
    st.push({ phase: "c", title: "Several output channels: several kernels",
      text: "One kernel gives one output channel. A layer that looks for $c_{\\text{out}}$ different patterns has $c_{\\text{out}}$ kernels, each with $c_{\\text{in}}$ slices, and one bias each. Their outputs are stacked into a new tensor with $c_{\\text{out}}$ channels, which is the input of the next layer. Our layer has the edge kernel and the red-minus-green kernel: its weight tensor has shape $2 \\times 3 \\times 2 \\times 2$, and its output has shape $2 \\times 3 \\times 3$.",
      tex: ["\\mathbf Y_o = b_o + \\sum_{c=1}^{c_{\\text{in}}} \\mathbf X_c \\star \\mathbf K_{o,c}, \\quad o = 1, \\dots, c_{\\text{out}}", "\\mathbf K \\in \\mathbb R^{c_{\\text{out}} \\times c_{\\text{in}} \\times k \\times k} = \\mathbb R^{2 \\times 3 \\times 2 \\times 2}"],
      show: { top: { mode: "multi" }, bot: { type: "tensor" }, legend: [[AMBER, "kernels"], [BLUE, "output channels"]] } });
    st.push({ phase: "c", title: "Counting parameters",
      text: "Every output channel has $c_{\\text{in}} k^2$ weights and one bias: $c_{\\text{out}}(c_{\\text{in}} k^2 + 1)$ parameters. Our layer: $2 \\times (3 \\times 4 + 1) = 26$. The count depends on the channels and the kernel size, <b>never on the picture size</b>: the same 26 numbers would process a 4 × 4 or a 4000 × 4000 picture. Real layers are bigger mainly because of the channels: the input channel count multiplies the output channel count, so a 3 × 3 layer from 256 to 256 channels already has 590,080 parameters.",
      tex: ["P = c_{\\text{out}}\\,(c_{\\text{in}}\\, k^2 + 1) = 2 \\cdot (3 \\cdot 2^2 + 1) = 26", "256 \\cdot (256 \\cdot 9 + 1) = 590{,}080"],
      html: tbl(["layer", "parameters"], PTABLE.map(function (r) { return [r.name, big(r.p)]; })),
      show: { top: { mode: "multi" }, bot: { type: "tensor" }, legend: [] } });
    st.push({ phase: "c", title: "Counting the cost",
      text: "Every output value of every output channel needs $c_{\\text{in}} k^2$ multiplications, so a layer needs $h_{\\text{out}} w_{\\text{out}}\\, c_{\\text{out}}\\, c_{\\text{in}}\\, k^2$ multiply–adds (MACs). Ours: $3 \\cdot 3 \\cdot 2 \\cdot 3 \\cdot 4 = 216$. Unlike the parameters, the cost does grow with the picture. At 56 × 56 with 256 channels in and out, a 3 × 3 layer costs $56^2 \\cdot 256^2 \\cdot 9 \\approx 1.85$ billion MACs per picture; the product $c_{\\text{in}} c_{\\text{out}}$ is what makes wide layers expensive.",
      tex: ["\\text{MACs} = h_{\\text{out}}\\, w_{\\text{out}}\\, c_{\\text{out}}\\, c_{\\text{in}}\\, k^2 = 3 \\cdot 3 \\cdot 2 \\cdot 3 \\cdot 4 = 216", "56^2 \\cdot 256 \\cdot 256 \\cdot 9 = " + texBig(BOT.plain.m)],
      html: tbl(["layer", "output", "MACs"], PTABLE.map(function (r) { return [r.name, r.hw + " × " + r.hw, big(r.m)]; })),
      show: { top: { mode: "multi" }, legend: [] } });
    // ---------------- 4 · 1x1 ----------------
    st.push({ phase: "d", title: "A 1 × 1 kernel: one pixel, all channels",
      text: "With $k = 1$ the window is a single pixel, so the kernel sees no neighbours at all; it only <b>mixes the channels</b> of each pixel. Each output channel is a weighted sum of the input channels at the same position: with two output channels that is a $2 \\times 3$ matrix $\\mathbf W$ times the pixel's colour vector. Our $\\mathbf W$ computes brightness $R + G + B$ and red minus green $R - G$. At pixel (0, 0), $\\mathbf x = (3, 0, 1)$ gives $\\mathbf y = (4, 3)$.",
      tex: ["\\mathbf y_{:,i,j} = \\mathbf W\\, \\mathbf x_{:,i,j} + \\mathbf b", "\\begin{bmatrix} 1 & 1 & 1 \\\\ 1 & -1 & 0 \\end{bmatrix} \\begin{bmatrix} 3 \\\\ 0 \\\\ 1 \\end{bmatrix} = \\begin{bmatrix} 3 + 0 + 1 \\\\ 3 - 0 + 0 \\end{bmatrix} = \\begin{bmatrix} 4 \\\\ 3 \\end{bmatrix}"],
      show: { top: { mode: "px", px: [0, 0] }, legend: [[AMBER, "the pixel"]] } });
    st.push({ phase: "d", title: "The same matrix at every pixel",
      text: "The same $\\mathbf W$ is applied at all 16 pixels, which is exactly a fully connected layer from 3 inputs to 2 outputs, shared over the positions. At pixel (1, 2), inside the green square, $\\mathbf x = (0, 2, 1)$ gives brightness 3 and red minus green $-2$. Written for the whole picture, put each pixel's colour vector in a column of a $3 \\times 16$ matrix; then the layer is <b>one matrix product</b>, $\\mathbf Y = \\mathbf W \\mathbf X$, and the result is reshaped back to $2 \\times 4 \\times 4$. Libraries compute 1 × 1 convolutions exactly like this, which makes them very fast.",
      tex: ["\\mathbf W \\begin{bmatrix} 0 \\\\ 2 \\\\ 1 \\end{bmatrix} = \\begin{bmatrix} 3 \\\\ -2 \\end{bmatrix}", "\\underbrace{\\mathbf Y}_{2 \\times 16} = \\underbrace{\\mathbf W}_{2 \\times 3}\\, \\underbrace{\\mathbf X}_{3 \\times 16}"],
      show: { top: { mode: "px", px: [1, 2], maps: true }, bot: { type: "matmul" }, legend: [[AMBER, "pixel (1, 2)"]] } });
    var B = BOT;
    st.push({ phase: "d", title: "Shrinking channels: the bottleneck",
      text: "Since a 1 × 1 layer costs only $c_{\\text{in}} c_{\\text{out}}$ per pixel, it is the cheapest way to change the number of channels. ResNet's <b>bottleneck</b> uses it around the expensive 3 × 3 layer: 1 × 1 from 256 down to 64 channels, 3 × 3 at 64 channels, 1 × 1 back up to 256. On a 56 × 56 map that needs " + big(B.tot.p) + " weights and " + (B.tot.m / 1e6).toFixed(1) + " million MACs, against " + big(B.plain.p) + " and " + (B.plain.m / 1e6).toFixed(1) + " million for one plain 3 × 3 layer at 256 channels: " + (B.plain.m / B.tot.m).toFixed(1) + " times cheaper. With a ReLU after each 1 × 1 layer, the network also gains a nonlinearity per pixel at almost no cost (the idea of Network in Network, 2014).",
      tex: ["\\begin{aligned} \\text{plain: } & 256 \\cdot 256 \\cdot 9 = " + texBig(B.plain.p) + " \\\\ \\text{bottleneck: } & 256 \\cdot 64 + 64 \\cdot 64 \\cdot 9 + 64 \\cdot 256 = " + texBig(B.tot.p) + "\\end{aligned}", "\\frac{" + texBig(B.plain.m) + "}{" + texBig(B.tot.m) + "} = " + f(B.plain.m / B.tot.m, 2)],
      html: tbl(["layer", "weights", "MACs at 56 × 56"], B.layers.map(function (L) { return [L.name, big(L.p), big(L.m)]; }).concat([["<b>bottleneck</b>", "<b>" + big(B.tot.p) + "</b>", "<b>" + big(B.tot.m) + "</b>"], ["plain 3×3, 256 → 256", big(B.plain.p), big(B.plain.m)]])),
      show: { top: { mode: "px", px: [0, 0] }, bot: { type: "bottleneck" }, legend: [] } });
    // ---------------- 5 · learning ----------------
    var g0 = lossGrad([[0, 0, 0], [0, 0, 0]]);
    st.push({ phase: "e", title: "Learning a 1 × 1 layer: every pixel is an example",
      text: "Can gradient descent find a channel mixing from data? Take a 16 × 16 colour picture (values 0–3 from a small random generator), and targets made by a secret $2 \\times 3$ matrix $\\mathbf W^*$ (a brightness-like mix and red minus green). The loss is the squared error over all $m = 256$ pixels and both outputs. Because the same $\\mathbf W$ acts on every pixel, its gradient adds one outer product per pixel: error vector times colour vector. Training a 1 × 1 layer is therefore exactly linear regression where every pixel is one training example with 3 inputs and 2 targets. At $\\mathbf W = \\mathbf 0$ the error is minus the target, and the loss is " + f(g0.L, 4) + ".",
      tex: ["L(\\mathbf W) = \\frac{1}{2m} \\sum_{p=1}^{m} \\lVert \\mathbf W \\mathbf x_p - \\mathbf t_p \\rVert^2, \\quad m = 256", "\\nabla_{\\mathbf W} L = \\frac1m \\sum_{p} \\mathbf e_p\\, \\mathbf x_p^{\\top}, \\quad \\mathbf e_p = \\mathbf W \\mathbf x_p - \\mathbf t_p", "\\nabla L(\\mathbf 0) = " + texM(g0.G, function (v) { return f(v, 3); })],
      show: { top: { mode: "learn", hist: HIST[LR0].slice(0, 1) }, legend: [[BLUE, "blue +"], [RED, "red −"]] } });
    var C = CMOM;
    st.push({ phase: "e", title: "How large may the step be?",
      text: "The loss is quadratic in $\\mathbf W$, and its curvature is the colour second-moment matrix $\\mathbf C = \\frac1m \\sum_p \\mathbf x_p \\mathbf x_p^\\top$: a 3 × 3 matrix, however many pixels there are. Its largest eigenvalue, " + f(LAMBDA_MAX, 3) + ", belongs to the direction $(" + EIG.vecs[2].map(function (u) { return f(u, 2); }).join(", ") + ")$: all three channels together, i.e. brightness. The channel averages are about " + f(MEAN[0], 2) + ", " + f(MEAN[1], 2) + ", " + f(MEAN[2], 2) + " and every pixel has some brightness, so this direction dominates. Gradient descent is stable only for $\\eta < 2/\\lambda_{\\max} = " + f(2 / LAMBDA_MAX, 4) + "$, and the smallest eigenvalue " + f(EIG.vals[0], 3) + " sets how fast the slowest direction (a colour difference) converges.",
      tex: ["\\mathbf C = \\frac1m \\sum_p \\mathbf x_p \\mathbf x_p^{\\top} = " + texM(C, function (v) { return f(v, 3); }), "\\lambda = " + EIG.vals.map(function (v) { return f(v, 3); }).join(",\\ ") + " \\ \\Rightarrow\\ \\eta < \\frac{2}{" + f(LAMBDA_MAX, 3) + "} = " + f(2 / LAMBDA_MAX, 4)],
      show: { top: { mode: "learn", hist: HIST[LR0].slice(0, 1) }, bot: { type: "eig" }, legend: [] } });
    var H = HIST[lrSel], last = H[TT], div_ = lrSel > 2 / LAMBDA_MAX;
    st.push({ phase: "e", title: "Training the 1 × 1 layer",
      text: "Choose the learning rate. " + (div_ ? "With $\\eta = " + lrSel + "$, above the limit " + f(2 / LAMBDA_MAX, 4) + ", the brightness direction overshoots more at every step and the loss explodes to " + fe(last.L) + "." : "With $\\eta = " + lrSel + "$ the loss falls from " + f(H[0].L, 4) + " to $" + fe(last.L, true) + "$ in " + TT + " steps and $\\mathbf W$ " + (last.L < 1e-8 ? "is the secret matrix to four decimals." : "is still on its way to the secret matrix.") + (lrSel === 0.26 ? " This rate is close to the limit: along the brightness direction each step overshoots and the error flips sign, shrinking only by a factor $|1 - \\eta \\lambda_{\\max}| = " + f(Math.abs(1 - 0.26 * LAMBDA_MAX), 2) + "$ per step, so it ends far behind $\\eta = 0.2$." : "")) + " Since every pixel is an example, a 1 × 1 layer learns from every position of every picture at once, which is one reason networks can afford many of them.",
      tex: ["\\mathbf W_{t+1} = \\mathbf W_t - \\eta\\, \\nabla L(\\mathbf W_t)", "\\mathbf W_{" + TT + "} = " + texM(last.W, function (v) { return Math.abs(v) > 1e6 ? fe(v, true) : f(v, 4); })],
      html: '<div class="ch-btns"><span>learning rate η:</span>' + LRS.map(function (v) { return '<button type="button" data-lr="' + v + '"' + (v === lrSel ? ' class="on"' : "") + ">" + v + "</button>"; }).join("") + "</div>" +
        tbl(["η", "loss at " + TT, "W₁₁", "W₂₂"], LRS.map(function (lr) { var q = HIST[lr]; return [lr, fe(q[TT].L), Math.abs(q[TT].W[0][0]) > 1e6 ? fe(q[TT].W[0][0]) : f(q[TT].W[0][0], 4), Math.abs(q[TT].W[1][1]) > 1e6 ? fe(q[TT].W[1][1]) : f(q[TT].W[1][1], 4)]; })),
      show: { top: { mode: "learn", hist: H }, bot: { type: "curve", lr: lrSel }, legend: [[BLUE, "selected η"]] } });
    st.push({ phase: "e", title: "In PyTorch",
      text: "<code>nn.Conv2d(c_in, c_out, k)</code> creates the weight tensor $c_{\\text{out}} \\times c_{\\text{in}} \\times k \\times k$ and one bias per output channel; inputs are shaped (batch, channels, height, width). A 1 × 1 layer is <code>nn.Conv2d(c_in, c_out, 1)</code>. All numbers of this walkthrough were checked against <code>torch.nn.functional.conv2d</code>, the parameter counts against <code>nn.Conv2d</code>, the gradient against autograd and the training runs against a PyTorch SGD loop.",
      html: '<pre class="ch-code">import torch, torch.nn as nn\n\nx = torch.randn(1, 3, 224, 224)          # batch, channels, height, width\nconv = nn.Conv2d(3, 64, 3, padding=1)    # 64 kernels of shape 3 x 3 x 3\nprint(conv.weight.shape)                 # (64, 3, 3, 3)\nprint(sum(p.numel() for p in conv.parameters()))   # 64 * (27 + 1) = 1,792\n\nmix = nn.Conv2d(64, 16, kernel_size=1)   # 1 x 1: mixes channels per pixel\nprint(mix(conv(x)).shape)                # (1, 16, 224, 224)</pre>',
      tex: ["P = 64 \\cdot (3 \\cdot 3^2 + 1) = 1{,}792"],
      show: { top: { mode: "multi" }, bot: { type: "tensor" }, legend: [] } });
    return st;
  }

  var show = {};
  function draw() {
    drawTop(show.top || {});
    drawBot(show.bot);
    app.querySelector("#ch-legend").innerHTML = (show.legend || []).map(function (q) { return '<span><i style="background:' + q[0] + '"></i>' + q[1] + "</span>"; }).join("");
  }
  top.addEventListener("click", function (ev) {                // step 4: tap an output cell
    if (!show.top || !show.top.tap) return;
    var pt = top.createSVGPoint(); pt.x = ev.clientX; pt.y = ev.clientY;
    var p = pt.matrixTransform(top.getScreenCTM().inverse()), ys = 34 + 3 * 122 + 6 + 18;
    var j = Math.floor((p.x - 240) / 34), i = Math.floor((p.y - ys) / 34);
    if (i >= 0 && i < 3 && j >= 0 && j < 3) { pick = [i, j]; stepper.refresh(); }
  });
  card.addEventListener("click", function (ev) {
    var b = ev.target.closest("[data-lr]");
    if (b) { lrSel = +b.getAttribute("data-lr"); stepper.refresh(); }
  });
  var stepper = Stepper({
    bar: app.querySelector("#ch-bar"), card: card,
    phases: [{ key: "a", label: "1 · Channels" }, { key: "b", label: "2 · Many in, one out" }, { key: "c", label: "3 · Many out" }, { key: "d", label: "4 · 1 × 1 convolution" }, { key: "e", label: "5 · Learning" }],
    getSteps: getSteps,
    onStep: function (i, s) { show = s.show || {}; draw(); },
    playMs: 7000,
  });

  /* ---------- "Try it yourself" ---------- */
  var PRESETS = {
    identity: { W: [[1, 0, 0], [0, 1, 0], [0, 0, 1]], b: [0, 0, 0] },
    grey: { W: [[0.299, 0.587, 0.114], [0.299, 0.587, 0.114], [0.299, 0.587, 0.114]], b: [0, 0, 0] },
    swap: { W: [[0, 0, 1], [0, 1, 0], [1, 0, 0]], b: [0, 0, 0] },
    rg: { W: [[0.33, 0.33, 0.33], [1, -1, 0], [0, 0, 1]], b: [0, 0, 0] },
    sepia: { W: [[0.393, 0.769, 0.189], [0.349, 0.686, 0.168], [0.272, 0.534, 0.131]], b: [0, 0, 0] },
    invert: { W: [[-1, 0, 0], [0, -1, 0], [0, 0, -1]], b: [1, 1, 1] },
  };
  var TRY = { pic: "shapes", W: PRESETS.identity.W.map(function (r) { return r.slice(); }), b: [0, 0, 0], px: [10, 9] };
  var win = app.querySelector("#ch-win");
  win.innerHTML = [0, 1, 2].map(function (o) { return '<div class="ch-wrow"><span style="color:' + CHC[o] + '">' + CH[o] + "′</span>" + [0, 1, 2].map(function (c) { return '<input type="number" step="0.1" data-w="' + o + c + '" aria-label="W ' + o + "," + c + '">'; }).join("") + '<span class="ch-plus">+</span><input type="number" step="0.1" data-b="' + o + '" aria-label="bias ' + o + '"></div>'; }).join("");
  function fillInputs() {
    Array.prototype.forEach.call(win.querySelectorAll("[data-w]"), function (inp) { var k = inp.getAttribute("data-w"); inp.value = TRY.W[+k[0]][+k[1]]; });
    Array.prototype.forEach.call(win.querySelectorAll("[data-b]"), function (inp) { inp.value = TRY.b[+inp.getAttribute("data-b")]; });
  }
  function paint(cv, fn) {
    var ctx = cv.getContext("2d"), im = ctx.createImageData(32, 32);
    for (var i = 0; i < 32; i++) for (var j = 0; j < 32; j++) { var rgb = fn(i, j), k = 4 * (i * 32 + j); im.data[k] = rgb[0]; im.data[k + 1] = rgb[1]; im.data[k + 2] = rgb[2]; im.data[k + 3] = 255; }
    ctx.putImageData(im, 0, 0);
  }
  function solveTry() {
    var P = picture(TRY.pic), Y = conv1x1(P, TRY.W, TRY.b), cl = function (v) { return Math.round(255 * Math.max(0, Math.min(1, v))); };
    paint(app.querySelector("#ch-in"), function (i, j) { return [cl(P[0][i][j]), cl(P[1][i][j]), cl(P[2][i][j])]; });
    paint(app.querySelector("#ch-out"), function (i, j) { return [cl(Y[0][i][j]), cl(Y[1][i][j]), cl(Y[2][i][j])]; });
    [0, 1, 2].forEach(function (o) {
      var vm = vmaxOf([Y[o]]);
      paint(app.querySelector("#ch-o" + o), function (i, j) { return div(Y[o][i][j], vm).match(/\d+/g).map(Number); });
    });
    var p = TRY.px, x = [0, 1, 2].map(function (c) { return P[c][p[0]][p[1]]; }), y = [0, 1, 2].map(function (o) { return Y[o][p[0]][p[1]]; });
    app.querySelector("#ch-stat").innerHTML = "Pixel (" + p[0] + ", " + p[1] + "): x = (" + x.map(function (v) { return f(v, 2); }).join(", ") + ") → y = W x + b = (" + y.map(function (v) { return f(v, 3); }).join(", ") + ")." +
      " Parameters: 3 × 3 weights + 3 biases = 12. Multiplications: 32 × 32 pixels × 9 = 9,216." +
      (TRY.W.every(function (r) { return r.every(function (v, c) { return Math.abs(v - TRY.W[0][c]) < 1e-12; }); }) ? " All rows are equal, so the three output channels are the same picture (grey)." : "") +
      (y.some(function (v) { return v < 0 || v > 1; }) ? " Some outputs are outside 0–1; the colour picture clips them, the channel maps show them." : "");
  }
  win.addEventListener("input", function (ev) {
    var t = ev.target, v = parseFloat(t.value); if (!isFinite(v)) return;
    if (t.hasAttribute("data-w")) { var k = t.getAttribute("data-w"); TRY.W[+k[0]][+k[1]] = v; }
    if (t.hasAttribute("data-b")) TRY.b[+t.getAttribute("data-b")] = v;
    markOn("data-pre", ""); solveTry();
  });
  function markOn(attr, val) { Array.prototype.forEach.call(app.querySelectorAll("[" + attr + "]"), function (b) { b.classList.toggle("on", b.getAttribute(attr) === String(val)); }); }
  Array.prototype.forEach.call(app.querySelectorAll("[data-pic]"), function (b) { b.addEventListener("click", function () { TRY.pic = b.getAttribute("data-pic"); markOn("data-pic", TRY.pic); solveTry(); }); });
  Array.prototype.forEach.call(app.querySelectorAll("[data-pre]"), function (b) { b.addEventListener("click", function () { var P = PRESETS[b.getAttribute("data-pre")]; TRY.W = P.W.map(function (r) { return r.slice(); }); TRY.b = P.b.slice(); fillInputs(); markOn("data-pre", b.getAttribute("data-pre")); solveTry(); }); });
  var cin = app.querySelector("#ch-in");
  function pointAt(ev) { var r = cin.getBoundingClientRect(); var j = Math.floor((ev.clientX - r.left) / r.width * 32), i = Math.floor((ev.clientY - r.top) / r.height * 32); if (i >= 0 && i < 32 && j >= 0 && j < 32) { TRY.px = [i, j]; solveTry(); } }
  cin.addEventListener("pointermove", pointAt); cin.addEventListener("pointerdown", pointAt);
  markOn("data-pic", "shapes"); markOn("data-pre", "identity"); fillInputs(); solveTry();

  window.ChStepApi = { X: X, KS: KS, BIAS: BIAS, OUT: OUT, W1: W1, Y1: Y1, BOT: BOT, PTABLE: PTABLE, XL: XL, TL: TL, CMOM: CMOM, EIG: EIG, HIST: HIST,
    conv1x1: conv1x1, convMulti: convMulti, picture: picture, steps: function () { return getSteps(); }, stepper: function () { return stepper; } };
}
