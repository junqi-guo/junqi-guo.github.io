/* Padding and stride, step by step. Part 1: why the size shrinks (a 7x7 picture, the Sobel kernel, a 5x5 output) and how often
 * each pixel is used. Part 2: zero padding ("same" size), an output computed by hand with zeros in the window, the fake edge
 * zeros create at a bright border, and the reflect / replicate / circular padding modes. Part 3: stride; the output-size
 * formula derived from the window start positions; stride = stride-1 output subsampled; rows that no window reaches. Part 4:
 * shapes and cost through the stem of a real network. Part 5: learning a kernel through a strided convolution: the gradient
 * with padding and stride, and what happens to the training signal (25, 9 and 4 equations for strides 1, 2, 3).
 * "Try it yourself": choose n, k, p, s and the padding mode; see the padded grid, the window positions, the coverage and the output.
 * Self-written for the Hands-on AI & STEM Teaching Studio. Licence: MIT.
 * demo-builds/check_padstep.py repeats every number with NumPy and PyTorch (conv2d with padding, stride and padding_mode,
 * autograd and an SGD loop). URL hash: #step=N.
 */
function PadStepDemo() {
  "use strict";
  var app = document.getElementById("app");

  /* ---------- random numbers ---------- */
  function LCG(seed) { var s = seed >>> 0; return function () { s = (Math.imul(s, 1664525) + 1013904223) >>> 0; return s / 4294967296; }; }

  /* ---------- padding, stride and the examples ---------- */
  var X7 = [[3, 3, 3, 3, 3, 0, 0], [3, 3, 3, 3, 3, 0, 0], [3, 3, 3, 3, 1, 0, 0], [3, 3, 3, 1, 0, 0, 0], [3, 3, 1, 0, 0, 0, 0], [3, 1, 0, 0, 0, 0, 0], [1, 0, 0, 0, 0, 0, 0]];
  var SOBEL = [[1, 0, -1], [2, 0, -2], [1, 0, -1]];
  function pad(X, p, mode) {                            // pad p rows/columns on every side: zeros, reflect, replicate or circular
    var n = X.length, m = X[0].length, P = [];
    function idx(i, len) {
      if (i >= 0 && i < len) return i;
      if (mode === "reflect") { var r = i < 0 ? -i : 2 * (len - 1) - i; return r; }
      if (mode === "replicate") return i < 0 ? 0 : len - 1;
      if (mode === "circular") return ((i % len) + len) % len;
      return -1;
    }
    for (var i = -p; i < n + p; i++) {
      var row = [];
      for (var j = -p; j < m + p; j++) { var a = idx(i, n), b = idx(j, m); row.push(a < 0 || b < 0 ? 0 : X[a][b]); }
      P.push(row);
    }
    return P;
  }
  function outSize(n, k, p, s) { return Math.floor((n + 2 * p - k) / s) + 1; }
  function unused(n, k, p, s) { return (n + 2 * p - k) % s; }
  function conv(X, K, p, s, mode) {                     // cross-correlation with padding p, stride s (what conv2d computes)
    var P = pad(X, p || 0, mode || "zeros"), k = K.length, st = s || 1, o1 = outSize(X.length, k, p || 0, st), o2 = outSize(X[0].length, k, p || 0, st), Y = [];
    for (var i = 0; i < o1; i++) {
      var row = [];
      for (var j = 0; j < o2; j++) { var v = 0; for (var a = 0; a < k; a++) for (var b = 0; b < k; b++) v += P[i * st + a][j * st + b] * K[a][b]; row.push(v); }
      Y.push(row);
    }
    return Y;
  }
  function coverage(n, k, p, s) {                       // how many windows use each cell of the padded grid
    var N = n + 2 * p, C = [], o = outSize(n, k, p, s);
    for (var i = 0; i < N; i++) { C.push([]); for (var j = 0; j < N; j++) C[i].push(0); }
    for (var a = 0; a < o; a++) for (var b = 0; b < o; b++) for (var u = 0; u < k; u++) for (var v = 0; v < k; v++) C[a * s + u][b * s + v]++;
    return C;
  }
  function mults(n, k, p, s) { var o = outSize(n, k, p, s); return o * o * k * k; }
  var Y_VALID = conv(X7, SOBEL, 0, 1), Y_SAME = conv(X7, SOBEL, 1, 1), Y_S2 = conv(X7, SOBEL, 1, 2), Y_S3 = conv(X7, SOBEL, 0, 3);
  var MODES = ["zeros", "reflect", "replicate", "circular"];
  var Y_MODE = {}; MODES.forEach(function (m) { Y_MODE[m] = conv(X7, SOBEL, 1, 1, m); });
  // the stem of a ResNet-style network on a 224 x 224 picture: [name, k, p, s, channels in, channels out]
  var STEM = [["conv 7×7, stride 2", 7, 3, 2, 3, 64], ["max-pool 3×3, stride 2", 3, 1, 2, 64, 64], ["conv 3×3", 3, 1, 1, 64, 64], ["conv 3×3, stride 2", 3, 1, 2, 64, 128], ["conv 3×3, stride 2", 3, 1, 2, 128, 256], ["conv 3×3, stride 2", 3, 1, 2, 256, 512]];
  var STEM_ROWS = (function () {
    var n = 224, rows = [];
    STEM.forEach(function (L) {
      var o = outSize(n, L[1], L[2], L[3]), pool = L[0].indexOf("pool") >= 0;
      rows.push({ name: L[0], nin: n, nout: o, cin: L[4], cout: L[5], macs: pool ? 0 : o * o * L[1] * L[1] * L[4] * L[5], params: pool ? 0 : L[1] * L[1] * L[4] * L[5] + L[5], lost: unused(n, L[1], L[2], L[3]) });
      n = o;
    });
    return rows;
  })();

  // learning a kernel through a strided convolution: the 7x7 picture of E5.1 (values 0..3, seed 5), target = Sobel with stride s
  var XL = (function () { var r = LCG(5), X = []; for (var i = 0; i < 7; i++) { var row = []; for (var j = 0; j < 7; j++) row.push(Math.floor(r() * 4)); X.push(row); } return X; })();
  function lossGrad(K, s) {                             // L = (1/2m) sum E^2; dL/dK_ab = (1/m) sum_ij E_ij X_{s i + a, s j + b}
    var T = conv(XL, SOBEL, 0, s), Y = conv(XL, K, 0, s), o = T.length, m = o * o, L = 0, G = [[0, 0, 0], [0, 0, 0], [0, 0, 0]];
    for (var i = 0; i < o; i++) for (var j = 0; j < o; j++) {
      var e = Y[i][j] - T[i][j]; L += e * e;
      for (var a = 0; a < 3; a++) for (var b = 0; b < 3; b++) G[a][b] += e * XL[s * i + a][s * j + b] / m;
    }
    return { L: L / (2 * m), G: G, m: m, T: T };
  }
  function trainS(s, lr, T) {
    var K = [[0, 0, 0], [0, 0, 0], [0, 0, 0]], hist = [];
    for (var t = 0; t <= T; t++) {
      var lg = lossGrad(K, s); hist.push({ t: t, L: lg.L, K: K });
      if (t < T) K = K.map(function (r, a) { return r.map(function (v, b) { return v - lr * lg.G[a][b]; }); });
    }
    return hist;
  }
  function eigSym(H) {                                  // Jacobi eigenvalues of a symmetric matrix
    var n = H.length, A = H.map(function (r) { return r.slice(); });
    for (var sweep = 0; sweep < 100; sweep++) {
      var off = 0; for (var p = 0; p < n; p++) for (var q = p + 1; q < n; q++) off += A[p][q] * A[p][q];
      if (off < 1e-24) break;
      for (p = 0; p < n; p++) for (q = p + 1; q < n; q++) {
        if (Math.abs(A[p][q]) < 1e-300) continue;
        var th = (A[q][q] - A[p][p]) / (2 * A[p][q]), t = (th >= 0 ? 1 : -1) / (Math.abs(th) + Math.sqrt(th * th + 1)), c = 1 / Math.sqrt(t * t + 1), sn = t * c;
        for (var k = 0; k < n; k++) { var akp = A[k][p], akq = A[k][q]; A[k][p] = c * akp - sn * akq; A[k][q] = sn * akp + c * akq; }
        for (k = 0; k < n; k++) { var apk = A[p][k], aqk = A[q][k]; A[p][k] = c * apk - sn * aqk; A[q][k] = sn * apk + c * aqk; }
      }
    }
    return A.map(function (r, i) { return r[i]; }).sort(function (a, b) { return a - b; });
  }
  function hessEig(s) {                                 // curvature of the loss: (1/m) A^T A, A = the windows the stride visits
    var o = outSize(7, 3, 0, s), W = [];
    for (var i = 0; i < o; i++) for (var j = 0; j < o; j++) { var w = []; for (var a = 0; a < 3; a++) for (var b = 0; b < 3; b++) w.push(XL[s * i + a][s * j + b]); W.push(w); }
    var H = []; for (var p = 0; p < 9; p++) { H.push([]); for (var q = 0; q < 9; q++) { var v = 0; W.forEach(function (w) { v += w[p] * w[q]; }); H[p].push(v / W.length); } }
    return eigSym(H);
  }
  var LR = 0.09, TL = 400;
  var LEARN = {}; [1, 2, 3].forEach(function (s) { LEARN[s] = { hist: trainS(s, LR, TL), eig: hessEig(s), eq: Math.pow(outSize(7, 3, 0, s), 2) }; });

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
    if (!isFinite(v)) return tex ? "\\infty" : "∞";
    if (v !== 0 && (Math.abs(v) < 1e-4 || Math.abs(v) >= 1e5)) { var e = Math.floor(Math.log10(Math.abs(v))), m = v / Math.pow(10, e); return tex ? f(m, 1) + " \\times 10^{" + e + "}" : f(m, 1) + "e" + e; }
    return f(v, 6);
  }
  function big(v) { return v.toLocaleString("en-US"); }
  function texNum(v) { return v < 0 ? "(" + f(v, 4) + ")" : f(v, 4); }
  function texM(M, fmt) { return "\\begin{bmatrix}" + M.map(function (r) { return r.map(fmt || function (v) { return f(v, 4); }).join(" & "); }).join(" \\\\ ") + "\\end{bmatrix}"; }
  function tbl(cols, rows, cls) {
    return '<div class="st-wrap"><table class="st-tbl' + (cls ? " " + cls : "") + '"><tr>' + cols.map(function (c) { return "<th>" + c + "</th>"; }).join("") + "</tr>" +
      rows.map(function (r) { return "<tr>" + r.map(function (c) { return "<td>" + c + "</td>"; }).join("") + "</tr>"; }).join("") + "</table></div>";
  }

  /* ---------- layout ---------- */
  var INK = "#1f2933", MUTED = "#7b8794", RED = "#b42318", BLUE = "#1d4ed8", GREEN = "#16a34a", AMBER = "#d97706", PURPLE = "#7c3aed";
  app.innerHTML =
    '<div id="pd-bar"></div>' +
    '<div class="pd-main">' +
    '  <div class="pd-plotbox"><svg id="pd-top" viewBox="0 0 460 300" role="img" aria-label="Padded input, window and output"></svg>' +
    '    <div class="st-legend" id="pd-legend"></div>' +
    '    <svg id="pd-bot" viewBox="0 0 460 210" class="pd-bot" role="img" aria-label="Second picture"></svg></div>' +
    '  <div class="pd-exp"><div id="pd-card"></div></div>' +
    '</div>' +
    '<div class="st-sec"><h2>Try it yourself</h2>' +
    '  <p>Choose the input size n, kernel size k, padding p, stride s and the padding mode. The grid shows the padded input (the red frame is the real input, outside it the added border) with the number of windows that use each cell (red = never used) and a purple dot where each window starts; press <b>Slide</b> to watch the window visit every position. The table gives the size formula with your numbers. For n = 7 the input is the picture of the steps and the output values of the Sobel kernel (k = 3) or a k × k average are shown.</p>' +
    '  <div class="pd-ctrls">' +
    [["n", "input size n", 3, 16, 7], ["k", "kernel k", 1, 7, 3], ["p", "padding p", 0, 4, 1], ["s", "stride s", 1, 4, 2]].map(function (c) { return '<label class="pd-ctl"><span>' + c[1] + ' = <b id="pd-v' + c[0] + '">' + c[4] + '</b></span><input type="range" id="pd-' + c[0] + '" min="' + c[2] + '" max="' + c[3] + '" value="' + c[4] + '"></label>'; }).join("") +
    '  </div>' +
    '  <div class="s2d-row"><span class="s2d-label">padding</span>' + MODES.map(function (m) { return '<button type="button" data-mode="' + m + '">' + m + "</button>"; }).join("") +
    '    <span class="s2d-label">kernel</span><button type="button" data-ker="sobel">Sobel (k = 3)</button><button type="button" data-ker="avg">k × k average</button>' +
    '    <button type="button" id="pd-slide">Slide ▶</button></div>' +
    '  <div class="pd-try"><svg id="pd-play" viewBox="0 0 360 360" role="img" aria-label="Padded input with window coverage"></svg><svg id="pd-out" viewBox="0 0 300 300" role="img" aria-label="Output"></svg></div>' +
    '  <div class="s2d-stats" id="pd-stat"></div></div>';
  var top = app.querySelector("#pd-top"), bot = app.querySelector("#pd-bot"), card = app.querySelector("#pd-card");
  var NS = "http://www.w3.org/2000/svg";
  function el(tag, at, parent) { var e = document.createElementNS(NS, tag); for (var k in at) e.setAttribute(k, at[k]); parent.appendChild(e); return e; }
  function txt(x, y, s, at, parent) { var t = el("text", Object.assign({ x: x, y: y }, at || {}), parent); t.textContent = s; return t; }
  function clear(s) { while (s.firstChild) s.removeChild(s.firstChild); }
  function grey(v, vmax) { var g = Math.round(40 + 215 * Math.max(0, Math.min(1, v / (vmax || 1)))); return "rgb(" + g + "," + g + "," + g + ")"; }
  function div(v, vmax) {
    var t = Math.max(-1, Math.min(1, v / (vmax || 1)));
    if (t >= 0) return "rgb(" + Math.round(255 - 196 * t) + "," + Math.round(255 - 140 * t) + "," + Math.round(255 - 20 * t) + ")";
    return "rgb(" + Math.round(255 - 35 * -t) + "," + Math.round(255 - 190 * -t) + "," + Math.round(255 - 190 * -t) + ")";
  }
  function blues(v, vmax) { var t = Math.max(0, Math.min(1, v / (vmax || 1))); return "rgb(" + Math.round(255 - 180 * t) + "," + Math.round(255 - 130 * t) + "," + Math.round(255 - 40 * t) + ")"; }
  function inkOn(fill) { var m = fill.match(/\d+/g); return m && (+m[0] + +m[1] + +m[2]) / 3 < 150 ? "#fff" : INK; }

  /* ---------- the main picture ---------- */
  function cells(svg, M, x0, y0, c, o) {
    o = o || {};
    for (var i = 0; i < M.length; i++) for (var j = 0; j < M[0].length; j++) {
      var v = M[i][j], fill = o.fill ? o.fill(i, j, v) : "#fff";
      if (o.blank && o.blank(i, j)) { el("rect", { x: x0 + j * c, y: y0 + i * c, width: c, height: c, fill: "#f8fafc", stroke: "#cbd2d9" }, svg); continue; }
      el("rect", { x: x0 + j * c, y: y0 + i * c, width: c, height: c, fill: fill, stroke: o.stroke ? o.stroke(i, j) : "#9aa5b1", "stroke-width": 0.8, "stroke-dasharray": o.dash && o.dash(i, j) ? "2 2" : "none" }, svg);
      var s = o.fmt ? o.fmt(v, i, j) : f(v, 0);
      var sh = o.shift && o.shift(i, j);
      if (s !== "") txt(x0 + j * c + (sh ? c * 0.3 : c / 2), y0 + i * c + (sh ? c * 0.78 : c / 2 + (o.size || 12) * 0.36), s, { "text-anchor": "middle", "font-size": o.size || 12, fill: o.ink ? o.ink(i, j, fill) : inkOn(fill), "font-weight": o.bold ? 700 : 400 }, svg);
    }
  }
  function drawTop(t) {
    clear(top);
    var X = t.X || X7, n = X.length, k = 3, p = t.p || 0, s = t.s || 1, mode = t.mode || "zeros", K = t.K || SOBEL;
    var P = pad(X, p, mode), N = P.length, o = outSize(n, k, p, s), Y = t.Y || conv(X, K, p, s, mode);
    var c = N <= 9 ? 34 : 26, co = o <= 3 ? 38 : o <= 5 ? 30 : 26;
    var x0 = 8, y0 = 34, xo = x0 + N * c + 40, yo = y0 + (N * c - o * co) / 2;
    top.setAttribute("viewBox", "0 0 " + Math.max(460, xo + o * co + 8) + " " + (y0 + N * c + 12));
    txt(x0, 22, (p ? "input padded with p = " + p + " (" + mode + "): " + N + " × " + N : "input X: " + n + " × " + n) + (s > 1 ? ", stride " + s : ""), { "font-size": 12, fill: INK, "font-weight": 700 }, top);
    var cov = t.cov ? coverage(n, k, p, s) : null, cmax = 0; if (cov) cov.forEach(function (r) { r.forEach(function (v) { cmax = Math.max(cmax, v); }); });
    cells(top, cov || P, x0, y0, c, {
      fill: function (i, j, v) { var inside = i >= p && j >= p && i < p + n && j < p + n; if (cov) return v === 0 ? "#fde2e1" : blues(v, 9); return inside ? grey(v, 3) : (mode === "zeros" ? "#fff7e6" : "#fff1d6"); },
      fmt: function (v) { return f(v, 0); }, size: c >= 26 ? 12 : 10.5,
      shift: t.pos ? function (i, j) { return i >= t.pos[0] * s && i < t.pos[0] * s + k && j >= t.pos[1] * s && j < t.pos[1] * s + k; } : null,
      ink: function (i, j, fill) { var inside = i >= p && j >= p && i < p + n && j < p + n; return !inside && !cov ? AMBER : inkOn(fill); },
    });
    el("rect", { x: x0 + p * c, y: y0 + p * c, width: n * c, height: n * c, fill: "none", stroke: RED, "stroke-width": 2 }, top);
    if (t.starts) {                                      // dots at every window start
      for (var a = 0; a < o; a++) for (var b = 0; b < o; b++) el("circle", { cx: x0 + b * s * c + 6, cy: y0 + a * s * c + 6, r: 3.6, fill: PURPLE, stroke: "#fff", "stroke-width": 1 }, top);
    }
    if (t.pos) {
      var w = t.pos;
      el("rect", { x: x0 + w[1] * s * c, y: y0 + w[0] * s * c, width: k * c, height: k * c, fill: "none", stroke: AMBER, "stroke-width": 3.2, rx: 2 }, top);
      for (var u = 0; u < 3; u++) for (var v = 0; v < 3; v++) txt(x0 + (w[1] * s + v) * c + c - 2, y0 + (w[0] * s + u) * c + 10, "×" + f(K[u][v], 0), { "text-anchor": "end", "font-size": 9, fill: "#b45309", "font-weight": 700, class: "pd-lab" }, top);
    }
    if (t.dropped) {                                    // rows/columns no window reaches
      var d = unused(n, k, p, s);
      if (d) { el("rect", { x: x0 + (N - d) * c, y: y0, width: d * c, height: N * c, fill: RED, opacity: 0.12 }, top); el("rect", { x: x0, y: y0 + (N - d) * c, width: N * c, height: d * c, fill: RED, opacity: 0.12 }, top); }
    }
    txt(xo - 22, y0 + N * c / 2 + 6, "→", { "text-anchor": "middle", "font-size": 18, fill: INK }, top);
    txt(xo, yo - 10, (t.outLabel || "output") + " " + o + " × " + o, { "font-size": 12, fill: INK, "font-weight": 700 }, top);
    var vmax = 0; Y.forEach(function (r) { r.forEach(function (v) { vmax = Math.max(vmax, Math.abs(v)); }); });
    cells(top, Y, xo, yo, co, { fill: function (i, j, v) { return div(v, vmax || 1); }, fmt: function (v) { return f(v, 0); }, size: co >= 30 ? 12.5 : 11, bold: true,
      stroke: function (i, j) { return t.pos && t.pos[0] === i && t.pos[1] === j ? AMBER : "#9aa5b1"; } });
    if (t.pos) el("rect", { x: xo + t.pos[1] * co, y: yo + t.pos[0] * co, width: co, height: co, fill: "none", stroke: AMBER, "stroke-width": 3 }, top);
  }

  /* ---------- the second picture ---------- */
  function axes(x0, x1, y0, y1, xl, yl, xt, yt, logy) {
    var A = { l: 54, r: 444, t: 14, b: 172 };
    var ly = function (v) { return logy ? Math.log10(v) : v; };
    A.X = function (v) { return A.l + (v - x0) / (x1 - x0) * (A.r - A.l); };
    A.Y = function (v) { return A.b - (ly(v) - ly(y0)) / (ly(y1) - ly(y0)) * (A.b - A.t); };
    el("line", { x1: A.l, x2: A.r, y1: A.b, y2: A.b, stroke: MUTED }, bot); el("line", { x1: A.l, x2: A.l, y1: A.t, y2: A.b, stroke: MUTED }, bot);
    xt.forEach(function (v) { el("line", { x1: A.X(v), x2: A.X(v), y1: A.b, y2: A.b + 4, stroke: MUTED }, bot); txt(A.X(v), A.b + 16, String(v), { "text-anchor": "middle", "font-size": 10.5, fill: MUTED }, bot); });
    yt.forEach(function (v) { el("line", { x1: A.l, x2: A.r, y1: A.Y(v), y2: A.Y(v), stroke: "#eef0f2" }, bot); txt(A.l - 7, A.Y(v) + 4, logy ? (v >= 1 ? String(v) : "1e" + Math.round(Math.log10(v))) : String(v), { "text-anchor": "end", "font-size": 10.5, fill: MUTED }, bot); });
    txt((A.l + A.r) / 2, 204, xl, { "text-anchor": "middle", "font-size": 11.5, fill: INK }, bot);
    var yy = txt(14, (A.t + A.b) / 2, yl, { "text-anchor": "middle", "font-size": 11.5, fill: INK }, bot); yy.setAttribute("transform", "rotate(-90 14 " + (A.t + A.b) / 2 + ")");
    return A;
  }
  function drawBot(b) {
    clear(bot);
    if (!b) { bot.style.display = "none"; return; }
    bot.style.display = "";
    bot.setAttribute("viewBox", "0 0 460 210");
    if (b.type === "shrink") {
      txt(10, 16, "size after L layers of 3 × 3 without padding: n − 2L", { "font-size": 11.5, fill: INK, "font-weight": 700 }, bot);
      [28, 224].forEach(function (n0, q) {
        var y = 40 + q * 80;
        txt(10, y, n0 + " × " + n0 + " input", { "font-size": 11, fill: MUTED }, bot);
        for (var L = 0; L <= 10; L++) {
          var n = n0 - 2 * L, w = 34 * n / n0, x = 14 + L * 40;
          el("rect", { x: x + (34 - w) / 2, y: y + 8 + (34 - w) / 2, width: Math.max(1, w), height: Math.max(1, w), fill: "#bfdbfe", stroke: BLUE }, bot);
          txt(x + 17, y + 58, String(n), { "text-anchor": "middle", "font-size": 10, fill: INK }, bot);
        }
      });
      txt(10, 200, "after 10 layers: 28 → 8 (92% of the pixels gone), 224 → 204", { "font-size": 11, fill: INK }, bot);
    } else if (b.type === "modes") {
      var w = 100, c = w / 7;
      MODES.forEach(function (m, q) {
        var x = 10 + q * 112, Y = Y_MODE[m];
        txt(x, 16, m, { "font-size": 11.5, fill: INK, "font-weight": 700 }, bot);
        for (var i = 0; i < 7; i++) for (var j = 0; j < 7; j++) {
          var fl = div(Y[i][j], 12); el("rect", { x: x + j * c, y: 24 + i * c, width: c, height: c, fill: fl, stroke: "#e4e7eb", "stroke-width": 0.5 }, bot);
          txt(x + j * c + c / 2, 24 + i * c + c / 2 + 3.5, f(Y[i][j], 0), { "text-anchor": "middle", "font-size": 8.5, fill: inkOn(fl) }, bot);
        }
        var art = 0; for (i = 0; i < 7; i++) for (j = 0; j < 7; j++) if ((i === 0 || j === 0 || i === 6 || j === 6) && Math.abs(Y[i][j] - Y_MODE.reflect[i][j]) > 0) art++;
        txt(x, 142, m === "zeros" ? "fake edge on the left" : m === "reflect" ? "mirror: left border 0" : m === "replicate" ? "copies the edge pixel" : "wraps the right side", { "font-size": 10, fill: MUTED }, bot);
      });
      txt(10, 168, "Sobel on the 7 × 7 picture with p = 1; only the border cells differ between modes.", { "font-size": 11, fill: INK }, bot);
      bot.setAttribute("viewBox", "0 0 460 180");
    } else if (b.type === "subsample") {
      var c2 = 16;
      txt(10, 16, "stride 2 = stride-1 output, every second row and column", { "font-size": 11.5, fill: INK, "font-weight": 700 }, bot);
      for (var i2 = 0; i2 < 7; i2++) for (var j2 = 0; j2 < 7; j2++) {
        var pick = i2 % 2 === 0 && j2 % 2 === 0, fl2 = pick ? div(Y_SAME[i2][j2], 12) : "#f8fafc";
        el("rect", { x: 14 + j2 * c2 * 1.6, y: 28 + i2 * c2 * 1.6, width: c2 * 1.6, height: c2 * 1.6, fill: fl2, stroke: pick ? AMBER : "#cbd2d9", "stroke-width": pick ? 2 : 0.6 }, bot);
        txt(14 + (j2 + 0.5) * c2 * 1.6, 28 + (i2 + 0.5) * c2 * 1.6 + 4, f(Y_SAME[i2][j2], 0), { "text-anchor": "middle", "font-size": 10, fill: pick ? inkOn(fl2) : "#9aa5b1" }, bot);
      }
      txt(210, 110, "→", { "font-size": 20, fill: INK }, bot);
      for (i2 = 0; i2 < 4; i2++) for (j2 = 0; j2 < 4; j2++) { var fl3 = div(Y_S2[i2][j2], 12); el("rect", { x: 250 + j2 * 30, y: 46 + i2 * 30, width: 30, height: 30, fill: fl3, stroke: AMBER, "stroke-width": 1.5 }, bot); txt(265 + j2 * 30, 66 + i2 * 30, f(Y_S2[i2][j2], 0), { "text-anchor": "middle", "font-size": 12, fill: inkOn(fl3), "font-weight": 700 }, bot); }
      txt(250, 186, "4 × 4: 144 instead of 441 multiplications", { "font-size": 11, fill: INK }, bot);
      bot.setAttribute("viewBox", "0 0 460 200");
    } else if (b.type === "curves") {
      A = axes(0, TL, 1e-12, 1e2, "gradient-descent step", "loss (log scale)", [0, 100, 200, 300, 400], [1e-12, 1e-8, 1e-4, 1, 100], true);
      var cols = { 1: BLUE, 2: AMBER, 3: GREEN };
      [1, 2, 3].forEach(function (s) {
        var H = LEARN[s].hist, d = H.map(function (q, t) { return (t ? "L" : "M") + A.X(q.t).toFixed(1) + "," + A.Y(Math.max(1e-12, Math.min(100, q.L))).toFixed(1); }).join(" ");
        el("path", { d: d, fill: "none", stroke: cols[s], "stroke-width": b.s === s ? 3 : 1.6, opacity: b.s === s ? 1 : 0.55 }, bot);
        var last = H[H.length - 1], lx = A.r - 4, ly = A.Y(Math.max(1e-12, Math.min(100, last.L))) - 5;
        if (s === 3) { var q3 = H.filter(function (q) { return q.L < 1e-8; })[0]; lx = A.X(q3.t) - 8; ly = A.Y(1e-8) + 4; }
        txt(lx, ly, "s = " + s, { "text-anchor": "end", "font-size": 11, fill: cols[s], "font-weight": 700, class: "pd-lab" }, bot);
      });
    } else if (b.type === "stem") {
      txt(10, 16, "a 224 × 224 picture through a ResNet-style stem", { "font-size": 11.5, fill: INK, "font-weight": 700 }, bot);
      var x = 14;
      [{ n: 224 }].concat(STEM_ROWS.map(function (r) { return { n: r.nout }; })).forEach(function (r, q) {
        var w = 70 * Math.sqrt(r.n / 224);
        el("rect", { x: x, y: 100 - w / 2, width: w, height: w, fill: q ? "#bfdbfe" : "#e4e7eb", stroke: q ? BLUE : MUTED }, bot);
        txt(x + w / 2, 152, String(r.n), { "text-anchor": "middle", "font-size": 11, fill: INK, "font-weight": 700 }, bot);
        if (q) txt(x + w / 2, 168, q === 2 ? "pool" : "conv", { "text-anchor": "middle", "font-size": 9.5, fill: MUTED }, bot);
        x += w + 18;
      });
      txt(10, 196, "each stride 2 halves the side and quarters the positions", { "font-size": 11, fill: MUTED }, bot);
    }
    var A;
  }

  /* ---------- the steps ---------- */
  var modeSel = "reflect", exP = 1, exS = 2, learnS = 3;
  function prodLines(P, K, r0, c0, label) {
    var parts = [], sum = 0;
    for (var a = 0; a < 3; a++) for (var b = 0; b < 3; b++) { parts.push(f(P[r0 + a][c0 + b], 0) + " \\cdot " + texNum(K[a][b])); sum += P[r0 + a][c0 + b] * K[a][b]; }
    return { lines: [label + " = " + parts.slice(0, 3).join(" + "), "\\quad + " + parts.slice(3, 6).join(" + "), "\\quad + " + parts.slice(6).join(" + ") + " = " + f(sum, 4)], s: sum };
  }
  function getSteps() {
    var st = [];
    // ---------------- 1 · the size shrinks ----------------
    st.push({ phase: "a", title: "Without padding the picture shrinks",
      text: "A 7 × 7 picture (0 black … 3 white): bright on the left, dark on the right, with a diagonal boundary, the bigger sister of the 5 × 5 picture of E5.1. The 3 × 3 Sobel kernel fits at $7 - 3 + 1 = 5$ positions per row, so the output is 5 × 5: one ring of pixels is lost. Every 3 × 3 layer loses another ring, $n - 2L$ after $L$ layers. A 28 × 28 digit is 8 × 8 after ten such layers, and 92 % of its positions are gone. Deep networks need a way to keep the size.",
      tex: ["n_{\\text{out}} = n - k + 1 = 7 - 3 + 1 = 5", "\\text{after } L \\text{ layers: } n - 2L, \\quad 28 - 2 \\cdot 10 = 8"],
      show: { top: { p: 0, s: 1 }, bot: { type: "shrink" }, legend: [[BLUE, "output: blue +, red −"]] } });
    var C0 = coverage(7, 3, 0, 1);
    st.push({ phase: "a", title: "The border is used less",
      text: "Count how many windows use each pixel (blue = more). The centre pixel lies in all $3 \\times 3 = 9$ windows around it; a corner pixel lies in only one, an edge pixel in three. The border of the picture has little influence on the output, even if the important object sits there. Without padding, information near the border is under-weighted, and the more layers, the wider this weak margin becomes.",
      tex: ["\\begin{aligned} \\text{uses}(i, j) &= \\#\\{\\text{windows containing it}\\} \\\\ &= " + C0[0][0] + " \\ (\\text{corner}), \\ " + C0[0][3] + " \\ (\\text{edge}), \\ " + C0[3][3] + " \\ (\\text{centre}) \\end{aligned}"],
      show: { top: { p: 0, s: 1, cov: true, outLabel: "output" }, legend: [[BLUE, "left: windows per pixel"]] } });
    // ---------------- 2 · padding ----------------
    var P1 = pad(X7, 1, "zeros"), pl = prodLines(P1, SOBEL, 0, 0, "Y_{0,0}");
    st.push({ phase: "b", title: "Zero padding keeps the size",
      text: "<b>Padding</b> adds $p$ rows and columns on every side before sliding; the usual choice is zeros (amber). With $p = 1$ the 7 × 7 picture becomes 9 × 9, the kernel fits at $9 - 3 + 1 = 7$ positions, and the output is 7 × 7 again: \"same\" padding. The first window now covers the padded corner: its top row and left column are zeros. The first output is computed exactly as before, with the zeros in the sum: $Y_{0,0} = -9$.",
      tex: ["n_{\\text{out}} = n + 2p - k + 1 = 7 + 2 - 3 + 1 = 7"].concat(pl.lines),
      show: { top: { p: 1, s: 1, pos: [0, 0] }, legend: [[AMBER, "padded zeros, window"]] } });
    st.push({ phase: "b", title: "How much padding keeps the size?",
      text: "With stride 1 the output side is $n + 2p - k + 1$. It equals $n$ when $2p = k - 1$, so $p = (k - 1)/2$: one ring for a 3 × 3 kernel, two for 5 × 5, three for 7 × 7. For an <b>even</b> kernel $k - 1$ is odd and cannot be split equally: one side must get one ring more, and the output is shifted by half a pixel. That is one reason almost every CNN uses odd kernels, which have a centre pixel. With padding every original pixel is the centre of one window, and the corner is used by four windows instead of one.",
      tex: ["n + 2p - k + 1 = n \\iff p = \\frac{k - 1}{2}", "k = 3, 5, 7: \\quad p = 1, 2, 3"],
      html: tbl(["k", "p", "corner uses", "centre uses"], [1, 3, 5, 7].map(function (k) { var p = (k - 1) / 2, C = coverage(7, k, p, 1); return [k + " × " + k, p, C[p][p], C[p + 3][p + 3]]; })),
      show: { top: { p: 1, s: 1, cov: true }, legend: [[BLUE, "windows per cell (p = 1)"]] } });
    st.push({ phase: "b", title: "Zeros create a fake edge",
      text: "Look at the left column of the 7 × 7 output: $-9, -12, -12, -12, -10, -5, -1$. The picture has no edge there, it is uniformly bright; but the padded zeros next to the bright pixels look exactly like a dark-to-bright edge, and the Sobel kernel reports it. Zero padding is cheap and standard, but it tells the network that the world is black outside the picture. Networks learn to live with this (they even use it to know where the border is), yet for image filtering it is an artefact.",
      tex: ["Y_{1,0} = (0 + 2 \\cdot 0 + 0) - (3 + 2 \\cdot 3 + 3) = -12"],
      show: { top: { p: 1, s: 1, pos: [1, 0] }, legend: [[RED, "red: the fake edge"]] } });
    var Pm = pad(X7, 1, modeSel), plm = prodLines(Pm, SOBEL, 0, 0, "Y_{0,0}");
    var modeTxt = {
      zeros: "Zeros: the border cells are 0, so the left column shows the fake edge (−9, −12, …).",
      reflect: "Reflect mirrors the picture without repeating the border pixel: the padded column left of column 0 is a copy of column 1. A uniform bright border then looks uniform, and the fake edge disappears: the left column of the output is all 0.",
      replicate: "Replicate copies the nearest border pixel outwards. The left border is uniform again (0), but at the bottom left the picture changes along the border, and the copies produce small values (2, 5, 5).",
      circular: "Circular wraps around: the column left of column 0 is column 6 (dark), the column right of column 6 is column 0 (bright). Now the right border shows a fake edge of −12. Circular padding suits data that really is periodic, such as angles or a panorama.",
    }[modeSel];
    st.push({ phase: "b", title: "Other padding modes",
      text: "Zeros are not the only choice. Choose a mode: " + modeTxt + " In PyTorch the mode is an argument of the layer, <code>nn.Conv2d(..., padding=1, padding_mode=\"reflect\")</code>.",
      tex: plm.lines,
      html: '<div class="pd-btns"><span>padding mode:</span>' + MODES.map(function (m) { return '<button type="button" data-m="' + m + '"' + (m === modeSel ? ' class="on"' : "") + ">" + m + "</button>"; }).join("") + "</div>",
      show: { top: { p: 1, s: 1, mode: modeSel, pos: [0, 0] }, bot: { type: "modes" }, legend: [[AMBER, "padded cells (copied values)"]] } });
    // ---------------- 3 · stride ----------------
    var ps2 = prodLines(P1, SOBEL, 2, 4, "Y_{1,2}");
    st.push({ phase: "c", title: "Stride: jump more than one pixel",
      text: "With <b>stride</b> $s$ the window moves $s$ pixels at a time. With $p = 1$ and $s = 2$ the windows start at padded rows and columns 0, 2, 4, 6 (purple dots): 4 × 4 = 16 outputs instead of 49. Output $(i, j)$ uses the window that starts at $(s i, s j)$ of the padded grid; output $(1, 2)$ starts at row 2, column 4, the window on the boundary: 10.",
      tex: ["Y_{i,j} = \\sum_{a,b} X^{\\text{pad}}_{s i + a,\\, s j + b}\\, K_{a,b}"].concat(ps2.lines),
      show: { top: { p: 1, s: 2, pos: [1, 2], starts: true }, legend: [[PURPLE, "window starts"], [AMBER, "output (1, 2)"]] } });
    st.push({ phase: "c", title: "The output-size formula",
      text: "Count the window starts. The padded row has $n + 2p$ cells; a window starting at $t$ ends at $t + k - 1$, so it fits if $t \\le n + 2p - k$. The starts are $0, s, 2s, \\dots$: there are $\\lfloor (n + 2p - k)/s \\rfloor + 1$ of them. For $n = 7$, $p = 1$, $k = 3$, $s = 2$: $\\lfloor 6/2 \\rfloor + 1 = 4$. The same formula covers every case: $s = 1$ gives $n + 2p - k + 1$, and $p = 0$, $s = 1$ the $n - k + 1$ of E5.1. Height and width use it separately.",
      tex: ["t = 0, s, 2s, \\dots \\le n + 2p - k", "n_{\\text{out}} = \\left\\lfloor \\frac{n + 2p - k}{s} \\right\\rfloor + 1 = \\left\\lfloor \\frac{7 + 2 - 3}{2} \\right\\rfloor + 1 = 4"],
      html: tbl(["n", "k", "p", "s", "n + 2p − k", "n_out"], [[7, 3, 0, 1], [7, 3, 1, 1], [7, 3, 1, 2], [7, 3, 0, 2], [7, 3, 0, 3], [224, 7, 3, 2], [56, 3, 1, 2]].map(function (r) { return [r[0], r[1], r[2], r[3], r[0] + 2 * r[2] - r[1], outSize(r[0], r[1], r[2], r[3])]; })),
      show: { top: { p: 1, s: 2, starts: true, cov: true }, legend: [[PURPLE, "window starts"], [BLUE, "windows per cell"]] } });
    st.push({ phase: "c", title: "Stride = compute everything, keep every s-th",
      text: "Compare the stride-2 output with the stride-1 output of step 3: it is exactly every second row and column of it, $Y^{(2)}_{i,j} = Y^{(1)}_{2i, 2j}$. So a strided convolution is a convolution followed by subsampling, but without computing the outputs that would be thrown away: $16 \\times 9 = 144$ multiplications instead of $49 \\times 9 = 441$, about $s^2 = 4$ times fewer. That makes stride the cheapest way to shrink a feature map; a stride-2 convolution is a learned alternative to pooling (E5.4).",
      tex: ["Y^{(s)}_{i,j} = Y^{(1)}_{s i,\\, s j}", "16 \\cdot 9 = 144 \\quad \\text{vs} \\quad 49 \\cdot 9 = 441"],
      show: { top: { p: 1, s: 2, starts: true }, bot: { type: "subsample" }, legend: [[AMBER, "below: the kept outputs"]] } });
    var C3 = coverage(7, 3, 0, 3);
    st.push({ phase: "c", title: "When the stride does not fit",
      text: "Now $p = 0$, $s = 3$: $(7 - 3)/3$ is not a whole number. The starts are 0 and 3; the next, 6, would need columns 6–8, but the picture ends at 6. So the output is 2 × 2, and the last row and column (shaded red, 0 windows) are <b>never used</b>: the boundary pixel in the bottom-left corner has no influence on the output at all. The number of dropped rows is the remainder $(n + 2p - k) \\bmod s = 1$. Libraries drop them silently; to avoid it, choose sizes for which $n + 2p - k$ is a multiple of $s$, which is why input sizes like 32 or 224 that halve cleanly are popular.",
      tex: ["n_{\\text{out}} = \\left\\lfloor \\frac{7 - 3}{3} \\right\\rfloor + 1 = 2, \\qquad (7 - 3) \\bmod 3 = 1 \\ \\text{row unused}"],
      html: tbl(["row " + 6 + " uses", "row 0 uses", "centre uses"], [[C3[6].reduce(function (a, b) { return a + b; }, 0), C3[0].reduce(function (a, b) { return a + b; }, 0), C3[3][3]]]),
      show: { top: { p: 0, s: 3, cov: true, dropped: true }, legend: [[RED, "never used"], [BLUE, "windows per pixel"]] } });
    var Yex = conv(X7, SOBEL, exP, exS), oex = outSize(7, 3, exP, exS), dex = unused(7, 3, exP, exS);
    st.push({ phase: "c", title: "Explore p and s",
      text: "Choose the padding and the stride and check the formula. Every combination of the 7 × 7 picture and the 3 × 3 kernel: now $p = " + exP + "$, $s = " + exS + "$, output " + oex + " × " + oex + ", " + (dex ? "<b>" + dex + " row" + (dex > 1 ? "s" : "") + " and column" + (dex > 1 ? "s" : "") + " never used</b>" : "every padded row used") + ", " + mults(7, 3, exP, exS) + " multiplications. Large padding with a large stride mostly samples zeros; $p = 2$, $s = 1$ even makes the output larger than the input (9 × 9).",
      tex: ["n_{\\text{out}} = \\left\\lfloor \\frac{7 + 2 \\cdot " + exP + " - 3}{" + exS + "} \\right\\rfloor + 1 = " + oex],
      html: '<div class="pd-btns"><span>p:</span>' + [0, 1, 2].map(function (v) { return '<button type="button" data-p="' + v + '"' + (v === exP ? ' class="on"' : "") + ">" + v + "</button>"; }).join("") + '<span>s:</span>' + [1, 2, 3].map(function (v) { return '<button type="button" data-s="' + v + '"' + (v === exS ? ' class="on"' : "") + ">" + v + "</button>"; }).join("") + "</div>" +
        tbl(["", "s = 1", "s = 2", "s = 3"], [0, 1, 2].map(function (p) { return ["p = " + p].concat([1, 2, 3].map(function (s) { var o = outSize(7, 3, p, s), d = unused(7, 3, p, s); return o + " × " + o + (d ? " (" + d + " lost)" : ""); })); })),
      show: { top: { p: exP, s: exS, Y: Yex, starts: true, cov: true, dropped: true }, legend: [[PURPLE, "window starts"], [RED, "never used"]] } });
    // ---------------- 4 · shapes through a network ----------------
    st.push({ phase: "d", title: "Shapes and cost through a real network",
      text: "Real networks combine \"same\" padding (keep the size, add depth) with stride 2 (halve the size). The table follows a 224 × 224 colour picture through the stem of a ResNet: a 7 × 7 convolution with stride 2 and padding 3, a 3 × 3 max-pool with stride 2 (pooling uses the same size formula, E5.4), then 3 × 3 convolutions. Each stride 2 halves the side and divides the number of positions by 4, so later layers can afford more channels for about the same cost. The first convolution alone needs " + big(STEM_ROWS[0].macs) + " multiply–adds; E5.3 explains the channel factor $C_{\\text{in}} C_{\\text{out}}$.",
      tex: ["\\left\\lfloor \\frac{224 + 2 \\cdot 3 - 7}{2} \\right\\rfloor + 1 = 112, \\quad \\left\\lfloor \\frac{112 + 2 - 3}{2} \\right\\rfloor + 1 = 56", "\\text{MACs} = n_{\\text{out}}^2\\, k^2\\, C_{\\text{in}} C_{\\text{out}} = 112^2 \\cdot 49 \\cdot 3 \\cdot 64"],
      html: tbl(["layer", "in", "out", "channels", "multiply–adds"], STEM_ROWS.map(function (r) { return [r.name, r.nin, r.nout + (r.lost ? " (" + r.lost + " lost)" : ""), r.cin + "→" + r.cout, r.macs ? big(r.macs) : "–"]; })),
      show: { top: { p: 1, s: 2, starts: true }, bot: { type: "stem" }, legend: [] } });
    // ---------------- 5 · learning through a stride ----------------
    var L1 = LEARN[1], L2 = LEARN[2], L3 = LEARN[3], g2 = lossGrad([[0, 0, 0], [0, 0, 0], [0, 0, 0]], 2);
    st.push({ phase: "e", title: "Learning a kernel through a stride",
      text: "Training sees padding and stride too. Take the 7 × 7 random picture of E5.1 (values 0–3), make targets with the Sobel kernel and strides 1, 2 and 3 (no padding), and learn the kernel from zero by gradient descent, as in E5.1. The gradient is the same sum as before, but only over the windows the stride visits: $X_{s i + a,\\, s j + b}$. With stride 2 there are 9 outputs; at $\\mathbf K = \\mathbf 0$ the gradient is below. (With padding, the padded zeros simply add nothing to the gradient: border pixels get fewer, weaker updates.)",
      tex: ["\\frac{\\partial L}{\\partial K_{a,b}} = \\frac{1}{m} \\sum_{i,j} E_{i,j}\\, X_{s i + a,\\, s j + b}", "s = 2: \\ \\nabla L(\\mathbf 0) = " + texM(g2.G, function (v) { return f(v, 3); })],
      html: tbl(["s", "equations m", "weights", "λ<sub>max</sub>", "λ<sub>min</sub>"], [1, 2, 3].map(function (s) { var e = LEARN[s].eig; return [s, LEARN[s].eq, 9, f(e[8], 3), f(e[0], 6)]; })),
      show: { top: { X: XL, p: 0, s: 2, K: SOBEL, outLabel: "target", starts: true }, legend: [[PURPLE, "stride-2 window starts"]] } });
    var H = LEARN[learnS].hist, last = H[H.length - 1];
    var learnTxt = {
      1: "Stride 1: 25 equations for 9 weights, well conditioned ($\\lambda_{\\min} = " + f(L1.eig[0], 3) + "$). After " + TL + " steps the loss is $" + fe(last.L, true) + "$ and the kernel is the Sobel kernel, as in E5.1.",
      2: "Stride 2: 9 equations for 9 weights. The solution is still unique, but barely: $\\lambda_{\\min} = " + f(L2.eig[0], 6) + "$, so one direction of the kernel is learned about " + Math.round(L1.eig[0] / L2.eig[0]).toLocaleString("en-US") + " times more slowly than with stride 1. After " + TL + " steps the loss is $" + fe(last.L, true) + "$, but the kernel is still visibly wrong.",
      3: "Stride 3: only 4 equations for 9 weights. Infinitely many kernels reproduce the 4 targets exactly; gradient descent from zero finds the one with the smallest weights. The loss reaches $" + fe(last.L, true) + "$, yet the learned kernel is <b>not</b> the Sobel kernel. Zero training loss does not mean the right answer: there was not enough data.",
    }[learnS];
    st.push({ phase: "e", title: "Fewer outputs, less to learn from",
      text: "Choose the stride. " + learnTxt + " A real network has the same issue on a larger scale: a strided layer produces fewer outputs per picture, so each picture constrains its kernels less; networks make up for it with many pictures and many channels. Learning rate $\\eta = " + LR + "$, below $2/\\lambda_{\\max}$ for all three strides.",
      tex: ["s = " + learnS + ": \\ \\mathbf K_{" + TL + "} = " + texM(last.K, function (v) { return f(v, 3); })],
      html: '<div class="pd-btns"><span>stride:</span>' + [1, 2, 3].map(function (v) { return '<button type="button" data-ls="' + v + '"' + (v === learnS ? ' class="on"' : "") + ">" + v + "</button>"; }).join("") + "</div>" +
        tbl(["s", "loss", "K₀₀", "K₁₀", "K₁₂", "max error"], [1, 2, 3].map(function (s) { var q = LEARN[s].hist[TL]; var mx = 0; for (var a = 0; a < 3; a++) for (var b = 0; b < 3; b++) mx = Math.max(mx, Math.abs(q.K[a][b] - SOBEL[a][b])); return [s, fe(q.L).replace(/(\d)\.\de/, "$1e"), f(q.K[0][0], 3), f(q.K[1][0], 3), f(q.K[1][2], 3), f(mx, 3)]; })),
      show: { top: { X: XL, p: 0, s: learnS, K: last.K.map(function (r) { return r.map(function (v) { return Math.round(v * 1000) / 1000; }); }), Y: conv(XL, last.K, 0, learnS).map(function (r) { return r.map(function (v) { return Math.round(v * 10) / 10; }); }), outLabel: "learned output", starts: true }, bot: { type: "curves", s: learnS }, legend: [[BLUE, "s = 1"], [AMBER, "s = 2"], [GREEN, "s = 3"]] } });
    st.push({ phase: "e", title: "In PyTorch",
      text: "Padding, stride and the padding mode are arguments of the layer; the output size follows the formula of step 9 separately for height and width. A layer with <code>padding=\"same\"</code> computes the padding itself (stride 1 only). The interactive's outputs were checked against <code>torch.nn.functional.conv2d</code> with every padding mode and stride used here, and the training runs against a PyTorch SGD loop.",
      html: '<pre class="pd-code">import torch, torch.nn as nn\n\nx = torch.randn(1, 3, 224, 224)               # batch, channels, height, width\nstem = nn.Conv2d(3, 64, kernel_size=7, stride=2, padding=3)\nprint(stem(x).shape)                          # (1, 64, 112, 112)\n\nsame = nn.Conv2d(64, 64, 3, padding=1)        # keeps 112 x 112\nmirror = nn.Conv2d(64, 64, 3, padding=1, padding_mode="reflect")\ndown = nn.Conv2d(64, 128, 3, stride=2, padding=1)   # 112 -> 56</pre>',
      tex: ["n_{\\text{out}} = \\left\\lfloor \\frac{n + 2p - k}{s} \\right\\rfloor + 1"],
      show: { top: { p: 1, s: 2, starts: true }, bot: { type: "stem" }, legend: [] } });
    return st;
  }

  var show = {};
  function draw() {
    drawTop(show.top || {});
    drawBot(show.bot);
    app.querySelector("#pd-legend").innerHTML = (show.legend || []).map(function (q) { return '<span><i style="background:' + q[0] + '"></i>' + q[1] + "</span>"; }).join("");
  }
  card.addEventListener("click", function (ev) {
    var b;
    if ((b = ev.target.closest("[data-m]"))) { modeSel = b.getAttribute("data-m"); stepper.refresh(); return; }
    if ((b = ev.target.closest("[data-p]"))) { exP = +b.getAttribute("data-p"); stepper.refresh(); return; }
    if ((b = ev.target.closest("[data-s]"))) { exS = +b.getAttribute("data-s"); stepper.refresh(); return; }
    if ((b = ev.target.closest("[data-ls]"))) { learnS = +b.getAttribute("data-ls"); stepper.refresh(); }
  });
  var stepper = Stepper({
    bar: app.querySelector("#pd-bar"), card: card,
    phases: [{ key: "a", label: "1 · The size shrinks" }, { key: "b", label: "2 · Padding" }, { key: "c", label: "3 · Stride" }, { key: "d", label: "4 · Shapes in a network" }, { key: "e", label: "5 · Learning" }],
    getSteps: getSteps,
    onStep: function (i, s) { show = s.show || {}; draw(); },
    playMs: 7000,
  });

  /* ---------- "Try it yourself" ---------- */
  var play = app.querySelector("#pd-play"), outsvg = app.querySelector("#pd-out");
  var TRY = { n: 7, k: 3, p: 1, s: 2, mode: "zeros", ker: "sobel", pos: -1, timer: null };
  function tryPicture(n) { if (n === 7) return X7; var r = LCG(100 + n), X = []; for (var i = 0; i < n; i++) { var row = []; for (var j = 0; j < n; j++) row.push(Math.floor(r() * 4)); X.push(row); } return X; }
  function tryKernel(k) { if (TRY.ker === "sobel" && k === 3) return SOBEL; var K = []; for (var a = 0; a < k; a++) { K.push([]); for (var b = 0; b < k; b++) K[a].push(1 / (k * k)); } return K; }
  function solveTry() {
    var n = TRY.n, k = TRY.k, p = TRY.p, s = TRY.s, N = n + 2 * p, stat = app.querySelector("#pd-stat");
    ["n", "k", "p", "s"].forEach(function (q) { app.querySelector("#pd-v" + q).textContent = TRY[q]; });
    clear(play); clear(outsvg);
    if (k > N) { stat.innerHTML = "The kernel (" + k + ") is larger than the padded input (" + N + "): no window fits. Increase n or p, or decrease k."; return; }
    var o = outSize(n, k, p, s), d = unused(n, k, p, s), C = coverage(n, k, p, s), X = tryPicture(n), P = pad(X, p, TRY.mode), c = 340 / N;
    play.setAttribute("viewBox", "0 0 " + (N * c + 20) + " " + (N * c + 20));
    for (var i = 0; i < N; i++) for (var j = 0; j < N; j++) {
      var inside = i >= p && j >= p && i < p + n && j < p + n, v = C[i][j];
      el("rect", { x: 10 + j * c, y: 10 + i * c, width: c, height: c, fill: v === 0 ? "#fde2e1" : blues(v, k * k), stroke: inside ? "#9aa5b1" : "#e4c49a", "stroke-width": 0.6 }, play);
      if (c >= 15) txt(10 + j * c + c / 2, 10 + i * c + c / 2 + 4, String(v), { "text-anchor": "middle", "font-size": Math.min(12, c * 0.5), fill: inkOn(blues(v, k * k)) }, play);
    }
    el("rect", { x: 10 + p * c, y: 10 + p * c, width: n * c, height: n * c, fill: "none", stroke: RED, "stroke-width": 2 }, play);
    for (var a = 0; a < o; a++) for (var b = 0; b < o; b++) el("circle", { cx: 10 + b * s * c + Math.max(3, c * 0.2), cy: 10 + a * s * c + Math.max(3, c * 0.2), r: Math.max(2, Math.min(3.6, c / 7)), fill: PURPLE, stroke: "#fff", "stroke-width": 0.8 }, play);
    if (TRY.pos >= 0 && TRY.pos < o * o) { var pi = Math.floor(TRY.pos / o), pj = TRY.pos % o; el("rect", { x: 10 + pj * s * c, y: 10 + pi * s * c, width: k * c, height: k * c, fill: AMBER, opacity: 0.18, stroke: AMBER, "stroke-width": 3 }, play); }
    var Y = conv(X, tryKernel(k), p, s, TRY.mode), co = Math.min(60, 280 / o), vmax = 0;
    Y.forEach(function (r) { r.forEach(function (v) { vmax = Math.max(vmax, Math.abs(v)); }); });
    outsvg.setAttribute("viewBox", "0 0 " + (o * co + 20) + " " + (o * co + 20));
    for (i = 0; i < o; i++) for (j = 0; j < o; j++) {
      var fl = TRY.ker === "sobel" && k === 3 ? div(Y[i][j], vmax || 1) : grey(Y[i][j], 3), cur = TRY.pos === i * o + j;
      el("rect", { x: 10 + j * co, y: 10 + i * co, width: co, height: co, fill: fl, stroke: cur ? AMBER : "#9aa5b1", "stroke-width": cur ? 3 : 0.6 }, outsvg);
      if (co >= 20) txt(10 + j * co + co / 2, 10 + i * co + co / 2 + 4, f(Y[i][j], co >= 34 ? 2 : 1), { "text-anchor": "middle", "font-size": Math.min(12, co * 0.33), fill: inkOn(fl) }, outsvg);
    }
    stat.innerHTML = "n<sub>out</sub> = ⌊(" + n + " + 2·" + p + " − " + k + ") / " + s + "⌋ + 1 = ⌊" + (n + 2 * p - k) + " / " + s + "⌋ + 1 = <b>" + o + "</b>: output " + o + " × " + o + ", " + big(o * o * k * k) + " multiplications. " +
      (d ? "<b>" + d + " row" + (d > 1 ? "s" : "") + " and column" + (d > 1 ? "s" : "") + " (red cells) never used</b> because " + (n + 2 * p - k) + " is not a multiple of " + s + ". " : "Every padded row is reached. ") +
      (s === 1 && 2 * p === k - 1 ? "\"Same\" padding: the size is kept. " : "") + (k % 2 === 0 ? "Even kernel: no centre pixel, so the output cannot be centred on the input. " : "") +
      "Corner of the input used by " + C[p][p] + " window" + (C[p][p] === 1 ? "" : "s") + ", centre by " + C[p + Math.floor(n / 2)][p + Math.floor(n / 2)] + ". " + (n === 7 ? "Input: the picture of the steps." : "Input: random values 0–3 (n ≠ 7).");
  }
  ["n", "k", "p", "s"].forEach(function (q) { app.querySelector("#pd-" + q).addEventListener("input", function () { TRY[q] = +this.value; TRY.pos = -1; solveTry(); }); });
  function markOn(attr, val) { Array.prototype.forEach.call(app.querySelectorAll("[" + attr + "]"), function (b) { b.classList.toggle("on", b.getAttribute(attr) === String(val)); }); }
  Array.prototype.forEach.call(app.querySelectorAll("[data-mode]"), function (b) { b.addEventListener("click", function () { TRY.mode = b.getAttribute("data-mode"); markOn("data-mode", TRY.mode); solveTry(); }); });
  Array.prototype.forEach.call(app.querySelectorAll("[data-ker]"), function (b) { b.addEventListener("click", function () { TRY.ker = b.getAttribute("data-ker"); markOn("data-ker", TRY.ker); solveTry(); }); });
  app.querySelector("#pd-slide").addEventListener("click", function () {
    var btn = this;
    if (TRY.timer) { clearInterval(TRY.timer); TRY.timer = null; btn.textContent = "Slide ▶"; return; }
    var o = outSize(TRY.n, TRY.k, TRY.p, TRY.s); if (!(o > 0)) return;
    TRY.pos = -1; btn.textContent = "Stop ■";
    TRY.timer = setInterval(function () { TRY.pos++; if (TRY.pos >= o * o) { clearInterval(TRY.timer); TRY.timer = null; btn.textContent = "Slide ▶"; TRY.pos = -1; } solveTry(); }, 450);
  });
  markOn("data-mode", "zeros"); markOn("data-ker", "sobel"); solveTry();

  window.PadStepApi = { X7: X7, XL: XL, pad: pad, conv: conv, outSize: outSize, unused: unused, coverage: coverage, LEARN: LEARN, STEM_ROWS: STEM_ROWS, Y_MODE: Y_MODE,
    steps: function () { return getSteps(); }, stepper: function () { return stepper; } };
}
