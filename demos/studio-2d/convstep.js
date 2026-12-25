/* 2D convolution, step by step. Part 1: a 5x5 picture (bright left, dark right, a diagonal boundary) and a 3x3 vertical-edge
 * kernel (Sobel); the kernel slides one position at a time and every output is the sum of nine products. Part 2: what the
 * feature map shows for the edge, blur, sharpen, identity and Laplacian kernels. Part 3: output size and cost, weight sharing
 * against a fully connected layer, and convolution against cross-correlation (the flip). Part 4: learning the kernel: a 7x7
 * picture, the target made with a secret kernel, gradient descent from zero, the gradient as another cross-correlation, the
 * largest stable learning rate. "Try it yourself": draw a picture, edit the kernel, see the feature map.
 * Self-written for the Hands-on AI & STEM Teaching Studio. Licence: MIT.
 * demo-builds/check_convstep.py repeats every number with NumPy and torch.nn.functional.conv2d and the training with
 * PyTorch autograd. URL hash: #step=N.
 */
function ConvStepDemo() {
  "use strict";
  var app = document.getElementById("app");

  /* ---------- random numbers ---------- */
  function LCG(seed) { var s = seed >>> 0; return function () { s = (Math.imul(s, 1664525) + 1013904223) >>> 0; return s / 4294967296; }; }

  /* ---------- convolution and the examples ---------- */
  var X5 = [[3, 3, 3, 0, 0], [3, 3, 3, 0, 0], [3, 3, 1, 0, 0], [3, 1, 0, 0, 0], [1, 0, 0, 0, 0]];
  var KERNELS = {
    sobel: { name: "vertical edge (Sobel)", K: [[1, 0, -1], [2, 0, -2], [1, 0, -1]] },
    blur: { name: "box blur", K: [[1 / 9, 1 / 9, 1 / 9], [1 / 9, 1 / 9, 1 / 9], [1 / 9, 1 / 9, 1 / 9]] },
    sharpen: { name: "sharpen", K: [[0, -1, 0], [-1, 5, -1], [0, -1, 0]] },
    identity: { name: "identity", K: [[0, 0, 0], [0, 1, 0], [0, 0, 0]] },
    laplace: { name: "Laplacian", K: [[0, 1, 0], [1, -4, 1], [0, 1, 0]] },
    sobely: { name: "horizontal edge (Sobel)", K: [[1, 2, 1], [0, 0, 0], [-1, -2, -1]] },
    gauss: { name: "Gaussian blur", K: [[1 / 16, 2 / 16, 1 / 16], [2 / 16, 4 / 16, 2 / 16], [1 / 16, 2 / 16, 1 / 16]] },
    emboss: { name: "emboss", K: [[-2, -1, 0], [-1, 1, 1], [0, 1, 2]] },
  };
  function corr2d(X, K) {                               // cross-correlation, no padding, stride 1 (what conv2d computes)
    var kh = K.length, kw = K[0].length, oh = X.length - kh + 1, ow = X[0].length - kw + 1, Y = [];
    for (var i = 0; i < oh; i++) {
      var row = [];
      for (var j = 0; j < ow; j++) { var s = 0; for (var a = 0; a < kh; a++) for (var b = 0; b < kw; b++) s += X[i + a][j + b] * K[a][b]; row.push(s); }
      Y.push(row);
    }
    return Y;
  }
  function flip(K) { return K.slice().reverse().map(function (r) { return r.slice().reverse(); }); }
  function conv2dTrue(X, K) { return corr2d(X, flip(K)); }   // mathematical convolution: flip the kernel first
  function outSize(n, k) { return n - k + 1; }
  function mults(nh, nw, k) { return outSize(nh, k) * outSize(nw, k) * k * k; }
  var Y5 = corr2d(X5, KERNELS.sobel.K);

  // learning the kernel: a 7x7 picture with values 0..3 (seed 5), the target made with the Sobel kernel
  var X7 = (function () { var r = LCG(5), X = []; for (var i = 0; i < 7; i++) { var row = []; for (var j = 0; j < 7; j++) row.push(Math.floor(r() * 4)); X.push(row); } return X; })();
  var SECRET = KERNELS.sobel.K, T7 = corr2d(X7, SECRET), M7 = 25;
  function loss(K) { var E = corr2d(X7, K), s = 0; for (var i = 0; i < 5; i++) for (var j = 0; j < 5; j++) s += Math.pow(E[i][j] - T7[i][j], 2); return s / (2 * M7); }
  function grad(K) {                                    // dL/dK = (1/m) * corr2d(X, error)
    var Yh = corr2d(X7, K), E = Yh.map(function (r, i) { return r.map(function (v, j) { return v - T7[i][j]; }); });
    return { E: E, G: corr2d(X7, E).map(function (r) { return r.map(function (v) { return v / M7; }); }) };
  }
  function train(lr, T) {                               // gradient descent from K = 0; returns K and the loss after every step
    var K = [[0, 0, 0], [0, 0, 0], [0, 0, 0]], hist = [{ t: 0, L: loss(K), K: K }];
    for (var t = 1; t <= T; t++) {
      var G = grad(K).G; K = K.map(function (r, a) { return r.map(function (v, b) { return v - lr * G[a][b]; }); });
      hist.push({ t: t, L: loss(K), K: K });
    }
    return hist;
  }
  var LAMBDA_MAX = (function () {                       // largest eigenvalue of the loss's Hessian (1/m) A^T A, by power iteration
    var A = []; for (var i = 0; i < 5; i++) for (var j = 0; j < 5; j++) { var w = []; for (var a = 0; a < 3; a++) for (var b = 0; b < 3; b++) w.push(X7[i + a][j + b]); A.push(w); }
    var H = []; for (var p = 0; p < 9; p++) { H.push([]); for (var q = 0; q < 9; q++) { var s = 0; for (var r = 0; r < 25; r++) s += A[r][p] * A[r][q]; H[p].push(s / M7); } }
    var v = [1, 1, 1, 1, 1, 1, 1, 1, 1], lam = 0;
    for (var it = 0; it < 500; it++) {
      var u = H.map(function (row) { return row.reduce(function (s, h, k) { return s + h * v[k]; }, 0); });
      lam = Math.sqrt(u.reduce(function (s, x) { return s + x * x; }, 0)); v = u.map(function (x) { return x / lam; });
    }
    return lam;
  })();
  var LR0 = 0.1, TT = 200, HIST0 = train(LR0, TT);

  // pictures for "Try it yourself" (32 x 32, values 0..1)
  var NP = 32;
  function picture(kind) {
    var P = [], r = LCG(11);
    for (var i = 0; i < NP; i++) {
      var row = [];
      for (var j = 0; j < NP; j++) {
        var v = 0;
        if (kind === "shapes") {
          if (i >= 5 && i < 15 && j >= 4 && j < 14) v = 1;                                 // square
          if (Math.pow(i - 21.5, 2) + Math.pow(j - 21.5, 2) <= 36) v = 0.7;                 // disc
          if (Math.abs(i - (NP - 1 - j)) < 1 && i < 12) v = 0.5;                           // short diagonal
        } else if (kind === "stripes") v = Math.floor(j / 4) % 2 ? 1 : 0;
        else if (kind === "checker") v = (Math.floor(i / 8) + Math.floor(j / 8)) % 2 ? 1 : 0;
        else if (kind === "ramp") v = Math.round((j / (NP - 1) * 0.8 + 0.2 * r()) * 100) / 100;
        else if (kind === "letter") {
          var inT = (i >= 5 && i < 9 && j >= 6 && j < 26) || (i >= 9 && i < 27 && j >= 14 && j < 18);
          v = inT ? 1 : 0;
        }
        row.push(v);
      }
      P.push(row);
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
  function kv(v) {                                      // kernel entries: ninths and sixteenths as fractions
    if (Math.abs(v * 9 - Math.round(v * 9)) < 1e-9 && Math.abs(v - Math.round(v)) > 1e-9 && Math.abs(v * 16 - Math.round(v * 16)) > 1e-9) return Math.round(v * 9) + "/9";
    if (Math.abs(v * 16 - Math.round(v * 16)) < 1e-9 && Math.abs(v - Math.round(v)) > 1e-9) { var n = Math.round(v * 16), d = 16; while (n % 2 === 0 && d > 1) { n /= 2; d /= 2; } return n + "/" + d; }
    return f(v, 3);
  }
  function fe(v, tex) {                                // small or huge losses in scientific notation
    if (!isFinite(v)) return tex ? "\\infty" : "∞";
    if (v !== 0 && (Math.abs(v) < 1e-4 || Math.abs(v) >= 1e5)) { var e = Math.floor(Math.log10(Math.abs(v))), m = v / Math.pow(10, e); return tex ? f(m, 1) + " \\times 10^{" + e + "}" : f(m, 1) + "e" + e; }
    return f(v, 6);
  }
  function sgn(v) { return v < 0 ? "−" + f(-v, 3) : f(v, 3); }
  function texNum(v) { return v < 0 ? "(" + f(v, 4) + ")" : f(v, 4); }
  function texM(M, fmt) { return "\\begin{bmatrix}" + M.map(function (r) { return r.map(fmt || function (v) { return f(v, 4); }).join(" & "); }).join(" \\\\ ") + "\\end{bmatrix}"; }
  function tbl(cols, rows) {
    return '<div class="st-wrap"><table class="st-tbl"><tr>' + cols.map(function (c) { return "<th>" + c + "</th>"; }).join("") + "</tr>" +
      rows.map(function (r) { return "<tr>" + r.map(function (c) { return "<td>" + c + "</td>"; }).join("") + "</tr>"; }).join("") + "</table></div>";
  }

  /* ---------- layout ---------- */
  var INK = "#1f2933", MUTED = "#7b8794", RED = "#b42318", BLUE = "#1d4ed8", GREEN = "#16a34a", AMBER = "#d97706", PURPLE = "#7c3aed";
  app.innerHTML =
    '<div id="cv-bar"></div>' +
    '<div class="cv-main">' +
    '  <div class="cv-plotbox"><svg id="cv-top" viewBox="0 0 460 250" role="img" aria-label="Input, kernel and feature map"></svg>' +
    '    <div class="st-legend" id="cv-legend"></div>' +
    '    <svg id="cv-bot" viewBox="0 0 460 210" class="cv-bot" role="img" aria-label="Second picture"></svg></div>' +
    '  <div class="cv-exp"><div id="cv-card"></div></div>' +
    '</div>' +
    '<div class="st-sec"><h2>Try it yourself</h2>' +
    '  <p>Draw on the picture with the mouse or a finger (choose the brush value), or load a picture. Choose a kernel or type your own nine weights. The feature map shows the output: blue for positive and red for negative values when the kernel weights add up to 0 (a detector such as an edge kernel); otherwise grey like a picture, with negative values shown black. The table applies your kernel to the 5 × 5 example of the steps.</p>' +
    '  <div class="s2d-row"><span class="s2d-label">picture</span>' +
    ['shapes', 'letter', 'stripes', 'checker', 'ramp', 'blank'].map(function (k) { return '<button type="button" data-pic="' + k + '">' + k + "</button>"; }).join("") + "</div>" +
    '  <div class="s2d-row"><span class="s2d-label">brush</span><button type="button" data-brush="1" class="on">white (1)</button><button type="button" data-brush="0.5">grey (0.5)</button><button type="button" data-brush="0">black (0)</button></div>' +
    '  <div class="s2d-row"><span class="s2d-label">kernel</span>' +
    Object.keys(KERNELS).map(function (k) { return '<button type="button" data-ker="' + k + '">' + KERNELS[k].name + "</button>"; }).join("") + "</div>" +
    '  <div class="cv-try">' +
    '    <div><div class="cv-cap">input (32 × 32) — draw here</div><canvas id="cv-in" width="256" height="256"></canvas></div>' +
    '    <div class="cv-kbox"><div class="cv-cap">kernel (3 × 3)</div><div id="cv-kin" class="cv-kin"></div>' +
    '      <label class="cv-chk"><input type="checkbox" id="cv-flip"> flip first (true convolution)</label></div>' +
    '    <div><div class="cv-cap" id="cv-outcap">feature map (30 × 30)</div><canvas id="cv-out" width="240" height="240"></canvas></div>' +
    '  </div>' +
    '  <div class="s2d-stats" id="cv-stat"></div></div>';
  var top = app.querySelector("#cv-top"), bot = app.querySelector("#cv-bot"), card = app.querySelector("#cv-card");
  var NS = "http://www.w3.org/2000/svg";
  function el(tag, at, parent) { var e = document.createElementNS(NS, tag); for (var k in at) e.setAttribute(k, at[k]); parent.appendChild(e); return e; }
  function txt(x, y, s, at, parent) { var t = el("text", Object.assign({ x: x, y: y }, at || {}), parent); t.textContent = s; return t; }
  function clear(s) { while (s.firstChild) s.removeChild(s.firstChild); }
  function grey(v, vmax) { var g = Math.round(40 + 215 * Math.max(0, Math.min(1, v / (vmax || 1)))); return "rgb(" + g + "," + g + "," + g + ")"; }   // like a picture: 0 black, max white
  function div(v, vmax) {                               // diverging: blue positive, red negative, white zero
    var t = Math.max(-1, Math.min(1, v / (vmax || 1)));
    if (t >= 0) return "rgb(" + Math.round(255 - 196 * t) + "," + Math.round(255 - 140 * t) + "," + Math.round(255 - 20 * t) + ")";
    return "rgb(" + Math.round(255 - 35 * -t) + "," + Math.round(255 - 190 * -t) + "," + Math.round(255 - 190 * -t) + ")";
  }
  function ksum(K) { return K.reduce(function (s, r) { return s + r.reduce(function (t, v) { return t + v; }, 0); }, 0); }
  function signedK(K) { return Math.abs(ksum(K)) < 1e-9; }   // weights adding up to 0: a detector, shown blue (+) / red (-)
  function inkOn(fill) { var m = fill.match(/\d+/g); return m && (+m[0] + +m[1] + +m[2]) / 3 < 150 ? "#fff" : INK; }

  /* ---------- the main picture: input, kernel, output ---------- */
  function grid(svg, M, x0, y0, c, o) {                 // draw a matrix of numbers; o: {fill(i,j,v), fmt, size, hi: [i0,j0,k], sub: K, done: [[i,j]...]}
    o = o || {};
    for (var i = 0; i < M.length; i++) for (var j = 0; j < M[0].length; j++) {
      var v = M[i][j], fill = o.fill ? o.fill(i, j, v) : "#fff";
      if (o.blank && o.blank(i, j)) { el("rect", { x: x0 + j * c, y: y0 + i * c, width: c, height: c, fill: "#f8fafc", stroke: "#cbd2d9" }, svg); continue; }
      var rc = el("rect", { x: x0 + j * c, y: y0 + i * c, width: c, height: c, fill: fill, stroke: "#9aa5b1", "stroke-width": 0.8 }, svg);
      if (o.click) { rc.setAttribute("data-cell", i + "," + j); rc.style.cursor = "pointer"; }
      var t = txt(x0 + j * c + c / 2, y0 + i * c + c / 2 + (o.size || 13) * 0.36, (o.fmt || function (x) { return f(x, 2); })(v), { "text-anchor": "middle", "font-size": o.size || 13, fill: inkOn(fill), "font-weight": o.bold ? 700 : 400, "pointer-events": "none" }, svg);
      void t;
    }
    if (o.hi) {
      var h = o.hi;
      el("rect", { x: x0 + h[1] * c, y: y0 + h[0] * c, width: h[2] * c, height: h[2] * c, fill: "none", stroke: AMBER, "stroke-width": 3, rx: 2 }, svg);
      if (o.sub) for (var a = 0; a < h[2]; a++) for (var b = 0; b < h[2]; b++) txt(x0 + (h[1] + b) * c + c - 2.5, y0 + (h[0] + a) * c + 9, "×" + kv(o.sub[a][b]), { "text-anchor": "end", "font-size": 8.5, fill: AMBER, "font-weight": 700, "pointer-events": "none" }, svg);
    }
  }
  function drawTop(t) {
    clear(top);
    var X = t.X || X5, K = t.K || KERNELS.sobel.K, n = X.length, k = K.length, o = n - k + 1, Y = t.Y || corr2d(X, K);
    var ci = n === 5 ? 32 : 24, ck = n === 5 ? 30 : 26, co = n === 5 ? 40 : 30;
    var xi = 8, yi = 40, xk = xi + n * ci + 34, yk = yi + (n * ci - k * ck) / 2, xo = xk + k * ck + 34, yo = yi + (n * ci - o * co) / 2;
    top.setAttribute("viewBox", "0 0 " + (xo + o * co + 8) + " " + (yi + n * ci + 14));
    txt(xi, 24, t.inLabel || "input X (" + n + " × " + n + ")", { "font-size": 12, fill: INK, "font-weight": 700 }, top);
    txt(xk, yk - 10, t.kLabel || "kernel K", { "font-size": 12, fill: INK, "font-weight": 700 }, top);
    txt(xo, yo - 10, t.outLabel || "output Y (" + o + " × " + o + ")", { "font-size": 12, fill: INK, "font-weight": 700 }, top);
    var vmaxIn = Math.max.apply(null, X.map(function (r) { return Math.max.apply(null, r); })) || 1;
    grid(top, X, xi, yi, ci, { fill: function (i, j, v) { return grey(v, vmaxIn); }, fmt: function (v) { return f(v, 0); }, size: n === 5 ? 14 : 12,
      hi: t.pos ? [t.pos[0], t.pos[1], k] : null, sub: t.pos ? K : null });
    txt(xk - 18, yi + n * ci / 2 + 6, "⋆", { "text-anchor": "middle", "font-size": 22, fill: INK }, top);
    grid(top, K, xk, yk, ck, { fill: function () { return t.pos ? "#fff1d6" : "#fff"; }, fmt: kv, size: k === 3 && K.some(function (r) { return r.some(function (v) { return Math.abs(v - Math.round(v)) > 1e-9; }); }) ? 9.5 : 12.5 });
    txt(xo - 17, yi + n * ci / 2 + 6, "=", { "text-anchor": "middle", "font-size": 20, fill: INK }, top);
    var vmax = 0; Y.forEach(function (r) { r.forEach(function (v) { vmax = Math.max(vmax, Math.abs(v)); }); });
    var neg = signedK(K);
    var shown = t.upto == null ? o * o : t.upto;
    grid(top, Y, xo, yo, co, {
      fill: function (i, j, v) { return neg ? div(v, vmax) : grey(v, vmax); },
      fmt: t.yfmt || function (v) { return f(v, 2); }, size: n === 5 ? 13 : 11, bold: true, click: !!t.click,
      blank: function (i, j) { return i * o + j >= shown; },
      hi: t.pos ? [t.pos[0], t.pos[1], 1] : null });
  }

  /* ---------- the second picture ---------- */
  function axes(x0, x1, y0, y1, xl, yl, xt, yt, logy) {
    var A = { l: 54, r: 444, t: 14, b: 172 };
    var ly = function (v) { return logy ? Math.log10(v) : v; };
    A.X = function (v) { return A.l + (v - x0) / (x1 - x0) * (A.r - A.l); };
    A.Y = function (v) { return A.b - (ly(v) - ly(y0)) / (ly(y1) - ly(y0)) * (A.b - A.t); };
    el("line", { x1: A.l, x2: A.r, y1: A.b, y2: A.b, stroke: MUTED }, bot); el("line", { x1: A.l, x2: A.l, y1: A.t, y2: A.b, stroke: MUTED }, bot);
    xt.forEach(function (v) { el("line", { x1: A.X(v), x2: A.X(v), y1: A.b, y2: A.b + 4, stroke: MUTED }, bot); txt(A.X(v), A.b + 16, String(v), { "text-anchor": "middle", "font-size": 10.5, fill: MUTED }, bot); });
    yt.forEach(function (v) { el("line", { x1: A.l - 4, x2: A.l, y1: A.Y(v), y2: A.Y(v), stroke: MUTED }, bot); el("line", { x1: A.l, x2: A.r, y1: A.Y(v), y2: A.Y(v), stroke: "#eef0f2" }, bot); txt(A.l - 7, A.Y(v) + 4, logy ? (v >= 1 ? String(v) : "1e" + Math.round(Math.log10(v))) : String(v), { "text-anchor": "end", "font-size": 10.5, fill: MUTED }, bot); });
    txt((A.l + A.r) / 2, 204, xl, { "text-anchor": "middle", "font-size": 11.5, fill: INK }, bot);
    var yy = txt(14, (A.t + A.b) / 2, yl, { "text-anchor": "middle", "font-size": 11.5, fill: INK }, bot); yy.setAttribute("transform", "rotate(-90 14 " + (A.t + A.b) / 2 + ")");
    return A;
  }
  function raster(svg, M, x0, y0, size, signed) {
    var n = M.length, c = size / n, vmax = 0;
    M.forEach(function (r) { r.forEach(function (v) { vmax = Math.max(vmax, Math.abs(v)); }); });
    for (var i = 0; i < n; i++) for (var j = 0; j < M[0].length; j++) el("rect", { x: x0 + j * c, y: y0 + i * c, width: c + 0.3, height: c + 0.3, fill: signed ? div(M[i][j], vmax) : grey(M[i][j], vmax) }, svg);
    el("rect", { x: x0, y: y0, width: c * M[0].length, height: c * n, fill: "none", stroke: "#9aa5b1" }, svg);
  }
  function drawBot(b) {
    clear(bot);
    if (!b) { bot.style.display = "none"; return; }
    bot.style.display = "";
    bot.setAttribute("viewBox", "0 0 460 210");
    var A, k;
    if (b.type === "curve") {
      var H = b.hist, ymin = 1e-12, ymax = 1e4, mx = H.length - 1;
      A = axes(0, mx, ymin, ymax, "gradient-descent step", "loss L (log scale)", [0, 50, 100, 150, 200], [1e-12, 1e-9, 1e-6, 1e-3, 1, 1000], true);
      var d = H.map(function (q, t) { return (t ? "L" : "M") + A.X(q.t).toFixed(1) + "," + A.Y(Math.max(ymin, Math.min(ymax, q.L))).toFixed(1); }).join(" ");
      el("path", { d: d, fill: "none", stroke: b.diverge ? RED : BLUE, "stroke-width": 2 }, bot);
      (b.marks || []).forEach(function (t) { if (t > mx) return; var q = H[t]; el("circle", { cx: A.X(t), cy: A.Y(Math.max(ymin, Math.min(ymax, q.L))), r: 4, fill: AMBER }, bot); txt(A.X(t) + 5, A.Y(Math.max(ymin, Math.min(ymax, q.L))) - 6, "t = " + t, { "font-size": 10, fill: AMBER, class: "cv-lab" }, bot); });
      txt(A.r - 4, A.t + 12, "learning rate η = " + b.lr, { "text-anchor": "end", "font-size": 11, fill: b.diverge ? RED : BLUE, class: "cv-lab" }, bot);
    } else if (b.type === "maps") {
      var P = picture("shapes"), ks = ["sobel", "blur", "sharpen", "laplace"], w = 86;
      txt(10, 16, "input", { "font-size": 11, fill: INK, "font-weight": 700 }, bot); raster(bot, P, 10, 24, w, false);
      ks.forEach(function (key, q) {
        var Y = corr2d(P, KERNELS[key].K), neg = signedK(KERNELS[key].K), x = 10 + (q + 1) * (w + 4);
        txt(x, 16, KERNELS[key].name.replace(" (Sobel)", ""), { "font-size": 10, fill: INK, "font-weight": 700 }, bot); raster(bot, Y, x, 24, w * 30 / 32, neg);
      });
      txt(10, 140, "The same kernels on a 32 × 32 picture; every output is 30 × 30.", { "font-size": 11, fill: MUTED }, bot);
      txt(10, 157, "Weights adding to 0 (edge, Laplacian): blue +, red −. Others: grey.", { "font-size": 11, fill: MUTED }, bot);
      bot.setAttribute("viewBox", "0 0 460 168");
    } else if (b.type === "fc") {
      // one row of 5 inputs -> 3 outputs: fully connected (15 different weights) against convolution (3 shared weights)
      var cols = [BLUE, AMBER, GREEN], xi = function (q) { return 28 + q * 40; };
      [["fully connected: 15 weights", 0], ["convolution: 3 shared weights", 236]].forEach(function (pp, side) {
        var ox = pp[1];
        txt(ox + 10, 16, pp[0], { "font-size": 11.5, fill: INK, "font-weight": 700 }, bot);
        for (var o = 0; o < 3; o++) for (var q = 0; q < 5; q++) {
          var on = side === 0 || (q >= o && q < o + 3);
          if (!on) continue;
          el("line", { x1: ox + xi(q), y1: 50, x2: ox + xi(o + 1), y2: 140, stroke: side === 0 ? "hsl(" + ((o * 5 + q) * 24) + ",65%,48%)" : cols[q - o], "stroke-width": 2, opacity: 0.85 }, bot);
        }
        for (q = 0; q < 5; q++) { el("circle", { cx: ox + xi(q), cy: 44, r: 9, fill: "#fff", stroke: INK }, bot); txt(ox + xi(q), 48, "x" + (q + 1), { "text-anchor": "middle", "font-size": 9, fill: INK }, bot); }
        for (o = 0; o < 3; o++) { el("circle", { cx: ox + xi(o + 1), cy: 146, r: 9, fill: "#fff1d6", stroke: INK }, bot); txt(ox + xi(o + 1), 150, "y" + (o + 1), { "text-anchor": "middle", "font-size": 9, fill: INK }, bot); }
      });
      txt(246, 176, "colours = weights; the same three colours repeat", { "font-size": 10.5, fill: MUTED }, bot);
      txt(10, 176, "every line its own weight; each y sees all x", { "font-size": 10.5, fill: MUTED }, bot);
      txt(10, 198, "2-D, 5 × 5 → 3 × 3: fully connected 25 · 9 = 225 weights; convolution 3 · 3 = 9.", { "font-size": 11.5, fill: INK }, bot);
    } else if (b.type === "flip") {
      var Kf = flip(KERNELS.sobel.K), Yf = conv2dTrue(X5, KERNELS.sobel.K);
      txt(10, 16, "true convolution = cross-correlation with the kernel rotated 180°", { "font-size": 11.5, fill: INK, "font-weight": 700 }, bot);
      grid(bot, KERNELS.sobel.K, 16, 36, 26, { fmt: kv, size: 12 });
      txt(98, 78, "rotate 180° →", { "font-size": 11, fill: MUTED }, bot);
      grid(bot, Kf, 186, 36, 26, { fmt: kv, size: 12, fill: function () { return "#fde2e1"; } });
      txt(276, 78, "X ⋆ flip(K) =", { "font-size": 11, fill: MUTED }, bot);
      var vmx = 12; grid(bot, Yf, 356, 30, 30, { fmt: function (v) { return f(v, 0); }, size: 11.5, bold: true, fill: function (i, j, v) { return div(v, vmx); } });
      txt(16, 140, "Sobel: flipped = −K, so every output changes sign.", { "font-size": 11, fill: INK }, bot);
      txt(16, 158, "Blur, sharpen, Laplacian: symmetric, flip changes nothing.", { "font-size": 11, fill: INK }, bot);
      txt(16, 176, "A learned kernel absorbs the flip: libraries skip it.", { "font-size": 11, fill: INK }, bot);
      bot.setAttribute("viewBox", "0 0 460 190");
    } else if (b.type === "sizes") {
      var rows = [[5, 3], [7, 3], [32, 3], [32, 5], [224, 3], [224, 7]];
      A = { l: 20 };
      txt(10, 16, "output side = n − k + 1  (no padding, stride 1)", { "font-size": 11.5, fill: INK, "font-weight": 700 }, bot);
      rows.forEach(function (r, q) {
        var y = 36 + q * 26, n = r[0], kk = r[1], o2 = outSize(n, kk), wn = 160 * Math.sqrt(n / 224), wo = 160 * Math.sqrt(o2 / 224);
        el("rect", { x: 12, y: y - 12, width: Math.max(3, wn), height: 16, fill: "#e4e7eb" }, bot);
        el("rect", { x: 12, y: y - 12, width: Math.max(2, wo), height: 16, fill: "#bfdbfe" }, bot);
        txt(184, y, n + " × " + n + "  with  " + kk + " × " + kk + "  →  " + o2 + " × " + o2 + ",  " + mults(n, n, kk).toLocaleString("en-US") + " multiplications", { "font-size": 11, fill: INK }, bot);
      });
      txt(12, 196, "grey: input side, blue: output side (square-root scale)", { "font-size": 10.5, fill: MUTED }, bot);
    }
  }

  /* ---------- the steps ---------- */
  var kerSel = "sobel", pickCell = null, lrSel = LR0;
  function prodTex(X, K, i, j) {                         // "3·1 + 3·0 + ... = 2"
    var parts = [], s = 0;
    for (var a = 0; a < 3; a++) for (var b = 0; b < 3; b++) { parts.push(f(X[i + a][j + b], 0) + " \\cdot " + texNum(K[a][b])); s += X[i + a][j + b] * K[a][b]; }
    return { lines: ["Y_{" + i + "," + j + "} = " + parts.slice(0, 3).join(" + "), "\\quad + " + parts.slice(3, 6).join(" + "), "\\quad + " + parts.slice(6).join(" + ") + " = " + f(s, 4)], s: s };
  }
  function prodTable(X, K, i, j) {
    var rows = []; for (var a = 0; a < 3; a++) { var r = []; for (var b = 0; b < 3; b++) r.push(f(X[i + a][j + b], 0) + " × " + kv(K[a][b]) + " = " + f(X[i + a][j + b] * K[a][b], 3)); rows.push(r); }
    return tbl(["column " + j, "column " + (j + 1), "column " + (j + 2)], rows);
  }
  function getSteps() {
    var st = [], S = KERNELS.sobel.K;
    // ---------------- 1 · sliding the kernel ----------------
    st.push({ phase: "s", title: "A 5 × 5 picture and a 3 × 3 kernel",
      text: "The input is a tiny grey picture: 25 pixels with brightness 0 (black) to 3 (bright). The left part is bright, the right part dark, and the boundary between them runs diagonally from the top right to the bottom left. The <b>kernel</b> (or filter) is a 3 × 3 grid of weights. This one, the Sobel kernel, has $+1, +2, +1$ in its left column, zeros in the middle and $-1, -2, -1$ on the right: it compares the left of a window with its right. A convolutional layer computes one output number for every position where the kernel fits inside the input. Press <b>Next step</b> to slide it.",
      tex: ["\\mathbf X = " + texM(X5, function (v) { return f(v, 0); }), "\\mathbf K = " + texM(S, function (v) { return f(v, 0); })],
      show: { top: { upto: 0 }, legend: [[INK, "0 = black, 3 = white"]] } });
    [[0, 0], [0, 1], [0, 2]].forEach(function (p, q) {
      var pt = prodTex(X5, S, p[0], p[1]);
      var txts = [
        "Lay the kernel over the top-left 3 × 3 window of the input (amber frame; the small amber numbers are the kernel weights). Multiply each pixel by the weight on top of it and add the nine products: that sum is the first output, $Y_{0,0}$. The window is almost flat, all 3s except a 1 in its bottom-right corner, so the $+$ column and the $-$ column nearly cancel: $3 + 6 + 3 - 3 - 6 - 1 = 2$. A small output means: little left-to-right change here.",
        "Slide the kernel one pixel to the right. Now the left column of the window is bright (3, 3, 3) and the right column is dark (0, 0, 0): the window sits on the edge. The products are $3 \\cdot 1 + 3 \\cdot 2 + 3 \\cdot 1 = 12$ from the left column and nothing from the others, so $Y_{0,1} = 12$, the largest output of the whole map. A large positive output means: bright on the left, dark on the right.",
        "One more step to the right. The left column is $3, 3, 1$ and the right column all zeros: $3 + 6 + 1 = 10$. The kernel has reached the right border, because a 3 × 3 window starting at column 2 ends at column 4, the last column. So the first row of the output has 3 values; the next row starts again on the left, one pixel lower."][q];
      st.push({ phase: "s", title: "Output (" + p[0] + ", " + p[1] + ") = " + f(pt.s, 0),
        text: txts, tex: pt.lines, html: prodTable(X5, S, p[0], p[1]),
        show: { top: { pos: p, upto: q + 1 }, legend: [[AMBER, "window and kernel weights"]] } });
    });
    var pc = pickCell || [1, 1], ptc = prodTex(X5, S, pc[0], pc[1]);
    st.push({ phase: "s", title: "The whole feature map",
      text: "Repeating this at all 3 × 3 = 9 positions fills the output, called the <b>feature map</b>. In general the output at row $i$, column $j$ is the sum over the window that starts there. The kernel moved, its nine weights did not change: every output is computed with the <i>same</i> weights. <b>Tap any output cell</b> to see its nine products; now showing $(" + pc[0] + ", " + pc[1] + ")$. Cost: 9 outputs × 9 multiplications = 81 multiplications.",
      tex: ["Y_{i,j} = \\sum_{a=0}^{2} \\sum_{b=0}^{2} X_{i+a,\\, j+b}\\, K_{a,b}"].concat(ptc.lines),
      html: tbl(["", "column 0", "column 1", "column 2"], Y5.map(function (r, i) { return ["row " + i].concat(r.map(function (v) { return f(v, 0); })); })),
      show: { top: { pos: pc, click: true }, legend: [[AMBER, "tap an output cell"], [BLUE, "blue: positive, red: negative"]] } });
    // ---------------- 2 · kernels as detectors ----------------
    st.push({ phase: "d", title: "Reading the feature map",
      text: "The feature map is a picture of <i>where the kernel's pattern occurs</i>. The Sobel weights add up to 0, so a perfectly flat window gives 0 whatever its brightness: $3 \\cdot (1 + 2 + 1 + 0 + 0 + 0 - 1 - 2 - 1) = 0$. The output is large only where brightness drops from left to right. Follow the largest value in each row: 12 in column 1 of row 0, 10 in column 1 of row 1, 9 in column 0 of row 2. The peak moves left as the boundary in the input moves left. That is <b>translation equivariance</b>: because the same weights are used everywhere, a pattern that moves in the input moves the response in the output, and is detected wherever it is.",
      tex: ["\\sum_{a,b} K_{a,b} = 0 \\ \\Rightarrow\\ \\text{flat window } (X \\equiv c): \\ Y = c \\cdot 0 = 0", "\\text{row maxima: } Y_{0,1} = 12, \\ Y_{1,1} = 10, \\ Y_{2,0} = 9"],
      show: { top: {}, legend: [[BLUE, "darker blue = stronger left-to-right drop"]] } });
    var Kb = KERNELS[kerSel].K, Yb = corr2d(X5, Kb), pt00 = prodTex(X5, Kb, 0, 0);
    var kerBtns = '<div class="cv-btns"><span>kernel:</span>' + ["sobel", "blur", "sharpen", "identity", "laplace"].map(function (k) { return '<button type="button" data-k="' + k + '"' + (k === kerSel ? ' class="on"' : "") + ">" + KERNELS[k].name + "</button>"; }).join("") + "</div>";
    var desc = {
      sobel: "Back to the edge kernel: positive where the left of the window is brighter than the right.",
      blur: "The box blur has nine weights of $1/9$: each output is the <b>average</b> of its window. $Y_{0,0} = (3 \\cdot 8 + 1)/9 = 25/9 = 2.778$. The values fall smoothly from 2.778 to 0.111: the sharp boundary becomes a gradual ramp. The weights add up to 1, so a flat area keeps its brightness.",
      sharpen: "Sharpen is $5 \\times$ the centre minus the four neighbours, that is the centre plus (centre − neighbours). Where the centre equals its neighbours, the output equals the centre. At the edge the difference is exaggerated: $Y_{0,1} = 5 \\cdot 3 - (3 + 1 + 3 + 0) = 8$, brighter than any input pixel, and $Y_{0,2} = -3$ just across the boundary. Weights add up to 1, so flat areas are unchanged.",
      identity: "A single 1 in the centre copies the centre pixel: the output is the inner 3 × 3 of the input. Every kernel is a weighted mix of the window; the identity is the trivial mix, a useful check that code is right.",
      laplace: "The Laplacian, $(\\text{four neighbours}) - 4 \\times \\text{centre}$, measures how much a pixel differs from its surroundings in any direction. Its weights add to 0 (flat areas give 0), and it reacts to the boundary on both sides: $-5$ just inside the bright area, $+3$ just outside.",
    }[kerSel];
    st.push({ phase: "d", title: "Blur, sharpen and other kernels",
      text: "Different weights detect different things; the picture and the sliding stay the same. Choose a kernel with the buttons. " + desc,
      tex: ["\\mathbf K = " + texM(Kb, kv), "\\mathbf Y = " + texM(Yb, function (v) { return f(v, 3); })].concat(kerSel === "blur" ? ["Y_{0,0} = \\tfrac19 (3 + 3 + 3 + 3 + 3 + 3 + 3 + 3 + 1) = \\tfrac{25}{9} = 2.778"] : pt00.lines),
      html: kerBtns,
      show: { top: { K: Kb, Y: Yb, yfmt: function (v) { return f(v, 2); } }, bot: { type: "maps" }, legend: [[INK, "below: the same kernels on a larger picture"]] } });
    st.push({ phase: "d", title: "Hand-made kernels, learned kernels",
      text: "For decades image processing used hand-designed kernels like these: Sobel for edges, Gaussian for smoothing, Laplacian for blobs. A convolutional neural network does not get them from a person. Its kernels start as small random numbers and are trained by gradient descent like any other weight (part 4). The first layer of a trained image network typically ends up with edge-like and colour-blob detectors that look much like the hand-made ones; later layers combine them into textures, parts and objects. One layer usually has many kernels, each producing its own feature map; E5.3 covers several channels.",
      tex: ["\\text{edge: } \\textstyle\\sum K = 0, \\quad \\text{blur and sharpen: } \\sum K = 1"],
      show: { top: { K: KERNELS.laplace.K }, bot: { type: "maps" }, legend: [[INK, "Laplacian on the example"]] } });
    // ---------------- 3 · size, cost and the flip ----------------
    st.push({ phase: "z", title: "Output size and cost",
      text: "A $k \\times k$ kernel fits into a row of $n$ pixels at $n - k + 1$ positions: the last one starts at column $n - k$. So the 5 × 5 input with a 3 × 3 kernel gives $5 - 3 + 1 = 3$ outputs per side, and the 7 × 7 picture of part 4 gives 5. The output always shrinks by $k - 1$; padding the border with zeros and taking larger steps (stride) control the size, the subject of E5.2. Each output costs $k^2$ multiplications, so a whole map costs $(n - k + 1)^2 k^2$: 81 here, 443,556 for a 224 × 224 picture with a 3 × 3 kernel, still tiny for a computer.",
      tex: ["n_{\\text{out}} = n - k + 1 = 5 - 3 + 1 = 3", "\\#\\text{mult} = (n - k + 1)^2 k^2 = 3^2 \\cdot 3^2 = 81"],
      html: tbl(["input", "kernel", "output", "multiplications"], [[5, 3], [7, 3], [32, 3], [32, 5], [224, 3], [224, 7]].map(function (r) { return [r[0] + " × " + r[0], r[1] + " × " + r[1], outSize(r[0], r[1]) + " × " + outSize(r[0], r[1]), mults(r[0], r[0], r[1]).toLocaleString("en-US")]; })),
      show: { top: {}, bot: { type: "sizes" }, legend: [] } });
    st.push({ phase: "z", title: "Why not a fully connected layer?",
      text: "A fully connected layer from the 25 input pixels to the 9 outputs needs $25 \\times 9 = 225$ weights, one for every input–output pair. The convolution uses 9. Two assumptions about pictures make this possible. <b>Locality</b>: each output depends only on a small neighbourhood (each $y$ below sees three inputs, not all five). <b>Weight sharing</b>: the same weights are used at every position (the same three colours repeat). For a 224 × 224 grey picture and a 222 × 222 output, a fully connected layer would need $224^2 \\times 222^2 \\approx 2.5$ billion weights; the 3 × 3 kernel still has 9. Fewer weights mean less memory, less data needed to learn them, and a detector that works everywhere instead of being learned separately for each position.",
      tex: ["\\text{fully connected: } 25 \\cdot 9 = 225, \\qquad \\text{convolution: } 3 \\cdot 3 = 9", "224^2 \\cdot 222^2 = 2{,}472{,}873{,}984 \\ \\text{weights}"],
      show: { top: {}, bot: { type: "fc" }, legend: [] } });
    var Yf = conv2dTrue(X5, S);
    st.push({ phase: "z", title: "Convolution or cross-correlation?",
      text: "In mathematics and signal processing, <i>convolution</i> rotates the kernel by 180° before sliding it; what we computed, without the flip, is called <b>cross-correlation</b>. Deep-learning libraries (PyTorch's <code>conv2d</code>, TensorFlow's <code>Conv2D</code>) compute cross-correlation and still call it convolution. For the Sobel kernel the flip turns $\\mathbf K$ into $-\\mathbf K$, so every output changes sign: $Y_{0,1} = -12$ instead of 12. For symmetric kernels such as the blur, sharpen and Laplacian kernels the flip changes nothing. In a network the kernel is learned, so if the flipped kernel were better, training would simply find it: the flip adds work but no power.",
      tex: ["(\\mathbf X * \\mathbf K)_{i,j} = \\sum_{a,b} X_{i+a,\\, j+b}\\, K_{2-a,\\, 2-b}", "\\text{Sobel: } \\operatorname{flip}(\\mathbf K) = -\\mathbf K", "\\mathbf X * \\mathbf K = -(\\mathbf X \\star \\mathbf K) = " + texM(Yf, function (v) { return f(v, 0); })],
      show: { top: { K: flip(S), Y: Yf, kLabel: "flip(K)", outLabel: "X * K", yfmt: function (v) { return f(v, 0); } }, bot: { type: "flip" }, legend: [[RED, "red: negative output"]] } });
    // ---------------- 4 · learning the kernel ----------------
    var H = lrSel === LR0 ? HIST0 : train(lrSel, TT), g0 = grad(H[0].K), K1 = H[1].K, last = H[H.length - 1], div2 = !isFinite(last.L) || last.L > H[0].L;
    st.push({ phase: "l", title: "A secret kernel",
      text: "Now turn the question around: given a picture and the feature map we want, can we <b>learn</b> the kernel? The input is a 7 × 7 picture with values 0–3 (made by a fixed random generator); the target $\\mathbf T$ (5 × 5) was made with a kernel we pretend not to know. We start from $\\mathbf K = \\mathbf 0$, which outputs all zeros, and measure the error with half the mean squared difference over the 25 outputs. At the start the loss is $\\sum T^2 / 50 = 291/50 = 5.82$.",
      tex: ["L(\\mathbf K) = \\frac{1}{2 \\cdot 25} \\sum_{i,j} \\big( (\\mathbf X \\star \\mathbf K)_{i,j} - T_{i,j} \\big)^2", "L(\\mathbf 0) = \\frac{291}{50} = " + f(H[0].L, 4)],
      show: { top: { X: X7, K: [[0, 0, 0], [0, 0, 0], [0, 0, 0]], Y: T7, kLabel: "K = ? (start 0)", outLabel: "target T (5 × 5)", inLabel: "input X (7 × 7)", yfmt: function (v) { return f(v, 0); } }, legend: [[BLUE, "target: positive"], [RED, "negative"]] } });
    st.push({ phase: "l", title: "The gradient is another cross-correlation",
      text: "Output $Y_{i,j}$ contains weight $K_{a,b}$ exactly once, multiplied by $X_{i+a, j+b}$. So the derivative of the loss with respect to $K_{a,b}$ adds up error × input over all 25 positions: it is the cross-correlation of the input with the error map $\\mathbf E = \\mathbf Y - \\mathbf T$, divided by 25. At $\\mathbf K = \\mathbf 0$ the error is $-\\mathbf T$. One step of gradient descent with learning rate $\\eta = " + lrSel + "$ moves every weight against its gradient; the loss falls from " + f(H[0].L, 4) + " to " + f(H[1].L, 4) + ". (E5.6 derives the full backward pass of a convolution.)",
      tex: ["\\frac{\\partial L}{\\partial K_{a,b}} = \\frac{1}{25} \\sum_{i,j} E_{i,j}\\, X_{i+a,\\, j+b} = \\frac{1}{25} (\\mathbf X \\star \\mathbf E)_{a,b}", "\\nabla L(\\mathbf 0) = " + texM(g0.G, function (v) { return f(v, 2); }), "\\mathbf K_1 = \\mathbf 0 - " + lrSel + " \\cdot \\nabla L(\\mathbf 0) = " + texM(K1, function (v) { return f(v, 3); })],
      show: { top: { X: X7, K: K1, Y: corr2d(X7, K1), kLabel: "K after 1 step", outLabel: "output Y (5 × 5)", inLabel: "input X (7 × 7)", yfmt: function (v) { return f(v, 1); } }, bot: { type: "curve", hist: H, lr: lrSel, marks: [1], diverge: div2 }, legend: [[BLUE, "below: loss"]] } });
    var lrBtns = '<div class="cv-btns"><span>learning rate η:</span>' + [0.02, 0.05, 0.1, 0.107, 0.11].map(function (v) { return '<button type="button" data-lr="' + v + '"' + (v === lrSel ? ' class="on"' : "") + ">" + v + "</button>"; }).join("") + "</div>";
    var at = function (t) { return H[Math.min(t, H.length - 1)]; };
    st.push({ phase: "l", title: "Training recovers the kernel",
      text: (div2 ? "With $\\eta = " + lrSel + "$ the steps are too large: the loss grows instead of falling (red curve). " : "With $\\eta = " + lrSel + "$ the loss falls from " + f(H[0].L, 4) + " to " + f(at(10).L, 4) + " after 10 steps, " + f(at(50).L, 6) + " after 50 and $" + fe(last.L, true) + "$ after " + TT + ". ") +
        "The weights after " + TT + " steps are shown on the left: " + (div2 ? "they have blown up." : "they are the secret kernel, the Sobel kernel, to four decimals. Nobody told the computer that the target came from an edge detector; it recovered it from one picture and its feature map.") +
        " How large may the step be? The loss is quadratic in $\\mathbf K$; gradient descent is stable only if $\\eta < 2/\\lambda_{\\max}$, where $\\lambda_{\\max} = " + f(LAMBDA_MAX, 3) + "$ is the largest eigenvalue of its curvature matrix, so $\\eta < " + f(2 / LAMBDA_MAX, 4) + "$. Try the buttons: 0.107 is just stable and creeps, 0.11 diverges.",
      tex: ["\\mathbf K_{" + TT + "} = " + texM(last.K, function (v) { return isFinite(v) && Math.abs(v) < 1e6 ? f(v, 4) : "\\infty"; }), "\\eta < \\frac{2}{\\lambda_{\\max}} = \\frac{2}{" + f(LAMBDA_MAX, 3) + "} = " + f(2 / LAMBDA_MAX, 4)],
      html: lrBtns + tbl(["step t", "loss L", "K₀₀", "K₁₀", "K₁₂"], [0, 1, 10, 50, 100, TT].map(function (t) { var q = at(t); return [t, fe(q.L), f(q.K[0][0], 4), f(q.K[1][0], 4), f(q.K[1][2], 4)]; })),
      show: { top: { X: X7, K: last.K.map(function (r) { return r.map(function (v) { return isFinite(v) && Math.abs(v) < 1e6 ? Math.round(v * 1e4) / 1e4 : NaN; }); }), Y: corr2d(X7, last.K), kLabel: "K after " + TT + " steps", outLabel: "output Y (5 × 5)", inLabel: "input X (7 × 7)", yfmt: function (v) { return isFinite(v) && Math.abs(v) < 1e5 ? f(v, 1) : "∞"; } }, bot: { type: "curve", hist: H, lr: lrSel, marks: [10, 50, 100], diverge: div2 }, legend: [[BLUE, "below: loss (log scale)"], [AMBER, "steps 10, 50, 100"]] } });
    st.push({ phase: "l", title: "The same thing in PyTorch",
      text: "A convolutional layer is exactly this: a set of kernels (and a bias) trained by gradient descent. In PyTorch, <code>nn.Conv2d(1, 1, kernel_size=3, bias=False)</code> holds one 3 × 3 kernel; calling it on a 1 × 1 × 7 × 7 tensor computes the 5 × 5 cross-correlation of part 1, and <code>loss.backward()</code> computes the gradient of the previous step. The interactive's numbers were checked against <code>torch.nn.functional.conv2d</code> and against a PyTorch training loop with the same learning rate. A real network has dozens of kernels per layer, several layers, and learns from thousands of pictures, but each kernel slides and learns as here.",
      html: '<pre class="cv-code">import torch, torch.nn as nn\n\nconv = nn.Conv2d(1, 1, kernel_size=3, bias=False)\nnn.init.zeros_(conv.weight)                      # start from K = 0\nopt = torch.optim.SGD(conv.parameters(), lr=0.1)\nx = torch.tensor(X7, dtype=torch.float32)[None, None]   # 1 x 1 x 7 x 7\nt = torch.tensor(T7, dtype=torch.float32)[None, None]   # 1 x 1 x 5 x 5\nfor step in range(200):\n    loss = 0.5 * ((conv(x) - t) ** 2).mean()\n    opt.zero_grad(); loss.backward(); opt.step()\nprint(conv.weight[0, 0])                       # the Sobel kernel</pre>',
      show: { top: { X: X7, K: HIST0[TT].K.map(function (r) { return r.map(function (v) { return Math.round(v * 1e4) / 1e4; }); }), Y: corr2d(X7, HIST0[TT].K), kLabel: "learned K", outLabel: "output Y (5 × 5)", inLabel: "input X (7 × 7)", yfmt: function (v) { return f(v, 1); } }, bot: { type: "maps" }, legend: [[INK, "below: kernels on a larger picture"]] } });
    return st;
  }

  var show = {};
  function draw() {
    drawTop(show.top || {});
    drawBot(show.bot);
    app.querySelector("#cv-legend").innerHTML = (show.legend || []).map(function (q) { return '<span><i style="background:' + q[0] + '"></i>' + q[1] + "</span>"; }).join("");
  }
  top.addEventListener("click", function (ev) {
    var c = ev.target.closest("[data-cell]"); if (!c) return;
    var p = c.getAttribute("data-cell").split(",").map(Number); pickCell = p; stepper.refresh();
  });
  card.addEventListener("click", function (ev) {
    var b;
    if ((b = ev.target.closest("[data-k]"))) { kerSel = b.getAttribute("data-k"); stepper.refresh(); return; }
    if ((b = ev.target.closest("[data-lr]"))) { lrSel = +b.getAttribute("data-lr"); stepper.refresh(); }
  });
  var stepper = Stepper({
    bar: app.querySelector("#cv-bar"), card: card,
    phases: [{ key: "s", label: "1 · Sliding the kernel" }, { key: "d", label: "2 · Kernels as detectors" }, { key: "z", label: "3 · Size, sharing, flip" }, { key: "l", label: "4 · Learning the kernel" }],
    getSteps: getSteps,
    onStep: function (i, s) { show = s.show || {}; draw(); },
    playMs: 7000,
  });

  /* ---------- "Try it yourself" ---------- */
  var cin = app.querySelector("#cv-in"), cout = app.querySelector("#cv-out"), kin = app.querySelector("#cv-kin");
  var TRY = { P: picture("shapes"), K: KERNELS.sobel.K.map(function (r) { return r.slice(); }), brush: 1, flip: false, ker: "sobel" };
  kin.innerHTML = [0, 1, 2].map(function (a) { return [0, 1, 2].map(function (b) { return '<input type="number" step="0.1" inputmode="decimal" data-a="' + a + '" data-b="' + b + '" aria-label="kernel weight row ' + a + ' column ' + b + '">'; }).join(""); }).join("");
  function fillKin() { Array.prototype.forEach.call(kin.querySelectorAll("input"), function (inp) { inp.value = +TRY.K[+inp.dataset.a][+inp.dataset.b].toFixed(4); }); }
  function paintIn() {
    var g = cin.getContext("2d"), c = cin.width / NP;
    for (var i = 0; i < NP; i++) for (var j = 0; j < NP; j++) { var v = Math.round(255 * TRY.P[i][j]); g.fillStyle = "rgb(" + v + "," + v + "," + v + ")"; g.fillRect(j * c, i * c, c, c); }
  }
  function solveTry() {
    var K = TRY.flip ? flip(TRY.K) : TRY.K, Y = corr2d(TRY.P, K), n = Y.length, g = cout.getContext("2d"), c = cout.width / n;
    var vmax = 0, mn = Infinity, mx = -Infinity;
    Y.forEach(function (r) { r.forEach(function (v) { vmax = Math.max(vmax, Math.abs(v)); mn = Math.min(mn, v); mx = Math.max(mx, v); }); });
    var neg = signedK(K);
    for (var i = 0; i < n; i++) for (var j = 0; j < n; j++) {
      var col;
      if (neg) col = div(Y[i][j], vmax);
      else { var v = Math.round(255 * Math.max(0, Math.min(1, Y[i][j] / Math.max(1, vmax)))); col = "rgb(" + v + "," + v + "," + v + ")"; }
      g.fillStyle = col; g.fillRect(j * c, i * c, c + 0.5, c + 0.5);
    }
    var Ys = corr2d(X5, K), sum = TRY.K.reduce(function (s, r) { return s + r.reduce(function (t, v) { return t + v; }, 0); }, 0);
    app.querySelector("#cv-stat").innerHTML = "Input 32 × 32, kernel 3 × 3 → feature map <b>" + n + " × " + n + "</b> (" + (n * n) + " outputs, " + (n * n * 9).toLocaleString("en-US") + " multiplications). Output range <b>" + f(mn, 3) + "</b> to <b>" + f(mx, 3) + "</b>. Sum of the kernel weights: <b>" + f(sum, 4) + "</b>" + (Math.abs(sum) < 1e-9 ? " (flat areas give 0)" : Math.abs(sum - 1) < 1e-9 ? " (flat areas keep their brightness)" : "") + "." +
      (TRY.flip ? " Flipped: this is the true convolution." : "") +
      '<div class="cv-small">Your kernel on the 5 × 5 example of the steps:</div>' +
      tbl(["", "column 0", "column 1", "column 2"], Ys.map(function (r, i) { return ["row " + i].concat(r.map(function (v) { return f(v, 3); })); }));
  }
  function setKer(key) { TRY.ker = key; TRY.K = KERNELS[key].K.map(function (r) { return r.slice(); }); fillKin(); markOn("data-ker", key); solveTry(); }
  function markOn(attr, val) { Array.prototype.forEach.call(app.querySelectorAll("[" + attr + "]"), function (b) { b.classList.toggle("on", b.getAttribute(attr) === String(val)); }); }
  kin.addEventListener("input", function (ev) { var t = ev.target; var v = parseFloat(t.value); TRY.K[+t.dataset.a][+t.dataset.b] = isFinite(v) ? v : 0; markOn("data-ker", ""); solveTry(); });
  app.querySelector("#cv-flip").addEventListener("change", function () { TRY.flip = this.checked; solveTry(); });
  Array.prototype.forEach.call(app.querySelectorAll("[data-pic]"), function (b) { b.addEventListener("click", function () { TRY.P = b.getAttribute("data-pic") === "blank" ? picture("none") : picture(b.getAttribute("data-pic")); markOn("data-pic", b.getAttribute("data-pic")); paintIn(); solveTry(); }); });
  Array.prototype.forEach.call(app.querySelectorAll("[data-brush]"), function (b) { b.addEventListener("click", function () { TRY.brush = +b.getAttribute("data-brush"); markOn("data-brush", b.getAttribute("data-brush")); }); });
  Array.prototype.forEach.call(app.querySelectorAll("[data-ker]"), function (b) { b.addEventListener("click", function () { setKer(b.getAttribute("data-ker")); }); });
  var drawing = false;
  function paintAt(ev) {
    var rc = cin.getBoundingClientRect(), x = (ev.clientX - rc.left) / rc.width * NP, y = (ev.clientY - rc.top) / rc.height * NP;
    var i0 = Math.floor(y), j0 = Math.floor(x), changed = false;
    for (var i = i0 - 1; i <= i0; i++) for (var j = j0 - 1; j <= j0; j++) if (i >= 0 && j >= 0 && i < NP && j < NP && TRY.P[i][j] !== TRY.brush) { TRY.P[i][j] = TRY.brush; changed = true; }
    if (changed) { paintIn(); solveTry(); }
  }
  cin.addEventListener("pointerdown", function (ev) { drawing = true; cin.setPointerCapture(ev.pointerId); paintAt(ev); ev.preventDefault(); });
  cin.addEventListener("pointermove", function (ev) { if (drawing) paintAt(ev); });
  cin.addEventListener("pointerup", function () { drawing = false; });
  cin.addEventListener("pointercancel", function () { drawing = false; });
  markOn("data-pic", "shapes"); setKer("sobel"); paintIn();

  window.ConvStepApi = { X5: X5, Y5: Y5, X7: X7, T7: T7, KERNELS: KERNELS, corr2d: corr2d, conv2dTrue: conv2dTrue, train: train, grad: grad, loss: loss,
    LAMBDA_MAX: LAMBDA_MAX, HIST0: HIST0, picture: picture, steps: function () { return getSteps(); }, stepper: function () { return stepper; } };
}
