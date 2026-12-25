/* Pooling and global average pooling, step by step. Part 1: a 6x6 feature map, max and average pooling by hand. Part 2: window,
 * stride and padding (minus infinity for max pooling), the output size, no parameters and little cost. Part 3: shifts: one pixel
 * changes some pooled values, two pixels shift the pooled map by exactly one cell, and what pooling throws away. Part 4: the
 * backward pass: max pooling routes the gradient to the winner, average pooling spreads it. Part 5: global average pooling, the
 * size of classifier heads, any input size, and training a GAP head against a flatten head on stripe pictures where the test
 * pictures are shifted by one pixel.
 * "Try it yourself": draw on a 16x16 picture, choose max or average, window, stride and padding, and shift the picture.
 * Self-written for the Hands-on AI & STEM Teaching Studio. Licence: MIT.
 * demo-builds/check_poolstep.py repeats every number with NumPy and PyTorch (max_pool2d, avg_pool2d, autograd, conv2d, a
 * PyTorch training loop). URL hash: #step=N.
 */
function PoolStepDemo() {
  "use strict";
  var app = document.getElementById("app");

  /* ---------- random numbers ---------- */
  function LCG(seed) { var s = seed >>> 0; return function () { s = (Math.imul(s, 1664525) + 1013904223) >>> 0; return s / 4294967296; }; }

  /* ---------- pooling ---------- */
  // a 6x6 feature map (for example the ReLU output of an edge detector), values 0..9, one clear maximum per 2x2 block
  var X = [[1, 3, 0, 0, 2, 1], [4, 8, 1, 0, 1, 0], [0, 2, 0, 5, 3, 1], [1, 0, 2, 9, 0, 0], [0, 1, 0, 0, 6, 2], [3, 0, 1, 0, 7, 4]];
  function outSize(n, p, s, q) { return Math.floor((n + 2 * (q || 0) - p) / s) + 1; }
  function pool(A, p, s, q, mode) {                      // mode "max" pads with -inf, "avg" with zeros (counted, as PyTorch's default)
    q = q || 0;
    var n = A.length, m = A[0].length, oh = outSize(n, p, s, q), ow = outSize(m, p, s, q), Y = [], arg = [];
    for (var i = 0; i < oh; i++) {
      var row = [], arow = [];
      for (var j = 0; j < ow; j++) {
        var best = -Infinity, bi = -1, bj = -1, sum = 0;
        for (var a = 0; a < p; a++) for (var b = 0; b < p; b++) {
          var r = i * s + a - q, c = j * s + b - q, inside = r >= 0 && r < n && c >= 0 && c < m, v = inside ? A[r][c] : (mode === "max" ? -Infinity : 0);
          sum += v; if (v > best) { best = v; bi = r; bj = c; }
        }
        row.push(mode === "max" ? best : sum / (p * p)); arow.push([bi, bj]);
      }
      Y.push(row); arg.push(arow);
    }
    return { Y: Y, arg: arg };
  }
  function shiftRight(A, k) { return A.map(function (r) { return r.map(function (v, j) { return j >= k ? r[j - k] : 0; }); }); }
  var MAX2 = pool(X, 2, 2, 0, "max"), AVG2 = pool(X, 2, 2, 0, "avg");
  var MAX3 = pool(X, 3, 2, 0, "max"), MAX3P = pool(X, 3, 2, 1, "max");
  var SH1 = shiftRight(X, 1), SH2 = shiftRight(X, 2);
  var MSH1 = pool(SH1, 2, 2, 0, "max"), MSH2 = pool(SH2, 2, 2, 0, "max");
  function same(A, B) { var n = 0; A.forEach(function (r, i) { r.forEach(function (v, j) { if (v === B[i][j]) n++; }); }); return n; }
  // backward pass: upstream gradient G (3x3) through 2x2 / stride 2 pooling
  var G = [[1, 2, 3], [4, 5, 6], [7, 8, 9]];
  function backMax(res, Gr, n) { var D = []; for (var i = 0; i < n; i++) { D.push([]); for (var j = 0; j < n; j++) D[i].push(0); } res.arg.forEach(function (r, i) { r.forEach(function (ij, j) { D[ij[0]][ij[1]] += Gr[i][j]; }); }); return D; }
  function backAvg(Gr, p, n) { var D = []; for (var i = 0; i < n; i++) { D.push([]); for (var j = 0; j < n; j++) D[i].push(Gr[Math.floor(i / p)][Math.floor(j / p)] / (p * p)); } return D; }
  var DMAX = backMax(MAX2, G, 6), DAVG = backAvg(G, 2, 6);

  /* ---------- stripe pictures and their feature maps ---------- */
  // 8x8 pictures, background noise 0..0.3; class 0 = horizontal stripes (bright rows), class 1 = vertical stripes (bright columns),
  // every second line from the parity p, over a random span. Training pictures: parity 0. Test pictures: parity 1 (shifted by one pixel).
  var IMGS = (function () {
    var r = LCG(3), out = [];
    [0, 1].forEach(function (par) {
      [0, 1].forEach(function (cls) {
        for (var k = 0; k < 20; k++) {
          var I = []; for (var i = 0; i < 8; i++) { var row = []; for (var j = 0; j < 8; j++) row.push(r() * 0.3); I.push(row); }
          var a = Math.floor(r() * 4), L = Math.min(3 + Math.floor(r() * (6 - a)), 8 - a);
          for (var line = par; line < 8; line += 2) for (var t = a; t < a + L; t++) { if (cls === 0) I[line][t] = 1; else I[t][line] = 1; }
          out.push({ I: I, y: cls, par: par, a: a, L: L });
        }
      });
    });
    return out;
  })();
  // two fixed detectors: three bright pixels in a row (1x3 kernel of ones) or in a column (3x1), bias -2.4, ReLU
  function detect(I) {
    var n = I.length, m = I[0].length, Hm = [], Vm = [];
    for (var i = 0; i < n; i++) { var r = []; for (var j = 0; j + 2 < m; j++) r.push(Math.max(0, I[i][j] + I[i][j + 1] + I[i][j + 2] - 2.4)); Hm.push(r); }
    for (i = 0; i + 2 < n; i++) { var rv = []; for (j = 0; j < m; j++) rv.push(Math.max(0, I[i][j] + I[i + 1][j] + I[i + 2][j] - 2.4)); Vm.push(rv); }
    return { H: Hm, V: Vm };
  }
  function mean(M) { var s = 0, k = 0; M.forEach(function (r) { r.forEach(function (v) { s += v; k++; }); }); return s / k; }
  function flatten(F) { return [].concat.apply([], F.H).concat([].concat.apply([], F.V)); }
  IMGS.forEach(function (o) { o.F = detect(o.I); o.gap = [mean(o.F.H), mean(o.F.V)]; o.flat = flatten(o.F); });
  var TRAIN = IMGS.filter(function (o) { return o.par === 0; }), TEST = IMGS.filter(function (o) { return o.par === 1; });
  function sigmoid(z) { return 1 / (1 + Math.exp(-z)); }
  function trainHead(kind, lr, T) {                    // logistic regression on the pooled (gap) or flattened features, from zero
    var d = kind === "gap" ? 2 : TRAIN[0].flat.length, w = [], b = 0, hist = [];
    for (var q = 0; q < d; q++) w.push(0);
    function phi(o) { return kind === "gap" ? o.gap : o.flat; }
    function evalSet(S) {
      var L = 0, acc = 0;
      S.forEach(function (o) { var x = phi(o), z = b; for (var q = 0; q < d; q++) z += w[q] * x[q]; var p = sigmoid(z); L -= o.y ? Math.log(p + 1e-12) : Math.log(1 - p + 1e-12); if ((z > 0 ? 1 : 0) === o.y) acc++; });
      return { L: L / S.length, acc: acc / S.length };
    }
    for (var t = 0; t <= T; t++) {
      var tr = evalSet(TRAIN), te = evalSet(TEST);
      hist.push({ t: t, L: tr.L, acc: tr.acc, Lte: te.L, accte: te.acc });
      if (t === T) break;
      var gw = []; for (q = 0; q < d; q++) gw.push(0); var gb = 0;
      TRAIN.forEach(function (o) { var x = phi(o), z = b; for (var q = 0; q < d; q++) z += w[q] * x[q]; var e = sigmoid(z) - o.y; for (q = 0; q < d; q++) gw[q] += e * x[q] / TRAIN.length; gb += e / TRAIN.length; });
      for (q = 0; q < d; q++) w[q] -= lr * gw[q];
      b -= lr * gb;
    }
    return { w: w.slice(), b: b, hist: hist };
  }
  var LRS = [2, 5, 10], TT = 200, RUNS = {};
  ["gap", "flat"].forEach(function (k) { LRS.forEach(function (lr) { RUNS[k + lr] = trainHead(k, lr, TT); }); });
  // a bigger picture: 12x12 horizontal stripes on noise, for "any input size"
  var BIG = (function () { var r = LCG(9), I = []; for (var i = 0; i < 12; i++) { var row = []; for (var j = 0; j < 12; j++) row.push(r() * 0.3); I.push(row); } for (var l = 0; l < 12; l += 2) for (var t = 2; t < 10; t++) I[l][t] = 1; return I; })();
  var BIGF = detect(BIG), BIGGAP = [mean(BIGF.H), mean(BIGF.V)];
  // classifier heads
  var HEADS = [
    ["VGG-16: flatten 512·7·7 → 4096 → 4096 → 1000", (25088 + 1) * 4096 + (4096 + 1) * 4096 + (4096 + 1) * 1000],
    ["flatten 512·7·7 → 1000 directly", (25088 + 1) * 1000],
    ["GAP 512 → 1000", (512 + 1) * 1000],
    ["ResNet-50: GAP 2048 → 1000", (2048 + 1) * 1000],
    ["our stripes: flatten 96 → 1", 96 + 1],
    ["our stripes: GAP 2 → 1", 2 + 1],
  ];

  /* ---------- formatting ---------- */
  function f(v, k) {
    if (v === -Infinity) return "−∞";
    if (!isFinite(v)) return "–";
    if (Math.abs(v) < 5e-13) return "0";
    var s = v.toFixed(k == null ? 4 : k);
    if (s.indexOf(".") >= 0) s = s.replace(/0+$/, "").replace(/\.$/, "");
    if (s === "-0") s = "0";
    return s;
  }
  function fe(v) { if (v !== 0 && Math.abs(v) < 1e-3) { var e = Math.floor(Math.log10(Math.abs(v))); return f(v / Math.pow(10, e), 1) + "e" + e; } return f(v, 4); }
  function big(v) { return v.toLocaleString("en-US"); }
  function texBig(v) { return big(v).replace(/,/g, "{,}"); }
  function texM(M, fmt) { return "\\begin{bmatrix}" + M.map(function (r) { return r.map(fmt || function (v) { return f(v, 2); }).join(" & "); }).join(" \\\\ ") + "\\end{bmatrix}"; }
  function tbl(cols, rows) {
    return '<div class="st-wrap"><table class="st-tbl"><tr>' + cols.map(function (c) { return "<th>" + c + "</th>"; }).join("") + "</tr>" +
      rows.map(function (r) { return "<tr>" + r.map(function (c) { return "<td>" + c + "</td>"; }).join("") + "</tr>"; }).join("") + "</table></div>";
  }

  /* ---------- layout ---------- */
  var INK = "#1f2933", MUTED = "#7b8794", RED = "#b42318", BLUE = "#1d4ed8", GREEN = "#16a34a", AMBER = "#d97706", PURPLE = "#7c3aed";
  app.innerHTML =
    '<div id="pl-bar"></div>' +
    '<div class="pl-main">' +
    '  <div class="pl-plotbox"><svg id="pl-top" viewBox="0 0 460 300" role="img" aria-label="Feature maps and pooled outputs"></svg>' +
    '    <div class="st-legend" id="pl-legend"></div>' +
    '    <svg id="pl-bot" viewBox="0 0 460 210" class="pl-bot" role="img" aria-label="Second picture"></svg></div>' +
    '  <div class="pl-exp"><div id="pl-card"></div></div>' +
    '</div>' +
    '<div class="st-sec"><h2>Try it yourself</h2>' +
    '  <p>Draw on the 16 × 16 picture (click or drag; drawing on a bright pixel erases it), or pick one. Choose max or average pooling, the window, the stride and the padding, and shift the picture with the arrows: the pooled map and the statistics below update, including how many pooled values the last shift left unchanged.</p>' +
    '  <div class="s2d-row"><span class="s2d-label">picture</span>' + [["letter", "letter L"], ["dots", "dots"], ["stripes", "stripes"], ["noise", "noise"], ["clear", "clear"]].map(function (p) { return '<button type="button" data-pic="' + p[0] + '">' + p[1] + "</button>"; }).join("") + "</div>" +
    '  <div class="s2d-row"><span class="s2d-label">pooling</span><button type="button" data-mode="max">max</button><button type="button" data-mode="avg">average</button>' +
    '    <span class="s2d-label pl-gap">window</span>' + [2, 3, 4].map(function (v) { return '<button type="button" data-p="' + v + '">' + v + "</button>"; }).join("") + "</div>" +
    '  <div class="s2d-row"><span class="s2d-label">stride</span>' + [1, 2, 3, 4].map(function (v) { return '<button type="button" data-s="' + v + '">' + v + "</button>"; }).join("") +
    '    <span class="s2d-label pl-gap">padding</span>' + [0, 1].map(function (v) { return '<button type="button" data-q="' + v + '">' + v + "</button>"; }).join("") + "</div>" +
    '  <div class="s2d-row"><span class="s2d-label">shift</span>' + [["l", "←"], ["r", "→"], ["u", "↑"], ["d", "↓"]].map(function (p) { return '<button type="button" data-shift="' + p[0] + '" aria-label="shift ' + p[0] + '">' + p[1] + "</button>"; }).join("") + "</div>" +
    '  <div class="pl-try">' +
    '    <div><div class="pl-cap">input 16 × 16</div><canvas id="pl-in" width="16" height="16"></canvas></div>' +
    '    <div><div class="pl-cap" id="pl-outcap">pooled</div><canvas id="pl-out" width="8" height="8"></canvas></div>' +
    "  </div>" +
    '  <div class="s2d-stats" id="pl-stat"></div></div>';
  var top = app.querySelector("#pl-top"), bot = app.querySelector("#pl-bot"), card = app.querySelector("#pl-card");
  var NS = "http://www.w3.org/2000/svg";
  function el(tag, at, parent) { var e = document.createElementNS(NS, tag); for (var k in at) e.setAttribute(k, at[k]); parent.appendChild(e); return e; }
  function txt(x, y, s, at, parent) { var t = el("text", Object.assign({ x: x, y: y }, at || {}), parent); t.textContent = s; return t; }
  function clear(s) { while (s.firstChild) s.removeChild(s.firstChild); }
  function heat(v, vmax) {                               // 0 = white, vmax = dark blue
    var t = Math.max(0, Math.min(1, v / (vmax || 9)));
    return "rgb(" + Math.round(255 - 205 * t) + "," + Math.round(255 - 160 * t) + "," + Math.round(255 - 60 * t) + ")";
  }
  function div(v, vmax) {
    var t = Math.max(-1, Math.min(1, v / (vmax || 1)));
    if (t >= 0) return "rgb(" + Math.round(255 - 196 * t) + "," + Math.round(255 - 140 * t) + "," + Math.round(255 - 20 * t) + ")";
    return "rgb(" + Math.round(255 - 35 * -t) + "," + Math.round(255 - 190 * -t) + "," + Math.round(255 - 190 * -t) + ")";
  }
  function grey(v) { var g = Math.round(255 * (1 - Math.max(0, Math.min(1, v)))); return "rgb(" + g + "," + g + "," + g + ")"; }
  function inkOn(fill) { if (fill.charAt(0) === "#") return INK; var m = fill.match(/\d+/g); return m && (0.3 * m[0] + 0.55 * m[1] + 0.15 * m[2]) < 140 ? "#fff" : INK; }
  function cells(svg, M, x0, y0, c, o) {
    o = o || {};
    for (var i = 0; i < M.length; i++) for (var j = 0; j < M[0].length; j++) {
      var v = M[i][j], fill = o.fill ? o.fill(i, j, v) : heat(v, o.vmax), hl = o.hl && o.hl(i, j);
      el("rect", { x: x0 + j * c, y: y0 + i * c, width: c, height: c, fill: fill, stroke: hl ? (o.hlc || AMBER) : "#9aa5b1", "stroke-width": hl ? 2.6 : 0.7 }, svg);
      if (o.fmt !== null) txt(x0 + j * c + c / 2, y0 + i * c + c / 2 + (o.size || 12) * 0.36, o.fmt ? o.fmt(v) : f(v, 2), { "text-anchor": "middle", "font-size": o.size || 12, fill: inkOn(fill), "font-weight": o.bold ? 700 : 400 }, svg);
    }
    (o.wins || []).forEach(function (w) { el("rect", { x: x0 + w[1] * c, y: y0 + w[0] * c, width: w[2] * c, height: w[2] * c, fill: "none", stroke: w[3] || AMBER, "stroke-width": 3, rx: 2, "stroke-dasharray": w[4] || "" }, svg); });
  }
  function title(s, y, svg) { txt(10, y, s, { "font-size": 12.5, fill: INK, "font-weight": 700 }, svg || top); }
  function label(x, y, s, col, svg) { txt(x, y, s, { "font-size": 11.5, fill: col || INK, "font-weight": 700 }, svg || top); }

  /* ---------- the main picture ---------- */
  function drawTop(t) {
    clear(top);
    var mode = t.mode;
    if (mode === "map") {                                // the 6x6 map, one window, the pooled output(s)
      var c = 38, h = 40 + 6 * c + 30, res = t.res || MAX2, n = t.pad ? 6 + 2 * t.pad : 6, cc = t.pad ? 30 : c;
      var A = X;
      if (t.pad) { A = []; for (var i = 0; i < n; i++) { A.push([]); for (var j = 0; j < n; j++) { var r = i - t.pad, q = j - t.pad; A[i].push(r >= 0 && r < 6 && q >= 0 && q < 6 ? X[r][q] : -Infinity); } } }
      top.setAttribute("viewBox", "0 0 460 " + (40 + n * cc + (t.note ? 36 : 12)));
      title(t.title || "feature map X (6 × 6)", 22);
      cells(top, A, 10, 36, cc, { vmax: 9, size: 13, fill: function (i, j, v) { return v === -Infinity ? "#f1f5f9" : heat(v, 9); }, fmt: function (v) { return f(v, 0); },
        wins: t.win ? [[t.win[0], t.win[1], t.win[2]]] : [], hl: t.arg ? function (i, j) { return t.arg.some(function (a) { return a[0] === i && a[1] === j; }); } : null, hlc: RED });
      var x0 = 10 + n * cc + 26, ob = 0;
      (t.outs || [[res, "max pooling"]]).forEach(function (o, k) {
        var R = o[0], co = R.Y.length > 2 ? 36 : 44, y0 = 36 + k * (R.Y.length * co + 46);
        ob = Math.max(ob, y0 + R.Y.length * co + 12);
        label(x0, y0 - 8, o[1], o[2] || BLUE);
        cells(top, R.Y, x0, y0, co, { vmax: 9, size: 13, bold: true, fmt: function (v) { return f(v, 2); }, hl: t.cell ? function (i, j) { return i === t.cell[0] && j === t.cell[1]; } : null });
      });
      if (ob > 40 + n * cc + (t.note ? 36 : 12)) top.setAttribute("viewBox", "0 0 460 " + ob);
      if (t.note) txt(10, 36 + n * cc + 24, t.note, { "font-size": 11.5, fill: MUTED }, top);
      return;
    }
    if (mode === "shift") {                              // X and the shifted X, both pooled; unchanged pooled values in green
      var S = t.k === 2 ? SH2 : SH1, MS = t.k === 2 ? MSH2 : MSH1, c2 = 26;
      top.setAttribute("viewBox", "0 0 460 364");
      title("shift the map " + t.k + " pixel" + (t.k > 1 ? "s" : "") + " to the right", 20);
      label(10, 44, "X", INK); label(240, 44, "X shifted by " + t.k, INK);
      cells(top, X, 10, 52, c2, { vmax: 9, size: 11, fmt: function (v) { return f(v, 0); } });
      cells(top, S, 240, 52, c2, { vmax: 9, size: 11, fmt: function (v) { return f(v, 0); }, hl: function (i, j) { return j < t.k; }, hlc: MUTED });
      label(10, 228, "max pool 2 × 2, stride 2", BLUE); label(240, 228, "max pool of the shifted map", BLUE);
      cells(top, MAX2.Y, 10, 236, 30, { vmax: 9, size: 12, bold: true, fmt: function (v) { return f(v, 0); } });
      cells(top, MS.Y, 240, 236, 30, { vmax: 9, size: 12, bold: true, fmt: function (v) { return f(v, 0); },
        hl: function (i, j) { return t.k === 2 ? (j > 0 && MS.Y[i][j] === MAX2.Y[i][j - 1]) : MS.Y[i][j] === MAX2.Y[i][j]; }, hlc: GREEN });
      txt(240, 352, t.k === 2 ? "= pool(X), moved one cell to the right" : same(MAX2.Y, MS.Y) + " of 9 pooled values unchanged", { "font-size": 11.5, fill: GREEN, "font-weight": 700 }, top);
      return;
    }
    if (mode === "grad") {                               // the backward pass of 2x2 pooling
      var c3 = 30, D = t.kind === "max" ? DMAX : DAVG;
      top.setAttribute("viewBox", "0 0 460 410");
      title(t.kind === "max" ? "backward through max pooling" : "backward through average pooling", 20);
      label(10, 44, "forward: X and its windows", INK);
      cells(top, X, 10, 52, c3, { vmax: 9, size: 12, fmt: function (v) { return f(v, 0); }, hl: t.kind === "max" ? function (i, j) { return MAX2.arg.some(function (r) { return r.some(function (a) { return a[0] === i && a[1] === j; }); }); } : null, hlc: RED,
        wins: [0, 1, 2].reduce(function (s, i) { return s.concat([0, 1, 2].map(function (j) { return [2 * i, 2 * j, 2, "#9aa5b1", "3 3"]; })); }, []) });
      label(250, 44, "upstream gradient ∂L/∂Y", INK);
      cells(top, G, 250, 52, 40, { fill: function () { return "#fff1d6"; }, size: 13, fmt: function (v) { return f(v, 0); } });
      label(10, 260, "∂L/∂X", t.kind === "max" ? RED : BLUE);
      cells(top, D, 10, 268, c3 - 7, { fill: function (i, j, v) { return v ? div(v, 9) : "#fff"; }, size: 10.5, fmt: function (v) { return f(v, 2); }, bold: true });
      txt(180, 300, t.kind === "max" ? "each window's gradient goes" : "each window's gradient is", { "font-size": 11.5, fill: INK }, top);
      txt(180, 318, t.kind === "max" ? "to its winner only (red frames);" : "split evenly over its 4 inputs:", { "font-size": 11.5, fill: INK }, top);
      txt(180, 336, t.kind === "max" ? "the other 27 inputs get 0" : "1/4 each", { "font-size": 11.5, fill: INK }, top);
      txt(180, 366, "sum of ∂L/∂X = 45 = sum of ∂L/∂Y", { "font-size": 11.5, fill: GREEN, "font-weight": 700 }, top);
      return;
    }
    if (mode === "gap") {                                // a stripe picture, its two feature maps, the two averages
      var o = t.img || TRAIN[0], c4 = 13;
      top.setAttribute("viewBox", "0 0 460 260");
      title("global average pooling: one number per channel", 20);
      label(10, 46, "picture 8 × 8", INK);
      cells(top, o.I, 10, 54, c4, { fill: function (i, j, v) { return grey(v); }, fmt: null });
      txt(134, 110, "→", { "font-size": 22, fill: INK }, top);
      label(160, 46, "H: rows of 3 (8 × 6)", PURPLE); label(160, 160, "V: columns of 3 (6 × 8)", PURPLE);
      cells(top, o.F.H, 160, 54, 11, { vmax: 0.6, fmt: null }); cells(top, o.F.V, 160, 168, 11, { vmax: 0.6, fmt: null });
      txt(268, 100, "→ mean", { "font-size": 12, fill: INK }, top); txt(268, 214, "→ mean", { "font-size": 12, fill: INK }, top);
      label(330, 100, "g_H = " + f(o.gap[0], 4), BLUE); label(330, 214, "g_V = " + f(o.gap[1], 4), BLUE);
      txt(10, 196, o.y ? "vertical stripes" : "horizontal stripes", { "font-size": 11.5, fill: MUTED }, top);
      txt(10, 214, "2 channels × 48 values", { "font-size": 11.5, fill: MUTED }, top);
      txt(10, 232, "→ 2 numbers", { "font-size": 11.5, fill: MUTED }, top);
      return;
    }
    if (mode === "big") {
      top.setAttribute("viewBox", "0 0 460 250");
      title("any input size: GAP always gives 2 numbers", 20);
      label(10, 46, "8 × 8 picture", INK); cells(top, TRAIN[0].I, 10, 54, 13, { fill: function (i, j, v) { return grey(v); }, fmt: null });
      label(150, 46, "12 × 12 picture", INK); cells(top, BIG, 150, 54, 13, { fill: function (i, j, v) { return grey(v); }, fmt: null });
      txt(10, 182, "96 map values", { "font-size": 11, fill: MUTED }, top);
      txt(10, 200, "GAP: (" + f(TRAIN[0].gap[0], 3) + ", " + f(TRAIN[0].gap[1], 3) + ")", { "font-size": 11.5, fill: BLUE, "font-weight": 700 }, top);
      txt(150, 226, "240 map values", { "font-size": 11, fill: MUTED }, top);
      txt(150, 242, "GAP: (" + f(BIGGAP[0], 3) + ", " + f(BIGGAP[1], 3) + ")", { "font-size": 11.5, fill: BLUE, "font-weight": 700 }, top);
      txt(330, 90, "flatten head:", { "font-size": 11.5, fill: RED, "font-weight": 700 }, top);
      txt(330, 108, "needs exactly 96", { "font-size": 11, fill: INK }, top);
      txt(330, 124, "inputs → fails", { "font-size": 11, fill: INK }, top);
      txt(330, 150, "GAP head:", { "font-size": 11.5, fill: GREEN, "font-weight": 700 }, top);
      txt(330, 168, "2 inputs for any", { "font-size": 11, fill: INK }, top);
      txt(330, 184, "picture size", { "font-size": 11, fill: INK }, top);
      return;
    }
    if (mode === "learn") {                              // training and test pictures with predictions; the head's weights
      var run = RUNS[t.key], kind = t.key.indexOf("gap") === 0 ? "gap" : "flat";
      top.setAttribute("viewBox", "0 0 460 " + (kind === "flat" ? 330 : 250));
      title(kind === "gap" ? "GAP head: s = w_H g_H + w_V g_V + b" : "flatten head: s = w · (96 map values) + b", 20);
      function score(o) { var x = kind === "gap" ? o.gap : o.flat, z = run.b; for (var q = 0; q < x.length; q++) z += run.w[q] * x[q]; return z; }
      [["training (stripes on even lines)", TRAIN, 10], ["test (shifted by one pixel)", TEST, 240]].forEach(function (S) {
        label(S[2], 44, S[0], INK);
        [0, 1, 20, 21].forEach(function (k, m) {
          var o = S[1][k], x0 = S[2] + m * 54, ok = (score(o) > 0 ? 1 : 0) === o.y;
          cells(top, o.I, x0, 52, 6, { fill: function (i, j, v) { return grey(v); }, fmt: null });
          txt(x0 + 24, 116, (score(o) > 0 ? "V" : "H") + (ok ? " ✓" : " ✗"), { "text-anchor": "middle", "font-size": 12, fill: ok ? GREEN : RED, "font-weight": 700 }, top);
        });
        var h = run.hist[TT];
        txt(S[2], 140, "accuracy " + Math.round(100 * (S[1] === TRAIN ? h.acc : h.accte)) + " % of " + S[1].length, { "font-size": 11.5, fill: (S[1] === TRAIN ? h.acc : h.accte) === 1 ? GREEN : RED, "font-weight": 700 }, top);
      });
      if (kind === "gap") {
        label(10, 180, "learned: w_H = " + f(run.w[0], 3) + ", w_V = " + f(run.w[1], 3) + ", b = " + f(run.b, 3), BLUE);
        txt(10, 202, "3 parameters; a picture is \"vertical\" when its V channel", { "font-size": 11.5, fill: INK }, top);
        txt(10, 220, "averages higher than its H channel — wherever the stripes are", { "font-size": 11.5, fill: INK }, top);
      } else {
        var wm = Math.max.apply(null, run.w.map(Math.abs)) || 1, WH = [], WV = [];
        for (var i = 0; i < 8; i++) WH.push(run.w.slice(i * 6, i * 6 + 6));
        for (i = 0; i < 6; i++) WV.push(run.w.slice(48 + i * 8, 48 + i * 8 + 8));
        label(10, 172, "w on H (8 × 6)", PURPLE); label(170, 172, "w on V (6 × 8)", PURPLE);
        cells(top, WH, 10, 180, 15, { fill: function (i, j, v) { return Math.abs(v) < 1e-12 ? "#f1f5f9" : div(v, wm); }, fmt: null });
        cells(top, WV, 170, 180, 15, { fill: function (i, j, v) { return Math.abs(v) < 1e-12 ? "#f1f5f9" : div(v, wm); }, fmt: null });
        var zeros = run.w.filter(function (v) { return Math.abs(v) < 1e-12; }).length;
        txt(310, 196, zeros + " of 96 weights", { "font-size": 11.5, fill: RED, "font-weight": 700 }, top);
        txt(310, 214, "never moved (grey):", { "font-size": 11.5, fill: RED, "font-weight": 700 }, top);
        txt(310, 232, "odd lines are always", { "font-size": 11, fill: INK }, top);
        txt(310, 248, "dark in training", { "font-size": 11, fill: INK }, top);
        txt(10, 318, "b = " + f(run.b, 3) + "; blue = positive weight (votes V), red = negative (votes H)", { "font-size": 11, fill: MUTED }, top);
      }
      return;
    }
  }

  /* ---------- the second picture ---------- */
  function drawBot(b) {
    clear(bot);
    if (!b) { bot.style.display = "none"; return; }
    bot.style.display = "";
    bot.setAttribute("viewBox", "0 0 460 210");
    if (b.type === "curve") {
      var A = { l: 54, r: 444, t: 14, b: 172 }, y0 = 1e-3, y1 = 1;
      A.X = function (v) { return A.l + v / TT * (A.r - A.l); };
      A.Y = function (v) { return A.b - (Math.log10(Math.max(y0, Math.min(y1, v))) - Math.log10(y0)) / (Math.log10(y1) - Math.log10(y0)) * (A.b - A.t); };
      el("line", { x1: A.l, x2: A.r, y1: A.b, y2: A.b, stroke: MUTED }, bot); el("line", { x1: A.l, x2: A.l, y1: A.t, y2: A.b, stroke: MUTED }, bot);
      [0, 50, 100, 150, 200].forEach(function (v) { txt(A.X(v), A.b + 16, String(v), { "text-anchor": "middle", "font-size": 10.5, fill: MUTED }, bot); });
      [1e-3, 1e-2, 1e-1, 1].forEach(function (v) { el("line", { x1: A.l, x2: A.r, y1: A.Y(v), y2: A.Y(v), stroke: "#eef0f2" }, bot); txt(A.l - 6, A.Y(v) + 4, String(v), { "text-anchor": "end", "font-size": 10.5, fill: MUTED }, bot); });
      txt((A.l + A.r) / 2, 204, "gradient-descent step", { "text-anchor": "middle", "font-size": 11.5, fill: INK }, bot);
      var yy = txt(14, 93, "training loss (log)", { "text-anchor": "middle", "font-size": 11, fill: INK }, bot); yy.setAttribute("transform", "rotate(-90 14 93)");
      Object.keys(RUNS).forEach(function (k) {
        var on = k === b.key, col = k.indexOf("gap") === 0 ? BLUE : RED;
        var d = RUNS[k].hist.map(function (q, i) { return (i ? "L" : "M") + A.X(q.t).toFixed(1) + "," + A.Y(q.L).toFixed(1); }).join(" ");
        el("path", { d: d, fill: "none", stroke: on ? col : "#d5dae0", "stroke-width": on ? 2.8 : 1.2 }, bot);
      });
      txt(A.r - 4, A.t + 12, (b.key.indexOf("gap") === 0 ? "GAP head" : "flatten head") + ", η = " + b.key.replace(/\D+/, ""), { "text-anchor": "end", "font-size": 11.5, fill: b.key.indexOf("gap") === 0 ? BLUE : RED, "font-weight": 700, class: "pl-lab" }, bot);
    } else if (b.type === "heads") {                     // parameter counts of classifier heads, log bars
      txt(10, 18, "parameters of the classifier head (log scale)", { "font-size": 11.5, fill: INK, "font-weight": 700 }, bot);
      HEADS.forEach(function (h, k) {
        var y = 36 + k * 28, w = 230 * Math.log10(h[1]) / Math.log10(HEADS[0][1]);
        el("rect", { x: 10, y: y, width: w, height: 16, fill: h[0].indexOf("GAP") >= 0 ? BLUE : "#cbd2d9" }, bot);
        txt(16 + w, y + 13, big(h[1]), { "font-size": 10.5, fill: INK, "font-weight": 700 }, bot);
        txt(330, y + 13, ["VGG-16 (3 layers)", "flatten → 1000", "GAP → 1000", "ResNet-50", "our flatten", "our GAP"][k], { "font-size": 10.5, fill: MUTED }, bot);
      });
      bot.setAttribute("viewBox", "0 0 460 " + (40 + HEADS.length * 28));
    } else if (b.type === "cost") {                      // pooling versus a convolution on the same map
      txt(10, 18, "64 channels, 56 × 56 → 28 × 28", { "font-size": 11.5, fill: INK, "font-weight": 700 }, bot);
      var rows = [["3 × 3 conv 64 → 64, stride 2", 28 * 28 * 64 * 64 * 9, 64 * (64 * 9 + 1)], ["2 × 2 max pool, stride 2", 28 * 28 * 64 * 3, 0]];
      rows.forEach(function (r, k) {
        var y = 48 + k * 56, w = 300 * Math.log10(r[1]) / Math.log10(rows[0][1]);
        el("rect", { x: 10, y: y, width: w, height: 18, fill: k ? BLUE : "#cbd2d9" }, bot);
        txt(10, y - 6, r[0], { "font-size": 11, fill: INK }, bot);
        txt(16 + w, y + 14, big(r[1]) + (k ? " comparisons" : " MACs"), { "font-size": 10.5, fill: INK, "font-weight": 700 }, bot);
        txt(10, y + 34, big(r[2]) + " parameters", { "font-size": 10.5, fill: k ? GREEN : MUTED }, bot);
      });
      bot.setAttribute("viewBox", "0 0 460 182");
    }
  }

  /* ---------- the steps ---------- */
  var cellSel = [0, 0], headSel = "gap", lrSel = 10;
  function winVals(i, j, p, s) { var v = []; for (var a = 0; a < p; a++) for (var b = 0; b < p; b++) v.push(X[i * s + a][j * s + b]); return v; }
  function getSteps() {
    var st = [];
    // ---------------- 1 · pooling ----------------
    st.push({ phase: "a", title: "A feature map, and why shrink it",
      text: "A convolution layer produces feature maps: grids that say how strongly a pattern was found at every position. Ours is a 6 × 6 map with values 0–9, as a ReLU after an edge detector would give: mostly small numbers with a few strong responses (8, 9, 7). Two questions follow. The exact pixel of a response rarely matters (an edge one pixel to the right is the same edge), and deeper layers should see larger parts of the picture at a lower cost. <b>Pooling</b> answers both: slide a small window over the map like a convolution, but with no weights — report the largest value (max pooling) or the mean (average pooling) of each window.",
      tex: ["\\mathbf X = " + texM(X, function (v) { return f(v, 0); })],
      show: { top: { mode: "map", outs: [], title: "feature map X (6 × 6), values 0–9" }, legend: [[BLUE, "darker = stronger response"]] } });
    var w0 = winVals(0, 0, 2, 2);
    st.push({ phase: "a", title: "Max pooling by hand",
      text: "With a 2 × 2 window and stride 2 the windows tile the map without overlap: rows 0–1 × columns 0–1, then columns 2–3, then 4–5, and so on. The first window holds 1, 3, 4, 8, so the first output is $\\max(1, 3, 4, 8) = 8$. <b>Tap any output cell</b> to see its window. Nine windows give a 3 × 3 output: each side halves and three quarters of the numbers are dropped. The strong responses 8, 9 and 7 all survive; only the weaker numbers around them are lost.",
      tex: ["Y_{i,j} = \\max_{0 \\le a,b < 2} X_{2i + a,\\, 2j + b}", "Y_{0,0} = \\max(" + w0.join(", ") + ") = " + Math.max.apply(null, w0), "Y_{" + cellSel[0] + "," + cellSel[1] + "} = \\max(" + winVals(cellSel[0], cellSel[1], 2, 2).join(", ") + ") = " + f(MAX2.Y[cellSel[0]][cellSel[1]], 0)],
      show: { top: { mode: "map", res: MAX2, win: [2 * cellSel[0], 2 * cellSel[1], 2], cell: cellSel, tap: true }, legend: [[AMBER, "tap an output cell"]] } });
    st.push({ phase: "a", title: "Average pooling",
      text: "Average pooling reports the mean of each window instead: $(1 + 3 + 4 + 8)/4 = 4$. Where a window holds one strong response among weak ones (8 among 1, 3, 4), max keeps the peak and average dilutes it; where a window is uniformly weak, both are small. Max pooling asks \"is the pattern somewhere in this window?\", average pooling asks \"how much of the pattern is in this window?\". Max is the usual choice inside CNNs (LeNet used average, AlexNet and VGG max); average returns at the very end of modern networks, as global average pooling (part 5).",
      tex: ["Y^{\\text{avg}}_{i,j} = \\frac14 \\sum_{a,b=0}^{1} X_{2i + a,\\, 2j + b}", "Y^{\\text{avg}}_{0,0} = \\frac{1 + 3 + 4 + 8}{4} = 4", "Y^{\\max} = " + texM(MAX2.Y, function (v) { return f(v, 0); }) + ", \\quad Y^{\\text{avg}} = " + texM(AVG2.Y, function (v) { return f(v, 2); })],
      show: { top: { mode: "map", outs: [[MAX2, "max pooling"], [AVG2, "average pooling", PURPLE]], win: [0, 0, 2], cell: [0, 0] }, legend: [[BLUE, "max"], [PURPLE, "average"]] } });
    // ---------------- 2 · size ----------------
    st.push({ phase: "b", title: "Window, stride and the output size",
      text: "Pooling has the same geometry as a convolution (E5.2): window $p$, stride $s$, padding $q$, so the output side is $\\lfloor (n + 2q - p)/s \\rfloor + 1$. Window 2, stride 2 on our map: $\\lfloor (6 - 2)/2 \\rfloor + 1 = 3$. AlexNet used <b>overlapping</b> pooling, window 3 and stride 2: the windows start at 0 and 2 and share a row and a column, and the output is $\\lfloor (6 - 3)/2 \\rfloor + 1 = 2$. The first window (rows and columns 0–2) holds 1, 3, 0, 4, 8, 1, 0, 2, 0, so its maximum is again 8; the window at (0, 1) (columns 2–4) reaches the 5.",
      tex: ["n_{\\text{out}} = \\left\\lfloor \\frac{n + 2q - p}{s} \\right\\rfloor + 1", "p = 2, s = 2: \\ \\lfloor 4/2 \\rfloor + 1 = 3", "p = 3, s = 2: \\ \\lfloor 3/2 \\rfloor + 1 = 2", "Y = " + texM(MAX3.Y, function (v) { return f(v, 0); })],
      show: { top: { mode: "map", outs: [[MAX3, "max pooling 3 × 3, stride 2"]], win: [0, 2, 3], cell: [0, 1] }, legend: [[AMBER, "window (0, 1): columns 2–4"]] } });
    st.push({ phase: "b", title: "Padding for max pooling",
      text: "With padding $q = 1$ the 3 × 3 window, stride 2, gives $\\lfloor (6 + 2 - 3)/2 \\rfloor + 1 = 3$ outputs per side. For max pooling the padded cells must never win, so they count as $-\\infty$, not 0 (a feature map after a layer without ReLU can be negative everywhere, and a 0 would then be invented). This is exactly the pooling of the ResNet stem: 3 × 3, stride 2, padding 1 halves 112 × 112 to $\\lfloor (112 + 2 - 3)/2 \\rfloor + 1 = 56$. Overlapping windows make many outputs share the same maximum: the 9 appears four times.",
      tex: ["\\left\\lfloor \\frac{6 + 2 - 3}{2} \\right\\rfloor + 1 = 3, \\quad \\left\\lfloor \\frac{112 + 2 - 3}{2} \\right\\rfloor + 1 = 56", "Y = " + texM(MAX3P.Y, function (v) { return f(v, 0); })],
      show: { top: { mode: "map", pad: 1, outs: [[MAX3P, "3 × 3, stride 2, padding 1"]], win: [0, 0, 3], cell: [0, 0], title: "X padded with −∞ (8 × 8)" }, legend: [[AMBER, "first window: 5 padded cells, maximum 8"]] } });
    st.push({ phase: "b", title: "No weights, little cost, channel by channel",
      text: "A pooling layer has <b>no parameters</b>: nothing to learn, nothing to store. It works on every channel separately, so 64 channels in means 64 channels out; only the height and width shrink. Its cost is $p^2 - 1$ comparisons per output for max pooling. On a 56 × 56 map with 64 channels, 2 × 2 pooling with stride 2 needs $28^2 \\cdot 64 \\cdot 3 = 150{,}528$ comparisons; a 3 × 3 convolution 64 → 64 with stride 2, which also halves the size, needs $28^2 \\cdot 64 \\cdot 64 \\cdot 9 = " + texBig(28 * 28 * 64 * 64 * 9) + "$ multiply–adds and 36,928 parameters. Every later layer then works on a quarter of the positions.",
      tex: ["\\text{parameters} = 0, \\quad \\text{channels: } c \\to c", "28^2 \\cdot 64 \\cdot (2^2 - 1) = 150{,}528 \\ \\text{comparisons}", "28^2 \\cdot 64 \\cdot 64 \\cdot 9 = " + texBig(28 * 28 * 64 * 64 * 9) + " \\ \\text{MACs}"],
      show: { top: { mode: "map", res: MAX2, outs: [[MAX2, "max pooling 2 × 2, stride 2"]] }, bot: { type: "cost" }, legend: [] } });
    // ---------------- 3 · shifts ----------------
    st.push({ phase: "c", title: "Shift by one pixel",
      text: "Pooling is often said to make a network \"invariant\" to small shifts. Check it: move the whole map one pixel to the right (a zero column enters on the left). A convolution's output would simply move by one pixel as well. The pooled map does something in between: " + same(MAX2.Y, MSH1.Y) + " of its 9 values are unchanged (green), because the largest number in those windows stayed inside the same window; the others changed because their maximum crossed a window boundary (the 8 moved from column 1 to column 2, into the next window). So pooling gives <b>partial</b> tolerance to small shifts, not exact invariance.",
      tex: ["\\text{pool}(\\text{shift}_1 \\mathbf X) = " + texM(MSH1.Y, function (v) { return f(v, 0); }), "\\text{pool}(\\mathbf X) = " + texM(MAX2.Y, function (v) { return f(v, 0); })],
      show: { top: { mode: "shift", k: 1 }, legend: [[GREEN, "unchanged pooled value"]] } });
    st.push({ phase: "c", title: "Shift by two pixels",
      text: "Now shift by two pixels, the stride of the pooling. Every window moves by exactly one window, so the pooled map moves by exactly one cell: the new map is the old one shifted right by one, with a zero column entering. Pooling with stride $s$ is <b>equivariant</b> to shifts by multiples of $s$, and only partly tolerant to shifts in between. Real networks stack several poolings (each halving the size), so after four of them a shift of 16 input pixels moves the deep map by exactly one cell, and smaller shifts change it only a little.",
      tex: ["\\text{pool}(\\text{shift}_2 \\mathbf X) = " + texM(MSH2.Y, function (v) { return f(v, 0); }) + " = \\text{shift}_1\\, \\text{pool}(\\mathbf X)"],
      show: { top: { mode: "shift", k: 2 }, legend: [[GREEN, "= the old value one cell to the left"]] } });
    st.push({ phase: "c", title: "What pooling throws away",
      text: "A 2 × 2 max pooling keeps one number of four: where inside its window the maximum was is forgotten. The 9 at (3, 3) could sit at any of the four cells of its window, and the output would still be 9; the 8 could move anywhere in rows 0–1, columns 0–1. A 3 × 3 window keeps one of nine. This is exactly the shift tolerance of the last two steps, and its price: after several poolings a network knows <b>what</b> is in a region but not precisely <b>where</b>. For classification that is fine; for tasks that need exact positions, such as segmentation, networks have to recover the detail later (Lab 02).",
      tex: ["2 \\times 2: \\ 1 - \\tfrac14 = 75\\% \\text{ of the values dropped}", "3 \\times 3,\\ s = 3: \\ 1 - \\tfrac19 \\approx 89\\%", "\\text{four poolings: } 1 - \\left(\\tfrac14\\right)^4 \\approx 99.6\\% \\text{ of the positions}"],
      show: { top: { mode: "map", res: MAX2, outs: [[MAX2, "max pooling 2 × 2, stride 2"]], win: [2, 2, 2], cell: [1, 1], note: "the 9 can be anywhere in the framed window: the output is still 9" }, legend: [[AMBER, "window of output (1, 1)"]] } });
    // ---------------- 4 · backward ----------------
    st.push({ phase: "d", title: "The gradient of max pooling",
      text: "How does a network learn through a pooling layer? Suppose the layer above sends back the gradient $\\partial L/\\partial Y$ = 1 … 9. Each output is the maximum of its window, so it depends only on the winning input: a tiny change of the winner changes the output by the same amount, a tiny change of any other input changes nothing. So the gradient of each output goes <b>to its winner only</b>: the 8 at (1, 1) receives 1, the 9 at (3, 3) receives 5, and the other 27 inputs receive 0. The winners are remembered in the forward pass (PyTorch stores their indices).",
      tex: ["\\frac{\\partial Y_{i,j}}{\\partial X_{r,c}} = \\begin{cases} 1 & (r, c) = \\arg\\max \\text{ of window } (i, j) \\\\ 0 & \\text{otherwise} \\end{cases}", "\\frac{\\partial L}{\\partial X_{1,1}} = \\frac{\\partial L}{\\partial Y_{0,0}} = 1, \\quad \\frac{\\partial L}{\\partial X_{3,3}} = \\frac{\\partial L}{\\partial Y_{1,1}} = 5"],
      show: { top: { mode: "grad", kind: "max" }, legend: [[RED, "winners: they receive the gradient"]] } });
    st.push({ phase: "d", title: "The gradient of average pooling",
      text: "Average pooling depends on all four inputs equally, $\\partial Y_{i,j} / \\partial X = 1/4$ inside the window, so each output's gradient is <b>split evenly</b>: the window of $Y_{0,0}$ gives 1/4 = 0.25 to each of its four inputs, the window of $Y_{2,2}$ gives 9/4 = 2.25 to each of its. In both cases the total gradient is preserved: the inputs together receive $1 + 2 + \\dots + 9 = 45$. Max pooling sends all of it to a few winners (sparse updates for the layers below), average pooling sends a quarter to everyone.",
      tex: ["\\frac{\\partial L}{\\partial X_{r,c}} = \\frac14 \\frac{\\partial L}{\\partial Y_{\\lfloor r/2 \\rfloor, \\lfloor c/2 \\rfloor}}", "\\frac{\\partial L}{\\partial X_{0,0}} = \\frac14 \\cdot 1 = 0.25, \\quad \\frac{\\partial L}{\\partial X_{5,5}} = \\frac94 = 2.25", "\\sum_{r,c} \\frac{\\partial L}{\\partial X_{r,c}} = \\sum_{i,j} \\frac{\\partial L}{\\partial Y_{i,j}} = 45"],
      show: { top: { mode: "grad", kind: "avg" }, legend: [[BLUE, "every input receives a quarter"]] } });
    st.push({ phase: "d", title: "Pooling in PyTorch, forward and backward",
      text: "<code>nn.MaxPool2d(2, 2)</code> and <code>nn.AvgPool2d(2, 2)</code> do exactly what the last steps did by hand; autograd applies the two rules above. With <code>return_indices=True</code> max pooling also returns where each winner was, as positions in the flattened 6 × 6 map: 7 for (1, 1), 21 for (3, 3). For max pooling only 9 of the 36 inputs receive a gradient, so in one training step the layer below learns only from the positions that won; for average pooling all 36 do. If two inputs of a window are equal, the maximum is not unique and PyTorch passes the gradient to one of them.",
      tex: ["\text{indices} = " + texM(MAX2.arg.map(function (r) { return r.map(function (a) { return a[0] * 6 + a[1]; }); }), function (v) { return f(v, 0); }), "\\text{nonzero entries of } \\partial L / \\partial \\mathbf X: \\ \\max: 9, \\quad \\text{avg}: 36"],
      html: '<pre class="pl-code">import torch, torch.nn.functional as F\nX = torch.tensor([[1., 3, 0, 0, 2, 1], [4, 8, 1, 0, 1, 0], [0, 2, 0, 5, 3, 1],\n                  [1, 0, 2, 9, 0, 0], [0, 1, 0, 0, 6, 2], [3, 0, 1, 0, 7, 4]])\nx = X[None, None].requires_grad_()\nY, idx = F.max_pool2d(x, 2, 2, return_indices=True)\nprint(Y[0, 0], idx[0, 0])                 # 8 1 2 / 2 9 3 / 3 1 7;  7 8 4 / 13 21 16 / 30 32 34\nG = torch.arange(1., 10).reshape(1, 1, 3, 3)\n(Y * G).sum().backward()\nprint(x.grad[0, 0])                       # 1 at (1, 1), 5 at (3, 3), zeros elsewhere</pre>',
      show: { top: { mode: "grad", kind: "max" }, legend: [[RED, "winners"]] } });
    // ---------------- 5 · GAP ----------------
    var o0 = TRAIN[0];
    st.push({ phase: "e", title: "Global average pooling",
      text: "Take pooling to the extreme: one window as large as the whole map. <b>Global average pooling</b> (GAP) turns every channel into a single number, its mean. Our example pictures are 8 × 8 with horizontal or vertical stripes; two fixed detectors find three bright pixels in a row (H) or in a column (V) and give two feature maps of 48 values each. GAP reduces them to two numbers: for this horizontal-stripes picture $g_H = " + f(o0.gap[0], 4) + "$ and $g_V = " + f(o0.gap[1], 4) + "$. A classifier on top then needs only these numbers. Network in Network introduced GAP in 2013; ResNet and most modern CNNs end with it.",
      tex: ["g_c = \\frac{1}{h w} \\sum_{i=1}^{h} \\sum_{j=1}^{w} X_{c,i,j}", "g_H = \\frac{1}{48} \\sum_{i,j} H_{i,j} = " + f(o0.gap[0], 4) + ", \\quad g_V = " + f(o0.gap[1], 4)],
      html: '<pre class="pl-code">import torch.nn as nn\npool = nn.MaxPool2d(kernel_size=2, stride=2)      # 2 x 2, stride 2\ngap  = nn.AdaptiveAvgPool2d(1)                    # one number per channel\nx = torch.randn(1, 512, 7, 7)\nprint(pool(x).shape, gap(x).flatten(1).shape)    # (1, 512, 3, 3) (1, 512)</pre>',
      show: { top: { mode: "gap", img: o0 }, legend: [[PURPLE, "feature maps"], [BLUE, "pooled numbers"]] } });
    st.push({ phase: "e", title: "Small heads, any input size",
      text: "Before GAP, CNNs ended by flattening the last feature map into one long vector and feeding it to fully connected layers. For VGG-16 that vector has $512 \\cdot 7 \\cdot 7 = 25{,}088$ values, and its three fully connected layers hold " + big(HEADS[0][1]) + " of the network's 138,357,544 parameters, 89 %. With GAP the same map becomes 512 numbers, and a linear layer to 1,000 classes needs only 513,000 parameters. A second advantage: GAP gives one number per channel <b>whatever the height and width</b>. Our 12 × 12 stripe picture produces 240 map values instead of 96, which a flatten head cannot accept, but its GAP vector still has 2 entries.",
      tex: ["(25{,}088 + 1) \\cdot 1{,}000 = 25{,}089{,}000", "(512 + 1) \\cdot 1{,}000 = 513{,}000", "\\text{12} \\times \\text{12}: \\ (g_H, g_V) = (" + f(BIGGAP[0], 3) + ", " + f(BIGGAP[1], 3) + ")"],
      html: tbl(["head", "parameters"], HEADS.map(function (h) { return [h[0].replace(/ → /g, "→").replace("flatten 512·7·7", "flatten 25,088"), big(h[1])]; })),
      show: { top: { mode: "big" }, bot: { type: "heads" }, legend: [[BLUE, "GAP heads"]] } });
    var run = RUNS[headSel + lrSel], hT = run.hist[TT], isG = headSel === "gap";
    st.push({ phase: "e", title: "Training: GAP head against flatten head",
      text: "Train both heads by gradient descent (logistic regression, " + TT + " steps from zero) on the 40 training pictures, whose stripes lie on even rows or columns, and test on 40 pictures whose stripes lie on odd lines: the same patterns, shifted by one pixel. Choose the head and the learning rate. " + (isG ? "The GAP head has 3 parameters. Training loss " + f(run.hist[0].L, 3) + " → " + f(hT.L, 3) + "; accuracy " + Math.round(100 * hT.acc) + " % on training and " + Math.round(100 * hT.accte) + " % on the shifted test pictures: the mean of a channel does not care where the stripes are." : "The flatten head has 97 parameters and fits the training pictures almost perfectly: loss " + f(run.hist[0].L, 3) + " → " + fe(hT.L) + ", accuracy " + Math.round(100 * hT.acc) + " %. On the shifted test pictures it scores " + Math.round(100 * hT.accte) + " %, chance level: the detectors fire on odd rows now, and the weights there were never trained because those positions were always dark.") + " Same features, same data; only the pooling differs.",
      tex: ["s = b + \\sum_q w_q \\phi_q, \\quad p = \\sigma(s)", "L = -\\frac{1}{40} \\sum \\big[y \\log p + (1 - y) \\log (1 - p)\\big]", "\\nabla_{\\mathbf w} L = \\frac{1}{40} \\sum (p - y)\\, \\boldsymbol\\phi"],
      html: '<div class="pl-btns"><span>head:</span><button type="button" data-head="gap"' + (isG ? ' class="on"' : "") + '>GAP (3 parameters)</button><button type="button" data-head="flat"' + (!isG ? ' class="on"' : "") + '>flatten (97)</button></div>' +
        '<div class="pl-btns"><span>learning rate η:</span>' + LRS.map(function (v) { return '<button type="button" data-lr="' + v + '"' + (v === lrSel ? ' class="on"' : "") + ">" + v + "</button>"; }).join("") + "</div>" +
        tbl(["head", "η", "train loss", "train acc", "test acc (shifted)"], Object.keys(RUNS).map(function (k) { var h = RUNS[k].hist[TT]; return [k.indexOf("gap") === 0 ? "GAP" : "flatten", k.replace(/\D+/, ""), fe(h.L), Math.round(100 * h.acc) + " %", Math.round(100 * h.accte) + " %"]; })),
      show: { top: { mode: "learn", key: headSel + lrSel }, bot: { type: "curve", key: headSel + lrSel }, legend: [[BLUE, "GAP"], [RED, "flatten"]] } });
    return st;
  }

  var show = {};
  function draw() {
    drawTop(show.top || {});
    drawBot(show.bot);
    app.querySelector("#pl-legend").innerHTML = (show.legend || []).map(function (q) { return '<span><i style="background:' + q[0] + '"></i>' + q[1] + "</span>"; }).join("");
  }
  top.addEventListener("click", function (ev) {                // step 2: tap an output cell
    if (!show.top || !show.top.tap) return;
    var pt = top.createSVGPoint(); pt.x = ev.clientX; pt.y = ev.clientY;
    var p = pt.matrixTransform(top.getScreenCTM().inverse()), x0 = 10 + 6 * 38 + 26;
    var j = Math.floor((p.x - x0) / 36), i = Math.floor((p.y - 36) / 36);
    if (i >= 0 && i < 3 && j >= 0 && j < 3) { cellSel = [i, j]; stepper.refresh(); }
  });
  card.addEventListener("click", function (ev) {
    var b = ev.target.closest("[data-lr],[data-head]");
    if (!b) return;
    if (b.hasAttribute("data-lr")) lrSel = +b.getAttribute("data-lr");
    if (b.hasAttribute("data-head")) headSel = b.getAttribute("data-head");
    stepper.refresh();
  });
  var stepper = Stepper({
    bar: app.querySelector("#pl-bar"), card: card,
    phases: [{ key: "a", label: "1 · Pooling" }, { key: "b", label: "2 · Size and cost" }, { key: "c", label: "3 · Shifts" }, { key: "d", label: "4 · Backward" }, { key: "e", label: "5 · Global pooling" }],
    getSteps: getSteps,
    onStep: function (i, s) { show = s.show || {}; draw(); },
    playMs: 7000,
  });

  /* ---------- "Try it yourself" ---------- */
  var N = 16;
  function tryPicture(kind) {
    var P = [], r = LCG(21);
    for (var i = 0; i < N; i++) { P.push([]); for (var j = 0; j < N; j++) {
      var v = 0;
      if (kind === "letter") v = (j >= 4 && j <= 6 && i >= 3 && i <= 12) || (i >= 10 && i <= 12 && j >= 4 && j <= 11) ? 1 : 0;
      else if (kind === "dots") v = (i % 5 === 2 && j % 5 === 2) ? 1 : 0;
      else if (kind === "stripes") v = i % 4 < 2 ? 1 : 0;
      else if (kind === "noise") v = Math.round(r() * 100) / 100;
      P[i].push(v);
    } }
    return P;
  }
  var TRY = { P: tryPicture("letter"), mode: "max", p: 2, s: 2, q: 0, prev: null, lastShift: "" };
  function tryPool(P) { return pool(P, TRY.p, TRY.s, TRY.q, TRY.mode).Y; }
  function paint(cv, M) {
    var h = M.length, w = M[0].length; cv.width = w; cv.height = h;
    var ctx = cv.getContext("2d"), im = ctx.createImageData(w, h);
    for (var i = 0; i < h; i++) for (var j = 0; j < w; j++) { var g = Math.round(255 * (1 - Math.max(0, Math.min(1, M[i][j])))), k = 4 * (i * w + j); im.data[k] = g; im.data[k + 1] = g; im.data[k + 2] = g; im.data[k + 3] = 255; }
    ctx.putImageData(im, 0, 0);
  }
  function solveTry() {
    var Y = tryPool(TRY.P), o = Y.length;
    paint(app.querySelector("#pl-in"), TRY.P);
    var ym = 0; Y.forEach(function (r) { r.forEach(function (v) { ym = Math.max(ym, v); }); });
    var sc = TRY.mode === "avg" && ym > 0 && ym < 1 ? 1 / ym : 1;
    var cv = app.querySelector("#pl-out"); paint(cv, Y.map(function (r) { return r.map(function (v) { return v === -Infinity ? 0 : v * sc; }); }));
    app.querySelector("#pl-outcap").textContent = (TRY.mode === "max" ? "max" : "average") + " pooled " + o + " × " + o + (sc > 1 ? " (shown × " + f(sc, 2) + ")" : "");
    var g = mean(TRY.P), msg = "Output side ⌊(16 + 2·" + TRY.q + " − " + TRY.p + ") / " + TRY.s + "⌋ + 1 = " + o + "; " + o * o + " values from 256 (" + Math.round(100 * (1 - o * o / 256)) + " % fewer). Global average of the input: " + f(g, 4) + ". Parameters: 0.";
    if (TRY.q * 2 >= TRY.p) msg += " Padding must be at most half the window (PyTorch refuses larger padding).";
    if (TRY.prev && TRY.prev.length === o) { var same_ = 0; for (var i = 0; i < o; i++) for (var j = 0; j < o; j++) if (Math.abs(TRY.prev[i][j] - Y[i][j]) < 1e-12) same_++; msg += " The last shift (" + TRY.lastShift + ") left " + same_ + " of " + o * o + " pooled values unchanged."; }
    app.querySelector("#pl-stat").textContent = msg;
    return Y;
  }
  function markOn(attr, val) { Array.prototype.forEach.call(app.querySelectorAll("[" + attr + "]"), function (b) { b.classList.toggle("on", b.getAttribute(attr) === String(val)); }); }
  function setting(attr, key, num) {
    Array.prototype.forEach.call(app.querySelectorAll("[" + attr + "]"), function (b) {
      b.addEventListener("click", function () { var v = b.getAttribute(attr); TRY[key] = num ? +v : v; if (TRY.q * 2 > TRY.p) TRY.q = 0; markOn(attr, v); markOn("data-q", TRY.q); TRY.prev = null; solveTry(); });
    });
  }
  setting("data-mode", "mode", false); setting("data-p", "p", true); setting("data-s", "s", true); setting("data-q", "q", true);
  Array.prototype.forEach.call(app.querySelectorAll("[data-pic]"), function (b) { b.addEventListener("click", function () { TRY.P = tryPicture(b.getAttribute("data-pic")); markOn("data-pic", b.getAttribute("data-pic")); TRY.prev = null; solveTry(); }); });
  Array.prototype.forEach.call(app.querySelectorAll("[data-shift]"), function (b) {
    b.addEventListener("click", function () {
      var d = b.getAttribute("data-shift"), P = TRY.P, Q = [];
      for (var i = 0; i < N; i++) { Q.push([]); for (var j = 0; j < N; j++) { var r = i - (d === "d" ? 1 : d === "u" ? -1 : 0), c = j - (d === "r" ? 1 : d === "l" ? -1 : 0); Q[i].push(r >= 0 && r < N && c >= 0 && c < N ? P[r][c] : 0); } }
      TRY.prev = tryPool(P); TRY.lastShift = { l: "left", r: "right", u: "up", d: "down" }[d]; TRY.P = Q; solveTry(); TRY.prev = null;
    });
  });
  var cin = app.querySelector("#pl-in"), painting = null;
  function cellAt(ev) { var r = cin.getBoundingClientRect(); return [Math.floor((ev.clientY - r.top) / r.height * N), Math.floor((ev.clientX - r.left) / r.width * N)]; }
  cin.addEventListener("pointerdown", function (ev) { var c = cellAt(ev); if (c[0] < 0 || c[0] >= N || c[1] < 0 || c[1] >= N) return; painting = TRY.P[c[0]][c[1]] > 0.5 ? 0 : 1; TRY.P[c[0]][c[1]] = painting; TRY.prev = null; markOn("data-pic", ""); solveTry(); cin.setPointerCapture && cin.setPointerCapture(ev.pointerId); });
  cin.addEventListener("pointermove", function (ev) { if (painting === null) return; var c = cellAt(ev); if (c[0] < 0 || c[0] >= N || c[1] < 0 || c[1] >= N) return; if (TRY.P[c[0]][c[1]] !== painting) { TRY.P[c[0]][c[1]] = painting; solveTry(); } });
  ["pointerup", "pointercancel", "pointerleave"].forEach(function (e) { cin.addEventListener(e, function () { painting = null; }); });
  markOn("data-pic", "letter"); markOn("data-mode", "max"); markOn("data-p", 2); markOn("data-s", 2); markOn("data-q", 0); solveTry();

  window.PoolStepApi = { X: X, MAX2: MAX2, AVG2: AVG2, MAX3: MAX3, MAX3P: MAX3P, MSH1: MSH1, MSH2: MSH2, G: G, DMAX: DMAX, DAVG: DAVG, IMGS: IMGS, RUNS: RUNS, BIG: BIG, BIGGAP: BIGGAP, HEADS: HEADS,
    pool: pool, tryPicture: tryPicture, steps: function () { return getSteps(); }, stepper: function () { return stepper; } };
}
