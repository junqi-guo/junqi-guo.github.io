/* The multilayer perceptron and its forward pass, step by step: two hidden ReLU neurons that compute XOR, the
 * forward pass for every corner, the "warp" (the linear layer maps the plane, ReLU folds it, and in the hidden space
 * one straight line separates XOR), the same network pulled back to the input space, the batch forward pass in
 * matrix form with every shape, parameter counting, the collapse without an activation, universal approximation
 * with a sum of ReLUs, and a small network trained by gradient descent whose hidden layer warps the plane.
 * Self-written for the Hands-on AI & STEM Teaching Studio. Licence: MIT.
 * Every number is recomputed; demo-builds/check_mlpfwd.py checks the forward passes, the gradients, gradient-descent
 * runs and the least-squares fits against NumPy.
 * URL hash: #step=N, #data=xorc|circle|moons, #h=1..8 (hidden units of the trained network), #act=tanh|relu, #t=0..2 (warp stage).
 */
function MlpDemo() {
  "use strict";
  var U = window.StepperUtil;
  var app = document.getElementById("app");

  /* ---------- data ---------- */
  function lcg(seed) { var s = seed >>> 0; return function () { s = (s * 1664525 + 1013904223) >>> 0; return s / 4294967296; }; }
  function gauss(r) { var u = Math.max(1e-12, r()), v = r(); return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v); }
  function r2(v) { return Math.round(v * 100) / 100; }
  var XOR = [[0, 0, 0], [0, 1, 1], [1, 0, 1], [1, 1, 0]];
  // the hand-set network (Goodfellow, Bengio and Courville, Deep Learning, section 6.1)
  var HAND = { W1: [[1, 1], [1, 1]], b1: [0, -1], W2: [1, -2], b2: 0, act: "relu", out: "linear" };
  var PRESETS = {
    xorc: { label: "XOR clouds (40 points)", make: function () {
      var r = lcg(3), d = [];
      for (var i = 0; i < 40; i++) { var q = i % 4, cx = q & 1 ? 1 : -1, cy = q & 2 ? 1 : -1; d.push([r2(cx + 0.35 * gauss(r)), r2(cy + 0.35 * gauss(r)), (cx > 0) !== (cy > 0) ? 1 : 0]); }
      return d; } },
    circle: { label: "A disc inside a ring (40 points)", make: function () {
      var r = lcg(8), d = [];
      for (var i = 0; i < 40; i++) { var inner = i % 2 === 0, a = 2 * Math.PI * r(), rr = inner ? 0.75 * Math.sqrt(r()) : 1.3 + 0.45 * r(); d.push([r2(rr * Math.cos(a)), r2(rr * Math.sin(a)), inner ? 1 : 0]); }
      return d; } },
    moons: { label: "Two moons (40 points)", make: function () {
      var r = lcg(12), d = [];
      for (var i = 0; i < 40; i++) { var up = i % 2 === 0, a = Math.PI * r(), x = up ? Math.cos(a) : 1 - Math.cos(a), y = up ? Math.sin(a) : 0.5 - Math.sin(a); d.push([r2(1.4 * (x - 0.5) + 0.12 * gauss(r)), r2(1.4 * (y - 0.25) + 0.12 * gauss(r)), up ? 1 : 0]); }
      return d; } },
  };
  var hash = U.readHash();
  var dataKey = PRESETS[hash.data] ? hash.data : "xorc";
  var data = PRESETS[dataKey].make();
  var Hn = Math.min(8, Math.max(1, parseInt(hash.h, 10) || 2));
  var ACT = hash.act === "relu" ? "relu" : "tanh";

  /* ---------- the maths ---------- */
  function act(z, a) { return a === "relu" ? Math.max(0, z) : a === "tanh" ? Math.tanh(z) : z; }
  function dact(z, a) { return a === "relu" ? (z > 0 ? 1 : 0) : a === "tanh" ? 1 - Math.tanh(z) * Math.tanh(z) : 1; }
  function sig(z) { return z >= 0 ? 1 / (1 + Math.exp(-z)) : Math.exp(z) / (1 + Math.exp(z)); }
  // forward pass for one input: z = W1^T x + b1 (W1 is d x h, column j = weights of hidden neuron j), h = act(z), o = W2 . h + b2
  function forward(N, x) {
    var h = N.b1.length, z = [], hv = [], o = N.b2;
    for (var j = 0; j < h; j++) { var s = N.b1[j]; for (var i = 0; i < N.W1.length; i++) s += x[i] * N.W1[i][j]; z.push(s); hv.push(act(s, N.act)); o += N.W2[j] * hv[j]; }
    return { z: z, h: hv, o: o, p: N.out === "sigmoid" ? sig(o) : o };
  }
  function predict(N, x) { var F = forward(N, x); return N.out === "sigmoid" ? (F.o > 0 ? 1 : 0) : (F.o > 0.5 ? 1 : 0); }
  function matmul(A, B) { return A.map(function (r) { return B[0].map(function (_, j) { var s = 0; for (var k = 0; k < r.length; k++) s += r[k] * B[k][j]; return s; }); }); }
  function nParams(sizes) { var n = 0; for (var l = 1; l < sizes.length; l++) n += (sizes[l - 1] + 1) * sizes[l]; return n; }
  // a network d -> h -> 1 with sigmoid output, initialised from a seed (normal, standard deviation 1/sqrt(fan-in))
  function initNet(h, a, seed) {
    var r = lcg(seed), W1 = [[], []], W2 = [], b1 = [];
    for (var j = 0; j < h; j++) { W1[0].push(gauss(r) / Math.sqrt(2)); W1[1].push(gauss(r) / Math.sqrt(2)); b1.push(0); W2.push(gauss(r) / Math.sqrt(h)); }
    return { W1: W1, b1: b1, W2: W2, b2: 0, act: a, out: "sigmoid" };
  }
  function lossGrad(N, d) {           // mean binary cross-entropy and its gradient (backpropagation, E4.4)
    var h = N.b1.length, n = d.length || 1, L = 0, G = { W1: [new Array(h).fill(0), new Array(h).fill(0)], b1: new Array(h).fill(0), W2: new Array(h).fill(0), b2: 0 };
    d.forEach(function (p) {
      var F = forward(N, p), y = p[2], o = F.o;
      L += (o > 0 ? o + Math.log(1 + Math.exp(-o)) : Math.log(1 + Math.exp(o))) - y * o;   // log(1 + e^o) - y o
      var go = (sig(o) - y) / n;
      G.b2 += go;
      for (var j = 0; j < h; j++) {
        G.W2[j] += go * F.h[j];
        var gz = go * N.W2[j] * dact(F.z[j], N.act);
        G.b1[j] += gz; G.W1[0][j] += gz * p[0]; G.W1[1][j] += gz * p[1];
      }
    });
    return { L: L / n, G: G };
  }
  function step(N, G, eta) {
    var h = N.b1.length, M = { W1: [N.W1[0].slice(), N.W1[1].slice()], b1: N.b1.slice(), W2: N.W2.slice(), b2: N.b2 - eta * G.b2, act: N.act, out: N.out };
    for (var j = 0; j < h; j++) { M.W1[0][j] -= eta * G.W1[0][j]; M.W1[1][j] -= eta * G.W1[1][j]; M.b1[j] -= eta * G.b1[j]; M.W2[j] -= eta * G.W2[j]; }
    return M;
  }
  function trainNet(N, d, eta, n) {
    var path = [], M = N;
    for (var t = 0; t <= n; t++) { var R = lossGrad(M, d); path.push(R.L); if (t < n) M = step(M, R.G, eta); }
    return { N: M, path: path };
  }
  function accuracy(N, d) { var c = 0; d.forEach(function (p) { if (predict(N, p) === p[2]) c++; }); return d.length ? c / d.length : 0; }
  // universal approximation: g(x) on [0, 1] by a0 + sum_k a_k ReLU(x - k/n), output weights by least squares
  function target(x) { return Math.sin(2 * Math.PI * x) + 0.5 * x; }
  function lsq(A, y) {                  // normal equations with a tiny ridge, Gaussian elimination
    var m = A[0].length, M = [], i, j, k;
    for (i = 0; i < m; i++) { M.push([]); for (j = 0; j < m; j++) { var s = 0; for (k = 0; k < A.length; k++) s += A[k][i] * A[k][j]; M[i].push(s + (i === j ? 1e-10 : 0)); } var t = 0; for (k = 0; k < A.length; k++) t += A[k][i] * y[k]; M[i].push(t); }
    for (i = 0; i < m; i++) { var piv = i; for (k = i + 1; k < m; k++) if (Math.abs(M[k][i]) > Math.abs(M[piv][i])) piv = k; var tt = M[i]; M[i] = M[piv]; M[piv] = tt; for (k = i + 1; k < m; k++) { var c = M[k][i] / M[i][i]; for (j = i; j <= m; j++) M[k][j] -= c * M[i][j]; } }
    var x = new Array(m); for (i = m - 1; i >= 0; i--) { var s2 = M[i][m]; for (j = i + 1; j < m; j++) s2 -= M[i][j] * x[j]; x[i] = s2 / M[i][i]; }
    return x;
  }
  var XS = []; for (var q = 0; q <= 200; q++) XS.push(q / 200);
  function approx(n) {
    var A = XS.map(function (x) { var r = [1]; for (var k = 0; k < n; k++) r.push(Math.max(0, x - k / n)); return r; }), a = lsq(A, XS.map(target));
    var f = A.map(function (r) { return r.reduce(function (s, v, k) { return s + v * a[k]; }, 0); }), err = 0;
    f.forEach(function (v, i) { err = Math.max(err, Math.abs(v - target(XS[i]))); });
    return { a: a, f: f, err: err };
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
  function fp(v, k) { var s = f(v, k); return v < 0 && s !== "0" ? "(" + s + ")" : s; }
  function vec(a, k) { return "(" + a.map(function (v) { return f(v, k); }).join(",\\ ") + ")"; }
  function lin2(w, b) {                // w1 x1 + w2 x2 + b with clean signs and unit coefficients
    var out = "";
    w.forEach(function (v, i) { if (Math.abs(v) < 1e-12) return; var a = Math.abs(v), c = (a === 1 ? "" : f(a)) + "x_" + (i + 1); out += out ? (v < 0 ? " - " : " + ") + c : (v < 0 ? "-" : "") + c; });
    if (Math.abs(b) > 1e-12 || !out) out += out ? (b < 0 ? " - " : " + ") + f(Math.abs(b)) : f(b);
    return out;
  }
  function bm(rows, k) { return "\\begin{bmatrix} " + rows.map(function (r) { return r.map(function (v) { return f(v, k); }).join(" & "); }).join(" \\\\ ") + " \\end{bmatrix}"; }

  /* ---------- layout ---------- */
  var BLUE = "#1d4ed8", RED = "#b42318", INK = "#1f2933", MUTED = "#7b8794", PURPLE = "#7c3aed", AMBER = "#d97706", GREEN = "#16a34a";
  function ccol(y) { return y ? BLUE : RED; }
  app.innerHTML =
    '<div id="mf-bar"></div>' +
    '<div class="mf-main">' +
    '  <div class="mf-plotbox"><svg id="mf-plot" viewBox="0 0 420 410" role="img" aria-label="A small neural network, the plane warped by its hidden layer, or a curve approximated by ReLU units"></svg>' +
    '    <div class="mf-warp" id="mf-warp"><button type="button" id="mf-play">▶ Play the warp</button><input type="range" id="mf-t" min="0" max="200" step="1" aria-label="warp stage"><span id="mf-tl"></span></div>' +
    '    <div class="st-legend" id="mf-legend"></div></div>' +
    '  <div class="mf-exp"><div id="mf-card"></div></div>' +
    '</div>' +
    '<div class="st-sec" id="mf-trainbox"><h2>Train it yourself</h2>' +
    '  <p>A network with two inputs, one hidden layer and a sigmoid output, trained by gradient descent on the cross-entropy (the gradients come from backpropagation, E4.4). The regions show what it predicts; with two hidden units, <b>Show the warp</b> shows how its hidden layer bends the plane.</p>' +
    '  <div class="st-cols"><div>' +
    '    <div class="s2d-row"><span class="s2d-label">Data</span><select id="mf-data"></select></div>' +
    '    <div class="s2d-row s2d-ctrl"><span class="s2d-label">Hidden units</span><input type="range" id="mf-h" min="1" max="8" step="1"><span class="s2d-val" id="mf-hv"></span></div>' +
    '    <div class="s2d-row"><span class="s2d-label">Activation</span><select id="mf-act"><option value="tanh">tanh</option><option value="relu">ReLU</option></select>' +
    '      <span class="s2d-label">η</span><select id="mf-eta"><option>0.1</option><option>0.3</option><option selected>1</option><option>3</option></select></div>' +
    '    <div class="s2d-row"><button type="button" id="mf-100">100 steps</button><button type="button" id="mf-1k">1000 steps</button><button type="button" id="mf-new">New random start</button><button type="button" id="mf-warpme">Show the warp</button></div>' +
    '    <div class="s2d-stats" id="mf-tstat"></div>' +
    '  </div><div>' +
    '    <svg id="mf-curve" viewBox="0 0 340 150" class="mf-small" aria-label="Training loss against step"></svg>' +
    '  </div></div></div>';
  var svg = app.querySelector("#mf-plot"), card = app.querySelector("#mf-card"), sel = app.querySelector("#mf-data");
  Object.keys(PRESETS).forEach(function (k) { var o = document.createElement("option"); o.value = k; o.textContent = PRESETS[k].label; sel.appendChild(o); });
  sel.value = dataKey; app.querySelector("#mf-act").value = ACT;
  var NS = "http://www.w3.org/2000/svg";
  function el(tag, at, parent) { var e = document.createElementNS(NS, tag); for (var k in at) e.setAttribute(k, at[k]); (parent || svg).appendChild(e); return e; }
  function txt(x, y, s, at, parent) { var t = el("text", Object.assign({ x: x, y: y }, at || {}), parent); t.textContent = s; return t; }
  var PW = 420, PH = 410;

  /* ---------- the steps ---------- */
  function tbl(cols, rows) {
    var h = '<div class="st-wrap"><table class="st-tbl"><tr>' + cols.map(function (c) { return "<th>" + c + "</th>"; }).join("") + "</tr>";
    rows.forEach(function (r) { h += "<tr>" + r.map(function (c) { return "<td>" + c + "</td>"; }).join("") + "</tr>"; });
    return h + "</table></div>";
  }
  function span(v, k) { return '<span class="' + (v > 1e-12 ? "st-pos" : v < -1e-12 ? "st-neg" : "") + '">' + f(v, k) + "</span>"; }
  var corner = 3;                       // the corner shown in the network picture: (1, 1)
  var SEED0 = 4, ETA0 = 1, STEPS0 = 3000;
  var tcache = {};
  function trainedFor() {               // the network of steps 12-13: Hn hidden units, ACT, seed 4, eta 1, 3000 steps
    var key = dataKey + Hn + ACT;
    if (!tcache[key]) { var R = trainNet(initNet(Hn, ACT, SEED0), data, ETA0, STEPS0); tcache[key] = { N: R.N, L: R.path[R.path.length - 1], L0: R.path[0], acc: accuracy(R.N, data) }; }
    return tcache[key];
  }
  var APPROX = [3, 6, 12].map(function (n) { return { n: n, R: approx(n) }; });
  var nApprox = 6;
  function getSteps() {
    var st = [], rows = XOR.map(function (p) { var F = forward(HAND, p); return { p: p, F: F }; }), C = rows[corner];
    var cornerBtns = '<div class="mf-btns">Corner: ' + XOR.map(function (p, i) { return '<button type="button" data-corner="' + i + '"' + (i === corner ? ' class="on"' : "") + ">(" + p[0] + ", " + p[1] + ")</button>"; }).join("") + "</div>";
    // ---------------- 1 · from one neuron to a layer ----------------
    st.push({ phase: "n", title: "From one neuron to a layer",
      text: "One perceptron cannot compute XOR (E4.1): its boundary is a single line. So put <b>two</b> neurons side by side, a <b>hidden layer</b>, and feed both of their outputs into a third neuron. Each hidden neuron computes its own weighted sum $z_j$ and passes it through the activation $\\operatorname{ReLU}(z) = \\max(0, z)$; the output neuron adds up the hidden outputs with its own weights. Every arrow in the picture is one weight. These particular weights are set by hand (they are the example of Goodfellow, Bengio and Courville's <i>Deep Learning</i>, §6.1); later we let gradient descent find weights by itself.",
      tex: ["z_1 = x_1 + x_2, \\qquad z_2 = x_1 + x_2 - 1", "h_j = \\operatorname{ReLU}(z_j) = \\max(0, z_j), \\qquad o = h_1 - 2h_2"],
      html: cornerBtns,
      show: { view: "net" } });
    st.push({ phase: "n", title: "The forward pass for one corner",
      text: "Feeding an input through the layers, left to right, is the <b>forward pass</b>. For the corner $\\mathbf x = (" + C.p[0] + ", " + C.p[1] + ")$: the hidden neurons compute $z_1 = " + f(C.F.z[0]) + "$ and $z_2 = " + f(C.F.z[1]) + "$, ReLU " + (C.F.z[1] < 0 ? "turns the negative $z_2$ into 0" : "leaves both unchanged") + ", and the output neuron gives $o = " + f(C.F.h[0]) + " - 2\\cdot " + fp(C.F.h[1]) + " = " + f(C.F.o) + "$. XOR of " + C.p[0] + " and " + C.p[1] + " is " + C.p[2] + ". Choose another corner with the buttons; the picture shows every value.",
      tex: ["\\mathbf z = \\mathbf W^{(1)\\top}\\mathbf x + \\mathbf b^{(1)} = " + vec(C.F.z), "\\mathbf h = \\operatorname{ReLU}(\\mathbf z) = " + vec(C.F.h), "o = \\mathbf w^{(2)\\top}\\mathbf h + b^{(2)} = 1\\cdot " + fp(C.F.h[0]) + " - 2\\cdot " + fp(C.F.h[1]) + " = " + f(C.F.o)],
      html: cornerBtns,
      show: { view: "net", values: true } });
    st.push({ phase: "n", title: "All four corners: exactly XOR",
      text: "The same forward pass for all four corners. The output is exactly XOR: 0, 1, 1, 0. Look at the hidden columns: the corners $(0,1)$ and $(1,0)$ get the <b>same</b> hidden values $(1, 0)$. The hidden layer has merged the two corners of class 1 into one point; that is what makes the problem easy for the output neuron.",
      html: tbl(["x₁", "x₂", "z₁", "z₂", "h₁", "h₂", "o", "XOR"], rows.map(function (r) { return [r.p[0], r.p[1], f(r.F.z[0]), span(r.F.z[1]), f(r.F.h[0]), f(r.F.h[1]), "<b>" + f(r.F.o) + "</b>", r.p[2]]; })),
      show: { view: "net", values: true } });
    // ---------------- 2 · the warp ----------------
    st.push({ phase: "w", title: "The linear part maps the plane",
      text: "Look at the hidden layer as a map from the input plane $(x_1, x_2)$ to the hidden plane $(z_1, z_2)$. The grid and the four corners move to their images; press <b>Play the warp</b> to watch. Both hidden neurons see the same sum $x_1 + x_2$ (the two columns of $\\mathbf W^{(1)}$ are equal), so the whole plane is squashed onto the line $z_2 = z_1 - 1$. The corners $(0,1)$ and $(1,0)$ land on the same point.",
      tex: ["\\begin{pmatrix} z_1 \\\\ z_2 \\end{pmatrix} = \\begin{pmatrix} 1 & 1 \\\\ 1 & 1 \\end{pmatrix}\\begin{pmatrix} x_1 \\\\ x_2 \\end{pmatrix} + \\begin{pmatrix} 0 \\\\ -1 \\end{pmatrix}"],
      show: { view: "warp", N: HAND, d: XOR, t: 1 } });
    st.push({ phase: "w", title: "ReLU folds it",
      text: "ReLU replaces every negative coordinate by 0. The part of the line with $z_2 < 0$ is folded flat onto the $h_1$-axis, and the corner $(0,0)$, at $z = (0, -1)$, moves to $h = (0, 0)$. The map from $\\mathbf x$ to $\\mathbf h$ is no longer straight: it bends where a hidden neuron switches on. This bend is what a single layer of weights cannot do.",
      tex: ["h_1 = \\max(0, z_1), \\qquad h_2 = \\max(0, z_2)", "(0,0) \\mapsto (0,0), \\qquad (1,1) \\mapsto (2,1)", "(0,1) \\mapsto (1,0), \\qquad (1,0) \\mapsto (1,0)"],
      show: { view: "warp", N: HAND, d: XOR, t: 2 } });
    st.push({ phase: "w", title: "One straight line in the hidden space",
      text: "In the hidden space the class-1 point $(1, 0)$ lies on one side of a straight line and the two class-0 points $(0,0)$ and $(2,1)$ on the other. The output neuron is just a perceptron on $(h_1, h_2)$: it predicts 1 where $o = h_1 - 2h_2 > 0.5$. <b>The hidden layer has made XOR linearly separable</b>; the output neuron draws the line.",
      tex: ["o = h_1 - 2h_2 = 0.5 \\quad\\text{(purple line)}", "o(0,0) = 0, \\quad o(1,0) = 1, \\quad o(2,1) = 0"],
      show: { view: "warp", N: HAND, d: XOR, t: 2, outLine: true } });
    st.push({ phase: "w", title: "Back in the input space: two lines",
      text: "Pulled back to the input plane, the region $o > 0.5$ is a band between two parallel lines. Along the direction $s = x_1 + x_2$ the output rises with slope 1 while only the first neuron is on ($0 \\le s \\le 1$), then falls with slope $-1$ once the second switches on ($s > 1$). So $o > 0.5$ exactly when $0.5 < x_1 + x_2 < 1.5$. Each hidden neuron contributes one bend; the output combines them. With more hidden neurons there are more bends, and the regions can take almost any shape.",
      tex: ["o = \\begin{cases} 0 & s < 0 \\\\ s & 0 \\le s \\le 1 \\\\ 2 - s & s > 1 \\end{cases} \\qquad s = x_1 + x_2", "o > 0.5 \\iff 0.5 < x_1 + x_2 < 1.5"],
      show: { view: "warp", N: HAND, d: XOR, t: 0, regions: true } });
    // ---------------- 3 · matrix form ----------------
    var X = XOR.map(function (p) { return [p[0], p[1]]; }), Z = matmul(X, HAND.W1).map(function (r) { return r.map(function (v, j) { return v + HAND.b1[j]; }); }), Hm = Z.map(function (r) { return r.map(function (v) { return Math.max(0, v); }); });
    var O = matmul(Hm, HAND.W2.map(function (w) { return [w]; }));
    st.push({ phase: "m", title: "A whole batch at once",
      text: "Computers do not loop over the corners: they stack the $n = 4$ inputs as the rows of a matrix $\\mathbf X$ ($4 \\times 2$) and compute each layer with one matrix product. $\\mathbf X\\mathbf W^{(1)}$ multiplies every input by every hidden neuron's weights at once ($4 \\times 2$ times $2 \\times 2$ gives $4 \\times 2$); the bias row is added to every row (broadcasting) and ReLU acts element by element. The output layer is $\\mathbf H\\mathbf w^{(2)}$ ($4 \\times 2$ times $2 \\times 1$). <b>Checking shapes</b> is the most useful debugging habit in deep learning: the inner sizes must match.",
      tex: ["\\mathbf X\\mathbf W^{(1)} = " + bm(X, 0) + bm(HAND.W1, 0) + " = " + bm(matmul(X, HAND.W1), 0),
        "\\mathbf Z = \\mathbf X\\mathbf W^{(1)} + \\begin{bmatrix} 0 & -1 \\end{bmatrix} = " + bm(Z, 0), "\\mathbf H = \\operatorname{ReLU}(\\mathbf Z) = " + bm(Hm, 0),
        "\\mathbf o = \\mathbf H\\mathbf w^{(2)} + b^{(2)} = " + bm(Hm, 0) + "\\begin{bmatrix} 1 \\\\ -2 \\end{bmatrix} + 0 = " + bm(O, 0)],
      show: { view: "net", shapes: true } });
    st.push({ phase: "m", title: "Counting the parameters",
      text: "Every layer has one weight per arrow and one bias per neuron: a layer from $d$ to $h$ neurons has $d\\cdot h + h = (d + 1)\\,h$ parameters. The XOR network $2 \\to 2 \\to 1$ has $3 \\cdot 2 + 3 \\cdot 1 = 9$. The network in the d2l figure on this page, $4 \\to 5 \\to 3$, has $5 \\cdot 5 + 6 \\cdot 3 = 43$.",
      tex: ["\\#\\text{params}(d \\to h \\to q) = (d + 1)\\,h + (h + 1)\\,q", "2 \\to 2 \\to 1: \\ 3\\cdot 2 + 3 \\cdot 1 = " + nParams([2, 2, 1]), "4 \\to 5 \\to 3: \\ 5 \\cdot 5 + 6 \\cdot 3 = " + nParams([4, 5, 3])],
      show: { view: "net", shapes: true } });
    // ---------------- 4 · why the activation matters ----------------
    var Wc = matmul(HAND.W1, HAND.W2.map(function (w) { return [w]; })).map(function (r) { return r[0]; }), bc = HAND.b1[0] * HAND.W2[0] + HAND.b1[1] * HAND.W2[1] + HAND.b2;
    var LIN = { W1: [[Wc[0]], [Wc[1]]], b1: [bc], W2: [1], b2: 0, act: "linear", out: "linear" };
    var linOut = XOR.map(function (p) { return Wc[0] * p[0] + Wc[1] * p[1] + bc; });
    st.push({ phase: "a", title: "Without the activation, the layers collapse",
      text: "Remove ReLU and the network is two linear maps in a row, which is again one linear map: $\\mathbf W = \\mathbf W^{(1)}\\mathbf w^{(2)}$ and $b = \\mathbf b^{(1)}\\mathbf w^{(2)} + b^{(2)}$. Here $o = " + lin2(Wc, bc) + "$, a single line, so it can only cut the plane in two halves: the outputs at the four corners are " + linOut.map(function (v) { return f(v); }).join(", ") + ", and with the threshold 0.5 it calls $(0,0)$ class 1. Depth without a nonlinearity adds parameters but no power.",
      tex: ["\\mathbf W = \\mathbf W^{(1)}\\mathbf w^{(2)} = \\begin{bmatrix} 1 & 1 \\\\ 1 & 1 \\end{bmatrix}\\begin{bmatrix} 1 \\\\ -2 \\end{bmatrix} = " + bm(Wc.map(function (v) { return [v]; }), 0), "b = \\mathbf b^{(1)}\\mathbf w^{(2)} + b^{(2)} = 0\\cdot 1 + (-1)(-2) + 0 = " + f(bc), "\\big(o(0,0),\\ o(0,1),\\ o(1,0),\\ o(1,1)\\big) = " + vec(linOut)],
      show: { view: "warp", N: LIN, d: XOR, t: 0, regions: true, linear: true } });
    var A = APPROX.filter(function (a) { return a.n === nApprox; })[0] || { n: nApprox, R: approx(nApprox) };
    st.push({ phase: "a", title: "Enough neurons approximate any curve",
      text: "Each ReLU neuron $\\max(0, x - c)$ is a hinge: flat, then a straight rise from the kink $c$. Adding $n$ hinges with suitable output weights gives a curve made of $n$ straight pieces on $[0, 1]$, and more pieces follow any continuous curve more closely. Here the curve $g(x) = \\sin 2\\pi x + 0.5x$ is approximated with kinks at $0, \\tfrac1n, \\tfrac2n, \\dots$ and output weights fitted by least squares: the largest error is " + APPROX.map(function (a) { return f(a.R.err, 3) + " with " + a.n; }).join(", ") + " neurons. The <b>universal approximation theorem</b> says this works for any continuous function on a bounded region, with one hidden layer that is wide enough. It does not say how many neurons are needed, or that gradient descent will find the weights.",
      tex: ["\\hat g(x) = a_0 + \\sum_{k=0}^{n-1} a_k \\max\\!\\big(0,\\ x - \\tfrac{k}{n}\\big)", "n = " + A.n + ": \\quad \\max_x |\\hat g(x) - g(x)| = " + f(A.R.err, 3)],
      html: '<div class="mf-btns">Hidden neurons: ' + [1, 2, 3, 6, 12, 20].map(function (n) { return '<button type="button" data-n="' + n + '"' + (n === nApprox ? ' class="on"' : "") + ">" + n + "</button>"; }).join("") + "</div>",
      show: { view: "approx", n: A.n } });
    // ---------------- 5 · learning the hidden layer ----------------
    var T = trainedFor(), Nt = T.N, n = data.length;
    st.push({ phase: "t", title: "Learning the hidden layer",
      text: "In practice nobody sets the weights by hand. Start from small random weights and let gradient descent minimise the cross-entropy (as in E1.6, with a sigmoid output); backpropagation (E4.4) supplies the gradient of every weight. Here a network with " + Hn + " hidden " + ACT + " unit" + (Hn > 1 ? "s" : "") + " is trained on the " + n + " points of <i>" + PRESETS[dataKey].label.replace(/ \(.*/, "") + "</i> for " + STEPS0 + " steps with $\\eta = " + ETA0 + "$: the loss falls from " + f(T.L0) + " to " + f(T.L) + " and " + Math.round(T.acc * n) + " of " + n + " points are right." + (T.acc < 1 ? " Not every point: change the number of hidden units under <i>Train it yourself</i> and compare." : ""),
      tex: ["p = \\sigma\\big(\\mathbf w^{(2)\\top}\\tanh(\\mathbf W^{(1)\\top}\\mathbf x + \\mathbf b^{(1)}) + b^{(2)}\\big)".replace("\\tanh", ACT === "relu" ? "\\operatorname{ReLU}" : "\\tanh"), "L = -\\frac1n\\sum_i \\big[y_i\\log p_i + (1 - y_i)\\log(1 - p_i)\\big]", "L:\\ " + f(T.L0) + " \\;\\to\\; " + f(T.L) + " \\quad (" + STEPS0 + "\\text{ steps})"],
      show: { view: "warp", N: Nt, d: data, t: 0, regions: true } });
    var centreHtml = "", centreTxt = "";
    if (dataKey === "xorc" && Hn === 2) {
      var CEN = [[-1, -1, 0], [1, 1, 0], [-1, 1, 1], [1, -1, 1]].map(function (c) { return { c: c, h: forward(Nt, c).h }; });
      centreHtml = tbl(["cloud centre", "class", "h₁", "h₂"], CEN.map(function (q) { return ["(" + q.c[0] + ", " + q.c[1] + ")", '<span style="color:' + ccol(q.c[2]) + '">' + q.c[2] + "</span>", f(q.h[0], 2), f(q.h[1], 2)]; }));
      var dd = function (u, v) { return Math.hypot(u.h[0] - v.h[0], u.h[1] - v.h[1]); };
      var merged = [dd(CEN[0], CEN[1]) < 0.1 ? 0 : null, dd(CEN[2], CEN[3]) < 0.1 ? 1 : null].filter(function (v) { return v !== null; });
      var v1 = [Nt.W1[0][0], Nt.W1[1][0]], v2 = [Nt.W1[0][1], Nt.W1[1][1]], cs = (v1[0] * v2[0] + v1[1] * v2[1]) / Math.hypot(v1[0], v1[1]) / Math.hypot(v2[0], v2[1]);
      if (Math.abs(cs) > 0.95) centreTxt += " Move the slider to <i>linear</i>: the weight vectors of the two hidden neurons point in almost the same direction (cosine " + f(cs, 3) + "), so after the linear part the clouds lie almost on one line — the hand-made network did the same.";
      centreTxt += " The table shows where the four cloud centres land: with weights this large " + ACT + " pushes them into the corners of the square" +
        (merged.length === 1 ? ", and the two clouds of class " + merged[0] + " land in the <b>same</b> corner — the hand-made network merged its two class-1 corners in the same way." : ".");
    }
    st.push({ phase: "t", title: "What the trained hidden layer does",
      text: (Hn === 2 ? "Press <b>Play the warp</b>: the trained hidden layer moves the plane by its linear part and then squeezes it with " + ACT + (ACT === "tanh" ? " into the square between −1 and 1" : "") + ". In the hidden space the two classes lie on opposite sides of one straight line, the purple line where the output neuron's score is 0." + centreTxt + " Nobody told the network to do this; gradient descent found a warp that makes the output neuron's job easy." :
        "This network has " + Hn + " hidden units, so its hidden space has " + Hn + " dimensions; the picture shows only the first two, and the output line cannot be drawn in them. Set <i>Hidden units</i> to 2 to see the whole warp.") +
        " Deeper networks repeat the trick: every layer warps the result of the previous one.",
      tex: ["\\mathbf x \\;\\xrightarrow{\\ \\text{linear}\\ }\\; \\mathbf z \\;\\xrightarrow{\\ \\text{" + ACT + "}\\ }\\; \\mathbf h \\;\\xrightarrow{\\ \\text{one line}\\ }\\; p"],
      html: centreHtml,
      show: { view: "warp", N: Nt, d: data, t: 2, outLine: Hn === 2 } });
    return st;
  }

  /* ---------- drawing: the network diagram ---------- */
  function drawNet() {
    var P = { x1: [70, 120], x2: [70, 290], h1: [215, 120], h2: [215, 290], o: [355, 205] };
    var F = forward(HAND, XOR[corner]), vals = show.values, shp = show.shapes;
    var edges = [["x1", "h1", 1, 0.5], ["x2", "h1", 1, 0.24], ["x1", "h2", 1, 0.24], ["x2", "h2", 1, 0.5], ["h1", "o", 1, 0.45], ["h2", "o", -2, 0.45]];
    txt(PW / 2, 26, shp ? "Shapes for a batch of n = 4 inputs" : vals ? "Forward pass for x = (" + XOR[corner][0] + ", " + XOR[corner][1] + ")" : "A 2 → 2 → 1 network that computes XOR", { "text-anchor": "middle", "font-size": 14, "font-weight": 700, fill: INK });
    edges.forEach(function (e) {
      var a = P[e[0]], b = P[e[1]], ang = Math.atan2(b[1] - a[1], b[0] - a[0]);
      var x1 = a[0] + 26 * Math.cos(ang), y1 = a[1] + 26 * Math.sin(ang), x2 = b[0] - 26 * Math.cos(ang), y2 = b[1] - 26 * Math.sin(ang);
      el("line", { x1: x1, y1: y1, x2: x2, y2: y2, stroke: e[2] > 0 ? "#64748b" : RED, "stroke-width": Math.abs(e[2]) * 1.5 });
      var mx = x1 + e[3] * (x2 - x1), my = y1 + e[3] * (y2 - y1);
      txt(mx, my - 6, f(e[2]), { "text-anchor": "middle", "font-size": 12.5, "font-weight": 700, fill: PURPLE, class: "mf-lab" });
    });
    [["h1", HAND.b1[0]], ["h2", HAND.b1[1]], ["o", HAND.b2]].forEach(function (q) {
      txt(P[q[0]][0], P[q[0]][1] + 44, "b = " + f(q[1]), { "text-anchor": "middle", "font-size": 12.5, "font-weight": 700, fill: PURPLE, class: "mf-lab" });
    });
    function node(k, label, sub, fill) {
      var p = P[k], r = 26;
      el("circle", { cx: p[0], cy: p[1], r: r, fill: fill || "#fff", stroke: INK, "stroke-width": 1.6 });
      txt(p[0], p[1] + (sub ? -2 : 5), label, { "text-anchor": "middle", "font-size": 14, "font-weight": 700, fill: INK });
      if (sub) txt(p[0], p[1] + 13, sub, { "text-anchor": "middle", "font-size": 10.5, fill: MUTED });
    }
    node("x1", vals ? String(XOR[corner][0]) : "x₁", vals ? "x₁" : ""); node("x2", vals ? String(XOR[corner][1]) : "x₂", vals ? "x₂" : "");
    node("h1", vals ? f(F.h[0]) : "h₁", vals ? "h₁" : "ReLU", "#fff7ed"); node("h2", vals ? f(F.h[1]) : "h₂", vals ? "h₂" : "ReLU", "#fff7ed");
    node("o", vals ? f(F.o) : "o", vals ? "o" : "", "#ede9fe");
    if (vals) {
      txt(P.h1[0], P.h1[1] - 34, "z₁ = " + f(F.z[0]), { "text-anchor": "middle", "font-size": 12, fill: INK, class: "mf-lab" });
      txt(P.h2[0], P.h2[1] - 34, "z₂ = " + f(F.z[1]) + (F.z[1] < 0 ? " → 0" : ""), { "text-anchor": "middle", "font-size": 12, fill: F.z[1] < 0 ? RED : INK, class: "mf-lab" });
      txt(P.o[0], P.o[1] + 62, "XOR = " + XOR[corner][2], { "text-anchor": "middle", "font-size": 12.5, "font-weight": 700, fill: ccol(XOR[corner][2]) });
    }
    txt(P.x1[0], 395, "input", { "text-anchor": "middle", "font-size": 11.5, fill: MUTED }); txt(P.h1[0], 395, "hidden layer", { "text-anchor": "middle", "font-size": 11.5, fill: MUTED }); txt(P.o[0], 395, "output", { "text-anchor": "middle", "font-size": 11.5, fill: MUTED });
    if (shp) {
      var lab = [[P.x1[0], 66, "X: n × 2"], [(P.x1[0] + P.h1[0]) / 2, 54, "W⁽¹⁾: 2 × 2"], [P.h1[0], 66, "H: n × 2"], [(P.h1[0] + P.o[0]) / 2 + 10, 92, "w⁽²⁾: 2 × 1"], [P.o[0], 140, "o: n × 1"]];
      lab.forEach(function (l) { txt(l[0], l[1], l[2], { "text-anchor": "middle", "font-size": 12.5, "font-weight": 700, fill: AMBER, class: "mf-lab" }); });
      txt(PW / 2, 375, "parameters: 2·2 + 2 = 6 (hidden) + 2·1 + 1 = 3 (output) = 9", { "text-anchor": "middle", "font-size": 12, fill: INK });
    }
  }

  /* ---------- drawing: the warp ---------- */
  var tNow = isFinite(parseFloat(hash.t)) ? Math.min(2, Math.max(0, parseFloat(hash.t))) : null;
  function mapAt(N, x, t) {            // position of input x at stage t: 0 input, 1 after the linear part, 2 after the activation
    var F = forward(N, x), z = [F.z[0], N.b1.length > 1 ? F.z[1] : 0], h = [F.h[0], N.b1.length > 1 ? F.h[1] : 0];
    if (N.act === "linear") return t <= 0 ? x : [x[0], x[1]];
    if (t <= 1) return [x[0] + t * (z[0] - x[0]), x[1] + t * (z[1] - x[1])];
    var u = t - 1; return [z[0] + u * (h[0] - z[0]), z[1] + u * (h[1] - z[1])];
  }
  function viewOf(N, d, t, IV) {        // the box that holds the grid and the points at stage t
    var xs = [], ys = [];
    for (var i = 0; i <= 10; i++) for (var j = 0; j <= 10; j++) { var p = mapAt(N, [IV.lo + (IV.hi - IV.lo) * i / 10, IV.lo + (IV.hi - IV.lo) * j / 10], t); xs.push(p[0]); ys.push(p[1]); }
    d.forEach(function (p) { var q = mapAt(N, p, t); xs.push(q[0]); ys.push(q[1]); });
    var x0 = Math.min.apply(null, xs), x1 = Math.max.apply(null, xs), y0 = Math.min.apply(null, ys), y1 = Math.max.apply(null, ys);
    var c = [(x0 + x1) / 2, (y0 + y1) / 2], s = Math.max(x1 - x0, y1 - y0, 0.5) * 0.56;
    return { x0: c[0] - s, x1: c[0] + s, y0: c[1] - s, y1: c[1] + s };
  }
  function drawWarp() {
    var N = show.N || cur, d = show.d || data, isX = d === XOR, IV = isX ? { lo: -0.5, hi: 1.5 } : { lo: -2, hi: 2 };
    var t = tNow != null ? tNow : show.t || 0;
    var V = viewOf(N, d, t, IV), L = 46, R = PW - 12, T = 34, B = PH - 40;
    function X(v) { return L + (v - V.x0) / (V.x1 - V.x0) * (R - L); } function Y(v) { return B - (v - V.y0) / (V.y1 - V.y0) * (B - T); }
    var defs = el("defs", {}), cp = el("clipPath", { id: "mf-clip" }, defs); el("rect", { x: L, y: T, width: R - L, height: B - T }, cp);
    el("rect", { x: L, y: T, width: R - L, height: B - T, fill: "#fcfcfd", stroke: "#9aa5b1" });
    var g = el("g", { "clip-path": "url(#mf-clip)" });
    // prediction dots on a fine grid of inputs, moved with the plane
    var M = 26;
    if (t < 0.001) {                  // the input space: fill the predicted regions
      var G = 72, cw = (IV.hi - IV.lo) / G;
      for (var gi = 0; gi < G; gi++) for (var gj = 0; gj < G; gj++) {
        var xc = [IV.lo + (gi + 0.5) * cw, IV.lo + (gj + 0.5) * cw];
        el("rect", { x: X(xc[0] - cw / 2) - 0.3, y: Y(xc[1] + cw / 2) - 0.3, width: X(cw) - X(0) + 0.6, height: Y(0) - Y(cw) + 0.6, fill: predict(N, xc) ? "#c9d6f6" : "#f6cfca" }, g);
      }
      M = -1;
    }
    for (var i = 0; i <= M; i++) for (var j = 0; j <= M; j++) {
      var x = [IV.lo + (IV.hi - IV.lo) * i / M, IV.lo + (IV.hi - IV.lo) * j / M], q = mapAt(N, x, t), c = predict(N, x);
      el("circle", { cx: X(q[0]), cy: Y(q[1]), r: 2.6, fill: c ? "#a9bdf0" : "#f0b2ab", opacity: show.regions || t > 0 ? 0.9 : 0.5 }, g);
    }
    // grid lines of the input plane, moved with it
    for (var k = 0; k <= 8; k++) {
      var v = IV.lo + (IV.hi - IV.lo) * k / 8, d1 = "", d2 = "";
      for (var m = 0; m <= 40; m++) {
        var w = IV.lo + (IV.hi - IV.lo) * m / 40, a = mapAt(N, [v, w], t), b = mapAt(N, [w, v], t);
        d1 += (m ? "L" : "M") + X(a[0]).toFixed(1) + "," + Y(a[1]).toFixed(1); d2 += (m ? "L" : "M") + X(b[0]).toFixed(1) + "," + Y(b[1]).toFixed(1);
      }
      el("path", { d: d1, fill: "none", stroke: "#64748b", "stroke-width": 0.8, opacity: 0.55 }, g); el("path", { d: d2, fill: "none", stroke: "#64748b", "stroke-width": 0.8, opacity: 0.55 }, g);
    }
    // axes of the current space
    if (V.x0 < 0 && V.x1 > 0) el("line", { x1: X(0), x2: X(0), y1: T, y2: B, stroke: INK, "stroke-width": 1 }, g);
    if (V.y0 < 0 && V.y1 > 0) el("line", { x1: L, x2: R, y1: Y(0), y2: Y(0), stroke: INK, "stroke-width": 1 }, g);
    if (show.outLine && t >= 1.999 && N.b1.length === 2) {   // where the output neuron's score is at its threshold
      var thr = N.out === "sigmoid" ? 0 : 0.5, w1 = N.W2[0], w2 = N.W2[1], b0 = N.b2 - thr, pts = [];
      if (Math.abs(w2) > 1e-9) pts = [[V.x0, -(b0 + w1 * V.x0) / w2], [V.x1, -(b0 + w1 * V.x1) / w2]]; else if (Math.abs(w1) > 1e-9) pts = [[-b0 / w1, V.y0], [-b0 / w1, V.y1]];
      if (pts.length) el("line", { x1: X(pts[0][0]), y1: Y(pts[0][1]), x2: X(pts[1][0]), y2: Y(pts[1][1]), stroke: PURPLE, "stroke-width": 2.6 }, g);
    }
    var big = d.length > 8;
    d.forEach(function (p) {
      var q = mapAt(N, p, t), wrong = predict(N, p) !== p[2];
      el("circle", { cx: X(q[0]), cy: Y(q[1]), r: big ? 5 : 9, fill: ccol(p[2]), stroke: wrong ? "#111" : "#fff", "stroke-width": wrong ? 2.4 : 1.6 }, g);
      if (isX) {
        var same = t > 0.6 && !show.linear && N === HAND;   // (0, 1) and (1, 0) land on the same point
        if (same && p[0] === 1 && p[1] === 0) return;
        txt(X(q[0]) + 11, Y(q[1]) - 9, same && p[0] === 0 && p[1] === 1 ? "(0, 1) and (1, 0)" : "(" + p[0] + ", " + p[1] + ")", { "font-size": 11.5, fill: INK, class: "mf-lab" }, g);
      }
    });
    if (!isX && dataKey === "xorc" && N.b1.length === 2 && N !== HAND && (Math.abs(t - 1) < 0.002 || t > 1.998)) {   // where the four cloud centres land
      var groups = [];
      [[-1, -1], [1, 1], [-1, 1], [1, -1]].forEach(function (c) {
        var q = mapAt(N, c, t), gg = groups.filter(function (g0) { return Math.hypot(g0.q[0] - q[0], g0.q[1] - q[1]) < 0.12 * (V.x1 - V.x0); })[0];
        if (gg) gg.c.push(c); else groups.push({ q: q, c: [c] });
      });
      groups.forEach(function (g0) {
        var px = X(g0.q[0]), py = Y(g0.q[1]), right = px > (L + R) / 2, below = py > (T + B) / 2;
        el("circle", { cx: px, cy: py, r: 13, fill: "none", stroke: INK, "stroke-width": 1.4, "stroke-dasharray": "3 2" }, g);
        txt(px + (right ? -16 : 16), py + (below ? -16 : 22), "centre" + (g0.c.length > 1 ? "s " : " ") + g0.c.map(function (c) { return "(" + c[0] + ", " + c[1] + ")"; }).join(" and "), { "text-anchor": right ? "end" : "start", "font-size": 11.5, "font-weight": 700, fill: INK, class: "mf-lab" }, g);
      });
    }
    var names = t < 0.5 ? ["x₁", "x₂"] : t < 1.5 ? ["z₁", "z₂"] : ["h₁", "h₂"];
    if (N.b1.length > 2 && t >= 0.5) names = names.map(function (s) { return s + " (of " + N.b1.length + ")"; });
    txt((L + R) / 2, PH - 8, names[0], { "text-anchor": "middle", "font-size": 13, fill: INK }); txt(14, (T + B) / 2, names[1], { "text-anchor": "middle", "font-size": 13, fill: INK });
    [V.x0, V.x1].forEach(function (v, k2) { txt(k2 ? R : L, B + 14, f(v, 1), { "text-anchor": k2 ? "end" : "start", "font-size": 10, fill: MUTED }); });
    [V.y0, V.y1].forEach(function (v, k2) { txt(L - 4, k2 ? T + 8 : B, f(v, 1), { "text-anchor": "end", "font-size": 10, fill: MUTED }); });
    txt(PW / 2, 22, show.linear ? "Without ReLU: one linear map, one straight boundary" : t < 0.5 ? "Input space" : t < 1.5 ? (t < 0.999 ? "Input space → linear part" : "After the linear part: z") : (t < 1.999 ? "Linear part → activation" : "Hidden space: h"), { "text-anchor": "middle", "font-size": 14, "font-weight": 700, fill: INK });
    app.querySelector("#mf-tl").textContent = show.linear ? "" : t < 0.5 ? "input" : t < 1.5 ? "linear" : "activation";
    app.querySelector("#mf-t").value = Math.round(t * 100);
  }

  /* ---------- drawing: universal approximation ---------- */
  function drawApprox() {
    var A = approx(show.n || nApprox), L = 46, R = PW - 12, T = 40, B = PH - 44, y0 = -1.4, y1 = 1.9;
    function X(v) { return L + v * (R - L); } function Y(v) { return B - (v - y0) / (y1 - y0) * (B - T); }
    txt(PW / 2, 24, (show.n || nApprox) + " ReLU neuron" + ((show.n || nApprox) > 1 ? "s" : "") + ": largest error " + f(A.err, 3), { "text-anchor": "middle", "font-size": 14, "font-weight": 700, fill: INK });
    el("rect", { x: L, y: T, width: R - L, height: B - T, fill: "#fcfcfd", stroke: "#9aa5b1" });
    el("line", { x1: L, x2: R, y1: Y(0), y2: Y(0), stroke: "#cbd2d9" });
    var n = show.n || nApprox;
    for (var k = 0; k < n; k++) { var c = k / n; el("line", { x1: X(c), x2: X(c), y1: T, y2: B, stroke: AMBER, "stroke-width": 0.8, "stroke-dasharray": "2 3", opacity: 0.7 }); }
    var dt = "", da = "";
    XS.forEach(function (x, i) { dt += (i ? "L" : "M") + X(x).toFixed(1) + "," + Y(target(x)).toFixed(1); da += (i ? "L" : "M") + X(x).toFixed(1) + "," + Y(A.f[i]).toFixed(1); });
    el("path", { d: dt, fill: "none", stroke: MUTED, "stroke-width": 5, opacity: 0.35 });
    el("path", { d: da, fill: "none", stroke: AMBER, "stroke-width": 2.4 });
    for (var t2 = 0; t2 <= 4; t2++) txt(X(t2 / 4), B + 15, f(t2 / 4, 2), { "text-anchor": "middle", "font-size": 10.5, fill: MUTED });
    [-1, 0, 1].forEach(function (v) { txt(L - 5, Y(v) + 4, v, { "text-anchor": "end", "font-size": 10.5, fill: MUTED }); });
    txt((L + R) / 2, PH - 8, "x", { "text-anchor": "middle", "font-size": 13, fill: INK });
  }

  function drawPlot() {
    while (svg.firstChild) svg.removeChild(svg.firstChild);
    var lg = app.querySelector("#mf-legend"), wp = app.querySelector("#mf-warp");
    wp.style.display = show.view === "warp" && !show.linear ? "" : "none";
    if (show.view === "net") { drawNet(); lg.innerHTML = '<span><i style="background:#64748b"></i>positive weight</span><span><i style="background:' + RED + '"></i>negative weight (thicker = larger)</span><span style="color:' + PURPLE + '"><b>b</b> = bias of the neuron</span>'; return; }
    if (show.view === "approx") { drawApprox(); lg.innerHTML = '<span><i style="background:' + MUTED + ';opacity:.5"></i>target g(x)</span><span><i style="background:' + AMBER + '"></i>sum of ReLUs</span><span><i style="background:' + AMBER + ';opacity:.5"></i>kinks (dotted)</span>'; return; }
    drawWarp();
    lg.innerHTML = '<span><i class="sq" style="background:' + BLUE + '"></i>class 1</span><span><i class="sq" style="background:' + RED + '"></i>class 0</span><span><i class="sq" style="background:#a9bdf0"></i>predicted 1</span><span><i class="sq" style="background:#f0b2ab"></i>predicted 0</span>' +
      '<span><i style="background:#64748b"></i>grid of the input plane</span>' + (show.outLine ? '<span><i style="background:' + PURPLE + '"></i>output line</span>' : "") + '<span><i class="sq" style="background:#fff;border:2px solid #111"></i>wrong</span>';
  }

  /* ---------- warp controls ---------- */
  var playing = null;
  app.querySelector("#mf-t").addEventListener("input", function () { tNow = parseInt(this.value, 10) / 100; if (playing) { clearInterval(playing); playing = null; } drawPlot(); });
  app.querySelector("#mf-play").addEventListener("click", function () {
    if (playing) { clearInterval(playing); playing = null; return; }
    var t0 = performance.now();
    playing = setInterval(function () {
      var e = (performance.now() - t0) / 1000, tt = Math.min(2, e / 1.6);      // 1.6 s per stage
      tNow = tt; drawPlot();
      if (tt >= 2) { clearInterval(playing); playing = null; }
    }, 40);
  });

  /* ---------- the "Train it yourself" panel ---------- */
  var seed = SEED0, cur = initNet(Hn, ACT, seed), path = [], tsteps = 0;
  function resetNet() { cur = initNet(Hn, ACT, seed); path = [lossGrad(cur, data).L]; tsteps = 0; }
  function drawTrain() {
    app.querySelector("#mf-h").value = Hn; app.querySelector("#mf-hv").textContent = Hn;
    var n = data.length, acc = accuracy(cur, data);
    app.querySelector("#mf-tstat").innerHTML = "Network 2 → " + Hn + " → 1 (" + ACT + "), " + nParams([2, Hn, 1]) + " parameters, random start #" + seed + ".<br>After <b>" + tsteps + "</b> steps: loss <b>" + f(path[path.length - 1]) + "</b>, " + Math.round(acc * n) + " of " + n + " points right.";
    var c = app.querySelector("#mf-curve"); while (c.firstChild) c.removeChild(c.firstChild);
    var W = 340, H = 150, ml = 34, mb = 22, mt = 10, mr = 8;
    el("rect", { x: ml, y: mt, width: W - ml - mr, height: H - mt - mb, fill: "#fcfcfd", stroke: "#cbd2d9" }, c);
    txt(W / 2, H - 4, "step", { "text-anchor": "middle", "font-size": 10.5, fill: INK }, c);
    txt(10, (mt + H - mb) / 2, "loss", { "text-anchor": "middle", "font-size": 10.5, fill: INK, transform: "rotate(-90 10 " + (mt + H - mb) / 2 + ")" }, c);
    if (path.length < 2) { txt(W / 2, H / 2, "Press 100 steps to start training", { "text-anchor": "middle", "font-size": 11, fill: MUTED }, c); return; }
    var Lm = Math.max.apply(null, path), Tn = path.length - 1, dd = "", stride = Math.max(1, Math.floor(path.length / 300));
    for (var i = 0; i < path.length; i += stride) dd += (dd ? "L" : "M") + (ml + i / Tn * (W - ml - mr)).toFixed(1) + "," + (H - mb - path[i] / Lm * (H - mt - mb)).toFixed(1);
    dd += "L" + (W - mr) + "," + (H - mb - path[Tn] / Lm * (H - mt - mb)).toFixed(1);
    el("path", { d: dd, fill: "none", stroke: AMBER, "stroke-width": 2 }, c);
    txt(ml - 4, mt + 8, f(Lm, 2), { "text-anchor": "end", "font-size": 9.5, fill: MUTED }, c); txt(ml - 4, H - mb, "0", { "text-anchor": "end", "font-size": 9.5, fill: MUTED }, c);
    txt(W - mr, H - mb + 12, tsteps, { "text-anchor": "end", "font-size": 9.5, fill: MUTED }, c);
  }
  function trainBy(k) {
    var eta = parseFloat(app.querySelector("#mf-eta").value), R = trainNet(cur, data, eta, k);
    cur = R.N; path = path.concat(R.path.slice(1)); tsteps += k;
    show = { view: "warp", N: null, d: data, t: 0, regions: true }; tNow = null;
    drawTrain(); drawPlot();
  }
  app.querySelector("#mf-100").addEventListener("click", function () { trainBy(100); });
  app.querySelector("#mf-1k").addEventListener("click", function () { trainBy(1000); });
  app.querySelector("#mf-new").addEventListener("click", function () { seed++; resetNet(); show = { view: "warp", N: null, d: data, t: 0, regions: true }; tNow = null; drawTrain(); drawPlot(); });
  app.querySelector("#mf-warpme").addEventListener("click", function () { show = { view: "warp", N: null, d: data, t: 0, regions: true, outLine: Hn === 2 }; tNow = 0; drawPlot(); app.querySelector("#mf-play").click(); });
  app.querySelector("#mf-h").addEventListener("input", function () { Hn = parseInt(this.value, 10); resetNet(); changed(); });
  app.querySelector("#mf-act").addEventListener("change", function () { ACT = this.value; resetNet(); changed(); });
  sel.addEventListener("change", function () { dataKey = sel.value; data = PRESETS[dataKey].make(); resetNet(); changed(); });
  function changed() { tNow = null; stepper.refresh(); drawTrain(); }
  card.addEventListener("click", function (ev) {
    var b = ev.target.closest("[data-corner]"); if (b) { corner = parseInt(b.getAttribute("data-corner"), 10); stepper.refresh(); return; }
    var nb = ev.target.closest("[data-n]"); if (nb) { nApprox = parseInt(nb.getAttribute("data-n"), 10); stepper.refresh(); }
  });

  var show = {};
  resetNet();
  var stepper = Stepper({
    bar: app.querySelector("#mf-bar"), card: card,
    phases: [{ key: "n", label: "1 · Layer" }, { key: "w", label: "2 · Warp" }, { key: "m", label: "3 · Matrices" }, { key: "a", label: "4 · Activation" }, { key: "t", label: "5 · Learning" }],
    getSteps: getSteps,
    onStep: function (i, s) { show = s.show || {}; if (playing) { clearInterval(playing); playing = null; } tNow = null; drawPlot(); },
    playMs: 4600,
  });
  if (hash.t != null && isFinite(parseFloat(hash.t))) { tNow = Math.min(2, Math.max(0, parseFloat(hash.t))); drawPlot(); }
  window.addEventListener("hashchange", function () {
    var h = U.readHash(), ch = false;
    if (h.data && PRESETS[h.data] && h.data !== dataKey) { dataKey = h.data; sel.value = dataKey; data = PRESETS[dataKey].make(); ch = true; }
    if (h.h && parseInt(h.h, 10) !== Hn) { Hn = Math.min(8, Math.max(1, parseInt(h.h, 10) || 2)); ch = true; }
    if (h.act && (h.act === "relu" ? "relu" : "tanh") !== ACT) { ACT = h.act === "relu" ? "relu" : "tanh"; app.querySelector("#mf-act").value = ACT; ch = true; }
    if (ch) { resetNet(); changed(); }
  });
  drawTrain();
  window.MlpApi = { forward: forward, lossGrad: lossGrad, trainNet: trainNet, initNet: initNet, approx: approx, accuracy: accuracy, nParams: nParams,
    steps: function () { return getSteps(); }, stepper: function () { return stepper; }, getData: function () { return data; }, cur: function () { return cur; } };
}
