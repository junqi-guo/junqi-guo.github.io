/* Gradient descent and feature scaling, step by step: the five students of 03-01, first with one parameter
 * (the slope, intercept held at its best value), then with two (w, b), then with the input measured in minutes,
 * centred and standardised, and finally a curve with two valleys.
 * Self-written for the Hands-on AI Teaching Studio. Licence: MIT.
 * Every number is computed here from the data; demo-builds/check_gd.py runs the same functions
 * and compares paths, gradients, Hessian eigenvalues and step counts with NumPy.
 * URL hash: #step=N, and optionally #eta=.. (applied after the step's own settings), #view=bowl.
 */
/* What the signs of each step mean, by step title; stepper.js shows the line below the formulas. */
if (typeof window !== "undefined") window.StepperSymbols = {
  "The problem: find the bottom without solving": "$x_i$ and $y_i$ are the hours and the score of student $i$, $\\sum_i$ adds up over the five students, and $L$ is the mean squared error.",
  "The slope of the curve points uphill": "$L'$ is the derivative of the loss, $w$ the slope and $b$ the fixed intercept.",
  "One step of gradient descent": "$w_t$ is the slope after $t$ steps, $L'$ the derivative of the loss, and $\\eta$ the learning rate.",
  "What the tangent promises, and what we get": "$L'$ is the derivative at the start $w_0$ and $L''$ the second derivative, the curvature of the loss. $\\iff$ means “exactly when”.",
  "Keep stepping: the steps shrink by themselves": "$w^*$ is the best slope and $L''$ the curvature of the loss.",
  "The learning rate decides everything": "$|\\cdot|$ is the size of a number without its sign, $\\iff$ means “exactly when”, and $w_3$ is the slope after three steps.",
  "The perfect step": "$L''$ is the curvature of the loss and $w_1$ the slope after one step.",
  "Two parameters: the gradient": "$e_i$ is the error of the prediction for student $i$, $n$ the number of students, and $\\partial$ marks a partial derivative.",
  "The first step in two dimensions": "$(w, b)_t$ are the two parameters after $t$ steps, and $\\nabla L$ is the gradient.",
  "The first five steps": "$\\partial L/\\partial w$ and $\\partial L/\\partial b$ are the two parts of the gradient.",
  "The two axes of the valley": "A bar means the mean. $\\lambda$ is an eigenvalue of $H$; $\\lambda_{\\max}$ and $\\lambda_{\\min}$ are the largest and the smallest one.",
  "Why so slow? A long, narrow valley": "$\\lambda_{\\max}$ and $\\lambda_{\\min}$ are the curvatures along the steep and the flat axis.",
  "Change the unit: minutes instead of hours": "$H$ is the matrix of the second derivatives, $\\lambda_{\\max}$ its largest eigenvalue, and $\\kappa$ the condition number.",
  "Centre the input: the tilt disappears": "$u$ is the centred input, $c$ the intercept that belongs to it, and $\\bar u$ the mean of $u$. $H$ is the matrix of the second derivatives and $\\kappa$ the condition number.",
  "Now it takes a handful of steps": "$(w_1, c_1)$ are the slope and the intercept for the centred hours after one step; $b$ belongs to the hours as measured.",
  "Standardise: a perfectly round bowl": "$z$ is the scaled input, and $w_z$ is its slope. $w$ and $b$ belong to the hours again. A bar means the mean.",
  "Four rulers for the same five numbers": "$x$ is the hours as measured, and $z$ is the scaled value.",
  "When the loss is not a bowl": "$f$ is the loss of this example, and $f'$ is its slope.",
  "When to stop, and four bowls compared": "$\\theta$ stands for all parameters, $\\leftarrow$ means “is replaced by”, and $\\lVert\\cdot\\rVert$ is the length. $\\kappa$ is the condition number.",
};
function GdDemo() {
  "use strict";
  var U = window.StepperUtil;
  var app = document.getElementById("app");

  /* ---------- data and the maths ---------- */
  function lcg(seed) { var s = seed >>> 0; return function () { s = (s * 1664525 + 1013904223) >>> 0; return s / 4294967296; }; }
  function gauss(r) { var u = 1 - r(), v = r(); return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v); }
  function cloud(seed, n, lo, hi, w, b, s, k) { var r = lcg(seed), m = Math.pow(10, k), X = [], Y = []; for (var i = 0; i < n; i++) { var x = Math.round((lo + (hi - lo) * r()) * m) / m; X.push(x); Y.push(Math.round((w * x + b + s * gauss(r)) * 100) / 100); } return [X, Y]; }
  var DATA = {
    students: { label: "Five students (the running example)", make: function () { return [[1, 2, 3, 4, 5], [3, 5, 4, 7, 8]]; }, box: [0, 7, 0, 10] },
    offset: { label: "24 points, x far from zero (6 to 14)", make: function () { return cloud(5, 24, 6, 14, 0.8, -6, 0.8, 2); }, box: [0, 16, -8, 8] },
    units: { label: "24 points, x in large units (100 to 300)", make: function () { return cloud(9, 24, 100, 300, 0.02, 1, 0.6, 0); }, box: [0, 320, 0, 9] },
  };
  function mean(a) { var s = 0; for (var i = 0; i < a.length; i++) s += a[i]; return s / a.length; }
  var XS, YS, N, XM, YM, SD, US, ZS, MS, WSTAR, BSTAR, CSTAR, LSTAR, dataKey, edited;
  function setPoints(xs, ys) {
    XS = xs; YS = ys; N = XS.length; XM = mean(XS); YM = mean(YS);
    US = XS.map(function (x) { return x - XM; });                                     // centred input u = x - x̄
    SD = Math.sqrt(mean(US.map(function (u) { return u * u; }))) || 1e-9;              // population standard deviation
    ZS = US.map(function (u) { return u / SD; }); MS = XS.map(function (x) { return 60 * x; });   // standardised; in minutes
    var sxy = 0, sxx = 0; for (var i = 0; i < N; i++) { sxy += US[i] * (YS[i] - YM); sxx += US[i] * US[i]; }
    WSTAR = sxx ? sxy / sxx : 0; BSTAR = YM - WSTAR * XM; CSTAR = YM; LSTAR = loss("2d", WSTAR, BSTAR);   // least squares (03-01)
  }
  function setData(key) { dataKey = key; edited = false; var d = DATA[key].make(); setPoints(d[0], d[1]); }
  // mode "1d": only w, b held at BSTAR; "2d": (w, b) on x; "m": x in minutes; "c": u = x - x̄; "z": z = (x - x̄)/σ; "nc": a curve with two valleys
  function inputs(mode) { return mode === "c" ? US : mode === "z" ? ZS : mode === "m" ? MS : XS; }
  function curve(w) { return w * w * w * w - 4 * w * w + w + 5; }
  function loss(mode, w, b) {
    if (mode === "nc") return curve(w);
    var xs = inputs(mode), bb = mode === "1d" ? BSTAR : b, s = 0;
    for (var i = 0; i < N; i++) { var e = w * xs[i] + bb - YS[i]; s += e * e; }
    return s / N;
  }
  function grad(mode, w, b) {
    if (mode === "nc") return [4 * w * w * w - 8 * w + 1, 0];
    var xs = inputs(mode), bb = mode === "1d" ? BSTAR : b, gw = 0, gb = 0;
    for (var i = 0; i < N; i++) { var e = w * xs[i] + bb - YS[i]; gw += e * xs[i]; gb += e; }
    gw *= 2 / N; gb *= 2 / N;
    return mode === "1d" ? [gw, 0] : [gw, gb];
  }
  function one(mode) { return mode === "1d" || mode === "nc"; }
  function hessian(mode) {
    var xs = inputs(mode), mx2 = mean(xs.map(function (x) { return x * x; })), mx = mode === "c" || mode === "z" ? 0 : mean(xs);
    return mode === "1d" ? [[2 * mx2]] : [[2 * mx2, 2 * mx], [2 * mx, 2]];
  }
  function eig(mode) {   // eigenvalues, largest first
    var H = hessian(mode);
    if (H.length === 1) return [H[0][0]];
    var a = H[0][0], b = H[0][1], d = H[1][1], tr = a + d, det = a * d - b * b, disc = Math.sqrt(Math.max(0, tr * tr / 4 - det));
    return [tr / 2 + disc, det / (tr / 2 + disc)];
  }
  function axesOf(mode) {   // unit eigenvectors [steep, flat]
    var H = hessian(mode), l = eig(mode), v = Math.abs(H[0][1]) < 1e-12 ? (H[0][0] >= H[1][1] ? [1, 0] : [0, 1]) : [H[0][1], l[0] - H[0][0]], n = Math.hypot(v[0], v[1]);
    if (v[0] < 0) n = -n;
    v = [v[0] / n, v[1] / n]; return [v, [-v[1], v[0]]];
  }
  function star(mode) { return mode === "c" ? [WSTAR, CSTAR] : mode === "z" ? [WSTAR * SD, CSTAR] : mode === "m" ? [WSTAR / 60, BSTAR] : [WSTAR, BSTAR]; }
  function toHours(mode, w, b) {   // the same line written as w·x + b with x as measured
    return mode === "c" ? [w, b - w * XM] : mode === "z" ? [w / SD, b - w * XM / SD] : mode === "m" ? [60 * w, b] : [w, mode === "1d" ? BSTAR : b];
  }
  var TOL = 1e-3, MAXSTEPS = 5000, BLOW = 1e6;
  /* run gradient descent: n steps, or until |grad| < TOL when n === "conv". Returns the path. */
  function run(mode, eta, w0, b0, n) {
    var w = w0, b = mode === "1d" ? BSTAR : mode === "nc" ? 0 : b0, path = [], status = "running";
    var lim = n === "conv" ? MAXSTEPS : n;
    for (var t = 0; ; t++) {
      var g = grad(mode, w, b), L = loss(mode, w, b);
      path.push({ t: t, w: w, b: b, gw: g[0], gb: g[1], L: L, gn: Math.hypot(g[0], g[1]) });
      if (!isFinite(L) || L > BLOW) { status = "diverged"; break; }
      if (Math.hypot(g[0], g[1]) < TOL) { status = "converged"; break; }
      if (t >= lim) { status = t >= MAXSTEPS ? "max" : "running"; break; }
      w -= eta * g[0]; if (!one(mode)) b -= eta * g[1];
    }
    return { path: path, status: status };
  }
  /* the number of steps until |grad| < TOL without walking them: along each axis the gradient shrinks by (1 - ηλ) per step */
  function predictSteps(mode, eta, w0, b0) {
    var l0 = eig(mode), l = l0.length > 1 ? l0 : [l0[0], 0], A = l0.length > 1 ? axesOf(mode) : [[1, 0], [0, 1]], g = grad(mode, w0, b0), c = A.map(function (v) { return v[0] * g[0] + v[1] * g[1]; });
    if (eta * l[0] >= 2) return Infinity;
    function norm(t) { return Math.hypot(c[0] * Math.pow(Math.abs(1 - eta * l[0]), t), c[1] * Math.pow(Math.abs(1 - eta * l[1]), t)); }
    if (norm(0) < TOL) return 0;
    var hi = 1; while (norm(hi) >= TOL && hi < 1e15) hi *= 2;
    var lo = Math.floor(hi / 2); while (hi - lo > 1) { var m = Math.floor((lo + hi) / 2); if (norm(m) < TOL) hi = m; else lo = m; }
    return hi;
  }
  /* four ways to rescale a column of numbers */
  function quantile(a, q) { var s = a.slice().sort(function (x, y) { return x - y; }), k = (s.length - 1) * q, i = Math.floor(k); return s[i] + (k - i) * ((i + 1 < s.length ? s[i + 1] : s[i]) - s[i]); }
  function scaler(kind, a) {   // [shift, divisor]
    if (kind === "std") { var m = mean(a); return [m, Math.sqrt(mean(a.map(function (v) { return (v - m) * (v - m); })))]; }
    if (kind === "minmax") { var lo = Math.min.apply(null, a), hi = Math.max.apply(null, a); return [lo, hi - lo]; }
    if (kind === "robust") return [quantile(a, 0.5), quantile(a, 0.75) - quantile(a, 0.25)];
    return [0, 1];
  }
  function kappaOf(xs) { var a = 2 * mean(xs.map(function (x) { return x * x; })), b = 2 * mean(xs), tr = a + 2, det = 2 * a - b * b, d = Math.sqrt(Math.max(0, tr * tr / 4 - det)), l = tr / 2 + d; return l * l / det; }
  setData("students");

  /* ---------- number formatting ---------- */
  function f(v, k) {
    if (!isFinite(v)) return "–";
    if (Math.abs(v) < 5e-13) return "0";
    if (k === "e") return Math.abs(v) >= 1e-3 ? f(v, 4) : v.toExponential(2);
    var s = v.toFixed(k == null ? 4 : k);
    if (s.indexOf(".") >= 0) s = s.replace(/0+$/, "").replace(/\.$/, "");
    if (s === "-0") s = "0";
    return s;
  }
  // "= 1.2" when the printed digits are the exact value, "\\approx 0.0909" when they are rounded; the same for picture labels
  function rounded(v, k) { return isFinite(v) && Math.abs(v - parseFloat(f(v, k))) > 1e-9 * Math.max(1e-3, Math.abs(v)); }
  function rel(vals, k) { return [].concat(vals).some(function (v) { return rounded(v, k); }) ? "\\approx " : "= "; }
  function eq(v, k) { return rel(v, k) + f(v, k); }
  function eqT(v, k) { return ([].concat(v).some(function (x) { return rounded(x, k); }) ? "≈ " : "= ") + (Array.isArray(v) ? "" : f(v, k)); }
  function fp(v, k) { var s = f(v, k); return v < 0 && s !== "0" ? "(" + s + ")" : s; }
  function sgn(v, k) { var s = f(Math.abs(v), k); return (v < 0 ? "- " : "+ ") + s; }
  function vec(a, b, k) { return "(" + f(a, k) + ",\\ " + f(b, k) + ")"; }

  /* ---------- layout ---------- */
  app.innerHTML =
    '<div id="gd-bar"></div>' +
    '<div class="gd-main">' +
    '  <div class="gd-plotbox"><svg id="gd-plot" viewBox="0 0 540 400" role="img" aria-label="Loss curve or loss contour map with the gradient-descent path"></svg>' +
    '    <div class="s2d-row" id="gd-views" style="margin:6px 0 0"><button type="button" id="gd-map">Map from above</button><button type="button" id="gd-bowl">3-D bowl</button><span class="st-hint" id="gd-vhint"></span></div>' +
    '    <div class="st-legend" id="gd-legend"></div></div>' +
    '  <div class="gd-exp"><div id="gd-card"></div></div>' +
    '</div>' +
    '<div class="st-sec" id="gd-play"><h2>Try it yourself</h2>' +
    '  <p>Choose the data, what to optimise and the learning rate, then step or press <b>Watch it walk</b>. Click or tap the map to start from another point. Drag the data points in the small picture to change the problem. Everything follows the same run.</p>' +
    '  <div class="s2d-row"><label class="s2d-label" for="gd-dsel">Data</label><select id="gd-dsel">' + Object.keys(DATA).map(function (k) { return '<option value="' + k + '">' + DATA[k].label + "</option>"; }).join("") + '</select><button type="button" id="gd-dreset">Reset data</button></div>' +
    '  <div class="s2d-row"><label class="s2d-label" for="gd-mode">Optimise</label><select id="gd-mode">' +
    '    <option value="1d">One parameter: slope w (b held at its best value)</option>' +
    '    <option value="2d">w and b, x as measured</option>' +
    '    <option value="m">w and b, x in minutes (60 times larger)</option>' +
    '    <option value="c">w and c, x centred</option>' +
    '    <option value="z">w and c, x standardised</option>' +
    '    <option value="nc">A curve with two valleys</option></select></div>' +
    '  <div class="s2d-row s2d-ctrl"><label class="s2d-label" for="gd-eta">Learning rate η</label><input type="range" id="gd-eta" min="0" max="1000" step="1"><span class="s2d-val" id="gd-etav" style="min-width:70px"></span></div>' +
    '  <div class="st-hint" id="gd-limit"></div>' +
    '  <div class="s2d-row"><button type="button" id="gd-step">Step</button><button type="button" id="gd-ten">10 steps</button><button type="button" id="gd-walk">Watch it walk</button><button type="button" id="gd-conv">Run until it stops</button><button type="button" id="gd-reset">Back to the start</button></div>' +
    '  <div class="s2d-stats" id="gd-status"></div>' +
    '  <div class="st-cols"><div>' +
    '    <svg id="gd-data" viewBox="0 0 320 200" class="gd-small" style="touch-action:none" aria-label="The data and the current line; drag a point to move it"></svg>' +
    '    <div class="st-hint" id="gd-dhint">Drag a point to move it.</div>' +
    '    <div class="st-wrap" id="gd-table"></div>' +
    '  </div><div>' +
    '    <svg id="gd-curve" viewBox="0 0 320 170" class="gd-small" aria-label="Loss minus its minimum against the step number, log scale"></svg>' +
    '    <div class="st-hint">The distance of the loss from its minimum, on a logarithmic scale. A straight line down means: the same factor in every step.</div>' +
    '  </div></div></div>';
  var svg = app.querySelector("#gd-plot"), card = app.querySelector("#gd-card");
  var NS = "http://www.w3.org/2000/svg";
  function el(tag, at, parent) { var e = document.createElementNS(NS, tag); for (var k in at) e.setAttribute(k, at[k]); (parent || svg).appendChild(e); return e; }
  function txt(x, y, s, at, parent) { var t = el("text", Object.assign({ x: x, y: y }, at || {}), parent); t.textContent = s; return t; }
  var COL = { path: "#d97706", pt: "#334e68", star: "#16a34a", tan: "#1d4ed8", arrow: "#b42318", grid: "#e4e7eb", ink: "#1f2933", muted: "#7b8794" };

  /* ---------- state ---------- */
  var S = { mode: "1d", eta: 0.05, w0: 0, b0: 0, n: 0, tangent: true, arrow: false, view: "map", pic: null, axes: false, promise: false };
  var cfgNow = null;                          // the settings of the current step
  var R = null, FULL = null, reveal = null;   // R: the part of the run that is drawn; FULL: the whole run
  var cam = { yaw: -0.5, pitch: 0.75 };
  function etaRange(mode) { if (mode === "nc") return [0.002, 0.2]; var lim = 2 / eig(mode)[0]; return [lim / 100, lim * 1.2]; }
  function etaDefault(mode) {
    if (dataKey === "students" && !edited) return { "1d": 0.05, "2d": 0.05, m: 2.4e-5, c: 0.3, z: 0.5, nc: 0.05 }[mode];
    return mode === "nc" ? 0.05 : parseFloat((1.2 / eig(mode)[0]).toPrecision(2));
  }

  /* ---------- view ---------- */
  var PW = 540, PH = 400, ML = 50, MR = 14, MT = 14, MB = 42;
  // the visible part of the map. For the hours, centred and standardised inputs both axes have the same scale, so right angles look right.
  function V() {
    if (S.mode === "nc") return { x0: -2.4, x1: 2.4, y0: -2, y1: 12 };
    if (S.mode === "1d" && S.promise) {   // room for the end of the tangent and for a loss that grows
      var g1 = grad("1d", S.w0)[0], L1 = loss("1d", S.w0), lo1 = L1 - S.eta * g1 * g1, hi1 = loss("1d", S.w0 - S.eta * g1);
      return { x0: -0.6, x1: 3.0, y0: lo1 < 0 ? lo1 * 1.08 : 0, y1: Math.max(20, hi1 * 1.08) };
    }
    if (S.mode === "1d") { if (dataKey === "students" && !edited) return { x0: -0.6, x1: 3.0, y0: 0, y1: 20 };
      var top = Math.max(loss("1d", S.w0), LSTAR + 1) * 1.2, hw = Math.sqrt((top - LSTAR) / (eig("1d")[0] / 2)); return { x0: WSTAR - hw, x1: WSTAR + hw, y0: 0, y1: top }; }
    var st = star(S.mode), asp = (PW - ML - MR) / (PH - MT - MB);
    if (dataKey === "students" && !edited && S.mode === "2d") return { x0: 1.1 - 3 * asp, x1: 1.1 + 3 * asp, y0: -1.5, y1: 4.5 };
    if (dataKey === "students" && !edited && S.mode === "m") return { x0: (1.1 - 3 * asp) / 60, x1: (1.1 + 3 * asp) / 60, y0: -1.5, y1: 4.5, stretched: true };
    var lo = Math.min(0, st[1]), hi = Math.max(0, st[1]), pad = Math.max(1.2, 0.3 * (hi - lo)), y0 = lo - pad, y1 = hi + pad, h = (y1 - y0) / 2 * asp, mid = st[0] / 2;
    if (Math.abs(st[0]) < 0.12 * h) { h = Math.max(1.5 * Math.abs(st[0]), 1.1 * Math.sqrt(2 * Math.max(0, loss(S.mode, 0, 0) - LSTAR) / hessian(S.mode)[0][0]), 1e-4); return { x0: mid - h, x1: mid + h, y0: y0, y1: y1, stretched: true }; }
    return { x0: mid - h, x1: mid + h, y0: y0, y1: y1 };
  }
  function setSize() {   // a smaller drawing on phones, so that the labels stay readable
    var narrow = app.clientWidth < 560, pw = narrow ? 420 : 540, ph = narrow ? 380 : 400;
    if (pw === PW && ph === PH) return false;
    PW = pw; PH = ph; svg.setAttribute("viewBox", "0 0 " + PW + " " + PH); return true;
  }
  window.addEventListener("resize", function () { if (setSize() && R) drawPlot(); });
  function X(v) { var q = V(); return ML + (v - q.x0) / (q.x1 - q.x0) * (PW - ML - MR); }
  function Y(v) { var q = V(); return PH - MB - (v - q.y0) / (q.y1 - q.y0) * (PH - MT - MB); }
  function invX(px) { var q = V(); return q.x0 + (px - ML) / (PW - ML - MR) * (q.x1 - q.x0); }
  function invY(py) { var q = V(); return q.y0 + (PH - MB - py) / (PH - MT - MB) * (q.y1 - q.y0); }
  function clampPx(v, lo, hi) { return Math.max(lo, Math.min(hi, v)); }

  /* contour image for the two 2-D modes, drawn once into a data URL */
  var contourCache = {};
  function contourURL(mode) {
    var key = mode + PW + "x" + PH + dataKey + (edited ? XS.join() + YS.join() : "");
    if (contourCache[key]) return contourCache[key];
    var c = document.createElement("canvas"), W = PW - ML - MR, H = PH - MT - MB; c.width = W; c.height = H;
    var ctx = c.getContext("2d"), img = ctx.createImageData(W, H), q = V();
    var Lmin = LSTAR, sp = Math.max(1e-6, loss(mode, 0, 0) - Lmin) / 32, sc = 0.15 * sp, den = Math.log(1 + 400);
    function lev(L) { return Math.min(13, Math.floor(Math.log(1 + Math.max(0, L - Lmin) / sc) / den * 14)); }
    var levs = new Array(W * H);
    for (var py = 0; py < H; py++) for (var px = 0; px < W; px++) {
      var w = q.x0 + (px + 0.5) / W * (q.x1 - q.x0), b = q.y1 - (py + 0.5) / H * (q.y1 - q.y0);
      levs[py * W + px] = lev(loss(mode, w, b));
    }
    for (py = 0; py < H; py++) for (px = 0; px < W; px++) {
      var k = py * W + px, L0 = levs[k], edge = (px + 1 < W && levs[k + 1] !== L0) || (py + 1 < H && levs[k + W] !== L0);
      var t = L0 / 13, r = Math.round(36 + 214 * t), g = Math.round(84 + 166 * t), bl = Math.round(160 + 92 * t);
      if (edge) { r = Math.round(r * 0.78); g = Math.round(g * 0.78); bl = Math.round(bl * 0.82); }
      img.data[4 * k] = r; img.data[4 * k + 1] = g; img.data[4 * k + 2] = bl; img.data[4 * k + 3] = 255;
    }
    ctx.putImageData(img, 0, 0);
    return (contourCache[key] = c.toDataURL());
  }

  function ticks(lo, hi, step) { var a = []; for (var v = Math.ceil(lo / step - 1e-9) * step; v <= hi + 1e-9; v += step) a.push(Math.round(v * 1e8) / 1e8); return a; }
  function nice(span) { var p = Math.pow(10, Math.floor(Math.log10(span / 5))), m = span / 5 / p; return p * (m < 1.5 ? 1 : m < 3.5 ? 2 : m < 7.5 ? 5 : 10); }
  function axes(xlabel, ylabel, xs, ys) {
    var g = el("g", {}), dx = Math.max(2, xs.length > 1 ? Math.ceil(-Math.log10(xs[1] - xs[0]) - 1e-9) : 2);   // enough decimals to tell the marks apart
    xs.forEach(function (v) { el("line", { x1: X(v), x2: X(v), y1: MT, y2: PH - MB, stroke: one(S.mode) ? COL.grid : "rgba(255,255,255,.25)" }, g); txt(X(v), PH - MB + 15, f(v, dx), { "text-anchor": "middle", "font-size": 11, fill: COL.muted }, g); });
    ys.forEach(function (v) { el("line", { x1: ML, x2: PW - MR, y1: Y(v), y2: Y(v), stroke: one(S.mode) ? COL.grid : "rgba(255,255,255,.25)" }, g); txt(ML - 6, Y(v) + 4, f(v, 2), { "text-anchor": "end", "font-size": 11, fill: COL.muted }, g); });
    el("rect", { x: ML, y: MT, width: PW - ML - MR, height: PH - MT - MB, fill: "none", stroke: "#9aa5b1" }, g);
    txt((ML + PW - MR) / 2, PH - 8, xlabel, { "text-anchor": "middle", "font-size": 12, fill: COL.ink }, g);
    txt(14, (MT + PH - MB) / 2, ylabel, { "text-anchor": "middle", "font-size": 12, fill: COL.ink, transform: "rotate(-90 14 " + (MT + PH - MB) / 2 + ")" }, g);
  }
  function arrowDefs() {
    var d = el("defs", {}), m = el("marker", { id: "gd-ah", viewBox: "0 0 10 10", refX: 9, refY: 5, markerWidth: 7, markerHeight: 7, orient: "auto-start-reverse" }, d);
    el("path", { d: "M0,0 L10,5 L0,10 z", fill: COL.arrow }, m);
    var m2 = el("marker", { id: "gd-ah2", viewBox: "0 0 10 10", refX: 9, refY: 5, markerWidth: 6, markerHeight: 6, orient: "auto" }, d);
    el("path", { d: "M0,0 L10,5 L0,10 z", fill: COL.path }, m2);
  }

  function drawPlot() {
    while (svg.firstChild) svg.removeChild(svg.firstChild);
    app.querySelector("#gd-views").style.visibility = one(S.mode) || S.pic ? "hidden" : "visible";
    app.querySelector("#gd-map").style.fontWeight = S.view === "map" ? 700 : 400; app.querySelector("#gd-bowl").style.fontWeight = S.view === "bowl" ? 700 : 400;
    app.querySelector("#gd-vhint").textContent = S.view === "bowl" && !tooLong() ? "Drag to turn it." : "";
    svg.style.cursor = S.pic ? "default" : S.view === "bowl" && !one(S.mode) ? "grab" : "crosshair";
    if (S.pic) { drawLines(S.pic); drawLegend(); return; }
    if (S.view === "bowl" && !one(S.mode)) { drawBowl(); drawLegend(); return; }
    arrowDefs();
    var P = R.path, last = P[P.length - 1], q = V();
    var clip = el("clipPath", { id: "gd-clip" }, el("defs", {})); el("rect", { x: ML, y: MT, width: PW - ML - MR, height: PH - MT - MB }, clip);
    if (S.mode === "nc") { drawCurve2(P, last, q); }
    else if (S.mode === "1d") {
      axes("slope w", "loss L(w)   (b = " + f(BSTAR, 2) + ")", ticks(q.x0, q.x1, nice(q.x1 - q.x0)), ticks(q.y0, q.y1, nice(q.y1 - q.y0)));
      var c = el("g", { "clip-path": "url(#gd-clip)" }), d = "";
      for (var k = 0; k <= 160; k++) { var w = q.x0 + k / 160 * (q.x1 - q.x0); d += (k ? "L" : "M") + X(w).toFixed(1) + "," + Y(loss("1d", w)).toFixed(1); }
      el("path", { d: d, fill: "none", stroke: COL.pt, "stroke-width": 2.2 }, c);
      el("line", { x1: X(WSTAR), x2: X(WSTAR), y1: Y(LSTAR), y2: PH - MB, stroke: COL.star, "stroke-dasharray": "4 3" }, c);
      el("circle", { cx: X(WSTAR), cy: Y(LSTAR), r: 5, fill: COL.star }, c);
      if (S.tangent && isFinite(last.L)) {      // tangent at the current point
        var half = 0.153 * (q.x1 - q.x0), xa = last.w - half, xb = last.w + half;
        el("line", { x1: X(xa), y1: Y(last.L - half * last.gw), x2: X(xb), y2: Y(last.L + half * last.gw), stroke: COL.tan, "stroke-width": 2, "stroke-dasharray": "6 4" }, c);
      }
      if (S.promise) drawPromise(c);
      for (k = 1; k < P.length && !S.promise; k++) {
        var p0 = P[k - 1], p1 = P[k];
        el("line", { x1: X(p0.w), y1: Y(p0.L), x2: X(p1.w), y2: Y(p1.L), stroke: COL.path, "stroke-width": 1.6, "marker-end": "url(#gd-ah2)", opacity: 0.9 }, c);
      }
      P.forEach(function (p, j) { el("circle", { cx: X(p.w), cy: Y(p.L), r: j === P.length - 1 ? 6 : 4, fill: j === 0 ? "#fff" : COL.path, stroke: COL.path, "stroke-width": 2 }, c); });
      // the step on the w axis
      if (P.length > 1 && Math.abs(X(P[P.length - 2].w) - X(last.w)) > 18) { var pa = P[P.length - 2]; el("line", { x1: X(pa.w), x2: X(last.w), y1: PH - MB - 6, y2: PH - MB - 6, stroke: COL.arrow, "stroke-width": 2.4, "marker-end": "url(#gd-ah)" }, c); }
      if (last.w < q.x0 || last.w > q.x1 || last.L > q.y1) txt(PW - MR - 6, MT + 16, "the walk has left the picture", { "text-anchor": "end", "font-size": 12, fill: COL.arrow, "font-weight": 700 });
      else if (P.length > 1 && Math.abs(last.w - WSTAR) < 0.15 && dataKey === "students" && !edited && !S.promise) drawZoom(P);
    } else {
      el("image", { href: contourURL(S.mode), x: ML, y: MT, width: PW - ML - MR, height: PH - MT - MB, preserveAspectRatio: "none" });
      axes(S.mode === "m" ? "slope w per minute (this axis is stretched)" : S.mode === "z" ? "slope w (on z)" : q.stretched ? "slope w (this axis is stretched)" : "slope w", S.mode === "c" ? "intercept c   (on u = x − " + f(XM, 2) + ")" : S.mode === "z" ? "intercept c   (on z)" : "intercept b", ticks(q.x0, q.x1, nice(q.x1 - q.x0)), ticks(q.y0, q.y1, nice(q.y1 - q.y0)));
      var g = el("g", { "clip-path": "url(#gd-clip)" });
      var sta = star(S.mode), bs = sta[1];
      if (S.axes) drawAxes(g, sta);
      // draw the path only while it stays near the picture (a diverging walk would scribble over everything)
      var spanW = q.x1 - q.x0, spanB = q.y1 - q.y0, cut = P.length;
      for (var j0 = 0; j0 < P.length; j0++) { var pp = P[j0]; if (!(pp.w > q.x0 - spanW && pp.w < q.x1 + spanW && pp.b > q.y0 - spanB && pp.b < q.y1 + spanB)) { cut = j0 + 1; break; } }
      var Pd = P.slice(0, cut);
      var dd = ""; Pd.forEach(function (p, j) { dd += (j ? "L" : "M") + clampPx(X(p.w), -2000, 3000).toFixed(1) + "," + clampPx(Y(p.b), -2000, 3000).toFixed(1); });
      var dense = Pd.length > 40;   // many crossing segments: thinner, so the zig-zag stays readable
      if (!dense) el("path", { d: dd, fill: "none", stroke: "#fff", "stroke-width": 4, opacity: 0.7 }, g);
      el("path", { d: dd, fill: "none", stroke: COL.path, "stroke-width": dense ? 0.9 : 2, opacity: dense ? 0.75 : 1 }, g);
      var dots = Pd.length > 60 ? Pd.filter(function (p, j) { return j < 20 || j === Pd.length - 1 || j % Math.ceil(Pd.length / 40) === 0; }) : Pd;
      dots.forEach(function (p) { el("circle", { cx: X(p.w), cy: Y(p.b), r: p === last ? 5.5 : 3, fill: p.t === 0 ? "#fff" : COL.path, stroke: p.t === 0 ? COL.ink : "#fff", "stroke-width": 1.4 }, g); });
      el("path", { d: "M" + X(sta[0]) + "," + (Y(bs) - 9) + " l2.6,6 6.4,.6 -4.9,4.2 1.5,6.3 -5.6,-3.3 -5.6,3.3 1.5,-6.3 -4.9,-4.2 6.4,-.6z", fill: "#fff", opacity: 0.95, stroke: COL.star, "stroke-width": 1.5 }, g);
      if (S.arrow && isFinite(last.L)) {   // the negative gradient, scaled by the learning rate
        var ex = last.w - S.eta * last.gw, ey = last.b - S.eta * last.gb;
        var alen = Math.hypot(X(ex) - X(last.w), Y(ey) - Y(last.b)), tiny = alen < 16 && last.gn >= TOL;
        if (tiny) { ex = last.w + (ex - last.w) * 40 / alen; ey = last.b + (ey - last.b) * 40 / alen; }   // too short to see: same direction, drawn longer
        if (alen >= 16 || tiny) el("line", { x1: X(last.w), y1: Y(last.b), x2: X(ex), y2: Y(ey), stroke: COL.arrow, "stroke-width": 3, "marker-end": "url(#gd-ah)" }, g);
        if (alen >= 16 || tiny) txt(clampPx(X(ex) + (tiny ? 16 : alen < 60 ? 14 : 6), ML + 4, PW - MR - (tiny ? 130 : 44)), clampPx(tiny ? (Y(ey) + Y(last.b)) / 2 + 4 : Y(ey) + (alen < 60 && ey < last.b ? 18 : -6), MT + 14, PH - MB - 6), tiny ? "−η∇L (drawn longer)" : "−η∇L", { "font-size": 13, "font-weight": 700, fill: COL.arrow, class: "gd-lab" }, g);
      }
      if (last.w < q.x0 || last.w > q.x1 || last.b < q.y0 || last.b > q.y1) txt(PW - MR - 8, MT + 18, cut < P.length ? "the walk has left the picture (step " + (cut - 1) + ")" : "the walk has left the picture", { "text-anchor": "end", "font-size": 13, fill: COL.arrow, "font-weight": 700, class: "gd-lab" });
    }
    drawLegend();
  }
  // 1-D mode: a magnified view of the bottom of the parabola, so the small late steps stay visible
  function drawZoom(P) {
    var bw = PW < 500 ? 150 : 188, bh = PW < 500 ? 104 : 128, bx = PW - MR - bw - 8, by = MT + 8, hw = 0.2, top = LSTAR + 11 * hw * hw * 1.05;
    var zx = function (w) { return bx + (w - (WSTAR - hw)) / (2 * hw) * bw; }, zy = function (L) { return by + bh - (L - LSTAR + 0.02) / (top - LSTAR + 0.02) * bh; };
    var g = el("g", {});
    el("rect", { x: bx, y: by, width: bw, height: bh, fill: "#fff", stroke: "#9aa5b1", rx: 4 }, g);
    var cp = el("clipPath", { id: "gd-zclip" }, el("defs", {}, g)); el("rect", { x: bx, y: by, width: bw, height: bh }, cp);
    var c = el("g", { "clip-path": "url(#gd-zclip)" }, g), d = "";
    for (var k = 0; k <= 80; k++) { var w = WSTAR - hw + k / 80 * 2 * hw; d += (k ? "L" : "M") + zx(w).toFixed(1) + "," + zy(loss("1d", w)).toFixed(1); }
    el("path", { d: d, fill: "none", stroke: COL.pt, "stroke-width": 1.8 }, c);
    el("circle", { cx: zx(WSTAR), cy: zy(LSTAR), r: 4, fill: COL.star }, c);
    for (k = 1; k < P.length; k++) el("line", { x1: zx(P[k - 1].w), y1: zy(P[k - 1].L), x2: zx(P[k].w), y2: zy(P[k].L), stroke: COL.path, "stroke-width": 1.4, "marker-end": "url(#gd-ah2)" }, c);
    P.forEach(function (p, j) { if (Math.abs(p.w - WSTAR) < hw * 1.2) { el("circle", { cx: zx(p.w), cy: zy(p.L), r: 3.5, fill: COL.path, stroke: "#fff" }, c); if (j >= 1 && j <= 3) txt(zx(p.w) + (j % 2 ? 5 : -5), zy(p.L) - 6, "w" + String.fromCharCode(8320 + j), { "font-size": 10.5, fill: COL.ink, "text-anchor": j % 2 ? "start" : "end", class: "gd-lab" }, c); } });
    txt(bx + 6, by + 13, "zoom: w from " + f(WSTAR - hw, 2) + " to " + f(WSTAR + hw, 2), { "font-size": 10, fill: COL.muted }, g);
  }
  // the tangent's promise against the real loss, for one step with the current learning rate
  function drawPromise(c) {
    var g = grad("1d", S.w0)[0], L0 = loss("1d", S.w0), w1 = S.w0 - S.eta * g, tan = L0 - S.eta * g * g, real = loss("1d", w1);
    el("line", { x1: X(S.w0), y1: Y(L0), x2: X(w1 + 0.12), y2: Y(L0 + g * (w1 + 0.12 - S.w0)), stroke: COL.tan, "stroke-width": 2, "stroke-dasharray": "6 4" }, c);
    el("line", { x1: X(w1), x2: X(w1), y1: Y(L0), y2: Y(real), stroke: COL.star, "stroke-width": 4, opacity: 0.8 }, c);
    el("line", { x1: X(w1), x2: X(w1), y1: Y(real), y2: Y(tan), stroke: COL.arrow, "stroke-width": 4, opacity: 0.8 }, c);
    el("line", { x1: X(S.w0), x2: X(w1), y1: Y(L0), y2: Y(L0), stroke: COL.muted, "stroke-dasharray": "3 3" }, c);
    [[S.w0, L0, "#fff", COL.path], [w1, real, COL.path, COL.path], [w1, tan, "#fff", COL.tan]].forEach(function (p) { el("circle", { cx: X(p[0]), cy: Y(p[1]), r: 5.5, fill: p[2], stroke: p[3], "stroke-width": 2 }, c); });
    var at = { "font-size": 12.5, "font-weight": 700, class: "gd-lab" };
    var left = X(w1) > (ML + PW - MR) / 2, lx = X(w1) + (left ? -10 : 10), ya = Y((L0 + real) / 2) + 4, yb = Y((tan + real) / 2) + 4, up = real > L0 + 5e-3; at["text-anchor"] = left ? "end" : "start";
    if (Math.abs(ya - yb) < 17) yb = ya + 17;
    txt(lx, clampPx(ya, MT + 14, PH - MB - 26), (up ? "real rise " : "real drop ") + eqT(Math.abs(L0 - real), 2).replace("= ", ""), Object.assign({}, at, { fill: up ? COL.ink : "#15803d" }), c);
    txt(lx, clampPx(yb, MT + 31, PH - MB - 9), "broken promise " + eqT(real - tan, 2).replace("= ", ""), Object.assign({ fill: COL.arrow }, at), c);
  }
  // the two axes of the valley through the minimum
  function drawAxes(g, sta) {
    var A = axesOf(S.mode), l = eig(S.mode), names = ["steep axis: λ " + eqT(l[0], 2), "flat axis: λ " + eqT(l[1], 3)];
    A.forEach(function (v, k) {
      var r = k ? 9 : 1.55;
      el("line", { x1: X(sta[0] - r * v[0]), y1: Y(sta[1] - r * v[1]), x2: X(sta[0] + r * v[0]), y2: Y(sta[1] + r * v[1]), stroke: k ? "#7c3aed" : "#b42318", "stroke-width": 2.4, "stroke-dasharray": "7 4" }, g);
    });
    var at = { "font-size": 12.5, "font-weight": 700, class: "gd-lab" };
    var ex = X(sta[0] + 1.6 * A[0][0]) + 8, ey = Y(sta[1] + 1.6 * A[0][1]) + 6, tight = ex + 136 > PW - MR;   // on phones: above the end of the axis
    txt(tight ? PW - MR - 4 : ex, tight ? ey - 16 : ey, names[0], Object.assign({ fill: "#b42318", "text-anchor": tight ? "end" : "start" }, at), g);
    var q = V(), yb = q.y0 + 0.5, tb = (yb - sta[1]) / A[1][1]; txt(X(sta[0] + tb * A[1][0]) - 10, Y(yb), names[1], Object.assign({ fill: "#7c3aed", "text-anchor": "end" }, at), g);
  }
  // the curve with two valleys
  function drawCurve2(P, last, q) {
    axes("parameter w", "loss f(w) = w⁴ − 4w² + w + 5", ticks(-2, 2, 1), ticks(q.y0, q.y1, 2));
    var c = el("g", { "clip-path": "url(#gd-clip)" }), d = "";
    for (var k = 0; k <= 200; k++) { var w = q.x0 + k / 200 * (q.x1 - q.x0); d += (k ? "L" : "M") + X(w).toFixed(1) + "," + Y(curve(w)).toFixed(1); }
    el("path", { d: d, fill: "none", stroke: COL.pt, "stroke-width": 2.2 }, c);
    [[-1.4730, "global minimum"], [1.3470, "local minimum"]].forEach(function (m, j) { el("circle", { cx: X(m[0]), cy: Y(curve(m[0])), r: 5, fill: j ? COL.muted : COL.star }, c); txt(X(m[0]), Y(curve(m[0])) + 19, m[1], { "text-anchor": "middle", "font-size": 12, "font-weight": 700, fill: j ? COL.muted : COL.star }, c); });
    var runs = [{ P: P, col: COL.path }];
    if (S.second != null) { var full = run("nc", S.eta, S.second, 0, S.n).path; runs.push({ P: reveal == null ? full : full.slice(0, Math.max(1, Math.round(reveal * full.length))), col: "#7c3aed" }); }
    runs.forEach(function (u) {
      if (u.P.length > 300) u.P = u.P.slice(0, 41);   // a walk that settles late or never: only the first 40 steps, so that they can be followed
      for (var j = 1; j < u.P.length; j++) el("line", { x1: X(u.P[j - 1].w), y1: Y(u.P[j - 1].L), x2: X(u.P[j].w), y2: Y(u.P[j].L), stroke: u.col, "stroke-width": 1.6 }, c);
      u.P.forEach(function (p, j) { el("circle", { cx: X(p.w), cy: Y(p.L), r: j === u.P.length - 1 ? 6.5 : 3.5, fill: j === 0 && u.P.length > 1 ? "#fff" : u.col, stroke: u.col, "stroke-width": 2 }, c); });
      txt(X(u.P[0].w), Y(u.P[0].L) - 12, "start " + f(u.P[0].w, 2), { "text-anchor": "middle", "font-size": 12, "font-weight": 700, fill: u.col, class: "gd-lab" }, c);
    });
    if (S.tangent && isFinite(last.L)) el("line", { x1: X(last.w - 0.4), y1: Y(last.L - 0.4 * last.gw), x2: X(last.w + 0.4), y2: Y(last.L + 0.4 * last.gw), stroke: COL.tan, "stroke-width": 2, "stroke-dasharray": "6 4" }, c);
  }
  function tooLong() { var l = eig(S.mode); return l[0] / l[1] > 5000; }   // the 3-D bowl would be a needle
  // the loss surface as a 3-D bowl with the path on it; both parameters have the same scale
  function drawBowl() {
    el("rect", { x: 0, y: 0, width: PW, height: PH, fill: "#fff" });
    var l = eig(S.mode), A = axesOf(S.mode), st = star(S.mode), P = R.path;
    if (tooLong()) {
      txt(PW / 2, PH / 2 - 10, "This valley cannot be drawn to scale:", { "text-anchor": "middle", "font-size": 15, "font-weight": 700, fill: COL.ink });
      txt(PW / 2, PH / 2 + 14, "it is about " + Math.round(Math.sqrt(l[0] / l[1])) + " times longer than wide.", { "text-anchor": "middle", "font-size": 15, fill: COL.ink }); return;
    }
    var L0 = FULL.path[0].L, cut = LSTAR + Math.max(L0 - LSTAR, 1e-3) * 1.12, H = cut - LSTAR;
    function uv(w, b) { var dw = w - st[0], db = b - st[1]; return [dw * A[0][0] + db * A[0][1], dw * A[1][0] + db * A[1][1]]; }
    var steep = Math.sqrt(2 * H / l[0]), flat = Math.sqrt(2 * H / l[1]), u0 = Math.abs(uv(S.w0, S.b0)[1]), Lu = Math.min(flat * 0.985, Math.max(2.6 * steep, 1.25 * u0));
    var size = Math.max(Lu, steep), sc = Math.min(PW * 0.42, PH * 0.62) / size, hz = 0.62 * PH / H * 0.72;
    var cy = Math.cos(cam.yaw), sy = Math.sin(cam.yaw), cp = Math.cos(cam.pitch), sp = Math.sin(cam.pitch);
    var ox = 0, oy = 0, k = 1;
    function pr(v, u, L) {   // v along the steep axis, u along the flat one
      var w = v * A[0][0] + u * A[1][0], b = v * A[0][1] + u * A[1][1], x = w * cy - b * sy, d = w * sy + b * cy;
      return [ox + k * sc * x, oy - k * (sc * d * sp + hz * (L - LSTAR) * cp), d];
    }
    // first pass: find the outline, then shrink and shift it into the picture
    var lo = [1e9, 1e9], hi = [-1e9, -1e9], nu = 30, nv = 20, grid = [], quads = [];
    for (var i = 0; i <= nu; i++) for (var j = 0; j <= nv; j++) { var uu0 = -Lu + 2 * Lu * i / nu, vm0 = Math.sqrt(Math.max(0, 2 * (H - l[1] * uu0 * uu0 / 2) / l[0])), v0 = vm0 * (2 * j / nv - 1), p0 = pr(v0, uu0, LSTAR + (l[0] * v0 * v0 + l[1] * uu0 * uu0) / 2); for (var m0 = 0; m0 < 2; m0++) { lo[m0] = Math.min(lo[m0], p0[m0]); hi[m0] = Math.max(hi[m0], p0[m0]); } }
    k = Math.min((PW - 40) / (hi[0] - lo[0]), (PH - 70) / (hi[1] - lo[1])); ox = PW / 2 - k * (lo[0] + hi[0]) / 2; oy = (PH + 14) / 2 - k * (lo[1] + hi[1]) / 2;
    for (i = 0; i <= nu; i++) { var u = -Lu + 2 * Lu * i / nu, vm = Math.sqrt(Math.max(0, 2 * (H - l[1] * u * u / 2) / l[0])), row = []; for (j = 0; j <= nv; j++) { var v = vm * (2 * j / nv - 1), L = LSTAR + (l[0] * v * v + l[1] * u * u) / 2; row.push({ p: pr(v, u, L), L: L }); } grid.push(row); }
    for (i = 0; i < nu; i++) for (j = 0; j < nv; j++) { var q = [grid[i][j], grid[i + 1][j], grid[i + 1][j + 1], grid[i][j + 1]]; quads.push({ q: q, d: (q[0].p[2] + q[1].p[2] + q[2].p[2] + q[3].p[2]) / 4, t: Math.sqrt(Math.max(0, ((q[0].L + q[2].L) / 2 - LSTAR) / H)) }); }
    quads.sort(function (a, b) { return b.d - a.d; });
    quads.forEach(function (Q) { var t = Q.t, c = "rgb(" + Math.round(44 + 190 * t) + "," + Math.round(90 + 145 * t) + "," + Math.round(160 + 85 * t) + ")"; el("polygon", { points: Q.q.map(function (a) { return a.p[0].toFixed(1) + "," + a.p[1].toFixed(1); }).join(" "), fill: c, stroke: "#5b7ba6", "stroke-width": 0.35, "fill-opacity": 0.93 }); });
    var d = "", pts = [];
    for (i = 0; i < P.length; i++) { var c0 = uv(P[i].w, P[i].b); if (P[i].L > cut * 1.02 && i > 0) break; var p = pr(c0[0], c0[1], P[i].L); pts.push(p); if (i) { var a0 = uv(P[i - 1].w, P[i - 1].b); for (var s = 1; s <= 8; s++) { var vv = a0[0] + (c0[0] - a0[0]) * s / 8, uu = a0[1] + (c0[1] - a0[1]) * s / 8, pp = pr(vv, uu, LSTAR + (l[0] * vv * vv + l[1] * uu * uu) / 2); d += "L" + pp[0].toFixed(1) + "," + pp[1].toFixed(1); } } else d = "M" + p[0].toFixed(1) + "," + p[1].toFixed(1); }
    el("path", { d: d, fill: "none", stroke: "#fff", "stroke-width": 4, opacity: 0.6 }); el("path", { d: d, fill: "none", stroke: COL.path, "stroke-width": 2.2 });
    pts.forEach(function (p, n) { if (pts.length > 60 && n > 20 && n % 12 && n < pts.length - 1) return; el("circle", { cx: p[0], cy: p[1], r: n === pts.length - 1 ? 6 : 3, fill: n ? COL.path : "#fff", stroke: n ? "#fff" : COL.ink, "stroke-width": 1.4 }); });
    var m = pr(0, 0, LSTAR); el("circle", { cx: m[0], cy: m[1], r: 4, fill: COL.star, stroke: "#fff" });
    txt(12, 20, "Height = loss. The bowl is cut off just above the start; both parameters have the same scale.", { "font-size": PW < 500 ? 10 : 12, fill: COL.muted });
    txt(12, PH - 10, "κ " + eqT(l[0] / l[1], 1), { "font-size": 15, "font-weight": 700, fill: COL.ink });
    if (P[P.length - 1].L > cut * 1.02) txt(PW - 12, 40, "the walk has left the bowl", { "text-anchor": "end", "font-size": 13, "font-weight": 700, fill: COL.arrow });
  }
  // number lines: the five hours after different ways of scaling
  function drawLines(kind) {
    el("rect", { x: 0, y: 0, width: PW, height: PH, fill: "#fff" });
    var a = kind === "typo" ? [1, 2, 3, 4, 50] : [1, 2, 3, 4, 5], rows = [["none", "hours as measured"], ["std", "standardised"], ["minmax", "min–max"], ["robust", "robust (median, IQR)"]];
    var x0 = 24, x1 = PW - 24;
    rows.forEach(function (r, k) {
      var s = scaler(r[0], a), z = a.map(function (v) { return (v - s[0]) / s[1]; }), y = 62 + k * (PH - 70) / 4, lo = r[0] === "minmax" ? -0.1 : Math.min(-1.6, Math.min.apply(null, z) - 0.2), hi = Math.max(r[0] === "minmax" ? 1.1 : 1.6, Math.max.apply(null, z) + (r[0] === "none" ? 0.6 : 0.2));
      if (r[0] === "none") lo = 0;
      if (kind === "typo" && r[0] !== "none") { lo = -1.3; hi = 3.1; }   // one common scale, so that the squeezing can be seen
      function x(v) { return x0 + (v - lo) / (hi - lo) * (x1 - x0); }
      txt(x0, y - 26, r[1], { "font-size": 13.5, "font-weight": 700, fill: COL.ink });
      txt(x1, y - 26, kind === "typo" ? "gap between students 1 and 4: " + f(z[3] - z[0], 2) : "condition number κ " + eqT(kappaOf(z), 1), { "text-anchor": "end", "font-size": 12.5, fill: kind === "typo" ? COL.arrow : COL.path, "font-weight": 700 });
      el("line", { x1: x0, x2: x1, y1: y, y2: y, stroke: "#9aa5b1", "stroke-width": 1.4 });
      if (lo <= 0) { el("line", { x1: x(0), x2: x(0), y1: y - 8, y2: y + 8, stroke: COL.ink, "stroke-width": 1.4 }); }
      z.forEach(function (v, i) {
        if (v > hi) { txt(x1, y + 5, "▶", { "text-anchor": "end", "font-size": 15, fill: COL.arrow }); return; }
        el("circle", { cx: x(v), cy: y, r: 6.5, fill: kind === "typo" && i === 4 ? COL.arrow : COL.pt, stroke: "#fff", "stroke-width": 1.5, "fill-opacity": 0.85 }); });
      var shown = kind === "typo" ? [0, 4] : [0, 1, 2, 3, 4];
      shown.forEach(function (i) { txt(Math.min(x1, x(z[i])), y + 23, f(z[i], 2), { "text-anchor": i === 0 && kind === "typo" ? (r[0] === "none" ? "start" : "middle") : i === 4 && (r[0] !== "std" && r[0] !== "minmax" || kind !== "typo") ? "end" : "middle", "font-size": 11.5, fill: COL.muted }); });
    });
  }
  function drawLegend() {
    var lg = app.querySelector("#gd-legend"), h = "";
    if (S.pic) { lg.innerHTML = '<span><i class="sq" style="background:' + COL.pt + '"></i>one student</span><span>short vertical line: zero</span>'; return; }
    if (S.view === "bowl" && !one(S.mode) && tooLong()) { lg.innerHTML = ""; return; }
    if (one(S.mode)) h += '<span><i style="background:' + COL.pt + '"></i>loss curve</span>' + (S.tangent || S.promise ? '<span><i style="background:' + COL.tan + '"></i>tangent (slope = derivative)</span>' : "");
    else h += '<span><i class="sq" style="background:#2c5aa0"></i>darker = smaller loss</span>' + (S.view === "map" ? "<span>☆ least squares</span>" : "");
    if (!S.promise) h += '<span><i style="background:' + COL.path + '"></i>gradient-descent path</span>' + (S.arrow && S.view === "map" ? '<span><i style="background:' + COL.arrow + '"></i>next step</span>' : "");
    if (S.mode === "1d" && R.path.length > 1 && Math.abs(X(R.path[R.path.length - 2].w) - X(R.path[R.path.length - 1].w)) > 18) h += '<span><i style="background:' + COL.arrow + '"></i>at the bottom: the last step</span>';
    if (S.etaNote) h += '<span style="color:#b42318;font-weight:600">η = ' + f(S.eta, 4) + ' set by the link (the step text uses its own η)</span>';
    else if (cfgNow && (S.mode === "nc" || (dataKey === "students" && !edited)) && (S.mode !== cfgNow.mode || Math.abs(S.eta / cfgNow.eta - 1) > 1e-9 || S.w0 !== 0 || S.b0 !== 0)) h += '<span style="color:#b42318;font-weight:600">Your own settings: the step card still describes its own example.</span>';
    if (S.axes && S.view === "map") h += "<span>A tap close to an axis starts exactly on it.</span>";
    if (S.second != null) h += '<span><i style="background:#7c3aed"></i>walk from 0.5</span>';
    if (S.mode !== "nc" && (dataKey !== "students" || edited)) h += '<span style="color:#b42318;font-weight:600">Your own data: the step card still describes the five students.</span>';
    lg.innerHTML = h + (S.view === "map" || one(S.mode) ? '<span class="st-hint">Click or tap the picture to start somewhere else.</span>' : "");
  }

  /* ---------- side panels ---------- */
  function drawTable() {
    var P = R.path, rows = P.length > 9 ? P.slice(0, 5).concat([null]).concat(P.slice(-3)) : P, two = !one(S.mode), bn = S.mode === "c" || S.mode === "z" ? "c" : "b", kw = S.mode === "m" || dataKey === "units" ? 6 : 4;
    var h = '<table class="st-tbl"><tr><th>t</th><th>w</th>' + (two ? "<th>" + bn + "</th>" : "") + "<th>∂L/∂w</th>" + (two ? "<th>∂L/∂" + bn + "</th>" : "") + "<th>L</th></tr>";
    rows.forEach(function (p) {
      if (!p) { h += "<tr><td>⋮</td><td>⋮</td>" + (two ? "<td>⋮</td>" : "") + "<td>⋮</td>" + (two ? "<td>⋮</td>" : "") + "<td>⋮</td></tr>"; return; }
      h += "<tr><td>" + p.t + "</td><td>" + f(p.w, kw) + "</td>" + (two ? "<td>" + f(p.b) + "</td>" : "") + "<td>" + small(p.gw) + "</td>" + (two ? "<td>" + small(p.gb) + "</td>" : "") + "<td>" + f(p.L) + "</td></tr>";
    });
    app.querySelector("#gd-table").innerHTML = h + "</table>";
  }
  function small(v) { return Math.abs(v) >= 5e-5 || Math.abs(v) < 1e-12 ? f(v) : v > 0 ? "&lt; 0.0001" : "&gt; −0.0001"; }   // a small slope is not printed as 0
  var DW = 320, DH = 200, dl = 30, db = 26, dt = 8, dr = 8;
  function dbox() { return DATA[dataKey].box; }
  function dx(v) { var q = dbox(); return dl + (v - q[0]) / (q[1] - q[0]) * (DW - dl - dr); } function dy(v) { var q = dbox(); return DH - db - (v - q[2]) / (q[3] - q[2]) * (DH - dt - db); }
  function drawData() {
    var s = app.querySelector("#gd-data"), hint = app.querySelector("#gd-dhint"), nc = S.mode === "nc"; while (s.firstChild) s.removeChild(s.firstChild);
    s.style.display = nc ? "none" : "block"; hint.textContent = nc ? "This curve has no data behind it. It only shows what can happen when a loss has more than one valley." : "Drag a point to move it. Orange: the current line. Dashed green: least squares.";
    if (nc) return;
    var q = dbox();
    ticks(q[0], q[1], nice(q[1] - q[0])).forEach(function (v) { txt(dx(v), DH - db + 13, v, { "text-anchor": "middle", "font-size": 10, fill: COL.muted }, s); });
    ticks(q[2], q[3], nice(q[3] - q[2])).forEach(function (v) { txt(dl - 4, dy(v) + 3, v, { "text-anchor": "end", "font-size": 10, fill: COL.muted }, s); });
    el("rect", { x: dl, y: dt, width: DW - dl - dr, height: DH - dt - db, fill: "#fcfcfd", stroke: "#cbd2d9" }, s);
    var last = R.path[R.path.length - 1], h = toHours(S.mode, last.w, last.b), w = h[0], b = h[1];
    var cp = el("clipPath", { id: "gd-dclip" }, el("defs", {}, s)); el("rect", { x: dl, y: dt, width: DW - dl - dr, height: DH - dt - db }, cp);
    var g = el("g", { "clip-path": "url(#gd-dclip)" }, s);
    function ln(w, b, at) { el("line", Object.assign({ x1: dx(q[0]), y1: clampPx(dy(w * q[0] + b), -1e5, 1e5), x2: dx(q[1]), y2: clampPx(dy(w * q[1] + b), -1e5, 1e5) }, at), g); }
    ln(WSTAR, BSTAR, { stroke: COL.star, "stroke-width": 1.4, "stroke-dasharray": "4 3" });
    if (isFinite(w) && isFinite(b)) ln(w, b, { stroke: COL.path, "stroke-width": 2.4 });
    XS.forEach(function (xv, i) { el("circle", { cx: dx(xv), cy: dy(YS[i]), r: N > 10 ? 4 : 5.5, fill: COL.pt, stroke: "#fff", "stroke-width": 1, style: "cursor:move" }, g); });
    txt(dl + 6, dt + 14, "ŷ " + eqT([w, b], 3) + f(w, 3) + "x " + (b < 0 ? "− " : "+ ") + f(Math.abs(b), 3), { "font-size": 11.5, fill: COL.path, "font-weight": 700, class: "gd-lab" }, s);
  }
  function drawCurve() {
    var s = app.querySelector("#gd-curve"); while (s.firstChild) s.removeChild(s.firstChild);
    var W = 320, H = 170, ml = 34, mb = 28, mt = 8, mr = 8, P = R.path, T = Math.max(10, P.length - 1);
    var lmin = S.mode === "nc" ? curve(P[P.length - 1].w < 0.126 ? -1.4729976 : 1.3469974) : LSTAR; if (reveal != null) T = Math.max(10, FULL.path.length - 1);
    function x(t) { return ml + t / T * (W - ml - mr); } function y(v) { return mt + (2 - v) / 8 * (H - mt - mb); }   // log10 from 2 to -6
    el("rect", { x: ml, y: mt, width: W - ml - mr, height: H - mt - mb, fill: "#fcfcfd", stroke: "#cbd2d9" }, s);
    [2, 0, -2, -4, -6].forEach(function (v) { el("line", { x1: ml, x2: W - mr, y1: y(v), y2: y(v), stroke: COL.grid }, s); txt(ml - 4, y(v) + 3, "1e" + v, { "text-anchor": "end", "font-size": 9.5, fill: COL.muted }, s); });
    txt(ml, H - 8, "0", { "font-size": 10, fill: COL.muted }, s); txt(W - mr, H - 8, "step " + T, { "text-anchor": "end", "font-size": 10, fill: COL.muted }, s);
    txt((ml + W) / 2, H - 8, "L − L_min (log scale)", { "text-anchor": "middle", "font-size": 10.5, fill: COL.ink }, s);
    var d = ""; P.forEach(function (p, j) { var v = Math.log10(Math.max(1e-7, p.L - lmin)); v = Math.max(-6.3, Math.min(2.2, v)); d += (j ? "L" : "M") + x(p.t).toFixed(1) + "," + y(v).toFixed(1); });
    el("path", { d: d, fill: "none", stroke: COL.path, "stroke-width": 2 }, s);
  }
  function limitText() {
    var s;
    if (S.mode === "nc") s = "The curvature changes from place to place here, so there is no single limit for η.";
    else {
      var e = eig(S.mode), lim = 2 / e[0], limR = Math.abs(lim - parseFloat(f(lim, "e"))) > 1e-9 * lim;
      s = S.mode === "1d" ? "Curvature L''(w) = " + f(e[0], 2) + ", so the walk is stable only for η < 2/" + f(e[0], 2) + " " + (limR || rounded(e[0], 2) ? "≈ " : "= ") + f(lim, "e") + "."
        : "Hessian eigenvalues " + f(e[0], 3) + " and " + (e[1] < 0.01 ? parseFloat(e[1].toPrecision(2)) : f(e[1], 3)) + ", condition number " + (e[0] / e[1] > 1e4 ? Math.round(e[0] / e[1]).toLocaleString("en-US") : f(e[0] / e[1], 1)) + ". Stable only for η < 2/λmax " + (limR ? "≈ " : "= ") + f(lim, "e") + ".";
    }
    app.querySelector("#gd-limit").textContent = s;
  }
  function statusText() {
    var last = R.path[R.path.length - 1], s, st = FULL.status;
    if (reveal != null) s = "Step <b>" + last.t + "</b>: L " + eqT(last.L) + ".";
    else if (st === "converged") s = "<b>Stopped after " + last.t + (last.t === 1 ? " step" : " steps") + "</b>: the gradient is shorter than " + TOL + ".";
    else if (st === "diverged") s = "<b>Diverged</b> after " + last.t + " steps: the loss passed " + BLOW.toExponential(0) + ". The learning rate is " + (S.mode === "nc" ? "too large for this start." : "above the limit.");
    else {
      var n = S.mode === "nc" ? Infinity : predictSteps(S.mode, S.eta, S.w0, S.b0);
      s = (st === "max" ? "<b>Still not there after " + MAXSTEPS + " steps.</b>" : "After <b>" + last.t + "</b> " + (last.t === 1 ? "step" : "steps") + ": L " + eqT(last.L) + ", |∇L| " + eqT(last.gn) + ".") + (isFinite(n) && n > last.t ? " The shrink factors say it will stop after " + n.toLocaleString("en-US") + (n === 1 ? " step." : " steps.") : "");
    }
    if (S.second != null && reveal == null && S.n === "conv") {   // step 19: both walks
      var two = [[S.w0, FULL], [S.second, run("nc", S.eta, S.second, 0, S.n)]].map(function (q) {
        var e = q[1].path[q[1].path.length - 1];
        return "Start " + f(q[0], 2) + ": " + (q[1].status === "converged" ? "<b>stopped after " + e.t + " steps</b> at w ≈ " + f(e.w, 3) + (S.eta * (12 * e.w * e.w - 8) > 2 ? " (it hit this bottom by chance: with this η the valley cannot hold a walk)" : "") : q[1].status === "diverged" ? "<b>diverged</b> after " + e.t + " steps" : "<b>still not there after " + e.t + " steps</b>") + ".";
      });
      s = two.join(" ");
      if (/after (\d{4}|[3-9]\d\d) steps/.test(s)) s += " Of a walk with 300 steps or more, only the first 40 are drawn.";
    }
    app.querySelector("#gd-status").innerHTML = s;
  }

  var sMode = app.querySelector("#gd-mode"), sEta = app.querySelector("#gd-eta"), vEta = app.querySelector("#gd-etav"), sData = app.querySelector("#gd-dsel");
  function etaToSlider(eta) { var r = etaRange(S.mode); return Math.round((Math.log(eta) - Math.log(r[0])) / (Math.log(r[1]) - Math.log(r[0])) * 1000); }
  function sliderToEta(v) { var r = etaRange(S.mode);    // the roundest number inside this slider position, so that 0.05 or 0.09 can be set exactly
    function at(u) { return Math.exp(Math.log(r[0]) + u / 1000 * (Math.log(r[1]) - Math.log(r[0]))); }
    var e = at(v), lo = at(v - 0.5), hi = at(v + 0.5);
    for (var d = 1; d <= 3; d++) { var q = parseFloat(e.toPrecision(d)); if (q >= lo && q < hi) return q; }
    return parseFloat(e.toPrecision(3)); }
  function paint() { drawPlot(); drawTable(); drawData(); drawCurve(); statusText(); }
  var raf = null;
  function stopWalk() { if (raf) { clearInterval(raf); raf = null; } reveal = null; }
  function walk(ms) {   // show the run growing step by step
    stopWalk(); if (!FULL || FULL.path.length < 3) return;
    var t0 = Date.now(), n = FULL.path.length;
    function frame() {
      var t = Math.min(1, (Date.now() - t0) / ms); reveal = n > 40 ? Math.pow(t, 2.2) : t;   // long runs: slow at first, then faster
      if (t >= 1) { stopWalk(); R = FULL; paint(); return; }
      R = { path: FULL.path.slice(0, Math.max(1, Math.ceil(reveal * n))), status: "running" }; paint();
    }
    raf = setInterval(frame, 60); frame();
  }
  function recompute() {
    setSize();
    stopWalk(); R = FULL = run(S.mode, S.eta, S.w0, S.b0, S.n);
    sMode.value = S.mode; sData.value = dataKey; sEta.value = etaToSlider(S.eta); vEta.textContent = f(S.eta, "e");
    limitText(); paint();
  }

  /* ---------- the steps ---------- */
  function tbl(cols, rows) {
    return '<div class="st-wrap"><table class="st-tbl"><tr>' + cols.map(function (c) { return "<th>" + c + "</th>"; }).join("") + "</tr>" +
      rows.map(function (r) { return "<tr>" + r.map(function (c) { return "<td>" + c + "</td>"; }).join("") + "</tr>"; }).join("") + "</table></div>";
  }
  // a small log plot of the two distances (steep and flat axis) for the hours, eta = 0.05
  function axisChart(eta) {
    var l = eig("2d"), A = axesOf("2d"), d0 = A.map(function (v) { return Math.abs(-WSTAR * v[0] - BSTAR * v[1]); }), W = 330, H = 150, s = '<svg viewBox="0 0 ' + W + " " + H + '" style="display:block;width:100%;max-width:420px" role="img" aria-label="Distance left along the steep and the flat axis, log scale">';
    function x(k) { return 36 + k / 60 * (W - 46); } function y(v) { return 10 + (0.5 - Math.max(-3, Math.log10(v))) / 3.5 * (H - 38); }
    [1, 0.1, 0.01, 0.001].forEach(function (v) { s += '<line x1="36" x2="' + (W - 10) + '" y1="' + y(v) + '" y2="' + y(v) + '" stroke="#e4e7eb"/><text x="32" y="' + (y(v) + 3) + '" text-anchor="end" font-size="10" fill="#7b8794">' + v + "</text>"; });
    [[0, "#b42318"], [1, "#7c3aed"]].forEach(function (k) { var pts = ""; for (var n = 0; n <= 60; n++) { var v = d0[k[0]] * Math.pow(Math.abs(1 - eta * l[k[0]]), n); if (v < 1e-3) break; pts += x(n).toFixed(1) + "," + y(v).toFixed(1) + " "; } s += '<polyline points="' + pts + '" fill="none" stroke="' + k[1] + '" stroke-width="2.4"/>'; });
    return s + '<text x="' + x(42) + '" y="' + (y(0.6) - 13) + '" font-size="11" font-weight="700" fill="#7c3aed">flat axis</text><text x="' + (x(5) + 8) + '" y="' + y(0.03) + '" font-size="11" font-weight="700" fill="#b42318">steep axis</text><text x="' + (W / 2) + '" y="' + (H - 4) + '" text-anchor="middle" font-size="10.5" fill="#52606d">step (0 to 60); vertical: distance still to go, log scale</text></svg>';
  }
  function getSteps() {
    var A = hessian("1d")[0][0], e2 = eig("2d"), ec = eig("c"), em = eig("m"), ez = eig("z");
    var L0 = loss("1d", 0), g0 = grad("1d", 0)[0];
    var r1 = run("1d", 0.05, 0, 0, 4).path, rp = run("1d", 0.02, 0, 0, 1).path;
    var etas = [0.02, 0.05, 0.09, 0.1];
    var t2 = run("2d", 0.05, 0, 0, 5).path, full2 = run("2d", 0.05, 0, 0, "conv"), full2b = run("2d", 0.08, 0, 0, "conv");
    var tc = run("c", 0.3, 0, 0, 5).path, fullc = run("c", 0.3, 0, 0, "conv"), rz = run("z", 0.5, 0, 0, 1).path, rm = run("m", 2.4e-5, 0, 0, 1).path;
    var sxy0 = 0, sx0 = 0; XS.forEach(function (x, i) { sxy0 += x * YS[i]; sx0 += YS[i]; });
    var lastc = fullc.path[fullc.path.length - 1], last2 = full2.path[full2.path.length - 1], cu = grad("c", 0, 0), gz = grad("z", 0, 0), gm = grad("m", 0, 0), A2 = axesOf("2d");
    var big = function (n) { return Number(n.toPrecision(2)).toLocaleString("en-US"); }, texBig = function (n) { return Math.round(n).toLocaleString("en-US").replace(/,/g, "{,}"); };
    var nm = predictSteps("m", 2.4e-5, 0, 0), t10 = [1, 2, 3, 4, 50], n0 = run("nc", 0.05, 0, 0, "conv").path, n5 = run("nc", 0.05, 0.5, 0, "conv").path;
    var st = [];
    st.push({ phase: "o", title: "The problem: find the bottom without solving",
      text: "The five students of 03-01. There we solved for the best line exactly. Most models have no such formula, so we practise the general method here, where we know the answer. First keep the intercept at $b = " + f(BSTAR) + "$ and look for the slope only. The loss is then a parabola in $w$. We start from a poor guess, $w_0 = 0$ (a flat line), whose loss is " + f(L0) + ".",
      tex: ["L(w) = \\tfrac{1}{5}\\textstyle\\sum_i (w x_i + " + f(BSTAR) + " - y_i)^2 = " + f(A / 2) + "\\,w^2 " + sgn(-2 * sxy0 / N + 2 * BSTAR * XM) + "\\,w " + sgn(L0), "L(0) = " + f(L0)],
      cfg: { mode: "1d", eta: 0.05, n: 0, tangent: false } });
    st.push({ phase: "o", title: "The slope of the curve points uphill",
      text: "The derivative $L'(w)$ is the slope of the tangent line. At $w_0 = 0$ it is negative: the loss <b>falls</b> to the right. So we should move right, i.e. <b>against</b> the sign of the derivative. Far from the bottom the slope is steep; at the bottom it is zero.",
      tex: ["L'(w) = \\tfrac{2}{5}\\textstyle\\sum_i (w x_i + b - y_i)\\,x_i = " + f(A) + "\\,w " + sgn(g0), "L'(0) = " + f(g0)],
      cfg: { mode: "1d", eta: 0.05, n: 0, tangent: true } });
    st.push({ phase: "o", title: "One step of gradient descent",
      text: "Move by the derivative times a small number $\\eta$, the <b>learning rate</b>. With $\\eta = 0.05$ the step is $-0.05 \\times (" + f(g0) + ") = " + f(-0.05 * g0) + "$. The loss drops from " + f(L0) + " to " + f(r1[1].L) + " in a single step.",
      tex: ["w_{t+1} = w_t - \\eta\\, L'(w_t)", "w_1 = 0 - 0.05 \\times " + fp(g0) + " = " + f(r1[1].w), "L(w_1) = " + f(r1[1].L)],
      cfg: { mode: "1d", eta: 0.05, n: 1, tangent: true } });
    st.push({ phase: "o", title: "What the tangent promises, and what we get",
      text: "Why does the loss fall at all? Follow the tangent for one step with $\\eta = 0.02$. It promises a drop of $\\eta L'(w_0)^2 " + eq(0.02 * g0 * g0, 2) + "$. The curve bends away from the tangent, so the real drop is smaller (green). The missing part (red) grows with $\\eta^2$, the promise only with $\\eta$. For small steps the promise wins and the loss must fall.",
      tex: ["L(w - \\eta L') = L - \\eta L'^2 + \\tfrac{1}{2} L'' \\eta^2 L'^2", f(L0) + " - " + f(0.02 * g0 * g0, 2) + " + " + f(0.5 * A * 0.0004 * g0 * g0, 2) + " " + eq(rp[1].L, 2), "\\text{falls if } 1 - \\tfrac{1}{2}\\eta L'' > 0 \\iff \\eta < 2 / L''"],
      cfg: { mode: "1d", eta: 0.02, n: 1, tangent: false, promise: true } });
    st.push({ phase: "o", title: "Keep stepping: the steps shrink by themselves",
      text: "Repeat the same rule with $\\eta = 0.05$. Near the bottom the derivative is small, so the steps get small automatically. Here $w_1 = " + f(r1[1].w) + "$ overshoots the best slope " + f(WSTAR) + " a little, and the next step comes back. The distance to the best slope is multiplied by $1 - \\eta L'' = 1 - 0.05 \\times " + f(A) + " = " + f(1 - 0.05 * A) + "$ at every step.",
      tex: ["w_{t+1} - w^* = (1 - \\eta\\,L'')\\,(w_t - w^*), \\qquad L'' = " + f(A)],
      html: tbl(["t", "w", "L'(w)", "L(w)"], r1.map(function (p) { return [p.t, f(p.w), f(p.gw), f(p.L)]; })),
      cfg: { mode: "1d", eta: 0.05, n: 4, tangent: true, walk: 1600 } });
    st.push({ phase: "o", title: "The learning rate decides everything",
      text: "The factor $1 - \\eta L''$ tells the whole story. Between 0 and 1: a slow, steady approach. Between −1 and 0: a zig-zag that still shrinks. Below −1: each step lands further away and the walk explodes. So gradient descent works only if $\\eta < 2/L''$. The picture shows $\\eta = 0.09$, just under the limit: a long zig-zag. Try the others with the slider below.",
      tex: ["|1 - \\eta L''| < 1 \\iff 0 < \\eta < \\frac{2}{L''} = \\frac{2}{" + f(A) + "} " + eq(2 / A)],
      html: tbl(["η", "1 − ηL''", "w₃", "behaviour"], etas.map(function (e) {
        var p = run("1d", e, 0, 0, 3).path[3], fct = 1 - e * A;
        return [f(e), f(fct), f(p.w), fct > 0 ? "steady, slow" : fct > -1 ? (fct > -0.5 ? "fast" : "zig-zag") : "explodes"];
      })),
      cfg: { mode: "1d", eta: 0.09, n: 10, tangent: false, walk: 2200 } });
    st.push({ phase: "o", title: "The perfect step",
      text: "One learning rate makes the factor zero: $\\eta = 1/L''$. Then a single step lands exactly on the bottom. Dividing the slope by the curvature is <b>Newton's method</b>. For a parabola it is exact. With many parameters the curvature becomes a large matrix, which is usually too expensive, so we keep the simple rule and choose one $\\eta$ for everything.",
      tex: ["\\eta = \\frac{1}{L''} = \\frac{1}{" + f(A) + "} " + eq(1 / A), "w_1 = 0 - \\frac{" + f(g0) + "}{" + f(A) + "} = " + f(-g0 / A)],
      cfg: { mode: "1d", eta: 1 / A, n: 1, tangent: true } });

    st.push({ phase: "t", title: "Two parameters: the gradient",
      text: "Now let $w$ and $b$ both move. The loss is the bowl of 03-01, drawn from above. Each parameter has its own partial derivative, and together they form the <b>gradient</b> $\\nabla L$, the direction in which the loss rises fastest. At the start $(0, 0)$ every prediction is 0, so every error is $-y_i$. The red arrow is the first step, $-\\eta\\nabla L$. Press <b>3-D bowl</b> to see the same place from the side.",
      tex: ["\\frac{\\partial L}{\\partial w} = \\tfrac{2}{n}\\textstyle\\sum_i e_i x_i, \\quad \\frac{\\partial L}{\\partial b} = \\tfrac{2}{n}\\textstyle\\sum_i e_i, \\quad e_i = w x_i + b - y_i",
        "\\nabla L(0, 0) = \\Big(\\tfrac{2}{5}(-" + f(sxy0) + "),\\ \\tfrac{2}{5}(-" + f(sx0) + ")\\Big) = " + vec(t2[0].gw, t2[0].gb)],
      cfg: { mode: "2d", eta: 0.05, n: 0, arrow: true } });
    st.push({ phase: "t", title: "The first step in two dimensions",
      text: "Both parameters move at once, each against its own partial derivative, with the same learning rate. The loss drops from " + f(t2[0].L) + " to " + f(t2[1].L) + ". The slope jumped past its best value, the intercept covered only 30% of its way.",
      tex: ["(w, b)_{t+1} = (w, b)_t - \\eta\\, \\nabla L", "(w_1, b_1) = (0, 0) - 0.05 \\times " + vec(t2[0].gw, t2[0].gb) + " = " + vec(t2[1].w, t2[1].b), "L(w_1, b_1) " + eq(t2[1].L)],
      cfg: { mode: "2d", eta: 0.05, n: 1, arrow: true } });
    st.push({ phase: "t", title: "The first five steps",
      text: "The slope settles near 1.55 within a few steps, but the intercept crawls: " + t2.slice(1).map(function (p) { return f(p.b, 2); }).join(", ") + " … while the best value is " + f(BSTAR) + ". The loss falls quickly to about 0.85 and then hardly moves. The path has reached the floor of a long valley and now creeps along it.",
      html: tbl(["t", "w", "b", "∂L/∂w", "∂L/∂b", "L"], t2.map(function (p) { return [p.t, f(p.w), f(p.b), f(p.gw), f(p.gb), f(p.L)]; })),
      cfg: { mode: "2d", eta: 0.05, n: 5, arrow: false, walk: 1800 } });
    st.push({ phase: "t", title: "The two axes of the valley",
      text: "The curvature of the bowl is the Hessian matrix $H$, the same at every point. Its eigenvectors are the two axes of the oval rings, and its eigenvalues are the curvatures along them. Seen along these axes the problem falls apart into two separate one-parameter problems, each with its own factor $1 - \\eta\\lambda$. The steep distance is gone after a few steps, the flat one hardly shrinks.",
      tex: ["H = \\begin{pmatrix} 2\\overline{x^2} & 2\\bar x \\\\ 2\\bar x & 2 \\end{pmatrix} = \\begin{pmatrix} " + f(hessian("2d")[0][0]) + " & " + f(hessian("2d")[0][1]) + " \\\\ " + f(hessian("2d")[0][1]) + " & 2 \\end{pmatrix}", "\\lambda_{\\max} " + eq(e2[0], 3) + ", \\qquad \\lambda_{\\min} " + eq(e2[1], 3), "1 - 0.05\\,\\lambda \\approx " + f(1 - 0.05 * e2[0], 3) + " \\text{ and } " + f(1 - 0.05 * e2[1], 3)],
      html: axisChart(0.05),
      cfg: { mode: "2d", eta: 0.05, n: 8, arrow: false, axes: true, walk: 1800 } });
    st.push({ phase: "t", title: "Why so slow? A long, narrow valley",
      text: "Run until the gradient is shorter than " + TOL + ": it takes <b>" + last2.t + " steps</b> at $\\eta = 0.05$ (and " + full2b.path[full2b.path.length - 1].t + " at $\\eta = 0.08$, close to the limit). The learning rate must suit the steep axis, so along the flat one each step removes only " + f(100 * 0.05 * e2[1], 1) + "% of the remaining distance. The ratio of the two curvatures, the <b>condition number</b> $\\kappa$, says how bad it is. Look at it as a <b>3-D bowl</b> too.",
      tex: ["\\eta < \\frac{2}{\\lambda_{\\max}} " + eq(2 / e2[0]) + ", \\qquad \\kappa = \\frac{\\lambda_{\\max}}{\\lambda_{\\min}} " + eq(e2[0] / e2[1], 1)],
      cfg: { mode: "2d", eta: 0.05, n: "conv", arrow: false, walk: 3000 } });

    st.push({ phase: "c", title: "Change the unit: minutes instead of hours",
      text: "Write the same revision times in minutes: 60, 120, 180, 240, 300. Nothing about the students has changed, and the best line is the same line. But the curvature along $w$ is now $60^2 = 3600$ times larger, so the learning rate has to be tiny, and $b$ then moves by only " + f(rm[1].b, 5) + " in the first step. With $\\eta = 0.000024$ the walk would need about <b>" + big(nm) + " steps</b>. The picture stops after " + MAXSTEPS + ".",
      tex: ["H = \\begin{pmatrix} " + texBig(hessian("m")[0][0]) + " & " + f(hessian("m")[0][1]) + " \\\\ " + f(hessian("m")[0][1]) + " & 2 \\end{pmatrix}", "\\kappa \\approx " + texBig(em[0] / em[1]) + ", \\qquad \\eta < \\frac{2}{\\lambda_{\\max}} \\approx " + (2 / em[0]).toFixed(7)],
      cfg: { mode: "m", eta: 2.4e-5, n: "conv", arrow: false, walk: 2500 } });
    st.push({ phase: "c", title: "Centre the input: the tilt disappears",
      text: "Back to hours. The valley is tilted because $x$ is always positive: raising $w$ also raises every prediction, which $b$ must undo. Measure hours from the average instead, $u = x - " + f(XM) + "$, and write the line as $\\hat y = w\\,u + c$. It is the same family of lines ($c = b + " + f(XM) + "w$). Now $\\bar u = 0$, the off-diagonal entries of $H$ vanish and the two parameters no longer interfere. The condition number drops from " + f(e2[0] / e2[1], 1) + " to " + f(ec[0] / ec[1], 1) + ", and the limit for $\\eta$ rises to " + f(2 / ec[0]) + ".",
      tex: ["H = \\begin{pmatrix} 2\\overline{u^2} & 0 \\\\ 0 & 2 \\end{pmatrix} = \\begin{pmatrix} " + f(ec[0]) + " & 0 \\\\ 0 & " + f(ec[1]) + " \\end{pmatrix}, \\qquad \\kappa = " + f(ec[0] / ec[1], 1),
        "\\nabla L(0, 0) = " + vec(cu[0], cu[1])],
      cfg: { mode: "c", eta: 0.3, n: 0, arrow: true } });
    st.push({ phase: "c", title: "Now it takes a handful of steps",
      text: "With $\\eta = 0.3$ the walk heads almost straight for the bottom and stops after <b>" + lastc.t + " steps</b> instead of " + last2.t + ". Converting back gives the 03-01 answer: $w " + eq(lastc.w, 3) + "$ and $b = c - " + f(XM) + "w " + eq(lastc.b - XM * lastc.w, 3) + "$.",
      tex: ["(w_1, c_1) = (0, 0) - 0.3 \\times " + vec(cu[0], cu[1]) + " = " + vec(tc[1].w, tc[1].b), "b = c - " + f(XM) + "\\,w " + rel([lastc.b, lastc.w], 3) + f(lastc.b, 3) + " - " + f(XM) + " \\times " + f(lastc.w, 3) + " = " + f(lastc.b - XM * lastc.w, 3)],
      html: tbl(["t", "w", "c", "∂L/∂w", "∂L/∂c", "L"], tc.map(function (p) { return [p.t, f(p.w), f(p.b), f(p.gw), f(p.gb), f(p.L)]; })),
      cfg: { mode: "c", eta: 0.3, n: "conv", arrow: false, walk: 1800 } });
    st.push({ phase: "c", title: "Standardise: a perfectly round bowl",
      text: "Centring removed the tilt. Dividing by the standard deviation $\\sigma " + eq(SD) + "$ also makes both curvatures equal: $z = (x - " + f(XM) + ")/\\sigma$ has mean 0 and mean square 1. The rings are circles, every arrow points straight at the centre, and $\\eta = 0.5$ gets there in <b>one step</b>. Minutes or hours no longer matter: $z$ is the same.",
      tex: ["H = \\begin{pmatrix} 2\\,\\overline{z^2} & 0 \\\\ 0 & 2 \\end{pmatrix} = \\begin{pmatrix} 2 & 0 \\\\ 0 & 2 \\end{pmatrix}, \\qquad \\kappa = 1", "(0, 0) - 0.5 \\times " + vec(gz[0], gz[1]) + " " + rel([gz[0], gz[1], rz[1].w]) + vec(rz[1].w, rz[1].b), "w = \\frac{w_z}{\\sigma} " + rel([rz[1].w, SD]) + "\\frac{" + f(rz[1].w) + "}{" + f(SD) + "} " + rel([rz[1].w, SD]) + f(rz[1].w / SD) + ", \\quad b = " + f(rz[1].b) + " - 3w = " + f(rz[1].b - XM * rz[1].w / SD)],
      cfg: { mode: "z", eta: 0.5, n: 1, arrow: false } });
    st.push({ phase: "c", title: "Four rulers for the same five numbers",
      text: "Scaling never changes the order or the relative gaps of the points, only the zero and the unit. <b>Standardising</b> uses mean and standard deviation, <b>min–max</b> maps the smallest value to 0 and the largest to 1, <b>robust scaling</b> uses the median and the interquartile range (IQR). Min–max values are never negative, so some tilt remains.",
      tex: ["z_{\\text{std}} " + rel(SD) + "\\frac{x - 3}{" + f(SD) + "}", "z_{\\text{minmax}} = \\frac{x - 1}{4}, \\qquad z_{\\text{robust}} = \\frac{x - 3}{2}"],
      html: tbl(["input", "κ", "limit for η"], [["hours", f(kappaOf(XS), 1), f(2 / e2[0], 3)]].concat([["standardised", "std"], ["min–max", "minmax"], ["robust", "robust"]].map(function (r) { var s = scaler(r[1], XS), z = XS.map(function (v) { return (v - s[0]) / s[1]; }), a = 2 * mean(z.map(function (v) { return v * v; })), m = 2 * mean(z), l = (a + 2) / 2 + Math.sqrt(Math.max(0, (a + 2) * (a + 2) / 4 - 2 * a + m * m)); return [r[0], f(kappaOf(z), 1), f(2 / l, 3)]; }))),
      cfg: { mode: "z", eta: 0.5, n: 1, pic: "scale" } });
    st.push({ phase: "c", title: "One typing mistake",
      text: "Somebody types 50 instead of 5 for the last student. The mean jumps to " + f(mean(t10)) + " and the standard deviation to " + f(scaler("std", t10)[1], 2) + ". The four correct values are now squeezed into a sliver by standardising, and even more by min–max. The median and the interquartile range do not notice: robust scaling gives the four the same values as before and puts the mistake far away, where you can see it. The three scaled lines share one scale from −1.3 to 3.1; the arrow points to a value outside.",
      html: tbl(["ruler", "shift", "unit"], [["standard", f(scaler("std", t10)[0]), f(scaler("std", t10)[1], 2)], ["min–max", f(scaler("minmax", t10)[0]), f(scaler("minmax", t10)[1])], ["robust", f(scaler("robust", t10)[0]), f(scaler("robust", t10)[1])]]),
      cfg: { mode: "z", eta: 0.5, n: 1, pic: "typo" } });

    st.push({ phase: "s", title: "When the loss is not a bowl",
      text: "For linear regression every start leads to the same bottom. Other models have losses with several valleys. This curve has two. A walk from $w_0 = 0$ ends in the deep left valley, a walk from $w_0 = 0.5$ in the shallow right one, and both stop because the slope is zero there. Gradient descent sees only the slope under its feet. Click on the curve to try other starts and larger learning rates.",
      tex: ["f(w) = w^4 - 4w^2 + w + 5, \\qquad f'(w) = 4w^3 - 8w + 1"],
      html: tbl(["start", "end", "loss there", "steps"], [["0", f(n0[n0.length - 1].w, 3), f(n0[n0.length - 1].L, 2), n0.length - 1], ["0.5", f(n5[n5.length - 1].w, 3), f(n5[n5.length - 1].L, 2), n5.length - 1]]),
      cfg: { mode: "nc", eta: 0.05, n: "conv", second: 0.5, walk: 2500 } });
    st.push({ phase: "s", title: "When to stop, and four bowls compared",
      text: "Gradient descent rarely lands exactly on the bottom, so we stop by a rule: the gradient is shorter than a tolerance (here " + TOL + "), the loss hardly changes, or a step budget runs out. Each step here used all five points: this is <b>batch</b> gradient descent. With millions of examples one step would read them all; 03-03 uses small random batches instead.",
      tex: ["\\text{repeat } \\theta \\leftarrow \\theta - \\eta \\nabla L(\\theta) \\text{ until } \\lVert \\nabla L(\\theta) \\rVert < " + TOL],
      html: tbl(["input", "κ", "η", "steps"], [["minutes", Math.round(em[0] / em[1]).toLocaleString("en-US"), "0.000024", "≈ " + big(nm)], ["hours", f(e2[0] / e2[1], 1), "0.05", last2.t], ["centred", f(ec[0] / ec[1], 1), "0.3", lastc.t], ["standardised", f(ez[0] / ez[1], 1), "0.5", 1]]),
      after: "All four describe the same students and end at the same line, $\\hat y = " + f(WSTAR) + "x + " + f(BSTAR) + "$.",
      cfg: { mode: "2d", eta: 0.05, n: "conv", arrow: false } });
    return st;
  }

  /* ---------- events ---------- */
  function applyCfg(c) {
    cfgNow = c; S.etaNote = false; if (dataKey !== "students" || edited) setData("students");
    S.mode = c.mode; S.eta = c.eta; S.n = c.n; S.w0 = 0; S.b0 = 0; S.tangent = !!c.tangent; S.arrow = !!c.arrow; S.axes = !!c.axes; S.promise = !!c.promise; S.pic = c.pic || null; S.second = c.second == null ? null : c.second;
    if (c.axes || (c.arrow && c.mode === "2d")) S.view = "map";   // steps 8, 9 and 11 need the map; the bowl stays on from 12 to 16
    recompute(); if (c.walk) walk(c.walk);
  }
  // The visitor takes over from the step. What the tasks ask to look at stays: the slider keeps the promise (step 4), the axes
  // (step 11) and the second walk (step 19); the walking buttons keep the axes and the second walk; a tap keeps the axes.
  function mine(keep) { S.etaNote = false; S.pic = null; if (keep !== "slider") S.promise = false; if (!keep) { S.second = null; S.axes = false; } }
  function svgPt(ev) { var r = svg.getBoundingClientRect(); return [(ev.clientX - r.left) / r.width * PW, (ev.clientY - r.top) / r.height * PH]; }
  var turn = null;
  svg.addEventListener("pointerdown", function (ev) {
    if (S.pic) return;
    ev.preventDefault();
    if (S.view === "bowl" && !one(S.mode)) { turn = [ev.clientX, ev.clientY, cam.yaw, cam.pitch]; svg.setPointerCapture(ev.pointerId); return; }
    var p = svgPt(ev); if (p[0] < ML || p[0] > PW - MR || p[1] < MT || p[1] > PH - MB) return;
    var w0 = parseFloat(invX(p[0]).toPrecision(3)), b0 = Math.round(invY(p[1]) * 100) / 100;
    if (S.axes || (S.arrow && S.mode === "2d")) {   // close to an axis of the valley: start exactly on it (step 8: a finger cannot hit it to the pixel)
      var st = star(S.mode), near = S.axes ? 11 : 5, v0 = [invX(p[0]) - st[0], invY(p[1]) - st[1]];
      axesOf(S.mode).forEach(function (v) { var t = v0[0] * v[0] + v0[1] * v[1], a = [st[0] + t * v[0], st[1] + t * v[1]], d = Math.hypot(X(a[0]) - p[0], Y(a[1]) - p[1]); if (d < near) { near = d; w0 = a[0]; b0 = a[1]; } });
    }
    mine("walk"); S.second = null; S.w0 = w0; if (!one(S.mode)) S.b0 = b0; else S.tangent = true;
    if (S.n === 0 && !S.arrow) S.n = "conv";   // with the red arrow: stay at the new start and show the first step from there
    recompute();
  });
  svg.addEventListener("pointermove", function (ev) { if (!turn) return; cam.yaw = turn[2] + (ev.clientX - turn[0]) * 0.01; cam.pitch = clampPx(turn[3] + (ev.clientY - turn[1]) * 0.008, 0.15, 1.45); drawPlot(); });
  ["pointerup", "pointercancel"].forEach(function (k) { svg.addEventListener(k, function () { turn = null; }); });
  app.querySelector("#gd-map").addEventListener("click", function () { S.view = "map"; drawPlot(); });
  app.querySelector("#gd-bowl").addEventListener("click", function () { S.view = "bowl"; drawPlot(); });
  function setMode(m) { mine(); S.mode = m; S.w0 = 0; S.b0 = 0; S.n = 0; S.eta = etaDefault(m); S.tangent = one(m); S.arrow = !one(m); recompute(); }
  sMode.addEventListener("change", function () { setMode(sMode.value); });
  sData.addEventListener("change", function () { setData(sData.value); setMode(S.mode === "nc" ? "2d" : S.mode); });
  app.querySelector("#gd-dreset").addEventListener("click", function () { setData(dataKey); setMode(S.mode); });
  sEta.addEventListener("input", function () { mine("slider"); S.eta = sliderToEta(parseFloat(sEta.value)); recompute(); });
  function more(k) { mine("walk"); if (S.n === "conv") S.n = FULL.path.length - 1; S.n += k; recompute(); }
  app.querySelector("#gd-step").addEventListener("click", function () { more(1); });
  app.querySelector("#gd-ten").addEventListener("click", function () { more(10); });
  app.querySelector("#gd-walk").addEventListener("click", function () { mine("walk"); S.arrow = false; S.n = "conv"; recompute(); walk(4000); });
  app.querySelector("#gd-conv").addEventListener("click", function () { mine("walk"); S.arrow = false; S.n = "conv"; recompute(); });
  app.querySelector("#gd-reset").addEventListener("click", function () { mine("walk"); S.n = 0; S.w0 = 0; S.b0 = 0; recompute(); });

  // drag a data point in the small picture
  var dsvg = app.querySelector("#gd-data"), grab = -1;
  function dPt(ev) { var r = dsvg.getBoundingClientRect(); return [(ev.clientX - r.left) / r.width * DW, (ev.clientY - r.top) / r.height * DH]; }
  dsvg.addEventListener("pointerdown", function (ev) {
    var p = dPt(ev), best = 18; grab = -1;
    XS.forEach(function (x, i) { var d = Math.hypot(dx(x) - p[0], dy(YS[i]) - p[1]); if (d < best) { best = d; grab = i; } });
    if (grab >= 0) { ev.preventDefault(); dsvg.setPointerCapture(ev.pointerId); }
  });
  dsvg.addEventListener("pointermove", function (ev) {
    if (grab < 0) return;
    var p = dPt(ev), q = dbox(), x = clampPx(q[0] + (p[0] - dl) / (DW - dl - dr) * (q[1] - q[0]), q[0], q[1]), y = clampPx(q[2] + (DH - db - p[1]) / (DH - dt - db) * (q[3] - q[2]), q[2], q[3]), k = q[1] > 50 ? 1 : 10;
    var xs = XS.slice(), ys = YS.slice(); xs[grab] = Math.round(x * k) / k; ys[grab] = Math.round(y * 10) / 10;
    if (Math.max.apply(null, xs) - Math.min.apply(null, xs) < 1e-9) return;    // all x equal: no single best line (03-01)
    edited = true; setPoints(xs, ys); mine("walk"); S.w0 = 0; S.b0 = 0;
    var r = etaRange(S.mode); S.eta = Math.min(S.eta, r[1]); recompute();
  });
  ["pointerup", "pointercancel"].forEach(function (k) { dsvg.addEventListener(k, function () { grab = -1; }); });

  var stepper = Stepper({
    bar: app.querySelector("#gd-bar"), card: card,
    phases: [{ key: "o", label: "1 · One parameter" }, { key: "t", label: "2 · Two parameters" }, { key: "c", label: "3 · Feature scaling" }, { key: "s", label: "4 · Beyond the bowl" }],
    getSteps: getSteps, cardLabel: "Formula",
    onStep: function (i, s) {
      var h = U.readHash(); if (h.step && h.step !== String(i + 1) && history.replaceState) history.replaceState(null, "", "#step=" + (i + 1));   // eta, view and data of a link belong to its own step
      applyCfg(s.cfg);
    },
    playMs: 5200,
  });
  function hashExtra() {
    var h = U.readHash(), go = false;
    if (h.view === "bowl") { S.view = "bowl"; go = true; }
    if (DATA[h.data] && h.data !== "students") { setData(h.data); setMode(h.mode || "2d"); go = false; }
    if (h.eta && isFinite(parseFloat(h.eta))) { S.eta = parseFloat(h.eta); S.etaNote = true; go = true; }
    if (go) recompute();
  }
  hashExtra();
  window.addEventListener("hashchange", hashExtra);   // after the stepper's own listener has applied the step
  window.GdApi = { loss: loss, grad: grad, hessian: hessian, eig: eig, run: run, predict: predictSteps, setData: setData, state: S, stepper: function () { return stepper; }, steps: getSteps };
}
